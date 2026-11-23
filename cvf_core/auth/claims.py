"""Identity-claim validation (plan AUTH-USER-MANAGEMENT-PLAN.md §2.2).

Identity is carried by the frontend's OIDC id_token:

- **OIDC / PKCE** (local dev + production): the frontend sends
  ``Authorization: Bearer <id_token>``. We validate the JWT signature against
  the issuer's JWKS, then the claim checks (``iss``/``aud``/``exp``/``nbf``).

:func:`extract_identity` returns a verified
:class:`~cvf_core.auth.models.ExternalIdentity` or raises
:class:`IdentityValidationError`.

This module is service-agnostic: it takes an :class:`AuthConfig` (plain
values) instead of a service-specific settings object, so the Tracking API
and the Log Gateway validate tokens with the exact same code.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import jwt

from cvf_core.auth.models import ExternalIdentity

logger = logging.getLogger(__name__)

# Clock skew tolerance (seconds) for ``exp`` / ``nbf`` checks.
_CLOCK_SKEW_SECONDS = 60


@dataclass(frozen=True)
class AuthConfig:
    """The auth-relevant configuration, as plain values.

    Services map their own settings object onto this (e.g.
    ``foundry_api.config.AuthSettings.to_auth_config()``).
    """

    mode: str  # "disabled" | "oidc"
    issuers: tuple[str, ...] = ()
    client_id: str = ""
    dev_user: str = "local-dev"
    jwks_host_override: str = ""
    # Application ID URI / client id of the API; access tokens carry it as
    # ``aud``. Empty = only ``client_id`` is accepted as an audience.
    api_audience: str = ""
    # Delegated scope an access token must carry (or the ``Worker`` role).
    required_scope: str = "access_as_user"
    # Transitional: the current client sends its id_token as the bearer.
    # Turn off once the client requests API access tokens (plan 08 step 3).
    accept_id_token: bool = False
    # An unknown ``kid`` triggers at most one JWKS refetch per this many seconds.
    jwks_min_refresh_seconds: int = 300
    clock_skew_seconds: int = 60


class IdentityValidationError(Exception):
    """The presented identity is missing, malformed, or failed validation.

    Routes translate this to HTTP 401. The message is safe to log (it never
    includes the raw token or header body).
    """


class InsufficientScopeError(IdentityValidationError):
    """A valid access token that lacks the required scope/role (HTTP 403)."""


@dataclass
class _JwksCache:
    """A short-lived JWKS cache keyed by issuer.

    Avoids a network round-trip per request. Keys are refreshed on ``kid``
    mismatch (rotation) or after ``max_age`` seconds.
    """

    max_age_seconds: int = 3600
    _keys: dict[str, dict[str, Any]] = field(default_factory=dict)  # issuer -> {kid: jwk}
    _fetched_at: dict[str, float] = field(default_factory=dict)
    _attempted_at: dict[str, float] = field(default_factory=dict)
    _locks: dict[str, Any] = field(default_factory=dict)

    def lock(self, issuer: str):
        """Per-issuer single-flight lock (created lazily)."""
        import asyncio

        lock = self._locks.get(issuer)
        if lock is None:
            lock = self._locks[issuer] = asyncio.Lock()
        return lock

    def is_stale(self, issuer: str, kid: str | None = None, min_refresh: float = 0.0) -> bool:
        """True when a refetch is warranted.

        Expiry of the whole entry always warrants one. A ``kid`` we do not have
        (key rotation) warrants one too, but never more often than
        ``min_refresh`` seconds apart: otherwise tokens with random ``kid``
        values would make every request hit the identity provider.
        """
        now = time.time()
        fetched = self._fetched_at.get(issuer)
        if fetched is None:
            return True
        if now - fetched > self.max_age_seconds:
            return True
        if kid is not None and kid not in self._keys.get(issuer, {}):
            return now - self._attempted_at.get(issuer, 0.0) >= min_refresh
        return False

    def mark_attempt(self, issuer: str) -> None:
        self._attempted_at[issuer] = time.time()

    def put(self, issuer: str, keys: dict[str, Any]) -> None:
        self._keys[issuer] = keys
        self._fetched_at[issuer] = time.time()
        self._attempted_at[issuer] = self._fetched_at[issuer]


# Module-level cache (process-wide; the JWKS is per-issuer and shared).
_JWKS_CACHE = _JwksCache()


def _b64url_decode(segment: str) -> bytes:
    """Decode a base64url segment (adding padding as needed)."""
    padding = "=" * (-len(segment) % 4)
    try:
        return base64.urlsafe_b64decode(segment + padding)
    except (binascii.Error, ValueError) as exc:
        raise IdentityValidationError("Malformed base64url segment") from exc


def _decode_jwt_claims(token: str) -> dict[str, dict[str, Any]]:
    """Return the (unverified) header + payload claims of a compact JWT.

    Used to read the ``kid`` before selecting the signing key. The signature
    is validated separately by PyJWT.
    """
    parts = token.split(".")
    if len(parts) != 3:
        raise IdentityValidationError("Token is not a compact JWT")
    try:
        header = json.loads(_b64url_decode(parts[0]))
        payload = json.loads(_b64url_decode(parts[1]))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise IdentityValidationError("Malformed JWT header or payload") from exc
    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise IdentityValidationError("JWT header and payload must be objects")
    return {"header": header, "payload": payload}


def _apply_jwks_host_override(issuer: str, override: str) -> str:
    """Swap the issuer's host for ``override`` (scheme + netloc only).

    Entra **External ID** tenants sign tokens with the default-host issuer
    (``{tenant}.ciamlogin.com``) but only serve the JWKS from the
    custom-domain host (``{custom}.ciamlogin.com``) — the default-host JWKS
    endpoint 404s. This keeps the path (and the ``appid`` added by the caller)
    intact while pointing the fetch at the host that actually serves the keys.
    Returns ``issuer`` unchanged when ``override`` is empty.
    """
    if not override:
        return issuer
    from urllib.parse import urlsplit, urlunsplit

    iss_parts = urlsplit(issuer)
    ovr_parts = urlsplit(override)
    return urlunsplit(
        (ovr_parts.scheme or iss_parts.scheme, ovr_parts.netloc,
         iss_parts.path, iss_parts.query, iss_parts.fragment)
    )


def end_session_url(issuer: str, jwks_host_override: str = "") -> str:
    """Build the OIDC ``end_session_endpoint`` for the configured issuer.

    The endpoint lives at ``{tenant-base}/oauth2/v2.0/logout`` where
    ``tenant-base`` is the issuer with the trailing ``/v2.0`` stripped (the
    path is anchored at the tenant base, not the ``/v2.0`` issuer — appending
    ``/oauth2/v2.0/logout`` to the raw issuer would double the segment). For
    Entra **External ID** tenants the endpoint is served from the
    custom-domain host, so the same JWKS host override is applied.
    """
    base = _apply_jwks_host_override(issuer, jwks_host_override).rstrip("/")
    if base.endswith("/v2.0"):
        base = base[: -len("/v2.0")]
    return f"{base}/oauth2/v2.0/logout"


def _fetch_jwks_sync(
    issuer: str, client_id: str, jwks_host_override: str = ""
) -> dict[str, dict[str, Any]]:
    """Fetch the issuer's JWKS (``{kid: jwk}``) from its discovery document.

    Uses the stdlib ``urllib`` (no extra dependency) and is intended to run in
    a worker thread (see :func:`_fetch_jwks`). Only called when the cache is
    stale. ``issuer`` is the validated ``iss`` (e.g.
    ``https://login.microsoftonline.com/{tenant}/v2.0``).

    The JWKS lives at ``{issuer_base}/discovery/v2.0/keys`` where
    ``issuer_base`` is the issuer with the trailing ``/v2.0`` stripped (e.g.
    issuer ``https://host/{tenant}/v2.0`` -> ``https://host/{tenant}``).
    Entra **External ID** (customer-identity) tenants additionally require the
    ``appid`` query parameter (the application/client id) — without it the
    endpoint 404s. Standard workforce/B2C tenants ignore the param, so
    appending it is safe for every tenant type.

    ``jwks_host_override`` (see :func:`_apply_jwks_host_override`) redirects
    the fetch to the custom-domain host for External ID tenants, whose
    default-host JWKS 404s.
    """
    import urllib.parse
    import urllib.request

    base = _apply_jwks_host_override(issuer, jwks_host_override).rstrip("/")
    # The discovery path is anchored at the tenant base, not the ``/v2.0``
    # issuer: ``{host}/{tenant}/discovery/v2.0/keys``.
    if base.endswith("/v2.0"):
        base = base[: -len("/v2.0")]
    url = base + "/discovery/v2.0/keys"
    if client_id:
        url = f"{url}?appid={urllib.parse.quote(client_id, safe='')}"
    try:
        with urllib.request.urlopen(url, timeout=10.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - surface as a validation error
        raise IdentityValidationError(
            f"Could not fetch signing keys for issuer ({type(exc).__name__})"
        ) from exc
    keys = {
        jwk["kid"]: jwk for jwk in data.get("keys", []) if "kid" in jwk
    }
    if not keys:
        raise IdentityValidationError("Issuer returned no signing keys")
    return keys


async def _fetch_jwks(
    issuer: str, client_id: str, jwks_host_override: str = ""
) -> dict[str, dict[str, Any]]:
    """Thread-wrapped :func:`_fetch_jwks_sync` (keeps the event loop free)."""
    import asyncio

    return await asyncio.to_thread(
        _fetch_jwks_sync, issuer, client_id, jwks_host_override
    )


def _jwk_to_public_key(jwk: dict[str, Any]):
    """Convert an RSA JWK (``n``/``e`` base64url) to a ``cryptography`` public key.

    PyJWT verifies against a PEM/key object, not a raw JWK dict, so we rebuild
    the ``RSAPublicKey`` from the modulus and exponent.
    """
    from cryptography.hazmat.primitives.asymmetric import rsa

    if jwk.get("kty") != "RSA":
        raise IdentityValidationError("Unsupported JWK key type")
    try:
        n = int.from_bytes(_b64url_decode(jwk["n"]), "big")
        e = int.from_bytes(_b64url_decode(jwk["e"]), "big")
        return rsa.RSAPublicNumbers(e, n).public_key()
    except (KeyError, ValueError) as exc:
        raise IdentityValidationError("Malformed JWK") from exc


_API_URI_WITH_ID = re.compile(r"api://([0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12})/?")


def _accepted_audiences(settings: AuthConfig) -> list[str]:
    """The ``aud`` values an access token for this API may carry.

    The sign-in app's client id, the API's Application ID URI, and - for the default URI ``api://<id>`` - that id itself: Entra
    v2.0 access tokens name the API by its app id, so without it a separate API app registration would have every token refused.
    """
    audiences = [settings.client_id]
    api = (settings.api_audience or "").strip()
    if api and api not in audiences:
        audiences.append(api)
    match = _API_URI_WITH_ID.fullmatch(api)
    if match and match.group(1) not in audiences:
        audiences.append(match.group(1))
    return audiences


def _check_token_kind(claims: dict[str, Any], settings: AuthConfig) -> None:
    """Tell access tokens from id tokens and enforce the scope/role.

    An access token for this API carries ``scp`` (delegated) and/or ``roles``
    (app permissions); an id token carries neither. Id tokens are for the
    client, not the API, so they are rejected unless the transitional
    ``accept_id_token`` flag is on. A valid access token without the required
    scope (or ``Worker``/``Admin`` role) is a 403, not a 401.
    """
    scopes = str(claims.get("scp", "")).split()
    roles = claims.get("roles") or []
    is_access_token = bool(scopes) or bool(roles)
    if not is_access_token:
        if not settings.accept_id_token:
            raise IdentityValidationError("ID tokens are not accepted; present an API access token")
        return
    if settings.required_scope in scopes or "Worker" in roles or "Admin" in roles:
        return
    raise InsufficientScopeError("Token lacks the required scope")


def _check_common_claims(
    claims: dict[str, Any], settings: AuthConfig
) -> None:
    """Enforce ``iss`` / ``aud`` / ``exp`` / ``nbf`` on a verified payload."""
    iss = claims.get("iss")
    if not iss or iss not in settings.issuers:
        raise IdentityValidationError("Token issuer is not allowed")
    aud = claims.get("aud")
    # ``aud`` may be a string or a list; an accepted audience must be among them.
    audiences = aud if isinstance(aud, list) else [aud]
    if not set(_accepted_audiences(settings)) & set(audiences):
        raise IdentityValidationError("Token audience is not allowed")
    now = time.time()
    skew = settings.clock_skew_seconds
    exp = claims.get("exp")
    if exp is None or now > float(exp) + skew:
        raise IdentityValidationError("Token is expired")
    nbf = claims.get("nbf")
    if nbf is not None and now < float(nbf) - skew:
        raise IdentityValidationError("Token is not yet valid")


def _identity_from_entrac_claims(claims: dict[str, Any]) -> ExternalIdentity:
    """Map Entra v2.0 token claims to an :class:`ExternalIdentity`.

    ``oid`` is the stable subject; ``idtyp``/``ident`` identify the provider
    for federated (Google/Facebook) identities.
    """
    oid = claims.get("oid")
    if not oid:
        raise IdentityValidationError("Token is missing the 'oid' claim")
    provider = "entra"
    if claims.get("idtyp") == "ref":
        # Federated identity: ``ident`` is the provider (e.g. "Google").
        provider = str(claims.get("ident", "federated")).lower()
    return ExternalIdentity(
        issuer=str(claims.get("iss", "")),
        subject=str(oid),
        provider=provider,
        email=claims.get("upn") or claims.get("email"),
        name=claims.get("name"),
    )


# ---------------------------------------------------------------------------
# OIDC / Bearer path
# ---------------------------------------------------------------------------

async def _verified_claims(authorization_header: str | None, settings: AuthConfig) -> dict[str, Any]:
    """Check an ``Authorization: Bearer <jwt>`` header and return the verified payload.

    Verifies the RS256 signature against the issuer's JWKS and the common claims (issuer, audience, expiry). It says
    nothing about what the token may do: callers decide that from the claims. Raises :class:`IdentityValidationError`.
    """
    if not authorization_header:
        raise IdentityValidationError("Missing Authorization header")
    scheme, _, token = authorization_header.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise IdentityValidationError("Authorization must be 'Bearer <token>'")

    decoded = _decode_jwt_claims(token)
    header, payload = decoded["header"], decoded["payload"]
    kid = header.get("kid")
    alg = header.get("alg", "")
    if alg != "RS256":
        # We only accept RSA-signed id tokens from Entra. Reject anything else
        # (including ``none``) before any key lookup.
        raise IdentityValidationError(f"Unsupported token algorithm: {alg!r}")

    # Determine the issuer up-front (from the payload) so we know which JWKS
    # to fetch; it is re-validated by the common claim checks below.
    iss = payload.get("iss")
    if not iss or iss not in settings.issuers:
        raise IdentityValidationError("Token issuer is not allowed")

    min_refresh = settings.jwks_min_refresh_seconds
    if _JWKS_CACHE.is_stale(iss, kid, min_refresh):
        # Single-flight: concurrent requests with the same unknown kid wait
        # for one fetch, then re-check instead of each fetching.
        async with _JWKS_CACHE.lock(iss):
            if _JWKS_CACHE.is_stale(iss, kid, min_refresh):
                _JWKS_CACHE.mark_attempt(iss)
                try:
                    _JWKS_CACHE.put(
                        iss,
                        await _fetch_jwks(iss, settings.client_id, settings.jwks_host_override),
                    )
                except IdentityValidationError:
                    # Keep serving cached keys when the IdP is briefly down.
                    if iss not in _JWKS_CACHE._keys:
                        raise
    jwks = _JWKS_CACHE._keys.get(iss, {})
    if kid is None or kid not in jwks:
        raise IdentityValidationError("Token signing key (kid) not found")

    try:
        public_key = _jwk_to_public_key(jwks[kid])
        verified = jwt.decode(
            token,
            public_key,
            algorithms=["RS256"],
            audience=_accepted_audiences(settings),
            issuer=list(settings.issuers),
            leeway=settings.clock_skew_seconds,
            options={"require": ["exp", "iat", "iss", "aud"]},
        )
    except jwt.PyJWTError as exc:
        raise IdentityValidationError(f"Token validation failed: {exc}") from exc
    except IdentityValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - key/conversion failures
        raise IdentityValidationError(
            f"Token validation failed: {type(exc).__name__}"
        ) from exc

    _check_common_claims(verified, settings)
    return verified


async def validate_bearer(
    authorization_header: str | None, settings: AuthConfig
) -> ExternalIdentity:
    """Validate an ``Authorization: Bearer <token>`` for a person and return the identity.

    Verifies the signature and common claims, then that it is an access token with the right scope or role.
    Raises :class:`IdentityValidationError` on any failure.
    """
    verified = await _verified_claims(authorization_header, settings)
    _check_token_kind(verified, settings)
    return _identity_from_entrac_claims(verified)


WORKER_ROLE = "Worker"


async def validate_worker_bearer(authorization_header: str | None, settings: AuthConfig) -> dict[str, Any]:
    """Validate the token a worker presents (an app token from a managed identity) and return its claims.

    Beyond the signature and common claims, the token must carry the ``Worker`` app role. A person's token (scope only, or
    an ID token) is refused: being signed in does not make anyone a worker.
    """
    verified = await _verified_claims(authorization_header, settings)
    roles = verified.get("roles") or []
    if WORKER_ROLE not in roles:
        raise IdentityValidationError("Token does not carry the Worker role")
    return verified


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def bearer_token_exp_seconds(authorization_header: str | None) -> float | None:
    """Return the ``exp`` claim (epoch seconds) of a Bearer token, or ``None``.

    The payload is read WITHOUT verification — this is only for session
    bookkeeping (the log gateway's re-validation loop); the signature and
    claims were already verified by :func:`validate_bearer` on the same
    token. Any parse failure returns ``None`` (the session is then never
    force-terminated by the loop).
    """
    if not authorization_header:
        return None
    _, _, token = authorization_header.partition(" ")
    try:
        payload = _decode_jwt_claims(token)["payload"]
        exp = payload.get("exp")
        return float(exp) if exp is not None else None
    except (IdentityValidationError, ValueError, TypeError):
        return None


async def extract_identity(
    request_headers: dict[str, str], settings: AuthConfig
) -> ExternalIdentity:
    """Resolve the verified identity for a request, per the auth mode.

    - ``disabled`` -> the synthetic local-dev identity (no validation).
    - ``oidc``     -> validate the Bearer id token.

    Raises :class:`IdentityValidationError` when no valid identity is present.
    """
    if settings.mode == "disabled":
        return ExternalIdentity(
            issuer="local-dev",
            subject=settings.dev_user,
            provider="local",
            email=f"{settings.dev_user}@local",
            name="Local Dev",
        )
    if settings.mode == "oidc":
        return await validate_bearer(
            request_headers.get("authorization"), settings
        )
    raise IdentityValidationError(f"Unknown auth mode: {settings.mode!r}")


__all__ = [
    "AuthConfig",
    "IdentityValidationError",
    "InsufficientScopeError",
    "extract_identity",
    "validate_bearer",
    "end_session_url",
    "bearer_token_exp_seconds",
]

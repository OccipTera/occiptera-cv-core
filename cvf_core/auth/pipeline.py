"""Authentication pipeline (mediator) — service-agnostic.

One pipeline, one place: a Starlette middleware that runs BEFORE every route
and resolves the caller. Steps, in order:

1. Resolve the identity — ``extract_identity`` (OIDC Bearer validation, or the
   synthetic local-dev identity when ``AUTH_MODE=disabled``).
2. Resolve the internal user — the injected ``user_resolver``.
3. Attach to the request — ``request.state.user`` / ``request.state.user_id``.
4. Enforce — protected routes without a valid identity get 401 (403 when the
   resolved account is suspended).

The pipeline is injected with two collaborators so it works for ANY service
(the Tracking API, the Log Gateway, ...) without importing them:

- ``auth_config`` — an :class:`cvf_core.auth.claims.AuthConfig` (or a zero-arg
  callable returning one, so a reloaded settings object is picked up).
- ``user_resolver`` — ``async (identity) -> User``; raise
  :class:`UserSuspendedError` for a suspended account.

Routes never call the auth logic themselves; the service's
``get_current_user`` dependency is a plain read of ``request.state.user`` set
here, so the user always comes from the token — never from the client.

WebSockets cannot use FastAPI dependencies, so :func:`authenticate_websocket`
exposes the same identity+user resolution for WS endpoints (token via
``?token=`` query param — the standard browser-WS pattern).
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Union

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse
from starlette.websockets import WebSocket

from cvf_core.auth.claims import (
    AuthConfig,
    IdentityValidationError,
    InsufficientScopeError,
    extract_identity,
)
from cvf_core.auth.models import User

logger = logging.getLogger(__name__)


class UserSuspendedError(PermissionError):
    """The resolved user is suspended and may not access protected features."""


# A user resolver: ``async (identity) -> User``.
UserResolver = Callable[[Any], Awaitable[User]]
# An auth-config provider: an AuthConfig or a zero-arg callable returning one.
AuthConfigProvider = Union[AuthConfig, Callable[[], AuthConfig]]


def _resolve_config(provider: AuthConfigProvider) -> AuthConfig:
    if callable(provider) and not isinstance(provider, AuthConfig):
        return provider()
    return provider


# Docs paths (exact match — a prefix match would also expose e.g. "/docsx").
# Services only mount these when their docs are enabled; otherwise they 404.
_DOCS_ROUTES: frozenset[str] = frozenset(
    {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
)


def _is_public(path: str, public_routes: frozenset[str]) -> bool:
    return path in public_routes or path in _DOCS_ROUTES


class AuthPipelineMiddleware(BaseHTTPMiddleware):
    """The mediator: authenticate every request before endpoint execution.

    ``public_routes`` lists paths exempt from the 401 gate (health probes,
    the auth-mode endpoint, static catalogs, docs).
    """

    def __init__(
        self,
        app: Any,
        auth_config: AuthConfigProvider,
        user_resolver: UserResolver,
        public_routes: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(app)
        self._auth_config = auth_config
        self._user_resolver = user_resolver
        self._public_routes = public_routes

    async def dispatch(self, request, call_next):
        if _is_public(request.url.path, self._public_routes):
            # Public route: no identity required. ``request.state.user`` is
            # left unset; ``get_current_user`` would 401 if a public route
            # ever tried to read it.
            return await call_next(request)

        try:
            user = await self._resolve_user(request)
        except UserSuspendedError:
            return JSONResponse(
                status_code=403,
                content={"detail": "Account suspended"},
            )
        except InsufficientScopeError:
            return JSONResponse(
                status_code=403,
                content={"detail": "Insufficient scope"},
            )
        if user is None:
            return JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized"},
            )
        request.state.user = user
        request.state.user_id = user.user_id
        return await call_next(request)

    async def _resolve_user(self, request) -> User | None:
        config = _resolve_config(self._auth_config)
        try:
            identity = await extract_identity(dict(request.headers), config)
        except InsufficientScopeError:
            raise
        except IdentityValidationError:
            return None
        try:
            return await self._user_resolver(identity)
        except UserSuspendedError:
            raise


async def resolve_headers_user(
    headers: dict[str, str],
    auth_config: AuthConfigProvider,
    user_resolver: UserResolver,
) -> User | None:
    """Resolve the caller for a set of request headers (the pipeline core).

    Returns the :class:`User`, or ``None`` when no valid identity is present
    (missing/invalid/expired token). A suspended account raises
    :class:`UserSuspendedError`.
    """
    config = _resolve_config(auth_config)
    try:
        identity = await extract_identity(headers, config)
    except InsufficientScopeError:
        raise
    except IdentityValidationError:
        return None
    try:
        return await user_resolver(identity)
    except UserSuspendedError:
        raise


async def authenticate_websocket(
    websocket: WebSocket,
    auth_config: AuthConfigProvider,
    user_resolver: UserResolver,
) -> User | None:
    """Resolve the caller for a WebSocket connection.

    Browsers cannot set an ``Authorization`` header on a WebSocket handshake,
    so the token arrives as ``?token=<id_token>``. Returns the :class:`User`,
    or ``None`` when no valid identity is present (the caller should close
    with code 1008). A suspended account is treated as unauthenticated.
    """
    headers = dict(websocket.headers)
    token = websocket.query_params.get("token")
    if token:
        headers["authorization"] = f"Bearer {token}"
    try:
        return await resolve_headers_user(headers, auth_config, user_resolver)
    except (UserSuspendedError, InsufficientScopeError):
        return None


__all__ = [
    "AuthPipelineMiddleware",
    "UserSuspendedError",
    "UserResolver",
    "AuthConfigProvider",
    "authenticate_websocket",
    "resolve_headers_user",
]

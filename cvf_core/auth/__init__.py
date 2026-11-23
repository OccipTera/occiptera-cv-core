"""cvf_core.auth — the shared authentication pipeline for every backend service.

Moved out of ``foundry_api.auth`` so the Tracking API, the Log Gateway and
the Log Archiver all authenticate with the exact same code (plan
CENTRALIZED-LOGGING-PLAN.md — service split):

- :mod:`cvf_core.auth.models` — ``User`` / ``ExternalIdentity`` dataclasses.
- :mod:`cvf_core.auth.claims` — OIDC Bearer validation (JWKS) + the
  :class:`AuthConfig` plain-value settings.
- :mod:`cvf_core.auth.ownership` — the pure ``user_owns_job`` predicate.
- :mod:`cvf_core.auth.pipeline` — the Starlette middleware + WebSocket
  authentication, parameterized by an injected ``user_resolver``.

Storage-backed user management (``UserService``) stays in the Tracking API:
it owns the user/identity tables. Other services inject their own resolver.
"""

from cvf_core.auth.claims import (
    AuthConfig,
    IdentityValidationError,
    bearer_token_exp_seconds,
    end_session_url,
    extract_identity,
    validate_bearer,
)
from cvf_core.auth.models import (
    USER_STATUS_ACTIVE,
    USER_STATUS_SUSPENDED,
    USER_STATUSES,
    ExternalIdentity,
    User,
)
from cvf_core.auth.ownership import user_owns_job
from cvf_core.auth.pipeline import (
    AuthConfigProvider,
    AuthPipelineMiddleware,
    UserResolver,
    UserSuspendedError,
    authenticate_websocket,
    resolve_headers_user,
)

__all__ = [
    "AuthConfig",
    "AuthConfigProvider",
    "AuthPipelineMiddleware",
    "ExternalIdentity",
    "IdentityValidationError",
    "User",
    "UserResolver",
    "UserSuspendedError",
    "USER_STATUS_ACTIVE",
    "USER_STATUS_SUSPENDED",
    "USER_STATUSES",
    "authenticate_websocket",
    "bearer_token_exp_seconds",
    "end_session_url",
    "extract_identity",
    "resolve_headers_user",
    "user_owns_job",
    "validate_bearer",
]

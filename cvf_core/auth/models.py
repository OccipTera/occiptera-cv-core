"""Shared identity models (plan CENTRALIZED-LOGGING-PLAN.md — service split).

Moved out of ``cvf_core.domain.models`` so that every backend service (the
Tracking API, the Log Gateway, the Log Archiver) can authenticate and
resolve users through the same types without importing each other.

These are plain dataclasses with no storage dependency: persistence
mappings live in each service (``foundry_api.storage.entities``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

USER_STATUS_ACTIVE = "active"
USER_STATUS_SUSPENDED = "suspended"
USER_STATUSES = (USER_STATUS_ACTIVE, USER_STATUS_SUSPENDED)


@dataclass
class ExternalIdentity:
    """A verified external identity (the lookup key for internal users).

    ``issuer`` is the token ``iss`` (e.g. ``https://login.microsoftonline.com/
    {tenant}/v2.0``); ``subject`` is the provider-stable subject (Entra
    ``oid``). Email/name are display-only and NEVER used as identity keys.
    The synthetic local-dev identity uses issuer ``local-dev``.
    """

    issuer: str
    subject: str
    provider: str = "entra"
    email: str | None = None
    name: str | None = None


@dataclass
class User:
    """An internal application user (stable across identity providers).

    ``user_id`` is allocated once from the ``user`` counter (1000+) and is
    the ONLY identifier the application uses; it is never derived from the
    provider's subject.
    """

    user_id: int
    display_name: str
    email: str | None = None
    status: str = USER_STATUS_ACTIVE
    created_at: str | None = None
    updated_at: str | None = None
    last_login_at: str | None = None

    @property
    def is_active(self) -> bool:
        return self.status == USER_STATUS_ACTIVE

    def to_public_dict(self) -> dict[str, Any]:
        """The safe API projection (never exposes internal-only fields)."""
        return {
            "user_id": self.user_id,
            "display_name": self.display_name,
            "email": self.email,
            "status": self.status,
            "created_at": self.created_at,
        }


__all__ = [
    "ExternalIdentity",
    "User",
    "USER_STATUS_ACTIVE",
    "USER_STATUS_SUSPENDED",
    "USER_STATUSES",
]

"""What a worker needs to know about its environment.

A worker talks to Blob Storage and the queue, and reports to the API through the worker API. It does not
read Tables, serve HTTP or validate tokens, so it does not load the API's settings (auth, CORS, cache).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from cvf_core.settings.env import env_bool, env_str
from cvf_core.settings.storage import BlobSettings, load_blob_settings


class HasBlobSettings(Protocol):
    """Anything that carries blob settings: the API's ``Settings`` and the worker's ``WorkerSettings``."""

    blob: BlobSettings


class HasStagingSettings(HasBlobSettings, Protocol):
    """What the local staging area needs: the blob settings and the scratch directory."""

    upload_dir: str


@dataclass(frozen=True)
class WorkerSettings:
    blob: BlobSettings
    # Scratch directory for staged videos and datasets (a local disk, never shared with other services).
    upload_dir: str


def check_worker_production(blob: BlobSettings) -> None:
    """Refuse a development-grade blob connection when ``AUTH_REQUIRE_PRODUCTION`` is set."""
    if blob.auth_mode != "managed_identity":
        raise ValueError(
            "AUTH_REQUIRE_PRODUCTION is set but the Blob connection uses "
            f"{blob.auth_mode!r}; production must use managed identity "
            "(leave AZURE_BLOB_CONNECTION_STRING unset and set the real blob account URL)"
        )


def load_worker_settings() -> WorkerSettings:
    """Build the worker settings from the built-in defaults and the environment."""
    # A worker on a user's machine has no storage address or credential: only the container names are read.
    brokered = env_str("WORKER_MODE", "").strip().lower() == "assigned"
    blob = load_blob_settings(brokered=True) if brokered else load_blob_settings()
    if not brokered and env_bool("AUTH_REQUIRE_PRODUCTION", False):
        check_worker_production(blob)
    return WorkerSettings(blob=blob, upload_dir=env_str("UPLOAD_DIR", "/opt/uploads"))

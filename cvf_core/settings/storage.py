"""Azure Table and Blob connection settings, shared by the API and the workers.

Secrets are never stored in a defaults file. The connection string (which embeds the account key) is read
from the environment variable named by ``accountKeyEnv``. Real Azure endpoints use managed identity unless a
connection string is supplied; the local emulator needs its connection string from the environment too.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from cvf_core.settings.env import env_int, env_str, load_json_defaults, section
from cvf_core.settings.source import ensure_settings_sources

CORE_DEFAULTS_PATH = Path(__file__).parent / "defaults.json"


@dataclass(frozen=True)
class StorageSettings:
    """Azure Table Storage connection + retry policy."""

    account_url: str
    account_key: str | None
    connection_string: str | None
    retry_max_attempts: int
    retry_backoff_seconds: float
    auth_mode: str = "connection_string"


@dataclass(frozen=True)
class BlobSettings:
    """Azure Blob Storage connection + container layout + staging knobs.

    The connection string (which embeds the account key) is **never** stored in
    the JSON file. It is read from the environment variable named by
    ``accountKeyEnv`` (default ``AZURE_BLOB_CONNECTION_STRING``).
    """

    account_url: str
    # Browser-reachable account URL used to mint presigned (SAS) URLs. Inside
    # Docker the API reaches the store via the internal host (e.g. ``azurite``),
    # but the browser must PUT to a host it can resolve (e.g. 127.0.0.1). The
    # SAS signature depends on the account *name* in the path, not the host, so
    # swapping the host keeps the URL valid. Defaults to ``account_url``.
    public_account_url: str
    account_key: str | None
    connection_string: str | None
    video_container: str
    dataset_container: str
    training_container: str
    # The container the log archiver writes compressed log segments to.
    logs_container: str
    signed_url_ttl_seconds: int
    staging_max_age_hours: int
    cors_origins: tuple[str, ...]
    retry_max_attempts: int
    retry_backoff_seconds: float
    auth_mode: str = "connection_string"
    # Frozen dataset versions (design contract section 5) live apart from the editable draft.
    dataset_version_container: str = "dataset-versions"


def core_defaults(overrides: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """The built-in defaults, with the sections of ``overrides`` (a parsed defaults file) laid over them."""
    base = load_json_defaults(CORE_DEFAULTS_PATH)
    return {name: {**section(base, name), **section(overrides, name)} for name in ("storage", "blob")}


def load_storage_settings(defaults: Mapping[str, Any] | None = None) -> StorageSettings:
    ensure_settings_sources()
    cfg = core_defaults(defaults)["storage"]
    account_url = env_str("AZURE_TABLE_ACCOUNT_URL", str(cfg["accountUrl"]))
    key_env_name = str(cfg["accountKeyEnv"])

    # Real Azure endpoints use managed identity unless a connection string is
    # explicitly supplied. Local emulator credentials must come from env too.
    explicit_connection = os.environ.get(key_env_name)
    requested_table_auth = env_str("AZURE_TABLE_AUTH_MODE", "").strip().lower()
    if requested_table_auth not in {"", "connection_string", "managed_identity", "disabled"}:
        raise ValueError("AZURE_TABLE_AUTH_MODE must be 'connection_string', 'managed_identity', or 'disabled'")
    if requested_table_auth == "disabled":
        table_auth_mode = "disabled"
        connection_string = None
        account_key = None
    elif requested_table_auth == "managed_identity" or (
        not requested_table_auth
        and account_url.lower().startswith("https://")
        and not (explicit_connection and explicit_connection.strip())
    ):
        table_auth_mode = "managed_identity"
        connection_string = None
        account_key = None
    elif explicit_connection and explicit_connection.strip():
        table_auth_mode = "connection_string"
        connection_string = explicit_connection.strip()
        account_key = ""
    else:
        raise ValueError(
            f"Set {key_env_name} for local Table Storage or AZURE_TABLE_AUTH_MODE=managed_identity for Azure."
        )

    return StorageSettings(
        account_url=account_url,
        account_key=account_key,
        connection_string=connection_string,
        auth_mode=table_auth_mode,
        retry_max_attempts=env_int("AZURE_TABLE_RETRY_MAX_ATTEMPTS", int(cfg["retryMaxAttempts"])),
        retry_backoff_seconds=float(env_str("AZURE_TABLE_RETRY_BACKOFF_SECONDS", str(cfg["retryBackoffSeconds"]))),
    )


def load_blob_settings(defaults: Mapping[str, Any] | None = None, *, brokered: bool = False) -> BlobSettings:
    """The blob settings. ``brokered`` is a worker on a user's machine: it holds no storage address or credential at all
    (every read and write goes through links the API signs), so only the container names are taken from the settings."""
    ensure_settings_sources()
    cfg = core_defaults(defaults)["blob"]
    blob_account_url = "" if brokered else env_str("AZURE_BLOB_ACCOUNT_URL", str(cfg["accountUrl"]))
    blob_key_env = str(cfg["accountKeyEnv"])
    explicit_blob_connection = None if brokered else os.environ.get(blob_key_env)
    requested_blob_auth = "" if brokered else env_str("AZURE_BLOB_AUTH_MODE", "").strip().lower()
    if requested_blob_auth not in {"", "connection_string", "managed_identity"}:
        raise ValueError("AZURE_BLOB_AUTH_MODE must be 'connection_string' or 'managed_identity'")
    if brokered:
        blob_auth_mode = "brokered"
        blob_connection_string = None
        blob_account_key = None
    elif requested_blob_auth == "managed_identity" or (
        not requested_blob_auth
        and blob_account_url.lower().startswith("https://")
        and not (explicit_blob_connection and explicit_blob_connection.strip())
    ):
        blob_auth_mode = "managed_identity"
        blob_connection_string = None
        blob_account_key = None
    elif explicit_blob_connection and explicit_blob_connection.strip():
        blob_auth_mode = "connection_string"
        blob_connection_string = explicit_blob_connection.strip()
        blob_account_key = ""
    else:
        raise ValueError(
            f"Set {blob_key_env} for local Blob Storage or AZURE_BLOB_AUTH_MODE=managed_identity for Azure."
        )

    return BlobSettings(
        account_url=blob_account_url,
        # Browser-reachable URL for presigned uploads; defaults to the internal
        # account URL (correct for non-Docker / same-host setups).
        public_account_url=env_str("BLOB_PUBLIC_ACCOUNT_URL", blob_account_url),
        account_key=blob_account_key,
        connection_string=blob_connection_string,
        auth_mode=blob_auth_mode,
        video_container=env_str("BLOB_VIDEO_CONTAINER", str(cfg["videoContainer"])),
        dataset_container=env_str("BLOB_DATASET_CONTAINER", str(cfg["datasetContainer"])),
        training_container=env_str("BLOB_TRAINING_CONTAINER", str(cfg["trainingContainer"])),
        dataset_version_container=env_str("BLOB_DATASET_VERSION_CONTAINER", str(cfg["datasetVersionContainer"])),
        logs_container=env_str("BLOB_LOGS_CONTAINER", str(cfg["logsContainer"])),
        signed_url_ttl_seconds=max(
            60, min(900, env_int("BLOB_SIGNED_URL_TTL_SECONDS", int(cfg["signedUrlTtlSeconds"])))
        ),
        staging_max_age_hours=env_int("BLOB_STAGING_MAX_AGE_HOURS", int(cfg["stagingMaxAgeHours"])),
        # The browser PUTs the video body straight to blob (presigned upload),
        # so the blob container must allow the frontend origin(s). Reuse the
        # app's CORS_ORIGINS (the frontend origins) - no separate config.
        cors_origins=tuple(
            o.strip() for o in env_str("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()
        ),
        retry_max_attempts=env_int("AZURE_BLOB_RETRY_MAX_ATTEMPTS", int(cfg["retryMaxAttempts"])),
        retry_backoff_seconds=float(env_str("AZURE_BLOB_RETRY_BACKOFF_SECONDS", str(cfg["retryBackoffSeconds"]))),
    )

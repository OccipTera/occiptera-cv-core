"""The one place a worker gets its blob client.

``loop`` and ``single`` mode (the cloud, local compose) build the real client from the storage settings, as before.
``assigned`` mode (a user's machine) builds a client that reads and writes through the API's signed links and needs no
credential at all. Nothing else under ``cvf_core/worker`` may call ``build_blob_client`` (a test greps for it).
"""

from __future__ import annotations

import contextlib

from cvf_core.worker.artifacts.context import get_assigned_context
from cvf_core.worker.envconfig import env_str

# Settings that carry a storage or queue credential or address. A worker on a user's machine must not have any of them: if
# one is present, someone is leaking keys to a computer we do not control, and the worker refuses to start.
STORAGE_ENV_NAMES = (
    "AZURE_STORAGE_CONNECTION_STRING", "AZURE_BLOB_CONNECTION_STRING", "AZURE_QUEUE_CONNECTION_STRING",
    "AZURE_QUEUE_ACCOUNT_URL", "AZURE_TABLE_ACCOUNT_URL", "AZURE_BLOB_ACCOUNT_URL", "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_STORAGE_KEY", "AZURE_STORAGE_SAS_TOKEN", "REDIS_PASSWORD", "WORKER_SHARED_SECRET",
)


def forbidden_environment() -> list[str]:
    """The names of the credential settings that are set, for the start-up refusal (never their values)."""
    return [name for name in STORAGE_ENV_NAMES if env_str(name)]


_override: object | None = None


@contextlib.contextmanager
def override_blob_client(client: object):
    """Make the factory return ``client`` for a while. For the offload conformance kit only: it lets a handler that calls the
    factory directly be checked against the kit's scope-enforcing broker instead of a real storage client."""
    global _override
    previous, _override = _override, client
    try:
        yield
    finally:
        _override = previous


def worker_blob_client():
    """The blob client for this process."""
    if _override is not None:
        return _override
    context = get_assigned_context()
    if context is not None:
        from cvf_core.worker.artifacts.brokered import BrokeredBlobClient

        return BrokeredBlobClient(context)
    from cvf_core.blob import build_blob_client
    from cvf_core.settings import load_worker_settings

    return build_blob_client(load_worker_settings())


__all__ = ["STORAGE_ENV_NAMES", "forbidden_environment", "override_blob_client", "worker_blob_client"]

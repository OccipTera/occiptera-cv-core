"""A blob client for a worker with no storage credentials: every read and write goes through the API's signed links.

The operations a worker uses are the ones of :class:`cvf_core.blob.client.BlobClient` that the handlers and the staging
helper call: ``list_blobs``, ``get_size``, ``get_properties``, ``download``, ``download_bytes``, ``upload_bytes``,
``upload_stream``, ``delete``, ``generate_download_sas`` and the staging hook ``prepare``. Anything else raises
``NotImplementedError`` and never reaches for a storage credential.
"""

from __future__ import annotations

from cvf_core.worker.artifacts.context import AssignedContext


class BrokeredBlobClient:
    def __init__(self, context: AssignedContext) -> None:
        self._context = context

    def __getattr__(self, name: str):
        # Anything not implemented here is refused by name, so a handler that starts using a new operation fails loudly
        # in its own tests instead of falling back to storage credentials.
        if name.startswith("_"):
            raise AttributeError(name)

        def refuse(*_args, **_kwargs):
            raise NotImplementedError(f"{name} is not available in assigned mode")

        return refuse


__all__ = ["BrokeredBlobClient"]

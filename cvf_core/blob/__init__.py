"""Azure Blob Storage layer (leaf package).

Holds the single :class:`BlobClient` (the only place the Azure Blob SDK is
touched), the key layout (:mod:`cvf_core.blob.keys`), the local
:class:`StagingArea` (blob -> local file for the GPU workers).

This is a **leaf** package (like ``cache/``) — it imports only ``config`` and
never ``services`` or ``config.container`` — so it cannot create a circular
import through the DI container.
"""

from __future__ import annotations

from cvf_core.blob.client import (
    BlobClient,
    BlobModifiedError,
    BlobRangeError,
    BlobStorageError,
    RangeStream,
)
from cvf_core.blob.staging import StagingArea, StagingLimitExceeded
from cvf_core.settings import HasBlobSettings


def build_blob_client(settings: HasBlobSettings) -> BlobClient:
    """Construct the real blob client from settings."""
    return BlobClient(settings.blob)


__all__ = [
    "BlobModifiedError",
    "BlobRangeError",
    "RangeStream",
    "BlobClient",
    "BlobStorageError",
    "StagingArea",
    "StagingLimitExceeded",
    "build_blob_client",
]

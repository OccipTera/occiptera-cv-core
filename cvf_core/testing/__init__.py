"""Test doubles for storage, shared by every repository's tests (never imported by production code)."""

from cvf_core.testing.blob import FakeBlobClient

__all__ = ["FakeBlobClient"]

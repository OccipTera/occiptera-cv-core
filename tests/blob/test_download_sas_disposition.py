"""A download link can carry a content disposition and type (``rscd`` and ``rsct``) on both signing paths."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest
from azure.storage.blob import UserDelegationKey

from cvf_core.blob.client import BlobClient

KEY = "dGVzdGtleXRlc3RrZXl0ZXN0a2V5dGVzdGtleXRlc3RrZXk="
DISPOSITION = 'attachment; filename="yolo26n-train-1.pt"'


def make(account_key: str | None):
    client = object.__new__(BlobClient)
    blob = SimpleNamespace(url="https://acct.blob.core.windows.net/training-artifacts/train-1/models/best.pt")
    container = SimpleNamespace(get_blob_client=lambda key: blob)
    client._service_client = SimpleNamespace(
        account_name="acct", credential=SimpleNamespace(account_key=account_key), url="https://acct.blob.core.windows.net"
    )
    client._settings = SimpleNamespace(signed_url_ttl_seconds=300, public_account_url=None)
    client._container = lambda name: container
    if account_key is None:
        now = datetime.now(UTC)
        delegation = UserDelegationKey()
        delegation.signed_oid, delegation.signed_tid = "oid", "tid"
        delegation.signed_start, delegation.signed_expiry = now - timedelta(minutes=5), now + timedelta(hours=2)
        delegation.signed_service, delegation.signed_version = "b", "2023-11-03"
        delegation.value = KEY
        client._delegation_key = lambda expiry: delegation
    return client


@pytest.mark.parametrize("account_key", [KEY, None], ids=["account-key", "user-delegation"])
def test_link_carries_disposition_and_type_when_asked(account_key):
    client = make(account_key)
    link = client.generate_download_sas(
        "training-artifacts", "train-1/models/best.pt", content_disposition=DISPOSITION, content_type="application/octet-stream"
    )
    query = parse_qs(urlparse(link).query)
    assert query["rscd"] == [DISPOSITION] and query["rsct"] == ["application/octet-stream"]


@pytest.mark.parametrize("account_key", [KEY, None], ids=["account-key", "user-delegation"])
def test_link_carries_neither_when_not_asked(account_key):
    query = parse_qs(urlparse(make(account_key).generate_download_sas("training-artifacts", "train-1/models/best.pt")).query)
    assert "rscd" not in query and "rsct" not in query and "sig" in query

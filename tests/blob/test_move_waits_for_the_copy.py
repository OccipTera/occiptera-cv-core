"""``BlobClient.move`` and ``copy`` finish when the server-side copy has finished (bug #116).

The SDK's blob properties have no ``copy_status``: the status is ``props.copy.status``. The properties here are the SDK's own
class, so a wrong attribute name fails. The clients are fakes; no storage is involved.
"""

import pytest
from azure.storage.blob import BlobProperties

from cvf_core.blob import BlobClient, BlobStorageError
from cvf_core.settings.tunables import reset_tunables_cache


def _props(status):
    props = BlobProperties()
    props.copy.status = status
    return props


class Blob:
    def __init__(self, started, statuses):
        self.url = "https://example.invalid/c/k"
        self._started, self._statuses, self.polls = started, list(statuses), 0

    def start_copy_from_url(self, url):
        return self._started

    def get_blob_properties(self):
        self.polls += 1
        return _props(self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0])


class Container:
    def __init__(self, dest):
        self.dest = dest

    def get_blob_client(self, key):
        return self.dest if key == "dest" else Blob({}, [])


@pytest.fixture()
def storage(monkeypatch):
    monkeypatch.setenv("BLOB_COPY_TIMEOUT_SECONDS", "10")
    reset_tunables_cache()
    yield
    reset_tunables_cache()


def _client(dest):
    client = object.__new__(BlobClient)
    deleted = []
    client._container = lambda name: Container(dest)  # type: ignore[method-assign]
    client._execute = lambda op, context: op()  # type: ignore[method-assign]
    client.exists = lambda container, key: True  # type: ignore[method-assign]
    client.delete = lambda container, key: deleted.append((container, key)) or True  # type: ignore[method-assign]
    return client, deleted


def test_a_move_whose_start_answer_says_success_finishes_at_once_and_removes_the_source(storage):
    dest = Blob({"copy_status": "success"}, ["pending"])
    client, deleted = _client(dest)
    assert client.move("c", "src", "dest") is True
    assert dest.polls == 0 and deleted == [("c", "src")]


def test_a_move_follows_props_copy_status_until_success(storage, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    dest = Blob({"copy_status": "pending"}, ["pending", "pending", "success"])
    client, deleted = _client(dest)
    assert client.move("c", "src", "dest") is True
    assert dest.polls == 3 and deleted == [("c", "src")]


@pytest.mark.parametrize("status", ["failed", "aborted"])
def test_a_failed_copy_raises_and_keeps_the_source(storage, monkeypatch, status):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    dest = Blob({"copy_status": "pending"}, [status])
    client, deleted = _client(dest)
    with pytest.raises(BlobStorageError):
        client.move("c", "src", "dest")
    assert deleted == []


def test_a_copy_that_never_finishes_times_out_and_keeps_the_source(storage, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    dest = Blob({"copy_status": "pending"}, ["pending"])
    client, deleted = _client(dest)
    with pytest.raises(BlobStorageError):
        client.move("c", "src", "dest")
    assert deleted == []


def test_copy_uses_the_same_wait(storage, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    dest = Blob({"copy_status": "pending"}, ["pending", "success"])
    client, _ = _client(dest)
    client.copy("c", "src", "c", "dest")
    assert dest.polls == 2

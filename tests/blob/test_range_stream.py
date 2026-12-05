"""``open_range_stream``: one storage call per stream, in the real client and in the fake."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from azure.core import MatchConditions
from azure.core.exceptions import ResourceModifiedError, ResourceNotFoundError

from cvf_core.blob import BlobClient, BlobModifiedError, BlobRangeError, BlobStorageError, keys
from cvf_core.testing import FakeBlobClient

DATA = bytes(range(256)) * 40  # 10240 bytes
WHEN = datetime(2026, 1, 2, tzinfo=timezone.utc)


class Downloader:
    """What ``download_blob`` returns, as far as the client uses it."""

    def __init__(self, offset, length, pieces=4096, fail=None, short=0):
        self.data = DATA[offset:offset + length]
        self.size = len(self.data)
        self.properties = SimpleNamespace(
            content_range=f"bytes {offset}-{offset + length - 1}/{len(DATA)}", etag='"abc"', last_modified=WHEN,
        )
        self.pieces, self.fail, self.short = pieces, fail, short

    def chunks(self):
        sent = self.data[: len(self.data) - self.short]
        for start in range(0, len(sent), self.pieces):
            yield sent[start:start + self.pieces]
            if self.fail:
                raise self.fail


class Container:
    def __init__(self, error=None, **downloader):
        self.calls, self.error, self.downloader = [], error, downloader

    def get_blob_client(self, key):
        return self

    def download_blob(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return Downloader(kwargs["offset"], kwargs["length"], **self.downloader)


def real_client(container) -> BlobClient:
    client = BlobClient.__new__(BlobClient)
    client._retry_max, client._retry_backoff = 1, 0.0
    client._containers = {"videos": container}
    return client


def http_error(kind, status, headers=None):
    error = kind(message="x")
    error.status_code = status
    error.response = SimpleNamespace(headers=headers or {})
    return error


def test_one_call_gives_the_facts_and_the_bytes():
    container = Container()
    stream = real_client(container).open_range_stream("videos", "k", 100, 6000, chunk_size=1000)
    assert (stream.size, stream.offset, stream.length, stream.etag, stream.last_modified) == (10240, 100, 6000, "abc", WHEN)
    pieces = list(stream)
    assert b"".join(pieces) == DATA[100:6100]
    assert max(map(len, pieces)) <= 1000
    assert container.calls == [{"offset": 100, "length": 6000}]


def test_a_range_past_the_end_is_cut_to_the_blob():
    stream = real_client(Container()).open_range_stream("videos", "k", 10000, 8_000_000)
    assert (stream.size, stream.length) == (10240, 240)
    assert b"".join(stream) == DATA[10000:]


def test_an_etag_makes_the_read_conditional():
    container = Container()
    real_client(container).open_range_stream("videos", "k", 0, 10, etag="abc")
    assert container.calls == [{"offset": 0, "length": 10, "etag": '"abc"', "match_condition": MatchConditions.IfNotModified}]


def test_storage_errors_keep_the_module_contract():
    cases = [
        (http_error(ResourceNotFoundError, 404), FileNotFoundError),
        (http_error(ResourceModifiedError, 412), BlobModifiedError),
        (http_error(ResourceModifiedError, 403), BlobStorageError),
    ]
    for error, expected in cases:
        with pytest.raises(expected):
            real_client(Container(error=error)).open_range_stream("videos", "k", 0, 10, etag="abc")
    past = http_error(ResourceModifiedError, 416, {"Content-Range": "bytes */10240"})
    with pytest.raises(BlobRangeError) as raised:
        real_client(Container(error=past)).open_range_stream("videos", "k", 20000, 10)
    assert raised.value.size == 10240


def test_a_failure_while_reading_is_a_storage_error():
    for fail, expected in (
        (ConnectionError("gone"), BlobStorageError),
        (http_error(ResourceModifiedError, 412), BlobModifiedError),
    ):
        stream = real_client(Container(fail=fail)).open_range_stream("videos", "k", 0, 9000)
        with pytest.raises(expected):
            list(stream)
    with pytest.raises(BlobStorageError, match="bytes"):
        list(real_client(Container(short=5)).open_range_stream("videos", "k", 0, 9000))


@pytest.mark.parametrize("offset, length, chunk", [(-1, 1, 1), (0, 0, 1), (0, 1, 0)])
def test_bad_arguments_make_no_call(tmp_path, offset, length, chunk):
    container, fake = Container(), FakeBlobClient(tmp_path)
    for client in (real_client(container), fake):
        with pytest.raises(ValueError):
            client.open_range_stream("videos", "k", offset, length, chunk_size=chunk)
    assert container.calls == [] and fake.calls == []


def test_the_fake_streams_with_one_call(tmp_path):
    fake = FakeBlobClient(tmp_path)
    fake.upload_bytes(DATA, "videos", "j/v.mp4")
    etag = fake.get_properties("videos", "j/v.mp4")["etag"]
    fake.calls.clear()
    stream = fake.open_range_stream("videos", "j/v.mp4", 10, 5000, chunk_size=2048, etag=f'"{etag}"')
    assert (stream.size, stream.offset, stream.length, stream.etag) == (10240, 10, 5000, etag)
    assert stream.last_modified.tzinfo is not None
    assert [len(piece) for piece in stream] == [2048, 2048, 904]
    assert fake.calls == ["open_range_stream videos/j/v.mp4"]


def test_the_fake_has_the_same_errors(tmp_path):
    fake = FakeBlobClient(tmp_path)
    fake.upload_bytes(b"abc", "videos", "v")
    with pytest.raises(FileNotFoundError):
        fake.open_range_stream("videos", "missing", 0, 1)
    with pytest.raises(BlobModifiedError):
        fake.open_range_stream("videos", "v", 0, 1, etag="other")
    with pytest.raises(BlobRangeError) as raised:
        fake.open_range_stream("videos", "v", 3, 1)
    assert raised.value.size == 3
    fake.healthy = False
    with pytest.raises(BlobStorageError):
        fake.open_range_stream("videos", "v", 0, 1)


def test_the_new_keys():
    assert keys.frame_table_key("1001", "a.mp4") == "1001/a.mp4.frames.json.gz"
    assert keys.playback_copy_key("1001", "a.mp4") == "1001/a.mp4.playback.mp4"

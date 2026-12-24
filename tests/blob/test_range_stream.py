"""``open_range_stream``: one storage call per stream, in the real client and in the fake."""

import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from cvf_core.blob import BlobClient, BlobModifiedError, BlobRangeError, BlobStorageError, keys
from cvf_core.testing import FakeBlobClient

DATA = bytes(range(256)) * 40  # 10240 bytes
WHEN = datetime(2026, 1, 2, tzinfo=timezone.utc)


class Storage(ThreadingHTTPServer):
    """A local stand-in for the blob service's GET, so the real SDK pipeline runs (auth, errors, streaming)."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.requests: list[dict] = []
        self.status, self.content_range, self.short, self.gate = 206, None, 0, None

    def handle_error(self, request, client_address):
        pass  # a client that stops reading is part of the tests


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        server = self.server
        headers = {name.lower(): value for name, value in self.headers.items()}
        server.requests.append(headers)
        first, last = map(int, headers["x-ms-range"].removeprefix("bytes=").split("-"))
        last = min(last, len(DATA) - 1)
        if server.status != 206:
            self.send_response(server.status)
            if server.status == 416:
                self.send_header("Content-Range", f"bytes */{len(DATA)}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = DATA[first:last + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Range", server.content_range or f"bytes {first}-{last}/{len(DATA)}")
        self.send_header("Content-Encoding", "gzip")  # stored bytes must come through undecoded
        self.send_header("ETag", '"abc"')
        self.send_header("Last-Modified", "Fri, 02 Jan 2026 00:00:00 GMT")
        self.end_headers()
        body = body[: len(body) - server.short]
        if server.gate is None:
            self.wfile.write(body)
            return
        self.wfile.write(body[: len(body) // 2])
        self.wfile.flush()
        server.released = server.gate.wait(10)
        self.wfile.write(body[len(body) // 2:])


@pytest.fixture
def storage():
    server = Storage()
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def real_client(storage) -> BlobClient:
    return BlobClient(SimpleNamespace(
        auth_mode="connection_string", retry_max_attempts=1, retry_backoff_seconds=0.0,
        connection_string=("DefaultEndpointsProtocol=http;AccountName=dev;AccountKey=a2V5;"
                           f"BlobEndpoint=http://127.0.0.1:{storage.server_port}/dev;"),
    ))


def test_one_get_gives_the_facts_and_the_bytes(storage):
    stream = real_client(storage).open_range_stream("videos", "k", 100, 6000, chunk_size=1000)
    assert (stream.size, stream.offset, stream.length, stream.etag, stream.last_modified) == (10240, 100, 6000, "abc", WHEN)
    pieces = list(stream)
    assert b"".join(pieces) == DATA[100:6100]
    assert max(map(len, pieces)) <= 1000
    [request] = storage.requests
    assert request["x-ms-range"] == "bytes=100-6099"
    assert request["authorization"].startswith("SharedKey dev:")
    assert "if-match" not in request


def test_the_first_bytes_arrive_before_storage_has_sent_the_rest(storage, monkeypatch):
    monkeypatch.setattr("cvf_core.blob.client._CONNECTION_BLOCK_BYTES", 1024)
    storage.gate = threading.Event()
    pieces = iter(real_client(storage).open_range_stream("videos", "k", 0, 8000))
    first = next(pieces)  # the server is still holding back the second half
    storage.gate.set()
    assert first + b"".join(pieces) == DATA[:8000]
    assert storage.released and len(first) == 1024


def test_a_range_past_the_end_is_cut_to_the_blob(storage):
    stream = real_client(storage).open_range_stream("videos", "k", 10000, 8_000_000)
    assert (stream.size, stream.length) == (10240, 240)
    assert b"".join(stream) == DATA[10000:]


@pytest.mark.parametrize("etag", ["abc", '"abc"'])
def test_an_etag_makes_the_read_conditional(storage, etag):
    list(real_client(storage).open_range_stream("videos", "k", 0, 10, etag=etag))
    assert [request["if-match"] for request in storage.requests] == ['"abc"']


@pytest.mark.parametrize("status, expected", [
    (404, FileNotFoundError), (412, BlobModifiedError), (403, BlobStorageError), (401, BlobStorageError),
])
def test_storage_errors_keep_the_module_contract(storage, status, expected):
    storage.status = status
    with pytest.raises(expected):
        real_client(storage).open_range_stream("videos", "k", 0, 10, etag="abc")
    assert len(storage.requests) == 1


def test_a_range_that_starts_past_the_end_says_the_size(storage):
    storage.status = 416
    with pytest.raises(BlobRangeError) as raised:
        real_client(storage).open_range_stream("videos", "k", 20000, 10)
    assert raised.value.size == 10240


@pytest.mark.parametrize("content_range", ["nonsense", "bytes 5-9/10240", "bytes 0-9/*"])
def test_an_answer_for_another_range_is_refused(storage, content_range):
    storage.content_range = content_range
    with pytest.raises(BlobStorageError, match="range asked for"):
        real_client(storage).open_range_stream("videos", "k", 0, 10)


def test_a_body_cut_short_is_a_storage_error(storage):
    storage.short = 5
    stream = real_client(storage).open_range_stream("videos", "k", 0, 9000)
    with pytest.raises(BlobStorageError):
        list(stream)


@pytest.mark.parametrize("offset, length, chunk", [(-1, 1, 1), (0, 0, 1), (0, 1, 0)])
def test_bad_arguments_make_no_call(tmp_path, storage, offset, length, chunk):
    fake = FakeBlobClient(tmp_path)
    for client in (real_client(storage), fake):
        with pytest.raises(ValueError):
            client.open_range_stream("videos", "k", offset, length, chunk_size=chunk)
    assert storage.requests == [] and fake.calls == []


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

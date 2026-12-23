"""The brokered blob client against the fake broker and the fake blob HTTP server.

Every operation of the client is covered, plus the failure modes the design calls out: retries on a 503, a size
mismatch, a 412 to ``BlobModifiedError``, a 403 ``worker.artifact_scope`` to a ``BlobStorageError`` that carries
none of the names, the token re-read on every call, and 16 threads at once through the real
:class:`cvf_core.blob.staging.StagingArea`.
"""

from __future__ import annotations

import io
import logging
from datetime import datetime, timedelta, timezone

import pytest

from cvf_core.blob.client import BlobModifiedError, BlobStorageError
from cvf_core.blob.staging import StagingArea
from cvf_core.settings import load_worker_settings
from cvf_core.settings.tunables import reset_tunables_cache
from cvf_core.testing.broker import FakeBlobServer, FakeBroker
from cvf_core.worker.artifacts.brokered import (
    PREPARE_BATCH_SIZE,
    BrokeredBlobClient,
    log_url,
)
from cvf_core.worker.artifacts.context import AssignedContext, TokenHolder

JOB_ID = "1001"
ATTEMPT_ID = "a1"


@pytest.fixture(autouse=True)
def worker_env(tmp_path, monkeypatch):
    # The brokered client reads the container names from the worker settings (no address, no credential).
    monkeypatch.setenv("WORKER_MODE", "assigned")
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    reset_tunables_cache()
    yield
    reset_tunables_cache()


@pytest.fixture
def env():
    """The fake blob server, the fake broker (scope: the job's video and dataset prefix) and the client."""
    blob = FakeBlobServer()
    scope = {
        "videos": {f"{JOB_ID}/"},
        "datasets": {f"{JOB_ID}/"},
    }
    holder = TokenHolder("t0")
    broker = FakeBroker(blob, scope, token=lambda: holder.get())
    with blob, broker:
        context = AssignedContext(api_url=broker.url, job_id=JOB_ID, attempt_id=ATTEMPT_ID, holder=holder)
        settings = load_worker_settings()
        client = BrokeredBlobClient(context)
        yield blob, broker, client, settings, holder


def test_log_url_strips_the_query_string():
    assert log_url("http://host:10000/devstoreaccount1/datasets/1001/m.png?sig=abc123&se=2026-01-01") == (
        "http://host:10000/devstoreaccount1/datasets/1001/m.png"
    )
    assert "sig=" not in log_url("https://a.blob.core.windows.net/c/k?sv=2&sig=secret")


def test_upload_and_download_bytes_roundtrip(env):
    blob, broker, client, settings, _ = env
    container = settings.blob.dataset_container
    written = client.upload_bytes(b"mask-data", container, f"{JOB_ID}/masks/000001_obj1.png", content_type="image/png")
    assert written == len(b"mask-data")
    assert blob.get("datasets", f"{JOB_ID}/masks/000001_obj1.png") == b"mask-data"
    assert blob.etag("datasets", f"{JOB_ID}/masks/000001_obj1.png") is not None
    assert client.download_bytes(container, f"{JOB_ID}/masks/000001_obj1.png") == b"mask-data"


def test_download_streams_to_file_and_returns_the_size(env, tmp_path):
    blob, _, client, settings, _ = env
    container = settings.blob.dataset_container
    data = b"v" * 100_000
    blob.put("datasets", f"{JOB_ID}/big.bin", data)
    dest = tmp_path / "out" / "big.bin"
    written = client.download(container, f"{JOB_ID}/big.bin", dest)
    assert written == len(data)
    assert dest.read_bytes() == data


def test_download_missing_blob_raises_file_not_found(env, tmp_path):
    _, _, client, settings, _ = env
    with pytest.raises(FileNotFoundError):
        client.download(settings.blob.dataset_container, f"{JOB_ID}/nope.bin", tmp_path / "nope.bin")


def test_download_etag_mismatch_raises_blob_modified_and_keeps_nothing(env, tmp_path):
    blob, _, client, settings, _ = env
    key = f"{JOB_ID}/video.mp4"
    blob.put("videos", key, b"old")
    etag = blob.etag("videos", key)
    blob.put("videos", key, b"new-video-bytes")  # replaced mid-run
    dest = tmp_path / "video.mp4"
    with pytest.raises(BlobModifiedError):
        client.download(settings.blob.video_container, key, dest, etag=etag)
    assert not dest.exists()


def test_download_etag_match_succeeds(env, tmp_path):
    blob, _, client, settings, _ = env
    key = f"{JOB_ID}/video.mp4"
    blob.put("videos", key, b"the-video")
    etag = blob.etag("videos", key)
    dest = tmp_path / "video.mp4"
    assert client.download(settings.blob.video_container, key, dest, etag=etag) == len(b"the-video")
    assert dest.read_bytes() == b"the-video"


def test_download_retries_on_503_then_succeeds(env, tmp_path, monkeypatch):
    blob, broker, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RETRY_BACKOFF_SECONDS", 0.01)
    key = f"{JOB_ID}/video.mp4"
    blob.put("videos", key, b"after-the-outage")
    blob.fail_next["GET"] = 2  # two 503s, then the real answer
    dest = tmp_path / "video.mp4"
    assert client.download(settings.blob.video_container, key, dest) == len(b"after-the-outage")
    assert dest.read_bytes() == b"after-the-outage"


def test_download_gives_up_after_three_retries(env, tmp_path, monkeypatch):
    blob, _, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RETRY_BACKOFF_SECONDS", 0.01)
    key = f"{JOB_ID}/video.mp4"
    blob.put("videos", key, b"data")
    blob.fail_next["GET"] = 10  # never recovers
    with pytest.raises(BlobStorageError, match="GET"):
        client.download(settings.blob.video_container, key, tmp_path / "video.mp4")


def test_download_size_mismatch_raises_and_keeps_nothing(env, tmp_path, monkeypatch):
    blob, _, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RETRY_BACKOFF_SECONDS", 0.01)
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/truncated.bin"
    blob.put("datasets", key, b"12345")

    # A server that lies about Content-Length: it promises 10 bytes and sends 5.
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class LyingHandler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self):
            # Promises 10 bytes, sends 5, then drops the connection: the client sees a short
            # body and must fail the download on the size check (after its bounded retries).
            data = b"12345"
            self.send_response(200)
            self.send_header("Content-Length", "10")
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
            self.close_connection = True

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), LyingHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        lying_url = f"http://127.0.0.1:{httpd.server_address[1]}"
        # Point the client's held link at the lying server.
        assert client._link_for(container, key, "read").startswith(blob.url)
        from cvf_core.worker.artifacts.brokered import _HeldLinks

        client._held["datasets"] = _HeldLinks("read", {key: f"{lying_url}/{key}?sig=x"}, None)
        dest = tmp_path / "truncated.bin"
        with pytest.raises(BlobStorageError, match="bytes"):
            client.download(container, key, dest)
        assert not dest.exists()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_large_blob_downloads_as_parallel_range_reads(env, tmp_path, monkeypatch):
    blob, _, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RANGE_DOWNLOAD_THRESHOLD", 1024)
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RANGE_READ_SIZE", 512)
    container = settings.blob.video_container
    key = f"{JOB_ID}/video.mp4"
    data = bytes(range(256)) * 12  # 3072 bytes -> six 512-byte ranges
    blob.put("videos", key, data)
    dest = tmp_path / "video.mp4"
    assert client.download(container, key, dest) == len(data)
    assert dest.read_bytes() == data
    ranged = [request for request in blob.requests if request.startswith("GET") and "sig=" in request]
    assert any(True for _ in ranged)  # the GETs went to the blob server
    # The ranged path issues one GET per range (plus the initial one that learned the size).
    assert len(ranged) >= 6


def test_upload_bytes_over_the_threshold_uses_blocks(env, monkeypatch):
    blob, _, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.BLOCK_UPLOAD_THRESHOLD", 64)
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.BLOCK_UPLOAD_SIZE", 32)
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/big.bin"
    data = bytes(range(256)) * 4  # 1024 bytes -> 32 full blocks of 32 + one partial
    written = client.upload_bytes(data, container, key, content_type="application/octet-stream")
    assert written == len(data)
    assert blob.get("datasets", key) == data
    put_requests = [request for request in blob.requests if request.startswith("PUT")]
    block_puts = [request for request in put_requests if "comp=block&" in request]
    list_puts = [request for request in put_requests if "comp=blocklist" in request]
    assert len(block_puts) == len(data) // 32 + (1 if len(data) % 32 else 0)
    assert len(list_puts) == 1
    # The blob keeps its own content type (the list body's XML type must not replace it), and the list carries no Put Blob header.
    assert blob.content_type("datasets", key) == "application/octet-stream"


def test_upload_stream_without_hint_uses_blocks_when_large(env, monkeypatch):
    blob, _, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.BLOCK_UPLOAD_THRESHOLD", 64)
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.BLOCK_UPLOAD_SIZE", 32)
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/stream.bin"
    data = b"s" * 100
    written = client.upload_stream(io.BytesIO(data), container, key)
    assert written == 100
    assert blob.get("datasets", key) == data


def test_delete_through_the_broker(env):
    blob, _, client, settings, _ = env
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/stale.png"
    blob.put("datasets", key, b"old")
    assert client.delete(container, key) is True
    assert blob.get("datasets", key) is None
    assert client.delete(container, key) is False


def test_list_blobs_pages_through_the_broker(env):
    blob, _, client, settings, _ = env
    container = settings.blob.dataset_container
    for i in range(1200):
        blob.put("datasets", f"{JOB_ID}/masks/{i:06d}_obj1.png", b"x")
    items = client.list_blobs(container, f"{JOB_ID}/")
    assert len(items) == 1200
    assert all(item["name"].startswith(f"{JOB_ID}/") for item in items)
    assert all(set(item) == {"name", "size", "last_modified"} for item in items)
    assert all(item["last_modified"] is not None for item in items)


def test_get_size_and_get_properties(env):
    blob, _, client, settings, _ = env
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/meta.json"
    blob.put("datasets", key, b"{}", content_type="application/json")
    assert client.get_size(container, key) == 2
    props = client.get_properties(container, key)
    assert props == {"size": 2, "etag": blob.etag("datasets", key), "content_type": "application/json"}
    assert client.get_size(container, f"{JOB_ID}/missing.json") is None
    assert client.get_properties(container, f"{JOB_ID}/missing.json") is None


def test_generate_download_sas_returns_a_working_read_link(env):
    blob, _, client, settings, _ = env
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/preview.png"
    blob.put("datasets", key, b"preview")
    link = client.generate_download_sas(container, key)
    assert link.startswith(blob.url)
    assert "sig=" in link
    # The link really reads the blob.
    import httpx

    assert httpx.get(link).read() == b"preview"


def test_out_of_scope_name_raises_blob_storage_error_without_the_name(env, tmp_path):
    blob, _, client, settings, _ = env
    container = settings.blob.dataset_container
    other_job = "9999/objects.json"
    blob.put("datasets", other_job, b"someone-elses-data")
    with pytest.raises(BlobStorageError) as excinfo:
        client.download_bytes(container, other_job)
    message = str(excinfo.value)
    assert "9999" not in message
    assert "objects.json" not in message
    with pytest.raises(BlobStorageError) as excinfo:
        client.upload_bytes(b"x", container, other_job)
    assert "9999" not in str(excinfo.value)


def test_unknown_container_raises_blob_storage_error(env):
    _, _, client, _, _ = env
    with pytest.raises(BlobStorageError, match="no brokered name"):
        client.download_bytes("some-other-container", "k")


def test_token_is_reread_on_every_broker_call(env):
    blob, broker, client, settings, holder = env
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/t1.bin"
    blob.put("datasets", key, b"one")
    assert client.download_bytes(container, key) == b"one"
    seen_before = len(broker._seen_tokens)
    holder.set("t1-rotated")
    assert client.download_bytes(container, key) == b"one"
    # Every broker call since the rotation carried the new token.
    assert all(token == "t1-rotated" for token in broker._seen_tokens[seen_before:])
    # And the old token was used before it.
    assert broker._seen_tokens[0] == "t0"


def test_expired_held_link_is_asked_for_again(env, monkeypatch):
    blob, _, client, settings, _ = env
    from datetime import datetime, timedelta, timezone

    container = settings.blob.dataset_container
    key = f"{JOB_ID}/expiring.bin"
    blob.put("datasets", key, b"data")
    client.prepare(container, [key], "read")
    # Age the held link past its expiry margin: the client must ask the broker for a fresh one.
    past = datetime.now(timezone.utc) - timedelta(seconds=120)
    client._held["datasets"].put(key, "http://127.0.0.1:1/dead?sig=old", past)
    assert client.download_bytes(container, key) == b"data"


def test_sixteen_threads_stage_and_publish_the_same_blobs(env, tmp_path, monkeypatch):
    blob, _, client, settings, _ = env
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    container = settings.blob.dataset_container
    prefix = f"{JOB_ID}/"
    files = {f"masks/{i:06d}_obj1.png": f"mask-{i}".encode() for i in range(64)}
    for name, data in files.items():
        blob.put("datasets", f"{prefix}{name}", data)

    staging = StagingArea(client, settings)
    dest = tmp_path / "stage"
    assert staging.stage_prefix(container, prefix, dest) == 64
    local = {
        path.relative_to(dest).as_posix(): path.read_bytes()
        for path in dest.rglob("*")
        if path.is_file()
    }
    assert local == files

    # And the other direction: publish a local directory (16 threads at once).
    source = tmp_path / "out"
    for relative, data in files.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    # The remote copies were written before the local ones (the stage leg above): the publish must upload.
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    for name, data in files.items():
        blob.put("datasets", f"{prefix}{name}", data, last_modified=past)
    uploaded = staging.publish_directory(container, prefix, source)
    assert uploaded == 64
    for name, data in files.items():
        assert blob.get("datasets", f"{prefix}{name}") == data


def test_prepare_batches_of_500_names_mean_24_broker_calls_not_12000(env):
    blob, broker, client, settings, _ = env
    container = settings.blob.dataset_container
    names = [f"{JOB_ID}/masks/{i:06d}_obj1.png" for i in range(12_000)]
    client.prepare(container, names, "write")
    write_calls = broker.calls.get("artifacts:write", 0)
    assert write_calls == 24  # 12,000 names / 500 per call
    assert PREPARE_BATCH_SIZE == 500


def test_unimplemented_operations_raise_and_never_build_a_storage_client(env):
    _, _, client, _, _ = env
    for name in (
        "exists", "download_range", "stage_block", "get_stored_blocks", "commit_block_list",
        "acquire_lock", "renew_lock", "release_lock", "copy", "move",
        "ensure_containers", "ensure_cors", "health_check", "delete_prefix",
        "generate_upload_sas",
    ):
        with pytest.raises(NotImplementedError, match="not available in assigned mode"):
            getattr(client, name)("a", "b")
    # The client holds no Azure SDK handle at all.
    assert not any("BlobServiceClient" in type(value).__name__ for value in vars(client).values())


def test_no_log_line_contains_a_signature(env, caplog):
    blob, _, client, settings, _ = env
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/logged.png"
    blob.put("datasets", key, b"payload")
    with caplog.at_level(logging.DEBUG, logger="cvf_core.worker.artifacts.brokered"):
        client.download_bytes(container, key)
        client.upload_bytes(b"payload-2", container, key)
        client.get_properties(container, key)
        client.delete(container, key)
    assert not any("sig=" in record.getMessage() for record in caplog.records)


def test_broker_call_retries_on_503_then_succeeds(env, monkeypatch):
    blob, broker, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RETRY_BACKOFF_SECONDS", 0.01)
    container = settings.blob.dataset_container
    key = f"{JOB_ID}/retry.bin"
    blob.put("datasets", key, b"ok")
    # Fail the broker's own answers twice (the client retries 5xx from the broker too).
    original = broker._handle

    state = {"fails": 2}

    def flaky(action, body):
        if state["fails"] > 0 and action == "artifacts:read":
            state["fails"] -= 1
            return 503, {"detail": "boom"}
        return original(action, body)

    broker._handle = flaky
    assert client.download_bytes(container, key) == b"ok"


def test_range_download_retries_on_503(env, tmp_path, monkeypatch):
    blob, _, client, settings, _ = env
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RANGE_DOWNLOAD_THRESHOLD", 1024)
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RANGE_READ_SIZE", 512)
    monkeypatch.setattr("cvf_core.worker.artifacts.brokered.RETRY_BACKOFF_SECONDS", 0.01)
    key = f"{JOB_ID}/video.mp4"
    data = bytes(range(256)) * 12
    blob.put("videos", key, data)
    blob.fail_next["GET"] = 1  # one range read hits a 503 and is retried
    dest = tmp_path / "video.mp4"
    assert client.download(settings.blob.video_container, key, dest) == len(data)
    assert dest.read_bytes() == data

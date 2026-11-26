"""Parallel, batched staging: stage_prefix and publish_directory move blobs on a
bounded thread pool and announce the names they will move via an optional
client ``prepare`` hook (the brokered client asks the broker for links in
batches of 500)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from cvf_core.blob.client import BlobStorageError
from cvf_core.blob.staging import StagingArea
from cvf_core.settings import load_worker_settings
from cvf_core.settings.tunables import reset_tunables_cache
from cvf_core.testing.blob import FakeBlobClient

PREFIX = "job-1/"


@pytest.fixture(autouse=True)
def worker_env(tmp_path, monkeypatch):
    # load_worker_settings needs a blob connection and a scratch dir.
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    reset_tunables_cache()
    yield
    reset_tunables_cache()


def _seed_remote(blob_client, container: str, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        blob_client.upload_bytes(data, container, name)


def _read_all(blob_client, container: str, prefix: str) -> dict[str, bytes]:
    return {
        item["name"]: blob_client.download_bytes(container, item["name"])
        for item in blob_client.list_blobs(container, prefix)
    }


class RecordingClient:
    """A FakeBlobClient that records every transfer and prepare call, in order."""

    def __init__(self, root: Path, fail_names: set[str] = ()) -> None:
        self.inner = FakeBlobClient(root)
        self.events: list[tuple[str, str]] = []
        self.prepare_calls: list[tuple[str, list[str], str]] = []
        self.fail_names = set(fail_names)

    def prepare(self, container: str, names: list[str], mode: str) -> None:
        self.prepare_calls.append((container, list(names), mode))

    def _record(self, op: str, name: str) -> None:
        self.events.append((op, name))
        if name in self.fail_names:
            raise BlobStorageError(f"{op} {name}: forced failure (test)")

    def upload_stream(self, stream, container, key, content_type=None, size_hint=None) -> int:
        data = stream.read()
        self._record("upload", key)
        return self.inner.upload_bytes(data, container, key, content_type=content_type)

    def download(self, container, key, dest, *, etag=None) -> int:
        self._record("download", key)
        return self.inner.download(container, key, dest, etag=etag)

    def delete(self, container, key) -> bool:
        self._record("delete", key)
        return self.inner.delete(container, key)

    def list_blobs(self, container, prefix=""):
        return self.inner.list_blobs(container, prefix)

    def upload_bytes(self, data, container, key, content_type=None) -> int:
        return self.inner.upload_bytes(data, container, key, content_type=content_type)

    def download_bytes(self, container, key) -> bytes:
        return self.inner.download_bytes(container, key)

    def get_size(self, container, key):
        return self.inner.get_size(container, key)

    def ensure_containers(self, names) -> None:
        self.inner.ensure_containers(names)


def _make_env(tmp_path: Path, monkeypatch, name: str) -> tuple[StagingArea, FakeBlobClient]:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / f"uploads-{name}"))
    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    settings = load_worker_settings()
    blob_client = FakeBlobClient(tmp_path / f"blob-{name}")
    blob_client.ensure_containers((settings.blob.dataset_container,))
    return StagingArea(blob_client, settings), blob_client


def test_stage_prefix_same_blobs_at_concurrency_1_and_16(tmp_path, monkeypatch):
    files = {f"{PREFIX}masks/{i:06d}_obj1.png": f"mask-{i}".encode() for i in range(40)}
    for concurrency in (1, 16):
        monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", str(concurrency))
        reset_tunables_cache()
        staging, blob_client = _make_env(tmp_path, monkeypatch, f"stage-{concurrency}")
        settings = staging._settings
        _seed_remote(blob_client, settings.blob.dataset_container, files)
        dest = tmp_path / f"stage-{concurrency}"
        count = staging.stage_prefix(settings.blob.dataset_container, PREFIX, dest)
        assert count == 40
        local = {
            path.relative_to(dest).as_posix(): path.read_bytes()
            for path in dest.rglob("*")
            if path.is_file()
        }
        assert local == {name[len(PREFIX):]: data for name, data in files.items()}


def test_publish_directory_same_blobs_at_concurrency_1_and_16(tmp_path, monkeypatch):
    local_files = {f"masks/{i:06d}_obj1.png": f"mask-{i}".encode() for i in range(40)}
    for concurrency in (1, 16):
        monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", str(concurrency))
        reset_tunables_cache()
        root = tmp_path / f"work-{concurrency}"
        blob_root = tmp_path / f"blob-{concurrency}"
        monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / f"uploads-{concurrency}"))
        settings = load_worker_settings()
        client = FakeBlobClient(blob_root)
        client.ensure_containers((settings.blob.dataset_container,))
        staging = StagingArea(client, settings)
        source = root / "out"
        for relative, data in local_files.items():
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        uploaded = staging.publish_directory(settings.blob.dataset_container, PREFIX, source)
        assert uploaded == 40
        assert _read_all(client, settings.blob.dataset_container, PREFIX) == {
            f"{PREFIX}{relative}": data for relative, data in local_files.items()
        }


def test_publish_directory_deletes_finish_before_any_upload(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    client = RecordingClient(tmp_path / "blob")
    client.ensure_containers((settings.blob.dataset_container,))
    # Stale blobs remotely, plus one file that exists both sides.
    _seed_remote(
        client.inner,
        settings.blob.dataset_container,
        {
            f"{PREFIX}stale/000000_obj1.png": b"old",
            f"{PREFIX}stale/000001_obj1.png": b"old",
            f"{PREFIX}masks/000000_obj1.png": b"same-size-but-older",
        },
    )
    source = tmp_path / "out"
    (source / "masks").mkdir(parents=True)
    (source / "masks" / "000000_obj1.png").write_bytes(b"new-content")
    (source / "masks" / "000001_obj1.png").write_bytes(b"mask-1")

    staging = StagingArea(client, settings)
    uploaded = staging.publish_directory(settings.blob.dataset_container, PREFIX, source)
    assert uploaded == 2

    ops = [op for op, _ in client.events]
    assert ops.count("delete") == 2
    assert ops.count("upload") == 2
    # Every delete precedes every upload, whatever the thread scheduling.
    assert max(i for i, op in enumerate(ops) if op == "delete") < min(
        i for i, op in enumerate(ops) if op == "upload"
    )
    remaining = {item["name"] for item in client.inner.list_blobs(settings.blob.dataset_container, PREFIX)}
    assert remaining == {f"{PREFIX}masks/000000_obj1.png", f"{PREFIX}masks/000001_obj1.png"}


def test_stage_prefix_one_failing_download_fails_the_call(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    failing = f"{PREFIX}masks/000002_obj1.png"
    client = RecordingClient(tmp_path / "blob", fail_names={failing})
    client.ensure_containers((settings.blob.dataset_container,))
    _seed_remote(
        client.inner,
        settings.blob.dataset_container,
        {f"{PREFIX}masks/{i:06d}_obj1.png": f"mask-{i}".encode() for i in range(20)},
    )
    staging = StagingArea(client, settings)
    with pytest.raises(BlobStorageError, match="forced failure"):
        staging.stage_prefix(settings.blob.dataset_container, PREFIX, tmp_path / "stage")


def test_publish_directory_one_failing_upload_fails_the_call(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    failing = f"{PREFIX}masks/000002_obj1.png"
    client = RecordingClient(tmp_path / "blob", fail_names={failing})
    client.ensure_containers((settings.blob.dataset_container,))
    source = tmp_path / "out"
    for i in range(20):
        (source / "masks").mkdir(parents=True, exist_ok=True)
        (source / "masks" / f"{i:06d}_obj1.png").write_bytes(f"mask-{i}".encode())
    staging = StagingArea(client, settings)
    with pytest.raises(BlobStorageError, match="forced failure"):
        staging.publish_directory(settings.blob.dataset_container, PREFIX, source)


def test_stage_prefix_announces_names_in_batches_of_500(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    client = RecordingClient(tmp_path / "blob")
    client.ensure_containers((settings.blob.dataset_container,))
    _seed_remote(
        client.inner,
        settings.blob.dataset_container,
        {f"{PREFIX}masks/{i:06d}_obj1.png": b"x" for i in range(1200)},
    )
    staging = StagingArea(client, settings)
    staging.stage_prefix(settings.blob.dataset_container, PREFIX, tmp_path / "stage")
    assert len(client.prepare_calls) == 3  # 1200 names -> 500 + 500 + 200
    sizes = [len(names) for _, names, _ in client.prepare_calls]
    assert sizes == [500, 500, 200]
    assert all(container == settings.blob.dataset_container for container, _, _ in client.prepare_calls)
    assert all(mode == "read" for _, _, mode in client.prepare_calls)
    announced = [name for _, names, _ in client.prepare_calls for name in names]
    assert len(announced) == 1200
    assert len(set(announced)) == 1200


def test_publish_directory_announces_deletes_then_writes_in_batches_of_500(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    client = RecordingClient(tmp_path / "blob")
    client.ensure_containers((settings.blob.dataset_container,))
    _seed_remote(
        client.inner,
        settings.blob.dataset_container,
        {f"{PREFIX}stale/{i:06d}.png": b"old" for i in range(600)},
    )
    source = tmp_path / "out"
    for i in range(700):
        (source / "masks").mkdir(parents=True, exist_ok=True)
        (source / "masks" / f"{i:06d}_obj1.png").write_bytes(b"x")
    staging = StagingArea(client, settings)
    staging.publish_directory(settings.blob.dataset_container, PREFIX, source)
    modes = [mode for _, _, mode in client.prepare_calls]
    # Deletes are announced (read) before the writes (write).
    assert modes == ["read", "read", "write", "write"]
    by_mode: dict[str, list[int]] = {"read": [], "write": []}
    for _, names, mode in client.prepare_calls:
        by_mode[mode].append(len(names))
    assert by_mode["read"] == [500, 100]  # 600 stale blobs
    assert by_mode["write"] == [500, 200]  # 700 uploads


def test_client_without_prepare_is_not_announced_to(tmp_path, monkeypatch):
    # The real BlobClient has no prepare attribute; staging must just work.
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    client = FakeBlobClient(tmp_path / "blob")
    client.ensure_containers((settings.blob.dataset_container,))
    _seed_remote(client, settings.blob.dataset_container, {f"{PREFIX}masks/000000_obj1.png": b"x"})
    staging = StagingArea(client, settings)
    assert staging.stage_prefix(settings.blob.dataset_container, PREFIX, tmp_path / "stage") == 1


def test_concurrency_1_behaves_serially(tmp_path, monkeypatch):
    # With one worker the transfers run one at a time in list order.
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "1")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    client = RecordingClient(tmp_path / "blob")
    client.ensure_containers((settings.blob.dataset_container,))
    _seed_remote(
        client.inner,
        settings.blob.dataset_container,
        {f"{PREFIX}masks/{i:06d}_obj1.png": b"x" for i in range(10)},
    )
    staging = StagingArea(client, settings)
    staging.stage_prefix(settings.blob.dataset_container, PREFIX, tmp_path / "stage")
    ops = [op for op, _ in client.events]
    assert ops == ["download"] * 10


@pytest.mark.slow
def test_publish_twelve_thousand_files_under_60s_with_50ms_latency(tmp_path, monkeypatch):
    # Performance guard: a 12,000-mask publish against a 50 ms-per-call store
    # must finish in under a minute (serial would take ~10 minutes).
    monkeypatch.setenv("STAGING_TRANSFER_CONCURRENCY", "16")
    reset_tunables_cache()
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    settings = load_worker_settings()
    client = FakeBlobClient(tmp_path / "blob", latency_seconds=0.05)
    client.ensure_containers((settings.blob.dataset_container,))
    source = tmp_path / "out"
    (source / "masks").mkdir(parents=True)
    for i in range(12_000):
        (source / "masks" / f"{i:06d}_obj1.png").write_bytes(b"x" * 32)
    staging = StagingArea(client, settings)
    started = time.monotonic()
    uploaded = staging.publish_directory(settings.blob.dataset_container, PREFIX, source)
    elapsed = time.monotonic() - started
    assert uploaded == 12_000
    assert elapsed < 60.0, f"publish took {elapsed:.1f}s"

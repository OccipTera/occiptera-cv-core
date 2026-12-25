"""Staging limits: stage_prefix refuses an over-size prefix before it downloads,
deletes or writes anything; stage_dataset takes the limits from the tunables."""

from __future__ import annotations

from pathlib import Path

import pytest

from cvf_core.blob import StagingLimitExceeded
from cvf_core.blob.staging import StagingArea
from cvf_core.settings import load_worker_settings
from cvf_core.settings.tunables import get_tunables, reset_tunables_cache
from cvf_core.testing.blob import FakeBlobClient

PREFIX = "job-1/"


class CountingClient(FakeBlobClient):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.downloads: list[str] = []
        self.prepares: list[list[str]] = []

    def download(self, container, key, dest, *, etag=None) -> int:
        self.downloads.append(key)
        return super().download(container, key, dest, etag=etag)

    def prepare(self, container, names, mode) -> None:
        self.prepares.append(list(names))


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    reset_tunables_cache()
    yield
    reset_tunables_cache()


def _make(tmp_path: Path, files: dict[str, bytes]) -> tuple[StagingArea, CountingClient, str]:
    settings = load_worker_settings()
    client = CountingClient(tmp_path / "blob")
    container = settings.blob.dataset_container
    client.ensure_containers((container,))
    for name, data in files.items():
        client.upload_bytes(data, container, name)
    return StagingArea(client, settings), client, container


FILES = {f"{PREFIX}masks/{i}.png": b"x" * 10 for i in range(5)}  # 5 files, 50 bytes


def _local(dest: Path) -> dict[str, bytes]:
    return {p.relative_to(dest).as_posix(): p.read_bytes() for p in dest.rglob("*") if p.is_file()}


def test_over_max_bytes_raises_before_any_transfer(tmp_path):
    staging, client, container = _make(tmp_path, FILES)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "keep.txt").write_bytes(b"mine")
    with pytest.raises(StagingLimitExceeded) as info:
        staging.stage_prefix(container, PREFIX, dest, max_bytes=49)
    assert info.value.total_bytes == 50 and info.value.file_count == 5
    assert info.value.max_bytes == 49
    assert "bytes" in str(info.value)
    assert not isinstance(info.value, ValueError)
    assert client.downloads == [] and client.prepares == []
    assert _local(dest) == {"keep.txt": b"mine"}


def test_over_max_files_raises_before_any_transfer(tmp_path):
    staging, client, container = _make(tmp_path, FILES)
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "keep.txt").write_bytes(b"mine")
    with pytest.raises(StagingLimitExceeded) as info:
        staging.stage_prefix(container, PREFIX, dest, max_files=4)
    assert info.value.max_files == 4 and "files" in str(info.value)
    assert client.downloads == [] and client.prepares == []
    assert _local(dest) == {"keep.txt": b"mine"}


def test_within_limits_equals_no_limits(tmp_path):
    staging, _, container = _make(tmp_path, FILES)
    limited = tmp_path / "limited"
    unlimited = tmp_path / "unlimited"
    assert staging.stage_prefix(container, PREFIX, limited, max_bytes=50, max_files=5) == 5
    assert staging.stage_prefix(container, PREFIX, unlimited) == 5
    assert _local(limited) == _local(unlimited) and len(_local(limited)) == 5


def test_zero_and_none_mean_unlimited(tmp_path):
    staging, _, container = _make(tmp_path, FILES)
    assert staging.stage_prefix(container, PREFIX, tmp_path / "a", max_bytes=0, max_files=0) == 5
    assert staging.stage_prefix(container, PREFIX, tmp_path / "b", max_bytes=None, max_files=None) == 5


def test_limits_count_selected_blobs_only(tmp_path):
    files = dict(FILES)
    files[f"{PREFIX}big/huge.bin"] = b"y" * 1000
    staging, _, container = _make(tmp_path, files)
    dest = tmp_path / "dest"
    count = staging.stage_prefix(
        container, PREFIX, dest, lambda rel: rel.startswith("masks/"), max_bytes=50, max_files=5
    )
    assert count == 5
    with pytest.raises(StagingLimitExceeded):
        staging.stage_prefix(container, PREFIX, tmp_path / "c", max_bytes=50)


def test_already_staged_files_still_count(tmp_path):
    staging, client, container = _make(tmp_path, FILES)
    dest = tmp_path / "dest"
    staging.stage_prefix(container, PREFIX, dest)
    client.downloads.clear()
    with pytest.raises(StagingLimitExceeded):
        staging.stage_prefix(container, PREFIX, dest, max_files=2)


def test_stage_dataset_defaults():
    tunables = get_tunables()
    assert tunables.staging_dataset_max_bytes == 2 * 1024**3
    assert tunables.staging_dataset_max_files == 20000


def test_stage_dataset_reads_tunables(tmp_path, monkeypatch):
    monkeypatch.setenv("STAGING_DATASET_MAX_FILES", "4")
    reset_tunables_cache()
    staging, client, container = _make(tmp_path, {f"7/{k[len(PREFIX):]}": v for k, v in FILES.items()})
    with pytest.raises(StagingLimitExceeded) as info:
        staging.stage_dataset("7")
    assert info.value.max_files == 4
    assert client.downloads == []

    monkeypatch.setenv("STAGING_DATASET_MAX_FILES", "0")
    monkeypatch.setenv("STAGING_DATASET_MAX_BYTES", "10")
    reset_tunables_cache()
    with pytest.raises(StagingLimitExceeded) as info:
        staging.stage_dataset("7")
    assert info.value.max_bytes == 10

    monkeypatch.setenv("STAGING_DATASET_MAX_BYTES", "0")
    reset_tunables_cache()
    assert (staging.stage_dataset("7") / "masks" / "0.png").is_file()

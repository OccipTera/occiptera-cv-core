"""The worker video cache: with WORKER_VIDEO_CACHE_PERSIST=1 a run keeps its
cached video for the next run (reused on a size + ETag match, re-downloaded
when the blob's ETag changed); without the variable the cache is removed at
the end of the run, as before."""

from __future__ import annotations

from pathlib import Path

import pytest

import cvf_core.worker.job_io as job_io
from cvf_core.testing.blob import FakeBlobClient

JOB_ID = "1001"
VIDEO = "clip.mp4"
VIDEO_KEY = f"{JOB_ID}/{VIDEO}"


@pytest.fixture()
def cache_env(tmp_path, monkeypatch):
    blob_client = FakeBlobClient(tmp_path / "blob")
    monkeypatch.setenv("SAM2_VIDEO_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(job_io, "VIDEO_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(job_io, "_blob_client", lambda: blob_client)
    monkeypatch.delenv("WORKER_VIDEO_CACHE_PERSIST", raising=False)
    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    log_file = tmp_path / "job.log"
    return blob_client, log_file


def _request() -> dict:
    return {"video_key": VIDEO_KEY, "video_container": "videos"}


def _upload_video(blob_client: FakeBlobClient, data: bytes) -> None:
    blob_client.ensure_containers(("videos",))
    blob_client.upload_bytes(data, "videos", VIDEO_KEY)


def _cache_path(tmp_path: Path) -> Path:
    return tmp_path / "cache" / JOB_ID / VIDEO


def test_persistent_cache_reuses_unchanged_video_without_downloading(tmp_path, monkeypatch, cache_env):
    blob_client, log_file = cache_env
    monkeypatch.setenv("WORKER_VIDEO_CACHE_PERSIST", "1")
    _upload_video(blob_client, b"video-bytes-v1")

    first = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    assert Path(first) == _cache_path(tmp_path)
    # The download wrote the ETag sidecar next to the cached file.
    assert _cache_path(tmp_path).with_name(VIDEO + ".etag").is_file()

    blob_client.download_count = 0  # noqa: B015 - the fake counts downloads from here on
    original_download = blob_client.download

    def counting_download(*args, **kwargs):
        blob_client.download_count += 1
        return original_download(*args, **kwargs)

    blob_client.download = counting_download

    second = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    assert second == first
    assert blob_client.download_count == 0, "an unchanged video must not be downloaded again"

    # The run ends: with persist on the cache (and its sidecar) survives.
    job_io._remove_cached_video(_request(), JOB_ID)
    assert _cache_path(tmp_path).is_file()
    assert _cache_path(tmp_path).with_name(VIDEO + ".etag").is_file()


def test_persistent_cache_redownloads_when_the_blob_etag_changed(tmp_path, monkeypatch, cache_env):
    blob_client, log_file = cache_env
    monkeypatch.setenv("WORKER_VIDEO_CACHE_PERSIST", "1")
    _upload_video(blob_client, b"video-bytes-v1")
    first = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    assert Path(first).read_bytes() == b"video-bytes-v1"

    # Same size, different content: the ETag changes, the cache must go.
    _upload_video(blob_client, b"video-bytes-v2")
    second = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    assert Path(second).read_bytes() == b"video-bytes-v2"
    # The sidecar now pins the new ETag.
    assert _cache_path(tmp_path).with_name(VIDEO + ".etag").is_file()


def test_persistent_cache_redownloads_when_the_sidecar_is_missing(tmp_path, monkeypatch, cache_env):
    # A cache file without its ETag sidecar (e.g. left by an older worker)
    # cannot be verified, so it is downloaded again.
    blob_client, log_file = cache_env
    monkeypatch.setenv("WORKER_VIDEO_CACHE_PERSIST", "1")
    _upload_video(blob_client, b"video-bytes-v1")
    first = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    _cache_path(tmp_path).with_name(VIDEO + ".etag").unlink()

    blob_client.download_count = 0  # noqa: B015
    original_download = blob_client.download

    def counting_download(*args, **kwargs):
        blob_client.download_count += 1
        return original_download(*args, **kwargs)

    blob_client.download = counting_download

    second = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    assert second == first
    assert blob_client.download_count == 1
    assert _cache_path(tmp_path).with_name(VIDEO + ".etag").is_file()


def test_without_persist_the_cache_is_removed_and_redownloaded(tmp_path, monkeypatch, cache_env):
    blob_client, log_file = cache_env
    _upload_video(blob_client, b"video-bytes-v1")
    first = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    assert Path(first) == _cache_path(tmp_path)
    # Without the variable no sidecar is written.
    assert not _cache_path(tmp_path).with_name(VIDEO + ".etag").is_file()

    job_io._remove_cached_video(_request(), JOB_ID)
    assert not _cache_path(tmp_path).exists()

    # The next run downloads the video again.
    blob_client.download_count = 0  # noqa: B015
    original_download = blob_client.download

    def counting_download(*args, **kwargs):
        blob_client.download_count += 1
        return original_download(*args, **kwargs)

    blob_client.download = counting_download

    second = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    assert second == first
    assert blob_client.download_count == 1


# --- the video kept with a published version: {job}/source/{file} in the version container ---------------------------------

KEPT_KEY = f"{JOB_ID}/source/{VIDEO}"


def _kept_request(**changes) -> dict:
    return {"video_key": KEPT_KEY, "video_container": "dataset-versions", **changes}


def test_a_kept_copy_resolves_and_downloads_from_the_version_container(tmp_path, cache_env):
    blob_client, log_file = cache_env
    blob_client.ensure_containers(("dataset-versions",))
    blob_client.upload_bytes(b"kept-bytes", "dataset-versions", KEPT_KEY)
    local = job_io._resolve_video_local(_kept_request(), JOB_ID, log_file)
    assert Path(local) == tmp_path / "cache" / JOB_ID / ".kept-copy" / VIDEO
    assert Path(local).read_bytes() == b"kept-bytes"


def test_a_kept_copy_does_not_collide_with_the_jobs_own_video(tmp_path, cache_env):
    blob_client, log_file = cache_env
    _upload_video(blob_client, b"job-video")
    blob_client.ensure_containers(("dataset-versions",))
    blob_client.upload_bytes(b"kept-bytes", "dataset-versions", KEPT_KEY)
    own = job_io._resolve_video_local(_request(), JOB_ID, log_file)
    kept = job_io._resolve_video_local(_kept_request(), JOB_ID, log_file)
    assert own != kept
    assert Path(own).read_bytes() == b"job-video" and Path(kept).read_bytes() == b"kept-bytes"


def test_a_kept_copy_key_is_refused_outside_the_version_container(cache_env):
    _, log_file = cache_env
    for container in ("videos", "tracking-datasets", "job-requests"):
        with pytest.raises(ValueError):
            job_io._resolve_video_local(_kept_request(video_container=container), JOB_ID, log_file)
    with pytest.raises(ValueError):  # no container in the request means the video container
        job_io._resolve_video_local({"video_key": KEPT_KEY}, JOB_ID, log_file)


@pytest.mark.parametrize("key", [
    f"{JOB_ID}/a/b/clip.mp4",          # three parts in the video container, as before
    f"{JOB_ID}/other/clip.mp4",        # three parts that are not the kept-copy layout
    f"{JOB_ID}/source/x/clip.mp4",     # four parts
    f"{JOB_ID}/source/../clip.mp4",
    f"/{JOB_ID}/source/clip.mp4",
    f"2002/source/{VIDEO}",            # another job's copy
    "clip.mp4",
    "",
])
def test_every_other_key_is_still_refused(cache_env, key):
    _, log_file = cache_env
    for container in ("videos", "dataset-versions"):
        with pytest.raises(ValueError):
            job_io._resolve_video_local({"video_key": key, "video_container": container}, JOB_ID, log_file)

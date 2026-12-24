import json
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath

from cvf_core.logging.worker_log import get_worker_publisher
from cvf_core.worker.envconfig import env_flag, env_str

WORKER_LOG_SERVICE = "tracking-worker"

MAX_CAPTURED_OUTPUT_LINES = 200


def _append_job_log(
    log_file: Path,
    job_id: str,
    message: str,
    level: str = "info",
    event: str = "worker_output",
) -> None:
    """JSONL fallback writer.

    The NATS event is the primary record; this file is kept so logs
    survive a NATS outage and remain inspectable on the shared volume.
    It is deleted with the job, as before.
    """
    line = message.rstrip("\r\n")
    if not line:
        return
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "level": level,
        "event": event,
        "source": "tracking-worker",
        "message": line,
    }
    print(f"[{record['timestamp']}] [{job_id}] [{level}] {line}", flush=True)
    with log_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.flush()


# Queue mode: while a handler runs it sets this to route events to the API
# instead of NATS. Signature: (level, event, message, tenant_id, seq, metadata).
EVENT_SINK = None


def _publish(
    job_id: str,
    level: str,
    event: str,
    message: str,
    *,
    tenant_id: str | None = None,
    seq: int = 0,
    **metadata,
) -> None:
    """Forward one curated event to the common logging client (NATS).

    Never raises — a publish failure degrades to the JSONL fallback only.
    """
    sink = EVENT_SINK
    if sink is not None:
        try:
            sink(level, event, message, tenant_id, seq, metadata)
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        get_worker_publisher(WORKER_LOG_SERVICE).log(
            level,
            event,
            message,
            job_id=job_id,
            tenant_id=tenant_id,
            seq=seq,
            **metadata,
        )
    except Exception:  # noqa: BLE001 - logging must never take the worker down
        pass


def _write_job_log(
    log_file: Path,
    job_id: str,
    message: str,
    level: str = "info",
    event: str = "worker_output",
    *,
    nats_event: str | None = None,
    tenant_id: str | None = None,
    seq: int = 0,
    **metadata,
) -> None:
    """Dual-write one worker event.

    1. NATS via the common logging client (primary; the Log Gateway and
       archiver consume it). ``nats_event`` is the stable catalogue name;
       it defaults to ``event`` for call sites that already use one.
    2. JSONL on the shared volume (outage fallback; deleted with the
       job). The legacy free-form ``event`` name is kept in the record.
    """
    _append_job_log(log_file, job_id, message, level=level, event=event)
    _publish(
        job_id,
        level,
        nats_event or event,
        message,
        tenant_id=tenant_id,
        seq=seq,
        **metadata,
    )


# Local NVMe cache for videos downloaded from blob (the worker reads a local
# file; blob is the source of truth). Bounded by the API's staging cleanup.
VIDEO_CACHE_DIR = Path(
    env_str("SAM2_VIDEO_CACHE_DIR", str(Path(env_str("UPLOAD_DIR", tempfile.gettempdir())) / "staging" / "videos"))
)


def _video_cache_persist() -> bool:
    """True when a run must keep its cached video for the next run.

    The connector sets ``WORKER_VIDEO_CACHE_PERSIST=1`` for runs on a user's
    machine, where re-downloading a multi-GB video for a seconds-long
    re-anchor costs minutes; a cloud worker never sees the job again and
    deletes the cache as before.
    """
    return env_flag("WORKER_VIDEO_CACHE_PERSIST", False)


def _etag_sidecar_path(cache_path: Path) -> Path:
    return cache_path.with_name(cache_path.name + ".etag")


@lru_cache(maxsize=1)
def _blob_client():
    from cvf_core.worker.artifacts import worker_blob_client

    return worker_blob_client()


# What the user decided about frames belongs to the frames, not to one tracking run: a full replace of the dataset keeps it.
_CARRIED_REVIEW_FILES = ("review/exclusions.json",)


def _carry_over_review_files(container: str, job_id: str, source_dir: Path) -> None:
    """Copy the user's excluded frames from the stored dataset into the one about to replace it, so they are not deleted with it."""
    from cvf_core.blob import keys

    for relative in _CARRIED_REVIEW_FILES:
        target = source_dir / relative
        if target.exists():
            continue
        try:
            payload = _blob_client().download_bytes(container, keys.dataset_key(job_id, relative))
        except FileNotFoundError:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def _publish_dataset(
    request: dict, job_id: str, log_file: Path, delete_missing: bool = True, delete_paths: tuple[str, ...] = ()
) -> None:
    from cvf_core.blob import StagingArea, keys
    from cvf_core.settings import load_worker_settings

    settings = load_worker_settings()
    container = request.get("dataset_container") or settings.blob.dataset_container
    source_dir = Path(request["output_dir"])
    if delete_missing:
        _carry_over_review_files(container, job_id, source_dir)
    uploaded = StagingArea(_blob_client(), settings).publish_directory(
        container, keys.dataset_prefix(job_id), source_dir, delete_missing=delete_missing, delete_paths=delete_paths
    )
    if uploaded == 0 and not _blob_client().list_blobs(
        container, keys.dataset_prefix(job_id)
    ):
        raise RuntimeError(f"Tracking job {job_id} produced no dataset files")
    _write_job_log(
        log_file,
        job_id,
        "Results saved.",
        event="dataset_published",
        nats_event="tracking.saved",
    )


# Folder of kept copies inside a job's cache folder. A leading dot cannot be an upload name (names are a guid and an extension).
KEPT_COPY_CACHE_DIR = ".kept-copy"


def _resolve_video_local(request: dict, job_id: str, log_file: Path, tenant_id: str | None = None) -> str:
    """Resolve the job's video to a local file path the worker can read.

    The video is downloaded from Blob Storage to a disposable local cache.
    """
    from cvf_core.settings import load_worker_settings

    video_key = request.get("video_key")
    container = request.get("video_container") or load_worker_settings().blob.video_container
    key_path = PurePosixPath(str(video_key or ""))
    if key_path.is_absolute() or ".." in key_path.parts:
        raise ValueError(f"Invalid job-scoped video key for job {job_id}")
    kept_copy = len(key_path.parts) == 3 and key_path.parts[1] == "source"
    if kept_copy:
        # The copy kept with a published version: ``{job}/source/{file}``, and only in the version container.
        if container != load_worker_settings().blob.dataset_version_container:
            raise ValueError(f"Invalid job-scoped video key for job {job_id}")
        cache_path = VIDEO_CACHE_DIR / job_id / KEPT_COPY_CACHE_DIR / key_path.name
    elif len(key_path.parts) == 2:
        cache_path = VIDEO_CACHE_DIR / job_id / key_path.name
    else:
        raise ValueError(f"Invalid job-scoped video key for job {job_id}")
    if key_path.parts[0] != job_id:
        raise ValueError(f"Video key does not belong to job {job_id}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    blob = _blob_client()

    # Idempotent: reuse a present, size-verified cached copy. With a
    # persistent cache the check is tightened to size AND the blob's ETag
    # (kept in a sidecar file written after the download), so a replaced
    # video is downloaded again.
    persist = _video_cache_persist()
    if cache_path.is_file():
        blob_size = blob.get_size(container, str(video_key))
        if blob_size is not None and cache_path.stat().st_size == blob_size:
            if persist:
                sidecar = _etag_sidecar_path(cache_path)
                props = blob.get_properties(container, str(video_key))
                cached_etag = sidecar.read_text(encoding="utf-8").strip() if sidecar.is_file() else None
                if props is not None and props["etag"] != cached_etag:
                    cache_path.unlink(missing_ok=True)
                    sidecar.unlink(missing_ok=True)
                else:
                    _write_job_log(
                        log_file,
                        job_id,
                        "Video ready.",
                        event="video_cache_hit",
                        nats_event="tracking.video_downloaded",
                        tenant_id=tenant_id,
                        cache_hit=True,
                    )
                    return str(cache_path)
            else:
                _write_job_log(
                    log_file,
                    job_id,
                    "Video ready.",
                    event="video_cache_hit",
                    nats_event="tracking.video_downloaded",
                    tenant_id=tenant_id,
                    cache_hit=True,
                )
                return str(cache_path)
        cache_path.unlink(missing_ok=True)
        _etag_sidecar_path(cache_path).unlink(missing_ok=True)

    _write_job_log(
        log_file,
        job_id,
        "Fetching the video…",
        event="video_download_start",
        nats_event="tracking.video_downloading",
        tenant_id=tenant_id,
    )
    # Read the ETag before the download: if the blob is replaced meanwhile, the sidecar names the older version,
    # the next run sees a mismatch and downloads again (the safe direction).
    pinned = blob.get_properties(container, str(video_key)) if persist else None
    blob.download(container, str(video_key), cache_path, etag=request.get("video_etag") or None)
    if pinned is not None:
        _etag_sidecar_path(cache_path).write_text(pinned["etag"], encoding="utf-8")
    _write_job_log(
        log_file,
        job_id,
        "Video ready.",
        event="video_download_done",
        nats_event="tracking.video_downloaded",
        tenant_id=tenant_id,
        bytes=cache_path.stat().st_size,
        cache_hit=False,
    )
    return str(cache_path)


def _remove_cached_video(request: dict, job_id: str) -> None:
    if _video_cache_persist():
        return  # the connector bounds the persistent cache; keep it for the next run
    key_path = PurePosixPath(str(request.get("video_key", "")))
    kept_copy = len(key_path.parts) == 3 and key_path.parts[1] == "source"
    if key_path.parts and key_path.parts[0] == job_id and (len(key_path.parts) == 2 or kept_copy):
        cache_path = VIDEO_CACHE_DIR / job_id / (KEPT_COPY_CACHE_DIR if kept_copy else "") / key_path.name
        cache_path.unlink(missing_ok=True)
        _etag_sidecar_path(cache_path).unlink(missing_ok=True)
        try:
            cache_path.parent.rmdir()
        except OSError:
            pass

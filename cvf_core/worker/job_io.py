import json
from collections import deque
from datetime import datetime, timezone
import subprocess
import sys
import tempfile
import time
import signal
import os
import threading
from functools import lru_cache
from pathlib import Path
from pathlib import PurePosixPath

from workers.envconfig import env_flag, jobs_dir
from common_logging.worker_log import WorkerEventMapper, get_worker_publisher

WORKER_LOG_SERVICE = "tracking-worker"

# This file lives in backend/workers/services/; the one-shot workers it spawns
# are its siblings one level up in backend/workers/, and the repo root (and the
# local default jobs dir) is two levels up.
SERVICE_DIR = Path(__file__).resolve().parent
WORKER_DIR = SERVICE_DIR.parent
JOBS_DIR = jobs_dir()
MAX_CAPTURED_OUTPUT_LINES = 200


def _stop_file(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.stop"


def _write_atomic(path: Path, text: str) -> None:
    """Write so the API poller sees either no file or the complete file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _result_file(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.result.json"


def _log_file(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.log.jsonl"


def _append_job_log(
    log_file: Path,
    job_id: str,
    message: str,
    level: str = "info",
    event: str = "worker_output",
) -> None:
    """JSONL fallback writer (plan §3.6).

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


def _abandon_jobs_from_previous_run() -> None:
    """Mark files left by an interrupted service as terminal instead of retrying them."""
    for job_file in JOBS_DIR.glob("*.job.json"):
        job_id = job_file.name.removesuffix(".job.json")
        _append_job_log(
            _log_file(job_id),
            job_id,
            "Job abandoned because the tracking service restarted before it completed.",
            level="warning",
            event="job_abandoned",
        )
        _publish(
            job_id,
            "warning",
            "job.failed",
            "Job abandoned because the tracking service restarted before it completed.",
        )
        _write_atomic(
            _result_file(job_id),
            json.dumps({
                "returncode": 130,
                "stdout": "",
                "stderr": "Job abandoned after tracking service restart",
            }),
        )
        job_file.unlink(missing_ok=True)
        (JOBS_DIR / f"{job_id}.running").unlink(missing_ok=True)
        _stop_file(job_id).unlink(missing_ok=True)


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
    """Dual-write one worker event (plan §3.6 dual-run window).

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
    os.environ.get(
        "SAM2_VIDEO_CACHE_DIR",
        str(Path(os.environ.get("UPLOAD_DIR", tempfile.gettempdir())) / "staging" / "videos"),
    )
)


@lru_cache(maxsize=1)
def _blob_client():
    from foundry_api.blob import build_blob_client
    from foundry_api.config import load_settings

    return build_blob_client(load_settings())


def _publish_dataset(request: dict, job_id: str, log_file: Path) -> None:
    from foundry_api.blob import StagingArea, keys
    from foundry_api.config import load_settings

    settings = load_settings()
    container = request.get("dataset_container") or settings.blob.dataset_container
    source_dir = Path(request["output_dir"])
    uploaded = StagingArea(_blob_client(), settings).publish_directory(
        container, keys.dataset_prefix(job_id), source_dir
    )
    if uploaded == 0 and not _blob_client().list_blobs(
        container, keys.dataset_prefix(job_id)
    ):
        raise RuntimeError(f"Tracking job {job_id} produced no dataset files")
    _write_job_log(
        log_file,
        job_id,
        f"Published dataset to Blob Storage ({uploaded} file(s)).",
        event="dataset_published",
        nats_event="worker.output",
    )


def _resolve_video_local(request: dict, job_id: str, log_file: Path, tenant_id: str | None = None) -> str:
    """Resolve the job's video to a local file path the worker can read.

    The video is downloaded from Blob Storage to a disposable local cache.
    """
    from foundry_api.config import load_settings

    video_key = request.get("video_key")
    key_path = PurePosixPath(str(video_key or ""))
    if key_path.is_absolute() or ".." in key_path.parts or len(key_path.parts) != 2:
        raise ValueError(f"Invalid job-scoped video key for job {job_id}")
    container = request.get("video_container") or load_settings().blob.video_container
    cache_path = VIDEO_CACHE_DIR / job_id / key_path.name
    VIDEO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if key_path.parts[0] != job_id:
        raise ValueError(f"Video key does not belong to job {job_id}")
    blob = _blob_client()

    # Idempotent: reuse a present, size-verified cached copy.
    if cache_path.is_file():
        blob_size = blob.get_size(container, str(video_key))
        if blob_size is not None and cache_path.stat().st_size == blob_size:
            _write_job_log(
                log_file,
                job_id,
                f"Reusing cached video {key_path.name}",
                event="video_cache_hit",
                nats_event="tracking.video_downloaded",
                tenant_id=tenant_id,
                cache_hit=True,
            )
            return str(cache_path)
        cache_path.unlink(missing_ok=True)

    _write_job_log(
        log_file,
        job_id,
        f"Downloading video {key_path.name} from Blob Storage…",
        event="video_download_start",
        nats_event="worker.output",
        tenant_id=tenant_id,
    )
    blob.download(container, str(video_key), cache_path, etag=request.get("video_etag") or None)
    _write_job_log(
        log_file,
        job_id,
        f"Downloaded video {key_path.name} ({cache_path.stat().st_size} bytes)",
        event="video_download_done",
        nats_event="tracking.video_downloaded",
        tenant_id=tenant_id,
        bytes=cache_path.stat().st_size,
        cache_hit=False,
    )
    return str(cache_path)


def _remove_cached_video(request: dict, job_id: str) -> None:
    key_path = PurePosixPath(str(request.get("video_key", "")))
    if key_path.parts and key_path.parts[0] == job_id and len(key_path.parts) == 2:
        cache_path = VIDEO_CACHE_DIR / job_id / key_path.name
        cache_path.unlink(missing_ok=True)
        try:
            cache_path.parent.rmdir()
        except OSError:
            pass


def run_job(job_file: Path) -> None:
    request = json.loads(job_file.read_text(encoding="utf-8"))
    job_id = request["job_id"]
    result_file = JOBS_DIR / f"{job_id}.result.json"
    log_file = JOBS_DIR / f"{job_id}.log.jsonl"
    stop_file = _stop_file(job_id)
    log_file.unlink(missing_ok=True)
    tenant_id = request.get("tenant_id")
    _write_job_log(
        log_file,
        job_id,
        "Worker process starting",
        event="worker_started",
        nats_event="tracking.started",
        tenant_id=tenant_id,
    )

    if request.get("type") == "reanchor":
        try:
            _run_reanchor_job(request, job_id, result_file, log_file)
        finally:
            import shutil

            _remove_cached_video(request, request["dataset_job_id"])
            shutil.rmtree(request["output_dir"], ignore_errors=True)
            job_file.unlink(missing_ok=True)
            (JOBS_DIR / f"{job_id}.running").unlink(missing_ok=True)
        return

    # Cancellation is signalled by the API touching the ``{job_id}.stop`` file
    # (checked per-frame below); the request file is unlinked on completion.
    # Resolve the video to a local file (download from blob when keyed).
    local_video_path = _resolve_video_local(request, job_id, log_file, tenant_id=tenant_id)
    with tempfile.TemporaryDirectory(prefix=f"sam2-{job_id}-") as temp_dir:
        objects_path = Path(temp_dir) / "objects.json"
        classes_path = Path(temp_dir) / "classes.json"
        objects_path.write_text(json.dumps(request["objects"]), encoding="utf-8")
        classes_path.write_text(json.dumps(request["classes"]), encoding="utf-8")

        run_flag_file = JOBS_DIR / f"{job_id}.running"
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    str(WORKER_DIR / "multi_object_worker.py"),
                    local_video_path,
                    str(objects_path),
                    str(classes_path),
                    request["output_dir"],
                    request['modelId'],
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            def stop_child_when_requested() -> None:
                while process.poll() is None:
                    if stop_file.exists():
                        _write_job_log(
                            log_file,
                            job_id,
                            "Tracking job stopped by user.",
                            level="warning",
                            event="job_stopped",
                            nats_event="job.stopped",
                            tenant_id=tenant_id,
                        )
                        process.terminate()
                        return
                    time.sleep(0.5)

            threading.Thread(target=stop_child_when_requested, daemon=True).start()

            # Setup signal handler to catch SIGTERM or SIGINT for graceful shutdown
            def signal_handler(sig, frame):
                print(f"Received signal {sig}, stopping job {job_id}")
                _write_job_log(
                    log_file,
                    job_id,
                    f"Job {job_id} was interrupted by signal {sig}",
                    level="warning",
                    nats_event="job.stopped",
                    tenant_id=tenant_id,
                )
                # Remove the running flag to indicate stoppage
                run_flag_file.unlink(missing_ok=True)
                stop_file.touch()
                sys.exit(0)  # Exit gracefully

            # Register for SIGTERM and SIGINT (kill -15 or kill -2)
            signal.signal(signal.SIGTERM, signal_handler)
            signal.signal(signal.SIGINT, signal_handler)

            # Only the tail is kept: it ends up in result.json, and an hours-long
            # run prints one line per frame.
            output_lines: deque[str] = deque(maxlen=MAX_CAPTURED_OUTPUT_LINES)
            mapper = WorkerEventMapper()
            seq = 0
            assert process.stdout is not None
            for line in process.stdout:
                text = line.rstrip("\r\n")
                if not text:
                    continue
                output_lines.append(text)
                # JSONL fallback gets the raw line (as before).
                _append_job_log(log_file, job_id, text)
                # NATS gets the curated catalogue event(s) (plan §3.6).
                emitted = False
                for mapped in mapper.process(text):
                    seq += 1
                    emitted = True
                    _publish(
                        job_id,
                        mapped.level.value,
                        mapped.event,
                        mapped.message,
                        tenant_id=tenant_id,
                        seq=seq,
                        **mapped.metadata,
                    )
                # Per-frame lines update state only; emit a throttled
                # progress tick when the percent has moved (same cadence as
                # the former API-side curator).
                if not emitted:
                    if mapper.progress_tick_due():
                        seq += 1
                        mapper.mark_progress_emitted(mapper.percent)
                        _publish(
                            job_id,
                            "info",
                            "tracking.progress",
                            f"Progress: {mapper.current_frame}/{mapper.total_frames or '?'} frames ({round(mapper.percent)}%).",
                            tenant_id=tenant_id,
                            seq=seq,
                            **mapper.progress_metadata(),
                        )
                else:
                    # Any emitted line resets the tick window (as before).
                    mapper.mark_progress_emitted(mapper.percent)

            # Wait for the process to complete and get its return code
            process.wait()
            if process.returncode == 0:
                try:
                    _publish_dataset(request, job_id, log_file)
                except Exception as exc:
                    process.returncode = 1
                    output_lines.append(f"Dataset publish failed: {exc}")
                    _write_job_log(
                        log_file,
                        job_id,
                        f"Dataset publish failed: {exc}",
                        level="error",
                        event="dataset_publish_failed",
                        nats_event="tracking.failed",
                        tenant_id=tenant_id,
                        error_category="blob_error",
                    )
                else:
                    import shutil

                    shutil.rmtree(request["output_dir"], ignore_errors=True)

        finally:
            # Remove the running flag when done or interrupted
            run_flag_file.unlink(missing_ok=True)
            _remove_cached_video(request, job_id)
            import shutil

            shutil.rmtree(request["output_dir"], ignore_errors=True)

    exit_meta: dict = {"exit_code": process.returncode}
    if process.returncode:
        exit_meta["error_category"] = "worker_crash"
    _write_job_log(
        log_file,
        job_id,
        f"Worker process exited with code {process.returncode}",
        level="error" if process.returncode else "info",
        event="worker_finished",
        nats_event="tracking.failed" if process.returncode else "worker.output",
        tenant_id=tenant_id,
        **exit_meta,
    )

    # Create result file
    _write_atomic(result_file, json.dumps({
        "returncode": process.returncode,
        "stdout": "\n".join(output_lines),
        "stderr": "",
    }))

    # A job file is a one-shot queue entry. Never leave it available for retry.
    job_file.unlink(missing_ok=True)
    stop_file.unlink(missing_ok=True)


def _run_reanchor_job(request: dict, job_id: str, result_file: Path, log_file: Path) -> None:
    import cv2
    import shutil

    tenant_id = request.get("tenant_id")
    # Resolve the video to a local file (download from blob when keyed).
    dataset_job_id = str(request["dataset_job_id"])
    video_path = _resolve_video_local(request, dataset_job_id, log_file, tenant_id=tenant_id)
    from foundry_api.blob import StagingArea, keys
    from foundry_api.config import load_settings

    settings = load_settings()
    dataset_dir = Path(request["output_dir"])
    staged_count = StagingArea(_blob_client(), settings).stage_prefix(
        request.get("dataset_container") or settings.blob.dataset_container,
        keys.dataset_prefix(dataset_job_id),
        dataset_dir,
    )
    if staged_count == 0:
        raise FileNotFoundError(f"No dataset found for job {dataset_job_id}")

    output_lines: list[str] = []
    returncode = 1
    stderr = ""
    with tempfile.TemporaryDirectory(prefix=f"sam2-reanchor-{job_id}-") as temp_dir:
        temp_root = Path(temp_dir)
        frames_dir = temp_root / "frames"
        frames_dir.mkdir()
        objects_path = temp_root / "objects.json"
        classes_path = temp_root / "classes.json"
        objects_path.write_text(json.dumps(request["objects"]), encoding="utf-8")
        classes_path.write_text(json.dumps(request["classes"]), encoding="utf-8")

        capture = cv2.VideoCapture(video_path)
        try:
            if not capture.isOpened():
                raise FileNotFoundError(f"Could not open tracking video: {video_path}")
            frame_count = 0
            while True:
                success, frame = capture.read()
                if not success:
                    break
                frame_path = frames_dir / f"{frame_count:06d}.jpg"
                if not cv2.imwrite(str(frame_path), frame):
                    raise RuntimeError(f"Could not extract source frame {frame_count}.")
                frame_count += 1
        finally:
            capture.release()
            capture.release()
            _remove_cached_video(request, dataset_job_id)
        if frame_count == 0:
            raise RuntimeError("The tracking video contains no readable frames.")

        bbox = request["bbox"]
        command = [
            sys.executable,
            str(WORKER_DIR / "reanchor_worker.py"),
            str(frames_dir),
            str(objects_path),
            str(classes_path),
            str(request["object_id"]),
            str(request["class_id"]),
            str(request["start_frame"]),
            str(frame_count - 1),
            str(int(bbox["x1"])),
            str(int(bbox["y1"])),
            str(int(bbox["x2"])),
            str(int(bbox["y2"])),
            str(dataset_dir),
            # Same SAM 2 model as the original tracking run (legacy job
            # files without the field fall back to base_plus in the worker).
            str(request.get("modelId") or "base_plus"),
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        mapper = WorkerEventMapper()
        seq = 0
        for line in process.stdout:
            text = line.rstrip("\r\n")
            if text:
                output_lines.append(text)
                if len(output_lines) > 40:
                    output_lines.pop(0)
                _append_job_log(log_file, job_id, text)
                for mapped in mapper.process(text):
                    seq += 1
                    _publish(
                        job_id,
                        mapped.level.value,
                        mapped.event,
                        mapped.message,
                        tenant_id=tenant_id,
                        seq=seq,
                        **mapped.metadata,
                    )
        returncode = process.wait()
        if returncode:
            stderr = "\n".join(output_lines[-20:]) or f"Re-anchor worker exited with code {returncode}."
        else:
            try:
                _publish_dataset(request, dataset_job_id, log_file)
            except Exception as exc:
                returncode = 1
                stderr = f"Dataset publish failed: {exc}"
                _write_job_log(
                    log_file,
                    job_id,
                    stderr,
                    level="error",
                    event="dataset_publish_failed",
                    nats_event="reanchor.failed",
                    tenant_id=tenant_id,
                    error_category="blob_error",
                )
            else:
                shutil.rmtree(dataset_dir, ignore_errors=True)

    _write_atomic(
        result_file,
        json.dumps({"returncode": returncode, "stdout": "\n".join(output_lines), "stderr": stderr}),
    )
    reanchor_meta: dict = {}
    if returncode:
        reanchor_meta["error_category"] = "worker_crash"
    _write_job_log(
        log_file,
        job_id,
        f"Re-anchor worker exited with code {returncode}",
        level="error" if returncode else "info",
        event="worker_finished",
        nats_event="reanchor.failed" if returncode else "reanchor.completed",
        tenant_id=tenant_id,
        **reanchor_meta,
    )


def main() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    # Start the process-wide log publisher (NATS). Never raises; when
    # disabled or unreachable, logging degrades to the JSONL fallback.
    get_worker_publisher(
        WORKER_LOG_SERVICE,
        enabled=env_flag("LOG_NATS_ENABLED", True),
    )
    _abandon_jobs_from_previous_run()
    while True:
        for job_file in sorted(JOBS_DIR.glob("*.job.json")):
            try:
                job_id = job_file.name.removesuffix(".job.json")
                run_flag_file = JOBS_DIR / f"{job_id}.running"

                # Claim the queue entry before processing it. The claim prevents
                # another service loop/process from starting the same job twice.
                try:
                    run_flag_file.touch(exist_ok=False)
                except FileExistsError:
                    continue

                run_job(job_file)
            except Exception as exc:
                job_id = job_file.name.removesuffix(".job.json")
                log_file = JOBS_DIR / f"{job_id}.log.jsonl"
                _write_job_log(
                    log_file,
                    job_id,
                    f"Tracking service error: {exc}",
                    level="error",
                    event="tracking_service_error",
                    nats_event="job.failed",
                    error_category="unknown",
                )
                _write_atomic(
                    _result_file(job_id),
                    json.dumps({"returncode": 1, "stdout": "", "stderr": str(exc)}),
                )
                job_file.unlink(missing_ok=True)
                (JOBS_DIR / f"{job_id}.running").unlink(missing_ok=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()

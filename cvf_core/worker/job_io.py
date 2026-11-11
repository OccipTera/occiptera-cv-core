import json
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

# This file lives in backend/workers/services/; the one-shot workers it spawns
# are its siblings one level up in backend/workers/, and the repo root (and the
# local default jobs dir) is two levels up.
SERVICE_DIR = Path(__file__).resolve().parent
WORKER_DIR = SERVICE_DIR.parent
JOBS_DIR = Path(
    os.environ.get("TRACKING_JOBS_DIR", str(SERVICE_DIR.parent.parent / "tracking_jobs"))
)


def _stop_file(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.stop"


def _result_file(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.result.json"


def _log_file(job_id: str) -> Path:
    return JOBS_DIR / f"{job_id}.log.jsonl"


def _abandon_jobs_from_previous_run() -> None:
    """Mark files left by an interrupted service as terminal instead of retrying them."""
    for job_file in JOBS_DIR.glob("*.job.json"):
        job_id = job_file.name.removesuffix(".job.json")
        _write_job_log(
            _log_file(job_id),
            job_id,
            "Job abandoned because the tracking service restarted before it completed.",
            level="warning",
            event="job_abandoned",
        )
        _result_file(job_id).write_text(
            json.dumps({
                "returncode": 130,
                "stdout": "",
                "stderr": "Job abandoned after tracking service restart",
            }),
            encoding="utf-8",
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
) -> None:
    line = message.rstrip("\r\n")
    if not line:
        return
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "level": level,
        "event": event,
        "source": "sam2-tracking-worker",
        "message": line,
    }
    print(f"[{record['timestamp']}] [{job_id}] [{level}] {line}", flush=True)
    with log_file.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
        stream.flush()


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
    from sam2_api.blob import build_blob_client
    from sam2_api.config import load_settings

    return build_blob_client(load_settings())


def _publish_dataset(request: dict, job_id: str, log_file: Path) -> None:
    from sam2_api.blob import StagingArea, keys
    from sam2_api.config import load_settings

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
    )


def _resolve_video_local(request: dict, job_id: str, log_file: Path) -> str:
    """Resolve the job's video to a local file path the worker can read.

    The video is downloaded from Blob Storage to a disposable local cache.
    """
    from sam2_api.config import load_settings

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
            _write_job_log(log_file, job_id, f"Reusing cached video {key_path.name}", event="video_cache_hit")
            return str(cache_path)
        cache_path.unlink(missing_ok=True)

    _write_job_log(log_file, job_id, f"Downloading video {key_path.name} from Blob Storage…", event="video_download_start")
    blob.download(container, str(video_key), cache_path)
    _write_job_log(log_file, job_id, f"Downloaded video {key_path.name} ({cache_path.stat().st_size} bytes)", event="video_download_done")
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
    _write_job_log(log_file, job_id, "Worker process starting", event="worker_started")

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

    # Check if job has been stopped (by checking if the .job.json file still exists)
    # This would be true only if there was a stop request that removed it from jobs_storage
    # We're going to check for this by monitoring for a special signal or flag
    # Resolve the video to a local file (download from blob when keyed).
    local_video_path = _resolve_video_local(request, job_id, log_file)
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
                        )
                        process.terminate()
                        return
                    time.sleep(0.5)

            threading.Thread(target=stop_child_when_requested, daemon=True).start()

            # Setup signal handler to catch SIGTERM or SIGINT for graceful shutdown
            def signal_handler(sig, frame):
                print(f"Received signal {sig}, stopping job {job_id}")
                _write_job_log(log_file, job_id, f"Job {job_id} was interrupted by signal {sig}", level="warning")
                # Remove the running flag to indicate stoppage
                run_flag_file.unlink(missing_ok=True)
                stop_file.touch()
                sys.exit(0)  # Exit gracefully

            # Register for SIGTERM and SIGINT (kill -15 or kill -2)
            signal.signal(signal.SIGTERM, signal_handler)
            signal.signal(signal.SIGINT, signal_handler)

            output_lines: list[str] = []
            assert process.stdout is not None
            for line in process.stdout:
                output_lines.append(line.rstrip("\r\n"))
                _write_job_log(log_file, job_id, line)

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

    _write_job_log(
        log_file,
        job_id,
        f"Worker process exited with code {process.returncode}",
        level="error" if process.returncode else "info",
        event="worker_finished",
    )

    # Create result file
    result_file.write_text(json.dumps({
        "returncode": process.returncode,
        "stdout": "\n".join(output_lines),
        "stderr": "",
    }), encoding="utf-8")

    # A job file is a one-shot queue entry. Never leave it available for retry.
    job_file.unlink(missing_ok=True)
    stop_file.unlink(missing_ok=True)


def _run_reanchor_job(request: dict, job_id: str, result_file: Path, log_file: Path) -> None:
    import cv2
    import shutil

    # Resolve the video to a local file (download from blob when keyed).
    dataset_job_id = str(request["dataset_job_id"])
    video_path = _resolve_video_local(request, dataset_job_id, log_file)
    from sam2_api.blob import StagingArea, keys
    from sam2_api.config import load_settings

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
        for line in process.stdout:
            text = line.rstrip("\r\n")
            if text:
                output_lines.append(text)
                if len(output_lines) > 40:
                    output_lines.pop(0)
                _write_job_log(log_file, job_id, text)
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
                )
            else:
                shutil.rmtree(dataset_dir, ignore_errors=True)

    result_file.write_text(
        json.dumps({"returncode": returncode, "stdout": "\n".join(output_lines), "stderr": stderr}),
        encoding="utf-8",
    )
    _write_job_log(
        log_file,
        job_id,
        f"Re-anchor worker exited with code {returncode}",
        level="error" if returncode else "info",
        event="worker_finished",
    )


def main() -> None:
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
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
                )
                _result_file(job_id).write_text(
                    json.dumps({"returncode": 1, "stdout": "", "stderr": str(exc)}),
                    encoding="utf-8",
                )
                job_file.unlink(missing_ok=True)
                (JOBS_DIR / f"{job_id}.running").unlink(missing_ok=True)
        time.sleep(0.5)


if __name__ == "__main__":
    main()

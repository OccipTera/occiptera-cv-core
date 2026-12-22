"""Worker-side logging: the sync façade + the worker event mapper.

The worker pollers (``workers/services/tracking_service.py`` and
``training_service.py``) are **synchronous** processes — no asyncio event
loop. The publisher is async (bounded asyncio queues + a batcher task), so
this module provides:

1. :class:`SyncLogPublisher` — a process-wide façade that hosts the async
   publisher on a dedicated background loop thread. Per-event publishing is
   fully synchronous (``build_event`` + ``rate_limited`` + ``enqueue`` are
   all sync), so the hot path never hops threads; only start/stop do.

2. :class:`WorkerEventMapper` — the curation layer that turns raw worker
   subprocess output (tqdm bars, ``Video:``/``Frame N:``/``Completed x/y``
   lines, warnings, errors) into stable catalogue events. This is the
   former API-side ``_LogCurator`` moved verbatim into the common client:
   the worker knows its own output, so the mapping lives with
   the worker, and the API no longer reverse-engineers it.

The mapper is stateful per job (progress totals, FPS estimate, throttle
window) — one instance per job, created by the poller.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from cvf_core.logging.schema import Level, parse_level

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Worker event mapper (the former API-side _LogCurator, moved verbatim)
# ---------------------------------------------------------------------------

_RE_VIDEO_INFO = re.compile(r"^Video:\s*(\d+)\s+frames,\s*(\d+)x(\d+)\s+at\s*([\d.]+)\s*FPS")
_RE_FRAME_LINE = re.compile(r"^Frame\s+(\d+)\s*:")
_RE_COMPLETED = re.compile(r"^Completed\s+(\d+)/(\d+)\s+frames\.")
_RE_TQDM = re.compile(
    r"^(?P<label>.+?):\s*(?P<pct>\d+)%\s*\|"
    r".*?\|\s*(?P<cur>\d+)/(?P<tot>\d+)\s*\["
)
_RE_WARNING = re.compile(r"^(Warning|WARNING|Warn)\s*:")
_RE_ERROR = re.compile(r"^(Error|ERROR|Exception)\s*:|^Traceback")
_RE_WORKER_EXITED = re.compile(r"^Worker process exited with code (\d+)")


@dataclass
class MappedEvent:
    """One curated event ready for the logger.

    ``event`` is the stable catalogue name; ``metadata`` carries the
    structured fields (percent, frames, …). ``None`` is returned by the
    mapper for lines that carry no user-facing information (per-frame
    ticks, in-progress tqdm bars).
    """

    level: Level
    event: str
    message: str
    metadata: dict[str, Any]


class WorkerEventMapper:
    """Turns raw worker log lines into catalogue events.

    Progress discipline (unchanged from the API curator that this
    replaces): per-frame lines update state but emit nothing; a progress
    event is emitted at most every ``PROGRESS_TICK_INTERVAL`` seconds and
    only when the percent moved by at least ``PROGRESS_TICK_MIN_DELTA``
    (or on completion). The publisher's rate limiter is a second,
    independent guard.
    """

    PROGRESS_TICK_INTERVAL = 0.4
    PROGRESS_TICK_MIN_DELTA = 0.5

    def __init__(self) -> None:
        self.total_frames: int | None = None
        self.current_frame: int = 0
        self.percent: float = 0.0
        self.frames_per_sec: float | None = None
        self._last_frame_idx: int | None = None
        self._last_frame_time: float | None = None
        self._tqdm_label: str | None = None
        self._last_emit_time = 0.0
        self._last_emitted_percent = -1.0
        self._started_at = time.monotonic()
        self._last_bucket = 0

    # -- state updates ------------------------------------------------------

    def _update_progress(self, current: int, total: int | None) -> None:
        if total:
            self.total_frames = total
        self.current_frame = current
        if total and current >= 0:
            self.percent = max(0.0, min(100.0, 100.0 * current / total))
        else:
            self.percent = 0.0

    def _note_frame(self, frame_idx: int, ts: float | None = None) -> None:
        now = ts if ts is not None else time.time()
        if (
            self._last_frame_idx is not None
            and self._last_frame_time is not None
            and frame_idx > self._last_frame_idx
            and now > self._last_frame_time
        ):
            dt = now - self._last_frame_time
            inst = (frame_idx - self._last_frame_idx) / dt
            if inst < 2000.0:
                self.frames_per_sec = (
                    inst
                    if self.frames_per_sec is None
                    else 0.7 * self.frames_per_sec + 0.3 * inst
                )
        self._last_frame_idx = frame_idx
        self._last_frame_time = now

    def mark_progress_emitted(self, percent: float) -> None:
        self._last_emit_time = time.monotonic()
        self._last_emitted_percent = percent

    def progress_tick_due(self) -> bool:
        now = time.monotonic()
        if now - self._last_emit_time < self.PROGRESS_TICK_INTERVAL:
            return False
        if abs(self.percent - self._last_emitted_percent) < self.PROGRESS_TICK_MIN_DELTA:
            return False
        return True

    # -- the mapping --------------------------------------------------------

    def process(self, message: str, level: str = "info", ts: float | None = None) -> list[MappedEvent]:
        """Map one raw worker line to zero or more curated events."""
        line = message.strip()
        if not line:
            return []

        tqdm_match = _RE_TQDM.match(line)
        if tqdm_match:
            label = tqdm_match.group("label").strip()
            pct = float(tqdm_match.group("pct"))
            cur = int(tqdm_match.group("cur"))
            tot = int(tqdm_match.group("tot"))
            if pct >= 99.5 or cur >= tot:
                if self.total_frames:
                    # A chunk bar finishing is not the whole video finishing; the Video: total stays.
                    self._tqdm_label = label
                    return []
                self._update_progress(tot, tot)
                return [
                    MappedEvent(
                        Level.INFO,
                        "tracking.progress",
                        "Tracking pass complete.",
                        self._progress_metadata(),
                    )
                ]
            self._tqdm_label = label
            return []  # in-progress bar: no per-tick events

        self._tqdm_label = None

        video_match = _RE_VIDEO_INFO.match(line)
        if video_match:
            total = int(video_match.group(1))
            width, height = video_match.group(2), video_match.group(3)
            fps = float(video_match.group(4))
            self._update_progress(0, total)
            return [
                MappedEvent(
                    Level.INFO,
                    "tracking.started",
                    f"Processing started — {total} frames ({width}×{height} video @ {fps:g} fps).",
                    {"total_frames": total},
                )
            ]

        frame_match = _RE_FRAME_LINE.match(line)
        if frame_match:
            frame_idx = int(frame_match.group(1))
            self._note_frame(frame_idx, ts)
            self._update_progress(frame_idx + 1, self.total_frames)
            return []  # per-frame: state only, no event

        completed_match = _RE_COMPLETED.match(line)
        if completed_match:
            current, total = int(completed_match.group(1)), int(completed_match.group(2))
            self._note_frame(current, ts)
            self._update_progress(current, total)
            speed = f" · {self.frames_per_sec:.1f} frames/s" if self.frames_per_sec else ""
            percent = round(100.0 * current / total) if total else 0
            return [
                MappedEvent(
                    Level.INFO,
                    "tracking.progress",
                    f"Progress: {current}/{total} frames ({percent}%){speed}.",
                    self._progress_metadata(),
                )
            ]

        if _RE_ERROR.match(line):
            # The raw line (an exception, a path) stays in the container's own log; users get a category.
            return [MappedEvent(Level.ERROR, "tracking.failed", "Tracking failed.", {"error_category": "unknown"})]
        if _RE_WARNING.match(line) or level == "warning":
            return [MappedEvent(Level.WARNING, "tracking.frame_skipped", "Some frames were skipped.", {})]

        if line.startswith("Worker process starting"):
            return [MappedEvent(Level.INFO, "tracking.started", "Tracking started.", {})]
        exited = _RE_WORKER_EXITED.match(line)
        if exited:
            code = int(exited.group(1))
            if code == 0:
                return []
            return [
                MappedEvent(
                    Level.ERROR,
                    "tracking.failed",
                    "Tracking failed.",
                    {"exit_code": code, "error_category": "worker_crash"},
                )
            ]
        if line.startswith("Tracking job stopped by user.") or (
            line.startswith("Job") and "interrupted by signal" in line
        ):
            return [MappedEvent(Level.WARNING, "job.stopped", "The job was stopped.", {})]
        if line.startswith("Job abandoned") or line.startswith("Tracking service error"):
            if line.startswith("Job abandoned"):
                return [MappedEvent(Level.WARNING, "job.failed", "The job was interrupted.", {"error_category": "unknown"})]
            return [MappedEvent(Level.ERROR, "job.failed", "The job could not be completed.", {"error_category": "unknown"})]

        # Object lists, hardware names, output locations and tool chatter are for the operator, not the user.
        if line.startswith(("Objects:", "Device:", "GPU:", "Starting tracking in chunks")):
            return []
        if line.startswith("Loading SAM2"):
            return []  # one "model ready" line per attempt: the "loaded" line gives it
        if line.startswith("SAM2 video predictor loaded"):
            return [
                MappedEvent(
                    Level.INFO, "tracking.model_loaded", "Model ready — starting object tracking.", {}
                )
            ]
        if line.startswith("Generating annotations"):
            return [MappedEvent(Level.INFO, "tracking.annotating", "Generating annotations…", {})]
        if line.startswith("Total annotations:"):
            count = _trailing_int(line)
            return [MappedEvent(Level.INFO, "tracking.completed", f"Tracking finished: {count} annotations.", {"annotation_count": count})]
        if line.startswith(("Dataset:", "YOLO labels:", "Annotations:")):
            return []  # output locations

        return []

    def progress_metadata(self) -> dict[str, Any]:
        """The structured progress fields for a ``tracking.progress`` event."""
        return self._progress_metadata()

    def _progress_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "percent": round(self.percent, 2),
            "current_frame": self.current_frame,
            "elapsed_seconds": round(time.monotonic() - self._started_at),
        }
        bucket = int(self.percent // 10)
        if bucket > self._last_bucket:
            # One line in the terminal per 10% step; the ticks in between only move the progress bar.
            self._last_bucket = bucket
            meta["milestone"] = True
        if self.total_frames is not None:
            meta["total_frames"] = self.total_frames
        if (
            self.frames_per_sec
            and self.frames_per_sec > 0
            and self.total_frames
        ):
            meta["frames_per_second"] = round(self.frames_per_sec, 2)
            remaining = max(0, self.total_frames - self.current_frame)
            meta["eta_seconds"] = round(remaining / self.frames_per_sec)
        return meta


def _trailing_int(line: str) -> int:
    for token in reversed(line.split()):
        try:
            return int(token)
        except ValueError:
            continue
    return 0


# ---------------------------------------------------------------------------
# Sync façade for the (synchronous) worker pollers
# ---------------------------------------------------------------------------


class SyncLogPublisher:
    """Where the legacy shared-volume workers send their curated events.

    Live delivery now goes through the API (the queue workers post batches to
    the worker API), so this only hands each event to an optional ``sink``
    callable. Without a sink events are dropped; the pollers always write the
    JSONL file as well, which the API tails.
    """

    def __init__(self, service: str, *, sink: Callable[[dict[str, Any]], None] | None = None, **_ignored: Any) -> None:
        self._service = service
        self._sink = sink

    @property
    def enabled(self) -> bool:
        return self._sink is not None

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def log(
        self,
        level: str | Level,
        event: str,
        message: str,
        *,
        job_id: str | None = None,
        tenant_id: str | None = None,
        seq: int = 0,
        **metadata: Any,
    ) -> bool:
        """Hand one event to the sink. Returns False when dropped. Never raises."""
        if self._sink is None or not message.strip():
            return False
        try:
            lvl = parse_level(level)
        except ValueError:
            return False
        payload: dict[str, Any] = {
            "service": self._service, "level": lvl.value, "event": event, "message": message,
            "job_id": job_id, "seq": seq, **metadata,
        }
        if tenant_id is not None:
            payload["tenant_id"] = tenant_id
        try:
            self._sink(payload)
        except Exception:  # noqa: BLE001 - logging must never take a worker down
            return False
        return True


_process_publisher: SyncLogPublisher | None = None


def get_worker_publisher(service: str, **kwargs: Any) -> SyncLogPublisher:
    """The process-wide worker publisher (one per worker container)."""
    global _process_publisher
    if _process_publisher is None:
        _process_publisher = SyncLogPublisher(service, **kwargs)
    return _process_publisher


def reset_worker_publisher() -> None:
    """Clear the process publisher (tests)."""
    global _process_publisher
    _process_publisher = None


__all__ = [
    "MappedEvent",
    "SyncLogPublisher",
    "WorkerEventMapper",
    "get_worker_publisher",
    "reset_worker_publisher",
]

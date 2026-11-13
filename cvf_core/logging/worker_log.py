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
   former API-side ``_LogCurator`` moved verbatim into the common client
   (plan §3.6): the worker knows its own output, so the mapping lives with
   the worker, and the API no longer reverse-engineers it.

The mapper is stateful per job (progress totals, FPS estimate, throttle
window) — one instance per job, created by the poller.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from common_logging.publisher import BoundedAsyncPublisher, build_event
from common_logging.schema import Level, parse_level
from common_logging.transport import NatsTransport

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
    """Turns raw worker log lines into catalogue events (plan §3.6/§4).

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
                self._update_progress(tot, tot)
                return [
                    MappedEvent(
                        Level.INFO,
                        "tracking.progress",
                        f"{label} complete.",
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
            return [MappedEvent(Level.ERROR, "tracking.failed", line, {})]
        if _RE_WARNING.match(line) or level == "warning":
            return [MappedEvent(Level.WARNING, "tracking.frame_skipped", line, {})]

        if line.startswith("Worker process starting"):
            return [MappedEvent(Level.INFO, "tracking.started", "Worker process starting.", {})]
        exited = _RE_WORKER_EXITED.match(line)
        if exited:
            code = int(exited.group(1))
            if code == 0:
                return []
            return [
                MappedEvent(
                    Level.ERROR,
                    "tracking.failed",
                    f"Worker process exited with code {code}.",
                    {"exit_code": code, "error_category": "worker_crash"},
                )
            ]
        if line.startswith("Tracking job stopped by user.") or (
            line.startswith("Job") and "interrupted by signal" in line
        ):
            return [MappedEvent(Level.WARNING, "job.stopped", line, {})]
        if line.startswith("Job abandoned") or line.startswith("Tracking service error"):
            lvl = Level.WARNING if line.startswith("Job abandoned") else Level.ERROR
            return [MappedEvent(lvl, "job.failed", line, {})]

        if line.startswith("Objects:"):
            return [MappedEvent(Level.INFO, "worker.output", line, {})]
        if line.startswith("Device:") or line.startswith("GPU:"):
            return [MappedEvent(Level.INFO, "tracking.model_loaded", line, {})]
        if line.startswith("Loading SAM2"):
            return [MappedEvent(Level.INFO, "tracking.model_loaded", "Loading SAM2 model…", {})]
        if line.startswith("SAM2 video predictor loaded"):
            return [
                MappedEvent(
                    Level.INFO, "tracking.model_loaded", "Model ready — starting object tracking.", {}
                )
            ]
        if line.startswith("Starting tracking in chunks"):
            return [MappedEvent(Level.INFO, "worker.output", line, {})]
        if line.startswith("Generating annotations"):
            return [MappedEvent(Level.INFO, "worker.output", "Generating annotations…", {})]
        if line.startswith(("Dataset:", "YOLO labels:", "Annotations:", "Total annotations:")):
            if line.startswith("Total annotations:"):
                return [
                    MappedEvent(Level.INFO, "tracking.completed", line, {"annotation_count": _trailing_int(line)})
                ]
            return [MappedEvent(Level.INFO, "tracking.completed", line, {})]

        return []

    def progress_metadata(self) -> dict[str, Any]:
        """The structured progress fields for a ``tracking.progress`` event."""
        return self._progress_metadata()

    def _progress_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "percent": round(self.percent, 2),
            "current_frame": self.current_frame,
        }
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
    """Process-wide sync logging façade for the worker pollers.

    The async :class:`BoundedAsyncPublisher` runs on a dedicated daemon
    loop thread. Per-event publishing is synchronous — ``build_event``,
    ``rate_limited`` and ``enqueue`` are all sync — so the worker's hot
    path never blocks on I/O or hops threads.

    When ``enabled=False`` (or NATS is unreachable and the queue is
    saturated) events are dropped by the publisher's backpressure policy;
    the caller is responsible for the JSONL outage fallback (the poller
    writes the file regardless — see plan §3.6).
    """

    def __init__(
        self,
        service: str,
        *,
        enabled: bool = True,
        url: str | None = None,
        auth_token: str | None = None,
        queue_size: int = 1000,
        error_queue_size: int = 256,
        batch_size: int = 32,
        batch_interval_s: float = 0.05,
        shutdown_flush_s: float = 2.0,
        transport_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._service = service
        self._enabled = enabled
        self._url = url
        self._auth_token = auth_token
        self._queue_size = queue_size
        self._error_queue_size = error_queue_size
        self._batch_size = batch_size
        self._batch_interval_s = batch_interval_s
        self._shutdown_flush_s = shutdown_flush_s
        self._transport_factory = transport_factory or (
            lambda: NatsTransport(url=self._url, token=self._auth_token)
        )
        self._publisher: BoundedAsyncPublisher | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def publisher(self) -> BoundedAsyncPublisher | None:
        return self._publisher

    def start(self) -> None:
        """Start the background loop + publisher. Idempotent.

        Never raises: a failure to start (e.g. NATS import problem) leaves
        the façade in a no-op state — worker logging degrades to the JSONL
        fallback, it never takes the worker down.
        """
        if self._started or not self._enabled:
            self._started = True
            return
        self._started = True
        ready = threading.Event()

        def _run_loop() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                transport = self._transport_factory()
                self._publisher = BoundedAsyncPublisher(
                    transport,
                    queue_size=self._queue_size,
                    error_queue_size=self._error_queue_size,
                    batch_size=self._batch_size,
                    batch_interval_s=self._batch_interval_s,
                    shutdown_flush_s=self._shutdown_flush_s,
                )
                loop.run_until_complete(self._publisher.start())
                ready.set()
                loop.run_forever()
            except Exception:  # noqa: BLE001 - degrade to no-op, never crash the thread
                logger.exception("Worker log publisher failed to start; logging is file-fallback only")
                ready.set()
            finally:
                try:
                    loop.close()
                except Exception:  # noqa: BLE001
                    pass

        self._thread = threading.Thread(target=_run_loop, name="worker-log-publisher", daemon=True)
        self._thread.start()
        # Bound the wait: if the loop thread dies immediately we don't want
        # the worker to hang at startup.
        ready.wait(timeout=10.0)

    def stop(self) -> None:
        """Bounded graceful flush + loop shutdown. Safe to call twice."""
        if self._loop is None or self._publisher is None:
            return
        loop, publisher = self._loop, self._publisher
        self._publisher = None
        try:
            fut = asyncio.run_coroutine_threadsafe(publisher.stop(), loop)
            fut.result(timeout=self._shutdown_flush_s + 2.0)
        except Exception:  # noqa: BLE001 - best-effort shutdown
            logger.warning("Worker log publisher shutdown did not complete cleanly")
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:  # loop already closed
            pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._loop = None
        self._thread = None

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
        """Publish one event synchronously. Returns False when dropped.

        Never raises: an invalid event or a missing publisher is a no-op
        (the JSONL fallback in the poller preserves the record).
        """
        publisher = self._publisher
        if publisher is None or not message.strip():
            return False
        try:
            lvl = parse_level(level)
        except ValueError:
            return False
        try:
            ev = build_event(
                self._service,
                lvl,
                event,
                message,
                job_id=job_id,
                tenant_id=tenant_id,
                seq=seq,
                **metadata,
            )
        except ValueError:
            logger.warning("Rejected invalid worker log event %r", event)
            return False
        if ev.level is not Level.DEBUG and publisher.rate_limited(ev):
            return False
        return publisher.enqueue(ev)


_process_publisher: SyncLogPublisher | None = None


def get_worker_publisher(service: str, **kwargs: Any) -> SyncLogPublisher:
    """The process-wide worker publisher (one per worker container)."""
    global _process_publisher
    if _process_publisher is None:
        _process_publisher = SyncLogPublisher(service, **kwargs)
        _process_publisher.start()
    return _process_publisher


def reset_worker_publisher() -> None:
    """Stop and clear the process publisher (tests)."""
    global _process_publisher
    if _process_publisher is not None:
        _process_publisher.stop()
        _process_publisher = None


__all__ = [
    "MappedEvent",
    "SyncLogPublisher",
    "WorkerEventMapper",
    "get_worker_publisher",
    "reset_worker_publisher",
]

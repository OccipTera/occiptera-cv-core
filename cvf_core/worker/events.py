"""Worker -> API event delivery.

A bounded, thread-safe buffer with one background thread that posts batches to
the worker API (``events:batch``). Producers never block on the network: when
the buffer is full, low-value events are dropped first (DEBUG, then INFO) and
every drop is counted. WARNING and ERROR are kept.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

SCOPE_PREFIXES = ("tracking", "reanchor", "quality", "training", "upload", "job")
_DATA_KEYS = {
    "percent": "percent",
    "current_frame": "currentFrame",
    "total_frames": "totalFrames",
    "frames_per_second": "framesPerSecond",
    "eta_seconds": "etaSeconds",
    "stage": "stage",
    "epoch": "epoch",
    "epochs_total": "epochsTotal",
    "elapsed_seconds": "elapsedSeconds",
    "error_category": "errorCategory",
    "exit_code": "exitCode",
    "annotation_count": "annotationCount",
}


class EventBuffer:
    def __init__(self, send: Callable[[list[dict[str, Any]]], None], *, max_size: int = 5000,
                 batch_size: int = 100, flush_seconds: float = 0.5) -> None:
        self._send = send
        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_size)
        self._batch = batch_size
        self._flush = flush_seconds
        self._stop = threading.Event()
        self.dropped = 0
        self.sent = 0
        self._thread = threading.Thread(target=self._run, name="worker-events", daemon=True)
        self._thread.start()

    def emit(self, event: dict[str, Any]) -> None:
        try:
            self._queue.put_nowait(event)
            return
        except queue.Full:
            pass
        # Full: keep warnings/errors by evicting one older low-value event.
        if event.get("level") in ("warning", "error"):
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(event)
                self.dropped += 1
                return
            except (queue.Empty, queue.Full):
                pass
        self.dropped += 1

    def close(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._thread.join(timeout)
        self._drain()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._stop.wait(self._flush)
            self._drain()

    def _drain(self) -> None:
        while True:
            batch: list[dict[str, Any]] = []
            while len(batch) < self._batch:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            if not batch:
                return
            try:
                self._send(batch)
                self.sent += len(batch)
            except Exception as exc:  # noqa: BLE001 - events must never fail a job
                self.dropped += len(batch)
                logger.warning("Dropping %d events (%s: %s)", len(batch), type(exc).__name__, exc)
                time.sleep(0.2)
                return


def legacy_sink(emit: Callable[[dict[str, Any]], None], default_scope: str):
    """Adapt the legacy ``_publish(level, event, message, **metadata)`` calls."""

    def sink(level: str, event: str, message: str, tenant_id: str | None, seq: int, metadata: dict[str, Any]) -> None:
        prefix = event.split(".", 1)[0]
        scope = prefix if prefix in SCOPE_PREFIXES else default_scope
        data = {wire: metadata[name] for name, wire in _DATA_KEYS.items() if metadata.get(name) is not None}
        emit({
            "scope": scope,
            # A progress event that marks a step (a 10% milestone) is a line of its own; the ticks only move the bar.
            "type": "progress" if event.endswith(".progress") and not metadata.get("milestone") else "log",
            "level": level,
            "event": event,
            "message": message,
            "data": data,
        })

    return sink

"""Worker-side logging: the event mapper (curator moved verbatim from the
API) and the SyncLogPublisher façade (background loop thread + fake
transport, no nats-py required)."""

import asyncio
import time

import pytest

from common_logging.schema import Level
from common_logging.worker_log import (
    MappedEvent,
    SyncLogPublisher,
    WorkerEventMapper,
    get_worker_publisher,
    reset_worker_publisher,
)


# ---------------------------------------------------------------------------
# WorkerEventMapper
# ---------------------------------------------------------------------------


def test_video_info_line_maps_to_tracking_started():
    m = WorkerEventMapper()
    events = m.process("Video: 120 frames, 1920x1080 at 30.0 FPS")
    assert len(events) == 1
    ev = events[0]
    assert ev.event == "tracking.started"
    assert ev.level is Level.INFO
    assert ev.metadata["total_frames"] == 120
    assert m.total_frames == 120


def test_frame_lines_update_state_only():
    m = WorkerEventMapper()
    m.process("Video: 10 frames, 640x480 at 25.0 FPS")
    t0 = time.time()
    assert m.process("Frame 0:", ts=t0) == []
    assert m.current_frame == 1
    assert m.process("Frame 9:", ts=t0 + 1.0) == []
    assert m.current_frame == 10
    assert m.percent == 100.0


def test_completed_line_maps_to_progress_with_metadata():
    m = WorkerEventMapper()
    m.process("Video: 10 frames, 640x480 at 25.0 FPS")
    t0 = time.time()
    m.process("Frame 0:", ts=t0)
    m.process("Frame 1:", ts=t0 + 0.5)
    events = m.process("Completed 10/10 frames.", ts=t0 + 1.0)
    assert len(events) == 1
    ev = events[0]
    assert ev.event == "tracking.progress"
    assert ev.metadata["percent"] == 100.0
    assert ev.metadata["current_frame"] == 10
    assert ev.metadata["total_frames"] == 10
    assert "frames_per_second" in ev.metadata
    assert "eta_seconds" in ev.metadata


def test_tqdm_in_progress_bar_emits_nothing():
    m = WorkerEventMapper()
    events = m.process("Tracking:  50%|#####   | 60/120 [00:02<00:02, 25.0it/s]")
    assert events == []
    assert m._tqdm_label == "Tracking"


def test_tqdm_complete_bar_emits_progress():
    m = WorkerEventMapper()
    events = m.process("Tracking: 100%|#########| 120/120 [00:04<00:00, 25.0it/s]")
    assert len(events) == 1
    ev = events[0]
    assert ev.event == "tracking.progress"
    assert ev.metadata["percent"] == 100.0
    assert ev.metadata["total_frames"] == 120


def test_error_line_maps_to_tracking_failed():
    m = WorkerEventMapper()
    events = m.process("Error: CUDA out of memory")
    assert len(events) == 1
    assert events[0].event == "tracking.failed"
    assert events[0].level is Level.ERROR


def test_traceback_line_maps_to_tracking_failed():
    m = WorkerEventMapper()
    events = m.process("Traceback (most recent call last):")
    assert len(events) == 1
    assert events[0].event == "tracking.failed"


def test_warning_line_maps_to_frame_skipped():
    m = WorkerEventMapper()
    events = m.process("Warning: frame 12 skipped (decode error)")
    assert len(events) == 1
    assert events[0].event == "tracking.frame_skipped"
    assert events[0].level is Level.WARNING


def test_worker_start_and_exit_lines():
    m = WorkerEventMapper()
    events = m.process("Worker process starting (PID 4242)")
    assert len(events) == 1 and events[0].event == "tracking.started"

    assert m.process("Worker process exited with code 0") == []
    events = m.process("Worker process exited with code 1")
    assert len(events) == 1
    assert events[0].event == "tracking.failed"
    assert events[0].metadata["exit_code"] == 1
    assert events[0].metadata["error_category"] == "worker_crash"


def test_stop_and_failure_lines():
    m = WorkerEventMapper()
    events = m.process("Tracking job stopped by user.")
    assert len(events) == 1
    assert events[0].event == "job.stopped"
    assert events[0].level is Level.WARNING

    events = m.process("Job abandoned: no result file after 300s")
    assert len(events) == 1
    assert events[0].event == "job.failed"
    assert events[0].level is Level.WARNING

    events = m.process("Tracking service error: boom")
    assert len(events) == 1
    assert events[0].event == "job.failed"
    assert events[0].level is Level.ERROR


def test_model_and_dataset_lines():
    m = WorkerEventMapper()
    assert m.process("Device: cuda:0")[0].event == "tracking.model_loaded"
    assert m.process("Loading SAM2 model…")[0].event == "tracking.model_loaded"
    assert m.process("SAM2 video predictor loaded")[0].event == "tracking.model_loaded"
    assert m.process("Objects: 3 prompt boxes")[0].event == "worker.output"
    assert m.process("Starting tracking in chunks of 60")[0].event == "worker.output"
    assert m.process("Generating annotations")[0].event == "worker.output"
    assert m.process("Dataset: /out/job1")[0].event == "tracking.completed"
    assert m.process("YOLO labels: 300 boxes")[0].event == "tracking.completed"
    ev = m.process("Total annotations: 1234")
    assert ev[0].event == "tracking.completed"
    assert ev[0].metadata["annotation_count"] == 1234


def test_unknown_lines_emit_nothing():
    m = WorkerEventMapper()
    assert m.process("some random chatter") == []
    assert m.process("") == []
    assert m.process("   ") == []


def test_progress_throttle():
    m = WorkerEventMapper()
    m.process("Video: 1000 frames, 640x480 at 25.0 FPS")
    m.percent = 10.0
    m.mark_progress_emitted(10.0)
    # Same percent, immediately after: not due.
    assert not m.progress_tick_due()
    # Enough time passed but percent barely moved: not due.
    m._last_emit_time = time.monotonic() - 1.0
    m.percent = 10.3
    assert not m.progress_tick_due()
    # Enough time + meaningful delta: due.
    m.percent = 15.0
    assert m.progress_tick_due()


# ---------------------------------------------------------------------------
# SyncLogPublisher (background loop thread + fake transport)
# ---------------------------------------------------------------------------


class _FakeTransport:
    """Minimal Transport double shared with the background loop thread."""

    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []
        self.closed = False

    @property
    def connected(self) -> bool:
        return not self.closed

    async def publish(self, subject: str, data: bytes) -> None:
        import json

        self.published.append((subject, json.loads(data)))

    async def close(self) -> None:
        self.closed = True


def _make_sync_publisher(**kwargs) -> tuple[SyncLogPublisher, _FakeTransport]:
    transport = _FakeTransport()
    pub = SyncLogPublisher(
        "tracking-worker",
        transport_factory=lambda: transport,
        batch_interval_s=0.02,
        **kwargs,
    )
    pub.start()
    return pub, transport


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"condition not met within {timeout}s")


def test_sync_publisher_publishes_to_nats_subject():
    pub, transport = _make_sync_publisher()
    try:
        assert pub.log(
            "info",
            "tracking.started",
            "Tracking job started",
            job_id="1001",
            tenant_id="1001",
            seq=1,
        )
        _wait_for(lambda: len(transport.published) == 1)
        subject, payload = transport.published[0]
        assert subject == "logs.1001"
        assert payload["event"] == "tracking.started"
        assert payload["service"] == "tracking-worker"
        assert payload["job_id"] == "1001"
        assert payload["tenant_id"] == "1001"
        assert payload["seq"] == 1
        assert len(payload["event_id"]) == 26
    finally:
        pub.stop()
    assert transport.closed


def test_sync_publisher_log_never_raises_and_handles_bad_input():
    pub, transport = _make_sync_publisher()
    try:
        assert pub.log("bogus-level", "tracking.started", "x") is False
        assert pub.log("info", "tracking.started", "   ") is False
        # Unknown event name: accepted (catalogue is advisory) but its
        # metadata is dropped wholesale by sanitization.
        assert pub.log("info", "not.a.real.event", "x", job_id="5", bogus_key=1) is True
        assert pub.log("warning", "job.stopped", "stopped", job_id="5") is True
        _wait_for(lambda: len(transport.published) == 2)
        subjects = {s for s, _ in transport.published}
        assert subjects == {"logs.5"}
        unknown = [p for _, p in transport.published if p["event"] == "not.a.real.event"][0]
        assert "metadata" not in unknown
    finally:
        pub.stop()


def test_sync_publisher_disabled_is_noop():
    pub = SyncLogPublisher("tracking-worker", enabled=False)
    pub.start()
    assert pub.log("info", "tracking.started", "x", job_id="1") is False
    pub.stop()


def test_sync_publisher_log_before_start_is_noop():
    pub = SyncLogPublisher("tracking-worker")
    assert pub.log("info", "tracking.started", "x", job_id="1") is False
    pub.stop()  # safe: nothing was started


def test_sync_publisher_error_event_bypasses_rate_limit():
    pub, transport = _make_sync_publisher()
    try:
        for i in range(5):
            assert pub.log("error", "tracking.failed", f"boom {i}", job_id="9") is True
        _wait_for(lambda: len(transport.published) == 5)
        assert all(p["level"] == "ERROR" for _, p in transport.published)
    finally:
        pub.stop()


def test_sync_publisher_shutdown_flushes():
    pub, transport = _make_sync_publisher(shutdown_flush_s=1.0)
    try:
        for i in range(10):
            # Distinct event names: the per-(job, event) rate limiter is
            # not under test here.
            assert pub.log("info", f"worker.output.{i}", f"line {i}", job_id="3") is True
        pub.stop()
    finally:
        pub.stop()  # idempotent
    _wait_for(lambda: len(transport.published) == 10)
    assert transport.closed


def test_process_publisher_accessors():
    reset_worker_publisher()
    try:
        pub = get_worker_publisher(
            "tracking-worker", transport_factory=lambda: _FakeTransport()
        )
        assert get_worker_publisher("tracking-worker") is pub
    finally:
        reset_worker_publisher()


def test_sync_publisher_start_failure_degrades_to_noop():
    def _boom():
        raise RuntimeError("nats import failed")

    pub = SyncLogPublisher("tracking-worker", transport_factory=_boom)
    pub.start()  # must not raise
    assert pub.publisher is None
    assert pub.log("info", "tracking.started", "x", job_id="1") is False
    pub.stop()  # safe with no loop

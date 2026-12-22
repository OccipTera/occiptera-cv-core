"""The event path: sinks adapt events without leaking, and emitting never waits on delivery."""

import threading
import time

from cvf_core.worker.events import EventBuffer, legacy_sink


def test_emit_does_not_wait_for_a_slow_sink_and_keeps_warnings_when_full():
    release = threading.Event()
    sent: list[dict] = []

    def slow_send(batch):
        release.wait(5)
        sent.extend(batch)

    buffer = EventBuffer(slow_send, max_size=20, batch_size=5, flush_seconds=0.01)
    try:
        started = time.monotonic()
        for i in range(500):
            buffer.emit({"level": "info", "event": "tracking.progress", "message": f"tick {i}"})
        buffer.emit({"level": "error", "event": "tracking.failed", "message": "Tracking failed."})
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, "emit waited on the sink"
        assert buffer.dropped > 0
    finally:
        release.set()
        buffer.close()
    assert any(e["event"] == "tracking.failed" for e in sent)


def test_sink_carries_category_stage_and_marks_milestones_as_lines():
    out: list[dict] = []
    sink = legacy_sink(out.append, "tracking")
    sink("error", "tracking.failed", "Tracking failed.", None, 1, {"error_category": "worker_crash", "exit_code": 3, "stage": "tracking"})
    sink("info", "tracking.progress", "x", None, 2, {"percent": 10.0, "elapsed_seconds": 4, "milestone": True})
    sink("info", "tracking.progress", "x", None, 3, {"percent": 11.0})
    assert out[0]["data"] == {"stage": "tracking", "errorCategory": "worker_crash", "exitCode": 3}
    assert (out[1]["type"], out[2]["type"]) == ("log", "progress")
    assert out[1]["data"]["elapsedSeconds"] == 4 and "milestone" not in out[1]["data"]

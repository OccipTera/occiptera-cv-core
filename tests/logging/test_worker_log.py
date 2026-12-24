"""Worker-side logging: the event mapper (curator moved verbatim from the
API) and the small sink-based publisher the legacy pollers use."""

import time

from cvf_core.logging.schema import Level
from cvf_core.logging.worker_log import (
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
    assert m.process("Device: cuda:0") == []
    assert m.process("Loading SAM2 model…") == []
    assert m.process("SAM2 video predictor loaded")[0].event == "tracking.model_loaded"
    assert m.process("Objects: 3 prompt boxes") == []
    assert m.process("Starting tracking in chunks of 60") == []
    assert m.process("Generating annotations")[0].event == "tracking.annotating"
    assert m.process("Dataset: /out/job1") == []
    assert m.process("YOLO labels: 300 boxes") == []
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


def test_publisher_hands_events_to_the_sink():
    got = []
    pub = SyncLogPublisher("tracking-worker", sink=got.append)
    assert pub.enabled
    assert pub.log("info", "tracking.started", "Tracking job started", job_id="1001", tenant_id="1001", seq=1)
    assert got == [{
        "service": "tracking-worker", "level": got[0]["level"], "event": "tracking.started",
        "message": "Tracking job started", "job_id": "1001", "seq": 1, "tenant_id": "1001",
    }]


def test_publisher_never_raises_and_handles_bad_input():
    def boom(_payload):
        raise RuntimeError("sink failed")

    pub = SyncLogPublisher("tracking-worker", sink=boom)
    assert pub.log("bogus-level", "tracking.started", "x") is False
    assert pub.log("info", "tracking.started", "   ") is False
    assert pub.log("info", "tracking.started", "x", job_id="1") is False  # sink error is swallowed


def test_publisher_without_a_sink_drops_events():
    pub = SyncLogPublisher("tracking-worker")
    assert not pub.enabled
    assert pub.log("info", "tracking.started", "x", job_id="1") is False
    pub.start()
    pub.stop()


def test_process_publisher_accessors():
    reset_worker_publisher()
    try:
        pub = get_worker_publisher("tracking-worker", sink=lambda _p: None)
        assert get_worker_publisher("tracking-worker") is pub
    finally:
        reset_worker_publisher()


def test_no_mapped_message_carries_a_path_key_host_or_exception_text():
    leaky = [
        "Error: FileNotFoundError: /srv/data/videos/abc/clip.mp4",
        "Traceback (most recent call last):",
        "Warning: could not read C:\\work\\frames\\0001.png",
        "Worker process exited with code 137",
        "Tracking service error: connect to myaccount.blob.core.windows.net failed",
        "Job abandoned after /var/lib/jobs/7 vanished",
        "Device: NVIDIA RTX 4090",
        "Dataset: /out/job1/dataset.yaml",
    ]
    for line in leaky:
        for ev in WorkerEventMapper().process(line):
            for bad in ("/", "\\", ".net", ".mp4", "Error", "Traceback", "137", "NVIDIA", "myaccount"):
                assert bad not in ev.message, (line, ev.message)


def test_failures_carry_a_category_and_exit_code_stays_in_metadata():
    ev = WorkerEventMapper().process("Worker process exited with code 3")[0]
    assert ev.event == "tracking.failed" and ev.metadata == {"exit_code": 3, "error_category": "worker_crash"}
    assert WorkerEventMapper().process("Worker process exited with code 0") == []


def test_progress_gets_elapsed_time_and_one_milestone_per_ten_percent():
    m = WorkerEventMapper()
    m.process("Video: 100 frames, 10x10 at 25 FPS")
    flags = []
    for done in (5, 9, 10, 15, 25, 26):
        meta = m.process(f"Completed {done}/100 frames.")[0].metadata
        assert "elapsed_seconds" in meta
        flags.append(bool(meta.get("milestone")))
    assert flags == [False, False, True, False, True, False]


def test_chunk_bar_does_not_replace_the_video_total() -> None:
    m = WorkerEventMapper()
    m.process("Video: 492 frames, 640x480 at 30.0 FPS")
    events = m.process("Tracking:  100%|##########| 172/172 [00:10<00:00, 17.2it/s]")
    assert events == []
    m.process("Frame 200: 1 objects")
    assert m.total_frames == 492
    assert m.percent <= 100.0 * 201 / 492 + 0.01


def test_model_ready_is_one_event() -> None:
    m = WorkerEventMapper()
    events = m.process("Loading SAM2 video predictor...") + m.process("SAM2 video predictor loaded.")
    assert [e.event for e in events] == ["tracking.model_loaded"]


def test_the_last_frame_still_reaches_one_hundred_percent() -> None:
    m = WorkerEventMapper()
    m.process("Video: 492 frames, 640x480 at 30.0 FPS")
    m.process("Tracking:  100%|##########| 172/172 [00:10<00:00, 17.2it/s]")
    m.process("Frame 491: 1 objects")
    assert m.percent == 100.0

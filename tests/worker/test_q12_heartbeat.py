"""Q12 Fix 2: a worker that cannot reach the API must stop once its lease is gone.

``_heartbeat_loop`` used to log every non-409 failure and carry on. If the API
is unreachable for longer than the lease, the server expires the lease and
re-queues the run while this worker keeps going; two workers can then write the
same attempt. This proves the loop now treats a persistent failure past the
lease window as a lost lease, and that a single blip followed by a success does
not.
"""

import threading

from foundry_api.dispatch.job_queue import ReceivedMessage
from foundry_api.dispatch.messages import JobKind, JobMessage
from workers.runner import RunContext, Runner, RunnerConfig


class FakeQueue:
    def extend(self, received, visibility_timeout):
        pass

    def delete(self, received):
        pass


class FakeApi:
    """A worker API whose heartbeat fails (or recovers) on demand."""

    def __init__(self, fail_mode):
        self.fail_mode = fail_mode  # "always" | "once"
        self.calls = 0

    def heartbeat(self, job_id, attempt_id, worker_id, **progress):
        self.calls += 1
        if self.fail_mode == "always":
            raise ConnectionError("API unreachable")
        if self.fail_mode == "once" and self.calls == 1:
            raise ConnectionError("API unreachable")
        return {"cancelRequested": False}


def _received():
    msg = JobMessage(
        kind=JobKind.TRACKING_RUN, job_id="1001", attempt_id="a1", request_ref="1001/a1.json"
    )
    return ReceivedMessage(message=msg, message_id="m1", pop_receipt="r1", dequeue_count=1, queue="jobs-tracking")


def _run_loop(api, lease_seconds, heartbeat_seconds, stop_after=None):
    """Run the heartbeat loop until it returns or ``stop_after`` seconds pass."""
    config = RunnerConfig(lease_seconds=lease_seconds, heartbeat_seconds=heartbeat_seconds)
    runner = Runner(FakeQueue(), api, {}, ["jobs-tracking"], config)
    ctx = RunContext("1001", "a1", JobKind.TRACKING_RUN, {}, threading.Event())
    cancel = threading.Event()
    lease_lost = threading.Event()
    stop = threading.Event()

    thread = threading.Thread(
        target=runner._heartbeat_loop, args=(_received(), ctx, cancel, lease_lost, stop)
    )
    thread.start()
    thread.join(timeout=stop_after)
    if thread.is_alive():
        stop.set()
        thread.join(timeout=5)
    return cancel, lease_lost


def test_persistent_failure_past_lease_sets_lease_lost_and_cancel():
    api = FakeApi("always")
    cancel, lease_lost = _run_loop(api, lease_seconds=0.2, heartbeat_seconds=0.05, stop_after=5)
    # The loop gave up: both flags are set and it stopped on its own.
    assert lease_lost.is_set()
    assert cancel.is_set()
    # It failed a few beats (not forever): well under the stop_after budget.
    assert api.calls >= 2


def test_single_failure_then_success_does_not_set_flags():
    api = FakeApi("once")
    cancel, lease_lost = _run_loop(api, lease_seconds=5, heartbeat_seconds=0.05, stop_after=0.6)
    # The one blip recovered; the loop kept beating and never declared the lease lost.
    assert not lease_lost.is_set()
    assert not cancel.is_set()
    # It beat several times (the loop is still alive and healthy).
    assert api.calls >= 2

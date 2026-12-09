"""A queue operation the worker is refused (or whose message is gone) must not stop the work (#131).

The API heartbeat decides whether the run's lease is held. Extending, deleting and poisoning the queue message are
housekeeping: when one fails it is logged, and the message ends by itself when its time-to-live runs out.
"""

import logging
import threading

import pytest
from azure.core.exceptions import HttpResponseError, ResourceNotFoundError

from cvf_core.queue.job_queue import InMemoryJobQueue
from cvf_core.queue.messages import JobKind, JobMessage, poison_queue_for
from cvf_core.worker.runner import ApiConflict, Runner, RunnerConfig

QUEUE = "jobs-tracking"
RUNNER_LOGGER = "cvf_core.worker.runner"


class RefusingQueue(InMemoryJobQueue):
    """The in-memory queue, with the named operations raising ``error`` instead of working."""

    def __init__(self, *refused, error=None):
        super().__init__()
        self.refused = set(refused)
        self.error = error or HttpResponseError("This request is not authorized to perform this operation.")
        self.calls = {"extend": 0, "delete": 0, "move_to_poison": 0}

    def _attempt(self, operation):
        self.calls[operation] += 1
        if operation in self.refused:
            raise self.error

    def extend(self, received, visibility_timeout):
        self._attempt("extend")
        super().extend(received, visibility_timeout)

    def delete(self, received):
        self._attempt("delete")
        super().delete(received)

    def move_to_poison(self, received):
        self._attempt("move_to_poison")
        super().move_to_poison(received)


class Api:
    def __init__(self, claim_error=None, enough_beats=1):
        self.claim_error = claim_error
        self.beats = 0
        self.enough_beats = enough_beats
        self.beaten = threading.Event()
        self.completed = []
        self.failed = []

    def claim(self, job_id, attempt_id, worker_id, dequeue_count):
        if self.claim_error:
            raise self.claim_error
        return {"request": {}}

    def heartbeat(self, job_id, attempt_id, worker_id, **progress):
        self.beats += 1
        if self.beats >= self.enough_beats:
            self.beaten.set()
        return {"cancelRequested": False}

    def complete(self, job_id, attempt_id, worker_id, result):
        self.completed.append(result)
        return {}

    def fail(self, job_id, attempt_id, worker_id, **kwargs):
        self.failed.append(kwargs)
        return {}

    def events(self, job_id, attempt_id, worker_id, events):
        return {}


def _queued(queue):
    queue.send(JobMessage(kind=JobKind.TRACKING_RUN, job_id="1001", attempt_id="a1", request_ref="1001/a1.json"))
    return queue


def _runner(queue, api, handler=lambda ctx: {"ok": True}, **config):
    config.setdefault("heartbeat_seconds", 0.02)
    return Runner(queue, api, {JobKind.TRACKING_RUN: handler}, [QUEUE], RunnerConfig(**config))


def _long_handler(api):
    """Runs until the API has had its beats, or the run is cancelled."""

    def handler(ctx):
        for _ in range(500):
            if api.beaten.wait(0.01) or ctx.cancelled:
                break
        ctx.check_cancel()
        return {"ok": True}

    return handler


# 403 for a role without messages/write; 404 once the message has expired or been taken by another delivery; 400 when
# the new visibility timeout would end after the message expires.
@pytest.mark.parametrize("error", [
    HttpResponseError("AuthorizationPermissionMismatch"),
    ResourceNotFoundError("MessageNotFound"),
    HttpResponseError("OutOfRangeQueryParameterValue"),
], ids=["forbidden", "expired", "close-to-expiry"])
def test_refused_extend_still_sends_the_heartbeat_and_keeps_the_lease(error):
    queue = _queued(RefusingQueue("extend", error=error))
    api = Api(enough_beats=25)  # 25 beats of 0.02 s is well past the 0.2 s lease window
    assert _runner(queue, api, _long_handler(api), lease_seconds=0.2).run_once()
    assert api.beats >= 25
    assert api.completed == [{"ok": True}]
    assert api.failed == []


def test_refused_extend_is_warned_once_per_run(caplog):
    queue = _queued(RefusingQueue("extend"))
    api = Api(enough_beats=8)
    runner = _runner(queue, api, _long_handler(api))
    with caplog.at_level(logging.DEBUG, logger=RUNNER_LOGGER):
        runner.run_once()
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1
    assert "extend" in warnings[0].getMessage()
    assert queue.calls["extend"] >= 3
    assert all(r.exc_info is None for r in caplog.records if r.levelno < logging.WARNING)


def test_lookup_error_from_extend_still_means_the_lease_is_lost():
    queue = _queued(RefusingQueue("extend", error=LookupError("Stale pop receipt")))
    api = Api(enough_beats=1000)
    _runner(queue, api, _long_handler(api)).run_once()
    assert api.completed == []
    assert api.failed == []


@pytest.mark.parametrize("error", [None, ResourceNotFoundError("MessageNotFound")], ids=["forbidden", "expired"])
def test_refused_delete_after_complete_is_logged_and_not_a_report_failure(error, caplog):
    queue = _queued(RefusingQueue("delete", error=error))
    api = Api()
    with caplog.at_level(logging.WARNING, logger=RUNNER_LOGGER):
        assert _runner(queue, api).run_once()
    assert api.completed == [{"ok": True}]
    assert queue.calls["delete"] == 1
    assert "delete" in caplog.text
    assert "Could not report the outcome" not in caplog.text


def test_refused_delete_after_a_final_failure_is_logged(caplog):
    queue = _queued(RefusingQueue("delete"))
    api = Api()

    def handler(ctx):
        raise ValueError("boom")

    # A job kind with no handler fails for good, which deletes the message.
    runner = Runner(queue, api, {JobKind.REANCHOR_RUN: handler}, [QUEUE], RunnerConfig())
    with caplog.at_level(logging.WARNING, logger=RUNNER_LOGGER):
        assert runner.run_once()
    assert [f["retryable"] for f in api.failed] == [False]
    assert queue.calls["delete"] == 1
    assert "Could not report the outcome" not in caplog.text


def test_refused_delete_of_a_redundant_delivery_does_not_crash(caplog):
    queue = _queued(RefusingQueue("delete"))
    with caplog.at_level(logging.WARNING, logger=RUNNER_LOGGER):
        assert _runner(queue, Api(claim_error=ApiConflict("already claimed"))).run_once()
    assert queue.calls["delete"] == 1
    assert "delete" in caplog.text


def test_refused_move_to_poison_does_not_crash(caplog):
    queue = _queued(RefusingQueue("move_to_poison"))
    queue.receive(QUEUE, 0)  # one earlier delivery
    api = Api()
    with caplog.at_level(logging.WARNING, logger=RUNNER_LOGGER):
        assert _runner(queue, api, max_dequeue=1).run_once()
    assert [f["retryable"] for f in api.failed] == [False]
    assert queue.calls["move_to_poison"] == 1
    assert queue.depth(QUEUE) == 1
    assert queue.depth(poison_queue_for(QUEUE)) == 0
    assert "poison" in caplog.text

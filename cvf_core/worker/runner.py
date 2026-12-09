"""Queue-driven worker runtime.

One loop for every job kind: receive a message, claim the run through the
worker API, run the handler while a heartbeat thread keeps the queue message
and the run lease alive, then report the outcome. Handlers know nothing about
queues or leases; they get a :class:`RunContext`.

The run lease the API holds is the one that counts. The queue message is housekeeping: an extend, delete or poison move
that fails is logged and the work goes on; the message ends by itself when its time-to-live runs out.

``WORKER_MODE=single`` handles one message and returns (ACA Job);
``loop`` polls with backoff (local compose); ``assigned`` runs the one attempt a connector already claimed for it on a
user's machine (:meth:`Runner.run_assigned`): no queue, a run token instead of a shared secret.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from cvf_core.queue.job_queue import JobQueue, ReceivedMessage
from cvf_core.queue.messages import JobKind
from cvf_core.worker.events import EventBuffer
from cvf_core.worker.liveness import touch

# Process exit codes of an assigned run (the connector only logs them; the server already knows the outcome).
EXIT_COMPLETED, EXIT_FAILED, EXIT_CANCELLED, EXIT_LEASE_LOST = 0, 1, 2, 3

logger = logging.getLogger(__name__)


class Cancelled(Exception):
    """Raised by a handler (via ``ctx.check_cancel``) when the run was cancelled."""


class NonRetryable(Exception):
    """A failure that retrying cannot fix. ``safe_message`` is shown to the user."""

    def __init__(self, safe_message: str) -> None:
        super().__init__(safe_message)
        self.safe_message = safe_message


class ApiConflict(Exception):
    """The worker API answered 409 (already claimed, finished, cancelled or lease lost)."""

    def __init__(self, detail: str = "") -> None:
        super().__init__(detail)
        self.detail = detail


class WorkerApi(Protocol):
    def get_request(self, job_id: str, attempt_id: str) -> dict[str, Any]: ...

    def claim(self, job_id: str, attempt_id: str, worker_id: str, dequeue_count: int) -> dict[str, Any]: ...

    def heartbeat(self, job_id: str, attempt_id: str, worker_id: str, **progress: Any) -> dict[str, Any]: ...

    def complete(self, job_id: str, attempt_id: str, worker_id: str, result: dict[str, Any]) -> dict[str, Any]: ...

    def fail(self, job_id: str, attempt_id: str, worker_id: str, *, safe_message: str,
             retryable: bool, cancelled: bool = False) -> dict[str, Any]: ...

    def events(self, job_id: str, attempt_id: str, worker_id: str, events: list[dict[str, Any]]) -> dict[str, Any]: ...


class HttpWorkerApi:
    """The worker API over HTTPS, with the shared secret (local) or a fresh Entra token for every request (cloud)."""

    def __init__(
        self, base_url: str, secret: str = "", timeout: float = 30.0, client=None,
        token_provider: Callable[[], str] | None = None, token_holder: Any = None,
    ) -> None:
        import httpx

        # With a holder (assigned mode) the bearer is the run token, read afresh for every request, and every
        # heartbeat answer's new token replaces it.
        self._holder = token_holder
        if client is not None:
            self._client = client
        elif token_holder is not None:
            holder = token_holder

            class _RunToken(httpx.Auth):
                def auth_flow(self, request):
                    request.headers["Authorization"] = f"Bearer {holder.get()}"
                    yield request

            self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, auth=_RunToken())
        elif token_provider is not None:
            class _FreshToken(httpx.Auth):
                """Asks for the token on every request; the credential caches it and renews it before it expires."""

                def auth_flow(self, request):
                    request.headers["Authorization"] = f"Bearer {token_provider()}"
                    yield request

            self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, auth=_FreshToken())
        else:
            self._client = httpx.Client(
                base_url=base_url.rstrip("/"), timeout=timeout, headers={"Authorization": f"Bearer {secret}"}
            )

    def _post(self, job_id: str, attempt_id: str, action: str, body: dict[str, Any]) -> dict[str, Any]:
        res = self._client.post(f"/internal/v1/worker/jobs/{job_id}/attempts/{attempt_id}/{action}", json=body)
        if res.status_code == 409:
            raise ApiConflict(res.json().get("detail", ""))
        res.raise_for_status()
        return res.json()

    def get_request(self, job_id, attempt_id):
        """The request document and the lease timings of a run the server already claimed for this worker."""
        res = self._client.get(f"/internal/v1/worker/jobs/{job_id}/attempts/{attempt_id}/request")
        if res.status_code == 409:
            raise ApiConflict(res.json().get("detail", ""))
        res.raise_for_status()
        return res.json()

    def claim(self, job_id, attempt_id, worker_id, dequeue_count):
        return self._post(job_id, attempt_id, "claim", {"workerId": worker_id, "dequeueCount": dequeue_count})

    def heartbeat(self, job_id, attempt_id, worker_id, **progress):
        body = {"workerId": worker_id}
        for key, wire in (("stage", "stage"), ("progress", "progress"),
                          ("current_frame", "currentFrame"), ("total_frames", "totalFrames"),
                          ("details", "details")):
            if progress.get(key) not in (None, ""):
                body[wire] = progress[key]
        answer = self._post(job_id, attempt_id, "heartbeat", body)
        fresh = answer.get("runToken")
        if self._holder is not None and fresh:
            self._holder.set(fresh)
        return answer

    def complete(self, job_id, attempt_id, worker_id, result):
        return self._post(job_id, attempt_id, "complete", {"workerId": worker_id, "result": result})

    def events(self, job_id, attempt_id, worker_id, events):
        return self._post(job_id, attempt_id, "events:batch", {"workerId": worker_id, "events": events})

    def fail(self, job_id, attempt_id, worker_id, *, safe_message, retryable, cancelled=False):
        return self._post(job_id, attempt_id, "fail", {
            "workerId": worker_id, "safeMessage": safe_message, "retryable": retryable, "cancelled": cancelled,
        })


@dataclass
class RunContext:
    """What a handler sees: the request, progress reporting and cancellation."""

    job_id: str
    attempt_id: str
    kind: JobKind
    request: dict[str, Any]
    cancel_event: threading.Event
    _progress: dict[str, Any] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    # Set by the runner: queues one event for the API (never blocks).
    _emit: Callable[[dict[str, Any]], None] | None = None

    def emit(self, event: dict[str, Any]) -> None:
        """Send a log/progress event to the job's live stream (best effort)."""
        if self._emit is not None:
            self._emit(event)

    def report(self, stage: str = "", progress: float | None = None,
               current_frame: int | None = None, total_frames: int | None = None,
               details: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._progress = {
                "stage": stage or self._progress.get("stage", ""),
                "progress": progress if progress is not None else self._progress.get("progress"),
                "current_frame": current_frame if current_frame is not None else self._progress.get("current_frame"),
                "total_frames": total_frames if total_frames is not None else self._progress.get("total_frames"),
                "details": details if details is not None else self._progress.get("details"),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._progress)

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()


Handler = Callable[[RunContext], dict[str, Any]]


@dataclass
class RunnerConfig:
    lease_seconds: int = 300
    heartbeat_seconds: int = 60
    max_dequeue: int = 3
    poll_min_seconds: float = 1.0
    poll_max_seconds: float = 10.0
    worker_id: str = field(default_factory=lambda: f"worker-{uuid.uuid4().hex[:8]}")


class Runner:
    def __init__(self, queue: JobQueue | None, api: WorkerApi, handlers: dict[JobKind, Handler],
                 queues: list[str], config: RunnerConfig | None = None) -> None:
        self._queue = queue
        self._api = api
        self._handlers = handlers
        self._queues = queues
        self.config = config or RunnerConfig()
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    # -- loop modes -----------------------------------------------------------

    def run_forever(self) -> None:
        delay = self.config.poll_min_seconds
        while not self._stop.is_set():
            touch()
            if self.run_once():
                delay = self.config.poll_min_seconds
            else:
                self._stop.wait(delay)
                delay = min(delay * 2, self.config.poll_max_seconds)

    def run_assigned(self, job_id: str, attempt_id: str, kind: JobKind) -> int:
        """Run the one attempt a connector claimed for this process, then return the process exit code.

        There is no queue message to claim, extend, delete or poison (``queue`` is ``None`` in this mode): the server
        already holds the lease for this worker, so the request document is fetched without claiming, and from the
        first heartbeat on the path is the one a queued message takes.
        """
        try:
            claimed = self._api.get_request(job_id, attempt_id)
        except ApiConflict:
            logger.warning("The run %s/%s is no longer assigned to this worker", job_id, attempt_id)
            return EXIT_LEASE_LOST
        return self._execute(job_id, attempt_id, kind, claimed["request"], None)

    def run_once(self) -> bool:
        """Process at most one message. ``True`` when one was handled."""
        assert self._queue is not None, "run_once needs a queue"
        for name in self._queues:
            received = self._queue.receive(name, self.config.lease_seconds)
            if received is not None:
                self._handle(received)
                return True
        return False

    # -- one message ----------------------------------------------------------------

    def _handle(self, received: ReceivedMessage) -> None:
        msg = received.message
        worker_id = self.config.worker_id
        assert self._queue is not None

        if received.dequeue_count > self.config.max_dequeue:
            self._poison(received)
            return

        try:
            claimed = self._api.claim(msg.job_id, msg.attempt_id, worker_id, received.dequeue_count)
        except ApiConflict:
            # Already finished, cancelled or owned by someone else: this
            # delivery is redundant.
            self._delete(received)
            return
        except Exception:
            logger.exception("Claim failed for %s/%s; leaving the message to reappear", msg.job_id, msg.attempt_id)
            return
        self._execute(msg.job_id, msg.attempt_id, msg.kind, claimed["request"], received)

    def _execute(
        self, job_id: str, attempt_id: str, kind: JobKind, request: dict[str, Any], received: ReceivedMessage | None,
    ) -> int:
        """From the first heartbeat to the reported outcome, for a claimed run. ``received`` is the queue message
        behind it, or ``None`` for an assigned run. Returns the exit code of an assigned run."""
        worker_id = self.config.worker_id
        handler = self._handlers.get(kind)
        cancel = threading.Event()
        ctx = RunContext(job_id, attempt_id, kind, request, cancel)
        buffer = EventBuffer(lambda batch: self._api.events(job_id, attempt_id, worker_id, batch))
        ctx._emit = buffer.emit
        lease_lost = threading.Event()
        stop_beat = threading.Event()
        try:
            # First heartbeat right away: STARTING -> RUNNING, and an early
            # look at a cancel requested while the run was waiting.
            view = self._api.heartbeat(job_id, attempt_id, worker_id)
            if view.get("cancelRequested"):
                cancel.set()
        except Exception:
            logger.warning("Initial heartbeat failed for %s/%s", job_id, attempt_id, exc_info=True)
        beat = threading.Thread(
            target=self._heartbeat_loop, args=(received, ctx, cancel, lease_lost, stop_beat), daemon=True
        )
        beat.start()
        try:
            if handler is None:
                raise NonRetryable("This worker cannot run that kind of job.")
            result = handler(ctx)
            outcome = ("complete", result, "", False, False)
        except Cancelled:
            outcome = ("fail", None, "Cancelled by the user.", False, True)
        except NonRetryable as exc:
            outcome = ("fail", None, exc.safe_message, False, False)
        except Exception:
            logger.exception("Handler crashed for %s/%s", job_id, attempt_id)
            outcome = ("fail", None, "The job failed unexpectedly.", True, False)
        finally:
            stop_beat.set()
            beat.join(timeout=self.config.heartbeat_seconds + 5)
            buffer.close()

        if lease_lost.is_set():
            logger.warning("Lease lost for %s/%s; discarding the outcome", job_id, attempt_id)
            return EXIT_LEASE_LOST  # another worker owns the run now; do not touch the message
        self._report(job_id, attempt_id, received, worker_id, outcome)
        if outcome[0] == "complete":
            return EXIT_COMPLETED
        return EXIT_CANCELLED if outcome[4] else EXIT_FAILED

    def _report(self, job_id: str, attempt_id: str, received: ReceivedMessage | None, worker_id: str,
                outcome: tuple) -> None:
        kind, result, message, retryable, cancelled = outcome
        try:
            if kind == "complete":
                self._api.complete(job_id, attempt_id, worker_id, result)
                self._delete(received)
            elif retryable:
                # Leave the message: it reappears after the visibility timeout
                # and the next claim counts as another attempt. (An assigned run goes back in its pool's line.)
                self._api.fail(job_id, attempt_id, worker_id, safe_message=message, retryable=True)
            else:
                self._api.fail(job_id, attempt_id, worker_id, safe_message=message,
                               retryable=False, cancelled=cancelled)
                self._delete(received)
        except ApiConflict:
            logger.warning("Outcome for %s/%s was rejected (state changed)", job_id, attempt_id)
        except Exception:
            logger.exception("Could not report the outcome for %s/%s", job_id, attempt_id)

    def _delete(self, received: ReceivedMessage | None) -> None:
        """Remove the message. A failure is logged: a later delivery is answered 409 at claim, or the message expires."""
        if received is None or self._queue is None:
            return
        try:
            self._queue.delete(received)
        except Exception:
            logger.warning("Could not delete the queue message for %s/%s",
                           received.message.job_id, received.message.attempt_id, exc_info=True)

    def _poison(self, received: ReceivedMessage) -> None:
        msg = received.message
        try:
            self._api.claim(msg.job_id, msg.attempt_id, self.config.worker_id, received.dequeue_count)
            self._api.fail(msg.job_id, msg.attempt_id, self.config.worker_id,
                           safe_message="The job failed after repeated attempts.", retryable=False)
        except Exception:
            logger.warning("Could not mark %s/%s failed before moving it to poison", msg.job_id, msg.attempt_id)
        try:
            self._queue.move_to_poison(received)
        except Exception:
            logger.warning("Could not move the message for %s/%s to the poison queue",
                           msg.job_id, msg.attempt_id, exc_info=True)

    def _heartbeat_loop(self, received, ctx, cancel, lease_lost, stop) -> None:
        job_id, attempt_id = ctx.job_id, ctx.attempt_id
        last_success = time.monotonic()
        extend_warned = False
        while not stop.wait(self.config.heartbeat_seconds):
            touch()
            try:
                if received is not None and self._queue is not None:
                    try:
                        self._queue.extend(received, self.config.lease_seconds)
                    except LookupError:
                        raise
                    except Exception as exc:
                        # Refused, or the message is gone or about to expire. The API heartbeat below still decides
                        # whether the lease is held. This repeats on every beat, so only the first one is a warning.
                        if extend_warned:
                            logger.debug("Could not extend the queue message for %s/%s: %s", job_id, attempt_id, exc)
                        else:
                            extend_warned = True
                            logger.warning("Could not extend the queue message for %s/%s; carrying on with the "
                                           "API heartbeat", job_id, attempt_id, exc_info=True)
                view = self._api.heartbeat(job_id, attempt_id, self.config.worker_id, **ctx.snapshot())
                last_success = time.monotonic()
                if view.get("cancelRequested"):
                    cancel.set()
            except ApiConflict:
                lease_lost.set()
                cancel.set()
                return
            except LookupError:
                lease_lost.set()
                cancel.set()
                return
            except Exception:
                # A persistent non-409 failure (API down, 500, timeout) means the
                # lease can no longer be assumed held: once we are past the lease
                # window without a successful beat, stop and let the handler cancel.
                if time.monotonic() - last_success > self.config.lease_seconds:
                    logger.warning(
                        "Heartbeat has failed past the lease window for %s/%s; treating lease as lost",
                        job_id, attempt_id,
                    )
                    lease_lost.set()
                    cancel.set()
                    return
                logger.warning("Heartbeat failed for %s/%s; will retry", job_id, attempt_id, exc_info=True)


__all__ = [
    "Runner", "RunnerConfig", "RunContext", "Handler", "WorkerApi", "HttpWorkerApi",
    "Cancelled", "NonRetryable", "ApiConflict",
    "EXIT_COMPLETED", "EXIT_FAILED", "EXIT_CANCELLED", "EXIT_LEASE_LOST",
]

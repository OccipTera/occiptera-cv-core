"""The queue worker loop every worker service runs.

A service package calls :func:`run_worker` from its own ``main`` with the queues it consumes and the handlers it
registers, so the tracking image never imports Ultralytics and the training image never imports SAM 2:

    python -m media_worker.main | tracking_worker.main | training_worker.main

Environment: ``WORKER_API_URL``, ``WORKER_SHARED_SECRET`` (local) or ``WORKER_API_SCOPE`` (cloud, e.g.
``api://<api app id>/.default``),
``AZURE_QUEUE_CONNECTION_STRING`` (or ``AZURE_QUEUE_ACCOUNT_URL``),
``WORKER_QUEUES`` (comma list; each service has its own default) and ``WORKER_MODE``
(``loop`` keeps polling; ``single`` handles one message and exits; ``assigned`` runs the one attempt a connector
claimed on a user's machine and exits with a code, see :func:`run_assigned_worker`).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Callable

from cvf_core.queue.job_queue import AzureJobQueue
from cvf_core.queue.messages import JobKind
from cvf_core.settings.source import ensure_settings_sources
from cvf_core.settings.tunables import get_tunables
from cvf_core.worker.artifacts import forbidden_environment
from cvf_core.worker.artifacts.context import AssignedContext, TokenHolder, set_assigned_context
from cvf_core.worker.envconfig import env_float, env_list, env_str, set_env, worker_mode
from cvf_core.worker.runner import HttpWorkerApi, Runner, RunnerConfig

logger = logging.getLogger("cvf_core.worker.main")

# A service's handlers by job kind. Built lazily so heavy imports happen only in the service that needs them.
HandlerLoader = Callable[[], dict[JobKind, Callable]]


def build_runner(default_queues: str, handler_loader: HandlerLoader) -> Runner:
    """Wire the queue, the worker API and the handlers a service registers (see ``run_worker``)."""
    tunables = get_tunables()
    connection = env_str("AZURE_QUEUE_CONNECTION_STRING")
    account_url = env_str("AZURE_QUEUE_ACCOUNT_URL")
    if not (connection or account_url):
        raise SystemExit("Set AZURE_QUEUE_CONNECTION_STRING or AZURE_QUEUE_ACCOUNT_URL")
    secret = env_str("WORKER_SHARED_SECRET")
    api_scope = env_str("WORKER_API_SCOPE")
    api_url = env_str("WORKER_API_URL")
    if not api_url or not (secret or api_scope):
        raise SystemExit("Set WORKER_API_URL and either WORKER_SHARED_SECRET (local) or WORKER_API_SCOPE (cloud)")

    credential = None
    if not connection:
        from azure.identity import DefaultAzureCredential

        credential = DefaultAzureCredential()
    queue = AzureJobQueue(
        connection_string=connection or None,
        account_url=account_url or None,
        credential=credential,
        prefix=tunables.dispatch_queue_prefix,
    )
    queues = env_list("WORKER_QUEUES", default_queues)
    queue.ensure_queues(queues + [q + "-poison" for q in queues])

    handlers = handler_loader()
    config = RunnerConfig(
        lease_seconds=tunables.dispatch_lease_seconds,
        heartbeat_seconds=tunables.dispatch_heartbeat_seconds,
        max_dequeue=tunables.dispatch_max_dequeue,
        worker_id=f"{socket.gethostname()}-{os.getpid()}",
    )
    # The runner receives from logical queue names; the adapter adds the prefix.
    if api_scope and not secret:
        # Cloud: the container's managed identity gets a token for the API (its ``Worker`` app role), renewed as needed.
        from azure.identity import DefaultAzureCredential

        identity = DefaultAzureCredential()
        api = HttpWorkerApi(api_url, token_provider=lambda: identity.get_token(api_scope).token)
    else:
        api = HttpWorkerApi(api_url, secret)
    return Runner(queue, api, handlers, queues, config)


def read_run_token(stream=None) -> str:
    """The run token, one JSON line ``{"runToken": "..."}`` on stdin, then stdin is done. Never logged, never in the environment."""
    line = (stream or sys.stdin).readline()
    try:
        token = json.loads(line).get("runToken", "")
    except (ValueError, AttributeError):
        token = ""
    if not isinstance(token, str) or not token:
        raise SystemExit("WORKER_MODE=assigned needs the run token as a JSON line on stdin")
    return token


def prepare_assigned_environment() -> None:
    """Point the paths the handlers already read at the folders the connector gave this run.

    Generic for every workload: the run folder becomes ``UPLOAD_DIR`` (scratch and staging), and the connector's input cache
    holds the cached video, kept between runs (``WORKER_VIDEO_CACHE_PERSIST``), and the model folder holds model files. Must run before the handlers are imported,
    because they read these paths when they load.
    """
    run_dir = env_str("OCCIPLAB_RUN_DIR")
    if not run_dir:
        raise SystemExit("WORKER_MODE=assigned needs OCCIPLAB_RUN_DIR")
    set_env("UPLOAD_DIR", run_dir)
    cache_dir = env_str("OCCIPLAB_CACHE_DIR")
    if cache_dir:
        set_env("SAM2_VIDEO_CACHE_DIR", str(Path(cache_dir) / "videos"))
        set_env("WORKER_VIDEO_CACHE_PERSIST", "1")
    # The connector's per-role model folder, kept between runs: where a model file fetched on first use is kept, so it is
    # downloaded once per machine and not once per run.
    model_dir = env_str("OCCIPLAB_MODEL_DIR")
    if model_dir and not env_str("SAM2_CHECKPOINT_DIR"):
        set_env("SAM2_CHECKPOINT_DIR", str(Path(model_dir) / "checkpoints"))


def run_assigned_worker(handler_loader: HandlerLoader) -> int:
    """Run the one attempt this process was started for and return its exit code (0 completed, 1 failed, 2 cancelled, 3 lease lost).

    Refuses to start when any storage or queue credential is present in the environment: a worker on a user's machine reaches
    storage only through the links the API signs for this run, so a key here means it leaked.
    """
    leaked = forbidden_environment()
    if leaked:
        raise SystemExit(
            "WORKER_MODE=assigned refuses to start: credential settings are present in the environment "
            f"({', '.join(leaked)}). A worker on a user's machine must not hold storage or queue credentials."
        )
    job_id, attempt_id = env_str("OCCIPLAB_JOB_ID"), env_str("OCCIPLAB_ATTEMPT_ID")
    kind, worker_id, api_url = env_str("OCCIPLAB_KIND"), env_str("OCCIPLAB_WORKER_ID"), env_str("WORKER_API_URL")
    if not (job_id and attempt_id and kind and worker_id and api_url):
        raise SystemExit(
            "WORKER_MODE=assigned needs OCCIPLAB_JOB_ID, OCCIPLAB_ATTEMPT_ID, OCCIPLAB_KIND, OCCIPLAB_WORKER_ID and WORKER_API_URL"
        )
    holder = TokenHolder(read_run_token())
    prepare_assigned_environment()
    set_assigned_context(AssignedContext(api_url.rstrip("/"), job_id, attempt_id, holder))

    tunables = get_tunables()
    config = RunnerConfig(
        lease_seconds=tunables.dispatch_lease_seconds, heartbeat_seconds=tunables.dispatch_heartbeat_seconds,
        max_dequeue=tunables.dispatch_max_dequeue, worker_id=worker_id,
    )
    runner = Runner(None, HttpWorkerApi(api_url, token_holder=holder), handler_loader(), [], config)
    signal.signal(signal.SIGTERM, lambda *_: runner.stop())
    logger.info("Worker %s running %s %s/%s", worker_id, kind, job_id, attempt_id)
    return runner.run_assigned(job_id, attempt_id, JobKind(kind))


def run_worker(default_queues: str, handler_loader: HandlerLoader) -> None:
    """Run a worker service until it is told to stop (or, in ``single`` mode, until it has handled one message)."""
    logging.basicConfig(
        level=env_str("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Where the settings came from (profile, store), names only; the load itself ran on the first read above.
    logger.info(ensure_settings_sources().summary())
    if worker_mode() == "assigned":
        raise SystemExit(run_assigned_worker(handler_loader))
    runner = build_runner(default_queues, handler_loader)
    signal.signal(signal.SIGTERM, lambda *_: runner.stop())
    signal.signal(signal.SIGINT, lambda *_: runner.stop())
    mode = worker_mode()
    logger.info("Worker %s starting in %s mode", runner.config.worker_id, mode)
    if mode == "single":
        # ACA Job: wait (bounded) for one message, process it, exit.
        end = time.monotonic() + env_float("WORKER_SINGLE_WAIT_SECONDS", 30.0, minimum=0)
        while time.monotonic() < end and not runner.run_once():
            time.sleep(1)
    else:
        runner.run_forever()

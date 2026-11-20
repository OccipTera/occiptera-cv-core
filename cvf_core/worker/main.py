"""Worker entry point for queue dispatch (plan 03).

    python -m workers.main

Environment: ``WORKER_API_URL``, ``WORKER_SHARED_SECRET`` (local) or ``WORKER_API_SCOPE`` (cloud, e.g.
``api://<api app id>/.default``),
``AZURE_QUEUE_CONNECTION_STRING`` (or ``AZURE_QUEUE_ACCOUNT_URL``),
``WORKER_QUEUES`` (comma list, default ``jobs-tracking,jobs-reanchor``) and ``WORKER_MODE``
(``loop`` keeps polling; ``single`` handles one message and exits).
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import time

from foundry_api.config.tunables import get_tunables
from foundry_api.dispatch.job_queue import AzureJobQueue
from foundry_api.dispatch.messages import JobKind
from workers.envconfig import env_float, env_list, env_str, worker_mode
from workers.runner import HttpWorkerApi, Runner, RunnerConfig

logger = logging.getLogger("workers.main")


def build_runner() -> Runner:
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
    queues = env_list("WORKER_QUEUES", "jobs-tracking,jobs-reanchor")
    queue.ensure_queues(queues + [q + "-poison" for q in queues])

    # Register only the handlers whose queues this worker consumes: the
    # tracking image carries SAM 2, the training image carries Ultralytics.
    handlers = {}
    if {"jobs-tracking", "jobs-reanchor"} & set(queues):
        from workers.handlers.reanchor import run_reanchor
        from workers.handlers.tracking import run_tracking

        handlers[JobKind.TRACKING_RUN] = run_tracking
        handlers[JobKind.REANCHOR_RUN] = run_reanchor
    if "jobs-media" in queues:
        from workers.handlers.probe import run_probe

        handlers[JobKind.MEDIA_PROBE] = run_probe
        from workers.handlers.quality import run_quality

        handlers[JobKind.QUALITY_RUN] = run_quality
        from workers.handlers.export import run_export

        handlers[JobKind.DATASET_EXPORT] = run_export
    if "jobs-training" in queues:
        from workers.handlers.training import run_training

        handlers[JobKind.TRAINING_RUN] = run_training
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


def main() -> None:
    logging.basicConfig(
        level=env_str("LOG_LEVEL", "INFO").upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    runner = build_runner()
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


if __name__ == "__main__":
    main()

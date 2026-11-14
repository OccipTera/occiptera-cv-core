"""common_logging — the shared logging client for every API and worker.

One interface, one event schema, one sanitization layer, one bounded
async publisher. Services never implement their own transports:

    from common_logging import get_logger, start_publisher, stop_publisher

    await start_publisher()                      # once, at process start
    log = get_logger("tracking-worker", job_id="1001")
    log.info(event="tracking.started", message="Tracking job started")
    await stop_publisher()                       # once, at shutdown

The package imports cleanly without the ``nats`` dependency installed
(lazy import in the transport), so unit tests and tooling can use it with
a fake transport.
"""

from __future__ import annotations

import logging
import os

from common_logging.logger import ServiceLogger, level_from_env
from common_logging.metrics import PublisherMetrics
from common_logging.publisher import BoundedAsyncPublisher, build_event
from common_logging.schema import Level, LogEvent, new_event_id, parse_level
from common_logging.sanitize import SanitizationStats, redact
from common_logging.stdlib_handler import CommonLoggingHandler, install_stdlib_bridge
from common_logging.transport import NatsTransport, Transport, TransportDown
from common_logging.worker_log import (
    MappedEvent,
    SyncLogPublisher,
    WorkerEventMapper,
    get_worker_publisher,
    reset_worker_publisher,
)

__all__ = [
    "BoundedAsyncPublisher",
    "build_event",
    "CommonLoggingHandler",
    "Level",
    "LogEvent",
    "NatsTransport",
    "PublisherMetrics",
    "SanitizationStats",
    "install_stdlib_bridge",
    "MappedEvent",
    "ServiceLogger",
    "SyncLogPublisher",
    "Transport",
    "TransportDown",
    "WorkerEventMapper",
    "get_logger",
    "get_publisher",
    "get_worker_publisher",
    "new_event_id",
    "parse_level",
    "redact",
    "reset_worker_publisher",
    "start_publisher",
    "stop_publisher",
]

# Process-wide publisher (one per process).
_publisher: BoundedAsyncPublisher | None = None
_noop_warned = False


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


async def start_publisher(
    transport: Transport | None = None,
    metrics: PublisherMetrics | None = None,
) -> BoundedAsyncPublisher:
    """Create and start the process-wide publisher (async — call from the
    process lifespan / main). ``transport=None`` builds a
    :class:`NatsTransport` from ``NATS_URL`` / ``NATS_AUTH_TOKEN``; tests
    pass a fake transport."""
    global _publisher
    if _publisher is not None:
        return _publisher
    if transport is None:
        transport = NatsTransport()
    _publisher = BoundedAsyncPublisher(
        transport,
        queue_size=_env_int("LOG_QUEUE_SIZE", 1000),
        error_queue_size=_env_int("LOG_ERROR_QUEUE_SIZE", 256),
        batch_size=_env_int("LOG_BATCH_SIZE", 32),
        batch_interval_s=_env_float("LOG_BATCH_INTERVAL_MS", 50) / 1000.0,
        shutdown_flush_s=_env_float("LOG_SHUTDOWN_FLUSH_MS", 2000) / 1000.0,
        metrics=metrics,
    )
    await _publisher.start()
    return _publisher


def get_publisher() -> BoundedAsyncPublisher | None:
    """The running process-wide publisher, or ``None`` when not started."""
    return _publisher


async def stop_publisher() -> None:
    """Bounded graceful flush + transport close. Safe to call twice."""
    global _publisher
    if _publisher is None:
        return
    publisher, _publisher = _publisher, None
    await publisher.stop()


def get_logger(
    service: str,
    *,
    job_id: str | None = None,
    tenant_id: str | None = None,
    level: int | None = None,
) -> ServiceLogger:
    """A bound logger. When no publisher is running (unit tests, tooling,
    a misconfigured process) it returns a local-only logger so the first
    log call never crashes the process."""
    global _noop_warned
    if _publisher is None:
        if not _noop_warned:
            logging.getLogger("common_logging").warning(
                "common_logging publisher not started; %s logs are local-only", service
            )
            _noop_warned = True
        return _NoopServiceLogger(service)
    return ServiceLogger(
        _publisher,
        service,
        job_id=job_id,
        tenant_id=tenant_id,
        level=level if level is not None else level_from_env(),
    )


class _NoopServiceLogger:
    """Local-only stand-in when the publisher is absent."""

    def __init__(self, service: str) -> None:
        self._log = logging.getLogger(f"common_logging.{service}")

    def _emit(self, level: int, event: str, message: str) -> None:
        self._log.log(level, "%s: %s", event, message)

    def debug(self, event: str, message: str, **metadata) -> None:
        self._emit(logging.DEBUG, event, message)

    def info(self, event: str, message: str, **metadata) -> None:
        self._emit(logging.INFO, event, message)

    def warning(self, event: str, message: str, **metadata) -> None:
        self._emit(logging.WARNING, event, message)

    def error(self, event: str, message: str, exc: BaseException | None = None, **metadata) -> None:
        self._emit(logging.ERROR, event, message)

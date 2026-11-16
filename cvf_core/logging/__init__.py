"""common_logging - the event schema, sanitizer and worker line mapper.

Live log delivery is the API's job now (Redis Streams + SSE); this package only
keeps the pieces both the API and the workers still share:

* ``schema``    - the event model and levels
* ``sanitize``  - redaction of secrets and paths before an event leaves a process
* ``metrics``   - counters for sanitization
* ``worker_log``- turns a worker's stdout lines into curated events
"""

from __future__ import annotations

from common_logging.metrics import PublisherMetrics
from common_logging.sanitize import SanitizationStats, redact
from common_logging.schema import Level, LogEvent, new_event_id, parse_level
from common_logging.worker_log import (
    MappedEvent,
    SyncLogPublisher,
    WorkerEventMapper,
    get_worker_publisher,
    reset_worker_publisher,
)

__all__ = [
    "Level",
    "LogEvent",
    "MappedEvent",
    "PublisherMetrics",
    "SanitizationStats",
    "SyncLogPublisher",
    "WorkerEventMapper",
    "get_worker_publisher",
    "new_event_id",
    "parse_level",
    "redact",
    "reset_worker_publisher",
]

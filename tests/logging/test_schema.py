"""Standard event creation, validation, and ULID behavior."""

import json
import time

import pytest

from cvf_core.logging.schema import (
    Level,
    LogEvent,
    event_id_timestamp,
    new_event_id,
    parse_level,
)


def test_event_creation_standard_shape():
    ev = LogEvent(
        level="INFO",
        service="tracking-worker",
        event="tracking.started",
        message="Tracking job started",
        job_id="1001",
        tenant_id="1001",
        seq=1,
    )
    payload = json.loads(ev.to_json())
    assert payload["level"] == "INFO"
    assert payload["service"] == "tracking-worker"
    assert payload["event"] == "tracking.started"
    assert payload["message"] == "Tracking job started"
    assert payload["job_id"] == "1001"
    assert payload["tenant_id"] == "1001"
    assert payload["seq"] == 1
    assert len(payload["event_id"]) == 26
    assert payload["ts"].endswith("Z")
    assert "metadata" not in payload  # omitted when empty


def test_subject_routing():
    with_job = LogEvent(Level.INFO, "s", "job.started", "m", job_id="42")
    assert with_job.subject == "logs.42"
    service_level = LogEvent(Level.INFO, "s", "api.log", "m")
    assert service_level.subject == "logs._service"


def test_level_aliases_and_rejection():
    assert parse_level("warn") is Level.WARNING
    assert parse_level("WARNING") is Level.WARNING
    assert parse_level(Level.ERROR) is Level.ERROR
    with pytest.raises(ValueError, match="Unknown log level"):
        parse_level("verbose")


def test_event_name_required():
    with pytest.raises(ValueError, match="event name"):
        LogEvent(Level.INFO, "s", "", "m")
    with pytest.raises(ValueError, match="event name"):
        LogEvent(Level.INFO, "s", "   ", "m")


def test_message_required():
    with pytest.raises(ValueError, match="message"):
        LogEvent(Level.INFO, "s", "job.started", "")


def test_metadata_scalar_validation():
    ev = LogEvent(
        Level.INFO, "s", "job.started", "m",
        metadata={"count": 3, "ratio": 1.5, "flag": True, "names": ["a", "b"]},
    )
    assert ev.metadata == {"count": 3, "ratio": 1.5, "flag": True, "names": ["a", "b"]}
    assert ev.metadata["names"] == ["a", "b"]


def test_metadata_rejects_arbitrary_objects():
    with pytest.raises(ValueError, match="must be a str/int/float/bool"):
        LogEvent(Level.INFO, "s", "job.started", "m", metadata={"obj": {"nested": 1}})
    with pytest.raises(ValueError, match="must be a str/int/float/bool"):
        LogEvent(Level.INFO, "s", "job.started", "m", metadata={"obj": object()})
    with pytest.raises(ValueError, match="flat list"):
        LogEvent(Level.INFO, "s", "job.started", "m", metadata={"deep": [[1]]})


def test_ulid_format_and_ordering():
    a = new_event_id(now=1_000_000.0)
    b = new_event_id(now=1_000_000.5)
    assert len(a) == 26
    assert a < b  # timestamp prefix dominates
    assert abs(event_id_timestamp(a) - 1_000_000.0) < 0.001
    assert abs(event_id_timestamp(b) - 1_000_000.5) < 0.001


def test_ulid_unique():
    ids = {new_event_id() for _ in range(2000)}
    assert len(ids) == 2000


def test_event_id_rejects_garbage():
    with pytest.raises(ValueError):
        event_id_timestamp("short")


def test_ts_is_utc_iso_millis():
    ev = LogEvent(Level.INFO, "s", "job.started", "m")
    assert "T" in ev.ts and ev.ts.endswith("Z")
    # Parseable and within a second of now.
    from datetime import datetime

    parsed = datetime.fromisoformat(ev.ts.replace("Z", "+00:00"))
    assert abs(parsed.timestamp() - time.time()) < 2.0

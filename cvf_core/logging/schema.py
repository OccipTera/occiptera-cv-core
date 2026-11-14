"""Standard log event schema — one wire format for every service.

The event is the unit of the whole pipeline (publisher -> NATS -> gateway ->
frontend, archiver -> blob). Fields are deliberately minimal: routing
(``subject``), ordering (``event_id`` ULID, ``seq``), and the payload.
Nothing personal (names, emails) may appear — see ``sanitize`` for the
enforcement.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------


class Level(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


_LEVEL_ALIASES = {
    "debug": Level.DEBUG,
    "info": Level.INFO,
    "warn": Level.WARNING,
    "warning": Level.WARNING,
    "error": Level.ERROR,
}


def parse_level(value: str | Level) -> Level:
    """Normalize a level name (accepts the legacy ``warn`` alias)."""
    if isinstance(value, Level):
        return value
    try:
        return _LEVEL_ALIASES[str(value).strip().lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown log level: {value!r}") from exc


# ---------------------------------------------------------------------------
# Event IDs (ULID — total order, sortable, cursor-friendly)
# ---------------------------------------------------------------------------

_ULID_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID_ALPHABET_INDEX = {c: i for i, c in enumerate(_ULID_ALPHABET)}


def _crockford(value: int, length: int) -> str:
    """Encode ``value`` as Crockford base32, zero-padded to ``length`` chars."""
    out = []
    for _ in range(length):
        out.append(_ULID_ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(out))


def new_event_id(now: float | None = None) -> str:
    """Generate a Crockford-base32 ULID (26 chars).

    48-bit millisecond timestamp (10 chars) + 80 bits of randomness (16
    chars). Ordering within the same millisecond is NOT guaranteed (random
    tail); ties are resolved by the per-job ``seq``.
    """
    ts = int((now if now is not None else time.time()) * 1000)
    random_bits = (uuid.uuid4().int << 128) | uuid.uuid4().int
    return _crockford(ts, 10) + _crockford(random_bits, 16)


def event_id_timestamp(event_id: str) -> float:
    """Extract the millisecond timestamp from a ULID (for cursor checks)."""
    if len(event_id) < 10:
        raise ValueError(f"Not a ULID: {event_id!r}")
    value = 0
    for ch in event_id[:10]:
        value = value * 32 + _ULID_ALPHABET_INDEX[ch]
    return value / 1000.0


# ---------------------------------------------------------------------------
# Metadata value rules
# ---------------------------------------------------------------------------

_SCALAR_TYPES = (str, int, float, bool)


def _validate_metadata_value(key: str, value: Any) -> Any:
    """Coerce/validate one metadata value to a wire-safe scalar or flat list.

    Returns the validated value. Raises ``ValueError`` for anything that is
    not a str/int/float/bool or a *flat* list of those (no nesting) —
    arbitrary objects are never serialized into log metadata.
    """
    if isinstance(value, _SCALAR_TYPES):
        return value
    if isinstance(value, (list, tuple)):
        return [_validate_flat_item(key, item) for item in value]
    if value is None:
        return None
    raise ValueError(
        f"Metadata value for {key!r} must be a str/int/float/bool, a flat "
        f"list of those, or None — got {type(value).__name__}"
    )


def _validate_flat_item(key: str, item: Any) -> Any:
    if isinstance(item, (list, tuple)):
        raise ValueError(
            f"Metadata value for {key!r} must be a flat list — nested lists "
            f"are not allowed"
        )
    if isinstance(item, _SCALAR_TYPES) or item is None:
        return item
    raise ValueError(
        f"Metadata value for {key!r} must be a str/int/float/bool, a flat "
        f"list of those, or None — got {type(item).__name__}"
    )


# ---------------------------------------------------------------------------
# The event
# ---------------------------------------------------------------------------


@dataclass
class LogEvent:
    """One structured log record. Built by the logger, published as JSON."""

    level: Level
    service: str
    event: str
    message: str
    job_id: str | None = None
    tenant_id: str | None = None
    event_id: str = field(default_factory=new_event_id)
    ts: str = ""
    seq: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event or not str(self.event).strip():
            raise ValueError("event name is required (stable names, see the catalogue)")
        if not self.message or not str(self.message).strip():
            raise ValueError("message is required")
        self.level = parse_level(self.level)
        self.event = str(self.event)
        self.message = str(self.message)
        if self.ts == "":
            self.ts = _utc_iso(time.time())
        if self.job_id is not None:
            self.job_id = str(self.job_id)
        if self.tenant_id is not None:
            self.tenant_id = str(self.tenant_id)
        self.metadata = {
            k: _validate_metadata_value(k, v) for k, v in dict(self.metadata).items()
        }

    @property
    def subject(self) -> str:
        """NATS subject. Job-scoped events route to ``logs.{job_id}``;
        service-level events (no job context) go to ``logs._service``."""
        return f"logs.{self.job_id}" if self.job_id else "logs._service"

    def to_json(self) -> str:
        payload: dict[str, Any] = {
            "event_id": self.event_id,
            "ts": self.ts,
            "level": self.level.value,
            "service": self.service,
            "event": self.event,
            "message": self.message,
        }
        if self.job_id is not None:
            payload["job_id"] = self.job_id
        if self.tenant_id is not None:
            payload["tenant_id"] = self.tenant_id
        payload["seq"] = self.seq
        if self.metadata:
            payload["metadata"] = self.metadata
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def _utc_iso(ts: float) -> str:
    """UTC ISO-8601 with millisecond precision (matches the ULID clock)."""
    seconds, millis = divmod(int(ts * 1000), 1000)
    import datetime as _dt

    dt = _dt.datetime.fromtimestamp(seconds, tz=_dt.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{millis:03d}Z"


__all__ = [
    "Level",
    "LogEvent",
    "new_event_id",
    "event_id_timestamp",
    "parse_level",
]

"""Central sanitization: the ONLY redaction layer in the pipeline.

Call sites are not expected to self-censor; the interface makes the worst
cases impossible (raw exceptions and arbitrary objects never reach an event),
and this module catches the rest:

1. **Metadata allowlist** — per-event permitted keys; unknown keys are
   dropped and counted, never serialized.
2. **Secret/PII redaction** — regex pass over ``message`` and every string
   metadata value, applied before publish. Worker subprocess output is
   untrusted input and passes through the same redaction.
3. **Exception policy** — callers pass ``exc=`` to the logger; the raw
   exception object and its traceback are never published, only a stable
   ``error_category`` plus the (sanitized) safe message.

Everything here is synchronous and allocation-light: it runs on the hot
publish path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Event catalogue + metadata allowlist
# ---------------------------------------------------------------------------
# The catalogue is the single source of truth for stable event names and the
# metadata keys each event may carry. An event name not listed here is still
# accepted (services may add catalogue entries in code review) but gets the
# empty allowlist: its metadata is dropped wholesale unless listed.

EVENT_METADATA_ALLOWLIST: dict[str, frozenset[str]] = {
    # Job lifecycle (API)
    "job.created": frozenset({"model_id", "object_count", "video_file"}),
    "job.started": frozenset({"model_id", "object_count"}),
    "job.completed": frozenset(
        {
            "duration_seconds",
            "frame_count",
            # Automated quality-check outcome (flattened; plan Phase 6).
            "quality_status",
            "quality_totalFrames",
            "quality_goodFrames",
            "quality_flaggedFrames",
        }
    ),
    "job.failed": frozenset({"error_category", "stage"}),
    "job.stopped": frozenset({"stage"}),
    # Tracking (worker poller)
    "tracking.started": frozenset({"model_id", "object_count", "total_frames"}),
    "tracking.progress": frozenset(
        {"percent", "current_frame", "total_frames", "frames_per_second", "eta_seconds"}
    ),
    "tracking.video_downloaded": frozenset({"bytes", "cache_hit"}),
    "tracking.model_loaded": frozenset({"model_id", "device"}),
    "tracking.frame_skipped": frozenset({"frame", "reason"}),
    "tracking.completed": frozenset({"frame_count", "object_count", "annotation_count"}),
    "tracking.failed": frozenset({"error_category", "exit_code", "stage"}),
    # Re-anchor (worker poller)
    "reanchor.started": frozenset({"object_id", "frame"}),
    "reanchor.completed": frozenset({"object_id", "frame"}),
    "reanchor.failed": frozenset({"object_id", "frame", "error_category"}),
    # Quality check (API)
    "quality.started": frozenset({"frame_count"}),
    "quality.progress": frozenset({"percent", "done", "total"}),
    "quality.completed": frozenset({"total", "good", "flagged"}),
    "quality.failed": frozenset({"error_category"}),
    # Training (API + worker poller). ``status`` (the run's current stage:
    # PREPARING/TRAINING/…) and ``percent`` (the progress bar) are carried on
    # every training event so the Log Gateway consumer can render the stage +
    # bar without a round-trip (plan CENTRALIZED-LOGGING-PLAN.md Phase 6).
    "training.started": frozenset({"model_id", "task_type", "device", "status", "percent"}),
    "training.progress": frozenset({"percent", "epoch", "epochs_total", "status"}),
    "training.completed": frozenset({"model_id", "epoch_count", "modelPath", "status", "percent"}),
    "training.failed": frozenset({"error_category", "epoch", "status", "percent"}),
    # API / stdlib bridge
    "api.request.completed": frozenset({"path", "status", "duration_ms"}),
    "api.error": frozenset({"error_category", "path"}),
    # Catch-all for unmapped worker output
    "worker.output": frozenset({"source"}),
}

# Metadata keys permitted on ANY event (routing/operational correlation).
COMMON_METADATA_KEYS: frozenset[str] = frozenset(
    {"run_id", "error_category", "source"}
)

# Stable error categories — the only "exception information" that is
# published. Raw exceptions/tracebacks stay in container stdout.
ERROR_CATEGORIES: frozenset[str] = frozenset(
    {
        "worker_crash",
        "worker_timeout",
        "blob_error",
        "table_error",
        "video_error",
        "model_error",
        "invalid_request",
        "storage_full",
        "cancelled",
        "unknown",
    }
)


@dataclass
class SanitizationStats:
    """Counters for what sanitization dropped (surfaced via metrics)."""

    dropped_keys: int = 0
    redactions: int = 0
    rejected_values: int = 0
    dropped: int = 0  # whole events rejected (e.g. bad level)


def allowed_metadata_keys(event: str) -> frozenset[str]:
    return EVENT_METADATA_ALLOWLIST.get(event, frozenset()) | COMMON_METADATA_KEYS


def filter_metadata(
    event: str, metadata: dict[str, Any], stats: SanitizationStats
) -> dict[str, Any]:
    """Keep only allowlisted keys; count the rest. Values are assumed
    already wire-safe (validated by the schema)."""
    allowed = allowed_metadata_keys(event)
    out: dict[str, Any] = {}
    for key, value in metadata.items():
        if key in allowed:
            out[key] = value
        else:
            stats.dropped_keys += 1
    return out


# ---------------------------------------------------------------------------
# Secret / PII redaction
# ---------------------------------------------------------------------------

# Order matters: connection strings and headers before the generic token
# patterns so the specific replacement wins.
_REDACTIONS: list[tuple[str, re.Pattern[str]]] = [
    (
        "azure_connection_string",
        re.compile(
            r"DefaultEndpointsProtocol=[^;\s]+;[^\s\"']+",
            re.IGNORECASE,
        ),
    ),
    (
        "authorization_header",
        re.compile(
            r"(?i)(authorization\s*[:=]\s*)?[Bb][Ee][Aa][Rr][Ee][Rr]\s+[A-Za-z0-9\-._~+/]+=*",
        ),
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{4,}\b"),
    ),
    (
        "cookie",
        re.compile(r"(?i)\b(set-cookie|cookie)\s*[:=]\s*[^\s;\"']+[^\s\"']*", re.IGNORECASE),
    ),
    (
        "connection_string_kv",
        re.compile(
            r"(?i)\b(accountkey|accountkey=|connectionstring|connection_string|password|passwd|secret|api_?key|clientsecret|client_secret)\s*[=:]\s*\S+",
        ),
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "high_entropy_token",
        re.compile(r"\b[A-Za-z0-9+/]{40,}={0,2}\b"),
    ),
]

_REPLACEMENT = "[REDACTED:{kind}]"


def redact(text: str, stats: SanitizationStats | None = None) -> str:
    """Redact secrets/PII from one string. Returns the sanitized string."""
    if not text:
        return text
    out = text
    for kind, pattern in _REDACTIONS:
        if pattern.search(out):
            if stats is not None:
                stats.redactions += len(pattern.findall(out))
            out = pattern.sub(_REPLACEMENT.format(kind=kind), out)
    return out


def redact_metadata(metadata: dict[str, Any], stats: SanitizationStats) -> dict[str, Any]:
    """Redact string values in a (already allowlisted) metadata dict, in place."""
    for key, value in list(metadata.items()):
        if isinstance(value, str):
            metadata[key] = redact(value, stats)
        elif isinstance(value, list):
            metadata[key] = [
                redact(item, stats) if isinstance(item, str) else item for item in value
            ]
    return metadata


def sanitize_event_fields(
    event: str,
    message: str,
    metadata: dict[str, Any],
    stats: SanitizationStats,
) -> tuple[str, dict[str, Any]]:
    """Full pipeline for one event: allowlist -> redact. Returns
    (sanitized_message, sanitized_metadata)."""
    message = redact(message, stats)
    metadata = filter_metadata(event, metadata, stats)
    return message, redact_metadata(metadata, stats)


__all__ = [
    "EVENT_METADATA_ALLOWLIST",
    "COMMON_METADATA_KEYS",
    "ERROR_CATEGORIES",
    "SanitizationStats",
    "allowed_metadata_keys",
    "filter_metadata",
    "redact",
    "redact_metadata",
    "sanitize_event_fields",
]

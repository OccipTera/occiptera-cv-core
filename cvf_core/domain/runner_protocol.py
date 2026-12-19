"""Runner protocol v1: how the training worker talks to a training runner, written down and checked here.

A runner is a child process started as ``<runner argv> <request.json> <result.json> <events.jsonl>``. It
reads the request, appends JSON-lines events, writes a result file and (for result documents) a manifest.
Everything a runner writes is untrusted: a user's own machine can run it, and an external runner is third
party code. The functions below build the request an external runner gets and read each thing it writes
back, returning None (or leaving an entry out) for anything that does not fit, never raising on hostile
input.

* ``external_request``: the reduced request, local paths only. No container, blob key, tenant or video
  reference, and no credentials.
* ``parse_event_line``: one line of the events file, at most 64 KiB, with only the family's metric ids.
* ``parse_result``: the result file (at most 1 MB); the weights file must lie inside the output folder.
* ``parse_manifest``: the documents manifest; each file must lie inside the output folder and its type must
  be one the contract lists.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
MAX_EVENT_LINE_BYTES = 64 * 1024
MAX_RESULT_BYTES = 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_MANIFEST_ENTRIES = 50
MAX_MESSAGE_CHARS = 4000
MAX_ERROR_CHARS = 2000
MAX_CLASS_NAMES = 1000
MAX_METRICS = 100
MAX_METRIC_KEY_CHARS = 64
IMAGE_MODES = ("ready", "from-video")
RESULT_STATUSES = ("completed", "failed", "cancelled")
_LEVELS = ("debug", "info", "warn", "warning", "error")
_MAX_EXACT = 2 ** 53


def _finite(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return abs(value) < _MAX_EXACT
    return math.isfinite(value) and abs(value) < _MAX_EXACT


def external_request(
    *,
    run_id: str,
    family: str,
    task: str,
    layout: str,
    local_data_dir: str,
    local_model_dir: str,
    images: str,
    parameters: dict[str, Any],
    class_names: list[str],
    base_weights: str | None = None,
) -> dict[str, Any]:
    """The request an external runner receives: these fields and nothing else.

    ``images`` is ``ready`` (the view already holds its images) or ``from-video``. ``base_weights`` is a
    local path (for a family with ``weights: catalog``) or None. Raises ValueError for a field of the wrong
    kind; the caller has already checked ``parameters`` against the contract.
    """
    for name, value in (
        ("run_id", run_id), ("family", family), ("task", task), ("layout", layout),
        ("local_data_dir", local_data_dir), ("local_model_dir", local_model_dir),
    ):
        if not isinstance(value, str) or not value:
            raise ValueError(f"runner request: '{name}' must be a non-empty string")
    if images not in IMAGE_MODES:
        raise ValueError(f"runner request: 'images' must be one of {', '.join(IMAGE_MODES)}")
    if not isinstance(parameters, dict):
        raise ValueError("runner request: 'parameters' must be a mapping")
    if (
        not isinstance(class_names, list) or len(class_names) > MAX_CLASS_NAMES
        or any(not isinstance(n, str) for n in class_names)
    ):
        raise ValueError("runner request: 'class_names' must be a list of names")
    if base_weights is not None and (not isinstance(base_weights, str) or not base_weights):
        raise ValueError("runner request: 'base_weights' must be a local path or None")
    return {
        "protocol": PROTOCOL_VERSION,
        "run_id": run_id,
        "family": family,
        "task": task,
        "layout": layout,
        "local_data_dir": local_data_dir,
        "local_model_dir": local_model_dir,
        "images": images,
        "parameters": dict(parameters),
        "class_names": list(class_names),
        "base_weights": base_weights,
    }


def _reject_constant(_name: str) -> Any:
    raise ValueError("not a finite number")


def _load_object(raw: str | bytes) -> dict[str, Any] | None:
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        value = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def parse_event_line(raw: str | bytes, allowed_metric_ids: Iterable[str]) -> dict[str, Any] | None:
    """One events-file line as a record, or None when it must be ignored.

    None for a line over 64 KiB, one that is not a JSON object, or one holding a non-finite number.
    The record keeps ``timestamp`` (text), ``level`` (a known level, else ``info``), ``message`` (text,
    cut at 4,000 characters), ``curated`` (only when true), ``percent`` (0 to 100) and ``epochMetrics``
    (only when it has a whole-number ``epoch`` of 1 or more; then ``epoch`` plus the allowed metric ids
    whose values are finite numbers). Every other key is dropped.
    """
    size = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
    if size > MAX_EVENT_LINE_BYTES:
        return None
    record = _load_object(raw)
    if record is None:
        return None
    out: dict[str, Any] = {}
    timestamp = record.get("timestamp")
    if isinstance(timestamp, str) and len(timestamp) <= 64:
        out["timestamp"] = timestamp
    level = record.get("level")
    out["level"] = level if level in _LEVELS else "info"
    message = record.get("message")
    out["message"] = message[:MAX_MESSAGE_CHARS] if isinstance(message, str) else ""
    if record.get("curated") is True:
        out["curated"] = True
    percent = record.get("percent")
    if _finite(percent) and 0 <= percent <= 100:
        out["percent"] = float(percent)
    metrics = record.get("epochMetrics")
    if isinstance(metrics, dict):
        epoch = metrics.get("epoch")
        if not isinstance(epoch, bool) and isinstance(epoch, int) and 1 <= epoch < _MAX_EXACT:
            allowed = set(allowed_metric_ids)
            point: dict[str, Any] = {"epoch": epoch}
            point.update({k: v for k, v in metrics.items() if k in allowed and _finite(v)})
            out["epochMetrics"] = point
    return out


def _read_limited(path: Path, limit: int) -> bytes | None:
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    return data if len(data) <= limit else None


def _inside(out_dir: Path, name: Any) -> Path | None:
    """``name`` (relative to ``out_dir``, or an absolute path) resolved, if it lies inside ``out_dir``."""
    if not isinstance(name, str) or not name or "\x00" in name:
        return None
    try:
        root = out_dir.resolve()
        target = (root / name).resolve()  # an absolute ``name`` replaces ``root``
        target.relative_to(root)
    except (OSError, ValueError):
        return None
    return target if target != root and target.is_file() else None


def _file_inside(path: Path, out_dir: Path) -> bool:
    """True when ``path`` is not a link and resolves inside ``out_dir``."""
    try:
        if path.is_symlink():
            return False
        path.resolve().relative_to(out_dir.resolve())
    except (OSError, ValueError):
        return False
    return True


@dataclass(frozen=True)
class RunnerResult:
    status: str  # completed, failed or cancelled
    error: str | None
    metrics: dict[str, float]
    best_weights_file: Path | None  # resolved, inside the output folder


def parse_result(path: Path, out_dir: Path) -> RunnerResult | None:
    """The result file as a ``RunnerResult``, or None when it must be refused.

    None for a missing or unreadable file, one over 1 MB, one that is not a JSON object, a status other
    than completed, failed or cancelled, or a ``bestWeightsFile`` that does not resolve inside ``out_dir``
    (``..``, an absolute path elsewhere, a link out). ``metrics`` keeps only finite numbers (at most 100, keys up to 64 characters); ``error`` is cut at 2,000
    characters. A result path that is a link is refused; a manifest must also lie inside ``out_dir``.
    """
    # The result file belongs to the handler (it names the path), so it may sit outside ``out_dir``; a link is never followed.
    if Path(path).is_symlink():
        return None
    data = _read_limited(Path(path), MAX_RESULT_BYTES)
    document = _load_object(data) if data is not None else None
    if document is None or document.get("status") not in RESULT_STATUSES:
        return None
    weights = None
    if document.get("bestWeightsFile") not in (None, ""):
        weights = _inside(Path(out_dir), document["bestWeightsFile"])
        if weights is None:
            return None
    error = document.get("error")
    metrics = document.get("metrics")
    return RunnerResult(
        status=document["status"],
        error=error[:MAX_ERROR_CHARS] if isinstance(error, str) and error else None,
        metrics=_clean_metrics(metrics),
        best_weights_file=weights,
    )


def _clean_metrics(metrics: Any) -> dict[str, float]:
    """Finite numbers under text keys of at most 64 characters, the first 100 of them."""
    if not isinstance(metrics, dict):
        return {}
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        if len(clean) >= MAX_METRICS:
            break
        if isinstance(key, str) and 0 < len(key) <= MAX_METRIC_KEY_CHARS and _finite(value):
            clean[key] = float(value)
    return clean


@dataclass(frozen=True)
class ManifestEntry:
    type: str
    file: Path  # resolved, inside the output folder


def parse_manifest(path: Path, out_dir: Path, allowed_types: Iterable[str] | None = None) -> list[ManifestEntry]:
    """The documents a runner says it wrote: ``{"documents": [{"type", "file"}]}``.

    ``allowed_types`` defaults to the types the training contract lists. An entry is left out when its
    type is not allowed, its type repeats an earlier entry, or its file does not resolve inside ``out_dir``.
    An unreadable, oversized or malformed manifest gives an empty list, as do more than 50 entries.
    """
    if allowed_types is None:
        from cvf_core.domain.training_contract import load_training_contract

        allowed_types = load_training_contract().document_type_ids
    allowed = set(allowed_types)
    if not _file_inside(Path(path), Path(out_dir)):
        return []
    data = _read_limited(Path(path), MAX_MANIFEST_BYTES)
    document = _load_object(data) if data is not None else None
    listed = document.get("documents") if document else None
    if not isinstance(listed, list) or len(listed) > MAX_MANIFEST_ENTRIES:
        return []
    entries: list[ManifestEntry] = []
    seen: set[str] = set()
    for item in listed:
        if not isinstance(item, dict):
            continue
        doc_type = item.get("type")
        if not isinstance(doc_type, str) or doc_type not in allowed or doc_type in seen:
            continue
        target = _inside(Path(out_dir), item.get("file"))
        if target is None:
            continue
        seen.add(doc_type)
        entries.append(ManifestEntry(doc_type, target))
    return entries

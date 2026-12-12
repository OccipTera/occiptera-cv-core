"""Training result documents: the per-epoch series and the confusion matrix a run leaves under
``{run_id}/results/``.

Every document is ``{"type", "version": 1, ...}``. The worker builds them with the functions here;
the worker and the API read them back with ``parse_result_document``, which treats the bytes as
untrusted (a user's own machine can write them) and returns None for anything that does not fit.
"""

from __future__ import annotations

import json
import math
from typing import Any

from cvf_core.domain.training_contract import TrainingContract

LIVE_POINTS = 80
MAX_EPOCH_POINTS = 1000
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
MAX_MATRIX_SIZE = 101
MAX_CLASS_NAME = 100
DOCUMENT_VERSION = 1

METRICS_SERIES = "metrics-series"
CONFUSION_MATRIX = "confusion-matrix"

# Written beside the contract's metric ids so readers that only know the old chart keep working.
LEGACY_BOX_LOSS = "boxLoss"

# Numbers are accepted only below this magnitude: math.isfinite(10**400) raises OverflowError, and an
# int this large cannot be held exactly as a float anyway.
_MAX_EXACT = 2 ** 53


def _finite(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return abs(value) < _MAX_EXACT
    return math.isfinite(value) and abs(value) < _MAX_EXACT


def epoch_point(epoch: int, values: dict[str, Any]) -> dict[str, Any]:
    """One epoch's point: the epoch, then each metric rounded to 5 decimals.

    Missing, non-numeric and non-finite values are dropped. ``boxLoss`` (= ``trainBoxLoss``) is added
    for older readers.
    """
    point: dict[str, Any] = {"epoch": int(epoch)}
    for key, value in values.items():
        if _finite(value):
            point[key] = round(float(value), 5)
    if "trainBoxLoss" in point:
        point[LEGACY_BOX_LOSS] = point["trainBoxLoss"]
    return point


def downsample(points: list[dict[str, Any]], limit: int = LIVE_POINTS, keep_last: int = 20) -> list[dict[str, Any]]:
    """At most ``limit`` points: the first, the last ``keep_last``, and an even spread between.

    A list within the limit comes back unchanged (as a new list).
    """
    if limit < 2 or not 0 <= keep_last < limit:
        raise ValueError("downsample needs limit of at least 2 and keep_last below limit")
    if len(points) <= limit:
        return list(points)
    head = points[: len(points) - keep_last] if keep_last else list(points)
    tail = points[len(points) - keep_last:] if keep_last else []
    want = limit - keep_last
    last = len(head) - 1
    picks = [round(i * last / (want - 1)) for i in range(want)]
    return [head[i] for i in picks] + tail


def metrics_series_document(
    points: list[dict[str, Any]], final: dict[str, Any] | None, best_epoch: int | None
) -> dict[str, Any]:
    """The full per-epoch series. ``points`` come from ``epoch_point``.

    The legacy ``boxLoss`` is left out (it repeats ``trainBoxLoss``; a reader that needs it adds it back),
    which keeps 1000 points well under 200 KB.
    """
    if len(points) > MAX_EPOCH_POINTS:
        raise ValueError(f"a metrics series holds at most {MAX_EPOCH_POINTS} epochs")
    return {
        "type": METRICS_SERIES,
        "version": DOCUMENT_VERSION,
        "epochs": [{k: v for k, v in p.items() if k != LEGACY_BOX_LOSS} for p in points],
        "final": {k: v for k, v in (final or {}).items() if _finite(v)},
        "bestEpoch": best_epoch,
    }


def confusion_matrix_document(classes: list[str], matrix: list[list[int]]) -> dict[str, Any]:
    """True class in rows by predicted class in columns; ``classes`` names both axes (with background)."""
    return {
        "type": CONFUSION_MATRIX,
        "version": DOCUMENT_VERSION,
        "classes": list(classes),
        "matrix": [list(row) for row in matrix],
    }


def _reject_constant(_name: str) -> Any:
    raise ValueError("not a finite number")


def _parse_series(contract: TrainingContract, doc: dict[str, Any]) -> dict[str, Any] | None:
    allowed = set(contract.metric_ids) | {LEGACY_BOX_LOSS}
    raw = doc.get("epochs")
    if not isinstance(raw, list) or len(raw) > MAX_EPOCH_POINTS:
        return None
    epochs: list[dict[str, Any]] = []
    previous = 0
    for point in raw:
        if not isinstance(point, dict):
            return None
        epoch = point.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= previous:
            return None
        previous = epoch
        for key, value in point.items():
            if key != "epoch" and (key not in allowed or not _finite(value)):
                return None
        epochs.append(dict(point))
    final = doc.get("final", {})
    if not isinstance(final, dict) or any(k not in allowed or not _finite(v) for k, v in final.items()):
        return None
    best = doc.get("bestEpoch")
    if best is not None:
        if isinstance(best, bool) or not isinstance(best, int) or best < 1:
            return None
        if best not in {point["epoch"] for point in epochs}:
            return None
    return {"type": METRICS_SERIES, "version": DOCUMENT_VERSION, "epochs": epochs, "final": dict(final), "bestEpoch": best}


def _parse_matrix(doc: dict[str, Any]) -> dict[str, Any] | None:
    classes, matrix = doc.get("classes"), doc.get("matrix")
    if not isinstance(classes, list) or not isinstance(matrix, list):
        return None
    size = len(matrix)
    if size == 0 or size > MAX_MATRIX_SIZE or len(classes) != size:
        return None
    for name in classes:
        if not isinstance(name, str) or not 0 < len(name) <= MAX_CLASS_NAME:
            return None
    for row in matrix:
        if not isinstance(row, list) or len(row) != size:
            return None
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 0 or c >= _MAX_EXACT for c in row):
            return None
    return {"type": CONFUSION_MATRIX, "version": DOCUMENT_VERSION, "classes": list(classes), "matrix": [list(r) for r in matrix]}


def parse_result_document(contract: TrainingContract, doc_type: str, raw: bytes) -> dict[str, Any] | None:
    """The document ``raw`` holds, rebuilt from its known fields, or None if it must be ignored.

    None for: a type the contract does not list, more than 2 MB, not UTF-8 JSON, the wrong ``type`` or
    ``version``, a number that is not finite or too large to hold exactly, an epoch point keyed by
    anything but a contract metric id, more than 1000 points, a ``bestEpoch`` that is not one of the
    returned epochs, a matrix that is not square, is over 101 by 101 or holds a negative or oversized
    cell, or a class name that is empty or over 100 characters.
    """
    if contract.document_type(doc_type) is None or not isinstance(raw, (bytes, bytearray)):
        return None
    if len(raw) > MAX_DOCUMENT_BYTES:
        return None
    try:
        doc = json.loads(bytes(raw).decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(doc, dict) or doc.get("type") != doc_type or doc.get("version") != DOCUMENT_VERSION:
        return None
    if isinstance(doc["version"], bool):
        return None
    if doc_type == METRICS_SERIES:
        return _parse_series(contract, doc)
    if doc_type == CONFUSION_MATRIX:
        return _parse_matrix(doc)
    return None

"""Training result documents: the per-epoch series, the confusion matrix, the sample predictions and, for
classification, the crop summary and the sample classes a run leaves under ``{run_id}/results/``.

Every document is ``{"type", "version": 1, ...}``. The worker builds them with the functions here;
the worker and the API read them back with ``parse_result_document``, which treats the bytes as
untrusted (a user's own machine can write them) and returns None for anything that does not fit.
"""

from __future__ import annotations

import json
import math
from typing import Any

from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.training_contract import TrainingContract

LIVE_POINTS = 80
MAX_EPOCH_POINTS = 1000
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
MAX_MATRIX_SIZE = 101
MAX_CLASS_NAME = 100
DOCUMENT_VERSION = 1

METRICS_SERIES = "metrics-series"
CONFUSION_MATRIX = "confusion-matrix"
SAMPLE_PREDICTIONS = "sample-predictions"
SAMPLE_MASKS = "sample-masks"
CROP_SUMMARY = "crop-summary"
SAMPLE_CLASSES = "sample-classes"
MAX_COUNT = 2 ** 31 - 1
MAX_TOP_GUESSES = 3
MAX_CROP_SIDE = 4096
MAX_PER_OBJECT = 100000
MAX_PADDING = 0.5
CROP_SHAPE = "square"
CROP_SPLIT_BY = "object"
SKIPPED_REASONS = ("tooSmall", "degenerate", "noObject")
MAX_MASK_DETECTIONS = 50
MIN_POLYGON_POINTS = 3
MAX_POLYGON_POINTS = 200
MAX_CLASSES = 100
MAX_FRAME_SIDE = 16384
COORDINATE_DECIMALS = 4
MAX_PREDICTIONS = 6
MAX_PREDICTION_BYTES = 250 * 1024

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
        "classes": [safe_class_label(c) for c in classes],
        "matrix": [list(row) for row in matrix],
    }


def sample_predictions_document(indexes: list[int]) -> dict[str, Any]:
    """The sample predictions: one item per index, in the order given.

    ``indexes`` holds 1 to ``MAX_PREDICTIONS`` whole numbers in 1..``MAX_PREDICTIONS``, each used once;
    anything else raises ValueError, as does anything the parser would refuse.
    """
    if not isinstance(indexes, list) or not 1 <= len(indexes) <= MAX_PREDICTIONS:
        raise ValueError(f"sample predictions hold 1 to {MAX_PREDICTIONS} indexes")
    seen: set[int] = set()
    for index in indexes:
        if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= MAX_PREDICTIONS:
            raise ValueError(f"an index is a whole number from 1 to {MAX_PREDICTIONS}")
        if index in seen:
            raise ValueError(f"an index is used more than once: {index}")
        seen.add(index)
    return {
        "type": SAMPLE_PREDICTIONS,
        "version": DOCUMENT_VERSION,
        "items": [{"index": index, "file": f"{index}.jpg"} for index in indexes],
    }


def _unit(value: Any) -> float | None:
    """``value`` rounded to the document's 4 decimals when it is a finite number in 0..1, else None."""
    if not _finite(value) or not 0 <= value <= 1:
        return None
    return round(float(value), COORDINATE_DECIMALS)


def _parse_mask_detection(raw: Any, class_count: int) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    class_id = raw.get("classId")
    if isinstance(class_id, bool) or not isinstance(class_id, int) or not 0 <= class_id < class_count:
        return None
    confidence = _unit(raw.get("confidence"))
    box = raw.get("box")
    polygon = raw.get("polygon")
    if confidence is None or not isinstance(box, list) or len(box) != 4:
        return None
    x1, y1, x2, y2 = (_unit(v) for v in box)
    if None in (x1, y1, x2, y2) or x1 > x2 or y1 > y2:
        return None
    if not isinstance(polygon, list) or not MIN_POLYGON_POINTS <= len(polygon) <= MAX_POLYGON_POINTS:
        return None
    points: list[list[float]] = []
    for point in polygon:
        if not isinstance(point, list) or len(point) != 2:
            return None
        x, y = _unit(point[0]), _unit(point[1])
        if x is None or y is None:
            return None
        points.append([x, y])
    return {"classId": class_id, "confidence": confidence, "box": [x1, y1, x2, y2], "polygon": points}


def _parse_masks(doc: dict[str, Any]) -> dict[str, Any] | None:
    classes, raw = doc.get("classes"), doc.get("items")
    if not isinstance(classes, list) or not 1 <= len(classes) <= MAX_CLASSES:
        return None
    if any(not _clean_name(n) for n in classes):
        return None
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PREDICTIONS:
        return None
    items: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            return None
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= MAX_PREDICTIONS:
            return None
        if index in seen:
            return None
        seen.add(index)
        size = []
        for key in ("width", "height"):
            side = item.get(key)
            if isinstance(side, bool) or not isinstance(side, int) or not 1 <= side <= MAX_FRAME_SIDE:
                return None
            size.append(side)
        found = item.get("detections")
        if not isinstance(found, list) or len(found) > MAX_MASK_DETECTIONS:
            return None
        detections = [_parse_mask_detection(d, len(classes)) for d in found]
        if any(d is None for d in detections):
            return None
        items.append({"index": index, "width": size[0], "height": size[1], "detections": detections})
    return {"type": SAMPLE_MASKS, "version": DOCUMENT_VERSION, "classes": list(classes), "items": items}


def sample_masks_document(classes: list[str], items: list[dict[str, Any]]) -> dict[str, Any]:
    """The sample masks: the class names and one item per sample frame.

    Each item is ``{index, width, height, detections}`` with ``index`` in 1..``MAX_PREDICTIONS`` (the
    sample-prediction JPEG it belongs to), the frame size in pixels, and detections
    ``{classId, confidence, box [x1, y1, x2, y2], polygon [[x, y], ...]}`` in 0..1 of the frame.
    Coordinates are rounded to 4 decimals. Anything the parser would refuse raises ValueError.
    """
    doc = _parse_masks({"classes": [safe_class_label(c) for c in classes], "items": items})
    if doc is None:
        raise ValueError(
            f"sample masks hold 1 to {MAX_CLASSES} class names, 1 to {MAX_PREDICTIONS} items with a unique index, "
            f"up to {MAX_MASK_DETECTIONS} detections each, polygons of {MIN_POLYGON_POINTS} to {MAX_POLYGON_POINTS} "
            "points, and coordinates and confidences in 0..1"
        )
    if len(json.dumps(doc, separators=(",", ":"))) > MAX_DOCUMENT_BYTES:
        raise ValueError("sample masks are larger than a result document may be")
    return doc


def _plain(value: Any) -> Any:
    """``value`` with numpy scalars (anything with ``item()``) turned into Python numbers, through lists and dicts."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if not isinstance(value, (str, bytes)) and callable(getattr(value, "item", None)):
        try:
            return value.item()
        except (ValueError, TypeError):
            return value
    return value


def _whole(value: Any, low: int = 0, high: int = MAX_COUNT) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        return None
    return value


def _clean_name(name: Any) -> bool:
    """True for a class name that is already what ``safe_class_label`` would write (printable, 1 to 100 characters)."""
    return isinstance(name, str) and 0 < len(name) <= MAX_CLASS_NAME and name == safe_class_label(name)


def _class_names(classes: Any) -> list[str] | None:
    if not isinstance(classes, list) or not 1 <= len(classes) <= MAX_CLASSES:
        return None
    if any(not _clean_name(n) for n in classes):
        return None
    return list(classes)


def _parse_per_class(raw: Any, class_count: int) -> list[dict[str, int]] | None:
    if not isinstance(raw, list) or len(raw) > class_count:
        return None
    rows: list[dict[str, int]] = []
    seen: set[int] = set()
    for row in raw:
        if not isinstance(row, dict):
            return None
        class_id = _whole(row.get("classId"), 0, class_count - 1)
        if class_id is None or class_id in seen:
            return None
        seen.add(class_id)
        counts = {key: _whole(row.get(key)) for key in ("trainPictures", "valPictures", "trainObjects", "valObjects")}
        if any(v is None for v in counts.values()):
            return None
        rows.append({"classId": class_id, **counts})
    return rows


def _parse_crop_summary(doc: dict[str, Any]) -> dict[str, Any] | None:
    classes = _class_names(doc.get("classes"))
    if classes is None:
        return None
    padding = doc.get("padding")
    if not _finite(padding) or not 0 <= padding <= MAX_PADDING:
        return None
    if doc.get("shape") != CROP_SHAPE or doc.get("splitBy") != CROP_SPLIT_BY:
        return None
    min_side = _whole(doc.get("minSide"), 1, MAX_CROP_SIDE)
    per_object = _whole(doc.get("maxPerObject"), 1, MAX_PER_OBJECT)
    thinned = _whole(doc.get("thinned"))
    if min_side is None or per_object is None or thinned is None:
        return None
    per_class = _parse_per_class(doc.get("perClass"), len(classes))
    skipped = doc.get("skipped")
    if per_class is None or not isinstance(skipped, dict) or set(skipped) != set(SKIPPED_REASONS):
        return None
    left_out = {reason: _whole(skipped[reason]) for reason in SKIPPED_REASONS}
    without = doc.get("classesWithoutValidation")
    if any(v is None for v in left_out.values()) or not isinstance(without, list) or len(without) > len(classes):
        return None
    if any(_whole(c, 0, len(classes) - 1) is None for c in without) or len(set(without)) != len(without):
        return None
    return {
        "type": CROP_SUMMARY, "version": DOCUMENT_VERSION, "classes": classes, "padding": round(float(padding), COORDINATE_DECIMALS),
        "shape": CROP_SHAPE, "minSide": min_side, "maxPerObject": per_object, "splitBy": CROP_SPLIT_BY,
        "perClass": per_class, "skipped": left_out, "thinned": thinned, "classesWithoutValidation": list(without),
    }


def crop_summary_document(classes: list[Any], details: dict[str, Any]) -> dict[str, Any]:
    """How the object pictures of a classification run were cut and split.

    ``classes`` are the class names (cleaned with ``safe_class_label``). ``details`` holds ``padding``
    (0 to 0.5), ``shape`` (``"square"``), ``minSide`` (1 to 4096), ``maxPerObject`` (1 to 100000),
    ``splitBy`` (``"object"``), ``perClass`` (at most one ``{classId, trainPictures, valPictures,
    trainObjects, valObjects}`` per class), ``skipped`` (``{tooSmall, degenerate, noObject}``), ``thinned``
    and ``classesWithoutValidation`` (class ids). Counts are whole numbers from 0 to 2^31-1. Anything the
    parser would refuse raises ValueError.
    """
    data = _plain(dict(details))
    doc = _parse_crop_summary({"classes": [safe_class_label(c) for c in classes], **data})
    if doc is None:
        raise ValueError(
            f"a crop summary holds 1 to {MAX_CLASSES} class names, a padding of 0 to {MAX_PADDING}, shape '{CROP_SHAPE}', "
            f"split by '{CROP_SPLIT_BY}', counts from 0 to {MAX_COUNT}, class ids within the classes and at most one row per class"
        )
    return doc


def _parse_sample_classes(doc: dict[str, Any]) -> dict[str, Any] | None:
    classes, raw = _class_names(doc.get("classes")), doc.get("items")
    if classes is None or not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PREDICTIONS:
        return None
    items: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            return None
        index = _whole(item.get("index"), 1, MAX_PREDICTIONS)
        true_id = _whole(item.get("trueClassId"), 0, len(classes) - 1)
        guesses = item.get("top")
        if index is None or index in seen or true_id is None:
            return None
        if not isinstance(guesses, list) or not 1 <= len(guesses) <= MAX_TOP_GUESSES:
            return None
        seen.add(index)
        top = []
        for guess in guesses:
            if not isinstance(guess, dict):
                return None
            class_id, confidence = _whole(guess.get("classId"), 0, len(classes) - 1), _unit(guess.get("confidence"))
            if class_id is None or confidence is None:
                return None
            top.append({"classId": class_id, "confidence": confidence})
        items.append({"index": index, "trueClassId": true_id, "top": top})
    return {"type": SAMPLE_CLASSES, "version": DOCUMENT_VERSION, "classes": classes, "items": items}


def sample_classes_document(classes: list[Any], items: list[dict[str, Any]]) -> dict[str, Any]:
    """The sample classes: the class names and, per sample picture, the true class and the best guesses.

    Each item is ``{index, trueClassId, top}`` with ``index`` in 1..``MAX_PREDICTIONS`` (the sample
    picture it belongs to, used once) and ``top`` 1 to 3 ``{classId, confidence}`` with confidence in 0..1
    rounded to 4 decimals. Class names are cleaned with ``safe_class_label``. Anything the parser would
    refuse raises ValueError.
    """
    doc = _parse_sample_classes({"classes": [safe_class_label(c) for c in classes], "items": _plain(list(items))})
    if doc is None:
        raise ValueError(
            f"sample classes hold 1 to {MAX_CLASSES} class names and 1 to {MAX_PREDICTIONS} items with a unique index, "
            f"a true class id within the classes and 1 to {MAX_TOP_GUESSES} guesses with a confidence in 0..1"
        )
    return doc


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
        if not _clean_name(name):
            return None
    for row in matrix:
        if not isinstance(row, list) or len(row) != size:
            return None
        if any(isinstance(c, bool) or not isinstance(c, int) or c < 0 or c >= _MAX_EXACT for c in row):
            return None
    return {"type": CONFUSION_MATRIX, "version": DOCUMENT_VERSION, "classes": list(classes), "matrix": [list(r) for r in matrix]}


def _parse_predictions(doc: dict[str, Any]) -> dict[str, Any] | None:
    raw = doc.get("items")
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PREDICTIONS:
        return None
    items: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict):
            return None
        index = item.get("index")
        if isinstance(index, bool) or not isinstance(index, int) or not 1 <= index <= MAX_PREDICTIONS:
            return None
        if index in seen:
            return None
        seen.add(index)
        if item.get("file") != f"{index}.jpg":
            return None
        items.append({"index": index, "file": f"{index}.jpg"})
    return {"type": SAMPLE_PREDICTIONS, "version": DOCUMENT_VERSION, "items": items}


def parse_result_document(contract: TrainingContract, doc_type: str, raw: bytes) -> dict[str, Any] | None:
    """The document ``raw`` holds, rebuilt from its known fields, or None if it must be ignored.

    None for: a type the contract does not list, more than 2 MB, not UTF-8 JSON, the wrong ``type`` or
    ``version``, a number that is not finite or too large to hold exactly, an epoch point keyed by
    anything but a contract metric id, more than 1000 points, a ``bestEpoch`` that is not one of the
    returned epochs, a matrix that is not square, is over 101 by 101 or holds a negative or oversized
    cell, a class name that is empty or over 100 characters, or sample predictions whose ``items`` are
    not 1 to ``MAX_PREDICTIONS`` objects each holding a unique ``index`` in 1..``MAX_PREDICTIONS`` and
    a ``file`` named for it, sample masks that break a limit of ``sample_masks_document``, or a crop summary
    or sample classes that break a limit of ``crop_summary_document`` or ``sample_classes_document``.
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
    if doc_type == SAMPLE_PREDICTIONS:
        return _parse_predictions(doc)
    if doc_type == SAMPLE_MASKS:
        return _parse_masks(doc)
    if doc_type == CROP_SUMMARY:
        return _parse_crop_summary(doc)
    if doc_type == SAMPLE_CLASSES:
        return _parse_sample_classes(doc)
    return None

"""The evaluation document (v1): how a trained model scored on a dataset version, and the reader that checks it.

The scorer that builds the document lives in ``cvf_core.domain.evaluation_scoring``. The training worker (or a
user's own machine) writes the document, so the API and the web app read it back only through
``parse_evaluation_document``, which treats the bytes as untrusted: it returns None for anything that does not fit
and otherwise a dict rebuilt from the known fields.

Class indexes. ``classes`` lists every class of the model and of the version once, by name, in the order the API
recorded; every ``classId`` in the document is an index into that list. A class is scored only when it is in both
(``inModel`` and ``inVersion``); the others are listed under ``unmatched`` with a count.

    {type: "evaluation", version: 1, scorerVersion, evaluationId, split,
     classes: [{name, inModel, inVersion}],
     frames: {evaluated, inSplit, sampled},
     settings: {confidence, iou, collectConfidence, maxDetections, imageSize, device?},
     metrics: {<contract metric id>: 0..1},
     perClass: [{classId, objects, frames, precision, recall, map50, map5095}],       # shared classes
     unmatched: {modelOnly: [{classId, predicted}], versionOnly: [{classId, objects}]},
     confusion: {confidence, iou, classes, matrix}  or  {confidence, iou, pairs},     # pairs above 100 shared classes
     worst: [{index, frame, width, height, misses, falseAlarms, truths, predictions}],
     errorFrames: [[frame, misses, falseAlarms]]}
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.predictions import (
    MAX_FRAME_SIDE,
    MAX_PREDICT_DETECTIONS,
    no_duplicate_keys,
    reject_constant,
    unit_value,
)
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import MAX_DOCUMENT_BYTES, MAX_MATRIX_SIZE, _parse_matrix

EVALUATION = "evaluation"
DOCUMENT_VERSION = 1
# Recorded in every document. The API reuses a completed evaluation only when it equals this, so a scoring fix is
# never hidden behind old results. Raise it with any change to how the scorer counts.
SCORER_VERSION = 1
SPLITS = ("val", "train", "all")
OUTCOMES = ("found", "missed", "false-alarm", "wrong-class")
TRUTH_OUTCOMES = ("found", "missed", "wrong-class")
PREDICTION_OUTCOMES = ("found", "false-alarm", "wrong-class")
MAX_WORST_FRAMES = 24
MAX_BOXES_PER_FRAME = 100
MAX_CLASSES = 1000
MAX_CLASS_NAME = 100
MAX_ERROR_FRAMES = 5000
MAX_FRAMES = 20000
# The confusion matrix covers up to this many shared classes (plus "background" = MAX_MATRIX_SIZE); above it the
# document carries the most-confused pairs instead, so a large class set cannot push it over MAX_DOCUMENT_BYTES.
MAX_MATRIX_CLASSES = MAX_MATRIX_SIZE - 1
MAX_CONFUSED_PAIRS = 50
BACKGROUND = "background"
_MAX_COUNT = 2 ** 31 - 1
_MAX_DEVICE = 32


@dataclass(frozen=True)
class ExpectedEvaluation:
    """What the API recorded when it started the evaluation; a document that differs is refused.

    ``classes`` are the class names in the order of the document's ``classes`` list. ``metrics``, when given, are
    the metric ids the family's contract ``evaluation`` lists: the document must carry exactly those.
    """

    evaluation_id: str
    split: str
    classes: Sequence[str]
    metrics: Sequence[str] | None = None


def _whole(value: Any, low: int = 0, high: int = _MAX_COUNT) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        return None
    return value


def _clean_name(name: Any) -> bool:
    return isinstance(name, str) and 0 < len(name) <= MAX_CLASS_NAME and name == safe_class_label(name)


def _keys(raw: Any, keys: set[str], optional: frozenset[str] = frozenset()) -> bool:
    return isinstance(raw, dict) and keys <= set(raw) <= keys | optional


def _parse_classes(raw: Any, expected: ExpectedEvaluation) -> list[dict[str, Any]] | None:
    names = list(expected.classes)
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_CLASSES or len(raw) != len(names):
        return None
    if len(set(names)) != len(names) or any(not _clean_name(n) for n in names):
        return None
    out = []
    for row, name in zip(raw, names):
        if not _keys(row, {"name", "inModel", "inVersion"}) or row["name"] != name:
            return None
        if not isinstance(row["inModel"], bool) or not isinstance(row["inVersion"], bool):
            return None
        if not row["inModel"] and not row["inVersion"]:
            return None
        out.append({"name": name, "inModel": row["inModel"], "inVersion": row["inVersion"]})
    return out


def _parse_frames(raw: Any) -> dict[str, Any] | None:
    if not _keys(raw, {"evaluated", "inSplit", "sampled"}):
        return None
    evaluated, in_split = _whole(raw["evaluated"], 1, MAX_FRAMES), _whole(raw["inSplit"], 1, _MAX_COUNT)
    sampled = raw["sampled"]
    if evaluated is None or in_split is None or not isinstance(sampled, bool) or evaluated > in_split:
        return None
    if sampled != (evaluated < in_split):
        return None
    return {"evaluated": evaluated, "inSplit": in_split, "sampled": sampled}


def _parse_settings(raw: Any) -> dict[str, Any] | None:
    if not _keys(raw, {"confidence", "iou", "collectConfidence", "maxDetections", "imageSize"}, frozenset({"device"})):
        return None
    out: dict[str, Any] = {}
    for key in ("confidence", "iou", "collectConfidence"):
        value = unit_value(raw[key])
        if value is None:
            return None
        out[key] = value
    max_detections, image_size = _whole(raw["maxDetections"], 1, MAX_PREDICT_DETECTIONS), _whole(raw["imageSize"], 32, 4096)
    if max_detections is None or image_size is None:
        return None
    out.update(maxDetections=max_detections, imageSize=image_size)
    if "device" in raw:
        device = raw["device"]
        if not isinstance(device, str) or not 0 < len(device) <= _MAX_DEVICE or not device.isprintable():
            return None
        out["device"] = device
    return out


def _parse_metrics(raw: Any, expected: ExpectedEvaluation) -> dict[str, float] | None:
    if not isinstance(raw, dict) or not raw:
        return None
    allowed = set(expected.metrics) if expected.metrics is not None else set(load_training_contract().metric_ids)
    if expected.metrics is not None and set(raw) != allowed:
        return None
    out = {}
    for key, value in raw.items():
        if key not in allowed:
            return None
        number = unit_value(value)
        if number is None:
            return None
        out[key] = number
    return out


def _count(row: dict[str, Any], key: str) -> int | None:
    return _whole(row.get(key))


def _parse_per_class(raw: Any, classes: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    shared = set(_shared(classes))
    if not isinstance(raw, list) or len(raw) != len(shared):
        return None
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in raw:
        if not _keys(row, {"classId", "objects", "frames", "precision", "recall", "map50", "map5095"}):
            return None
        class_id = _whole(row["classId"], 0, len(classes) - 1)
        if class_id is None or class_id in seen or not (classes[class_id]["inModel"] and classes[class_id]["inVersion"]):
            return None
        seen.add(class_id)
        objects, frames = _count(row, "objects"), _count(row, "frames")
        scores = {key: unit_value(row[key]) for key in ("precision", "recall", "map50", "map5095")}
        if objects is None or frames is None or any(v is None for v in scores.values()):
            return None
        out.append({"classId": class_id, "objects": objects, "frames": frames, **scores})
    return out if seen == shared else None


def _parse_unmatched(raw: Any, classes: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not _keys(raw, {"modelOnly", "versionOnly"}):
        return None
    out: dict[str, Any] = {}
    for key, side, other, field in (
        ("modelOnly", "inModel", "inVersion", "predicted"), ("versionOnly", "inVersion", "inModel", "objects"),
    ):
        rows = raw[key]
        if not isinstance(rows, list) or len(rows) > len(classes):
            return None
        seen: set[int] = set()
        parsed = []
        for row in rows:
            if not _keys(row, {"classId", field}):
                return None
            class_id, count = _whole(row["classId"], 0, len(classes) - 1), _whole(row[field])
            if class_id is None or count is None or class_id in seen:
                return None
            if not classes[class_id][side] or classes[class_id][other]:
                return None
            seen.add(class_id)
            parsed.append({"classId": class_id, field: count})
        out[key] = parsed
    return out


def _shared(classes: list[dict[str, Any]]) -> list[int]:
    return [i for i, c in enumerate(classes) if c["inModel"] and c["inVersion"]]


def _parse_confusion(raw: Any, classes: list[dict[str, Any]]) -> dict[str, Any] | None:
    shared = _shared(classes)
    if not isinstance(raw, dict) or "confidence" not in raw or "iou" not in raw:
        return None
    confidence, iou = unit_value(raw["confidence"]), unit_value(raw["iou"])
    if confidence is None or iou is None:
        return None
    if len(shared) <= MAX_MATRIX_CLASSES:
        if not _keys(raw, {"confidence", "iou", "classes", "matrix"}):
            return None
        parsed = _parse_matrix({"classes": raw["classes"], "matrix": raw["matrix"]})
        if parsed is None or parsed["classes"] != [classes[i]["name"] for i in shared] + [BACKGROUND]:
            return None
        return {"confidence": confidence, "iou": iou, "classes": parsed["classes"], "matrix": parsed["matrix"]}
    if not _keys(raw, {"confidence", "iou", "pairs"}):
        return None
    pairs = raw["pairs"]
    if not isinstance(pairs, list) or len(pairs) > MAX_CONFUSED_PAIRS:
        return None
    allowed = set(shared)
    out = []
    seen: set[tuple[int, int]] = set()
    for row in pairs:
        if not _keys(row, {"trueClassId", "predictedClassId", "count"}):
            return None
        true_id, predicted_id, count = (
            _whole(row["trueClassId"], 0, len(classes) - 1), _whole(row["predictedClassId"], 0, len(classes) - 1),
            _whole(row["count"], 1),
        )
        if None in (true_id, predicted_id, count) or true_id == predicted_id or true_id not in allowed or predicted_id not in allowed:
            return None
        if (true_id, predicted_id) in seen:
            return None
        seen.add((true_id, predicted_id))
        out.append({"trueClassId": true_id, "predictedClassId": predicted_id, "count": count})
    return {"confidence": confidence, "iou": iou, "pairs": out}


def _parse_boxes(raw: Any, classes: list[dict[str, Any]], outcomes: tuple[str, ...], with_confidence: bool) -> list[dict[str, Any]] | None:
    if not isinstance(raw, list) or len(raw) > MAX_BOXES_PER_FRAME:
        return None
    shared = set(_shared(classes))
    out = []
    for row in raw:
        keys = {"classId", "box", "outcome"} | ({"confidence"} if with_confidence else set())
        if not _keys(row, keys):
            return None
        class_id, outcome, box = _whole(row["classId"], 0, len(classes) - 1), row["outcome"], row["box"]
        if class_id is None or class_id not in shared or outcome not in outcomes:
            return None
        if not isinstance(box, list) or len(box) != 4:
            return None
        x1, y1, x2, y2 = (unit_value(v) for v in box)
        if None in (x1, y1, x2, y2) or x1 > x2 or y1 > y2:
            return None
        item: dict[str, Any] = {"classId": class_id, "box": [x1, y1, x2, y2], "outcome": outcome}
        if with_confidence:
            confidence = unit_value(row["confidence"])
            if confidence is None:
                return None
            item["confidence"] = confidence
        out.append(item)
    return out


def _parse_worst(raw: Any, classes: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    if not isinstance(raw, list) or len(raw) > MAX_WORST_FRAMES:
        return None
    out = []
    seen: set[int] = set()
    seen_frames: set[int] = set()
    for row in raw:
        if not _keys(row, {"index", "frame", "width", "height", "misses", "falseAlarms", "truths", "predictions"}):
            return None
        index = _whole(row["index"], 1, MAX_WORST_FRAMES)
        frame = _whole(row["frame"])
        width, height = _whole(row["width"], 1, MAX_FRAME_SIDE), _whole(row["height"], 1, MAX_FRAME_SIDE)
        misses, alarms = _whole(row["misses"]), _whole(row["falseAlarms"])
        truths = _parse_boxes(row["truths"], classes, TRUTH_OUTCOMES, False)
        predictions = _parse_boxes(row["predictions"], classes, PREDICTION_OUTCOMES, True)
        if None in (index, frame, width, height, misses, alarms, truths, predictions) or index in seen:
            return None
        if frame in seen_frames:
            return None
        seen.add(index)
        seen_frames.add(frame)
        out.append({
            "index": index, "frame": frame, "width": width, "height": height, "misses": misses, "falseAlarms": alarms,
            "truths": truths, "predictions": predictions,
        })
    return out if seen == set(range(1, len(out) + 1)) else None


def _parse_error_frames(raw: Any, evaluated: int) -> list[list[int]] | None:
    if not isinstance(raw, list) or len(raw) > min(MAX_ERROR_FRAMES, evaluated):
        return None
    out: list[list[int]] = []
    previous = -1
    for row in raw:
        if not isinstance(row, list) or len(row) != 3:
            return None
        frame, misses, alarms = _whole(row[0]), _whole(row[1]), _whole(row[2])
        if None in (frame, misses, alarms) or frame <= previous:
            return None
        previous = frame
        out.append([frame, misses, alarms])
    return out


def parse_evaluation_document(raw: bytes, expected: ExpectedEvaluation) -> dict[str, Any] | None:
    """The evaluation document ``raw`` holds, rebuilt from its known fields, or None when it must be refused.

    None for: more than 2 MiB, not UTF-8 JSON, a NaN or Infinity, a duplicate key, the wrong ``type`` or
    ``version``, an evaluation id, split or class list (names and order) that is not ``expected``, a class with
    neither ``inModel`` nor ``inVersion``, more than 1,000 classes, a name over 100 characters or with a control
    character, a count that is not a whole number, a score outside 0..1, metrics other than the family's, a
    ``classId`` outside ``classes`` or not a shared class where it must be, a duplicate row, more than 24 worst
    frames or 100 boxes in one, more than 5,000 error frames, a confusion matrix above 100 shared classes (it
    carries at most 50 pairs instead), or any other field that is missing or extra.
    """
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_DOCUMENT_BYTES:
        return None
    if expected.split not in SPLITS:
        return None
    try:
        doc = json.loads(
            bytes(raw).decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=no_duplicate_keys
        )
    except (ValueError, RecursionError):
        return None
    keys = {
        "type", "version", "scorerVersion", "evaluationId", "split", "classes", "frames", "settings", "metrics",
        "perClass", "unmatched", "confusion", "worst", "errorFrames",
    }
    if not _keys(doc, keys) or not isinstance(doc["type"], str) or doc["type"] != EVALUATION:
        return None
    if doc["evaluationId"] != expected.evaluation_id or doc["split"] != expected.split:
        return None
    if _whole(doc["version"], DOCUMENT_VERSION, DOCUMENT_VERSION) is None:
        return None
    scorer = _whole(doc["scorerVersion"], 1, _MAX_COUNT)
    classes = _parse_classes(doc["classes"], expected)
    if scorer is None or classes is None or not _shared(classes):
        return None
    frames = _parse_frames(doc["frames"])
    settings = _parse_settings(doc["settings"])
    metrics = _parse_metrics(doc["metrics"], expected)
    if frames is None or settings is None or metrics is None:
        return None
    per_class = _parse_per_class(doc["perClass"], classes)
    unmatched = _parse_unmatched(doc["unmatched"], classes)
    confusion = _parse_confusion(doc["confusion"], classes)
    worst = _parse_worst(doc["worst"], classes)
    error_frames = _parse_error_frames(doc["errorFrames"], frames["evaluated"])
    if None in (per_class, unmatched, confusion, worst, error_frames):
        return None
    return {
        "type": EVALUATION, "version": DOCUMENT_VERSION, "scorerVersion": scorer,
        "evaluationId": expected.evaluation_id, "split": expected.split, "classes": classes, "frames": frames,
        "settings": settings, "metrics": metrics, "perClass": per_class, "unmatched": unmatched,
        "confusion": confusion, "worst": worst, "errorFrames": error_frames,
    }


__all__ = [
    "EVALUATION", "DOCUMENT_VERSION", "SCORER_VERSION", "SPLITS", "OUTCOMES", "TRUTH_OUTCOMES", "PREDICTION_OUTCOMES",
    "MAX_WORST_FRAMES", "MAX_BOXES_PER_FRAME", "MAX_CLASSES", "MAX_CLASS_NAME", "MAX_ERROR_FRAMES", "MAX_FRAMES",
    "MAX_MATRIX_CLASSES", "MAX_CONFUSED_PAIRS", "BACKGROUND", "ExpectedEvaluation", "parse_evaluation_document",
]

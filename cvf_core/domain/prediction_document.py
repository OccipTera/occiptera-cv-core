"""The prediction document (v1): what a model predicted on one image or one video, and the reader that checks it.

A prediction runs a trained model on one image or one video on the user's own machine; the runner writes the
document and the API reads it back only through ``parse_prediction_document``, which treats the bytes as untrusted:
it returns None for anything that does not fit and otherwise a dict rebuilt from the known fields, never the parsed
input object.

Class indexes. ``classes`` lists every class of the model once, by name, in the order the API recorded; every
``classId`` in the document is an index into that list.

    {type: "prediction", version: 1, predictionId, task: "detect"|"segment", source: "image"|"video",
     classes: [name], width, height,
     frames: {total, covered, stride},
     settings: {minConfidence, iou, maxDetections, imageSize, device?},
     items: [{frame, detections: [{classId, confidence, box, polygon?}]}]}

``frames.total`` is the number of frames the source has (1 for an image), ``frames.covered`` the number of items the
document carries and ``frames.stride`` the gap between two predicted frames. An image document carries exactly one
item, at frame 0. Every predicted frame is an item, even one the model found nothing on.

The builder, ``prediction_document``, assembles the document from the pieces a runner has and thins it until it fits
``MAX_DOCUMENT_BYTES``: it raises ``minConfidence`` to 0.10, 0.25, 0.40 and 0.50 in turn, dropping the detections
below each, and raises ``PredictionTooLarge`` when even 0.50 does not bring it under the cap.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cvf_core.domain.class_labels import MAX_LABEL, safe_class_label
from cvf_core.domain.predictions import (
    IMAGE_SIZE_RANGE,
    MAX_FRAME_SIDE,
    MAX_PREDICT_DETECTIONS,
    no_duplicate_keys,
    parse_detection,
    reject_constant,
    unit_value,
)

PREDICTION = "prediction"
DOCUMENT_VERSION = 1
# The two tasks a prediction document describes. The training contract's TASKS is wider (obb, classify, pose); a
# document of any other task is refused here rather than read.
PREDICTION_TASKS = ("detect", "segment")
SOURCES = ("image", "video")
MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
# A document with more brackets than this is refused before json.loads is called: counting bytes is cheap and it is
# an upper bound on the work parsing would do.
MAX_BRACKETS = 1_000_000
# A frame index of a video document is below this; an image document has only frame 0.
MAX_FRAME_INDEX = 18000
# The floors the builder raises minConfidence to, in order, while a document is over MAX_DOCUMENT_BYTES.
THINNING_STEPS = (0.10, 0.25, 0.40, 0.50)
_MAX_COUNT = 2 ** 31 - 1
_MAX_DEVICE = 32
_SETTINGS = {"minConfidence", "iou", "maxDetections", "imageSize"}
_ITEM = {"frame", "detections"}


class PredictionTooLarge(Exception):
    """The document a runner produced is over ``MAX_DOCUMENT_BYTES`` even at the highest thinning floor."""


@dataclass(frozen=True)
class ExpectedPrediction:
    """What the API recorded when it started the prediction; a document that differs is refused.

    ``classes`` are the class names in the order of the document's ``classes`` list.
    """

    prediction_id: str
    task: str
    source: str
    classes: Sequence[str]


def _whole(value: Any, low: int, high: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        return None
    return value


def _clean_name(name: Any) -> bool:
    return isinstance(name, str) and 0 < len(name) <= MAX_LABEL and name == safe_class_label(name)


def _has(raw: Any, keys: set[str]) -> bool:
    return isinstance(raw, dict) and keys <= set(raw)


def _polygon_mode(task: str) -> str:
    return "required" if task == "segment" else "forbidden"


def _check_names(names: Sequence[str]) -> list[str]:
    if any(not _clean_name(name) for name in names):
        raise ValueError("a prediction document's class names must be plain labels of 1 to 100 characters")
    if len(set(names)) != len(names):
        raise ValueError("a prediction document's class names must be unique")
    return list(names)


def _parse_classes(raw: Any, expected: ExpectedPrediction) -> list[str] | None:
    names = list(expected.classes)
    if not isinstance(raw, list) or len(raw) != len(names):
        return None
    if any(not _clean_name(name) for name in names) or len(set(names)) != len(names):
        return None
    if any(not isinstance(row, str) or row != name for row, name in zip(raw, names)):
        return None
    return names


def _parse_settings(raw: Any) -> dict[str, Any] | None:
    if not _has(raw, _SETTINGS):
        return None
    out: dict[str, Any] = {}
    for key in ("minConfidence", "iou"):
        value = unit_value(raw[key])
        if value is None:
            return None
        out[key] = value
    max_detections = _whole(raw["maxDetections"], 1, MAX_PREDICT_DETECTIONS)
    image_size = _whole(raw["imageSize"], *IMAGE_SIZE_RANGE)
    if max_detections is None or image_size is None:
        return None
    out.update(maxDetections=max_detections, imageSize=image_size)
    if "device" in raw:
        device = raw["device"]
        if not isinstance(device, str) or not 0 < len(device) <= _MAX_DEVICE or not device.isprintable():
            return None
        out["device"] = device
    return out


def _parse_frames(raw: Any, source: str, count: int) -> dict[str, int] | None:
    """The document's own ``frames`` block, checked against the ``count`` items it actually carries."""
    if not _has(raw, {"total", "covered", "stride"}):
        return None
    total, stride, covered = _whole(raw["total"], 1, _MAX_COUNT), _whole(raw["stride"], 1, _MAX_COUNT), _whole(raw["covered"], 1, _MAX_COUNT)
    if total is None or stride is None or covered is None or covered != count:
        return None
    if source == "image":
        return {"total": 1, "covered": 1, "stride": 1} if (total, stride) == (1, 1) else None
    return {"total": total, "covered": covered, "stride": stride} if covered <= total else None


def _parse_items(raw: Any, expected: ExpectedPrediction, class_count: int, max_detections: int, stride: int, total: int) -> list[dict[str, Any]] | None:
    polygon = _polygon_mode(expected.task)
    if not isinstance(raw, list):
        return None
    out: list[dict[str, Any]] = []
    previous = -1
    for row in raw:
        if not _has(row, _ITEM) or not isinstance(row["detections"], list):
            return None
        frame = _whole(row["frame"], 0, min(MAX_FRAME_INDEX, total) - 1)
        detections = row["detections"]
        if frame is None or frame <= previous or frame % stride or len(detections) > max_detections:
            return None
        if expected.source == "image" and frame != 0:
            return None
        parsed = [parse_detection(d, class_count, polygon) for d in detections]
        if any(detection is None for detection in parsed):
            return None
        out.append({"frame": frame, "detections": parsed})
        previous = frame
    return out


def parse_prediction_document(raw: bytes, expected: ExpectedPrediction) -> dict[str, Any] | None:
    """The prediction document ``raw`` holds, rebuilt from its known fields, or None when it must be refused.

    None for: not bytes, more than 8 MiB or more than 1,000,000 brackets (both refused before ``json.loads`` is
    called), not UTF-8 JSON, a NaN or Infinity, a duplicate key, the wrong ``type`` or ``version``, a prediction id,
    task or source that is not ``expected``'s, a class list (names and order) that is not ``expected``'s, a width or
    a height outside 1..16384, a frame that is not a whole number, not increasing, off the stride, 18000 or above or not below ``frames.total``,
    an image document that is not exactly one item at frame 0, a confidence or a box coordinate outside 0..1, a
    ``classId`` outside ``classes``, more detections in one frame than ``settings.maxDetections``, a polygon on a
    detect document or none on a segment one, or any field that is missing. Extra fields are dropped, not refused.
    """
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_DOCUMENT_BYTES:
        return None
    if raw.count(b"[") + raw.count(b"{") > MAX_BRACKETS:
        return None
    if expected.task not in PREDICTION_TASKS or expected.source not in SOURCES:
        return None
    try:
        doc = json.loads(
            bytes(raw).decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=no_duplicate_keys
        )
    except (ValueError, RecursionError):
        return None
    if not isinstance(doc, dict) or doc.get("type") != PREDICTION:
        return None
    if _whole(doc.get("version"), DOCUMENT_VERSION, DOCUMENT_VERSION) is None:
        return None
    if doc.get("predictionId") != expected.prediction_id or doc.get("task") != expected.task or doc.get("source") != expected.source:
        return None
    classes = _parse_classes(doc.get("classes"), expected)
    width, height = _whole(doc.get("width"), 1, MAX_FRAME_SIDE), _whole(doc.get("height"), 1, MAX_FRAME_SIDE)
    settings = _parse_settings(doc.get("settings"))
    raw_items = doc.get("items")
    if classes is None or width is None or height is None or settings is None or not isinstance(raw_items, list):
        return None
    frames = _parse_frames(doc.get("frames"), expected.source, len(raw_items))
    if frames is None:
        return None
    items = _parse_items(raw_items, expected, len(classes), settings["maxDetections"], frames["stride"], frames["total"])
    if items is None:
        return None
    return {
        "type": PREDICTION, "version": DOCUMENT_VERSION, "predictionId": expected.prediction_id,
        "task": expected.task, "source": expected.source, "classes": classes, "width": width, "height": height,
        "frames": frames, "settings": settings, "items": items,
    }


def _check_settings(raw: Any) -> dict[str, Any]:
    if not _has(raw, _SETTINGS):
        raise ValueError("a prediction document's settings carry minConfidence, iou, maxDetections and imageSize")
    out: dict[str, Any] = {}
    for key in ("minConfidence", "iou"):
        value = unit_value(raw[key])
        if value is None:
            raise ValueError(f"a prediction document's settings['{key}'] must be a number from 0 to 1")
        out[key] = value
    max_detections = _whole(raw["maxDetections"], 1, MAX_PREDICT_DETECTIONS)
    image_size = _whole(raw["imageSize"], *IMAGE_SIZE_RANGE)
    if max_detections is None or image_size is None:
        raise ValueError(f"a prediction document's maxDetections must be 1 to {MAX_PREDICT_DETECTIONS} and its imageSize {IMAGE_SIZE_RANGE[0]} to {IMAGE_SIZE_RANGE[1]}")
    out.update(maxDetections=max_detections, imageSize=image_size)
    if "device" in raw:
        device = raw["device"]
        if not isinstance(device, str) or not 0 < len(device) <= _MAX_DEVICE or not device.isprintable():
            raise ValueError("a prediction document's settings['device'] must be a printable name of 1 to 32 characters")
        out["device"] = device
    return out


def _check_frames(source: str, items: Sequence[Any], total_frames: Any, stride: Any) -> dict[str, int]:
    if source == "image":
        if _whole(stride, 1, 1) is None or (total_frames is not None and _whole(total_frames, 1, 1) is None):
            raise ValueError("an image prediction covers one frame at stride 1")
        if len(items) != 1 or not _has(items[0], _ITEM) or _whole(items[0]["frame"], 0, 0) is None:
            raise ValueError("an image prediction document carries exactly one item, at frame 0")
        return {"total": 1, "covered": 1, "stride": 1}
    total, step = _whole(total_frames, 1, _MAX_COUNT), _whole(stride, 1, _MAX_COUNT)
    if total is None or step is None:
        raise ValueError("a video prediction document's frames carry a total and a stride of at least 1")
    if len(items) > total:
        raise ValueError("a prediction document covers no more frames than its source has")
    return {"total": total, "covered": len(items), "stride": step}


def _check_items(items: Any, expected: ExpectedPrediction, max_detections: int, stride: int, total: int) -> list[dict[str, Any]]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        raise ValueError("a prediction document's items are a sequence of {frame, detections}")
    polygon = _polygon_mode(expected.task)
    out: list[dict[str, Any]] = []
    previous = -1
    for row in items:
        if not _has(row, _ITEM) or not isinstance(row["detections"], list):
            raise ValueError("a prediction document's item carries a frame and its detections")
        frame = _whole(row["frame"], 0, min(MAX_FRAME_INDEX, total) - 1)
        detections = row["detections"]
        if frame is None or frame <= previous or frame % stride:
            raise ValueError("a prediction document's frames increase, each is a multiple of the stride and below the source's total")
        if len(detections) > max_detections:
            raise ValueError(f"a prediction document carries at most {max_detections} detections in one frame")
        previous = frame
        parsed = [parse_detection(d, len(expected.classes), polygon) for d in detections]
        if any(detection is None for detection in parsed):
            raise ValueError("a prediction document's detections carry a class id, a confidence, a box and, for a segment, a polygon")
        out.append({"frame": frame, "detections": parsed})
    return out


def _dumps(doc: dict[str, Any]) -> bytes:
    return json.dumps(doc, separators=(",", ":")).encode("utf-8")


def _drop_below(doc: dict[str, Any], floor: float) -> dict[str, Any]:
    settings = {**doc["settings"], "minConfidence": floor}
    items = [
        {"frame": row["frame"], "detections": [d for d in row["detections"] if d["confidence"] >= floor]}
        for row in doc["items"]
    ]
    return {**doc, "settings": settings, "items": items}


def _thinned_to_fit(doc: dict[str, Any]) -> dict[str, Any]:
    if len(_dumps(doc)) <= MAX_DOCUMENT_BYTES:
        return doc
    for floor in THINNING_STEPS:
        if floor <= doc["settings"]["minConfidence"]:
            continue
        doc = _drop_below(doc, floor)
        if len(_dumps(doc)) <= MAX_DOCUMENT_BYTES:
            return doc
    raise PredictionTooLarge(f"a prediction document is over {MAX_DOCUMENT_BYTES} bytes even at minConfidence {THINNING_STEPS[-1]}")


def prediction_document(
    *,
    expected: ExpectedPrediction,
    width: int,
    height: int,
    settings: Mapping[str, Any],
    items: Sequence[Mapping[str, Any]],
    total_frames: int | None = None,
    stride: int = 1,
) -> dict[str, Any]:
    """The prediction result document for one prediction, thinned until it fits ``MAX_DOCUMENT_BYTES``.

    ``items`` are the predicted frames in order, each ``{frame, detections}``; a frame the model found nothing on is
    an item with no detections. ``total_frames`` is the number of frames the source video has and ``stride`` the gap
    between two predicted frames; both are ignored for an image source, which is one frame at stride 1. Raises
    ValueError for a field of the wrong kind and ``PredictionTooLarge`` when no thinning floor brings the document
    under the cap. The document it returns passes ``parse_prediction_document``.
    """
    names = _check_names(list(expected.classes))
    if expected.task not in PREDICTION_TASKS:
        raise ValueError(f"a prediction document's task must be one of {', '.join(PREDICTION_TASKS)}")
    if expected.source not in SOURCES:
        raise ValueError(f"a prediction document's source must be one of {', '.join(SOURCES)}")
    side = (_whole(width, 1, MAX_FRAME_SIDE), _whole(height, 1, MAX_FRAME_SIDE))
    if None in side:
        raise ValueError(f"a prediction document's width and height are whole numbers from 1 to {MAX_FRAME_SIDE}")
    checked = _check_settings(settings)
    frames = _check_frames(expected.source, items, total_frames, stride)
    doc = {
        "type": PREDICTION, "version": DOCUMENT_VERSION, "predictionId": expected.prediction_id,
        "task": expected.task, "source": expected.source, "classes": names, "width": side[0], "height": side[1],
        "frames": frames, "settings": checked,
        "items": _check_items(items, expected, checked["maxDetections"], frames["stride"], frames["total"]),
    }
    return _thinned_to_fit(doc)


__all__ = [
    "PREDICTION", "DOCUMENT_VERSION", "PREDICTION_TASKS", "SOURCES", "MAX_DOCUMENT_BYTES", "MAX_BRACKETS",
    "MAX_FRAME_INDEX", "THINNING_STEPS", "PredictionTooLarge", "ExpectedPrediction", "parse_prediction_document",
    "prediction_document",
]
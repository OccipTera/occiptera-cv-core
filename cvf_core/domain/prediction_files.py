"""The download files a prediction can be exported as: one COCO JSON document, or one YOLO zip.

Both take a parsed prediction document (the dict ``parse_prediction_document`` or ``prediction_document`` returns,
never raw bytes) and refuse a document that lacks a field they read with ValueError. They take a confidence threshold, and keep only
the detections whose confidence is at or above it. The document's boxes and polygons are normalised 0..1 of the
frame (that is what ``parse_detection`` reads), so the COCO file converts them to pixels with the document's
``width`` and ``height`` while the YOLO rows stay normalised, the way a YOLO label file is read.

* ``coco_json``: ``{images, annotations, categories}``. One image per predicted frame, its id the frame number and
  its ``file_name`` the frame zero-padded to six digits; categories with ids from 1, one per class; annotations with
  a pixel ``bbox`` ``[x, y, w, h]``, the ``area`` of that box, ``iscrowd: 0``, the detection's ``score`` and, for a
  segment document, one flat pixel ``segmentation`` polygon.
* ``yolo_zip``: ``classes.txt`` (one class name per line) and ``labels/{frame:06d}.txt`` for every predicted frame,
  an empty file when nothing was kept. A row is ``class cx cy w h`` for a detect document and
  ``class x1 y1 x2 y2 ...`` for a segment one, the class id from 0 and every value normalised 0..1; no confidence
  column. Member names come only from the frame number, never from a string in the document, and the timestamps are
  fixed, so the same document always zips to the same bytes.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cvf_core.domain.prediction_document import PREDICTION_TASKS
from cvf_core.domain.predictions import finite_number

# Fixed zip timestamps: two builds of the same document are byte-identical.
_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
# A YOLO row's normalised values carry six decimals, so a row maps back to its detection to within 5e-7 of a frame.
_ROW_FORMAT = "{:.6f}"


@dataclass(frozen=True)
class _Source:
    """The pieces of a prediction document the two builders read."""

    classes: tuple[str, ...]
    width: int
    height: int
    segment: bool
    items: tuple[tuple[int, tuple[dict[str, Any], ...]], ...]


def _threshold(confidence: Any) -> float:
    if not finite_number(confidence) or not 0 <= confidence <= 1:
        raise ValueError("a prediction export's confidence threshold is a number from 0 to 1")
    return float(confidence)


def _sequence(value: Any, what: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"a prediction document's {what} is a list")
    return value


def _check_detection(detection: Any, segment: bool) -> None:
    keys = {"classId", "confidence", "box"} | ({"polygon"} if segment else set())
    if not isinstance(detection, Mapping) or not keys <= set(detection):
        raise ValueError("a prediction document's detection carries a classId, a confidence, a box and, for a segment, a polygon")


def _read(document: Mapping[str, Any], confidence: float) -> _Source:
    """The document's class names, frame size, task and kept detections, in document order."""
    if not isinstance(document, Mapping):
        raise ValueError("a prediction document is a mapping")
    if document.get("task") not in PREDICTION_TASKS:
        raise ValueError(f"a prediction document's task must be one of {', '.join(PREDICTION_TASKS)}")
    classes = tuple(_sequence(document.get("classes"), "classes"))
    width, height = document.get("width"), document.get("height")
    if any(isinstance(side, bool) or not isinstance(side, int) or side < 1 for side in (width, height)):
        raise ValueError("a prediction document carries the frame's width and height")
    for item in _sequence(document.get("items"), "items"):
        if not isinstance(item, Mapping) or not {"frame", "detections"} <= set(item):
            raise ValueError("a prediction document's item carries a frame and its detections")
    items = tuple(
        (int(item["frame"]), tuple(_sequence(item["detections"], "detections")))
        for item in _sequence(document.get("items"), "items")
    )
    segment = document["task"] == "segment"
    for _, detections in items:
        for detection in detections:
            _check_detection(detection, segment)
    kept = tuple(
        (frame, tuple(d for d in detections if d["confidence"] >= confidence)) for frame, detections in items
    )
    return _Source(classes, width, height, segment, kept)


def _pixels(box: Sequence[float], width: int, height: int) -> tuple[float, float, float, float]:
    """A normalised 0..1 box ``[x1, y1, x2, y2]`` as the pixel ``[x, y, w, h]`` a COCO annotation carries."""
    x1, y1, x2, y2 = box
    left, top = x1 * width, y1 * height
    right, bottom = x2 * width, y2 * height
    return left, top, right - left, bottom - top


def _flat_polygon(points: Sequence[Sequence[float]], width: int, height: int) -> list[float]:
    """A normalised polygon as one flat list of pixel coordinates: ``[x1, y1, x2, y2, ...]``."""
    out: list[float] = []
    for x, y in points:
        out += [x * width, y * height]
    return out


def coco_json(document: Mapping[str, Any], confidence: float) -> bytes:
    """The COCO instance-annotation JSON of a parsed prediction document's detections at or above ``confidence``.

    Raises ValueError for a document that is not parsed (a segment detection without a polygon, a detection without
    its keys, a bad threshold).
    """
    source = _read(document, _threshold(confidence))
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for frame, detections in source.items:
        images.append({"id": frame, "file_name": f"{frame:06d}.jpg", "width": source.width, "height": source.height})
        for detection in detections:
            x, y, w, h = _pixels(detection["box"], source.width, source.height)
            annotation: dict[str, Any] = {
                "id": len(annotations) + 1,
                "image_id": frame,
                "category_id": detection["classId"] + 1,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
                "score": detection["confidence"],
            }
            if source.segment:
                annotation["segmentation"] = [_flat_polygon(detection["polygon"], source.width, source.height)]
            annotations.append(annotation)
    categories = [{"id": index + 1, "name": name, "supercategory": ""} for index, name in enumerate(source.classes)]
    return json.dumps({"images": images, "annotations": annotations, "categories": categories}).encode("utf-8")


def _row(detection: Mapping[str, Any], source: _Source) -> str:
    """One YOLO label row: the class id from 0, then the normalised box or polygon."""
    values = [str(detection["classId"])]
    if source.segment:
        for x, y in detection["polygon"]:
            values += [_ROW_FORMAT.format(x), _ROW_FORMAT.format(y)]
    else:
        x1, y1, x2, y2 = detection["box"]
        values += [
            _ROW_FORMAT.format((x1 + x2) / 2),
            _ROW_FORMAT.format((y1 + y2) / 2),
            _ROW_FORMAT.format(x2 - x1),
            _ROW_FORMAT.format(y2 - y1),
        ]
    return " ".join(values)


def _member(archive: zipfile.ZipFile, name: str, text: str) -> None:
    archive.writestr(zipfile.ZipInfo(name, date_time=_ZIP_TIME), text.encode("utf-8"), compress_type=zipfile.ZIP_DEFLATED)


def yolo_zip(document: Mapping[str, Any], confidence: float) -> bytes:
    """The YOLO zip of a parsed prediction document's detections at or above ``confidence`` (see the module docstring).

    Raises ValueError for a document that is not parsed (a segment detection without a polygon, a detection without
    its keys, a bad threshold).
    """
    source = _read(document, _threshold(confidence))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        _member(archive, "classes.txt", "".join(f"{name}\n" for name in source.classes))
        for frame, detections in source.items:
            _member(archive, f"labels/{frame:06d}.txt", "".join(f"{_row(d, source)}\n" for d in detections))
    return buffer.getvalue()


__all__ = ["coco_json", "yolo_zip"]
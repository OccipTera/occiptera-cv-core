"""Predictions: the request a family's predict runner gets, and the boxes it writes back.

Shared by the model evaluation (which scores them) and by "try a model on new images" (which draws them), so both
build the same request and read the same lines. The runner loads a model file a user's own machine may have written,
so everything it writes is untrusted: the functions here return None for anything that does not fit and never raise
on hostile input.

* ``predict_request``: the runner request ``{protocol, mode: "predict", predictor, ...}``, every value checked.
* ``parse_detection``: one detection ``{classId, confidence, box [x1, y1, x2, y2]}`` (and a polygon when the task has
  one), coordinates in 0..1 of the frame, rounded to 4 decimals.
* ``parse_prediction_line``: one line of the runner's ``predictions.jsonl``, one line per image.
* ``read_prediction_file``: the whole file, size capped before reading, exactly one line per expected image.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Collection
from pathlib import Path
from typing import Any

from cvf_core.domain.runner_protocol import PROTOCOL_VERSION
from cvf_core.domain.training_contract import PREDICTORS, TASKS

PREDICT_MODE = "predict"
COORDINATE_DECIMALS = 4
MIN_POLYGON_POINTS = 3
MAX_POLYGON_POINTS = 200
MAX_FRAME_SIDE = 16384
MAX_LINE_BYTES = 64 * 1024
MAX_PREDICTION_FILE_BYTES = 256 * 1024 * 1024
MAX_PREDICT_IMAGES = 20000
MAX_PREDICT_DETECTIONS = 300
MAX_IMAGE_NAME = 100
IMAGE_SIZE_RANGE = (32, 4096)
MAX_PREDICT_BATCH = 256
DEVICES = ("auto", "cpu", "cuda:0")
POLYGON_MODES = ("forbidden", "optional", "required")

# Numbers are accepted only below this magnitude: math.isfinite(10**400) raises OverflowError, and an int this large
# cannot be held exactly as a float anyway.
_MAX_EXACT = 2 ** 53


def finite_number(value: Any) -> bool:
    """True for a real number (not a bool) that is finite and small enough to be held exactly."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return abs(value) < _MAX_EXACT
    return math.isfinite(value) and abs(value) < _MAX_EXACT


def unit_value(value: Any) -> float | None:
    """``value`` rounded to 4 decimals when it is a finite number in 0..1, else None."""
    if not finite_number(value) or not 0 <= value <= 1:
        return None
    return round(float(value), COORDINATE_DECIMALS)


def _whole(value: Any, low: int, high: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        return None
    return value


def _plain_name(value: Any) -> bool:
    return (
        isinstance(value, str) and 0 < len(value) <= MAX_IMAGE_NAME and value.isprintable()
        and "/" not in value and "\\" not in value and value not in (".", "..")
    )


def predict_request(
    *,
    predictor: str,
    task: str,
    weights: str,
    image_dir: str,
    images: list[str],
    image_size: int,
    confidence: float,
    iou: float,
    max_detections: int,
    device: str = "auto",
    batch: int = 16,
) -> dict[str, Any]:
    """The request a predict runner receives: these fields and nothing else.

    ``weights`` and ``image_dir`` are local paths; ``images`` are plain file names inside ``image_dir`` (at most
    ``MAX_PREDICT_IMAGES``, each once). Raises ValueError for a field of the wrong kind; the caller has already
    decided every value.
    """
    if predictor not in PREDICTORS:
        raise ValueError(f"predict request: 'predictor' must be one of {', '.join(PREDICTORS)}")
    if task not in TASKS:
        raise ValueError(f"predict request: 'task' must be one of {', '.join(TASKS)}")
    for name, value in (("weights", weights), ("image_dir", image_dir)):
        if not isinstance(value, str) or not value or "\x00" in value:
            raise ValueError(f"predict request: '{name}' must be a non-empty local path")
    if not isinstance(images, list) or not 1 <= len(images) <= MAX_PREDICT_IMAGES:
        raise ValueError(f"predict request: 'images' must list 1 to {MAX_PREDICT_IMAGES} file names")
    if any(not _plain_name(n) for n in images) or len(set(images)) != len(images):
        raise ValueError("predict request: 'images' must be plain file names, each used once")
    if _whole(image_size, *IMAGE_SIZE_RANGE) is None:
        raise ValueError(f"predict request: 'image_size' must be a whole number from {IMAGE_SIZE_RANGE[0]} to {IMAGE_SIZE_RANGE[1]}")
    for name, value in (("confidence", confidence), ("iou", iou)):
        if not finite_number(value) or not 0 <= value <= 1:
            raise ValueError(f"predict request: '{name}' must be a number from 0 to 1")
    if _whole(max_detections, 1, MAX_PREDICT_DETECTIONS) is None:
        raise ValueError(f"predict request: 'max_detections' must be a whole number from 1 to {MAX_PREDICT_DETECTIONS}")
    if device not in DEVICES:
        raise ValueError(f"predict request: 'device' must be one of {', '.join(DEVICES)}")
    if _whole(batch, 1, MAX_PREDICT_BATCH) is None:
        raise ValueError(f"predict request: 'batch' must be a whole number from 1 to {MAX_PREDICT_BATCH}")
    return {
        "protocol": PROTOCOL_VERSION,
        "mode": PREDICT_MODE,
        "predictor": predictor,
        "task": task,
        "weights": weights,
        "image_dir": image_dir,
        "images": list(images),
        "image_size": image_size,
        "confidence": float(confidence),
        "iou": float(iou),
        "max_detections": max_detections,
        "device": device,
        "batch": batch,
    }


def parse_detection(
    raw: Any, class_count: int, polygon: str = "required", *, strict_box: bool = False
) -> dict[str, Any] | None:
    """One detection, rebuilt from its known fields, or None when it must be refused.

    ``{classId, confidence, box [x1, y1, x2, y2]}`` with the class id in 0..``class_count`` - 1 (a whole number),
    and confidence and box in 0..1 rounded to 4 decimals, ``x1 <= x2`` and ``y1 <= y2`` (``strict_box``: ``<``,
    so a box has an area). ``polygon`` says what the task carries: ``forbidden`` (the key must be absent),
    ``optional`` (kept when present) or ``required``; a polygon is 3 to 200 points ``[x, y]`` in 0..1.
    """
    if polygon not in POLYGON_MODES or not isinstance(raw, dict):
        return None
    class_id = _whole(raw.get("classId"), 0, class_count - 1)
    if class_id is None:
        return None
    confidence = unit_value(raw.get("confidence"))
    box = raw.get("box")
    if confidence is None or not isinstance(box, list) or len(box) != 4:
        return None
    x1, y1, x2, y2 = (unit_value(v) for v in box)
    if None in (x1, y1, x2, y2):
        return None
    if (x1 >= x2 or y1 >= y2) if strict_box else (x1 > x2 or y1 > y2):
        return None
    found: dict[str, Any] = {"classId": class_id, "confidence": confidence, "box": [x1, y1, x2, y2]}
    if "polygon" not in raw:
        return None if polygon == "required" else found
    if polygon == "forbidden":
        return None
    points_raw = raw["polygon"]
    if not isinstance(points_raw, list) or not MIN_POLYGON_POINTS <= len(points_raw) <= MAX_POLYGON_POINTS:
        return None
    points: list[list[float]] = []
    for point in points_raw:
        if not isinstance(point, list) or len(point) != 2:
            return None
        x, y = unit_value(point[0]), unit_value(point[1])
        if x is None or y is None:
            return None
        points.append([x, y])
    found["polygon"] = points
    return found


def reject_constant(_name: str) -> Any:
    raise ValueError("not a finite number")


def no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def parse_prediction_line(
    raw: str | bytes,
    expected_images: Collection[str],
    class_count: int,
    max_detections: int,
    *,
    seen: Collection[str] = (),
    polygon: str = "forbidden",
) -> dict[str, Any] | None:
    """One line of ``predictions.jsonl``: ``{image, width, height, detections}``, or None when it must be refused.

    At most 64 KiB. Refused: not UTF-8 JSON, a NaN or Infinity, a duplicate key, an image that is not in
    ``expected_images`` or is already in ``seen``, a size outside 1..16384 or a bool where a number belongs, more
    than ``max_detections`` detections, and any detection ``parse_detection`` refuses (a box with x1 > x2 or y1 > y2 is
    malformed). A detection whose box has no area once rounded to 4 decimals is dropped, not refused.
    """
    data = raw if isinstance(raw, (bytes, bytearray)) else str(raw).encode("utf-8", "surrogatepass")
    if len(data) > MAX_LINE_BYTES:
        return None
    try:
        value = json.loads(
            bytes(data).decode("utf-8"), parse_constant=reject_constant, object_pairs_hook=no_duplicate_keys
        )
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"image", "width", "height", "detections"}:
        return None
    image = value["image"]
    if not isinstance(image, str) or image not in expected_images or image in seen:
        return None
    width, height = _whole(value["width"], 1, MAX_FRAME_SIDE), _whole(value["height"], 1, MAX_FRAME_SIDE)
    found = value["detections"]
    if width is None or height is None or not isinstance(found, list) or len(found) > max_detections:
        return None
    parsed = [parse_detection(d, class_count, polygon) for d in found]
    if any(d is None for d in parsed):
        return None
    # A box that rounds to no area cannot be drawn or matched: the detection is dropped, the line is kept.
    detections = [d for d in parsed if d["box"][0] < d["box"][2] and d["box"][1] < d["box"][3]]
    return {"image": image, "width": width, "height": height, "detections": detections}


def read_prediction_file(
    path: Path,
    expected_images: Collection[str],
    class_count: int,
    max_detections: int,
    *,
    max_bytes: int = MAX_PREDICTION_FILE_BYTES,
    polygon: str = "forbidden",
) -> dict[str, dict[str, Any]] | None:
    """The runner's predictions by image name, or None when the file must be refused.

    The file's size is checked before anything is read (above ``max_bytes`` it is refused), then it is read line
    by line, never holding more than one line over 64 KiB. It must hold exactly one valid line per expected image:
    a missing image, a repeated one, a blank or oversized line, or a line past the last expected image refuses it.
    """
    expected = set(expected_images)
    try:
        if not expected or os.stat(path).st_size > max_bytes:
            return None
        found: dict[str, dict[str, Any]] = {}
        with open(path, "rb") as handle:
            while True:
                line = handle.readline(MAX_LINE_BYTES + 3)
                if not line:
                    break
                body = line[:-1] if line.endswith(b"\n") else line
                if body.endswith(b"\r"):
                    body = body[:-1]
                if len(found) >= len(expected):
                    return None
                parsed = parse_prediction_line(
                    body, expected, class_count, max_detections, seen=found, polygon=polygon
                )
                if parsed is None:
                    return None
                found[parsed["image"]] = {k: parsed[k] for k in ("width", "height", "detections")}
    except OSError:
        return None
    return found if len(found) == len(expected) else None


__all__ = [
    "PREDICT_MODE", "COORDINATE_DECIMALS", "MIN_POLYGON_POINTS", "MAX_POLYGON_POINTS", "MAX_FRAME_SIDE",
    "MAX_LINE_BYTES", "MAX_PREDICTION_FILE_BYTES", "MAX_PREDICT_IMAGES", "MAX_PREDICT_DETECTIONS", "DEVICES",
    "POLYGON_MODES", "finite_number", "unit_value", "reject_constant", "no_duplicate_keys", "predict_request", "parse_detection", "parse_prediction_line",
    "read_prediction_file",
]

"""Training dataset views: one published version folder turned into a training layout.

A view is what a trainer consumes: ``yolo-boxes`` is the flat YOLO label layout (the version's final
labels with contiguous class ids, plus ``data.yaml``), ``yolo-obb`` is the oriented-box layout (one row per kept mask,
``<class> x1 y1 x2 y2 x3 y3 x4 y4``, the corners from :func:`cvf_core.domain.mask_polygons.mask_to_oriented_box`,
with the same cross-checks but no polygon IoU; the summary's ``mean_fill`` and ``mean_upright_fill`` say how snugly the rotated and the
upright boxes hug the masks), ``coco-boxes`` is the COCO instance layout
(``annotations/instances_{split}.json``), and ``yolo-polygons`` is the YOLO segmentation layout: one
row per kept mask, ``<contiguous class id> x1 y1 x2 y2 ...`` with the polygon points from
:func:`cvf_core.domain.mask_polygons.trace_mask`.

The polygon layout cross-checks every frame against its masks: a frame is kept only when every class
it labels has exactly as many masks as label rows and each row matches a distinct mask of its class
with box IoU >= 0.5. A frame that fails is left out (no label file) and counted in the summary's
``left_out`` by reason: ``unusable-mask`` (a mask file is over ``_MAX_MASK_BYTES`` or cannot be opened
as a PNG of the frame's size and an allowed mode, ``trace_mask`` returned None for one of its masks —
including its part caps — or a polygon reproduces its mask with IoU below 0.85),
``box-without-outline`` (a label row has no mask of its class, or none matches it within the IoU
threshold) or ``missing-mask`` (a class's mask-file count differs from its label-row count). Frames
with no label rows and no masks are kept as empty files.

The summary also counts, over the kept frames only, the masks that lost at least one speck
(``parts_dropped``) and the masks with more than one kept part (``multi_part``). A manifest frame
wider or taller than ``_MAX_FRAME_DIMENSION`` is refused before any mask is opened.

Above ``_POOL_THRESHOLD_MASKS`` masks in total the per-frame polygon work runs in a
``ProcessPoolExecutor``; the per-frame worker is a module-level function returning plain data.
``cv2`` is imported inside the functions that decode video, never at module top.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.dataset_layouts import (
    SPLITS,
    _frame_size,
    _label_rows,
    _mask_paths,
    _object_class,
    _pixels,
    _split_frames,
    export_coco,
)
from cvf_core.domain.mask_polygons import mask_to_oriented_box, polygon_iou, trace_mask
from cvf_core.domain.training_images import ensure_train_val_split, materialize_training_images
from cvf_core.domain.training_prep import (
    class_id_remap,
    copy_version_labels,
    dataset_class_names,
    write_training_data_yaml,
)

LAYOUTS = ("yolo-boxes", "yolo-polygons", "yolo-obb", "coco-boxes", "classification-folders")

# Above this many masks in total, the per-frame polygon work runs in a process pool.
_POOL_THRESHOLD_MASKS = 500

# The largest frame dimension the yolo-polygons view decodes: a manifest frame wider or taller than
# this is refused before any mask is opened.
_MAX_FRAME_DIMENSION = 8192

# The largest mask file opened. An 8192x8192 8-bit mask stored without any compression is about
# 64 MiB, so no legitimate binary mask reaches this; Pillow reads unknown chunks whole into memory.
_MAX_MASK_BYTES = 80 * 1024 * 1024

# The box IoU a label row must reach against its mask for the frame to be kept.
_MIN_BOX_IOU = 0.5

# The polygon IoU every kept instance must reach against its mask.
_MIN_POLYGON_IOU = 0.85

# The classification-folders crop rules: fixed values, recorded with the run in ``ViewSummary.details``.
# A crop is a square centred on the label row's box, side ``round(max(w, h) * _CROP_SIDE_FACTOR)``; the area
# outside the frame is filled with ``_PAD_COLOR``; a crop is downscaled to at most ``_CROP_MAX_SIDE`` a side,
# never upscaled, and stored as a JPEG of ``_CROP_JPEG_QUALITY``.
_MIN_CROP_SIDE = 16
_CROP_SIDE_FACTOR = 1.2
_CROP_MAX_SIDE = 512
_CROP_JPEG_QUALITY = 95
_PAD_COLOR = 114

# The classification-folders budgets: above them the view is refused with a plain message.
_MAX_CLASSIFICATION_CLASSES = 100
_MAX_CLASSIFICATION_MASKS = 60_000
_MAX_CLASSIFICATION_OBJECTS = 1_500
# Label rows read from one frame; the rest are counted as left out (no object), so a tampered file cannot grow a frame without bound.
_MAX_ROWS_PER_FRAME = 1_500
# The largest crop side a plan may ask for, and how far outside the frame its corner may lie.
_MAX_PLAN_SIDE = 16_384
_MAX_PLAN_OFFSET = 1_000_000

# The per-object picture cap is ``min(_MAX_PICTURES_PER_OBJECT, max(_MIN_PICTURES_PER_OBJECT, _PICTURE_BUDGET // objects))``.
_MAX_PICTURES_PER_OBJECT = 300
_MIN_PICTURES_PER_OBJECT = 20
_PICTURE_BUDGET = 30_000

# The cutting budgets of ``materialize_view_images`` for the classification view: a free-space estimate of
# ``_CROP_ESTIMATE_BYTES`` a picture (x 1.5 plus 2 GiB), ``_MATERIALIZE_MAX_BYTES`` written and a deadline.
_CROP_ESTIMATE_BYTES = 60_000
_MATERIALIZE_MAX_BYTES = 4 * 1024 * 1024 * 1024
_MATERIALIZE_DEADLINE_SECONDS = 1800.0

_NEEDS = {
    "yolo-boxes": frozenset({"labels"}),
    "yolo-polygons": frozenset({"labels", "masks"}),
    "yolo-obb": frozenset({"labels", "masks"}),
    "coco-boxes": frozenset({"labels"}),
    "classification-folders": frozenset({"labels", "masks"}),
}


def layout_needs(layout: str) -> frozenset[str]:
    """The parts of a version folder a layout consumes: ``labels``, and ``masks`` for the polygons and oriented boxes."""
    try:
        return _NEEDS[layout]
    except KeyError:
        raise ValueError(f"Unknown layout: {layout!r}; expected one of {LAYOUTS}") from None


@dataclass(frozen=True)
class ViewSummary:
    """What :func:`build_view` wrote: file and instance counts, polygon IoU, the left-out frames and
    the mask part counts over the kept frames."""

    label_files: int
    instances: int
    mean_iou: float | None
    min_iou: float | None
    left_out: dict[str, int]
    parts_dropped: int = 0
    multi_part: int = 0
    # yolo-obb only: the mean fill of the rotated boxes and of the upright boxes around the same masks.
    mean_fill: float | None = None
    mean_upright_fill: float | None = None
    # classification-folders only: the crop report (the ``crop-summary`` fields); None for the other layouts.
    details: dict | None = None


def build_view(layout: str, version_dir: Path, data_dir: Path) -> ViewSummary:
    """Build the ``layout`` training view of a published version folder into ``data_dir``.

    ``yolo-boxes`` and ``coco-boxes`` delegate to the converters in ``dataset_layouts`` and
    ``training_prep``; ``yolo-polygons`` traces every kept mask to a polygon and cross-checks each
    frame against its masks (see the module docstring). Returns a :class:`ViewSummary`.
    """
    layout_needs(layout)  # validates the layout name
    version_dir = Path(version_dir)
    data_dir = Path(data_dir)
    if layout == "yolo-boxes":
        return _build_yolo_boxes(version_dir, data_dir)
    if layout == "yolo-polygons":
        return _build_mask_view(version_dir, data_dir, "polygon")
    if layout == "yolo-obb":
        return _build_mask_view(version_dir, data_dir, "obb")
    if layout == "classification-folders":
        return _build_classification_view(version_dir, data_dir)
    return _build_coco_boxes(version_dir, data_dir)


def _build_yolo_boxes(version_dir: Path, data_dir: Path) -> ViewSummary:
    written = copy_version_labels(version_dir, data_dir)
    write_training_data_yaml(data_dir, version_dir)
    instances = sum(len(_label_rows(version_dir, frame)) for frame in _version_frames(version_dir))
    return ViewSummary(label_files=written, instances=instances, mean_iou=None, min_iou=None, left_out={})


def _build_coco_boxes(version_dir: Path, data_dir: Path) -> ViewSummary:
    export_coco(version_dir, data_dir)
    instances = 0
    for split in SPLITS:
        payload = json.loads((data_dir / "annotations" / f"instances_{split}.json").read_text(encoding="utf-8"))
        instances += len(payload["annotations"])
    return ViewSummary(
        label_files=sum(len(frames) for frames in _split_frames(version_dir).values()),
        instances=instances,
        mean_iou=None,
        min_iou=None,
        left_out={},
    )


def _build_mask_view(version_dir: Path, data_dir: Path, shape: str) -> ViewSummary:
    layout = "yolo-polygons" if shape == "polygon" else "yolo-obb"
    width, height = _frame_size(version_dir)
    if width <= 0 or height <= 0:
        raise ValueError(f"The {layout} view needs the frame size, but manifest.json has no frame width and height.")
    if width > _MAX_FRAME_DIMENSION or height > _MAX_FRAME_DIMENSION:
        raise ValueError(
            f"The {layout} view refuses a frame larger than {_MAX_FRAME_DIMENSION} pixels per side, "
            f"but manifest.json says {width}x{height}."
        )
    remap = class_id_remap(version_dir)
    object_class = _object_class(version_dir)
    frames = _version_frames(version_dir)

    total_masks = sum(len(_mask_paths(version_dir, frame)) for frame in frames)
    if total_masks > _POOL_THRESHOLD_MASKS:
        args = [(version_dir, frame, width, height, remap, object_class, shape) for frame in frames]
        with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 8)) as pool:
            results = list(pool.map(_polygon_frame_worker, args))
    else:
        results = [_polygon_frame_worker((version_dir, frame, width, height, remap, object_class, shape)) for frame in frames]

    label_files = 0
    instances = 0
    ious: list[float] = []
    fills: list[float] = []
    upright_fills: list[float] = []
    left_out: dict[str, int] = {}
    parts_dropped = 0
    multi_part = 0
    (data_dir / "labels").mkdir(parents=True, exist_ok=True)
    for frame, kept, reason, lines, frame_ious, frame_parts_dropped, frame_multi_part, frame_fits in results:
        if kept:
            label_files += 1
            instances += len(lines)
            ious.extend(frame_ious)
            fills.extend(fit[0] for fit in frame_fits)
            upright_fills.extend(fit[1] for fit in frame_fits)
            parts_dropped += frame_parts_dropped
            multi_part += frame_multi_part
            target = data_dir / "labels" / f"{frame:06d}.txt"
            target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        else:
            left_out[reason] = left_out.get(reason, 0) + 1

    if label_files == 0:
        raise ValueError(f"No frame was kept in the {layout} view; left out: {left_out}.")
    kept_frames = {frame for frame, kept, *_ in results if kept}
    val_frames = _split_frames(version_dir)["val"]
    if val_frames and not kept_frames.intersection(val_frames):
        raise ValueError(f"Every validation frame was left out of the {layout} view; left out: {left_out}.")

    split_file = version_dir / "split.json"
    if split_file.is_file():
        (data_dir / "split.json").write_text(split_file.read_text(encoding="utf-8"), encoding="utf-8")
    write_training_data_yaml(data_dir, version_dir)

    return ViewSummary(
        label_files=label_files,
        instances=instances,
        mean_iou=(sum(ious) / len(ious)) if ious else None,
        min_iou=min(ious) if ious else None,
        left_out=left_out,
        parts_dropped=parts_dropped,
        multi_part=multi_part,
        mean_fill=(sum(fills) / len(fills)) if fills else None,
        mean_upright_fill=(sum(upright_fills) / len(upright_fills)) if upright_fills else None,
    )


def _load_mask(path: Path, width: int, height: int) -> np.ndarray | None:
    """Open one mask file, or None when it is not a usable mask of the frame's size.

    The only place a mask is opened: the file's size on disk is checked before it is opened, and the
    image size and mode before the full decode, so a file that is padded, declares an enormous size or
    is broken never allocates a huge array. None leaves the frame out with the reason
    ``unusable-mask``.
    """
    from PIL import Image

    try:
        if path.stat().st_size > _MAX_MASK_BYTES:
            return None
        with Image.open(path, formats=["PNG"]) as image:
            if image.size != (width, height) or image.mode not in {"1", "L", "P"}:
                return None
            return np.asarray(image)
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return None


def _polygon_frame_worker(args: tuple) -> tuple:
    """Build one frame's label rows from its masks; module-level so a process pool can run it.

    ``args`` is ``(version_dir, frame, width, height, remap, object_class, shape)`` where ``shape`` is
    ``polygon`` (one traced polygon per mask, checked against its mask by IoU) or ``obb`` (one rotated
    box per mask: nine numbers per row, no IoU check). Returns the plain data
    ``(frame, kept, reason, lines, ious, parts_dropped, multi_part, fits)``: ``lines`` are the label
    file's rows, ``ious`` the ``polygon_iou`` of every kept mask (polygon only) and ``fits`` the
    ``(fill, upright_fill)`` of every kept box (obb only). ``parts_dropped`` and ``multi_part`` count
    the masks behind those rows that lost at least one speck and that have more than one kept part.
    No mask ever crosses the process boundary.
    """
    version_dir, frame, width, height, remap, object_class, shape = args
    rows = _label_rows(version_dir, frame)
    mask_paths = _mask_paths(version_dir, frame)

    def left_out(reason: str) -> tuple:
        return (frame, False, reason, [], [], 0, 0, [])

    if not rows and not mask_paths:
        return (frame, True, None, [], [], 0, 0, [])

    # Trace every mask of the frame; an untraceable mask leaves the frame out.
    masks_by_class: dict[int, list[tuple[int, np.ndarray, object]]] = {}
    parts: dict[int, tuple[int, int]] = {}  # object id -> (parts_total, parts_kept)
    for object_id in sorted(mask_paths):
        raw_class = object_class.get(object_id)
        if raw_class is None:
            continue
        mask = _load_mask(mask_paths[object_id], width, height)
        if mask is None:
            return left_out("unusable-mask")
        if shape == "obb":
            outline = mask_to_oriented_box(mask, width, height)
        else:
            outline = trace_mask(mask, width, height)
        if outline is None:
            return left_out("unusable-mask")
        parts[object_id] = (outline.parts_total, outline.parts_kept)
        masks_by_class.setdefault(remap.get(raw_class, raw_class), []).append((object_id, mask, outline))

    rows_by_class: dict[int, list[tuple[float, float, float, float]]] = {}
    for raw_class, cx, cy, w, h in rows:
        rows_by_class.setdefault(remap.get(raw_class, raw_class), []).append((cx, cy, w, h))

    kept: list[tuple[int, int, object, np.ndarray]] = []
    for class_id in sorted(rows_by_class):
        class_rows = rows_by_class[class_id]
        class_masks = masks_by_class.get(class_id, [])
        if not class_masks:
            return left_out("box-without-outline")
        if len(class_masks) != len(class_rows):
            return left_out("missing-mask")
        matched = _greedy_match(class_rows, class_masks)
        if matched is None:
            return left_out("box-without-outline")
        kept.extend((object_id, class_id, outline, mask) for object_id, mask, outline in matched)

    kept.sort(key=lambda item: item[0])  # object_id order, like the version's own label files
    ious: list[float] = []
    fits: list[tuple[float, float]] = []
    lines = []
    for _, class_id, outline, mask in kept:
        if shape == "obb":
            points = outline.corners
            fits.append((outline.fill, outline.upright_fill))
        else:
            points = outline.polygon
            ious.append(polygon_iou(points, mask))
        lines.append(f"{class_id} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in points))
    if any(iou < _MIN_POLYGON_IOU for iou in ious):
        return left_out("unusable-mask")
    # Counted from the masks that became rows: a mask of a class the frame does not label adds nothing.
    row_parts = [parts[object_id] for object_id, *_ in kept]
    parts_dropped = sum(total > kept_count for total, kept_count in row_parts)
    multi_part = sum(kept_count >= 2 for _, kept_count in row_parts)
    return (frame, True, None, lines, ious, parts_dropped, multi_part, fits)


def _greedy_match(
    class_rows: list[tuple[float, float, float, float]],
    class_masks: list[tuple[int, np.ndarray, object]],
) -> list[tuple[int, np.ndarray, object]] | None:
    """Match each label row to a distinct mask by box IoU, greedily (highest IoU first).

    Returns the matched ``(object_id, mask, outline)`` per row in object_id order, or ``None`` when a
    row cannot reach the IoU threshold against any unmatched mask.
    """
    boxes = [_mask_box(mask) for _object_id, mask, _outline in class_masks]
    candidates = sorted(
        ((_box_iou(row, box), row_index, mask_index)
         for row_index, row in enumerate(class_rows)
         for mask_index, box in enumerate(boxes)),
        key=lambda item: item[0],
        reverse=True,
    )
    matched: set[int] = set()  # mask indices
    used_rows: set[int] = set()
    for iou, row_index, mask_index in candidates:
        if iou < _MIN_BOX_IOU:
            break
        if mask_index in matched or row_index in used_rows:
            continue
        matched.add(mask_index)
        used_rows.add(row_index)
    if len(matched) != len(class_rows):
        return None
    order = sorted(matched, key=lambda mask_index: class_masks[mask_index][0])
    return [class_masks[mask_index] for mask_index in order]


def _mask_box(mask: np.ndarray) -> tuple[float, float, float, float]:
    """The mask's bounding box as normalised ``(cx, cy, w, h)`` (pixel-centre convention)."""
    height, width = mask.shape[:2]
    ys, xs = np.where(mask > 0)
    cx = (float(xs.min()) + float(xs.max()) + 1) / 2 / width
    cy = (float(ys.min()) + float(ys.max()) + 1) / 2 / height
    w = (float(xs.max()) - float(xs.min()) + 1) / width
    h = (float(ys.max()) - float(ys.min()) + 1) / height
    return cx, cy, w, h


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two normalised ``(cx, cy, w, h)`` boxes."""
    ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2
    ax2, ay2 = a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2
    bx2, by2 = b[0] + b[2] / 2, b[1] + b[3] / 2
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _version_frames(version_dir: Path) -> list[int]:
    """The frames the version publishes label files for, in order."""
    return sorted(int(path.stem) for path in (version_dir / "labels").glob("*.txt"))


def materialize_view_images(
    layout: str,
    data_dir: Path,
    source_video_path: Path,
    progress: Callable[[int, int], Any] | None = None,
    *,
    max_bytes: int = _MATERIALIZE_MAX_BYTES,
    deadline_seconds: float = _MATERIALIZE_DEADLINE_SECONDS,
    check_cancel: Callable[[], Any] | None = None,
) -> int:
    """Cut the view's images out of the source video into ``data_dir``; returns how many were written.

    The YOLO layouts rebuild the flat images from the labels and then arrange the published train/val
    split; ``coco-boxes`` cuts exactly the frames its ``annotations/instances_{split}.json`` list, in
    one pass over the video; ``classification-folders`` cuts the square crops its ``crops.json`` plans,
    in one pass over the video, stopping past ``max_bytes`` or ``deadline_seconds`` and calling
    ``check_cancel`` per frame.
    """
    layout_needs(layout)  # validates the layout name
    data_dir = Path(data_dir)
    if layout == "classification-folders":
        return _materialize_classification_images(
            data_dir, source_video_path, progress,
            max_bytes=max_bytes, deadline_seconds=deadline_seconds, check_cancel=check_cancel,
        )
    if layout == "coco-boxes":
        return _materialize_coco_images(data_dir, source_video_path, progress)
    written, _ = materialize_training_images(data_dir, source_video_path, progress)
    ensure_train_val_split(data_dir, data_dir / "data.yaml")
    return written


def _materialize_coco_images(data_dir: Path, source_video_path: Path, progress: Callable[[int, int], Any] | None) -> int:
    """Cut the frames the COCO annotation files list, in one pass over the video."""
    import cv2

    capture = cv2.VideoCapture(str(source_video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open local source video: {source_video_path}")

    targets: dict[int, list[Path]] = {}
    for split in SPLITS:
        payload = json.loads((data_dir / "annotations" / f"instances_{split}.json").read_text(encoding="utf-8"))
        for image in payload["images"]:
            targets.setdefault(int(image["id"]), []).append(data_dir / image["file_name"])

    remaining = set(targets)
    written = 0
    frames_done = 0
    frame_index = 0
    try:
        while remaining:
            ok, frame = capture.read()
            if not ok:
                break
            paths = targets.get(frame_index)
            if paths:
                for path in paths:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(path), frame):
                        raise RuntimeError(f"Could not write training image: {path}")
                    written += 1
                remaining.remove(frame_index)
                frames_done += 1
                if progress is not None:
                    progress(frames_done, len(targets))
            frame_index += 1
    finally:
        capture.release()

    if remaining:
        missing = ", ".join(str(index) for index in sorted(remaining)[:5])
        raise RuntimeError(
            "The local source video does not contain all annotated frames "
            f"required by the dataset (missing frame indices: {missing})"
        )
    return written


def _build_classification_view(version_dir: Path, data_dir: Path) -> ViewSummary:
    """Build the ``classification-folders`` view: a crop plan split by tracked object.

    Per frame and class the label rows are matched to the masks of their class (the object identity),
    the boxes that are too small or degenerate are skipped, each object's pictures are thinned to the
    per-object cap, and the objects are split into training and validation per class before any picture
    is cut. Writes ``crops.json``, ``split.json`` and ``classes.json``; the pictures are cut by
    :func:`materialize_view_images`.
    """
    width, height = _frame_size(version_dir)
    remap = class_id_remap(version_dir)
    object_class = _object_class(version_dir)
    frames = _version_frames(version_dir)

    if len(remap) > _MAX_CLASSIFICATION_CLASSES:
        raise ValueError("Classification supports at most 100 classes.")
    total_masks = sum(len(_mask_paths(version_dir, frame)) for frame in frames)
    if total_masks > _MAX_CLASSIFICATION_MASKS or len(object_class) > _MAX_CLASSIFICATION_OBJECTS:
        raise ValueError("This version has too many objects to cut pictures of. Publish a shorter version.")

    args = [(version_dir, frame, width, height, remap, object_class) for frame in frames]
    if total_masks > _POOL_THRESHOLD_MASKS:
        with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 8)) as pool:
            results = list(pool.map(_classification_frame_worker, args))
    else:
        results = [_classification_frame_worker(arg) for arg in args]

    skipped = {"tooSmall": 0, "degenerate": 0, "noObject": 0}
    pictures_by_object: dict[int, list[tuple[int, int, float, float, float, float]]] = {}
    for frame, frame_pictures, frame_skipped in results:
        for key in skipped:
            skipped[key] += frame_skipped.get(key, 0)
        for object_id, class_id, x1, y1, x2, y2 in frame_pictures:
            pictures_by_object.setdefault(object_id, []).append((frame, class_id, x1, y1, x2, y2))

    # The per-object cap, then each object's pictures thinned evenly over its kept frames.
    total_objects = len(pictures_by_object)
    cap = (
        min(_MAX_PICTURES_PER_OBJECT, max(_MIN_PICTURES_PER_OBJECT, _PICTURE_BUDGET // total_objects))
        if total_objects
        else _MAX_PICTURES_PER_OBJECT
    )
    thinned = 0
    kept_by_object: dict[int, list[tuple[int, int, float, float, float, float]]] = {}
    for object_id in sorted(pictures_by_object):
        entries = sorted(pictures_by_object[object_id], key=lambda item: item[0])
        kept_frames = set(_thin_frames([entry[0] for entry in entries], cap))
        thinned += len(entries) - len(kept_frames)
        kept_by_object[object_id] = [entry for entry in entries if entry[0] in kept_frames]

    # The objects and pictures per class, and the object-level split.
    objects_by_class: dict[int, list[int]] = {}
    picture_counts: dict[int, int] = {}
    for object_id in sorted(kept_by_object):
        entries = kept_by_object[object_id]
        objects_by_class.setdefault(entries[0][1], []).append(object_id)
        picture_counts[object_id] = len(entries)

    if len(objects_by_class) < 2:
        raise ValueError("Classification needs at least two classes with pictures.")

    seed, val_share = _split_seed_and_share(version_dir)
    split_of: dict[int, str] = {}
    train_ids: list[int] = []
    val_ids: list[int] = []
    for class_id in sorted(objects_by_class):
        train, val = _split_class_objects(class_id, objects_by_class[class_id], picture_counts, seed, val_share)
        train_ids.extend(train)
        val_ids.extend(val)
        for object_id in train:
            split_of[object_id] = "train"
        for object_id in val:
            split_of[object_id] = "val"

    if not val_ids:
        raise ValueError("Every class has only one labelled object, so nothing is left to check the model on. Label more objects of each class.")

    classes_without_validation = sorted(
        class_id for class_id, ids in objects_by_class.items()
        if all(split_of[object_id] != "val" for object_id in ids)
    )

    # The crop plan: one entry per picture, in frame then object order.
    crops: list[dict[str, Any]] = []
    for object_id in sorted(kept_by_object):
        split = split_of[object_id]
        for frame, class_id, x1, y1, x2, y2 in kept_by_object[object_id]:
            side = round(max(x2 - x1, y2 - y1) * _CROP_SIDE_FACTOR)
            crops.append({
                "split": split,
                "classId": class_id,
                "objectId": object_id,
                "frame": frame,
                "box": [round((x1 + x2) / 2 - side / 2), round((y1 + y2) / 2 - side / 2), side],
            })
    crops.sort(key=lambda entry: (entry["frame"], entry["objectId"]))

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "crops.json").write_text(json.dumps(crops) + "\n", encoding="utf-8")
    (data_dir / "split.json").write_text(
        json.dumps({"by": "object", "seed": seed, "valShare": val_share, "train": sorted(train_ids), "val": sorted(val_ids)}) + "\n",
        encoding="utf-8",
    )
    names = dataset_class_names(version_dir)
    (data_dir / "classes.json").write_text(json.dumps([safe_class_label(names[raw]) for raw in sorted(names)]) + "\n", encoding="utf-8")

    per_class: list[dict[str, int]] = []
    for class_id in sorted(objects_by_class):
        ids = objects_by_class[class_id]
        per_class.append({
            "classId": class_id,
            "trainPictures": sum(picture_counts[oid] for oid in ids if split_of[oid] == "train"),
            "valPictures": sum(picture_counts[oid] for oid in ids if split_of[oid] == "val"),
            "trainObjects": sum(1 for oid in ids if split_of[oid] == "train"),
            "valObjects": sum(1 for oid in ids if split_of[oid] == "val"),
        })

    details = {
        "padding": round((_CROP_SIDE_FACTOR - 1) / 2, 4),
        "shape": "square",
        "minSide": _MIN_CROP_SIDE,
        "maxPerObject": cap,
        "splitBy": "object",
        "perClass": per_class,
        "skipped": skipped,
        "thinned": thinned,
        "classesWithoutValidation": classes_without_validation,
    }
    return ViewSummary(
        label_files=len(crops),
        instances=len(crops),
        mean_iou=None,
        min_iou=None,
        left_out=skipped,
        details=details,
    )


def _classification_frame_worker(args: tuple) -> tuple:
    """Build one frame's classification pictures; module-level so a process pool can run it.

    ``args`` is ``(version_dir, frame, width, height, remap, object_class)``. Returns the plain data
    ``(frame, pictures, skipped)``: ``pictures`` is a list of ``(object_id, class_id, x1, y1, x2, y2)``
    for the label rows that matched a mask of their class and passed the size rules, and ``skipped``
    counts the rows left out as ``tooSmall``, ``degenerate`` and ``noObject``. No mask crosses the
    process boundary.
    """
    version_dir, frame, width, height, remap, object_class = args
    all_rows = _label_rows(version_dir, frame)
    rows = all_rows[:_MAX_ROWS_PER_FRAME]
    mask_paths = _mask_paths(version_dir, frame)

    skipped = {"tooSmall": 0, "degenerate": 0, "noObject": len(all_rows) - len(rows)}
    pictures: list[tuple[int, int, float, float, float, float]] = []

    rows_by_class: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for raw_class, cx, cy, w, h in rows:
        rows_by_class.setdefault(remap.get(raw_class, raw_class), []).append((raw_class, cx, cy, w, h))

    masks_by_class: dict[int, list[tuple[int, float, float, float, float]]] = {}
    for object_id in sorted(mask_paths):
        raw_class = object_class.get(object_id)
        if raw_class is None:
            continue
        mask = _load_mask(mask_paths[object_id], width, height)
        if mask is None:
            continue
        bbox = _mask_bbox(mask)
        if bbox is None:
            continue
        masks_by_class.setdefault(remap.get(raw_class, raw_class), []).append((object_id, *bbox))

    for class_id in sorted(rows_by_class):
        class_rows = rows_by_class[class_id]
        class_masks = masks_by_class.get(class_id, [])
        matched = _match_class_rows(class_rows, class_masks, width, height)
        skipped["noObject"] += len(class_rows) - len(matched)
        for row_index, object_id in matched:
            raw_class, cx, cy, w, h = class_rows[row_index]
            _cid, x1, y1, w_px, h_px, _area = _pixels((raw_class, cx, cy, w, h), width, height)
            if w_px <= 0 or h_px <= 0:
                skipped["degenerate"] += 1
            elif min(w_px, h_px) < _MIN_CROP_SIDE:
                skipped["tooSmall"] += 1
            else:
                pictures.append((object_id, class_id, x1, y1, x1 + w_px, y1 + h_px))
    return (frame, pictures, skipped)


def _mask_bbox(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """The mask's bounding box as ``(x1, y1, x2, y2)`` in pixels (x2, y2 exclusive), or None if empty."""
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)


def _pixel_box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two pixel boxes ``(x1, y1, x2, y2)``."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _match_class_rows(
    class_rows: list[tuple[int, float, float, float, float]],
    class_masks: list[tuple[int, float, float, float, float]],
    width: int,
    height: int,
) -> list[tuple[int, int]]:
    """Match each label row to a distinct mask of its class by box IoU, greedily (highest first).

    Any overlap above zero counts; a class with exactly one row and one mask on the frame matches
    whatever their overlap (a box the user moved far). Returns the matched ``(row_index, object_id)``
    pairs in row order; a row left without a mask is simply not returned (counted as ``no-object``).
    """
    if not class_rows:
        return []
    if len(class_rows) == 1 and len(class_masks) == 1:
        return [(0, class_masks[0][0])]
    if not class_masks:
        return []
    row_boxes: list[tuple[float, float, float, float]] = []
    for raw_class, cx, cy, w, h in class_rows:
        _cid, x1, y1, w_px, h_px, _area = _pixels((raw_class, cx, cy, w, h), width, height)
        row_boxes.append((x1, y1, x1 + w_px, y1 + h_px))
    candidates: list[tuple[float, int, int]] = []
    for row_index, row_box in enumerate(row_boxes):
        for mask_index, (_object_id, mx1, my1, mx2, my2) in enumerate(class_masks):
            iou = _pixel_box_iou(row_box, (mx1, my1, mx2, my2))
            if iou > 0:
                candidates.append((iou, row_index, mask_index))
    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_rows: set[int] = set()
    matched_masks: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _iou, row_index, mask_index in candidates:
        if row_index in matched_rows or mask_index in matched_masks:
            continue
        matched_rows.add(row_index)
        matched_masks.add(mask_index)
        pairs.append((row_index, class_masks[mask_index][0]))
    pairs.sort(key=lambda item: item[0])
    return pairs


def _thin_frames(frames: list[int], cap: int) -> list[int]:
    """Keep at most ``cap`` of the sorted frame indexes, evenly spaced (deterministic)."""
    count = len(frames)
    if count <= cap:
        return list(frames)
    return [frames[round(index * (count - 1) / (cap - 1))] for index in range(cap)]


def _split_seed_and_share(version_dir: Path) -> tuple[int, float]:
    """The split seed and validation share from the version's ``split.json``, validated (0.2 when invalid)."""
    seed = 0
    val_share = 0.2
    path = version_dir / "split.json"
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, dict):
            seed_value = payload.get("seed")
            if isinstance(seed_value, int) and not isinstance(seed_value, bool):
                seed = seed_value
            share_value = payload.get("valShare")
            if (
                isinstance(share_value, (int, float))
                and not isinstance(share_value, bool)
                and math.isfinite(share_value)
                and 0 < share_value < 1
            ):
                val_share = float(share_value)
    return seed, val_share


def _split_class_objects(
    class_id: int,
    object_ids: list[int],
    picture_counts: dict[int, int],
    seed: int,
    val_share: float,
) -> tuple[list[int], list[int]]:
    """Split one class's objects into training and validation, by the seeded shuffle.

    The objects are sorted by id, shuffled with ``random.Random(f"{seed}:{class_id}")`` and moved to
    validation one at a time until validation holds at least ``val_share`` of the class's pictures,
    always leaving at least one object in training. Returns ``(train, val)``, each sorted by object id.
    """
    shuffled = sorted(object_ids)
    random.Random(f"{seed}:{class_id}").shuffle(shuffled)
    total = sum(picture_counts[object_id] for object_id in object_ids)
    target = val_share * total
    max_val = max(0, len(object_ids) - 1)
    val: list[int] = []
    val_pictures = 0
    for object_id in shuffled:
        if len(val) < max_val and val_pictures < target:
            val.append(object_id)
            val_pictures += picture_counts[object_id]
        else:
            break
    val_set = set(val)
    train = [object_id for object_id in sorted(object_ids) if object_id not in val_set]
    return train, sorted(val)


def _cut_crop(frame: np.ndarray, box: list[int]) -> np.ndarray:
    """The square crop ``box = [x, y, side]`` of a BGR frame, grey outside the frame, at most 512 a side."""
    import cv2

    x, y, side = box
    frame_height, frame_width = frame.shape[:2]
    # Only the output-sized canvas is allocated; the part of the frame the square covers is scaled into it.
    out = min(side, _CROP_MAX_SIDE)
    scale = out / side
    canvas = np.full((out, out, 3), _PAD_COLOR, dtype=np.uint8)
    sx1 = max(0, x)
    sy1 = max(0, y)
    sx2 = min(frame_width, x + side)
    sy2 = min(frame_height, y + side)
    if sx2 > sx1 and sy2 > sy1:
        dx1, dy1 = round((sx1 - x) * scale), round((sy1 - y) * scale)
        dx2, dy2 = min(out, round((sx2 - x) * scale)), min(out, round((sy2 - y) * scale))
        region = frame[sy1:sy2, sx1:sx2]
        if scale < 1 and dx2 > dx1 and dy2 > dy1:
            region = cv2.resize(region, (dx2 - dx1, dy2 - dy1), interpolation=cv2.INTER_AREA)
        if region.shape[0] == dy2 - dy1 and region.shape[1] == dx2 - dx1:
            canvas[dy1:dy2, dx1:dx2] = region
    return canvas


def _read_crop_plan(data_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """``crops.json`` and ``classes.json`` read as untrusted: a plan that does not fit raises ``ValueError``.

    Each entry needs a split of ``train`` or ``val``, whole-number ``frame``, ``classId`` (within the
    classes) and ``objectId``, and a ``box`` of ``[x, y, side]`` whole numbers with a side from 1 to 16384.
    """
    try:
        crops = json.loads((data_dir / "crops.json").read_text(encoding="utf-8"))
        classes = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("The crop plan could not be read.") from exc
    if not isinstance(classes, list) or not 1 <= len(classes) <= _MAX_CLASSIFICATION_CLASSES:
        raise ValueError("The crop plan has an invalid class list.")
    if not isinstance(crops, list):
        raise ValueError("The crop plan is not a list.")

    def whole(value: Any, low: int, high: int) -> bool:
        return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high

    for entry in crops:
        box = entry.get("box") if isinstance(entry, dict) else None
        if (
            not isinstance(box, list) or len(box) != 3
            or entry.get("split") not in ("train", "val")
            or not whole(entry.get("frame"), 0, 2 ** 31 - 1)
            or not whole(entry.get("objectId"), 0, 2 ** 31 - 1)
            or not whole(entry.get("classId"), 0, len(classes) - 1)
            or not whole(box[0], -_MAX_PLAN_OFFSET, _MAX_PLAN_OFFSET)
            or not whole(box[1], -_MAX_PLAN_OFFSET, _MAX_PLAN_OFFSET)
            or not whole(box[2], 1, _MAX_PLAN_SIDE)
        ):
            raise ValueError("The crop plan has an invalid entry.")
    return crops, classes


def _materialize_classification_images(
    data_dir: Path,
    source_video_path: Path,
    progress: Callable[[int, int], Any] | None,
    *,
    max_bytes: int,
    deadline_seconds: float,
    check_cancel: Callable[[], Any] | None,
) -> int:
    """Cut the square crops the ``crops.json`` plan lists, in one pass over the video.

    Creates every ``train/{class:03d}`` and ``val/{class:03d}`` folder (empty ones included), checks
    the free disk space first, and stops with ``RuntimeError`` past ``max_bytes`` or ``deadline_seconds``.
    """
    import cv2

    crops, classes = _read_crop_plan(data_dir)

    for class_id in range(len(classes)):
        (data_dir / "train" / f"{class_id:03d}").mkdir(parents=True, exist_ok=True)
        (data_dir / "val" / f"{class_id:03d}").mkdir(parents=True, exist_ok=True)

    estimate = len(crops) * _CROP_ESTIMATE_BYTES
    if shutil.disk_usage(data_dir).free < estimate * 1.5 + 2 * 1024 * 1024 * 1024:
        raise RuntimeError("The view needs more free disk space to cut its pictures than is available.")

    by_frame: dict[int, list[dict[str, Any]]] = {}
    for entry in crops:
        by_frame.setdefault(int(entry["frame"]), []).append(entry)

    capture = cv2.VideoCapture(str(source_video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open local source video: {source_video_path}")

    remaining = set(by_frame)
    written = 0
    written_bytes = 0
    frames_done = 0
    frame_index = 0
    started = time.monotonic()
    try:
        while remaining:
            if check_cancel is not None:
                check_cancel()
            if time.monotonic() - started > deadline_seconds:
                raise RuntimeError("The view took longer than its deadline to cut the pictures.")
            ok, frame = capture.read()
            if not ok:
                break
            entries = by_frame.get(frame_index)
            if entries:
                for entry in entries:
                    path = (
                        data_dir / entry["split"] / f"{int(entry['classId']):03d}"
                        / f"{int(entry['frame']):06d}_obj{int(entry['objectId'])}.jpg"
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    image = _cut_crop(frame, entry["box"])
                    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, _CROP_JPEG_QUALITY]):
                        raise RuntimeError(f"Could not write training image: {path}")
                    written += 1
                    written_bytes += path.stat().st_size
                    if written_bytes > max_bytes:
                        raise RuntimeError(f"The view wrote more than the allowed {max_bytes} bytes.")
                remaining.remove(frame_index)
                frames_done += 1
                if progress is not None:
                    progress(frames_done, len(by_frame))
            frame_index += 1
    finally:
        capture.release()

    if remaining:
        missing = ", ".join(str(index) for index in sorted(remaining)[:5])
        raise RuntimeError(
            "The local source video does not contain all annotated frames "
            f"required by the dataset (missing frame indices: {missing})"
        )
    return written


__all__ = ["LAYOUTS", "ViewSummary", "layout_needs", "build_view", "materialize_view_images"]

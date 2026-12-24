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
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from cvf_core.domain.dataset_layouts import (
    SPLITS,
    _frame_size,
    _label_rows,
    _mask_paths,
    _object_class,
    _split_frames,
    export_coco,
)
from cvf_core.domain.mask_polygons import mask_to_oriented_box, polygon_iou, trace_mask
from cvf_core.domain.training_images import ensure_train_val_split, materialize_training_images
from cvf_core.domain.training_prep import class_id_remap, copy_version_labels, write_training_data_yaml

LAYOUTS = ("yolo-boxes", "yolo-polygons", "yolo-obb", "coco-boxes")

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

_NEEDS = {
    "yolo-boxes": frozenset({"labels"}),
    "yolo-polygons": frozenset({"labels", "masks"}),
    "yolo-obb": frozenset({"labels", "masks"}),
    "coco-boxes": frozenset({"labels"}),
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


def materialize_view_images(layout: str, data_dir: Path, source_video_path: Path, progress: Callable[[int, int], Any] | None = None) -> int:
    """Cut the view's images out of the source video into ``data_dir``; returns how many were written.

    The YOLO layouts rebuild the flat images from the labels and then arrange the published train/val
    split; ``coco-boxes`` cuts exactly the frames its ``annotations/instances_{split}.json`` list, in
    one pass over the video.
    """
    layout_needs(layout)  # validates the layout name
    data_dir = Path(data_dir)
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


__all__ = ["LAYOUTS", "ViewSummary", "layout_needs", "build_view", "materialize_view_images"]

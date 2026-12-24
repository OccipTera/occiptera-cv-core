"""Mask to polygon: the segmentation training layout turns a binary full-frame mask into one
normalised polygon, and ``polygon_iou`` measures how well that polygon reproduces the mask.

The mask is a 2-D array (bool or 0/255 uint8) of shape ``(height, width)``; the polygon points are
normalised x/y in 0..1 (x divided by width, y by height), rounded to 6 decimals. Interior holes are
ignored (the polygon follows the outer boundary): that is intended for the segmentation layout.
``cv2`` is imported inside the functions, never at module top.

:func:`mask_to_polygon` traces every part that passes the area filter. :func:`trace_mask` traces the
same polygon but also reports how many parts the mask had in total and how many were kept, and refuses
two kinds of mask. One with more than ``_MAX_TOTAL_PARTS`` parts of any size is refused before any
contour is built (every contour costs memory, so a mask of dots would cost gigabytes). One with more
than ``_MAX_KEPT_PARTS`` kept parts is refused before joining: joining many parts costs steeply more
than joining a few, so a mask that would take too long is refused instead of traced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Parts whose area is below this many pixels are dropped, whatever the largest part's area is.
_MIN_PART_AREA_PX = 16.0
# Parts below this fraction of the largest part's area are dropped.
_MIN_PART_AREA_FRACTION = 0.005
# Simplification epsilon floor and fraction of the part's perimeter.
_EPSILON_FLOOR = 1.0
_EPSILON_FRACTION = 0.002
# More kept parts than this and the join cost grows too steeply: trace_mask refuses the mask.
_MAX_KEPT_PARTS = 64
# More parts than this, of any size, and tracing the contours costs too much memory: refused first.
_MAX_TOTAL_PARTS = 4096


def _has_too_many_parts(binary: np.ndarray) -> bool:
    """Whether the 0/255 uint8 mask has more than ``_MAX_TOTAL_PARTS`` 8-connected parts.

    Cheap next to a contour trace (one label array, whatever the part count), so it runs first.
    """
    import cv2

    count, _ = cv2.connectedComponents(binary, connectivity=8)
    return count - 1 > _MAX_TOTAL_PARTS  # label 0 is the background


def _kept_parts(binary: np.ndarray) -> tuple[list[np.ndarray], int]:
    """The contours whose area passes the minimum-area filter, and the total number of contours found.

    ``binary`` is the mask as 0/255 uint8. Parts below ``max(_MIN_PART_AREA_PX,
    _MIN_PART_AREA_FRACTION * largest)`` are dropped.
    """
    import cv2

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], 0
    areas = [cv2.contourArea(contour) for contour in contours]
    minimum_area = max(_MIN_PART_AREA_PX, _MIN_PART_AREA_FRACTION * max(areas))
    kept = [contour for contour, area in zip(contours, areas) if area >= minimum_area]
    return kept, len(contours)


def _join_parts(kept: list[np.ndarray]) -> list[tuple[float, float]]:
    """Simplify each part and join them into one closed walk in pixel coordinates.

    The largest part starts the walk; the rest follow in area order. The parts are joined by a minimum
    spanning tree of shortest bridges: from the largest part to the nearest next part over a zero-width
    bridge, continuing around that part, repeating. Every bridge is walked both ways (out to the child
    part, round it, back over the same segment), so its chord cancels exactly under fillPoly and the
    shortest ones leave the fewest edge pixels.
    """
    import cv2

    kept.sort(key=cv2.contourArea, reverse=True)
    parts = []
    for contour in kept:
        epsilon = max(_EPSILON_FLOOR, _EPSILON_FRACTION * cv2.arcLength(contour, True))
        parts.append(cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(float))
    return _walk_tree(parts)


def mask_to_polygon(mask: np.ndarray, width: int, height: int) -> list[tuple[float, float]] | None:
    """One normalised polygon for a binary full-frame mask, or None when there is nothing to trace.

    Binarises the mask, traces the outer boundary of every part (interior holes are ignored), drops
    parts whose area is below ``max(16 px, 0.5 % of the largest part's area)``, simplifies each kept
    part, and joins several parts into ONE polygon at their nearest points (see :func:`trace_mask` for
    the part counts and the cap). Fewer than 3 points in the end, or no part, gives None.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    kept, _ = _kept_parts(binary)
    if not kept:
        return None

    points = _join_parts(kept)

    if len(points) < 3:
        return None
    return [(round(x / width, 6), round(y / height, 6)) for x, y in points]


@dataclass(frozen=True)
class MaskTrace:
    """What :func:`trace_mask` found: the polygon plus the mask's part counts."""

    polygon: list[tuple[float, float]]
    parts_total: int
    parts_kept: int


def trace_mask(mask: np.ndarray, width: int, height: int) -> MaskTrace | None:
    """Like :func:`mask_to_polygon`, but also reports the part counts, and refuses over-large masks.

    ``polygon`` is identical to :func:`mask_to_polygon`'s for the same mask. Returns None when there
    is no kept part, when the polygon has fewer than 3 points, when the mask has MORE THAN
    ``_MAX_TOTAL_PARTS`` parts in total (checked before the contour trace), or when MORE THAN
    ``_MAX_KEPT_PARTS`` parts are kept (checked before any simplifying or joining).
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if _has_too_many_parts(binary):
        return None
    kept, total = _kept_parts(binary)
    if not kept or len(kept) > _MAX_KEPT_PARTS:
        return None

    points = _join_parts(kept)

    if len(points) < 3:
        return None
    return MaskTrace(
        polygon=[(round(x / width, 6), round(y / height, 6)) for x, y in points],
        parts_total=total,
        parts_kept=len(kept),
    )


def polygon_iou(polygon: list[tuple[float, float]], mask: np.ndarray) -> float:
    """Intersection over union of a normalised polygon rasterised at the mask's size against the mask.

    The polygon's points are normalised x/y in 0..1; they are rasterised with ``cv2.fillPoly`` into an
    array of the mask's shape and compared with the mask (bool or 0/255). 0.0 when both are empty.
    """
    import cv2

    height, width = mask.shape
    filled = np.zeros((height, width), np.uint8)
    if polygon:
        points = np.array(polygon, dtype=float)
        pixels = np.column_stack([points[:, 0] * width, points[:, 1] * height])
        # Round, not truncate: the normalised points are rounded to 6 decimals, so truncating the
        # denormalised product can shift a coordinate by a pixel (591 -> 590) and erode small masks.
        cv2.fillPoly(filled, [np.round(pixels).astype(np.int32).reshape(-1, 1, 2)], 255)

    mask_on = np.asarray(mask) > 0
    filled_on = filled > 0
    union = int(np.count_nonzero(mask_on | filled_on))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(mask_on & filled_on)) / union


def _walk_tree(parts: list[np.ndarray]) -> list[tuple[float, float]]:
    """One closed walk over all parts: the first part's loop with each child part's loop spliced in."""
    children: dict[int, list[tuple[int, int, int]]] = {index: [] for index in range(len(parts))}
    joined = [0]
    pending = list(range(1, len(parts)))
    while pending:
        best = None
        for i in joined:
            for j in pending:
                delta = parts[i][:, None, :] - parts[j][None, :, :]
                flat = int(np.argmin((delta * delta).sum(-1)))
                a, b = np.unravel_index(flat, (len(parts[i]), len(parts[j])))
                distance = float(((parts[i][a] - parts[j][b]) ** 2).sum())
                if best is None or distance < best[0]:
                    best = (distance, i, j, int(a), int(b))
        _, i, j, a, b = best
        children[i].append((a, j, b))  # exit vertex on i, child part, entry vertex on the child
        joined.append(j)
        pending.remove(j)

    def walk(index: int, entry: int) -> list[tuple[float, float]]:
        part = parts[index]
        by_vertex: dict[int, list[tuple[int, int]]] = {}
        for exit_vertex, child, child_entry in children[index]:
            by_vertex.setdefault(exit_vertex, []).append((child, child_entry))
        out: list[tuple[float, float]] = []
        for step in range(len(part)):
            vertex = (entry + step) % len(part)
            point = (float(part[vertex][0]), float(part[vertex][1]))
            out.append(point)
            for child, child_entry in by_vertex.get(vertex, []):
                out.extend(walk(child, child_entry))
                out.append(point)
        out.append((float(part[entry][0]), float(part[entry][1])))
        return out

    return walk(0, 0)

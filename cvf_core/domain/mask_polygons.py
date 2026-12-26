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

:func:`mask_to_oriented_box` fits the smallest rotated box inside the frame around the same kept parts
(the oriented-box training layout).

:func:`mask_to_parts` keeps the same kept parts but does NOT join them: one list of pixel coordinates
per part (the COCO segmentation layout writes one ``segmentation`` list per part), and
:func:`parts_iou` measures how well those parts reproduce the mask, like :func:`polygon_iou` measures
the joined one.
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
# The connected-component count ``mask_to_parts`` accepts: above it the mask is a field of dots and is
# refused before any contour is built. Higher than ``_MAX_TOTAL_PARTS`` because the parts are never
# joined here, only simplified one by one.
_MAX_RAW_CONTOURS = 5000


def _has_too_many_parts(binary: np.ndarray, limit: int = _MAX_TOTAL_PARTS) -> bool:
    """Whether the 0/255 uint8 mask has more than ``limit`` 8-connected parts (``_MAX_TOTAL_PARTS`` by default).

    Cheap next to a contour trace (one label array, whatever the part count), so it runs first.
    """
    import cv2

    count, _ = cv2.connectedComponents(binary, connectivity=8)
    return count - 1 > limit  # label 0 is the background


def _split_parts(binary: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The contours that pass the minimum-area filter and those that do not.

    ``binary`` is the mask as 0/255 uint8. Parts below ``max(_MIN_PART_AREA_PX,
    _MIN_PART_AREA_FRACTION * largest)`` are dropped.
    """
    import cv2

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [], []
    areas = [cv2.contourArea(contour) for contour in contours]
    minimum_area = max(_MIN_PART_AREA_PX, _MIN_PART_AREA_FRACTION * max(areas))
    kept = [contour for contour, area in zip(contours, areas) if area >= minimum_area]
    dropped = [contour for contour, area in zip(contours, areas) if area < minimum_area]
    return kept, dropped


def _kept_parts(binary: np.ndarray) -> tuple[list[np.ndarray], int]:
    """The contours whose area passes the minimum-area filter, and the total number of contours found."""
    kept, dropped = _split_parts(binary)
    return kept, len(kept) + len(dropped)


def _simplified_parts(kept: list[np.ndarray]) -> list[np.ndarray]:
    """Each part simplified to its polygon vertices, largest area first, as float pixel coordinates.

    ``kept`` is sorted in place. The epsilon is the same floor and perimeter fraction the join uses, so
    :func:`mask_to_parts` gives exactly the vertices :func:`mask_to_polygon` joins.
    """
    import cv2

    kept.sort(key=cv2.contourArea, reverse=True)
    return [
        cv2.approxPolyDP(contour, max(_EPSILON_FLOOR, _EPSILON_FRACTION * cv2.arcLength(contour, True)), True).reshape(-1, 2).astype(float)
        for contour in kept
    ]


def _join_parts(kept: list[np.ndarray]) -> list[tuple[float, float]]:
    """Simplify each part and join them into one closed walk in pixel coordinates.

    The largest part starts the walk; the rest follow in area order. The parts are joined by a minimum
    spanning tree of shortest bridges: from the largest part to the nearest next part over a zero-width
    bridge, continuing around that part, repeating. Every bridge is walked both ways (out to the child
    part, round it, back over the same segment), so its chord cancels exactly under fillPoly and the
    shortest ones leave the fewest edge pixels.
    """
    return _walk_tree(_simplified_parts(kept))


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


def _mask_parts_with_counts(mask: np.ndarray) -> tuple[list[list[tuple[float, float]]], int] | None:
    """The mask's kept parts as separate point lists, with the total number of contours found, or None.

    ``parts`` holds one list of ``(x, y)`` pixel coordinates per kept part, largest area first, each
    simplified exactly as :func:`mask_to_polygon` simplifies it; a part that simplifies to fewer than
    three points is dropped. ``total`` is the number of contours the mask had before the area filter,
    so a caller can tell how many specks were lost. None when the mask has more than
    ``_MAX_RAW_CONTOURS`` 8-connected parts, or when no part survives.
    """
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if _has_too_many_parts(binary, _MAX_RAW_CONTOURS):
        return None
    kept, dropped = _split_parts(binary)
    if not kept:
        return None
    parts = [[(float(x), float(y)) for x, y in part] for part in _simplified_parts(kept) if len(part) >= 3]
    if not parts:
        return None
    return parts, len(kept) + len(dropped)


def mask_to_parts(mask: np.ndarray) -> list[list[tuple[float, float]]] | None:
    """One list of ``(x, y)`` pixel coordinates per kept part of a binary full-frame mask, or None.

    Unlike :func:`mask_to_polygon` the parts are NOT joined: a mask of several objects keeps one
    polygon each, largest area first. The area filter and the simplification of each part are the same,
    so the vertices are exactly the ones :func:`mask_to_polygon` joins; the precheck counts connected
    components against ``_MAX_RAW_CONTOURS`` instead of ``_MAX_TOTAL_PARTS``, and there is no kept-part
    cap because walking the parts together is what costs. None when there is no kept part.
    """
    found = _mask_parts_with_counts(mask)
    return None if found is None else found[0]


@dataclass(frozen=True)
class OrientedBox:
    """A mask's rotated box: four normalised corners plus how well it fits the mask.

    ``corners`` are x/y in 0..1, rounded to 6 decimals, walked once round the rectangle in a fixed
    sense (clockwise on screen). The first corner is the one at the lowest coordinates along and across
    the candidate's own axes, so it is not necessarily the one ``cv2.boxPoints`` starts at. ``fill`` is the mask area over the box's area and ``upright_fill`` the mask
    area over the upright bounding box's area. ``parts_total`` and ``parts_kept`` are the mask's part
    counts, as in :class:`MaskTrace`.
    """

    corners: list[tuple[float, float]]
    fill: float
    upright_fill: float
    parts_total: int
    parts_kept: int


# Slack when asking whether a corner lies inside the frame (float noise in the rotation).
_FRAME_EPSILON = 1e-6


def _best_rectangle(hull: np.ndarray, width: int, height: int) -> tuple[np.ndarray, float]:
    """The smallest rectangle around ``hull`` whose four corners lie inside ``[0,width]x[0,height]``.

    ``hull`` is ``(n, 2)`` in pixel-edge coordinates. Candidates are the upright rectangle and the one
    aligned with each hull edge; the minimum-area rectangle around a convex shape always has a side on
    a hull edge, so the result is ``cv2.minAreaRect``'s rectangle when that one is already in the frame,
    and otherwise the smallest of the hull-edge-aligned (or upright) candidates that is. The upright
    rectangle always qualifies, so a rectangle is always found. Returns ``(corners (4, 2),
    area)``.
    """
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    edges = edges[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    directions = np.vstack([[1.0, 0.0], edges])  # row 0 is the upright candidate
    perpendiculars = np.column_stack([-directions[:, 1], directions[:, 0]])

    along = directions @ hull.T  # (candidates, points)
    across = perpendiculars @ hull.T
    lo_u, hi_u = along.min(1), along.max(1)
    lo_v, hi_v = across.min(1), across.max(1)
    areas = (hi_u - lo_u) * (hi_v - lo_v)

    # Corner order (lo_u,lo_v) (hi_u,lo_v) (hi_u,hi_v) (lo_u,hi_v), as (candidates, 4, 2).
    us = np.stack([lo_u, hi_u, hi_u, lo_u], axis=1)
    vs = np.stack([lo_v, lo_v, hi_v, hi_v], axis=1)
    corners = us[:, :, None] * directions[:, None, :] + vs[:, :, None] * perpendiculars[:, None, :]
    inside = (
        (corners[:, :, 0] >= -_FRAME_EPSILON)
        & (corners[:, :, 0] <= width + _FRAME_EPSILON)
        & (corners[:, :, 1] >= -_FRAME_EPSILON)
        & (corners[:, :, 1] <= height + _FRAME_EPSILON)
    ).all(axis=1)
    inside[0] = True
    areas = np.where(inside, areas, np.inf)
    best = int(np.argmin(areas))
    return corners[best], float(areas[best])


def mask_to_oriented_box(mask: np.ndarray, width: int, height: int) -> OrientedBox | None:
    """The smallest rotated box around a binary full-frame mask that stays inside the frame.

    Works in pixel-edge coordinates, where pixel ``(x, y)`` covers ``[x, x+1] x [y, y+1]`` and the frame
    is ``[0, width] x [0, height]``. The points are the four square corners of every boundary pixel of
    every kept part (:func:`_kept_parts`, so specks are ignored as in the polygon), and the box is the
    smallest rectangle around their convex hull whose four corners are all in the frame. So every mask
    pixel of the kept parts lies inside the box, the corners are real corners of a rectangle (never
    clamped one by one, which would bend it), and a mask away from the edge gets exactly
    ``cv2.minAreaRect``'s rectangle. Returns None when no part is kept, when more than
    ``_MAX_TOTAL_PARTS`` parts exist or more than ``_MAX_KEPT_PARTS`` are kept, or when a side is below
    one pixel.
    """
    import cv2

    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    if _has_too_many_parts(binary):
        return None
    kept, dropped = _split_parts(binary)
    total = len(kept) + len(dropped)
    if not kept or len(kept) > _MAX_KEPT_PARTS:
        return None

    # Hull each part first (integer points), so only a part's hull vertices are expanded to pixel squares:
    # the hull of the squares of a set equals the hull of the squares of its hull, and a comb-shaped mask
    # with a million boundary pixels costs a few hundred points instead of millions.
    pixels = np.vstack([cv2.convexHull(contour).reshape(-1, 2) for contour in kept]).astype(np.float32)
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    points = (pixels[:, None, :] + square[None, :, :]).reshape(-1, 2)
    hull = cv2.convexHull(points).reshape(-1, 2).astype(float)
    if len(hull) < 3:
        return None

    corners, area = _best_rectangle(hull, width, height)
    side_a = float(np.hypot(*(corners[1] - corners[0])))
    side_b = float(np.hypot(*(corners[2] - corners[1])))
    if min(side_a, side_b) < 1.0 - 1e-6:
        return None

    # Only the kept parts count towards the fill, like the box itself (specks are ignored).
    # The dropped parts are small by definition, so they are the cheap ones to fill and subtract.
    mask_area = float(np.count_nonzero(binary))
    if dropped:
        dropped_region = np.zeros_like(binary)
        cv2.drawContours(dropped_region, dropped, -1, 255, cv2.FILLED)
        mask_area -= float(np.count_nonzero(dropped_region & binary))
    upright_area = float((hull[:, 0].max() - hull[:, 0].min()) * (hull[:, 1].max() - hull[:, 1].min()))
    normalised = np.clip(corners / np.array([width, height], dtype=float), 0.0, 1.0)
    return OrientedBox(
        corners=[(round(float(x), 6), round(float(y), 6)) for x, y in normalised],
        fill=min(1.0, mask_area / area),
        upright_fill=min(1.0, mask_area / upright_area),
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


def parts_iou(parts: list[list[tuple[float, float]]], mask: np.ndarray) -> float:
    """Intersection over union of several pixel-coordinate polygons rasterised against the mask.

    Like :func:`polygon_iou`, but the points are already in pixels (no normalising): every part of
    :func:`mask_to_parts` is filled into one array of the mask's shape and compared with the mask
    (bool or 0/255). 0.0 when the union is empty.
    """
    import cv2

    height, width = mask.shape[:2]
    filled = np.zeros((height, width), np.uint8)
    arrays = [np.round(np.asarray(part, dtype=float), 0).astype(np.int32).reshape(-1, 1, 2) for part in parts if len(part) >= 3]
    if arrays:
        cv2.fillPoly(filled, arrays, 255)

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

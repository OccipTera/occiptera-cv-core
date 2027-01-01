"""The mask to polygon conversion: real SAM 2 masks and the synthetic edge cases around them."""

import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvf_core.domain.mask_polygons import (
    mask_to_oriented_box,
    mask_to_parts,
    mask_to_polygon,
    parts_iou,
    polygon_iou,
    trace_mask,
)

# The eight real SAM 2 masks (1920x1080, binary 0/255) prepared for work item #286.
SAM_FIXTURES = ["hole1", "hole2", "multi1", "multi2", "small1", "small2", "thin1", "thin2"]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "sam_masks"


def load_fixture(name: str) -> np.ndarray:
    """A real SAM 2 mask: binary 0/255 uint8, shape (1080, 1920)."""
    return np.array(Image.open(FIXTURES / f"{name}.png").convert("L"))


def circle_mask(cx: int, cy: int, radius: int, shape: tuple[int, int] = (1080, 1920)) -> np.ndarray:
    """A filled circle as 0/255 uint8, the way a SAM mask stores one object."""
    height, width = shape
    yy, xx = np.ogrid[:height, :width]
    return ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius).astype(np.uint8) * 255


@pytest.mark.parametrize("name", SAM_FIXTURES)
def test_every_sam_fixture_traces_to_a_polygon_within_the_iou_threshold(name):
    mask = load_fixture(name)
    polygon = mask_to_polygon(mask, mask.shape[1], mask.shape[0])
    assert polygon is not None
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in polygon)
    assert polygon_iou(polygon, mask) >= 0.85


def test_the_mean_iou_over_the_sam_fixtures_is_at_least_095():
    ious = []
    for name in SAM_FIXTURES:
        mask = load_fixture(name)
        polygon = mask_to_polygon(mask, mask.shape[1], mask.shape[0])
        assert polygon is not None
        ious.append(polygon_iou(polygon, mask))
    assert np.mean(ious) >= 0.95


def test_an_empty_mask_gives_no_polygon():
    assert mask_to_polygon(np.zeros((1080, 1920), np.uint8), 1920, 1080) is None
    assert mask_to_polygon(np.zeros((1080, 1920), bool), 1920, 1080) is None


def test_a_speck_below_the_minimum_area_is_dropped():
    mask = np.zeros((1080, 1920), np.uint8)
    mask[100:103, 200:203] = 255  # 3x3 = 9 px, below the 16 px floor
    assert mask_to_polygon(mask, 1920, 1080) is None


def test_a_multi_part_mask_becomes_one_polygon_covering_both_parts():
    mask = circle_mask(400, 540, 200) | circle_mask(1500, 540, 200)
    polygon = mask_to_polygon(mask, 1920, 1080)
    assert polygon is not None
    assert polygon_iou(polygon, mask) >= 0.9


def test_a_hole_is_ignored_and_the_polygon_covers_the_hole():
    outer = circle_mask(960, 540, 300)
    inner = circle_mask(960, 540, 150)
    ring = ((outer > 0) & (inner == 0)).astype(np.uint8) * 255
    polygon = mask_to_polygon(ring, 1920, 1080)
    assert polygon is not None
    # The polygon follows the outer boundary, so its IoU against the ring is the filled-area ratio.
    assert polygon_iou(polygon, ring) == pytest.approx(1 - (150 / 300) ** 2, abs=0.05)
    # Interior holes are ignored: the hole centre is covered by the polygon. polygon_iou against a
    # block at the hole centre is positive only when the polygon's fill reaches it (0.0 if the hole
    # were traced instead of ignored).
    centre = np.zeros((1080, 1920), np.uint8)
    centre[540 - 10:540 + 11, 960 - 10:960 + 11] = 255  # 21x21 block at the hole centre
    assert polygon_iou(polygon, centre) > 0.0


def test_a_mask_touching_the_frame_edge_keeps_points_on_the_boundary():
    mask = np.zeros((1080, 1920), np.uint8)
    mask[0:400, 0:600] = 255  # touches x=0 and y=0
    polygon = mask_to_polygon(mask, 1920, 1080)
    assert polygon is not None
    assert min(x for x, _ in polygon) == 0.0
    assert min(y for _, y in polygon) == 0.0
    # The right/bottom edge maps to (n-1)/n, the last pixel column and row.
    mask2 = np.zeros((1080, 1920), np.uint8)
    mask2[680:1080, 1320:1920] = 255  # touches x=1919 and y=1079
    polygon2 = mask_to_polygon(mask2, 1920, 1080)
    assert polygon2 is not None
    assert max(x for x, _ in polygon2) == round(1919 / 1920, 6)
    assert max(y for _, y in polygon2) == round(1079 / 1080, 6)


def test_bool_and_0_255_inputs_give_the_same_polygon():
    mask = circle_mask(960, 540, 200)
    assert mask_to_polygon(mask > 0, 1920, 1080) == mask_to_polygon(mask, 1920, 1080)


def test_polygon_iou_of_identical_shapes_is_one_and_of_disjoint_shapes_is_zero():
    shape = circle_mask(500, 540, 200)
    other = circle_mask(1500, 540, 200)
    polygon = mask_to_polygon(shape, 1920, 1080)
    assert polygon_iou(polygon, shape) >= 0.99
    assert polygon_iou(polygon, other) == 0.0

def _rect(mask, x1, y1, x2, y2):
    mask[y1:y2, x1:x2] = 255


def _iou_of(mask):
    height, width = mask.shape
    polygon = mask_to_polygon(mask, width, height)
    assert polygon is not None
    return polygon_iou(polygon, mask)


def test_two_far_apart_rectangles_join_into_one_polygon_with_cancelling_bridges():
    mask = np.zeros((200, 300), np.uint8)
    _rect(mask, 20, 20, 80, 80)
    _rect(mask, 150, 40, 220, 120)
    assert _iou_of(mask) >= 0.95


def test_three_far_apart_rectangles_of_different_shapes():
    mask = np.zeros((300, 400), np.uint8)
    _rect(mask, 10, 10, 90, 60)
    _rect(mask, 300, 200, 380, 290)
    _rect(mask, 150, 120, 200, 250)
    assert _iou_of(mask) >= 0.95


def test_a_circle_and_a_square_far_apart():
    mask = circle_mask(60, 60, 40, shape=(250, 400))
    _rect(mask, 280, 150, 370, 240)
    assert _iou_of(mask) >= 0.95


def test_random_multi_blob_masks_keep_a_high_iou():
    rng = np.random.default_rng(1234)
    ious = []
    for _ in range(60):
        mask = np.zeros((300, 400), np.uint8)
        for _part in range(int(rng.integers(2, 5))):
            w, h = rng.integers(40, 90, size=2)
            x = int(rng.integers(0, 400 - w))
            y = int(rng.integers(0, 300 - h))
            if rng.random() < 0.5:
                _rect(mask, x, y, x + int(w), y + int(h))
            else:
                mask |= circle_mask(x + int(w) // 2, y + int(h) // 2, int(min(w, h)) // 2, shape=(300, 400))
        ious.append(_iou_of(mask))
    assert float(np.mean(ious)) >= 0.97
    assert min(ious) >= 0.9


def _grid_of_squares(count: int, shape: tuple[int, int] = (1080, 1920), cell: int = 40) -> np.ndarray:
    """``count`` separate 5x5 squares on a grid with gaps, as 0/255 uint8."""
    height, width = shape
    mask = np.zeros(shape, np.uint8)
    columns = max(1, width // cell)
    for index in range(count):
        row, column = divmod(index, columns)
        y, x = row * cell, column * cell
        mask[y:y + 5, x:x + 5] = 255
    return mask


@pytest.mark.parametrize("name,expected_total,expected_kept", [("thin1", 2, 1), ("multi1", 3, 3)])
def test_trace_mask_reports_the_part_counts(name, expected_total, expected_kept):
    mask = load_fixture(name)
    trace = trace_mask(mask, mask.shape[1], mask.shape[0])
    assert trace is not None
    assert trace.parts_total == expected_total
    assert trace.parts_kept == expected_kept


@pytest.mark.parametrize("name", SAM_FIXTURES)
def test_trace_mask_gives_the_same_polygon_as_mask_to_polygon(name):
    mask = load_fixture(name)
    trace = trace_mask(mask, mask.shape[1], mask.shape[0])
    assert trace is not None
    assert trace.polygon == mask_to_polygon(mask, mask.shape[1], mask.shape[0])


def test_a_mask_with_500_parts_is_refused_quickly():
    mask = _grid_of_squares(500)
    started = time.perf_counter()
    trace = trace_mask(mask, 1920, 1080)
    assert time.perf_counter() - started < 1.0
    assert trace is None


def test_the_part_cap_is_exactly_64_kept_parts():
    assert trace_mask(_grid_of_squares(64), 1920, 1080) is not None
    assert trace_mask(_grid_of_squares(65), 1920, 1080) is None


def test_an_empty_mask_traces_to_nothing():
    assert trace_mask(np.zeros((1080, 1920), np.uint8), 1920, 1080) is None


def test_a_mask_of_dots_is_refused_before_any_contour_is_built(monkeypatch):
    import cv2

    mask = np.zeros((1080, 1920), np.uint8)
    mask[::2, ::2] = 255
    monkeypatch.setattr(cv2, "findContours", lambda *args, **kwargs: pytest.fail("findContours was called"))
    assert trace_mask(mask, 1920, 1080) is None


def test_the_total_part_cap_is_exactly_4096_parts():
    def mask_with_dots(dots: int) -> np.ndarray:
        mask = np.zeros((1080, 1920), np.uint8)
        _rect(mask, 10, 10, 400, 400)  # one part that passes the area filter
        rows, columns = np.divmod(np.arange(dots), 400)
        mask[600 + 2 * rows, 2 * columns] = 255
        return mask

    trace = trace_mask(mask_with_dots(4095), 1920, 1080)
    assert trace is not None
    assert (trace.parts_total, trace.parts_kept) == (4096, 1)
    assert trace_mask(mask_with_dots(4096), 1920, 1080) is None


# ---------------------------------------------------------------------------------------------
# mask_to_oriented_box: the smallest rotated box that stays inside the frame.


def _pixel_edge_points(mask: np.ndarray) -> np.ndarray:
    """The four square corners of every mask pixel, in pixel-edge coordinates (the frame is [0,W]x[0,H])."""
    ys, xs = np.nonzero(mask)
    pixels = np.column_stack([xs, ys]).astype(np.float32)
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    return (pixels[:, None, :] + square[None, :, :]).reshape(-1, 2)


def _outside_pixels(corners, mask: np.ndarray, tolerance: float = 0.01) -> int:
    """How many mask pixels have a square corner outside the quadrilateral (pixel-edge coordinates)."""
    height, width = mask.shape
    quad = np.array(corners, dtype=float) * np.array([width, height], dtype=float)
    points = _pixel_edge_points(mask).astype(float)
    # Signed distance to each edge line; a convex quad walked either way has all of one sign.
    signed = np.stack([
        ((quad[(i + 1) % 4][0] - quad[i][0]) * (points[:, 1] - quad[i][1])
         - (quad[(i + 1) % 4][1] - quad[i][1]) * (points[:, 0] - quad[i][0])) / np.hypot(*(quad[(i + 1) % 4] - quad[i]))
        for i in range(4)
    ])
    ok = (signed >= -tolerance).all(axis=0) | (signed <= tolerance).all(axis=0)
    return int(np.count_nonzero(~ok))


def _without_specks(mask: np.ndarray) -> np.ndarray:
    """The mask without the parts of under 20 pixels, which the box ignores like the polygon does."""
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 20]
    return np.isin(labels, keep).astype(np.uint8) * 255


def _naive_clamped_corners(mask: np.ndarray) -> list[tuple[float, float]]:
    """The first draft: cv2.minAreaRect, then each corner clamped to the frame on its own."""
    import cv2

    height, width = mask.shape
    points = _pixel_edge_points(mask)
    corners = cv2.boxPoints(cv2.minAreaRect(points))
    return [(min(max(x / width, 0.0), 1.0), min(max(y / height, 0.0), 1.0)) for x, y in corners]


def _rotated_stripe(shape, centre, length, thickness, degrees) -> np.ndarray:
    """A thick rotated stripe drawn with fillPoly; parts outside the canvas are simply cut off."""
    import cv2

    angle = np.deg2rad(degrees)
    along = np.array([np.cos(angle), np.sin(angle)]) * length / 2
    across = np.array([-np.sin(angle), np.cos(angle)]) * thickness / 2
    centre = np.array(centre, dtype=float)
    quad = np.array([centre - along - across, centre + along - across, centre + along + across, centre - along + across])
    canvas = np.zeros(shape, np.uint8)
    cv2.fillPoly(canvas, [np.round(quad).astype(np.int32)], 255)
    return canvas


def _box_area(corners, width, height) -> float:
    pts = np.array(corners) * np.array([width, height])
    return float(np.linalg.norm(pts[1] - pts[0]) * np.linalg.norm(pts[3] - pts[0]))


def _is_rectangle(corners, width, height) -> bool:
    pts = np.array(corners) * np.array([width, height])
    sides = [pts[(i + 1) % 4] - pts[i] for i in range(4)]
    return all(
        abs(float(np.dot(sides[i], sides[(i + 1) % 4]))) / (np.linalg.norm(sides[i]) * np.linalg.norm(sides[(i + 1) % 4])) < 1e-3
        for i in range(4)
    )


@pytest.mark.parametrize("name", SAM_FIXTURES)
def test_oriented_box_of_every_sam_fixture_contains_the_mask(name):
    mask = load_fixture(name)
    box = mask_to_oriented_box(mask, 1920, 1080)
    assert box is not None and len(box.corners) == 4
    assert _outside_pixels(box.corners, _without_specks(mask)) == 0
    assert all(0.0 <= v <= 1.0 for corner in box.corners for v in corner)
    assert 0.0 < box.upright_fill <= box.fill <= 1.0
    assert _is_rectangle(box.corners, 1920, 1080)


@pytest.mark.parametrize("name", [n for n in SAM_FIXTURES if not n.startswith("thin")])
def test_oriented_box_fill_is_not_below_the_upright_fill_on_the_larger_fixtures(name):
    box = mask_to_oriented_box(load_fixture(name), 1920, 1080)
    assert box.fill >= box.upright_fill - 0.02


def test_oriented_box_counts_the_parts_and_ignores_the_speck_of_thin1():
    box = mask_to_oriented_box(load_fixture("thin1"), 1920, 1080)
    assert (box.parts_total, box.parts_kept) == (2, 1)
    assert mask_to_oriented_box(load_fixture("multi1"), 1920, 1080).parts_kept >= 2


def test_oriented_box_of_a_mask_in_the_frame_is_the_min_area_rectangle_of_its_pixel_edges():
    import cv2

    mask = _rotated_stripe((200, 300), (150, 100), 120, 30, 25)
    box = mask_to_oriented_box(mask, 300, 200)
    reference = cv2.boxPoints(cv2.minAreaRect(_pixel_edge_points(mask)))
    assert _box_area(box.corners, 300, 200) == pytest.approx(cv2.contourArea(reference), rel=1e-4)
    produced = np.array(box.corners) * np.array([300, 200])
    for corner in reference:  # same four corners, in any order
        assert np.min(np.hypot(*(produced - corner).T)) < 0.01


def test_oriented_box_of_an_empty_or_speck_only_mask_is_none():
    assert mask_to_oriented_box(np.zeros((50, 80), np.uint8), 80, 50) is None
    speck = np.zeros((50, 80), np.uint8)
    speck[5:7, 5:7] = 255  # 4 px, below the 16 px floor: nothing is kept
    assert mask_to_oriented_box(speck, 80, 50) is None


def test_oriented_box_of_a_square_is_full_fill_and_a_thin_strip_keeps_its_pixel_edge_width():
    one = np.zeros((10, 10), np.uint8)
    one[2:8, 2:8] = 255
    assert mask_to_oriented_box(one, 10, 10).fill == pytest.approx(1.0)
    line = np.zeros((20, 40), np.uint8)
    line[5:7, 3:35] = 255
    box = mask_to_oriented_box(line, 40, 20)
    assert box is not None and _box_area(box.corners, 40, 20) == pytest.approx(64.0)


def test_oriented_box_refuses_more_than_64_kept_parts_and_accepts_exactly_64():
    assert mask_to_oriented_box(_grid_of_squares(65), 1920, 1080) is None
    assert mask_to_oriented_box(_grid_of_squares(64), 1920, 1080) is not None


def test_oriented_box_corners_are_rounded_to_six_decimals():
    box = mask_to_oriented_box(_rotated_stripe((200, 300), (150, 100), 120, 30, 25), 300, 200)
    assert all(round(v, 6) == v for corner in box.corners for v in corner)


def test_a_rotated_stripe_cut_by_the_left_border_stays_inside_its_box_where_the_naive_clamp_loses_pixels():
    mask = _rotated_stripe((120, 160), (10, 60), 140, 40, 30)
    assert mask[:, 0].any()  # it reaches the border
    naive = _naive_clamped_corners(mask)
    assert _outside_pixels(naive, mask) > 0  # the witness: clamping each corner bends the rectangle
    box = mask_to_oriented_box(mask, 160, 120)
    assert box is not None and len(box.corners) == 4
    assert all(0.0 <= v <= 1.0 for corner in box.corners for v in corner)
    assert _outside_pixels(box.corners, mask) == 0
    assert _is_rectangle(box.corners, 160, 120)


def test_a_rotated_stripe_cut_by_the_bottom_border_stays_inside_its_box_where_the_naive_clamp_loses_pixels():
    mask = _rotated_stripe((120, 160), (80, 110), 140, 40, -60)
    assert mask[-1, :].any()
    assert _outside_pixels(_naive_clamped_corners(mask), mask) > 0
    box = mask_to_oriented_box(mask, 160, 120)
    assert _outside_pixels(box.corners, mask) == 0
    assert all(0.0 <= v <= 1.0 for corner in box.corners for v in corner)
    assert _is_rectangle(box.corners, 160, 120)


def test_a_box_corner_may_sit_exactly_on_the_far_edge():
    mask = np.zeros((40, 60), np.uint8)
    mask[10:30, 40:60] = 255  # the mask's last column is the frame's last column
    box = mask_to_oriented_box(mask, 60, 40)
    assert max(x for x, _ in box.corners) == 1.0
    assert _outside_pixels(box.corners, mask) == 0
    assert box.fill == pytest.approx(1.0)


def test_random_rotated_blobs_clipped_at_every_border_stay_contained_and_in_bounds():
    rng = np.random.default_rng(7)
    shape = (90, 140)
    seen_naive_failure = 0
    for _ in range(120):
        side = rng.integers(4)
        centre = (rng.uniform(0, shape[1]), rng.uniform(0, shape[0]))
        centre = [
            (rng.uniform(-5, 10), centre[1]),
            (rng.uniform(shape[1] - 10, shape[1] + 5), centre[1]),
            (centre[0], rng.uniform(-5, 10)),
            (centre[0], rng.uniform(shape[0] - 10, shape[0] + 5)),
        ][side]
        mask = _rotated_stripe(shape, centre, rng.uniform(30, 160), rng.uniform(8, 50), rng.uniform(0, 180))
        if np.count_nonzero(mask) < 200:
            continue
        box = mask_to_oriented_box(mask, shape[1], shape[0])
        assert box is not None
        assert all(0.0 <= v <= 1.0 for corner in box.corners for v in corner)
        assert _outside_pixels(box.corners, mask) == 0
        assert _is_rectangle(box.corners, shape[1], shape[0])
        assert box.upright_fill <= box.fill <= 1.0
        seen_naive_failure += _outside_pixels(_naive_clamped_corners(mask), mask) > 0
    assert seen_naive_failure > 0  # the sweep does cover the failure the fix is for


def _best_of(runs: int, call) -> float:
    """The fastest of ``runs`` timed calls: a loaded runner slows some runs, rarely all of them."""
    best = float("inf")
    for _ in range(runs):
        start = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - start)
    return best


def test_oriented_box_stays_within_the_view_time_budget():
    mask = load_fixture("hole1")
    mask_to_oriented_box(mask, 1920, 1080)
    assert _best_of(3, lambda: mask_to_oriented_box(mask, 1920, 1080)) < 0.1


def _comb(size: int, tooth_step: int = 4) -> np.ndarray:
    """A comb: a spine along the top and a tooth every ``tooth_step`` columns, all one connected part."""
    mask = np.zeros((size, size), np.uint8)
    mask[: max(8, size // 100), :] = 255
    mask[:, ::tooth_step] = 255
    mask[:, 1::tooth_step] = 255
    return mask


def test_oriented_box_of_a_small_comb_equals_the_box_of_all_its_pixel_edges():
    import cv2

    mask = _comb(160)
    box = mask_to_oriented_box(mask, 160, 160)
    reference = cv2.boxPoints(cv2.minAreaRect(_pixel_edge_points(mask)))
    produced = np.array(box.corners) * 160
    assert _box_area(box.corners, 160, 160) == pytest.approx(cv2.contourArea(reference), rel=1e-4)
    for corner in reference:
        assert np.min(np.hypot(*(produced - corner).T)) < 0.01
    assert box.fill == pytest.approx(np.count_nonzero(mask) / cv2.contourArea(reference), rel=1e-4)


def test_oriented_box_of_a_large_comb_is_fast_and_light():
    import tracemalloc

    mask = _comb(4096)
    # Time with tracemalloc off (it slows every allocation several-fold) and keep the best of three.
    elapsed = _best_of(3, lambda: mask_to_oriented_box(mask, 4096, 4096))
    assert elapsed < 5.0
    # Memory is deterministic, so it is measured in its own traced run.
    tracemalloc.start()
    try:
        box = mask_to_oriented_box(mask, 4096, 4096)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert box is not None and len(box.corners) == 4
    assert peak < 300 * 1024 * 1024


def test_oriented_box_fill_counts_only_the_kept_parts():
    mask = np.zeros((60, 100), np.uint8)
    mask[10:30, 10:50] = 255  # 800 px, the kept part
    mask[50:52, 90:92] = 255  # a 4 px speck, dropped
    box = mask_to_oriented_box(mask, 100, 60)
    assert (box.parts_total, box.parts_kept) == (2, 1)
    assert box.fill == pytest.approx(1.0) and box.upright_fill == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------
# mask_to_parts and parts_iou: the COCO segmentation layout keeps one polygon per part.


def _parts_of(mask: np.ndarray) -> list[list[tuple[float, float]]]:
    parts = mask_to_parts(mask)
    assert parts is not None
    return parts


def test_mask_to_parts_keeps_one_polygon_per_object_of_a_multi_part_mask():
    parts = _parts_of(load_fixture("multi1"))
    assert len(parts) >= 2
    areas = [abs(_signed_area(part)) for part in parts]
    assert areas == sorted(areas, reverse=True)  # largest part first
    for part in parts:
        assert len(part) >= 3  # a ring fillPoly closes on its own; the first point is not repeated
        assert all(0.0 <= x <= 1920 and 0.0 <= y <= 1080 for x, y in part)


def test_mask_to_parts_of_a_hole_mask_is_the_outer_part_only():
    parts = _parts_of(load_fixture("hole1"))
    assert len(parts) == 1  # the hole is not a part: the outer boundary is traced, as for the polygon
    assert parts_iou(parts, load_fixture("hole1")) >= 0.85


@pytest.mark.parametrize("name", SAM_FIXTURES)
def test_every_sam_fixture_parts_reproduce_the_mask(name):
    mask = load_fixture(name)
    assert parts_iou(_parts_of(mask), mask) >= 0.85


def test_the_mean_parts_iou_over_the_sam_fixtures_is_at_least_095():
    ious = [parts_iou(_parts_of(load_fixture(name)), load_fixture(name)) for name in SAM_FIXTURES]
    assert float(np.mean(ious)) >= 0.95


def test_mask_to_parts_drops_a_speck_and_keeps_the_object():
    mask = np.zeros((1080, 1920), np.uint8)
    mask[100:300, 200:600] = 255
    mask[700:703, 900:903] = 255  # 9 px, below the 16 px floor
    parts = _parts_of(mask)
    assert len(parts) == 1
    assert min(x for x, _ in parts[0]) >= 200  # the speck's column is not in the kept part


def test_mask_to_parts_of_an_empty_or_speck_only_mask_is_none():
    assert mask_to_parts(np.zeros((1080, 1920), np.uint8)) is None
    assert mask_to_parts(np.zeros((1080, 1920), bool)) is None
    speck = np.zeros((1080, 1920), np.uint8)
    speck[5:7, 5:7] = 255  # 4 px, below the 16 px floor
    assert mask_to_parts(speck) is None


def test_mask_to_parts_refuses_more_than_5000_components_quickly():
    mask = np.zeros((1080, 1920), np.uint8)
    mask[::2, ::2] = 255  # 518400 isolated single pixels
    started = time.perf_counter()
    assert mask_to_parts(mask) is None
    assert time.perf_counter() - started < 5.0


def test_mask_to_parts_accepts_exactly_5000_components_and_refuses_the_5001st():
    def mask_with_dots(dots: int) -> np.ndarray:
        mask = np.zeros((1080, 1920), np.uint8)
        _rect(mask, 10, 10, 400, 400)  # one part that passes the area filter
        rows, columns = np.divmod(np.arange(dots), 400)
        mask[600 + 2 * rows, 2 * columns] = 255
        return mask

    assert mask_to_parts(mask_with_dots(4999)) is not None
    assert mask_to_parts(mask_with_dots(5000)) is None


def test_parts_iou_of_no_parts_or_of_a_disjoint_shape_is_zero():
    mask = circle_mask(500, 540, 200)
    assert parts_iou([], mask) == 0.0
    assert parts_iou([[(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]], np.zeros((1080, 1920), np.uint8)) == 0.0


def test_parts_iou_of_a_masks_own_parts_is_one():
    mask = circle_mask(500, 540, 200) | circle_mask(1500, 540, 200)
    assert parts_iou(_parts_of(mask), mask) == pytest.approx(1.0, abs=0.02)


def _signed_area(part: list[tuple[float, float]]) -> float:
    """The shoelace area of a closed polygon in pixel coordinates."""
    total = 0.0
    for (x1, y1), (x2, y2) in zip(part, part[1:] + part[:1]):
        total += x1 * y2 - x2 * y1
    return total / 2

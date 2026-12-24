"""The mask to polygon conversion: real SAM 2 masks and the synthetic edge cases around them."""

import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvf_core.domain.mask_polygons import mask_to_polygon, polygon_iou, trace_mask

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

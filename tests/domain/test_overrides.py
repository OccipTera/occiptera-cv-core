import numpy as np
from PIL import Image

from cvf_core.domain import mask_io
from cvf_core.domain.overrides import _mask_bbox


def _old_bbox(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _write(path, mask):
    Image.fromarray(mask).save(path)
    return path


def test_the_box_of_a_valid_mask_matches_the_old_where_based_result(tmp_path):
    rng = np.random.default_rng(1)
    mask = np.zeros((50, 70), np.uint8)
    mask[7:20, 11:40] = 255
    mask[44, 66] = 255
    assert _mask_bbox(_write(tmp_path / "a.png", mask)) == _old_bbox(mask) == (11, 7, 67, 45)
    noisy = (rng.random((40, 60)) > 0.97).astype(np.uint8) * 255
    assert _mask_bbox(_write(tmp_path / "b.png", noisy)) == _old_bbox(noisy)


def test_an_empty_mask_has_no_box(tmp_path):
    assert _mask_bbox(_write(tmp_path / "e.png", np.zeros((20, 20), np.uint8))) is None


def test_a_mask_touching_every_edge_spans_the_frame(tmp_path):
    mask = np.zeros((20, 30), np.uint8)
    mask[0, 0] = mask[19, 29] = 255
    assert _mask_bbox(_write(tmp_path / "m.png", mask)) == (0, 0, 30, 20)


def test_an_unusable_mask_has_no_box(tmp_path, monkeypatch):
    path = tmp_path / "rgba.png"
    Image.new("RGBA", (20, 20), (255, 255, 255, 255)).save(path)
    assert _mask_bbox(path) is None
    big = _write(tmp_path / "big.png", np.full((20, 20), 255, np.uint8))
    monkeypatch.setattr(mask_io, "MAX_MASK_PIXELS", 100)
    assert _mask_bbox(big) is None
    assert _mask_bbox(tmp_path / "missing.png") is None

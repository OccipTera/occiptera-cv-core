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


def _frame(tmp_path, masks):
    """A 20x30 dataset with frame 1: ``masks`` maps object id to a mask array, or None for an unreadable file."""
    import json

    for sub in ("labels", "masks"):
        (tmp_path / sub).mkdir()
    lines = []
    manifest = []
    for object_id, mask in masks.items():
        manifest.append({"object_id": object_id, "class_id": 0})
        target = tmp_path / "masks" / f"000001_obj{object_id}.png"
        if mask is None:
            target.write_bytes(b"not a png")
            lines.append(f"0 0.5 0.5 0.1 0.1")
        else:
            _write(target, mask)
            x1, y1, x2, y2 = _old_bbox(mask)
            lines.append(f"0 {(x1 + x2) / 60:.6f} {(y1 + y2) / 40:.6f} {(x2 - x1) / 30:.6f} {(y2 - y1) / 20:.6f}")
    (tmp_path / "objects.json").write_text(json.dumps(manifest), encoding="utf-8")
    (tmp_path / "labels" / "000001.txt").write_text("\n".join(lines), encoding="utf-8")
    return tmp_path


def _box(x, y, w, h):
    mask = np.zeros((20, 30), np.uint8)
    mask[y : y + h, x : x + w] = 255
    return mask


def test_a_frame_with_an_edit_on_an_unusable_mask_is_left_out(tmp_path):
    from cvf_core.domain.overrides import apply_frame_overrides

    dataset = _frame(tmp_path, {1: _box(2, 2, 6, 6), 2: None})
    assert apply_frame_overrides(dataset, 1, {"2": [1, 1, 5, 5]}, 30, 20) == ""
    assert apply_frame_overrides(dataset, 1, {"1": [1, 1, 5, 5], "2": None}, 30, 20) == ""


def test_an_edit_on_a_usable_mask_still_applies_when_another_mask_is_unusable(tmp_path):
    from cvf_core.domain.overrides import apply_frame_overrides

    dataset = _frame(tmp_path, {1: _box(2, 2, 6, 6), 2: None})
    text = apply_frame_overrides(dataset, 1, {"1": [10, 4, 10, 10]}, 30, 20)
    assert text.splitlines()[0] == "0 0.500000 0.450000 0.333333 0.500000"

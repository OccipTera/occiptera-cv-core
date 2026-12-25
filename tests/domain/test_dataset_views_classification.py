"""The ``classification-folders`` dataset view: a crop plan split by tracked object, cut into class folders.

Every test builds a synthetic published version folder (the same shape ``version_build`` freezes) and checks
one rule of the view: the object-level split never leaks an object across splits, the refusals fire with their
plain messages, the identity matching keeps a moved box with its object, the size rules and the per-object cap
count what they say, the cut pictures are square and grey outside the frame, and the cutting budgets stop a cut.

Boxes that must become pictures have a shorter side of at least 16 px (the ``too-small`` floor); the size tests
use a 10 px box and a zero-width box on purpose.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from cvf_core.domain.dataset_views import build_view, materialize_view_images

W, H = 100, 50
# Three non-overlapping 20x20 boxes in the default 100x50 frame, for the multi-object fixtures.
BOX_A = (10, 10, 30, 30)
BOX_B = (40, 10, 60, 30)
BOX_C = (70, 10, 90, 30)


def _box_mask(x1: int, y1: int, x2: int, y2: int, shape: tuple[int, int] = (H, W)) -> np.ndarray:
    height, width = shape
    array = np.zeros(shape, dtype=np.uint8)
    array[y1:y2, x1:x2] = 255
    return array


def _make_version(
    tmp_path: Path,
    *,
    objects: dict[int, int],
    rows: dict[int, list[tuple[int, int, int, int, int]]],
    masks: dict[int, dict[int, np.ndarray]],
    split: dict,
    size: tuple[int, int] = (W, H),
    names: dict[int, str] | None = None,
    name: str = "version",
) -> Path:
    """Build a synthetic version folder.

    ``objects`` maps object_id -> raw class_id; ``rows`` maps frame -> the label file's
    ``(raw class id, x1, y1, x2, y2)`` pixel boxes; ``masks`` maps frame -> object_id -> mask array
    (an object missing from the dict has no mask file). ``names`` maps raw class_id -> class name.
    """
    version = tmp_path / name
    (version / "labels").mkdir(parents=True)
    (version / "masks").mkdir()
    width, height = size
    names = names or {}
    for frame, frame_rows in rows.items():
        lines = []
        for raw_class, x1, y1, x2, y2 in frame_rows:
            cx = ((x1 + x2) / 2) / width
            cy = ((y1 + y2) / 2) / height
            w = (x2 - x1) / width
            h = (y2 - y1) / height
            lines.append(f"{raw_class} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        (version / "labels" / f"{frame:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    for frame, frame_masks in masks.items():
        for object_id, array in frame_masks.items():
            Image.fromarray(array).save(version / "masks" / f"{frame:06d}_obj{object_id}.png")
    (version / "objects.json").write_text(json.dumps([
        {"object_id": object_id, "class_id": raw_class, "class_name": names.get(raw_class, f"class_{raw_class}"), "start_frame": 0}
        for object_id, raw_class in sorted(objects.items())
    ]), encoding="utf-8")
    (version / "split.json").write_text(json.dumps(split), encoding="utf-8")
    (version / "manifest.json").write_text(json.dumps({"frame": {"width": width, "height": height}}), encoding="utf-8")
    return version


def _write_video(path: Path, frame_count: int, size: tuple[int, int], fill: tuple[int, int, int] | None = None) -> None:
    import cv2

    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (width, height))
    assert writer.isOpened()
    for index in range(frame_count):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = fill if fill is not None else (index * 40 % 256, 0, 0)
        writer.write(frame)
    writer.release()


def _crops(data_dir: Path) -> list[dict]:
    return json.loads((data_dir / "crops.json").read_text(encoding="utf-8"))


def _split(data_dir: Path) -> dict:
    return json.loads((data_dir / "split.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# Acceptance 1: the object-level split never leaks an object across splits.


def test_no_object_id_lands_in_both_splits_over_20_seeds(tmp_path):
    # 3 classes with 2, 3 and 5 tracked objects, every object over 40 frames, several objects per frame.
    objects = {1: 3, 2: 3, 3: 7, 4: 7, 5: 7, 6: 11, 7: 11, 8: 11, 9: 11, 10: 11}
    rows: dict[int, list] = {}
    masks: dict[int, dict] = {}
    for frame in range(40):
        frame_rows = []
        frame_masks = {}
        for position, (object_id, raw_class) in enumerate(sorted(objects.items())):
            x1 = position * 9
            frame_rows.append((raw_class, x1, 5, x1 + 16, 21))
            frame_masks[object_id] = _box_mask(x1, 5, x1 + 16, 21, shape=(H, 200))
        rows[frame] = frame_rows
        masks[frame] = frame_masks
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 0, "valShare": 0.4, "train": [], "val": []}, size=(200, H))

    for seed in range(20):
        split = json.loads((version / "split.json").read_text(encoding="utf-8"))
        split["seed"] = seed
        (version / "split.json").write_text(json.dumps(split), encoding="utf-8")
        data_dir = tmp_path / f"view-{seed}"
        build_view("classification-folders", version, data_dir)

        payload = _split(data_dir)
        train, val = set(payload["train"]), set(payload["val"])
        assert train.isdisjoint(val), f"seed {seed} leaked an object into both splits"
        # Every crop of one object is in one split, and that split matches split.json.
        splits_by_object: dict[int, set] = {}
        for entry in _crops(data_dir):
            splits_by_object.setdefault(entry["objectId"], set()).add(entry["split"])
        for object_id, splits in splits_by_object.items():
            assert len(splits) == 1, f"seed {seed}: object {object_id} is in both splits"
            assert (splits == {"val"}) == (object_id in val)


# ---------------------------------------------------------------------------------------------
# Acceptance 2: the single-object class, the two picture refusals, the class and object budgets.


def test_a_single_object_class_is_training_only_and_listed(tmp_path):
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})

    summary = build_view("classification-folders", version, tmp_path / "view")
    # Class 0 (raw 3) has one object: training only and listed; class 1 (raw 7) has two: one validates.
    assert summary.details["classesWithoutValidation"] == [0]
    crops = _crops(tmp_path / "view")
    assert all(entry["split"] == "train" for entry in crops if entry["classId"] == 0)
    assert any(entry["split"] == "val" for entry in crops if entry["classId"] == 1)
    assert sorted(_split(tmp_path / "view")["val"]) in ([2], [3])


def test_fewer_than_two_classes_with_pictures_is_refused(tmp_path):
    # One class only: the view is refused before any picture is planned.
    version = _make_version(
        tmp_path, objects={1: 3}, rows={0: [(3, *BOX_A)]}, masks={0: {1: _box_mask(*BOX_A)}},
        split={"seed": 7, "valShare": 0.5, "train": [0], "val": []},
    )
    with pytest.raises(ValueError, match="Classification needs at least two classes with pictures."):
        build_view("classification-folders", version, tmp_path / "view")


def test_no_class_with_validation_pictures_is_refused(tmp_path):
    # Two classes, each with a single object: nothing is left to validate on.
    objects = {1: 3, 2: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B)]}
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})
    with pytest.raises(ValueError, match="Every class has only one labelled object"):
        build_view("classification-folders", version, tmp_path / "view")


def test_more_than_100_classes_is_refused(tmp_path):
    objects = {index: index for index in range(101)}  # 101 distinct raw class ids
    version = _make_version(tmp_path, objects=objects, rows={}, masks={}, split={"seed": 7, "valShare": 0.5, "train": [], "val": []})
    with pytest.raises(ValueError, match="Classification supports at most 100 classes."):
        build_view("classification-folders", version, tmp_path / "view")


def test_more_than_1500_objects_is_refused(tmp_path):
    # 1501 objects across two classes: the object budget refuses the version.
    objects = {index: (3 if index % 2 else 7) for index in range(1501)}
    version = _make_version(tmp_path, objects=objects, rows={}, masks={}, split={"seed": 7, "valShare": 0.5, "train": [], "val": []})
    with pytest.raises(ValueError, match="This version has too many objects to cut pictures of. Publish a shorter version."):
        build_view("classification-folders", version, tmp_path / "view")


# ---------------------------------------------------------------------------------------------
# Acceptance 3: the identity matching.


def test_a_box_moved_far_from_its_mask_still_matches_its_object(tmp_path):
    # One row and one mask of a class match whatever their overlap: the row sits far from the mask.
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)]}
    # Object 1's mask is far from its label row (no overlap at all).
    masks = {0: {1: _box_mask(60, 30, 80, 48), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})

    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.left_out["noObject"] == 0
    object_ids = {entry["objectId"] for entry in _crops(tmp_path / "view")}
    assert 1 in object_ids  # the moved box kept its object identity


def test_two_overlapping_same_class_objects_match_their_own_masks(tmp_path):
    # Two objects of one class with overlapping boxes: each row matches its own mask, not the other's.
    objects = {1: 3, 2: 3, 3: 7}
    rows = {0: [(3, 10, 10, 40, 40), (3, 25, 10, 55, 40), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(10, 10, 40, 40), 2: _box_mask(25, 10, 55, 40), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})

    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.left_out["noObject"] == 0
    object_ids = sorted({entry["objectId"] for entry in _crops(tmp_path / "view")})
    assert object_ids == [1, 2, 3]  # both same-class objects kept distinct identities


def test_an_unmatched_row_is_counted_as_no_object(tmp_path):
    # Two rows of one class but only one mask: the row without a mask is counted as noObject.
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (3, 60, 10, 80, 30), (7, *BOX_B), (7, *BOX_C)]}
    # Only object 1 has a mask of class 3; the second class-3 row (60..80) overlaps no mask.
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})

    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.left_out["noObject"] == 1


# ---------------------------------------------------------------------------------------------
# Acceptance 4: the size rules, the per-object cap and the cap shrinking with many objects.


def test_a_10px_box_is_counted_too_small(tmp_path):
    # A 10 px box (shorter side under 16) is skipped as tooSmall; the other classes still give pictures.
    objects = {1: 3, 2: 7, 3: 7, 4: 11}
    rows = {0: [(3, 10, 10, 20, 20), (7, *BOX_B), (7, *BOX_C), (11, 40, 30, 60, 50)]}
    masks = {0: {1: _box_mask(10, 10, 20, 20), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C), 4: _box_mask(40, 30, 60, 50)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})

    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.details["skipped"]["tooSmall"] == 1
    assert summary.details["skipped"]["degenerate"] == 0


def test_a_zero_width_box_is_counted_degenerate(tmp_path):
    # A zero-width box (width <= 0 after clamping) is skipped as degenerate. One row and one mask of the
    # class match whatever their overlap, so the degenerate row is matched and then refused by size.
    objects = {1: 3, 2: 7, 3: 7, 4: 11}
    rows = {0: [(3, 10, 10, 10, 30), (7, *BOX_B), (7, *BOX_C), (11, 40, 30, 60, 50)]}
    masks = {0: {1: _box_mask(10, 10, 11, 30), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C), 4: _box_mask(40, 30, 60, 50)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})

    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.details["skipped"]["degenerate"] == 1
    assert summary.details["skipped"]["tooSmall"] == 0


def test_the_per_object_cap_thins_400_frames_of_one_object(tmp_path):
    # One object over 400 frames is thinned to the cap (300 with few objects); the rest count as thinned.
    objects = {1: 3, 2: 7, 3: 7}
    rows: dict[int, list] = {}
    masks: dict[int, dict] = {}
    for frame in range(400):
        frame_rows = [(3, *BOX_A)]
        frame_masks = {1: _box_mask(*BOX_A)}
        if frame < 3:  # the two class-7 objects only need a few frames to give the class a validation object
            frame_rows += [(7, *BOX_B), (7, *BOX_C)]
            frame_masks[2] = _box_mask(*BOX_B)
            frame_masks[3] = _box_mask(*BOX_C)
        rows[frame] = frame_rows
        masks[frame] = frame_masks
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [], "val": []})

    summary = build_view("classification-folders", version, tmp_path / "view")
    # 3 objects -> cap = min(300, max(20, 30000 // 3)) = 300; object 1 has 400 frames -> 100 thinned.
    assert summary.details["maxPerObject"] == 300
    assert summary.details["thinned"] == 100
    # Object 1 keeps exactly 300 pictures, evenly spaced over its 400 frames.
    object_one_frames = sorted(entry["frame"] for entry in _crops(tmp_path / "view") if entry["objectId"] == 1)
    assert len(object_one_frames) == 300
    assert object_one_frames[0] == 0 and object_one_frames[-1] == 399


def test_the_cap_shrinks_with_200_objects(tmp_path):
    # 200 objects, each with a valid picture -> cap = min(300, max(20, 30000 // 200)) = 150.
    objects = {index: (3 if index < 100 else 7) for index in range(200)}
    rows: dict[int, list] = {}
    masks: dict[int, dict] = {}
    frame_rows = []
    frame_masks = {}
    for object_id, raw_class in sorted(objects.items()):
        x1 = (object_id % 20) * 20 + 2
        y1 = (object_id // 20) * 20 + 2
        frame_rows.append((raw_class, x1, y1, x1 + 18, y1 + 18))
        frame_masks[object_id] = _box_mask(x1, y1, x1 + 18, y1 + 18, shape=(200, 400))
    rows[0] = frame_rows
    masks[0] = frame_masks
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [], "val": []}, size=(400, 200))

    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.details["maxPerObject"] == 150


# ---------------------------------------------------------------------------------------------
# Acceptance 5: the cut picture geometry.


def test_a_box_touching_the_frame_edge_is_cut_square_with_grey_outside(tmp_path):
    import cv2

    # A 20 px box in the top-left corner: the crop is 24 px (1.2 x 20) and reaches outside the frame.
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, 0, 0, 20, 20), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(0, 0, 20, 20), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)

    video = tmp_path / "source.mp4"
    _write_video(video, 1, (W, H), fill=(0, 255, 0))  # green frame so grey is distinguishable
    materialize_view_images("classification-folders", data_dir, video)

    # Object 1 is class 0 (training only). Its crop is 24x24 and grey where it leaves the frame.
    image = cv2.imread(str(data_dir / "train" / "000" / "000000_obj1.jpg"))
    assert image.shape == (24, 24, 3)
    # The crop is centred on the box (cx=10, cy=10), so it starts at -2: the top-left 2 px are outside.
    # Grey outside the frame (JPEG blocks bleed a little into the neighbouring green).
    assert np.all(np.abs(image[0, 0, :].astype(int) - 114) <= 40)
    assert np.abs(image[0:2, :, :].astype(int).mean() - 114) <= 40
    assert np.abs(image[:, 0:2, :].astype(int).mean() - 114) <= 40
    assert image[10, 10, 1] > 200  # inside the frame the green fill shows through


def test_a_2000px_box_is_stored_at_512px(tmp_path):
    import cv2

    # A 2000 px box: side = round(2000 * 1.2) = 2400, downscaled to 512 (never upscaled).
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, 0, 0, 2000, 100), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(0, 0, 2000, 100, shape=(100, 2000)), 2: _box_mask(*BOX_B, shape=(100, 2000)), 3: _box_mask(*BOX_C, shape=(100, 2000))}}
    version = _make_version(
        tmp_path, objects=objects, rows=rows, masks=masks,
        split={"seed": 7, "valShare": 0.5, "train": [0], "val": []}, size=(2000, 100),
    )
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)

    video = tmp_path / "source.mp4"
    _write_video(video, 1, (2000, 100))
    materialize_view_images("classification-folders", data_dir, video)

    image = cv2.imread(str(data_dir / "train" / "000" / "000000_obj1.jpg"))
    assert image.shape == (512, 512, 3)


# ---------------------------------------------------------------------------------------------
# Acceptance 6: determinism, the class folders and the cutting budgets.


def test_the_same_seed_gives_the_same_split_and_crops(tmp_path):
    objects = {1: 3, 2: 3, 3: 7, 4: 7}
    rows = {frame: [(3, *BOX_A), (3, *BOX_B), (7, 40, 10, 60, 30), (7, 70, 10, 90, 30)] for frame in range(6)}
    masks = {frame: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(40, 10, 60, 30), 4: _box_mask(70, 10, 90, 30)} for frame in range(6)}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 42, "valShare": 0.5, "train": [], "val": []})

    build_view("classification-folders", version, tmp_path / "a")
    build_view("classification-folders", version, tmp_path / "b")
    assert (tmp_path / "a" / "crops.json").read_bytes() == (tmp_path / "b" / "crops.json").read_bytes()
    assert (tmp_path / "a" / "split.json").read_bytes() == (tmp_path / "b" / "split.json").read_bytes()


def test_val_holds_every_class_folder(tmp_path):
    # Class 0 has a single object (training only): its val folder still exists, empty.
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)

    video = tmp_path / "source.mp4"
    _write_video(video, 1, (W, H))
    materialize_view_images("classification-folders", data_dir, video)

    assert sorted(path.name for path in (data_dir / "val").iterdir()) == ["000", "001"]
    assert sorted(path.name for path in (data_dir / "train").iterdir()) == ["000", "001"]
    assert list((data_dir / "val" / "000").iterdir()) == []  # the single-object class has no validation picture


def test_the_disk_check_stops_a_cut(tmp_path, monkeypatch):
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)
    video = tmp_path / "source.mp4"
    _write_video(video, 1, (W, H))

    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(RuntimeError, match="free disk space"):
        materialize_view_images("classification-folders", data_dir, video)


def test_the_byte_cap_stops_a_cut(tmp_path):
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)
    video = tmp_path / "source.mp4"
    _write_video(video, 1, (W, H))

    with pytest.raises(RuntimeError, match="more than the allowed"):
        materialize_view_images("classification-folders", data_dir, video, max_bytes=1)


def test_check_cancel_stops_a_cut(tmp_path):
    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [0], "val": []})
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)
    video = tmp_path / "source.mp4"
    _write_video(video, 1, (W, H))

    def cancel():
        raise RuntimeError("cancelled by the caller")

    with pytest.raises(RuntimeError, match="cancelled by the caller"):
        materialize_view_images("classification-folders", data_dir, video, check_cancel=cancel)


def test_the_deadline_stops_a_cut(tmp_path, monkeypatch):
    objects = {1: 3, 2: 7, 3: 7}
    rows = {frame: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)] for frame in range(4)}
    masks = {frame: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)} for frame in range(4)}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [], "val": []})
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)
    video = tmp_path / "source.mp4"
    _write_video(video, 4, (W, H))

    ticks = iter([0.0, 1000.0])  # started=0, then the first frame jumps past the deadline
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="deadline"):
        materialize_view_images("classification-folders", data_dir, video, deadline_seconds=0)

# ---------------------------------------------------------------------------------------------
# Fix round: class names, a tampered plan, the cut of a huge box, rows per frame.


def _built_plan(tmp_path, frames=1, names=None):
    objects = {1: 3, 2: 7, 3: 7}
    rows = {frame: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)] for frame in range(frames)}
    masks = {frame: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)} for frame in range(frames)}
    version = _make_version(
        tmp_path, objects=objects, rows=rows, masks=masks, names=names,
        split={"seed": 7, "valShare": 0.5, "train": [], "val": []},
    )
    data_dir = tmp_path / "view"
    build_view("classification-folders", version, data_dir)
    video = tmp_path / "source.mp4"
    _write_video(video, frames, (W, H))
    return data_dir, video


def test_classes_json_holds_safe_labels(tmp_path):
    data_dir, _video = _built_plan(tmp_path, names={3: "car\u202e\nx", 7: "b" * 150})
    labels = json.loads((data_dir / "classes.json").read_text(encoding="utf-8"))
    assert labels == ["carx", "b" * 100]


@pytest.mark.parametrize(
    "change",
    [
        lambda e: e.update(split="test"),
        lambda e: e.update(split="../val"),
        lambda e: e.update(classId=99),
        lambda e: e.update(classId=-1),
        lambda e: e.update(classId=True),
        lambda e: e.update(classId="0"),
        lambda e: e.update(frame=-1),
        lambda e: e.update(frame=1.5),
        lambda e: e.update(objectId="1; rm"),
        lambda e: e.update(box=[0, 0, 0]),
        lambda e: e.update(box=[0, 0, 10 ** 9]),
        lambda e: e.update(box=[0, 0]),
        lambda e: e.update(box=[0, 0, 24.5]),
        lambda e: e.update(box=[10 ** 9, 0, 24]),
        lambda e: e.pop("box"),
    ],
)
def test_a_tampered_crop_plan_is_refused_before_anything_is_cut(tmp_path, change):
    data_dir, video = _built_plan(tmp_path)
    crops = _crops(data_dir)
    change(crops[0])
    (data_dir / "crops.json").write_text(json.dumps(crops), encoding="utf-8")
    with pytest.raises(ValueError, match="crop plan"):
        materialize_view_images("classification-folders", data_dir, video)
    assert not list(data_dir.rglob("*.jpg"))


@pytest.mark.parametrize("text", ["not json", '{"a": 1}', '[1, 2]', "[null]"])
def test_a_crop_plan_that_is_not_a_list_of_entries_is_refused(tmp_path, text):
    data_dir, video = _built_plan(tmp_path)
    (data_dir / "crops.json").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="crop plan"):
        materialize_view_images("classification-folders", data_dir, video)


def test_a_bad_class_list_is_refused(tmp_path):
    data_dir, video = _built_plan(tmp_path)
    (data_dir / "classes.json").write_text(json.dumps([]), encoding="utf-8")
    with pytest.raises(ValueError, match="crop plan"):
        materialize_view_images("classification-folders", data_dir, video)


def test_the_largest_allowed_side_is_cut_without_allocating_it(tmp_path, monkeypatch):
    from cvf_core.domain import dataset_views

    sizes: list[tuple] = []
    real = np.full

    def watch(shape, *args, **kwargs):
        sizes.append(tuple(shape))
        return real(shape, *args, **kwargs)

    monkeypatch.setattr(dataset_views.np, "full", watch)
    frame = np.zeros((50, 100, 3), dtype=np.uint8)
    image = dataset_views._cut_crop(frame, [-8000, -8000, 16384])
    assert image.shape == (512, 512, 3)
    assert max(max(s) for s in sizes) <= 512
    assert image[0, 0, 0] == 114


def test_a_crop_beyond_the_frame_is_all_grey(tmp_path):
    from cvf_core.domain.dataset_views import _cut_crop

    frame = np.zeros((50, 100, 3), dtype=np.uint8)
    assert np.all(_cut_crop(frame, [500, 500, 24]) == 114)


def test_rows_beyond_the_per_frame_cap_are_counted_as_left_out(tmp_path, monkeypatch):
    from cvf_core.domain import dataset_views

    monkeypatch.setattr(dataset_views, "_MAX_ROWS_PER_FRAME", 3)
    objects = {1: 3, 2: 7, 3: 7}
    rows = {frame: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C), (7, *BOX_C)] for frame in range(4)}
    masks = {frame: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)} for frame in range(4)}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [], "val": []})
    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.details["skipped"]["noObject"] == 4  # the fourth row of each of the four frames


def test_the_recorded_padding_follows_the_side_factor(tmp_path):
    from cvf_core.domain import dataset_views

    objects = {1: 3, 2: 7, 3: 7}
    rows = {0: [(3, *BOX_A), (7, *BOX_B), (7, *BOX_C)]}
    masks = {0: {1: _box_mask(*BOX_A), 2: _box_mask(*BOX_B), 3: _box_mask(*BOX_C)}}
    version = _make_version(tmp_path, objects=objects, rows=rows, masks=masks, split={"seed": 7, "valShare": 0.5, "train": [], "val": []})
    summary = build_view("classification-folders", version, tmp_path / "view")
    assert summary.details["padding"] == round((dataset_views._CROP_SIDE_FACTOR - 1) / 2, 4)

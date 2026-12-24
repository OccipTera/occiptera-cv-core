"""The dataset views: yolo-boxes, yolo-polygons and coco-boxes built from a published version folder."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvf_core.domain import dataset_views
from cvf_core.domain.dataset_views import LAYOUTS, build_view, layout_needs, materialize_view_images
from cvf_core.domain.mask_polygons import mask_to_polygon, polygon_iou
from cvf_core.domain.training_prep import copy_version_labels, write_training_data_yaml

W, H = 100, 50
# Non-contiguous raw class ids on purpose: the views must remap them to 0 and 1.
RAW_CLASS = {1: 3, 2: 7}  # object_id -> raw class_id
NAMES = {3: "car", 7: "truck"}
BOXES = {1: (10, 10, 30, 30), 2: (50, 5, 90, 25)}  # object_id -> (x1, y1, x2, y2) in pixels
# Frame 2 has no objects at all.
SPLIT = {"seed": 7, "valShare": 0.5, "train": [0, 1], "val": [2, 3]}
SAM_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "sam_masks"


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
    name: str = "version",
) -> Path:
    """Build a synthetic version folder.

    ``objects`` maps object_id -> raw class_id; ``rows`` maps frame -> the label file's
    ``(raw class id, x1, y1, x2, y2)`` pixel boxes; ``masks`` maps frame -> object_id -> mask array
    (an object missing from the dict has no mask file).
    """
    version = tmp_path / name
    (version / "labels").mkdir(parents=True)
    (version / "masks").mkdir()
    width, height = size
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
        {"object_id": object_id, "class_id": raw_class, "class_name": NAMES.get(raw_class, f"class_{raw_class}"), "start_frame": 0}
        for object_id, raw_class in sorted(objects.items())
    ]), encoding="utf-8")
    (version / "split.json").write_text(json.dumps(split), encoding="utf-8")
    (version / "manifest.json").write_text(json.dumps({"frame": {"width": width, "height": height}}), encoding="utf-8")
    return version


def _tree(root: Path) -> dict[str, bytes]:
    """Every file under ``root`` as ``{relative posix path: bytes}``."""
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.fixture()
def version_dir(tmp_path: Path) -> Path:
    """A synthetic version: 4 frames, 2 objects with raw class ids 3 and 7, frame 2 empty."""
    rows = {frame: [(RAW_CLASS[oid], *BOXES[oid]) for oid in sorted(BOXES)] for frame in (0, 1, 3)}
    rows[2] = []
    return _make_version(
        tmp_path,
        objects=RAW_CLASS,
        rows=rows,
        masks={frame: {oid: _box_mask(*BOXES[oid]) for oid in sorted(BOXES)} for frame in (0, 1, 3)},
        split=SPLIT,
    )


def test_yolo_boxes_is_byte_identical_to_the_two_direct_calls(version_dir, tmp_path):
    data_dir = tmp_path / "view"
    # Build the same view by calling the two converters directly, then wipe and rebuild through build_view.
    copy_version_labels(version_dir, data_dir)
    write_training_data_yaml(data_dir, version_dir)
    direct = _tree(data_dir)

    shutil.rmtree(data_dir)
    summary = build_view("yolo-boxes", version_dir, data_dir)

    assert _tree(data_dir) == direct
    assert summary.label_files == 4  # every label file of the version, frame 2 empty among them
    assert summary.instances == 6  # 2 rows in each of frames 0, 1 and 3
    assert summary.mean_iou is None and summary.min_iou is None
    assert summary.left_out == {}


def test_coco_boxes_writes_both_annotation_files(version_dir, tmp_path):
    data_dir = tmp_path / "view"
    summary = build_view("coco-boxes", version_dir, data_dir)

    for split in ("train", "val"):
        payload = json.loads((data_dir / "annotations" / f"instances_{split}.json").read_text())
        assert [image["id"] for image in payload["images"]] == SPLIT[split]
        assert [image["file_name"] for image in payload["images"]] == [f"images/{split}/{frame:06d}.jpg" for frame in SPLIT[split]]
        assert len(payload["annotations"]) == (4 if split == "train" else 2)

    assert summary.label_files == 4  # the frames in the split
    assert summary.instances == 6  # the annotations across both files
    assert summary.mean_iou is None and summary.min_iou is None
    assert summary.left_out == {}


def test_a_label_row_without_a_mask_of_its_class_leaves_the_frame_out(tmp_path):
    # Object 2 (raw class 7) has a label row but no mask file: the frame is left out.
    version = _make_version(
        tmp_path,
        objects={1: 3, 2: 7},
        rows={0: [(3, 10, 10, 30, 30), (7, 50, 5, 90, 25)], 1: []},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0, 1], "val": []},
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"box-without-outline": 1}
    assert summary.label_files == 1 and summary.instances == 0
    assert not (tmp_path / "view" / "labels" / "000000.txt").exists()


def test_an_untraceable_mask_leaves_the_frame_out(tmp_path):
    # An all-zero mask traces to no polygon: the frame is left out.
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)], 1: []},
        masks={0: {1: np.zeros((H, W), dtype=np.uint8)}},
        split={"train": [0, 1], "val": []},
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"unusable-mask": 1}
    assert summary.label_files == 1 and summary.instances == 0


def test_fewer_mask_files_than_label_rows_leaves_the_frame_out(tmp_path):
    # Two objects share raw class 3 but only object 1 has a mask file: the counts differ.
    version = _make_version(
        tmp_path,
        objects={1: 3, 2: 3},
        rows={0: [(3, 10, 10, 30, 30), (3, 50, 5, 90, 25)], 1: []},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0, 1], "val": []},
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"missing-mask": 1}
    assert summary.label_files == 1 and summary.instances == 0


def test_a_frame_with_no_rows_and_no_masks_is_kept_as_an_empty_file(version_dir, tmp_path):
    summary = build_view("yolo-polygons", version_dir, tmp_path / "view")
    assert (tmp_path / "view" / "labels" / "000002.txt").read_text() == ""
    assert summary.label_files == 4  # the empty frame is counted among the kept files
    assert summary.instances == 6
    assert summary.left_out == {}


def test_the_polygon_rows_use_contiguous_class_ids(version_dir, tmp_path):
    build_view("yolo-polygons", version_dir, tmp_path / "view")
    lines = (tmp_path / "view" / "labels" / "000000.txt").read_text().splitlines()
    assert len(lines) == 2
    # Raw class ids 3 and 7 became contiguous 0 and 1, in object_id order.
    assert [int(line.split()[0]) for line in lines] == [0, 1]


def test_the_summary_reports_the_polygon_iou_of_every_kept_instance(version_dir, tmp_path):
    summary = build_view("yolo-polygons", version_dir, tmp_path / "view")
    # The box masks trace to polygons that reproduce them almost exactly.
    assert summary.min_iou is not None and summary.min_iou >= 0.99
    assert summary.mean_iou is not None and summary.mean_iou >= 0.99


def test_a_real_sam_fixture_mask_traces_to_its_polygon(tmp_path):
    mask = np.array(Image.open(SAM_FIXTURES / "small1.png").convert("L"))
    height, width = mask.shape
    ys, xs = np.where(mask > 0)
    # The label row's box is the mask's own bounding box, so the frame must be kept.
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)]},
        masks={0: {1: mask}},
        split={"train": [0], "val": []},
        size=(width, height),
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.label_files == 1 and summary.instances == 1
    assert summary.left_out == {}

    polygon = mask_to_polygon(mask, width, height)
    assert polygon is not None
    assert summary.mean_iou == pytest.approx(polygon_iou(polygon, mask))
    assert summary.min_iou == pytest.approx(polygon_iou(polygon, mask))

    parts = (tmp_path / "view" / "labels" / "000000.txt").read_text().split()
    assert parts[0] == "0"  # raw class 3 became contiguous 0
    points = [(float(parts[index]), float(parts[index + 1])) for index in range(1, len(parts), 2)]
    assert points == polygon


def test_the_process_pool_path_gives_the_same_result_as_in_process(version_dir, tmp_path, monkeypatch):
    in_process = build_view("yolo-polygons", version_dir, tmp_path / "in-process")

    # Force the pool path and prove a pool is really constructed (not a silent in-process fallback).
    constructed = []
    real_pool = dataset_views.ProcessPoolExecutor

    class CountingPool(real_pool):
        def __init__(self, *args, **kwargs):
            constructed.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(dataset_views, "ProcessPoolExecutor", CountingPool)
    monkeypatch.setattr(dataset_views, "_POOL_THRESHOLD_MASKS", 1)
    pooled = build_view("yolo-polygons", version_dir, tmp_path / "pooled")

    assert constructed == [1]
    assert pooled == in_process
    for frame in (0, 1, 3):
        assert (tmp_path / "pooled" / "labels" / f"{frame:06d}.txt").read_text() == \
            (tmp_path / "in-process" / "labels" / f"{frame:06d}.txt").read_text()


def test_layout_needs_and_the_unknown_layout_error():
    assert LAYOUTS == ("yolo-boxes", "yolo-polygons", "coco-boxes")
    assert layout_needs("yolo-boxes") == frozenset({"labels"})
    assert layout_needs("yolo-polygons") == frozenset({"labels", "masks"})
    assert layout_needs("coco-boxes") == frozenset({"labels"})
    with pytest.raises(ValueError):
        layout_needs("yolo-segmentation")
    with pytest.raises(ValueError):
        build_view("yolo-segmentation", Path("."), Path("."))


def _write_tiny_video(path: Path, frames: int = 6, size: tuple[int, int] = (64, 48)) -> None:
    import cv2

    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (width, height))
    assert writer.isOpened()
    for index in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (index * 40 % 256, 0, 0)
        writer.write(frame)
    writer.release()


def test_materialize_view_images_coco_boxes_cuts_exactly_the_listed_frames(tmp_path):
    video = tmp_path / "source.mp4"
    _write_tiny_video(video)
    version = _make_version(
        tmp_path,
        objects={1: 0},
        rows={0: [(0, 10, 10, 30, 30)], 4: [(0, 10, 10, 30, 30)]},
        masks={},
        split={"train": [0], "val": [4]},
        size=(64, 48),
    )
    data_dir = tmp_path / "view"
    build_view("coco-boxes", version, data_dir)

    written = materialize_view_images("coco-boxes", data_dir, video)
    assert written == 2
    assert (data_dir / "images" / "train" / "000000.jpg").is_file()
    assert (data_dir / "images" / "val" / "000004.jpg").is_file()
    assert not (data_dir / "images" / "train" / "000004.jpg").exists()


def test_materialize_view_images_yolo_boxes_arranges_the_published_split(tmp_path):
    video = tmp_path / "source.mp4"
    _write_tiny_video(video)
    version = _make_version(
        tmp_path,
        objects=RAW_CLASS,
        rows={frame: [(RAW_CLASS[oid], *BOXES[oid]) for oid in sorted(BOXES)] for frame in (0, 1, 2, 3)},
        masks={},
        split=SPLIT,
    )
    data_dir = tmp_path / "view"
    build_view("yolo-boxes", version, data_dir)

    written = materialize_view_images("yolo-boxes", data_dir, video)
    assert written == 4
    assert sorted(path.name for path in (data_dir / "images" / "train").iterdir()) == ["000000.jpg", "000001.jpg"]
    assert sorted(path.name for path in (data_dir / "images" / "val").iterdir()) == ["000002.jpg", "000003.jpg"]

def test_a_mask_of_another_size_than_the_frame_leaves_the_frame_out(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)], 1: []},
        masks={0: {1: _box_mask(10, 10, 30, 30, shape=(H + 10, W))}},
        split={"train": [0, 1], "val": []},
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"unusable-mask": 1}
    assert summary.label_files == 1


def test_a_polygon_below_the_iou_bar_leaves_the_frame_out(tmp_path, monkeypatch):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)], 1: []},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0, 1], "val": []},
    )
    monkeypatch.setattr(dataset_views, "polygon_iou", lambda polygon, mask: 0.84)
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"unusable-mask": 1}
    assert summary.instances == 0
    assert not (tmp_path / "view" / "labels" / "000000.txt").exists()


def test_polygons_need_the_frame_size(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0], "val": []},
    )
    (version / "manifest.json").write_text(json.dumps({"frame": {"width": 0, "height": H}}), encoding="utf-8")
    with pytest.raises(ValueError, match="frame width and height"):
        build_view("yolo-polygons", version, tmp_path / "view")


def test_polygons_fail_when_no_frame_is_kept(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: np.zeros((H, W), dtype=np.uint8)}},
        split={"train": [0], "val": []},
    )
    with pytest.raises(ValueError, match="No frame was kept"):
        build_view("yolo-polygons", version, tmp_path / "view")


def test_polygons_fail_when_every_validation_frame_is_left_out(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)], 1: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}, 1: {1: np.zeros((H, W), dtype=np.uint8)}},
        split={"train": [0], "val": [1]},
    )
    with pytest.raises(ValueError, match="Every validation frame was left out"):
        build_view("yolo-polygons", version, tmp_path / "view")


def test_polygons_work_when_the_split_has_no_validation_frames(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0], "val": []},
    )
    assert build_view("yolo-polygons", version, tmp_path / "view").label_files == 1

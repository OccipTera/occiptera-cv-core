"""The dataset views: yolo-boxes, yolo-polygons and coco-boxes built from a published version folder."""

from __future__ import annotations

import json
import shutil
import struct
import tracemalloc
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFile

from cvf_core.domain import dataset_views
from cvf_core.domain.dataset_views import (
    LAYOUTS,
    ViewSummary,
    build_view,
    layout_needs,
    materialize_view_images,
)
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


def _grid_mask(count: int, shape: tuple[int, int] = (H, W)) -> np.ndarray:
    """``count`` separate 5x5 squares on a grid with gaps, as 0/255 uint8."""
    height, width = shape
    mask = np.zeros(shape, dtype=np.uint8)
    columns = max(1, width // 40)
    for index in range(count):
        row, column = divmod(index, columns)
        y, x = row * 40, column * 40
        mask[y:y + 5, x:x + 5] = 255
    return mask


def _png_with_ihdr(width: int, height: int) -> bytes:
    """A PNG whose IHDR declares the given size, with a tiny IDAT: never decodes to that size."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00" * 10)) + chunk(b"IEND", b"")


def _row_for(mask: np.ndarray, raw_class: int) -> tuple[int, int, int, int, int]:
    """A label row whose box is the mask's own bounding box, so the frame is kept."""
    ys, xs = np.where(mask > 0)
    return (raw_class, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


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
    assert LAYOUTS == ("yolo-boxes", "yolo-polygons", "yolo-obb", "coco-boxes", "coco-segmentation", "classification-folders")
    assert layout_needs("yolo-boxes") == frozenset({"labels"})
    assert layout_needs("classification-folders") == frozenset({"labels", "masks"})
    assert layout_needs("yolo-polygons") == frozenset({"labels", "masks"})
    assert layout_needs("yolo-obb") == frozenset({"labels", "masks"})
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


def test_a_frame_whose_mask_has_500_parts_is_left_out(tmp_path):
    # The 64-part cap refuses the 500-blob mask; the other frame's box mask is kept.
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)], 1: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _grid_mask(500, shape=(1080, 1920))}, 1: {1: _box_mask(10, 10, 30, 30, shape=(1080, 1920))}},
        split={"train": [0, 1], "val": []},
        size=(1920, 1080),
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"unusable-mask": 1}
    assert summary.label_files == 1 and summary.instances == 1


def test_the_summary_counts_specks_and_multi_part_masks(tmp_path, monkeypatch):
    speckled = _box_mask(10, 10, 30, 30)
    speckled[40:42, 20:22] = 255  # a 2x2 speck, below the 16 px floor
    two_part = _box_mask(10, 10, 30, 30)
    two_part[10:30, 60:80] = 255  # a second, separate rectangle
    version = _make_version(
        tmp_path,
        objects={1: 3, 2: 7},
        rows={0: [_row_for(speckled, 3), _row_for(two_part, 7)]},
        masks={0: {1: speckled, 2: two_part}},
        split={"train": [0], "val": []},
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.parts_dropped == 1  # the speckled mask lost its speck
    assert summary.multi_part == 1  # the two-part mask kept both parts

    # The same counts through the process pool.
    monkeypatch.setattr(dataset_views, "_POOL_THRESHOLD_MASKS", 1)
    pooled = build_view("yolo-polygons", version, tmp_path / "pooled")
    assert pooled.parts_dropped == 1 and pooled.multi_part == 1


def test_a_speckled_mask_in_a_left_out_frame_counts_nothing(tmp_path):
    speckled = _box_mask(10, 10, 30, 30)
    speckled[40:42, 20:22] = 255
    version = _make_version(
        tmp_path,
        objects={1: 3, 2: 7},
        rows={0: [_row_for(speckled, 3)], 1: [_row_for(speckled, 3)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}, 1: {1: speckled, 2: np.zeros((H, W), dtype=np.uint8)}},
        split={"train": [0, 1], "val": []},
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"unusable-mask": 1}
    assert summary.parts_dropped == 0 and summary.multi_part == 0


def test_a_mask_without_a_label_row_adds_nothing_to_the_counts(tmp_path):
    # Object 2's class has no row in the frame, so its mask gives no outline and is not counted.
    speckled_two_part = _box_mask(10, 10, 30, 30)
    speckled_two_part[10:30, 60:80] = 255
    speckled_two_part[40:42, 20:22] = 255
    version = _make_version(
        tmp_path,
        objects={1: 3, 2: 7},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30), 2: speckled_two_part}},
        split={"train": [0], "val": []},
    )
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.instances == 1
    assert summary.parts_dropped == 0 and summary.multi_part == 0


def test_the_summary_counts_default_to_zero():
    summary = ViewSummary(1, 1, None, None, {})
    assert summary.parts_dropped == 0
    assert summary.multi_part == 0


@pytest.mark.parametrize("broken", ["bomb-header", "jpeg-as-png", "truncated", "rgba", "wrong-size"])
def test_a_broken_mask_file_leaves_its_frame_out(tmp_path, broken):
    # Every replacement that decodes would pass the later checks, so only the loader can refuse it.
    # The box sits on 8x8 block edges, so a JPEG of it has no ringing.
    box = (8, 8, 32, 32)
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, *box)], 1: [(3, *box)]},
        masks={0: {1: _box_mask(*box)}, 1: {1: _box_mask(*box)}},
        split={"train": [0, 1], "val": []},
    )
    path = version / "masks" / "000001_obj1.png"
    if broken == "bomb-header":
        path.write_bytes(_png_with_ihdr(20000, 20000))
    elif broken == "jpeg-as-png":
        Image.fromarray(_box_mask(*box)).save(path, format="JPEG", quality=100)
    elif broken == "truncated":
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 2])
    elif broken == "rgba":
        Image.fromarray(np.dstack([_box_mask(*box)] * 4)).save(path)
    elif broken == "wrong-size":
        Image.fromarray(_box_mask(*box, shape=(H + 1, W))).save(path)
    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {"unusable-mask": 1}
    assert summary.label_files == 1


@pytest.mark.parametrize("wrong", ["size", "mode"])
def test_a_mask_of_the_wrong_size_or_mode_is_refused_before_it_is_decoded(tmp_path, monkeypatch, wrong):
    path = tmp_path / "mask.png"
    if wrong == "size":  # well under Pillow's own bomb limit
        Image.fromarray(_box_mask(10, 10, 30, 30, shape=(2000, 2000))).save(path)
    else:
        Image.new("RGBA", (W, H), (255, 255, 255, 255)).save(path)
    monkeypatch.setattr(ImageFile.ImageFile, "load", lambda self: pytest.fail("the mask was decoded"))
    assert dataset_views._load_mask(path, W, H) is None


@pytest.mark.parametrize("mode", ["1", "P"])
def test_a_bilevel_or_palette_mask_is_accepted(tmp_path, mode):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0], "val": []},
    )
    path = version / "masks" / "000000_obj1.png"
    if mode == "1":
        image = Image.fromarray(_box_mask(10, 10, 30, 30) > 0)
    else:
        image = Image.fromarray(_box_mask(10, 10, 30, 30) // 255)
        image.putpalette([0, 0, 0, 255, 255, 255])
    image.save(path)
    with Image.open(path) as saved:
        assert saved.mode == mode

    summary = build_view("yolo-polygons", version, tmp_path / "view")
    assert summary.left_out == {}
    assert summary.instances == 1


def test_a_mask_file_over_the_size_cap_is_refused_before_it_is_opened(tmp_path, monkeypatch):
    path = tmp_path / "mask.png"
    Image.fromarray(_box_mask(10, 10, 30, 30)).save(path)
    monkeypatch.setattr(dataset_views, "_MAX_MASK_BYTES", path.stat().st_size)
    assert dataset_views._load_mask(path, W, H) is not None  # exactly at the cap

    path.write_bytes(path.read_bytes() + b"\0")  # still a readable PNG
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("the file was opened"))
    assert dataset_views._load_mask(path, W, H) is None


def test_the_size_cap_admits_an_uncompressed_mask_of_the_largest_frame():
    side = dataset_views._MAX_FRAME_DIMENSION
    # One filter byte per row, plus a tenth for the deflate and chunk overhead.
    assert dataset_views._MAX_MASK_BYTES > side * (side + 1) * 1.1


def test_a_bomb_header_mask_never_allocates_the_declared_pixels(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)], 1: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}, 1: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0, 1], "val": []},
    )
    (version / "masks" / "000001_obj1.png").write_bytes(_png_with_ihdr(20000, 20000))
    tracemalloc.start()
    try:
        summary = build_view("yolo-polygons", version, tmp_path / "view")
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    assert peak < 50 * 1024 * 1024
    assert summary.left_out == {"unusable-mask": 1}


def test_a_manifest_frame_wider_than_8192_is_refused(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30, shape=(H, 8193))}},
        split={"train": [0], "val": []},
        size=(8193, H),
    )
    with pytest.raises(ValueError, match="8192"):
        build_view("yolo-polygons", version, tmp_path / "view")


def test_a_manifest_frame_of_exactly_8192_wide_is_allowed(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30, shape=(H, 8192))}},
        split={"train": [0], "val": []},
        size=(8192, H),
    )
    assert build_view("yolo-polygons", version, tmp_path / "view").label_files == 1


# ---------------------------------------------------------------------------------------------
# yolo-obb: one rotated box (nine numbers) per mask, with the same cross-checks as yolo-polygons.


def test_the_obb_rows_are_nine_numbers_with_contiguous_class_ids(version_dir, tmp_path):
    summary = build_view("yolo-obb", version_dir, tmp_path / "view")
    lines = (tmp_path / "view" / "labels" / "000000.txt").read_text().splitlines()
    assert [int(line.split()[0]) for line in lines] == [0, 1]
    for line in lines:
        fields = line.split()
        assert len(fields) == 9
        assert all(0.0 <= float(value) <= 1.0 for value in fields[1:])
        assert all(len(value.split(".")[1]) == 6 for value in fields[1:])
    assert (tmp_path / "view" / "labels" / "000002.txt").read_text() == ""
    assert summary.label_files == 4 and summary.instances == 6 and summary.left_out == {}
    assert (tmp_path / "view" / "data.yaml").is_file()


def test_an_upright_box_mask_gives_its_own_corners_and_full_fill(tmp_path):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0], "val": []},
    )
    summary = build_view("yolo-obb", version, tmp_path / "view")
    values = [float(v) for v in (tmp_path / "view" / "labels" / "000000.txt").read_text().split()[1:]]
    xs, ys = values[0::2], values[1::2]
    assert (min(xs), max(xs)) == pytest.approx((0.1, 0.3)) and (min(ys), max(ys)) == pytest.approx((0.2, 0.6))
    assert summary.mean_fill == pytest.approx(1.0) and summary.mean_upright_fill == pytest.approx(1.0)
    assert summary.mean_iou is None and summary.min_iou is None


def test_obb_leaves_out_the_same_frames_as_the_polygon_view(tmp_path):
    missing_outline = _make_version(
        tmp_path,
        objects={1: 3, 2: 7},
        rows={0: [(3, 10, 10, 30, 30), (7, 50, 5, 90, 25)], 1: []},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0, 1], "val": []},
        name="a",
    )
    missing_mask = _make_version(
        tmp_path,
        objects={1: 3, 2: 3},
        rows={0: [(3, 10, 10, 30, 30), (3, 50, 5, 90, 25)], 1: []},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0, 1], "val": []},
        name="b",
    )
    unusable = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)], 1: []},
        masks={0: {1: np.zeros((H, W), dtype=np.uint8)}},
        split={"train": [0, 1], "val": []},
        name="c",
    )
    for version, reason in ((missing_outline, "box-without-outline"), (missing_mask, "missing-mask"), (unusable, "unusable-mask")):
        obb = build_view("yolo-obb", version, tmp_path / f"obb-{version.name}")
        polygons = build_view("yolo-polygons", version, tmp_path / f"poly-{version.name}")
        assert obb.left_out == polygons.left_out == {reason: 1}
        assert obb.label_files == polygons.label_files == 1 and obb.instances == 0


def test_the_obb_summary_counts_specks_and_multi_part_masks_and_the_fills(tmp_path, monkeypatch):
    speckled = _box_mask(10, 10, 30, 30)
    speckled[40:42, 20:22] = 255
    two_part = _box_mask(10, 10, 30, 30)
    two_part[10:30, 60:80] = 255
    version = _make_version(
        tmp_path,
        objects={1: 3, 2: 7},
        rows={0: [_row_for(speckled, 3), _row_for(two_part, 7)]},
        masks={0: {1: speckled, 2: two_part}},
        split={"train": [0], "val": []},
    )
    summary = build_view("yolo-obb", version, tmp_path / "view")
    assert summary.parts_dropped == 1 and summary.multi_part == 1
    assert summary.mean_fill is not None and summary.mean_upright_fill is not None
    assert 0.0 < summary.mean_upright_fill <= summary.mean_fill <= 1.0

    monkeypatch.setattr(dataset_views, "_POOL_THRESHOLD_MASKS", 1)
    pooled = build_view("yolo-obb", version, tmp_path / "pooled")
    assert pooled == summary
    assert _tree(tmp_path / "pooled" / "labels") == _tree(tmp_path / "view" / "labels")


def test_a_real_sam_fixture_gives_the_same_row_as_mask_to_oriented_box(tmp_path):
    from cvf_core.domain.mask_polygons import mask_to_oriented_box

    mask = np.array(Image.open(SAM_FIXTURES / "thin1.png").convert("L"))
    height, width = mask.shape
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [_row_for(mask, 3)]},
        masks={0: {1: mask}},
        split={"train": [0], "val": []},
        size=(width, height),
    )
    summary = build_view("yolo-obb", version, tmp_path / "view")
    box = mask_to_oriented_box(mask, width, height)
    parts = (tmp_path / "view" / "labels" / "000000.txt").read_text().split()
    assert parts[0] == "0"
    assert [float(v) for v in parts[1:]] == [value for corner in box.corners for value in corner]
    assert summary.parts_dropped == 1 and summary.mean_fill == pytest.approx(box.fill)


def test_the_obb_view_has_no_polygon_iou_gate(tmp_path, monkeypatch):
    version = _make_version(
        tmp_path,
        objects={1: 3},
        rows={0: [(3, 10, 10, 30, 30)]},
        masks={0: {1: _box_mask(10, 10, 30, 30)}},
        split={"train": [0], "val": []},
    )
    monkeypatch.setattr(dataset_views, "polygon_iou", lambda polygon, mask: 0.1)
    assert build_view("yolo-obb", version, tmp_path / "view").left_out == {}


def test_the_obb_view_refuses_a_frame_over_the_size_cap(tmp_path):
    version = _make_version(
        tmp_path, objects={1: 3}, rows={0: []}, masks={}, split={"train": [0], "val": []}, size=(9000, 100)
    )
    with pytest.raises(ValueError, match="yolo-obb view refuses"):
        build_view("yolo-obb", version, tmp_path / "view")


def test_the_fill_fields_default_to_none():
    summary = ViewSummary(1, 1, None, None, {})
    assert summary.mean_fill is None and summary.mean_upright_fill is None

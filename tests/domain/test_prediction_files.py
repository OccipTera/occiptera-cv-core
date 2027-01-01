"""The prediction download files: a COCO document pycocotools reads, and a YOLO zip whose rows map back."""

import io
import json
import zipfile

import pytest

pycocotools = pytest.importorskip("pycocotools")

from pycocotools.coco import COCO  # noqa: E402

from cvf_core.domain.prediction_document import ExpectedPrediction, prediction_document  # noqa: E402
from cvf_core.domain.prediction_files import coco_json, yolo_zip  # noqa: E402

PRED = "pr_0123456789abcdef"
NAMES = ["car", "bike"]
WIDTH, HEIGHT = 1920, 1080
POLYGON = [[0.1, 0.1], [0.5, 0.1], [0.5, 0.6]]


def expected(**changes):
    values = dict(prediction_id=PRED, task="detect", source="video", classes=NAMES)
    values.update(changes)
    return ExpectedPrediction(**values)


def detection(**changes):
    value = {"classId": 0, "confidence": 0.9, "box": [0.1, 0.2, 0.5, 0.6]}
    value.update(changes)
    return value


def settings(**changes):
    value = {"minConfidence": 0.25, "iou": 0.5, "maxDetections": 300, "imageSize": 640}
    value.update(changes)
    return value


def build(exp=None, **changes):
    values = dict(
        expected=exp or expected(), width=WIDTH, height=HEIGHT, settings=settings(),
        items=[{"frame": 0, "detections": [detection()]}, {"frame": 4, "detections": []},
               {"frame": 8, "detections": [detection(classId=1, confidence=0.3)]}],
        total_frames=100, stride=4,
    )
    values.update(changes)
    return prediction_document(**values)


def pixels(box):
    """A normalised 0..1 box as the pixel [x, y, w, h] the COCO file must carry."""
    x1, y1, x2, y2 = box
    return [x1 * WIDTH, y1 * HEIGHT, (x2 - x1) * WIDTH, (y2 - y1) * HEIGHT]


def rows(blob):
    """The YOLO zip's label members as {member name: [[float, ...], ...]}, one list per line."""
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        return {
            name: [[float(part) for part in line.split()] for line in archive.read(name).decode().splitlines()]
            for name in archive.namelist() if name.startswith("labels/")
        }


# --- COCO -----------------------------------------------------------------------------------------------------


def test_coco_loads_with_pycocotools_with_the_boxes_areas_and_scores(tmp_path):
    path = tmp_path / "instances.json"
    path.write_bytes(coco_json(build(), 0.0))
    coco = COCO(str(path))
    assert len(coco.imgs) == 3
    assert [image["file_name"] for image in coco.dataset["images"]] == ["000000.jpg", "000004.jpg", "000008.jpg"]
    assert {image["id"] for image in coco.dataset["images"]} == {0, 4, 8}
    assert {image["width"] for image in coco.dataset["images"]} == {WIDTH}
    assert {image["height"] for image in coco.dataset["images"]} == {HEIGHT}
    assert {cat["id"]: cat["name"] for cat in coco.dataset["categories"]} == {1: "car", 2: "bike"}

    anns = coco.loadAnns(coco.getAnnIds())
    assert len(anns) == 2
    by_frame = {ann["image_id"]: ann for ann in anns}
    assert set(by_frame) == {0, 8}
    assert by_frame[0]["bbox"] == pytest.approx(pixels([0.1, 0.2, 0.5, 0.6]))
    assert by_frame[0]["area"] == pytest.approx(0.4 * WIDTH * 0.4 * HEIGHT)
    assert by_frame[0]["score"] == 0.9
    assert by_frame[0]["category_id"] == 1 and by_frame[0]["iscrowd"] == 0
    assert by_frame[8]["category_id"] == 2 and by_frame[8]["score"] == 0.3
    assert coco.getAnnIds(imgIds=[4]) == []


def test_the_threshold_drops_the_detections_below_it_from_the_coco_file(tmp_path):
    doc = build(items=[{"frame": 0, "detections": [detection(confidence=0.9), detection(confidence=0.4),
                                                  detection(confidence=0.2)]}], total_frames=100, stride=1)
    path = tmp_path / "instances.json"
    path.write_bytes(coco_json(doc, 0.5))
    coco = COCO(str(path))
    anns = coco.loadAnns(coco.getAnnIds())
    assert [ann["score"] for ann in anns] == [0.9]
    # Every predicted frame is still an image, even the ones the threshold emptied.
    assert len(coco.imgs) == 1
    assert coco.getAnnIds(imgIds=[0]) == [anns[0]["id"]]


def test_a_segment_document_carries_one_flat_pixel_polygon(tmp_path):
    doc = build(expected(task="segment"), items=[{"frame": 0, "detections": [detection(polygon=POLYGON)]}])
    path = tmp_path / "instances.json"
    path.write_bytes(coco_json(doc, 0.0))
    coco = COCO(str(path))
    ann = coco.loadAnns(coco.getAnnIds())[0]
    assert ann["segmentation"] == [[0.1 * WIDTH, 0.1 * HEIGHT, 0.5 * WIDTH, 0.1 * HEIGHT,
                                     0.5 * WIDTH, 0.6 * HEIGHT]]
    assert ann["bbox"] == pytest.approx(pixels([0.1, 0.2, 0.5, 0.6]))


def test_a_detect_document_has_no_segmentation_key():
    assert "segmentation" not in json.loads(coco_json(build(), 0.0))["annotations"][0]


# --- the YOLO zip ------------------------------------------------------------------------------------------------


def test_the_zip_holds_only_the_class_list_and_one_file_per_predicted_frame():
    with zipfile.ZipFile(io.BytesIO(yolo_zip(build(), 0.0))) as archive:
        assert sorted(archive.namelist()) == ["classes.txt", "labels/000000.txt", "labels/000004.txt", "labels/000008.txt"]
        assert archive.read("classes.txt").decode().splitlines() == NAMES


def test_every_yolo_row_maps_back_to_its_detection():
    doc = build(items=[{"frame": 0, "detections": [detection(), detection(classId=1, confidence=0.4)]}],
                 total_frames=100, stride=1)
    found = rows(yolo_zip(doc, 0.0))["labels/000000.txt"]
    assert len(found) == 2
    for row, source in zip(found, doc["items"][0]["detections"]):
        x1, y1, x2, y2 = source["box"]
        assert row[0] == source["classId"]
        assert row[1:] == pytest.approx([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], abs=0.0001)


def test_a_segment_row_carries_the_polygon_in_normalised_values():
    doc = build(expected(task="segment"), items=[{"frame": 0, "detections": [detection(polygon=POLYGON)]}])
    row = rows(yolo_zip(doc, 0.0))["labels/000000.txt"][0]
    assert row[0] == 0
    assert row[1:] == pytest.approx([value for point in POLYGON for value in point], abs=0.0001)


def test_a_frame_the_threshold_empties_has_an_empty_label_file():
    doc = build(items=[{"frame": 0, "detections": [detection(confidence=0.9)]}, {"frame": 4, "detections": []}],
                total_frames=100, stride=4)
    found = rows(yolo_zip(doc, 0.95))
    assert found["labels/000000.txt"] == [] and found["labels/000004.txt"] == []
    with zipfile.ZipFile(io.BytesIO(yolo_zip(doc, 0.95))) as archive:
        assert archive.read("labels/000000.txt") == b""


def test_the_threshold_drops_rows_from_the_yolo_zip_too():
    doc = build(items=[{"frame": 0, "detections": [detection(confidence=0.9), detection(confidence=0.2)]}],
                total_frames=100, stride=1)
    assert len(rows(yolo_zip(doc, 0.5))["labels/000000.txt"]) == 1
    assert len(rows(yolo_zip(doc, 0.0))["labels/000000.txt"]) == 2


def test_the_zip_is_the_same_bytes_every_time():
    doc = build()
    assert yolo_zip(doc, 0.0) == yolo_zip(doc, 0.0)


# --- a document that is not one --------------------------------------------------------------------------------


@pytest.mark.parametrize("document", [None, {}, {"task": "pose"}, {"task": "detect", "classes": "car"},
                                      {"task": "detect", "classes": [], "width": 0, "height": 1, "items": []}])
def test_a_document_that_is_not_a_prediction_document_is_refused(document):
    with pytest.raises(ValueError):
        coco_json(document, 0.0)
    with pytest.raises(ValueError):
        yolo_zip(document, 0.0)


@pytest.mark.parametrize("confidence", [None, "0.5", -0.1, 1.1, float("nan")])
def test_a_confidence_threshold_outside_0_to_1_is_refused(confidence):
    with pytest.raises(ValueError):
        coco_json(build(), confidence)
    with pytest.raises(ValueError):
        yolo_zip(build(), confidence)

@pytest.mark.parametrize("build_file", [coco_json, yolo_zip])
def test_a_document_that_is_not_parsed_raises_value_error(build_file):
    segment = build(expected(task="segment"), items=[{"frame": 0, "detections": [detection(polygon=POLYGON)]}], total_frames=1, stride=1)
    del segment["items"][0]["detections"][0]["polygon"]
    with pytest.raises(ValueError):
        build_file(segment, 0.0)
    lacking = build()
    del lacking["items"][0]["detections"][0]["box"]
    with pytest.raises(ValueError):
        build_file(lacking, 0.0)
    no_frame = build()
    del no_frame["items"][0]["frame"]
    with pytest.raises(ValueError):
        build_file(no_frame, 0.0)

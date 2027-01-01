"""The shared prediction code: the runner request and the untrusted lines it writes back."""

import itertools
import json

import pytest

from cvf_core.domain import predictions as p
from cvf_core.domain.runner_protocol import PROTOCOL_VERSION

_CASES = itertools.count()  # short, stable ids for the long parameters
IMAGES = ["000001.jpg", "000002.jpg"]


def request(**changes):
    values = dict(
        predictor="ultralytics", task="detect", weights="/w/best.pt", image_dir="/w/images", images=IMAGES,
        image_size=640, confidence=0.001, iou=0.7, max_detections=100,
    )
    values.update(changes)
    return p.predict_request(**values)


def detection(**changes):
    value = {"classId": 0, "confidence": 0.9, "box": [0.1, 0.2, 0.5, 0.6]}
    value.update(changes)
    return value


_DEFAULT = object()


def line(image="000001.jpg", detections=_DEFAULT, **changes):
    value = {"image": image, "width": 1920, "height": 1080, "detections": [detection()] if detections is _DEFAULT else detections}
    value.update(changes)
    return json.dumps(value)


# --- predict_request ---------------------------------------------------------------------------------------

def test_the_request_has_exactly_the_documented_fields():
    assert request() == {
        "protocol": PROTOCOL_VERSION, "mode": "predict", "predictor": "ultralytics", "task": "detect",
        "weights": "/w/best.pt", "image_dir": "/w/images", "images": IMAGES, "image_size": 640,
        "confidence": 0.001, "iou": 0.7, "max_detections": 100, "device": "auto", "batch": 16,
    }


def test_the_request_copies_the_image_list():
    assert request()["images"] is not IMAGES


@pytest.mark.parametrize("changes", [
    {"predictor": "rfdetr"}, {"task": "pose3"}, {"weights": ""}, {"weights": 5}, {"image_dir": ""}, {"weights": "a\x00b"},
    {"images": []}, {"images": "a.jpg"}, {"images": ["a.jpg", "a.jpg"]}, {"images": ["../a.jpg"]}, {"images": ["a/b.jpg"]},
    {"images": ["a\\b.jpg"]}, {"images": [".."]}, {"images": [""]}, {"images": ["a\n.jpg"]}, {"images": [3]},
    {"images": ["x" * 101]}, {"images": [f"{i}.jpg" for i in range(p.MAX_PREDICT_IMAGES + 1)]},
    {"image_size": 31}, {"image_size": 4097}, {"image_size": True}, {"image_size": 640.0},
    {"confidence": -0.1}, {"confidence": 1.1}, {"confidence": float("nan")}, {"confidence": True}, {"iou": 2},
    {"iou": float("inf")}, {"iou": "0.5"}, {"max_detections": 0}, {"max_detections": 301}, {"max_detections": True},
    {"device": "cuda:1"}, {"device": "tpu"}, {"batch": 0}, {"batch": 257}, {"batch": False},
], ids=lambda _changes: f"case-{next(_CASES)}")
def test_the_request_refuses_a_bad_value(changes):
    with pytest.raises(ValueError, match="predict request"):
        request(**changes)


def test_the_request_accepts_the_edges():
    assert request(image_size=32, confidence=0, iou=1, max_detections=300, batch=256, device="cpu")["device"] == "cpu"
    big = [f"{i}.jpg" for i in range(p.MAX_PREDICT_IMAGES)]
    assert len(request(images=big)["images"]) == p.MAX_PREDICT_IMAGES


# --- parse_detection ---------------------------------------------------------------------------------------

def test_a_detection_is_rebuilt_with_four_decimals():
    got = p.parse_detection(detection(confidence=0.123456, box=[0.1, 0.2, 0.3333333, 0.4]), 3, "forbidden")
    assert got == {"classId": 0, "confidence": 0.1235, "box": [0.1, 0.2, 0.3333, 0.4]}


def test_unknown_keys_are_dropped():
    assert set(p.parse_detection({**detection(), "extra": 1}, 1, "forbidden")) == {"classId", "confidence", "box"}


@pytest.mark.parametrize("raw", [
    None, [], "x", {}, detection(classId=-1), detection(classId=3), detection(classId=True), detection(classId=1.0),
    detection(classId="0"), detection(confidence=1.5), detection(confidence=-0.1), detection(confidence=True),
    detection(confidence=None), detection(confidence=float("nan")), detection(box=[0.1, 0.2, 0.5]), detection(box="abcd"),
    detection(box=[0.5, 0.2, 0.1, 0.6]), detection(box=[0.1, 0.6, 0.5, 0.2]), detection(box=[0.1, 0.2, 0.5, 1.01]),
    detection(box=[-0.1, 0.2, 0.5, 0.6]), detection(box=[0.1, 0.2, 0.5, True]), detection(box=[0.1, 0.2, 0.5, None]),
    detection(box=[10 ** 400, 0, 1, 1]),
])
def test_a_bad_detection_is_refused(raw):
    assert p.parse_detection(raw, 3, "forbidden") is None


def test_a_box_with_no_area_is_allowed_unless_strict():
    flat = detection(box=[0.2, 0.2, 0.2, 0.4])
    assert p.parse_detection(flat, 1, "forbidden") is not None
    assert p.parse_detection(flat, 1, "forbidden", strict_box=True) is None


def test_the_polygon_modes():
    poly = [[0.1, 0.1], [0.5, 0.1], [0.3, 0.5]]
    with_poly = detection(polygon=poly)
    assert p.parse_detection(with_poly, 1, "required")["polygon"] == poly
    assert p.parse_detection(detection(), 1, "required") is None
    assert p.parse_detection(with_poly, 1, "forbidden") is None
    assert p.parse_detection(detection(), 1, "forbidden") is not None
    assert p.parse_detection(with_poly, 1, "optional")["polygon"] == poly
    assert "polygon" not in p.parse_detection(detection(), 1, "optional")
    assert p.parse_detection(detection(), 1, "bogus") is None


@pytest.mark.parametrize("polygon", [
    None, "x", [], [[0.1, 0.1], [0.5, 0.1]], [[0.1, 0.1]] * (p.MAX_POLYGON_POINTS + 1), [[0.1, 0.1, 0.1]] * 3,
    [[0.1, 1.5]] * 3, [[0.1, True]] * 3, [0.1, 0.2, 0.3],
])
def test_a_bad_polygon_is_refused(polygon):
    assert p.parse_detection(detection(polygon=polygon), 1, "required") is None
    assert p.parse_detection(detection(polygon=polygon), 1, "optional") is None


def test_polygon_limits_are_inclusive():
    assert p.parse_detection(detection(polygon=[[0.1, 0.1]] * p.MIN_POLYGON_POINTS), 1, "required") is not None
    assert p.parse_detection(detection(polygon=[[0.1, 0.1]] * p.MAX_POLYGON_POINTS), 1, "required") is not None


# --- parse_prediction_line ---------------------------------------------------------------------------------

def parse(raw, **kw):
    return p.parse_prediction_line(raw, kw.pop("expected", IMAGES), kw.pop("class_count", 3), kw.pop("max_detections", 100), **kw)


def test_a_good_line():
    got = parse(line())
    assert got == {"image": "000001.jpg", "width": 1920, "height": 1080, "detections": [
        {"classId": 0, "confidence": 0.9, "box": [0.1, 0.2, 0.5, 0.6]}]}
    assert parse(line(detections=[])) ["detections"] == []
    assert parse(line().encode()) == got


@pytest.mark.parametrize("raw", [
    "", "not json", "[]", "null", "5", '{"image": "000001.jpg"}', line(image="other.jpg"), line(image=3), line(width=0),
    line(height=16385), line(width=True), line(width=1.5), line(width="5"), line(detections="x"), line(detections=None),
    line(detections=[detection(classId=3)]),
    line(detections=[detection(box=[0.5, 0.1, 0.1, 0.5])]), line(detections=[detection(box=[0.1, 0.1, 1.2, 0.5])]),
    line(detections=[detection(polygon=[[0.1, 0.1]] * 3)]),
    line().replace("0.9", "NaN"), line().replace("0.9", "Infinity"), line().replace("0.9", "-Infinity"),
    '{"image": "000001.jpg", "image": "000002.jpg", "width": 1, "height": 1, "detections": []}',
    line().replace('"width": 1920', '"width": 1920, "width": 1920'),
    line()[:-1] + ', "extra": 1}', "[" * 100000,
], ids=lambda _raw: f"case-{next(_CASES)}")
def test_a_bad_line_is_refused(raw):
    assert parse(raw) is None


def test_a_box_with_no_area_after_rounding_is_dropped_not_refused():
    flat = detection(box=[0.1, 0.1, 0.1, 0.5])
    nearly = detection(box=[0.10001, 0.2, 0.10004, 0.6])
    good = detection()
    got = parse(line(detections=[flat, good, nearly, detection(box=[0.1, 0.5, 0.4, 0.5])]))
    assert got["detections"] == [{"classId": 0, "confidence": 0.9, "box": [0.1, 0.2, 0.5, 0.6]}]
    assert parse(line(detections=[flat]))["detections"] == []
    assert parse(line(detections=[flat, detection(box=[0.5, 0.1, 0.1, 0.5])])) is None


def test_a_boolean_confidence_is_refused():
    assert parse(line().replace("0.9", "true")) is None


def test_a_repeated_image_is_refused():
    assert parse(line(), seen={"000001.jpg"}) is None
    assert parse(line("000002.jpg"), seen={"000001.jpg"}) is not None


def test_too_many_detections_are_refused():
    many = [detection()] * 3
    assert parse(line(detections=many), max_detections=3) is not None
    assert parse(line(detections=many), max_detections=2) is None


def test_the_line_size_cap():
    base = len(line(detections=[]))
    pad = " " * (p.MAX_LINE_BYTES - base)
    assert len((line(detections=[]) + pad).encode()) == p.MAX_LINE_BYTES
    assert parse(line(detections=[]) + pad) is not None
    assert parse(line(detections=[]) + pad + " ") is None


def test_invalid_utf8_is_refused():
    assert parse(b'{"image": "\xff"}') is None


# --- read_prediction_file ----------------------------------------------------------------------------------

def write(tmp_path, lines, name="predictions.jsonl", newline="\n"):
    path = tmp_path / name
    path.write_bytes((newline.join(lines) + newline).encode())
    return path


def read(path, **kw):
    return p.read_prediction_file(path, kw.pop("expected", IMAGES), 3, 100, **kw)


def test_a_good_file(tmp_path):
    path = write(tmp_path, [line("000002.jpg"), line("000001.jpg", detections=[])])
    got = read(path)
    assert list(got) == ["000002.jpg", "000001.jpg"]
    assert got["000001.jpg"]["detections"] == [] and got["000002.jpg"]["width"] == 1920


def test_crlf_lines_and_no_final_newline(tmp_path):
    path = write(tmp_path, [line("000001.jpg"), line("000002.jpg")], newline="\r\n")
    assert read(path) is not None
    path.write_bytes(path.read_bytes().rstrip())
    assert read(path) is not None


@pytest.mark.parametrize("lines", [
    [line("000001.jpg")],
    [line("000001.jpg"), line("000001.jpg")],
    [line("000001.jpg"), line("000002.jpg"), line("000002.jpg")],
    [line("000001.jpg"), line("zzz.jpg")],
    [line("000001.jpg"), "", line("000002.jpg")],
    [line("000001.jpg"), "garbage"],
    [],
])
def test_a_bad_file_is_refused(tmp_path, lines):
    assert read(write(tmp_path, lines)) is None


def test_a_missing_file_or_no_expected_images(tmp_path):
    assert read(tmp_path / "nope.jsonl") is None
    assert read(write(tmp_path, [line()]), expected=[]) is None


def test_the_size_is_checked_before_reading(tmp_path, monkeypatch):
    path = write(tmp_path, [line("000001.jpg"), line("000002.jpg")])
    assert read(path, max_bytes=path.stat().st_size) is not None
    opened = []
    real_open = open
    monkeypatch.setattr("builtins.open", lambda *a, **k: opened.append(a) or real_open(*a, **k))
    assert read(path, max_bytes=path.stat().st_size - 1) is None
    assert opened == []


def test_a_sparse_300_mib_file_is_refused_without_reading_it(tmp_path):
    path = tmp_path / "big.jsonl"
    with open(path, "wb") as handle:
        handle.truncate(300 * 1024 * 1024)
    assert read(path) is None


def test_an_oversized_line_is_refused(tmp_path):
    path = tmp_path / "long.jsonl"
    path.write_bytes(b"x" * (p.MAX_LINE_BYTES + 10) + b"\n" + line("000002.jpg").encode() + b"\n")
    assert read(path) is None


def test_a_directory_is_refused(tmp_path):
    assert read(tmp_path) is None


def test_a_line_over_64_kib_plus_one_is_refused_in_a_file(tmp_path):
    padded = line("000001.jpg", detections=[]) + " " * p.MAX_LINE_BYTES
    path = write(tmp_path, [padded, line("000002.jpg")])
    assert read(path) is None

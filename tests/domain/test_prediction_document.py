"""The prediction document: a built document round-trips through the reader, and every refusal is covered."""

import json

import pytest

from cvf_core.domain import prediction_document as pd
from cvf_core.domain.prediction_document import (
    ExpectedPrediction,
    parse_prediction_document,
    prediction_document,
)

PRED = "pr_0123456789abcdef"
NAMES = ["car", "bike"]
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
    value = {"minConfidence": 0.25, "iou": 0.5, "maxDetections": 300, "imageSize": 640, "device": "cuda:0"}
    value.update(changes)
    return value


def build(exp=None, **changes):
    values = dict(
        expected=exp or expected(), width=1920, height=1080, settings=settings(),
        items=[{"frame": 0, "detections": [detection()]}, {"frame": 4, "detections": []},
               {"frame": 8, "detections": [detection(classId=1, confidence=0.3)]}],
        total_frames=100, stride=4,
    )
    values.update(changes)
    return prediction_document(**values)


def dump(doc):
    return json.dumps(doc).encode()


def size(doc):
    """The byte count the builder measures a document with."""
    return len(json.dumps(doc, separators=(",", ":")).encode())


def parse(doc, exp=None):
    return parse_prediction_document(dump(doc) if not isinstance(doc, bytes) else doc, exp or expected())


def edit(change):
    doc = build()
    change(doc)
    return doc


def test_a_built_detect_video_document_round_trips_through_the_reader():
    doc = build()
    assert parse_prediction_document(dump(doc), expected()) == doc
    assert doc["frames"] == {"total": 100, "covered": 3, "stride": 4}
    assert [row["frame"] for row in doc["items"]] == [0, 4, 8]


def test_a_built_segment_document_round_trips_and_carries_a_polygon():
    doc = build(expected(task="segment"), items=[{"frame": 0, "detections": [detection(polygon=POLYGON)]}])
    assert parse_prediction_document(dump(doc), expected(task="segment")) == doc
    assert doc["items"][0]["detections"][0]["polygon"] == POLYGON


def test_an_image_document_round_trips_as_one_frame_at_zero():
    doc = build(expected(source="image"), items=[{"frame": 0, "detections": [detection()]}], total_frames=None, stride=1)
    assert parse_prediction_document(dump(doc), expected(source="image")) == doc
    assert doc["frames"] == {"total": 1, "covered": 1, "stride": 1}


def test_the_constants():
    assert (pd.PREDICTION, pd.DOCUMENT_VERSION) == ("prediction", 1)
    assert pd.PREDICTION_TASKS == ("detect", "segment") and pd.SOURCES == ("image", "video")
    assert pd.MAX_DOCUMENT_BYTES == 8 * 1024 * 1024 and pd.MAX_BRACKETS == 1_000_000
    assert pd.MAX_FRAME_INDEX == 18000 and pd.THINNING_STEPS == (0.10, 0.25, 0.40, 0.50)


# --- the reader never raises ---------------------------------------------------------------------------------

@pytest.mark.parametrize("raw", ["{}", b"", b"not json", b"[]", b"null", b"\xff\xfe", b"[" * 10, None, 5, 5.0, ["x"], object()])
def test_anything_that_is_not_a_document_is_refused(raw):
    assert parse_prediction_document(raw, expected()) is None


@pytest.mark.parametrize("exp", [expected(task="pose"), expected(source="audio"), expected(classes=["car", "car"])])
def test_an_expected_that_cannot_describe_a_document_is_refused(exp):
    assert parse_prediction_document(dump(build()), exp) is None


def test_the_parsed_object_is_never_handed_back(monkeypatch):
    monkeypatch.setattr(json, "loads", lambda *a, **k: {"type": "prediction", "version": 1})
    assert parse_prediction_document(b"{}", expected()) is None


def test_a_document_with_extra_fields_is_read_and_the_extras_are_dropped():
    doc = edit(lambda d: (d.update(extra=1), d["settings"].update(extra=1), d["items"][0].update(extra=1)))
    got = parse(doc)
    assert got is not None and "extra" not in got and "extra" not in got["settings"] and "extra" not in got["items"][0]


@pytest.mark.parametrize("key", ["type", "version", "predictionId", "task", "source", "classes", "width", "height", "frames", "settings", "items"])
def test_a_missing_field_is_refused(key):
    assert parse(edit(lambda d: d.pop(key))) is None


# --- the two refusals that happen before json.loads ----------------------------------------------------------------

def _no_loads(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("json.loads was called")

    monkeypatch.setattr(json, "loads", boom)


def test_more_than_eight_mib_is_refused_before_json_is_called(monkeypatch):
    _no_loads(monkeypatch)
    doc = dump(build())
    padded = doc + b" " * (pd.MAX_DOCUMENT_BYTES - len(doc) + 1)
    assert len(padded) == pd.MAX_DOCUMENT_BYTES + 1
    assert parse_prediction_document(padded, expected()) is None


def test_exactly_eight_mib_is_not_refused_for_its_size():
    doc = dump(build())
    padded = doc + b" " * (pd.MAX_DOCUMENT_BYTES - len(doc))
    assert len(padded) == pd.MAX_DOCUMENT_BYTES
    assert parse_prediction_document(padded, expected()) is not None


def test_more_than_a_million_brackets_is_refused_before_json_is_called(monkeypatch):
    _no_loads(monkeypatch)
    assert parse_prediction_document(b"[" * (pd.MAX_BRACKETS + 1), expected()) is None
    assert parse_prediction_document(b"{" * (pd.MAX_BRACKETS + 1), expected()) is None


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_a_non_finite_number_is_refused(constant):
    raw = dump(build()).replace(b"0.9", constant.encode(), 1)
    assert constant.encode() in raw and parse(raw) is None


def test_a_duplicate_key_is_refused():
    raw = dump(build()).replace(b'"task": "detect"', b'"task": "detect", "task": "detect"', 1)
    assert b'"task": "detect", "task"' in raw and parse(raw) is None


# --- identity ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    lambda d: d.update(type="evaluation"), lambda d: d.update(type=None), lambda d: d.update(version=2),
    lambda d: d.update(version=True), lambda d: d.update(version="1"), lambda d: d.update(predictionId="pr_fedcba9876543210"),
    lambda d: d.update(task="segment"), lambda d: d.update(source="image"),
])
def test_a_document_for_another_prediction_is_refused(change):
    assert parse(edit(change)) is None


# --- classes ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("names", [["car", "truck"], ["bike", "car"], ["car"], ["car", "bike", "van"], ["Car", "bike"]])
def test_permuted_or_different_class_lists_are_refused(names):
    doc = build(expected(classes=names), items=[{"frame": 0, "detections": [detection()]}], total_frames=10, stride=1)
    assert parse(doc, expected()) is None


def test_duplicate_or_unclean_expected_names_are_refused():
    doc = build()
    for names in (["car", "car"], ["car", "tr\nuck"], ["car", "x" * 101], ["car", ""]):
        assert parse_prediction_document(dump(doc), expected(classes=names)) is None


def test_a_name_of_100_characters_is_fine_and_a_control_character_is_not():
    long = "x" * 100
    doc = build(expected(classes=["car", long]))
    assert parse(doc, expected(classes=["car", long]))["classes"] == ["car", long]
    assert parse(edit(lambda d: d.update(classes=["car", "tru\x07ck"])), expected(classes=["car", "tru\x07ck"])) is None


@pytest.mark.parametrize("change", [
    lambda d: d.update(classes="car"), lambda d: d.update(classes=[]), lambda d: d.update(classes=[0, 1]),
    lambda d: d.update(classes=NAMES + ["van"]),
])
def test_a_bad_class_list_is_refused(change):
    assert parse(edit(change)) is None


# --- width, height, settings --------------------------------------------------------------------------------


@pytest.mark.parametrize("change", [
    lambda d: d.update(width=0), lambda d: d.update(width=16385), lambda d: d.update(height=0),
    lambda d: d.update(height=True), lambda d: d.update(width=1920.0), lambda d: d.update(width="1920"),
])
def test_a_bad_image_size_is_refused(change):
    assert parse(edit(change)) is None


@pytest.mark.parametrize("key,value", [
    ("minConfidence", 1.1), ("minConfidence", True), ("minConfidence", "0.25"), ("iou", -0.1), ("iou", None),
    ("maxDetections", 0), ("maxDetections", 301), ("maxDetections", True), ("imageSize", 31), ("imageSize", 4097),
    ("imageSize", 640.5), ("device", ""), ("device", "x" * 33), ("device", 3), ("device", "cu\nda"),
])
def test_bad_settings_are_refused(key, value):
    assert parse(edit(lambda d: d["settings"].update({key: value}))) is None


def test_the_device_is_optional():
    doc = edit(lambda d: d["settings"].pop("device"))
    assert "device" not in parse(doc)["settings"]


# --- frames and items --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("frames", [
    {"total": 0, "covered": 3, "stride": 4}, {"total": 2, "covered": 3, "stride": 4}, {"total": True, "covered": 3, "stride": 4},
    {"total": 100, "covered": 0, "stride": 4}, {"total": 100, "covered": 2, "stride": 4}, {"total": 100, "covered": 3, "stride": 0},
    {"total": 100, "covered": 3, "stride": True}, {"total": 100, "covered": 3, "stride": 1.5}, {"total": 100, "covered": 3},
])
def test_bad_frame_counts_are_refused(frames):
    assert parse(edit(lambda d: d.update(frames=frames))) is None


@pytest.mark.parametrize("change", [
    lambda d: d.update(items=[]), lambda d: d.update(items="x"), lambda d: d.update(items=[d["items"][0]] * 2),
    lambda d: d["items"][1].update(frame=2), lambda d: d["items"][2].update(frame=4), lambda d: d["items"][0].update(frame=-1),
    lambda d: d["items"][0].update(frame=18000), lambda d: d["items"][0].update(frame=True), lambda d: d["items"][0].update(frame=1.0),
    lambda d: d["items"][0].update(frame="0"), lambda d: d["items"][0].pop("frame"),
])
def test_bad_frames_are_refused(change):
    assert parse(edit(change)) is None


def test_a_frame_of_17999_is_the_last_one_allowed():
    doc = build(items=[{"frame": 17999, "detections": []}], total_frames=18000, stride=1)
    assert parse(doc)["items"][0]["frame"] == 17999


def test_an_image_document_with_a_frame_other_than_zero_is_refused():
    doc = build(expected(source="image"), items=[{"frame": 0, "detections": []}], total_frames=None, stride=1)
    doc["items"][0]["frame"] = 1
    assert parse(doc, expected(source="image")) is None


def test_an_image_document_with_two_items_is_refused():
    doc = build(expected(source="image"), items=[{"frame": 0, "detections": []}], total_frames=None, stride=1)
    doc["items"].append({"frame": 0, "detections": []})
    assert parse(doc, expected(source="image")) is None


@pytest.mark.parametrize("change", [
    lambda d: d["items"][0]["detections"][0].update(classId=2), lambda d: d["items"][0]["detections"][0].update(classId=True),
    lambda d: d["items"][0]["detections"][0].update(classId=-1), lambda d: d["items"][0]["detections"][0].update(confidence=1.5),
    lambda d: d["items"][0]["detections"][0].update(confidence=True), lambda d: d["items"][0]["detections"][0].update(box=[0.5, 0.2, 0.1, 0.6]),
    lambda d: d["items"][0]["detections"][0].update(box=[0.1, 0.2, 1.1, 0.6]), lambda d: d["items"][0]["detections"][0].update(box=[0.1, 0.2, 0.5]),
    lambda d: d["items"][0]["detections"][0].update(polygon=POLYGON), lambda d: d["items"][0]["detections"][0].pop("box"),
    lambda d: d["items"][0]["detections"][0].update(confidence=None),
])
def test_a_bad_detection_is_refused(change):
    assert parse(edit(change)) is None


def test_a_polygon_is_required_for_a_segment_and_forbidden_for_a_detect():
    seg = expected(task="segment")
    assert parse_prediction_document(dump(build(seg, items=[{"frame": 0, "detections": [detection(polygon=POLYGON)]}])), seg) is not None
    doc = build()
    doc["items"][0]["detections"][0]["polygon"] = POLYGON
    assert parse_prediction_document(dump(doc), expected()) is None
    doc = build(seg, items=[{"frame": 0, "detections": [detection(polygon=POLYGON)]}])
    doc["items"][0]["detections"][0].pop("polygon")
    assert parse_prediction_document(dump(doc), seg) is None


def test_more_detections_than_max_detections_in_one_frame_is_refused():
    doc = build(settings=settings(maxDetections=1))
    assert parse(doc) is not None
    doc["items"][0]["detections"] = [detection(), detection(classId=1)]
    assert parse(doc) is None


# --- the builder ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("changes", [
    {"expected": expected(task="pose")}, {"expected": expected(source="audio")},
    {"expected": expected(classes=["car", "car"])}, {"expected": expected(classes=["car", "x" * 101])},
    {"width": 0}, {"width": 16385}, {"height": True}, {"settings": {"minConfidence": 0.1}},
    {"settings": settings(minConfidence=1.1)}, {"settings": settings(maxDetections=0)}, {"settings": settings(imageSize=31)},
    {"settings": settings(device=3)}, {"total_frames": None}, {"total_frames": 2}, {"stride": 0}, {"stride": 3},
    {"items": [{"frame": 2, "detections": []}, {"frame": 4, "detections": []}]},
    {"items": [{"frame": 18000, "detections": []}]}, {"items": [{"frame": 0, "detections": [detection(classId=2)]}]},
    {"items": [{"frame": 0, "detections": [detection()]}, {"frame": 0, "detections": []}]},
    {"items": [{"frame": 0, "detections": [detection(polygon=POLYGON)]}]},
])
def test_the_builder_refuses_what_the_reader_would_refuse(changes):
    with pytest.raises(ValueError):
        build(**changes)


def test_the_builder_refuses_more_detections_than_max_detections():
    with pytest.raises(ValueError):
        build(settings=settings(maxDetections=1), items=[{"frame": 0, "detections": [detection(), detection(classId=1)]}])


def test_an_image_builder_refuses_a_stride_or_a_second_frame():
    with pytest.raises(ValueError):
        build(expected(source="image"), items=[{"frame": 0, "detections": []}], stride=2)
    with pytest.raises(ValueError):
        build(expected(source="image"), items=[{"frame": 0, "detections": []}, {"frame": 0, "detections": []}])


# --- the thinning ladder --------------------------------------------------------------------------------------------


def _many(confidence, frames=40, per_frame=8):
    """``frames`` predicted frames one apart, each holding ``per_frame`` detections of one confidence."""
    return [
        {"frame": i, "detections": [detection(confidence=confidence) for _ in range(per_frame)]}
        for i in range(frames)
    ]


def test_a_document_over_the_cap_is_thinned_by_raising_min_confidence(monkeypatch):
    items = _many(0.05)
    monkeypatch.setattr(pd, "MAX_DOCUMENT_BYTES", size(build(settings=settings(minConfidence=0.01), items=items, stride=1)) - 1)
    doc = build(settings=settings(minConfidence=0.01), items=items, stride=1)
    assert doc["settings"]["minConfidence"] == 0.10
    assert all(row["detections"] == [] for row in doc["items"])
    assert parse_prediction_document(json.dumps(doc).encode(), expected()) == doc


def test_the_ladder_walks_up_to_the_last_floor_when_the_earlier_ones_are_not_enough(monkeypatch):
    items = _many(0.45, frames=100, per_frame=8)
    full = size(build(settings=settings(minConfidence=0.01), items=items, stride=1))
    empty = size(build(items=[{"frame": i, "detections": []} for i in range(100)], stride=1))
    monkeypatch.setattr(pd, "MAX_DOCUMENT_BYTES", (full + empty) // 2)
    doc = build(settings=settings(minConfidence=0.01), items=items, stride=1)
    assert doc["settings"]["minConfidence"] == 0.50
    assert all(row["detections"] == [] for row in doc["items"])
    assert parse_prediction_document(json.dumps(doc).encode(), expected()) == doc


def test_a_floor_already_reached_is_not_lowered_again(monkeypatch):
    monkeypatch.setattr(pd, "MAX_DOCUMENT_BYTES", size(build(settings=settings(minConfidence=0.50), items=_many(0.6), stride=1)) - 1)
    with pytest.raises(pd.PredictionTooLarge):
        build(settings=settings(minConfidence=0.50), items=_many(0.6), stride=1)


def test_an_impossible_document_raises_prediction_too_large(monkeypatch):
    monkeypatch.setattr(pd, "MAX_DOCUMENT_BYTES", 64)
    with pytest.raises(pd.PredictionTooLarge):
        build(items=_many(0.6, frames=100, per_frame=8), stride=1)
    assert issubclass(pd.PredictionTooLarge, Exception)


def test_thinning_keeps_every_predicted_frame_even_when_it_empties_one(monkeypatch):
    monkeypatch.setattr(pd, "MAX_DOCUMENT_BYTES", size(build(settings=settings(minConfidence=0.01), items=_many(0.05, frames=60, per_frame=4), stride=1)) - 1)
    doc = build(settings=settings(minConfidence=0.01), items=_many(0.05, frames=60, per_frame=4), stride=1)
    assert [row["frame"] for row in doc["items"]] == list(range(60))
    assert all(row["detections"] == [] for row in doc["items"])
    assert doc["frames"]["covered"] == 60


def test_a_document_under_the_cap_is_not_thinned():
    doc = build()
    assert doc["settings"]["minConfidence"] == 0.25
    assert size(doc) < pd.MAX_DOCUMENT_BYTES

def test_a_frame_at_or_past_the_total_is_refused_by_the_reader_and_the_builder():
    items = [{"frame": 17999, "detections": []}]
    doc = edit(lambda d: d.update(frames={"total": 10, "covered": 1, "stride": 1}, items=items))
    assert parse(doc) is None
    with pytest.raises(ValueError):
        build(items=items, total_frames=10, stride=1)
    with pytest.raises(ValueError):
        build(items=[{"frame": 10, "detections": []}], total_frames=10, stride=1)
    assert build(items=[{"frame": 9, "detections": []}], total_frames=10, stride=1)["items"][0]["frame"] == 9

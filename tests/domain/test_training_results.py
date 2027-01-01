import copy
import json

import numpy as np
import pytest

from cvf_core.blob.keys import training_prediction_key, training_results_key
from cvf_core.domain.catalog import load_catalog
from cvf_core.domain.training_contract import load_training_contract
from cvf_core.domain.training_results import (
    LIVE_POINTS,
    MAX_DOCUMENT_BYTES,
    MAX_EPOCH_POINTS,
    MAX_PREDICTIONS,
    confusion_matrix_document,
    crop_summary_document,
    downsample,
    epoch_point,
    metrics_series_document,
    parse_result_document,
    sample_classes_document,
    sample_masks_document,
    sample_predictions_document,
)

CONTRACT = load_training_contract()
METRICS = CONTRACT.metric_ids


def _point(epoch):
    return epoch_point(epoch, {m: 0.123456789 * (i + 1) / 10 for i, m in enumerate(METRICS)})


def _raw(doc):
    return json.dumps(doc, separators=(",", ":")).encode()


def _series(n, metrics=METRICS):
    points = [epoch_point(e, {m: 0.123456789 * (i + 1) / 10 for i, m in enumerate(metrics)}) for e in range(1, n + 1)]
    return metrics_series_document(points, {"map50": 0.9}, 7)


def test_epoch_point_rounds_drops_and_adds_legacy_key():
    point = epoch_point(3, {"trainBoxLoss": 0.123456789, "valBoxLoss": None, "map50": float("nan"), "recall": True, "precision": 1})
    assert point == {"epoch": 3, "trainBoxLoss": 0.12346, "boxLoss": 0.12346, "precision": 1.0}
    assert "boxLoss" not in epoch_point(1, {"map50": 0.5})


def test_downsample_keeps_first_and_last_twenty():
    points = [{"epoch": e} for e in range(1, 1001)]
    out = downsample(points)
    assert len(out) == LIVE_POINTS == 80
    assert out[0]["epoch"] == 1
    assert [p["epoch"] for p in out[-20:]] == list(range(981, 1001))
    epochs = [p["epoch"] for p in out]
    assert epochs == sorted(set(epochs))


def test_downsample_leaves_short_series_alone_and_checks_arguments():
    points = [{"epoch": e} for e in range(1, 51)]
    assert downsample(points) == points
    assert downsample(points) is not points
    assert len(downsample([{"epoch": e} for e in range(1, 82)])) == 80
    with pytest.raises(ValueError):
        downsample(points, limit=10, keep_last=10)


def test_document_sizes():
    detect = CONTRACT.metric_ids_for("ultralytics.detect")
    assert len(_raw(_series(1000, detect))) < 200_000
    assert len(_raw(_series(80, detect))) < 15_000
    # Segmentation, oriented boxes and classification add more numbers an epoch (this is every metric at once);
    # a full series is still far below the 2 MB limit.
    assert len(_raw(_series(1000))) < 500_000


def test_series_roundtrip_and_limit():
    doc = _series(30)
    assert all("boxLoss" not in p for p in doc["epochs"])
    assert parse_result_document(CONTRACT, "metrics-series", _raw(doc)) == doc
    with pytest.raises(ValueError):
        _series(MAX_EPOCH_POINTS + 1)


def test_matrix_roundtrip():
    doc = confusion_matrix_document(["car", "background"], [[5, 1], [2, 0]])
    assert parse_result_document(CONTRACT, "confusion-matrix", _raw(doc)) == doc
    big = confusion_matrix_document([f"c{i}" for i in range(101)], [[0] * 101 for _ in range(101)])
    assert parse_result_document(CONTRACT, "confusion-matrix", _raw(big)) is not None


def test_extra_fields_are_dropped():
    doc = {**confusion_matrix_document(["a"], [[1]]), "note": "x" * 10}
    assert "note" not in parse_result_document(CONTRACT, "confusion-matrix", _raw(doc))


def test_predictions_roundtrip_and_order():
    one = sample_predictions_document([3])
    assert parse_result_document(CONTRACT, "sample-predictions", _raw(one)) == one
    six = sample_predictions_document(list(range(1, MAX_PREDICTIONS + 1)))
    assert [item["index"] for item in six["items"]] == list(range(1, MAX_PREDICTIONS + 1))
    assert parse_result_document(CONTRACT, "sample-predictions", _raw(six)) == six
    ordered = sample_predictions_document([6, 2, 4])
    assert [item["index"] for item in ordered["items"]] == [6, 2, 4]
    assert parse_result_document(CONTRACT, "sample-predictions", _raw(ordered)) == ordered


def test_predictions_extra_fields_are_dropped():
    doc = {**sample_predictions_document([1]), "note": "x" * 10}
    assert parse_result_document(CONTRACT, "sample-predictions", _raw(doc)) == sample_predictions_document([1])
    item = {"index": 1, "file": "1.jpg", "extra": 1}
    assert parse_result_document(CONTRACT, "sample-predictions", _raw(_predictions([item]))) == sample_predictions_document([1])


def test_builder_refuses_what_the_parser_refuses():
    for bad in ([], [1] * (MAX_PREDICTIONS + 1), [1, 1], [0], [7], [-1], [True], [1.0], ["1"], [None]):
        with pytest.raises(ValueError):
            sample_predictions_document(bad)


def _mutate(doc, fn):
    fn(doc)
    return _raw(doc)


def _predictions(items):
    return {"type": "sample-predictions", "version": 1, "items": items}


def _bad_cases():
    series = _series(3)
    matrix = confusion_matrix_document(["a", "b"], [[1, 2], [3, 4]])
    yield "series", "not json", b"{nope"
    yield "series", "nan", b'{"type":"metrics-series","version":1,"epochs":[{"epoch":1,"map50":NaN}],"final":{}}'
    yield "series", "bytes", b"\xff\xfe"
    yield "series", "list", b"[]"
    yield "series", "oversized", b" " * (MAX_DOCUMENT_BYTES + 1)
    yield "series", "wrong type", _mutate(dict(series), lambda d: d.update(type="confusion-matrix"))
    yield "series", "wrong version", _mutate(dict(series), lambda d: d.update(version=2))
    yield "series", "bool version", _mutate(dict(series), lambda d: d.update(version=True))
    yield "series", "unknown metric", _mutate(_series(3), lambda d: d["epochs"][1].update(bogus=1.0))
    yield "series", "bad value", _mutate(_series(3), lambda d: d["epochs"][1].update(map50="0.5"))
    yield "series", "bool value", _mutate(_series(3), lambda d: d["epochs"][1].update(map50=True))
    yield "series", "unknown final", _mutate(_series(3), lambda d: d["final"].update(bogus=1))
    yield "series", "epoch order", _mutate(_series(3), lambda d: d["epochs"][2].update(epoch=1))
    yield "series", "too many", _raw({**_series(3), "epochs": [{"epoch": e} for e in range(1, 1002)]})
    yield "series", "bad best", _mutate(_series(3), lambda d: d.update(bestEpoch="x"))
    yield "matrix", "non-square", _mutate(dict(matrix), lambda d: d.update(matrix=[[1, 2], [3]]))
    yield "matrix", "classes mismatch", _mutate(dict(matrix), lambda d: d.update(classes=["a"]))
    yield "matrix", "oversized", _raw(confusion_matrix_document([f"c{i}" for i in range(102)], [[0] * 102 for _ in range(102)]))
    yield "matrix", "negative", _mutate(dict(matrix), lambda d: d.update(matrix=[[1, -2], [3, 4]]))
    yield "matrix", "float cell", _mutate(dict(matrix), lambda d: d.update(matrix=[[1, 2.5], [3, 4]]))
    yield "matrix", "bool cell", _mutate(dict(matrix), lambda d: d.update(matrix=[[1, True], [3, 4]]))
    yield "matrix", "long name", _mutate(dict(matrix), lambda d: d.update(classes=["a", "x" * 101]))
    yield "matrix", "name type", _mutate(dict(matrix), lambda d: d.update(classes=["a", 5]))
    yield "matrix", "empty", _mutate(dict(matrix), lambda d: d.update(classes=[], matrix=[]))
    yield "predictions", "no items", _raw({"type": "sample-predictions", "version": 1, "items": []})
    yield "predictions", "seven items", _raw(_predictions([{"index": i, "file": f"{i}.jpg"} for i in range(1, 8)]))
    yield "predictions", "repeat index", _raw(_predictions([{"index": 1, "file": "1.jpg"}, {"index": 1, "file": "1.jpg"}]))
    yield "predictions", "index 0", _raw(_predictions([{"index": 0, "file": "0.jpg"}]))
    yield "predictions", "index 7", _raw(_predictions([{"index": 7, "file": "7.jpg"}]))
    yield "predictions", "bool index", _raw(_predictions([{"index": True, "file": "1.jpg"}]))
    yield "predictions", "float index", _raw(_predictions([{"index": 1.0, "file": "1.jpg"}]))
    yield "predictions", "file mismatch", _raw(_predictions([{"index": 1, "file": "2.jpg"}]))
    yield "predictions", "missing file", _raw(_predictions([{"index": 1}]))
    yield "predictions", "non-object item", _raw(_predictions([1]))
    yield "predictions", "items not a list", _raw({"type": "sample-predictions", "version": 1, "items": {"index": 1}})


@pytest.mark.parametrize(("kind", "case", "raw"), list(_bad_cases()), ids=lambda v: v if isinstance(v, str) and len(v) < 20 else "")
def test_parse_rejects(kind, case, raw):
    doc_type = {"series": "metrics-series", "matrix": "confusion-matrix", "predictions": "sample-predictions"}[kind]
    if case == "wrong type":
        doc_type = "metrics-series"
    assert parse_result_document(CONTRACT, doc_type, raw) is None


def test_parse_rejects_unlisted_type_and_hundred_character_names_pass():
    assert parse_result_document(CONTRACT, "class-metrics", b"{}") is None
    ok = confusion_matrix_document(["x" * 100], [[1]])
    assert parse_result_document(CONTRACT, "confusion-matrix", _raw(ok)) == ok


def test_oversized_int_numbers_are_rejected_not_raised():
    huge = ("1" + "0" * 399).encode()  # 10**400: math.isfinite on it raises OverflowError
    point = b'{"type":"metrics-series","version":1,"epochs":[{"epoch":1,"map50":' + huge + b'}],"final":{}}'
    assert parse_result_document(CONTRACT, "metrics-series", point) is None
    final = b'{"type":"metrics-series","version":1,"epochs":[{"epoch":1,"map50":0.5}],"final":{"map50":' + huge + b"}}"
    assert parse_result_document(CONTRACT, "metrics-series", final) is None
    matrix = b'{"type":"confusion-matrix","version":1,"classes":["a","b"],"matrix":[[1,' + huge + b"],[3,4]]}"
    assert parse_result_document(CONTRACT, "confusion-matrix", matrix) is None


def test_matrix_cell_at_the_exact_int_limit():
    limit = 2 ** 53
    ok = confusion_matrix_document(["a", "b"], [[1, limit - 1], [3, 4]])
    assert parse_result_document(CONTRACT, "confusion-matrix", _raw(ok)) == ok
    over = confusion_matrix_document(["a", "b"], [[1, limit], [3, 4]])
    assert parse_result_document(CONTRACT, "confusion-matrix", _raw(over)) is None


def test_best_epoch_must_be_a_returned_epoch():
    assert parse_result_document(CONTRACT, "metrics-series", _raw(_series(3))) is None  # bestEpoch 7, epochs 1..3
    ok = _mutate(_series(3), lambda d: d.update(bestEpoch=2))
    assert parse_result_document(CONTRACT, "metrics-series", ok) is not None
    empty = _raw({**_series(3), "epochs": [], "bestEpoch": 1})
    assert parse_result_document(CONTRACT, "metrics-series", empty) is None


def test_deeply_nested_json_is_ignored():
    assert parse_result_document(CONTRACT, "metrics-series", b"[" * 100000 + b"]" * 100000) is None


def test_results_key():
    assert training_results_key("run1", "metrics-series") == "run1/results/metrics-series.json"
    assert training_results_key("run1", "confusion-matrix") == "run1/results/confusion-matrix.json"
    assert training_results_key("run1", "sample-predictions") == "run1/results/sample-predictions.json"
    for bad in ("class-metrics", "../x", ""):
        with pytest.raises(ValueError):
            training_results_key("run1", bad)
    for run in ("", "a/b", "..", "a\\b"):
        with pytest.raises(ValueError):
            training_results_key(run, "metrics-series")


def test_prediction_key():
    assert training_prediction_key("run1", 1) == "run1/results/predictions/1.jpg"
    assert training_prediction_key("run1", MAX_PREDICTIONS) == f"run1/results/predictions/{MAX_PREDICTIONS}.jpg"
    for run in ("", "a/b", "..", "a\\b"):
        with pytest.raises(ValueError):
            training_prediction_key(run, 1)
    for index in (0, 7, -1, True, 1.0, "1"):
        with pytest.raises(ValueError):
            training_prediction_key("run1", index)


def test_catalog_models_have_families():
    catalog = load_catalog()
    assert {m.family for m in catalog.training_models} == {
        "ultralytics.detect", "ultralytics.segment", "ultralytics.obb", "rfdetr.detect", "rfdetr.segment", "ultralytics.classify", "timm.classify",
    }
    assert catalog.training_model("yolov8n").id == "yolov8n"
    assert catalog.training_model("nope") is None
    assert catalog.training_model(None) is None


# ---------------------------------------------------------------------------------------------
# sample-masks
# ---------------------------------------------------------------------------------------------

def _detection(**over):
    base = {
        "classId": 0, "confidence": 0.9, "box": [0.1, 0.2, 0.5, 0.8],
        "polygon": [[0.1, 0.2], [0.5, 0.2], [0.3, 0.8]],
    }
    return {**base, **over}


def _item(index=1, detections=None):
    return {"index": index, "width": 1920, "height": 1080, "detections": [_detection()] if detections is None else detections}


def _masks(classes=("person", "forklift"), items=None):
    return {
        "type": "sample-masks", "version": 1, "classes": list(classes),
        "items": [_item()] if items is None else items,
    }


def _parse_masks(doc):
    return parse_result_document(CONTRACT, "sample-masks", _raw(doc))


def test_a_valid_sample_masks_document_is_accepted_and_the_builder_matches():
    built = sample_masks_document(["person", "forklift"], [_item(1), _item(2, [])])
    assert built["type"] == "sample-masks" and built["version"] == 1
    assert _parse_masks(built) == built
    assert _parse_masks(_masks()) == _masks()
    assert CONTRACT.document_type("sample-masks").title == "Sample predictions"


def test_sample_masks_round_to_four_decimals_and_drop_unknown_keys():
    doc = _masks(items=[_item(1, [_detection(confidence=0.912345, polygon=[[0.123456, 0.2], [0.5, 0.2], [0.3, 0.80004]], extra=1)])])
    doc["note"] = "x"
    parsed = _parse_masks(doc)
    assert parsed["items"][0]["detections"][0]["confidence"] == 0.9123
    assert parsed["items"][0]["detections"][0]["polygon"][0] == [0.1235, 0.2]
    assert parsed["items"][0]["detections"][0]["polygon"][2] == [0.3, 0.8]
    assert "note" not in parsed and "extra" not in parsed["items"][0]["detections"][0]


def _bad_masks():
    many = [_detection() for _ in range(51)]
    yield "51 detections", _masks(items=[_item(1, many)])
    yield "7 items", _masks(items=[_item(i) for i in range(1, 8)])
    yield "no items", _masks(items=[])
    yield "duplicate index", _masks(items=[_item(1), _item(1)])
    yield "index 0", _masks(items=[_item(0)])
    yield "index 7", _masks(items=[_item(7)])
    yield "bool index", _masks(items=[_item(True)])
    yield "2 point polygon", _masks(items=[_item(1, [_detection(polygon=[[0.1, 0.1], [0.2, 0.2]])])])
    yield "201 point polygon", _masks(items=[_item(1, [_detection(polygon=[[0.1, 0.1]] * 201)])])
    yield "x above 1", _masks(items=[_item(1, [_detection(polygon=[[1.1, 0.1], [0.2, 0.2], [0.3, 0.3]])])])
    yield "y below 0", _masks(items=[_item(1, [_detection(polygon=[[0.1, -0.1], [0.2, 0.2], [0.3, 0.3]])])])
    yield "point of three", _masks(items=[_item(1, [_detection(polygon=[[0.1, 0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])])])
    yield "box out of range", _masks(items=[_item(1, [_detection(box=[0.1, 0.2, 0.5, 1.5])])])
    yield "box reversed", _masks(items=[_item(1, [_detection(box=[0.6, 0.2, 0.5, 0.8])])])
    yield "box of three", _masks(items=[_item(1, [_detection(box=[0.1, 0.2, 0.5])])])
    yield "confidence above 1", _masks(items=[_item(1, [_detection(confidence=1.01)])])
    yield "confidence below 0", _masks(items=[_item(1, [_detection(confidence=-0.1)])])
    yield "confidence text", _masks(items=[_item(1, [_detection(confidence="0.9")])])
    yield "classId outside classes", _masks(items=[_item(1, [_detection(classId=2)])])
    yield "negative classId", _masks(items=[_item(1, [_detection(classId=-1)])])
    yield "bool classId", _masks(items=[_item(1, [_detection(classId=True)])])
    yield "101 class names", _masks(classes=[f"c{i}" for i in range(101)])
    yield "no class names", _masks(classes=[])
    yield "empty class name", _masks(classes=["person", ""])
    yield "101 character class name", _masks(classes=["x" * 101])
    yield "class name not text", _masks(classes=[5])
    yield "no width", _masks(items=[{"index": 1, "height": 1080, "detections": []}])
    yield "zero height", _masks(items=[{"index": 1, "width": 10, "height": 0, "detections": []}])
    yield "detections not a list", _masks(items=[{"index": 1, "width": 10, "height": 10, "detections": {}}])
    yield "wrong type", {**_masks(), "type": "sample-predictions"}
    yield "wrong version", {**_masks(), "version": 2}


@pytest.mark.parametrize(("case", "doc"), list(_bad_masks()), ids=[c for c, _ in _bad_masks()])
def test_sample_masks_that_break_a_limit_are_ignored(case, doc):
    assert _parse_masks(doc) is None


def test_sample_masks_at_their_limits_are_accepted():
    full = _masks(
        classes=[f"{i:0100d}" for i in range(100)],
        items=[_item(i, [_detection(classId=99, polygon=[[0.5, 0.5]] * 200) for _ in range(50)]) for i in range(1, 7)],
    )
    raw = _raw(full)
    assert len(raw) < MAX_DOCUMENT_BYTES
    assert parse_result_document(CONTRACT, "sample-masks", raw) is not None
    edge = _masks(items=[_item(1, [_detection(polygon=[[0, 0], [1, 0], [1, 1]], box=[0, 0, 1, 1], confidence=1)])])
    assert _parse_masks(edge) == edge


def test_sample_masks_over_two_megabytes_are_ignored():
    doc = _masks()
    raw = _raw(doc)
    padded = raw[:-1] + b',"pad":"' + b"x" * MAX_DOCUMENT_BYTES + b'"}'
    assert parse_result_document(CONTRACT, "sample-masks", padded) is None
    assert parse_result_document(CONTRACT, "sample-masks", b"not json") is None
    assert parse_result_document(CONTRACT, "sample-masks", b'{"type":"sample-masks","version":1,"classes":["a"],"items":NaN}') is None


def test_the_builder_refuses_what_the_parser_would():
    with pytest.raises(ValueError, match="sample masks hold"):
        sample_masks_document(["person"], [_item(1, [_detection(classId=3)])])
    with pytest.raises(ValueError, match="sample masks hold"):
        sample_masks_document(["person"], [_item(1), _item(1)])
    with pytest.raises(ValueError, match="sample masks hold"):
        sample_masks_document(["person"], [])


# ---------------------------------------------------------------------------------------------
# Classification documents: crop-summary and sample-classes
# ---------------------------------------------------------------------------------------------

CLASSES = ["car", "bus", "truck"]
DETAILS = {
    "padding": 0.1, "shape": "square", "minSide": 16, "maxPerObject": 40, "splitBy": "object",
    "perClass": [
        {"classId": 0, "trainPictures": 120, "valPictures": 30, "trainObjects": 6, "valObjects": 2},
        {"classId": 1, "trainPictures": 60, "valPictures": 0, "trainObjects": 3, "valObjects": 0},
    ],
    "skipped": {"tooSmall": 4, "degenerate": 1, "noObject": 0},
    "thinned": 12,
    "classesWithoutValidation": [1],
}
GUESSES = [{
    "index": 1, "trueClassId": 0,
    "top": [{"classId": 0, "confidence": 0.91234567}, {"classId": 2, "confidence": 0.05}, {"classId": 1, "confidence": 0.01}],
}]


def _crop(**change):
    doc = copy.deepcopy(DETAILS)
    doc.update(change)
    return doc


def test_a_crop_summary_round_trips_through_its_parser():
    doc = crop_summary_document(CLASSES, DETAILS)
    assert doc["type"] == "crop-summary" and doc["version"] == 1 and doc["classes"] == CLASSES
    assert parse_result_document(CONTRACT, "crop-summary", _raw(doc)) == doc


def test_a_crop_summary_cleans_class_names_and_accepts_numpy_numbers():
    details = _crop(minSide=np.int64(16), padding=np.float64(0.25), thinned=np.int32(3))
    doc = crop_summary_document([np.str_("car"), "bu\u202es\n", ""], details)
    assert doc["classes"] == ["car", "bus", "?"] and doc["minSide"] == 16 and doc["padding"] == 0.25
    assert type(doc["minSide"]) is int and type(doc["padding"]) is float
    assert parse_result_document(CONTRACT, "crop-summary", _raw(doc)) == doc


def _break(key, value):
    return {**_crop(), key: value}


@pytest.mark.parametrize(
    "bad",
    [
        _break("perClass", [{**DETAILS["perClass"][0], "trainPictures": -1}]),
        _break("perClass", [{**DETAILS["perClass"][0], "classId": 9}]),
        _break("perClass", [DETAILS["perClass"][0], DETAILS["perClass"][0]]),
        _break("perClass", [{**DETAILS["perClass"][0], "valObjects": 2 ** 31}]),
        _break("perClass", [{**DETAILS["perClass"][0], "valObjects": True}]),
        _break("shape", "circle"),
        _break("splitBy", "frame"),
        _break("padding", 0.51),
        _break("padding", -0.1),
        _break("padding", float("nan")),
        _break("minSide", 0),
        _break("minSide", 4097),
        _break("maxPerObject", 0),
        _break("maxPerObject", 100001),
        _break("thinned", -1),
        _break("skipped", {"tooSmall": 1, "degenerate": 0}),
        _break("skipped", {"tooSmall": -1, "degenerate": 0, "noObject": 0}),
        _break("classesWithoutValidation", [3]),
        _break("classesWithoutValidation", [1, 1]),
    ],
)
def test_a_crop_summary_that_breaks_a_limit_is_refused(bad):
    with pytest.raises(ValueError):
        crop_summary_document(CLASSES, bad)
    raw = _raw({"type": "crop-summary", "version": 1, "classes": CLASSES, **bad})
    assert parse_result_document(CONTRACT, "crop-summary", raw) is None


def test_a_crop_summary_with_101_classes_or_none_is_refused():
    with pytest.raises(ValueError):
        crop_summary_document([f"c{i}" for i in range(101)], _crop(perClass=[], classesWithoutValidation=[]))
    with pytest.raises(ValueError):
        crop_summary_document([], _crop(perClass=[], classesWithoutValidation=[]))
    assert len(crop_summary_document([f"c{i}" for i in range(100)], _crop())["classes"]) == 100
    raw = _raw({"type": "crop-summary", "version": 1, "classes": ["x"] * 101, **_crop()})
    assert parse_result_document(CONTRACT, "crop-summary", raw) is None


def test_a_crop_summary_is_ignored_with_a_missing_key_or_the_wrong_type():
    doc = crop_summary_document(CLASSES, DETAILS)
    for key in ("padding", "perClass", "skipped", "thinned", "classesWithoutValidation", "minSide"):
        broken = {k: v for k, v in doc.items() if k != key}
        assert parse_result_document(CONTRACT, "crop-summary", _raw(broken)) is None
    assert parse_result_document(CONTRACT, "sample-classes", _raw(doc)) is None


def test_a_crop_summary_drops_unknown_keys_when_read():
    doc = crop_summary_document(CLASSES, DETAILS)
    assert parse_result_document(CONTRACT, "crop-summary", _raw({**doc, "extra": 1})) == doc


def test_sample_classes_round_trip_and_round_to_four_decimals():
    doc = sample_classes_document(CLASSES, GUESSES)
    assert doc["items"][0]["top"][0] == {"classId": 0, "confidence": 0.9123}
    assert parse_result_document(CONTRACT, "sample-classes", _raw(doc)) == doc


def test_sample_classes_accept_numpy_values_and_clean_names():
    items = [{"index": np.int64(2), "trueClassId": np.int64(1), "top": [{"classId": np.int64(1), "confidence": np.float32(0.5)}]}]
    doc = sample_classes_document([np.str_("a"), "b\x00"], items)
    assert doc["classes"] == ["a", "b"] and doc["items"][0]["top"][0]["confidence"] == 0.5
    assert parse_result_document(CONTRACT, "sample-classes", _raw(doc)) == doc


def _guess_item(**change):
    return {**copy.deepcopy(GUESSES[0]), **change}


@pytest.mark.parametrize(
    "items",
    [
        [],
        [_guess_item(), _guess_item()],
        [_guess_item(index=0)],
        [_guess_item(index=7)],
        [_guess_item(trueClassId=3)],
        [_guess_item(trueClassId=-1)],
        [_guess_item(top=[])],
        [_guess_item(top=[{"classId": 0, "confidence": 0.4}] * 4)],
        [_guess_item(top=[{"classId": 0, "confidence": 1.5}])],
        [_guess_item(top=[{"classId": 0, "confidence": -0.1}])],
        [_guess_item(top=[{"classId": 0, "confidence": float("nan")}])],
        [_guess_item(top=[{"classId": 5, "confidence": 0.4}])],
        [_guess_item(top=[{"classId": 0}])],
        [_guess_item(index=True)],
        ["x"],
    ],
)
def test_sample_classes_that_break_a_limit_are_refused(items):
    with pytest.raises(ValueError):
        sample_classes_document(CLASSES, items)
    raw = _raw({"type": "sample-classes", "version": 1, "classes": CLASSES, "items": items})
    assert parse_result_document(CONTRACT, "sample-classes", raw) is None


def test_sample_classes_hold_at_most_six_items():
    six = [_guess_item(index=i) for i in range(1, 7)]
    assert len(sample_classes_document(CLASSES, six)["items"]) == 6
    with pytest.raises(ValueError):
        sample_classes_document(CLASSES, six + [_guess_item(index=7)])


def test_the_new_documents_have_result_keys():
    assert training_results_key("run1", "crop-summary") == "run1/results/crop-summary.json"
    assert training_results_key("run1", "sample-classes") == "run1/results/sample-classes.json"


# ---------------------------------------------------------------------------------------------
# Class names must already be what safe_class_label writes
# ---------------------------------------------------------------------------------------------

UNSAFE_NAMES = ["car\u202e", "a\nb", "x" * 101, "a\x00b", "  padded ", "e\u0301"]


def test_the_matrix_and_mask_builders_clean_class_names():
    doc = confusion_matrix_document(["car\u202e", "a\nb", "x" * 101], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert doc["classes"] == ["car", "ab", "x" * 100]
    assert parse_result_document(CONTRACT, "confusion-matrix", _raw(doc)) == doc
    masks = sample_masks_document(["car\u202e"], [{"index": 1, "width": 10, "height": 10, "detections": []}])
    assert masks["classes"] == ["car"]
    assert parse_result_document(CONTRACT, "sample-masks", _raw(masks)) == masks


@pytest.mark.parametrize("name", UNSAFE_NAMES)
def test_the_parsers_refuse_names_that_are_not_clean(name):
    matrix = {"type": "confusion-matrix", "version": 1, "classes": [name], "matrix": [[1]]}
    masks = {"type": "sample-masks", "version": 1, "classes": [name], "items": [{"index": 1, "width": 10, "height": 10, "detections": []}]}
    summary = {"type": "crop-summary", "version": 1, "classes": [name], **_crop(perClass=[], classesWithoutValidation=[])}
    classes = {"type": "sample-classes", "version": 1, "classes": [name], "items": [_guess_item(top=[{"classId": 0, "confidence": 0.5}], trueClassId=0)]}
    for kind, doc in (("confusion-matrix", matrix), ("sample-masks", masks), ("crop-summary", summary), ("sample-classes", classes)):
        assert parse_result_document(CONTRACT, kind, _raw(doc)) is None, kind

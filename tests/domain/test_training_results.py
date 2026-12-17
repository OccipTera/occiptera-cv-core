import json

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
    downsample,
    epoch_point,
    metrics_series_document,
    parse_result_document,
    sample_predictions_document,
)

CONTRACT = load_training_contract()
METRICS = CONTRACT.metric_ids


def _point(epoch):
    return epoch_point(epoch, {m: 0.123456789 * (i + 1) / 10 for i, m in enumerate(METRICS)})


def _raw(doc):
    return json.dumps(doc, separators=(",", ":")).encode()


def _series(n):
    points = [_point(e) for e in range(1, n + 1)]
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
    assert len(_raw(_series(1000))) < 200_000
    assert len(_raw(_series(80))) < 15_000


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
    assert all(m.family == "ultralytics.detect" for m in catalog.training_models)
    assert catalog.training_model("yolov8n").id == "yolov8n"
    assert catalog.training_model("nope") is None
    assert catalog.training_model(None) is None

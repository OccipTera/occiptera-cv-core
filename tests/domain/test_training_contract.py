from pathlib import Path

import pytest

from cvf_core.domain.training_contract import (
    load_training_contract,
    parse_training_contract,
    resolve_parameters,
    validate_parameters,
)

DETECT = "ultralytics.detect"
CLASSIFY = "example.classify"
TWO = (Path(__file__).with_name("training_contract_two_families.yaml")).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def contract():
    return load_training_contract()


@pytest.fixture(scope="module")
def two():
    return parse_training_contract(TWO)


def test_shipped_contract_is_consistent(contract):
    assert contract.version == 1
    parameter_ids = {p.id for p in contract.parameters}
    metric_ids = set(contract.metric_ids)
    supported = {p.id for p in contract.parameters_for(DETECT)}
    assert parameter_ids == supported == {"epochs", "batchSize", "imageSize", "learningRate", "augmentation", "patience"}
    for preset in contract.presets:
        assert set(preset.values) <= supported
        assert validate_parameters(contract, DETECT, preset.values) == preset.values
    assert {m.id for m in contract.metrics_for(DETECT)} == metric_ids
    for chart in contract.charts:
        names = list(chart.metrics) + [m for v in chart.views for m in v.metrics]
        assert names and set(names) <= metric_ids
    assert set(contract.tiles) <= metric_ids and contract.best in metric_ids
    assert contract.default_preset.id == "balanced"
    assert contract.document_type_ids == ("metrics-series", "confusion-matrix", "sample-predictions")
    legacy = {p.id: p.legacy_key for p in contract.parameters if p.legacy_key}
    assert legacy == {"epochs": "epochs", "batchSize": "batchSize", "imageSize": "imgsz"}


def test_as_json_is_camel_case(contract):
    doc = contract.as_json()
    assert set(doc) == {"version", "families", "parameters", "presets", "metrics", "best", "charts", "tiles", "documents"}
    image = next(p for p in doc["parameters"] if p["id"] == "imageSize")
    assert image["legacyKey"] == "imgsz" and image["step"] == 32
    assert next(p for p in doc["presets"] if p["id"] == "fast")["relativeTime"] == 0.4
    assert next(m for m in doc["metrics"] if m["id"] == "map50")["bands"] == {"good": 0.8, "fair": 0.6}
    loss = next(c for c in doc["charts"] if c["id"] == "loss")
    assert loss["overfitting"] is True and loss["views"][0]["metrics"] == ["trainBoxLoss", "valBoxLoss"]
    assert next(c for c in doc["charts"] if c["id"] == "accuracy")["y"] == [0, 1]


def test_second_family_loads_and_each_family_has_its_own_parameters(two):
    assert validate_parameters(two, DETECT, {"epochs": 5, "mosaic": "off"}) == {"epochs": 5, "mosaic": "off"}
    assert validate_parameters(two, CLASSIFY, {"epochs": 5, "backbone": "large"}) == {"epochs": 5, "backbone": "large"}
    with pytest.raises(ValueError, match="backbone"):
        validate_parameters(two, DETECT, {"backbone": "small"})
    with pytest.raises(ValueError, match="mosaic"):
        validate_parameters(two, CLASSIFY, {"mosaic": "on"})
    assert [m.id for m in two.metrics_for(DETECT)] == ["loss"]
    assert [m.id for m in two.metrics_for(CLASSIFY)] == ["loss", "top1"]


def test_second_family_presets_use_overrides(two):
    assert resolve_parameters(two, DETECT, "quick", {}) == ({"epochs": 5, "mosaic": "off"}, False)
    assert resolve_parameters(two, CLASSIFY, "quick", {}) == ({"epochs": 8, "backbone": "small"}, False)


def test_validate_unknown_family(contract):
    with pytest.raises(ValueError, match="family"):
        validate_parameters(contract, "nope", {})


def test_resolve_without_preset_is_todays_defaults(contract):
    assert resolve_parameters(contract, DETECT, None, {}) == ({"epochs": 50, "batchSize": 16, "imageSize": 640}, False)
    assert resolve_parameters(contract, DETECT, None, None)[0] == {"epochs": 50, "batchSize": 16, "imageSize": 640}
    resolved, changed = resolve_parameters(contract, DETECT, None, {"epochs": 10})
    assert resolved == {"epochs": 10, "batchSize": 16, "imageSize": 640} and changed is False


def test_resolve_fast_and_changed(contract):
    fast = {"epochs": 20, "batchSize": 16, "imageSize": 640, "learningRate": "auto", "augmentation": "light", "patience": 10}
    assert resolve_parameters(contract, DETECT, "fast", {}) == (fast, False)
    assert resolve_parameters(contract, DETECT, "fast", {"epochs": 20}) == (fast, False)
    resolved, changed = resolve_parameters(contract, DETECT, "fast", {"epochs": 25})
    assert changed is True and resolved == {**fast, "epochs": 25}


def test_resolve_refuses_unknown_preset_and_keeps_unsupported_values_for_validation(contract):
    with pytest.raises(ValueError, match="preset"):
        resolve_parameters(contract, DETECT, "huge", {})
    resolved, _ = resolve_parameters(contract, DETECT, "fast", {"bogus": 1})
    with pytest.raises(ValueError, match="bogus"):
        validate_parameters(contract, DETECT, resolved)


@pytest.mark.parametrize(
    ("values", "name"),
    [
        ({"bogus": 1}, "bogus"),
        ({"epochs": 0}, "epochs"),
        ({"epochs": 1001}, "epochs"),
        ({"imageSize": 650}, "imageSize"),
        ({"learningRate": 0.2}, "learningRate"),
        ({"augmentation": "extreme"}, "augmentation"),
        ({"patience": True}, "patience"),
    ],
)
def test_validate_refuses_naming_the_parameter(contract, values, name):
    with pytest.raises(ValueError, match=name):
        validate_parameters(contract, DETECT, values)


@pytest.mark.parametrize(
    "values",
    [{"epochs": 1}, {"epochs": 1000}, {"imageSize": 32}, {"imageSize": 2048}, {"learningRate": "auto"},
     {"learningRate": 0.01}, {"learningRate": 1e-4}, {"patience": 0}, {"batchSize": 256}, {"augmentation": "off"}],
)
def test_validate_accepts_edges(contract, values):
    assert validate_parameters(contract, DETECT, values) == values


@pytest.mark.parametrize(
    "values",
    [{"epochs": 1.5}, {"epochs": "10"}, {"epochs": None}, {"learningRate": "fast"}, {"learningRate": True},
     {"learningRate": float("nan")}, {"batchSize": 0}, {"augmentation": 1}, {"patience": 301}],
)
def test_validate_refuses_wrong_types_and_ranges(contract, values):
    with pytest.raises(ValueError):
        validate_parameters(contract, DETECT, values)


def test_validate_refuses_oversized_numbers_without_raising(contract):
    with pytest.raises(ValueError, match="learningRate"):
        validate_parameters(contract, DETECT, {"learningRate": 10 ** 400})
    with pytest.raises(ValueError, match="learningRate"):
        validate_parameters(contract, DETECT, {"learningRate": 1e300})
    with pytest.raises(ValueError, match="epochs"):
        validate_parameters(contract, DETECT, {"epochs": 10 ** 400})


def _edit(old, new, count=1):
    assert old in TWO
    return TWO.replace(old, new, count)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (_edit("families: [example.classify]\npresets", "families: [mystery]\npresets"), "mystery"),
        (_edit("values: {epochs: 5,", "values: {epochs: 500,"), "epochs"),
        (_edit("values: {epochs: 5,", "values: {nope: 5, epochs: 5,"), "nope"),
        (_edit("tiles: [top1]", "tiles: [ghost]"), "ghost"),
        (_edit("best: loss", "best: ghost"), "ghost"),
        (_edit("metrics: [loss]}", "metrics: [ghost]}"), "ghost"),
        (_edit("- id: mosaic", "- id: epochs"), "duplicate"),
        (_edit("overrides: {example.classify: {epochs: 8}}", "overrides: {example.classify: {mosaic: 'on'}}"), "mosaic"),
        (_edit("overrides: {example.classify: {epochs: 8}}", "overrides: {unknown.family: {epochs: 8}}"), "unknown.family"),
        (_edit("    default: true\n", ""), "default"),
        (_edit("default: 10", "default: 1000"), "default"),
        (_edit("type: int", "type: text"), "type"),
        ("version: 2\n", "version"),
    ],
)
def test_inconsistent_contract_is_refused(text, message):
    with pytest.raises(ValueError, match=message):
        parse_training_contract(text)


def test_overfitting_chart_needs_train_and_validation_metrics():
    text = _edit("{id: loss, title: Loss, help: Falls., y: auto, metrics: [loss]}",
                 "{id: loss, title: Loss, help: Falls., y: auto, overfitting: true, metrics: [loss]}")
    with pytest.raises(ValueError, match="overfitting"):
        parse_training_contract(text)

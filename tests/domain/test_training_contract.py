import json
import re
from pathlib import Path

import pytest
import yaml
from detect_filter import contract_for_family

from cvf_core.domain.training_contract import (
    KNOWN_LAYOUTS,
    load_training_contract,
    parse_training_contract,
    resolve_parameters,
    validate_parameters,
)

DETECT = "ultralytics.detect"
OBB = "ultralytics.obb"
SEGMENT = "ultralytics.segment"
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
    assert set(contract.metric_ids_for(DETECT)) == {
        "trainBoxLoss", "valBoxLoss", "trainClsLoss", "valClsLoss", "precision", "recall", "map50", "map5095",
    }
    classify_only = {"trainLoss", "valLoss", "top1Accuracy", "top5Accuracy"}
    assert set(contract.metric_ids_for(SEGMENT)) == metric_ids - {"trainAngleLoss", "valAngleLoss"} - classify_only
    assert set(contract.metric_ids_for(OBB)) == set(contract.metric_ids_for(DETECT)) | {"trainAngleLoss", "valAngleLoss"}
    assert {p.id for p in contract.parameters_for(OBB)} == supported
    for chart in contract.charts:
        names = list(chart.metrics) + [m for v in chart.views for m in v.metrics]
        assert names and set(names) <= metric_ids
    assert set(contract.tiles) <= metric_ids and contract.best in metric_ids
    assert contract.default_preset.id == "balanced"
    assert contract.document_type_ids == (
        "metrics-series", "confusion-matrix", "sample-predictions", "sample-masks", "crop-summary", "sample-classes",
    )
    legacy = {p.id: p.legacy_key for p in contract.parameters if p.legacy_key}
    assert legacy == {"epochs": "epochs", "batchSize": "batchSize", "imageSize": "imgsz"}


def test_as_json_is_camel_case(contract):
    doc = contract.as_json()
    assert set(doc) == {"version", "tasks", "families", "parameters", "presets", "metrics", "best", "charts", "tiles", "documents", "obligations", "hostedUse", "evaluation"}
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


# ---------------------------------------------------------------------------------------------
# Tasks, layouts, runners, the segmentation family and the detection snapshot
# ---------------------------------------------------------------------------------------------

SNAPSHOT = Path(__file__).with_name("fixtures") / "detect_contract_snapshot.json"


def test_detection_is_exactly_what_it_was_before_segmentation_joined(contract):
    snapshot = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert contract_for_family(contract.as_json(), DETECT) == snapshot


def test_the_segmentation_family_is_declared_in_full(contract):
    family = contract.family(SEGMENT)
    assert (family.task, family.layout, family.runner, family.weights) == ("segment", "yolo-polygons", "ultralytics", "framework")
    assert family.licence is not None and family.licence.code == "AGPL-3.0-only" and family.tier == "free"
    assert family.best == "maskMap5095"
    assert [(t.metric, t.label) for t in family.tiles] == [
        ("maskMap5095", None), ("maskMap50", None), ("map5095", "Box mAP50-95"), ("precision", None), ("recall", None),
    ]
    detect = contract.family(DETECT)
    assert (detect.task, detect.layout, detect.runner, detect.weights) == ("detect", "yolo-boxes", "ultralytics", "framework")
    assert detect.best is None and detect.tiles is None
    assert [t.id for t in contract.tasks] == ["detect", "segment", "obb", "classify"]
    assert contract.family("nope") is None


def test_segmentation_metrics_charts_and_presets(contract):
    mask_only = {"maskPrecision", "maskRecall", "maskMap50", "maskMap5095", "trainSegLoss", "valSegLoss"}
    assert set(contract.metric_ids_for(SEGMENT)) - set(contract.metric_ids_for(DETECT)) == mask_only
    assert not mask_only & set(contract.metric_ids_for(DETECT))
    assert contract.metric("maskMap5095").bands == (0.6, 0.4) and contract.metric("maskMap50").bands == (0.8, 0.6)
    doc = contract.as_json()
    loss = next(c for c in doc["charts"] if c["id"] == "loss")
    assert [v["id"] for v in loss["views"]] == ["box", "angle", "mask", "cls", "class"]
    assert next(v for v in loss["views"] if v["id"] == "angle")["families"] == [OBB]
    assert next(v for v in loss["views"] if v["id"] == "mask")["families"] == [SEGMENT, "rfdetr.segment"]
    assert "families" not in loss and "families" not in loss["views"][0]
    assert [c["id"] for c in doc["charts"]] == ["loss", "precisionRecall", "accuracy", "maskAccuracy", "classAccuracy"]
    assert doc["charts"][3]["families"] == [SEGMENT, "rfdetr.segment"]
    for preset in ("fast", "balanced", "best"):
        resolved, _ = resolve_parameters(contract, SEGMENT, preset, None)
        assert resolved["batchSize"] == 8
        resolved, _ = resolve_parameters(contract, DETECT, preset, None)
        assert resolved["batchSize"] == 16
    assert validate_parameters(contract, SEGMENT, {"epochs": 5})["epochs"] == 5


def test_as_json_serves_the_family_fields_and_tile_labels(contract):
    doc = contract.as_json()
    seg = next(f for f in doc["families"] if f["id"] == SEGMENT)
    assert seg["task"] == "segment" and seg["layout"] == "yolo-polygons" and seg["runner"] == "ultralytics"
    assert seg["weights"] == "framework" and seg["licence"]["code"] == "AGPL-3.0-only" and seg["tier"] == "free"
    assert seg["best"] == "maskMap5095" and {"metric": "map5095", "label": "Box mAP50-95"} in seg["tiles"]
    detect = next(f for f in doc["families"] if f["id"] == DETECT)
    assert "best" not in detect and "tiles" not in detect
    assert [t["id"] for t in doc["tasks"]] == ["detect", "segment", "obb", "classify"]


def _contract_text(change):
    data = yaml.safe_load(TWO)
    change(data)
    return yaml.safe_dump(data)


def _family(data, family=CLASSIFY):
    return next(f for f in data["families"] if f["id"] == family)


def _refuses(change, text):
    with pytest.raises(ValueError, match=text):
        parse_training_contract(_contract_text(change))


def test_the_parser_refuses_an_unknown_task():
    _refuses(lambda d: _family(d).update(task="teleport"), r"families\[1\] \(example.classify\).*unknown task 'teleport'")
    _refuses(lambda d: d["tasks"].append({"id": "teleport", "label": "x", "help": "y"}), r"tasks\[2\] \(teleport\).*unknown task")


def test_the_parser_refuses_a_layout_outside_the_registry():
    assert set(KNOWN_LAYOUTS) == {"yolo-boxes", "yolo-polygons", "yolo-obb", "coco-boxes", "coco-segmentation", "classification-folders"}
    _refuses(lambda d: _family(d).update(layout="folders"), r"example.classify.*layout 'folders' is not in the dataset-view registry")


def test_the_parser_refuses_a_bad_runner_id_or_weights_source():
    for bad in ("Ultra", "1runner", "has space", "", None):
        _refuses(lambda d, bad=bad: _family(d).update(runner=bad), r"example.classify.*runner")
    _refuses(lambda d: _family(d).update(weights="somewhere"), r"example.classify.*'weights'")
    _refuses(lambda d: _family(d).update(tier=3), r"example.classify.*'tier'")


def test_the_parser_refuses_a_best_or_tile_the_family_does_not_list():
    # 'top1' exists, but only example.classify lists it.
    _refuses(lambda d: _family(d, DETECT).update(best="nothing"), r"ultralytics.detect.*'best'.*unknown metric id 'nothing'")
    _refuses(lambda d: _family(d, DETECT).update(best="top1"), r"ultralytics.detect.*'best'.*metric 'top1' is not listed by ultralytics.detect")
    _refuses(lambda d: _family(d, DETECT).update(tiles=["nothing"]), r"tiles\[0\].*unknown metric id 'nothing'")
    _refuses(lambda d: _family(d, DETECT).update(tiles=["loss", "top1"]), r"tiles\[1\].*metric 'top1' is not listed by ultralytics.detect")
    _refuses(lambda d: _family(d, DETECT).update(tiles=[{"metric": "top1", "label": "x"}]), r"tiles\[0\].*not listed by ultralytics.detect")
    _refuses(lambda d: _family(d, DETECT).update(tiles=[{"metric": "loss"}]), r"a tile is a metric id or")
    _refuses(lambda d: _family(d).update(tiles=[]), r"'tiles' must be a non-empty list")
    _refuses(lambda d: _family(d).update(tiles=["top1", "top1"]), r"names a metric twice")


def test_a_family_may_name_its_own_best_and_tiles():
    def change(d):
        _family(d).update(best="top1", tiles=["top1", {"metric": "loss", "label": "Error"}])

    family = parse_training_contract(_contract_text(change)).family(CLASSIFY)
    assert family.best == "top1"
    assert [(t.metric, t.label) for t in family.tiles] == [("top1", None), ("loss", "Error")]


def test_a_family_may_declare_an_optional_max_run_minutes():
    text = _contract_text(lambda d: _family(d).update(maxRunMinutes=600))
    assert parse_training_contract(text).family(CLASSIFY).max_run_minutes == 600
    served = next(f for f in parse_training_contract(text).as_json()["families"] if f["id"] == CLASSIFY)
    assert served["maxRunMinutes"] == 600


def test_max_run_minutes_is_absent_when_the_family_does_not_declare_it(contract, two):
    assert contract.family(DETECT).max_run_minutes is None
    assert two.family(CLASSIFY).max_run_minutes is None
    assert "maxRunMinutes" not in next(f for f in contract.as_json()["families"] if f["id"] == DETECT)
    assert "maxRunMinutes" not in next(f for f in two.as_json()["families"] if f["id"] == CLASSIFY)


@pytest.mark.parametrize("minutes", [10, 600, 2880])
def test_max_run_minutes_accepts_10_to_2880(minutes):
    text = _contract_text(lambda d: _family(d).update(maxRunMinutes=minutes))
    assert parse_training_contract(text).family(CLASSIFY).max_run_minutes == minutes


@pytest.mark.parametrize("minutes", [0, 9, 2881, True, "600", 12.5])
def test_max_run_minutes_refuses_anything_that_is_not_a_whole_number_in_range(minutes):
    text = _contract_text(lambda d: _family(d).update(maxRunMinutes=minutes))
    with pytest.raises(ValueError, match=r"example.classify.*'maxRunMinutes' must be a whole number from 10 to 2880"):
        parse_training_contract(text)


def test_the_parser_refuses_a_chart_family_that_does_not_exist():
    _refuses(lambda d: d["charts"][0].update(families=["example.ghost"]), r"charts\[0\].*unknown family id 'example.ghost'")
    _refuses(lambda d: d["charts"][0].update(families=[]), r"charts\[0\].*non-empty list")


def test_the_shipped_contract_refuses_a_view_family_that_does_not_exist(contract):
    text = (Path(__file__).parents[2] / "cvf_core/domain/training_contract.yaml").read_text(encoding="utf-8")
    broken = text.replace("families: [ultralytics.segment, rfdetr.segment]}\n      - {id: cls", "families: [ultralytics.ghost]}\n      - {id: cls")
    assert broken != text
    with pytest.raises(ValueError, match="view mask.*unknown family id 'ultralytics.ghost'"):
        parse_training_contract(broken)


def test_known_layouts_match_the_dataset_view_registry():
    from cvf_core.domain import dataset_views
    from cvf_core.domain.training_contract import KNOWN_LAYOUTS

    # The classification-folders view is built by the crop-view change on this branch; until it lands the
    # registry may be one layout short, and never has a layout the contract does not know.
    assert set(dataset_views.LAYOUTS) <= set(KNOWN_LAYOUTS)
    assert set(KNOWN_LAYOUTS) - set(dataset_views.LAYOUTS) <= {"classification-folders"}


# ---------------------------------------------------------------------------------------------
# Family artifact (how the weights are stored in a model package)
# ---------------------------------------------------------------------------------------------

DEFAULT_ARTIFACT = ("best.pt", "ultralytics-pt", "PyTorch weights (Ultralytics)")


def _with_artifact(value):
    data = yaml.safe_load(TWO)
    for family in data["families"]:
        family.pop("artifact", None)
    if value != "absent":
        data["families"][0]["artifact"] = value
    return yaml.safe_dump(data)


def test_the_ultralytics_families_declare_their_artifact(contract):
    text = (Path(__file__).parents[2] / "cvf_core" / "domain" / "training_contract.yaml").read_text(encoding="utf-8")
    declared = [f["id"] for f in yaml.safe_load(text)["families"] if f.get("artifact")]
    assert declared == [DETECT, SEGMENT, OBB, "rfdetr.detect", "rfdetr.segment", "ultralytics.classify", "timm.classify"]
    for family_id in (DETECT, SEGMENT, OBB):
        a = contract.family(family_id).artifact
        assert (a.weights_file, a.format, a.format_label) == DEFAULT_ARTIFACT


@pytest.mark.parametrize("value", ["absent", None])
def test_a_family_without_an_artifact_reads_as_the_default(value):
    parsed = parse_training_contract(_with_artifact(value))
    a = parsed.families[0].artifact
    assert (a.weights_file, a.format, a.format_label) == DEFAULT_ARTIFACT


def test_an_artifact_is_read_and_served_camel_case():
    parsed = parse_training_contract(_with_artifact({"weightsFile": "m.onnx", "format": "onnx", "formatLabel": "ONNX model"}))
    assert parsed.families[0].artifact.weights_file == "m.onnx"
    assert parsed.as_json()["families"][0]["artifact"] == {"weightsFile": "m.onnx", "format": "onnx", "formatLabel": "ONNX model"}


GOOD = {"weightsFile": "best.pt", "format": "ultralytics-pt", "formatLabel": "PyTorch"}


@pytest.mark.parametrize(
    "bad",
    [
        "best.pt", [], {"weightsFile": "best.pt"}, {**GOOD, "extra": 1},
        {**GOOD, "weightsFile": "../best.pt"}, {**GOOD, "weightsFile": "a/b.pt"}, {**GOOD, "weightsFile": ".."},
        {**GOOD, "weightsFile": 'a".pt'}, {**GOOD, "weightsFile": ""}, {**GOOD, "weightsFile": "a" * 101},
        {**GOOD, "format": "PT"}, {**GOOD, "format": ""}, {**GOOD, "format": "a" * 41}, {**GOOD, "format": "a\n"},
        {**GOOD, "formatLabel": ""}, {**GOOD, "formatLabel": "x" * 81}, {**GOOD, "formatLabel": "a\nb"},
        {**GOOD, "formatLabel": 5},
    ],
)
def test_a_bad_artifact_is_refused_naming_the_family(bad):
    with pytest.raises(ValueError, match="artifact"):
        parse_training_contract(_with_artifact(bad))


RFDETR = "rfdetr.detect"


def test_the_rfdetr_family_is_declared_in_full(contract):
    family = contract.family(RFDETR)
    assert (family.task, family.layout, family.runner, family.weights) == ("detect", "coco-boxes", "rfdetr", "catalog")
    assert family.max_run_minutes == 720 and family.tier == "free"
    assert (family.artifact.weights_file, family.artifact.format) == ("best.pth", "rfdetr-pth")
    assert family.licence.code == "Apache-2.0" and family.licence.weights == "Apache-2.0"
    assert not family.licence.warning
    assert {p.id for p in contract.parameters_for(RFDETR)} == {"epochs", "batchSize", "imageSize", "learningRate", "patience"}
    assert not any("seg" in m.id.lower() or m.id.startswith("mask") for m in contract.metrics_for(RFDETR))
    assert {"map50", "map5095", "precision", "recall", "trainBoxLoss", "valClsLoss"} <= set(contract.metric_ids_for(RFDETR))
    for preset in ("fast", "balanced", "best"):
        resolved, _ = resolve_parameters(contract, RFDETR, preset, None)
        assert resolved["batchSize"] == 4 and "augmentation" not in resolved


def test_rfdetr_models_are_four_pinned_apache_sizes_and_no_other_size():
    from cvf_core.domain.catalog import load_catalog

    models = [m for m in load_catalog().training_models if m.family == RFDETR]
    assert sorted(m.id for m in models) == ["rfdetr-large", "rfdetr-medium", "rfdetr-nano", "rfdetr-small"]
    for m in models:
        assert m.family == RFDETR and m.weights.url.startswith("https://") and len(m.weights.sha256) == 64
        assert not any(bad in m.id for bad in ("atto", "femto", "pico", "xl", "2xl"))


# ---------------------------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------------------------

EXPORT_HELP = "FP32, fixed input size, raw outputs (no NMS). Opens in ONNX Runtime, OpenCV DNN and most inference servers."


def test_the_ultralytics_families_declare_onnx_and_rfdetr_none(contract):
    from cvf_core.domain.training_contract import EXPORT_FORMATS, EXPORTERS, ExportFormat

    assert EXPORT_FORMATS == ("onnx",) and EXPORTERS == ("ultralytics",)
    onnx = ExportFormat("onnx", "ONNX", ".onnx", "ultralytics", EXPORT_HELP)
    assert contract.family(DETECT).exports == (onnx,)
    assert contract.family(SEGMENT).exports == (onnx,)
    assert contract.family("rfdetr.detect").exports == ()
    assert contract.version == 1


def test_exports_are_served_in_camel_case(contract):
    doc = {f["id"]: f for f in contract.as_json()["families"]}
    assert doc[DETECT]["exports"] == [
        {"format": "onnx", "label": "ONNX", "extension": ".onnx", "exporter": "ultralytics", "help": EXPORT_HELP}
    ]
    assert doc["rfdetr.detect"]["exports"] == []


def TRAINING_YAML_TEXT() -> str:
    from cvf_core.domain.training_contract import TRAINING_CONTRACT_PATH

    return TRAINING_CONTRACT_PATH.read_text(encoding="utf-8")


def _export_block(**over) -> str:
    row = {"format": "onnx", "label": "ONNX", "extension": ".onnx", "exporter": "ultralytics", "help": "Plain help."}
    row.update(over)
    return "    exports:\n      - " + json.dumps(row) + "\n"


@pytest.mark.parametrize("over,needle", [
    ({"format": "tflite"}, "format"),
    ({"exporter": "other"}, "exporter"),
    ({"extension": "onnx"}, "extension"),
    ({"extension": "/x"}, "extension"),
    ({"label": ""}, "label"),
    ({"help": 5}, "help"),
])
def test_a_bad_export_entry_names_the_family(over, needle):
    from cvf_core.domain.training_contract import parse_training_contract

    text = TRAINING_YAML_TEXT()
    first = "    exports:\n      - format: onnx\n"
    start = text.index(first)
    end = text.index("    tier: free", start)
    text = text[:start] + _export_block(**over) + text[end:]
    with pytest.raises(ValueError, match=r"ultralytics\.detect.*exports\[0\]") as info:
        parse_training_contract(text)
    assert needle in str(info.value)


def test_an_export_entry_with_an_extra_key_or_a_repeat_is_refused():
    from cvf_core.domain.training_contract import parse_training_contract

    text = TRAINING_YAML_TEXT()
    start = text.index("    exports:\n      - format: onnx\n")
    end = text.index("    tier: free", start)
    one = {"format": "onnx", "label": "ONNX", "extension": ".onnx", "exporter": "ultralytics", "help": "h"}
    for rows in ([{**one, "x": 1}], [one, one], "nope"):
        block = "    exports: " + json.dumps(rows) + "\n"
        with pytest.raises(ValueError, match=r"ultralytics\.detect"):
            parse_training_contract(text[:start] + block + text[end:])


def test_the_oriented_box_family_is_declared_in_full(contract):
    family = contract.family(OBB)
    assert (family.task, family.layout, family.runner, family.weights) == ("obb", "yolo-obb", "ultralytics", "framework")
    assert family.label == "Oriented object detection (YOLO)"
    assert family.licence == contract.family(DETECT).licence and family.tier == "free"
    assert family.artifact == contract.family(DETECT).artifact
    assert family.best is None and family.tiles is None
    assert contract.metric("trainAngleLoss").split == "train" and contract.metric("valAngleLoss").split == "val"
    for preset in ("fast", "balanced", "best"):
        resolved, _ = resolve_parameters(contract, OBB, preset, None)
        assert resolved["batchSize"] == 16
    assert validate_parameters(contract, OBB, {"epochs": 5})["epochs"] == 5
    task = next(t for t in contract.as_json()["tasks"] if t["id"] == "obb")
    assert task["label"] == "Oriented object detection"


# ---------------------------------------------------------------------------------------------
# Image classification: two families, four metrics, a chart, document help
# ---------------------------------------------------------------------------------------------

TIMM = "timm.classify"
ULTRA_CLS = "ultralytics.classify"
SEGMENT_SNAPSHOT = Path(__file__).with_name("fixtures") / "segment_contract_snapshot.json"


def test_the_two_classification_families_are_declared_in_full(contract):
    for family_id, runner, weights in ((ULTRA_CLS, "ultralytics", "framework"), (TIMM, "timm", "catalog")):
        family = contract.family(family_id)
        assert (family.task, family.layout, family.runner, family.weights) == ("classify", "classification-folders", runner, weights)
        assert family.tier == "free" and family.best == "top1Accuracy"
        assert [t.metric for t in family.tiles] == ["top1Accuracy", "top5Accuracy", "valLoss"]
    ultra, timm = contract.family(ULTRA_CLS), contract.family(TIMM)
    assert ultra.licence == contract.family(DETECT).licence
    assert (ultra.artifact.weights_file, ultra.artifact.format) == ("best.pt", "ultralytics-pt")
    assert (timm.artifact.weights_file, timm.artifact.format) == ("best.pth", "timm-pth")
    assert timm.max_run_minutes == 360
    assert timm.licence.code == timm.licence.weights == "Apache-2.0"
    assert timm.licence.commercial_hosted_use == "unknown"
    assert "ImageNet" in timm.licence.warning and "non-commercial" in timm.licence.warning


def test_classification_metrics_charts_and_presets(contract):
    assert contract.metric_ids_for(TIMM) == ("trainLoss", "valLoss", "top1Accuracy", "top5Accuracy")
    assert contract.metric_ids_for(ULTRA_CLS) == contract.metric_ids_for(TIMM)
    assert contract.metric("top1Accuracy").bands == (0.9, 0.75) and contract.metric("top5Accuracy").bands == (0.97, 0.9)
    assert contract.metric("trainLoss").quantity == contract.metric("valLoss").quantity == "class"
    doc = contract.as_json()
    loss = next(c for c in doc["charts"] if c["id"] == "loss")
    view = next(v for v in loss["views"] if v["id"] == "class")
    assert view["metrics"] == ["trainLoss", "valLoss"] and view["families"] == [ULTRA_CLS, TIMM]
    accuracy = next(c for c in doc["charts"] if c["id"] == "classAccuracy")
    assert accuracy["metrics"] == ["top1Accuracy", "top5Accuracy"] and accuracy["families"] == [ULTRA_CLS, TIMM]
    for family_id in (ULTRA_CLS, TIMM):
        assert {p.id for p in contract.parameters_for(family_id)} == {p.id for p in contract.parameters}
        for preset in ("fast", "balanced", "best"):
            resolved, _ = resolve_parameters(contract, family_id, preset, None)
            assert (resolved["imageSize"], resolved["batchSize"]) == (224, 64)
            validate_parameters(contract, family_id, resolved)


def test_the_confusion_matrix_has_its_own_help_for_the_classifiers(contract):
    matrix = next(d for d in contract.as_json()["documents"] if d["id"] == "confusion-matrix")
    assert matrix["helpFor"] == [{
        "families": [ULTRA_CLS, TIMM],
        "help": "For each real class, how often the model called it each class. Rows are the true class, columns what the model said, "
                "on the validation pictures.",
    }]
    others = {d["id"]: d for d in contract.as_json()["documents"]}
    assert "helpFor" not in others["metrics-series"]
    assert others["crop-summary"]["title"] == "Object pictures" and others["sample-classes"]["title"] == "Sample predictions"


def test_the_sample_predictions_of_an_obb_run_say_rotated_boxes_and_what_the_angle_is(contract):
    docs = {d["id"]: d for d in contract.as_json()["documents"]}
    rows = docs["sample-predictions"]["helpFor"]
    assert [r["families"] for r in rows] == [[OBB]]
    text = rows[0]["help"]
    assert "rotated boxes" in text and "clockwise from horizontal (0 to 179)" in text and len(text) < 600
    assert "helpFor" not in docs["sample-masks"]


def _document_text(change):
    data = yaml.safe_load((Path(__file__).parents[2] / "cvf_core" / "domain" / "training_contract.yaml").read_text(encoding="utf-8"))
    change(data)
    return yaml.safe_dump(data)


def _matrix(data):
    return next(d for d in data["documents"] if d["id"] == "confusion-matrix")


def test_the_parser_refuses_a_bad_help_for():
    cases = [
        (lambda d: _matrix(d).update(helpFor=[{"families": ["ultralytics.ghost"], "help": "x"}]), "unknown family id"),
        (lambda d: _matrix(d).update(helpFor=[{"families": [TIMM], "help": ""}]), "1 to 600"),
        (lambda d: _matrix(d).update(helpFor=[{"families": [TIMM], "help": "x" * 601}]), "1 to 600"),
        (lambda d: _matrix(d).update(helpFor=[]), "non-empty list"),
        (lambda d: _matrix(d).update(helpFor=[{"families": [TIMM], "help": "a"}, {"families": [TIMM], "help": "b"}]), "twice"),
        (lambda d: _matrix(d).update(helpFor=[{"families": [TIMM]}]), "mapping of families and help"),
    ]
    for change, message in cases:
        with pytest.raises(ValueError, match=message):
            parse_training_contract(_document_text(change))


def test_segmentation_is_exactly_what_it_was_before_classification_joined(contract):
    snapshot = json.loads(SEGMENT_SNAPSHOT.read_text(encoding="utf-8"))
    assert contract_for_family(contract.as_json(), SEGMENT) == snapshot


# ---------------------------------------------------------------------------------------------
# rfdetr.segment
# ---------------------------------------------------------------------------------------------

RFDETR_SEG = "rfdetr.segment"
SEG_SIZES = {
    "rfdetr-seg-nano": 312, "rfdetr-seg-small": 384, "rfdetr-seg-medium": 432,
    "rfdetr-seg-large": 504, "rfdetr-seg-xlarge": 624, "rfdetr-seg-2xlarge": 768,
}


def test_the_rfdetr_segment_family_is_declared_in_full(contract):
    family = contract.family(RFDETR_SEG)
    assert (family.task, family.layout, family.runner, family.weights) == ("segment", "coco-segmentation", "rfdetr", "catalog")
    assert family.max_run_minutes == 720 and family.tier == "free" and family.best == "maskMap5095"
    assert (family.artifact.weights_file, family.artifact.format) == ("best.pth", "rfdetr-pth")
    assert family.licence.code == "Apache-2.0" and family.licence.weights == "Apache-2.0" and not family.licence.warning
    assert "yolo" not in (family.label + family.help).lower()
    assert {p.id for p in contract.parameters_for(RFDETR_SEG)} == {"epochs", "batchSize", "learningRate", "patience"}
    ids = set(contract.metric_ids_for(RFDETR_SEG))
    assert {"maskMap50", "maskMap5095", "trainSegLoss", "valSegLoss", "map50", "map5095", "precision", "recall"} <= ids
    assert not ids & {"maskPrecision", "maskRecall"}
    assert not ids & {"trainAngleLoss", "valAngleLoss", "trainLoss", "valLoss"}


def test_rfdetr_detect_help_no_longer_compares_with_yolo(contract):
    assert contract.family(RFDETR).help == "A transformer detector that finds and boxes the objects you labelled."


def test_every_preset_resolves_and_validates_for_every_family(contract):
    for family in contract.families:
        for preset in ("fast", "balanced", "best"):
            resolved, _ = resolve_parameters(contract, family.id, preset, None)
            assert validate_parameters(contract, family.id, resolved)
    for preset in ("fast", "balanced", "best"):
        resolved, _ = resolve_parameters(contract, RFDETR_SEG, preset, None)
        assert resolved["batchSize"] == 4 and "imageSize" not in resolved and "augmentation" not in resolved


def test_the_segment_loss_view_and_mask_chart_list_the_family(contract):
    doc = contract.as_json()
    loss = next(c for c in doc["charts"] if c["id"] == "loss")
    assert RFDETR_SEG in next(v for v in loss["views"] if v["id"] == "mask")["families"]
    assert RFDETR_SEG in next(c for c in doc["charts"] if c["id"] == "maskAccuracy")["families"]


def test_the_six_segmentation_models_are_pinned_apache_sizes_with_native_input_sizes():
    from cvf_core.domain.catalog import load_catalog

    models = [m for m in load_catalog().training_models if m.family == RFDETR_SEG]
    assert {m.id: m.input_size for m in models} == SEG_SIZES
    assert not any(bad in model.id for model in models for bad in ("atto", "femto", "pico"))
    for m in models:
        assert m.weights.url.startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", m.weights.sha256)
        assert m.licence["code"] == "Apache-2.0" and m.licence["weights"] == "Apache-2.0"
        assert m.licence["source"].startswith("https://") and m.licence["checkedOn"]
    files = [other.weights.file for other in load_catalog().training_models if other.weights]
    assert len(files) == len(set(files))
    assert all(other.input_size is None for other in load_catalog().training_models if other.family != RFDETR_SEG)


@pytest.mark.parametrize("bad", [True, False, 31, 4097, 312.5, "312", 0, -1])
def test_a_bad_input_size_is_refused_naming_the_model(bad):
    from cvf_core.domain.catalog import parse_catalog

    text = (Path(__file__).parents[2] / "cvf_core/domain/catalog.yaml").read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    next(m for m in data["training_models"] if m["id"] == "rfdetr-seg-nano")["inputSize"] = bad
    with pytest.raises(ValueError, match="rfdetr-seg-nano.*inputSize"):
        parse_catalog(yaml.safe_dump(data))


def test_the_pin_script_rows_equal_the_catalogue():
    import importlib.util

    path = Path(__file__).parents[2] / "scripts" / "pin_rfdetr_weights.py"
    spec = importlib.util.spec_from_file_location("pin_rfdetr_weights", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from cvf_core.domain.catalog import load_catalog

    by_id = {m.id: m for m in load_catalog().training_models}
    for model_id, _name, file, url, _md5, size in module.SEGMENT_MODELS:
        assert (by_id[model_id].weights.file, by_id[model_id].weights.url, by_id[model_id].input_size) == (file, url, size)
    for model_id, _name, file, url, _md5 in module.MODELS:
        assert (by_id[model_id].weights.file, by_id[model_id].weights.url) == (file, url)


def test_the_classification_validation_loss_reads_validation_loss_on_its_tile(contract):
    assert contract.metric("valLoss").label == "Validation loss"

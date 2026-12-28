"""The contract's prediction support: which families may run on one image or video, the gate on evaluation, and that the served JSON is untouched."""

from pathlib import Path

import pytest
import yaml

from cvf_core.domain.training_contract import PREDICTORS, load_training_contract, parse_training_contract

DETECT = "ultralytics.detect"
SEGMENT = "ultralytics.segment"
PATH = Path(__file__).parents[2] / "cvf_core" / "domain" / "training_contract.yaml"


@pytest.fixture(scope="module")
def contract():
    return load_training_contract()


def _text(change):
    data = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    change(data)
    return yaml.safe_dump(data)


def _family(data, family_id=DETECT):
    return next(f for f in data["families"] if f["id"] == family_id)


def test_the_shipped_families_that_predict_are_the_two_ultralytics_box_families(contract):
    assert PREDICTORS == ("ultralytics",)
    declared = {f.id: f.prediction for f in contract.families if f.prediction is not None}
    assert list(declared) == [DETECT, SEGMENT]
    assert {p.predictor for p in declared.values()} == {"ultralytics"}
    for other in ("ultralytics.obb", "rfdetr.detect", "rfdetr.segment", "ultralytics.classify", "timm.classify"):
        assert contract.family(other).prediction is None


def test_a_family_with_evaluation_also_predicts(contract):
    for family in contract.families:
        if family.evaluation is not None:
            assert family.prediction is not None, family.id


def test_the_served_contract_does_not_change_at_all(contract):
    # The prediction field is a worker-side fact: the API and the web app keep seeing exactly what they saw before.
    doc = contract.as_json()
    assert "prediction" not in doc
    assert all("prediction" not in f for f in doc["families"])
    assert set(doc) == {
        "version", "tasks", "families", "parameters", "presets", "metrics", "best", "charts", "tiles", "documents",
        "obligations", "hostedUse", "evaluation",
    }


def test_a_family_that_declares_evaluation_without_prediction_is_refused():
    with pytest.raises(ValueError, match=r"ultralytics\.detect.*must also declare 'prediction'"):
        parse_training_contract(_text(lambda d: _family(d).pop("prediction")))


@pytest.mark.parametrize("change,message", [
    (lambda d: _family(d).update(prediction={"predictor": "rfdetr"}), "predictor 'rfdetr'"),
    (lambda d: _family(d).update(prediction={"predictor": "ultralytics", "metrics": ["map50"]}), "mapping of predictor"),
    (lambda d: _family(d).update(prediction="ultralytics"), "mapping of predictor"),
    (lambda d: _family(d).update(prediction={}), "mapping of predictor"),
    (lambda d: _family(d, SEGMENT).update(prediction={"predictor": "timm"}), "predictor 'timm'"),
])
def test_the_parser_refuses_a_bad_prediction(change, message):
    with pytest.raises(ValueError, match=message):
        parse_training_contract(_text(change))


def test_a_null_prediction_reads_as_none_and_the_gate_only_runs_one_way():
    # The gate only runs one way: a family that predicts but cannot be evaluated is allowed (ultralytics.segment),
    # and a null reads as none without tripping it.
    parsed = parse_training_contract(_text(lambda d: _family(d, SEGMENT).update(prediction=None)))
    assert parsed.family(SEGMENT).prediction is None
    assert parsed.family(DETECT).prediction is not None
    assert parsed.family(SEGMENT).evaluation is None

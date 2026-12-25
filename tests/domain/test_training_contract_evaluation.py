"""The contract's evaluation support: one family declares it, the texts are served, every mistake is refused by name."""

from pathlib import Path

import pytest
import yaml

from cvf_core.domain.training_contract import (
    EVALUATION_SPLITS,
    PREDICTORS,
    load_training_contract,
    parse_training_contract,
)

DETECT = "ultralytics.detect"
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


def test_only_ultralytics_detect_declares_evaluation(contract):
    assert PREDICTORS == ("ultralytics",)
    declared = {f.id: f.evaluation for f in contract.families if f.evaluation is not None}
    assert list(declared) == [DETECT]
    support = declared[DETECT]
    assert support.predictor == "ultralytics"
    assert support.metrics == ("precision", "recall", "map50", "map5095")
    for other in ("ultralytics.segment", "ultralytics.obb", "rfdetr.detect", "ultralytics.classify", "timm.classify"):
        assert contract.family(other).evaluation is None


def test_the_metrics_are_contract_metrics_the_family_lists(contract):
    support = contract.family(DETECT).evaluation
    assert set(support.metrics) <= set(contract.metric_ids_for(DETECT))


def test_as_json_serves_the_support_and_the_texts(contract):
    doc = contract.as_json()
    by_id = {f["id"]: f for f in doc["families"]}
    assert by_id[DETECT]["evaluation"] == {"predictor": "ultralytics", "metrics": ["precision", "recall", "map50", "map5095"]}
    assert all("evaluation" not in f for f in doc["families"] if f["id"] != DETECT)
    texts = doc["evaluation"]
    assert set(texts) == {"title", "help", "splits", "overlapNotes", "confusion", "worstFramesHelp", "classNotice"}
    assert [s["id"] for s in texts["splits"]] == list(EVALUATION_SPLITS) == ["val", "train", "all"]
    assert all(set(s) == {"id", "label", "help"} for s in texts["splits"])
    assert set(texts["overlapNotes"]) == {"sameVersion", "sameVideo"}
    assert texts["confusion"].count("{confidence}") == 1
    assert doc["version"] == 1


def test_a_contract_without_evaluation_serves_none_of_it():
    two = parse_training_contract((Path(__file__).with_name("training_contract_two_families.yaml")).read_text(encoding="utf-8"))
    assert two.evaluation is None and all(f.evaluation is None for f in two.families)
    assert "evaluation" not in two.as_json()


@pytest.mark.parametrize("change,message", [
    (lambda d: _family(d).update(evaluation={"predictor": "rfdetr", "metrics": ["map50"]}), "predictor 'rfdetr'"),
    (lambda d: _family(d).update(evaluation={"predictor": "ultralytics", "metrics": ["noSuchMetric"]}), "unknown metric id"),
    (lambda d: _family(d).update(evaluation={"predictor": "ultralytics", "metrics": ["maskMap50"]}), "not listed by"),
    (lambda d: _family(d).update(evaluation={"predictor": "ultralytics", "metrics": []}), "non-empty list"),
    (lambda d: _family(d).update(evaluation={"predictor": "ultralytics", "metrics": ["map50", "map50"]}), "twice"),
    (lambda d: _family(d).update(evaluation={"predictor": "ultralytics"}), "predictor and metrics"),
    (lambda d: _family(d).update(evaluation={"predictor": "ultralytics", "metrics": ["map50"], "x": 1}), "predictor and metrics"),
    (lambda d: _family(d).update(evaluation="yes"), "predictor and metrics"),
    (lambda d: d.pop("evaluation"), "needs the top-level 'evaluation' texts"),
    (lambda d: d["evaluation"].pop("title"), "mapping of"),
    (lambda d: d["evaluation"].update(extra="x"), "mapping of"),
    (lambda d: d["evaluation"].update(title=""), "plain text"),
    (lambda d: d["evaluation"].update(help="x" * 601), "plain text"),
    (lambda d: d["evaluation"].update(help="two\nlines"), "plain text"),
    (lambda d: d["evaluation"].update(confusion="no placeholder"), r"\{confidence\}"),
    (lambda d: d["evaluation"].update(confusion="{confidence} and {confidence}"), r"\{confidence\}"),
    (lambda d: d["evaluation"].update(splits=list(reversed(d["evaluation"]["splits"]))), "'splits' must list val, train, all"),
    (lambda d: d["evaluation"].update(splits=d["evaluation"]["splits"][:2]), "'splits' must list"),
    (lambda d: d["evaluation"]["splits"][0].update(extra=1), "splits\\[0\\]"),
    (lambda d: d["evaluation"].update(overlapNotes={"sameVersion": "a"}), "overlapNotes"),
    (lambda d: d["evaluation"]["overlapNotes"].update(sameVideo=""), "sameVideo"),
    (lambda d: d["evaluation"].update(classNotice=3), "classNotice"),
])
def test_the_parser_refuses_a_bad_evaluation(change, message):
    with pytest.raises(ValueError, match=message):
        parse_training_contract(_text(change))


def test_the_unchanged_file_parses():
    assert parse_training_contract(_text(lambda d: None)).family(DETECT).evaluation is not None


def test_a_family_without_the_texts_block_is_fine_when_no_family_declares_it():
    def drop(d):
        d.pop("evaluation")
        _family(d).pop("evaluation")

    parsed = parse_training_contract(_text(drop))
    assert parsed.evaluation is None and parsed.family(DETECT).evaluation is None

"""Catalog model sources: a download URL is only accepted with its hash, over https."""

import pytest

from cvf_core.domain.catalog import parse_catalog


def test_a_catalog_url_needs_its_hash_and_must_be_https():
    base = "version: 1\ntracking_models:\n  - {id: a, name: A, checkpoint: a.pt, config: a.yaml, default: true, %s}\ntraining_models:\n  - {id: y, name: Y}\n"
    with pytest.raises(ValueError, match="needs its 'sha256'"):
        parse_catalog(base % "url: https://x.test/a.pt")
    with pytest.raises(ValueError, match="https"):
        parse_catalog(base % ("url: http://x.test/a.pt, sha256: " + "a" * 64))
    with pytest.raises(ValueError, match="64 hex"):
        parse_catalog(base % "sha256: abc")
    assert parse_catalog(base % ("url: https://x.test/a.pt, sha256: " + "A" * 64)).tracking_models[0].sha256 == "a" * 64


CATALOG_HEAD = (
    "version: 1\ntracking_models:\n  - {id: a, name: A, checkpoint: a.pt, config: a.yaml, default: true}\n"
    "training_models:\n"
)
PINNED = "weights: {file: stub.pt, url: 'https://x.test/stub.pt', sha256: '" + "b" * 64 + "'}"


def _stub_contract(weights):
    from cvf_core.domain.training_contract import parse_training_contract

    text = (
        "version: 1\ntasks: [{id: detect, label: D, help: d}]\n"
        "families:\n  - {id: test.stub, label: S, help: s, task: detect, layout: coco-boxes, runner: stub, weights: %s}\n"
        "parameters:\n  - {id: epochs, label: E, help: e, type: int, min: 1, max: 9, default: 3, families: [test.stub]}\n"
        "presets:\n  - {id: p, label: P, help: p, relativeTime: 1, default: true, values: {epochs: 3}}\n"
        "metrics:\n  - {id: loss, label: L, help: l, unit: loss, better: lower, families: [test.stub]}\n"
        "best: loss\ncharts:\n  - {id: c, title: C, help: c, metrics: [loss]}\ntiles: [loss]\n"
        "documents:\n  - {id: metrics-series, title: H, help: h}\n"
    ) % weights
    return parse_training_contract(text)


def test_a_catalog_family_with_catalog_weights_needs_every_model_pinned():
    contract = _stub_contract("catalog")
    unpinned = CATALOG_HEAD + "  - {id: s1, name: S1, family: test.stub}\n"
    with pytest.raises(ValueError, match=r"training model 's1'.*'weights: catalog'.*sha256"):
        parse_catalog(unpinned, contract)
    pinned = CATALOG_HEAD + f"  - {{id: s1, name: S1, family: test.stub, {PINNED}}}\n"
    model = parse_catalog(pinned, contract).training_model("s1")
    assert (model.weights.file, model.weights.url, model.weights.sha256) == ("stub.pt", "https://x.test/stub.pt", "b" * 64)


def test_a_framework_family_may_leave_weights_out_and_a_pin_is_still_checked():
    contract = _stub_contract("framework")
    assert parse_catalog(CATALOG_HEAD + "  - {id: s1, name: S1, family: test.stub}\n", contract).training_model("s1").weights is None
    bad = {
        "http": "weights: {file: stub.pt, url: 'http://x.test/stub.pt', sha256: '%s'}" % ("b" * 64),
        "no digest": "weights: {file: stub.pt, url: 'https://x.test/stub.pt', sha256: ''}",
        "short digest": "weights: {file: stub.pt, url: 'https://x.test/stub.pt', sha256: abc}",
        "path": "weights: {file: ../stub.pt, url: 'https://x.test/stub.pt', sha256: '%s'}" % ("b" * 64),
        "extra key": "weights: {file: stub.pt, url: 'https://x.test/stub.pt', sha256: '%s', note: x}" % ("b" * 64),
    }
    for name, weights in bad.items():
        with pytest.raises(ValueError, match="s1"):
            parse_catalog(CATALOG_HEAD + f"  - {{id: s1, name: S1, family: test.stub, {weights}}}\n", contract)


def test_the_shipped_catalog_lists_the_segmentation_models():
    from cvf_core.domain.catalog import load_catalog

    catalog = load_catalog()
    for size in "nsm":
        model = catalog.training_model(f"yolo26{size}-seg")
        assert model.family == "ultralytics.segment" and model.weights is None
    assert catalog.training_model("yolo26n").family == "ultralytics.detect"

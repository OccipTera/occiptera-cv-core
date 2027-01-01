"""Catalog model sources: a download URL is only accepted with its hash, over https."""

import re

import pytest

from cvf_core.domain.catalog import parse_catalog


def test_a_catalog_url_needs_its_hash_and_must_be_https():
    base = "version: 1\ntracking_models:\n  - {id: a, name: A, checkpoint: a.pt, config: a.yaml, default: true, %s}\ntraining_models:\n  - {id: y, name: Y, weights: {file: y.pt, url: 'https://x.test/y.pt', sha256: '" + "c" * 64 + "'}}\n"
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
        assert model.family == "ultralytics.segment" and model.weights.file == f"yolo26{size}-seg.pt"
    assert catalog.training_model("yolo26n").family == "ultralytics.detect"


# ---------------------------------------------------------------------------------------------
# Classification models
# ---------------------------------------------------------------------------------------------

TIMM_MODELS = {
    "timm-efficientnet-b0": ("EfficientNet-B0 (timm)", "efficientnet_b0.ra_in1k"),
    "timm-convnext-tiny": ("ConvNeXt-Tiny (timm)", "convnext_tiny.fb_in22k_ft_in1k"),
    "timm-vit-small": ("ViT-Small (timm)", "vit_small_patch16_224.augreg_in21k_ft_in1k"),
}


def test_the_shipped_catalog_lists_the_classification_models():
    from cvf_core.domain.catalog import TIMM_WEIGHTS_URL, load_catalog

    catalog = load_catalog()
    for size in "nsm":
        model = catalog.training_model(f"yolo26{size}-cls")
        assert model.family == "ultralytics.classify" and model.weights.file == f"yolo26{size}-cls.pt" and model.licence is None
    timm = [m for m in catalog.training_models if m.family == "timm.classify"]
    assert {m.id for m in timm} == set(TIMM_MODELS)
    for model in timm:
        name, repo = TIMM_MODELS[model.id]
        assert model.name == name
        assert model.weights.file == f"{repo}.safetensors"
        assert TIMM_WEIGHTS_URL.fullmatch(model.weights.url) and model.weights.url.startswith(f"https://huggingface.co/timm/{repo}/resolve/")
        assert len(model.weights.sha256) == 64
    assert len([m for m in catalog.training_models if m.family == "ultralytics.classify"]) == 3


def test_each_timm_model_names_its_card_in_its_licence():
    from cvf_core.domain.licences import effective_licence

    for model_id, (_name, repo) in TIMM_MODELS.items():
        licence = effective_licence(model_id)
        assert licence.weights == "Apache-2.0" and licence.source == f"https://huggingface.co/timm/{repo}"
        assert licence.code == "Apache-2.0" and "ImageNet" in licence.warning
    assert effective_licence("yolo26n-cls").code == "AGPL-3.0-only"


COMMIT = "a" * 40


def _timm_catalog(url=None, file="m.safetensors"):
    from cvf_core.domain.training_contract import load_training_contract

    url = url or f"https://huggingface.co/timm/m/resolve/{COMMIT}/model.safetensors"
    text = CATALOG_HEAD + f"  - {{id: t1, name: T, family: timm.classify, weights: {{file: {file}, url: '{url}', sha256: '{'c' * 64}'}}}}\n"
    return parse_catalog(text, load_training_contract())


def test_a_timm_model_pinned_to_a_commit_is_accepted():
    assert _timm_catalog().training_model("t1").weights.url.endswith("/model.safetensors")


@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/timm/m/resolve/main/model.safetensors",
        f"https://huggingface.co/timm/m/resolve/{'a' * 39}/model.safetensors",
        f"https://huggingface.co/timm/m/resolve/{'A' * 40}/model.safetensors",
        f"https://huggingface.co/timm/m/resolve/{COMMIT}/pytorch_model.bin",
        f"https://huggingface.co/other/m/resolve/{COMMIT}/model.safetensors",
        f"https://example.test/timm/m/resolve/{COMMIT}/model.safetensors",
        f"https://huggingface.co.evil.test/timm/m/resolve/{COMMIT}/model.safetensors",
        f"https://huggingface.co/timm/m/resolve/{COMMIT}/model.safetensors?download=1",
        f"https://huggingface.co/timm/a/b/resolve/{COMMIT}/model.safetensors",
        f"http://huggingface.co/timm/m/resolve/{COMMIT}/model.safetensors",
    ],
)
def test_a_timm_url_that_is_not_a_pinned_hub_file_is_refused(url):
    with pytest.raises(ValueError, match="t1"):
        _timm_catalog(url)


def test_a_timm_weights_file_must_be_safetensors():
    with pytest.raises(ValueError, match=r"t1.*\.safetensors"):
        _timm_catalog(file="m.pth")


@pytest.mark.parametrize("repo", [".hidden", "-x", "..", "a/b"])
def test_a_timm_repository_name_must_start_with_a_word_character(repo):
    with pytest.raises(ValueError, match="t1"):
        _timm_catalog(f"https://huggingface.co/timm/{repo}/resolve/{COMMIT}/model.safetensors")


def test_every_shipped_ultralytics_model_is_pinned_to_its_own_release_asset():
    from cvf_core.domain.catalog import load_catalog

    models = [m for m in load_catalog().training_models if m.family.startswith("ultralytics.")]
    assert len(models) == 15
    base = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
    for model in models:
        assert model.weights.file == f"{model.id}.pt"
        assert model.weights.url == base + model.weights.file
        assert re.fullmatch(r"[0-9a-f]{64}", model.weights.sha256)
    assert len({m.weights.sha256 for m in models}) == 15


# ---------------------------------------------------------------------------------------------
# Size hints
# ---------------------------------------------------------------------------------------------

def test_a_hint_is_read_and_an_absent_one_gives_none():
    contract = _stub_contract("framework")
    model = parse_catalog(CATALOG_HEAD + "  - {id: s1, name: S1, family: test.stub, hint: Smallest and fastest}\n", contract).training_model("s1")
    assert model.hint == "Smallest and fastest"
    assert parse_catalog(CATALOG_HEAD + "  - {id: s1, name: S1, family: test.stub}\n", contract).training_model("s1").hint is None


def test_a_hint_of_60_characters_is_accepted():
    contract = _stub_contract("framework")
    model = parse_catalog(CATALOG_HEAD + f"  - {{id: s1, name: S1, family: test.stub, hint: {'a' * 60}}}\n", contract).training_model("s1")
    assert model.hint == "a" * 60


def test_a_hint_must_be_plain_text_of_1_to_60_characters():
    contract = _stub_contract("framework")
    bad = {
        "61 characters": "hint: " + "a" * 61,
        "empty": "hint: ''",
        "blank": "hint: '   '",
        "a number": "hint: 42",
        "a newline": 'hint: "a\\nb"',
    }
    for name, hint in bad.items():
        with pytest.raises(ValueError, match="'hint' must be plain text of 1 to 60 characters"):
            parse_catalog(CATALOG_HEAD + f"  - {{id: s1, name: S1, family: test.stub, {hint}}}\n", contract)


def test_every_shipped_base_model_has_a_hint():
    from cvf_core.domain.catalog import load_catalog

    for model in load_catalog().training_models:
        assert model.hint and model.hint.isprintable() and 1 <= len(model.hint) <= 60

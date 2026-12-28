"""Licence records on families and base models: refusals, defaults, catalogue overrides and the run's licence files."""

import copy
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import pytest
import yaml

from cvf_core.domain import catalog as catalog_module
from cvf_core.domain.catalog import parse_catalog
from cvf_core.domain.licences import (
    HOSTED_USE,
    LICENCE_DIR,
    OBLIGATIONS,
    bundled_texts,
    effective_licence,
    effective_tier,
    licence_files,
    licence_json,
)
from cvf_core.domain.training_contract import load_training_contract, parse_training_contract

DETECT = "ultralytics.detect"
SEGMENT = "ultralytics.segment"
APACHE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
AGPL_SHA256 = "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"
CONTRACT_TEXT = (Path(__file__).parents[2] / "cvf_core" / "domain" / "training_contract.yaml").read_text(encoding="utf-8")
CATALOG_PATH = Path(__file__).parents[2] / "cvf_core" / "domain" / "catalog.yaml"
STUB_WORKER_FAMILY = {
    "id": "stub.detect", "label": "Stub", "help": "A test family.", "task": "detect", "layout": "coco-boxes",
    "runner": "stub", "weights": "catalog", "licence": None, "tier": None,
}


def _contract(change):
    data = yaml.safe_load(CONTRACT_TEXT)
    change(data)
    return parse_training_contract(yaml.safe_dump(data))


def _licence(data, family=DETECT):
    return next(f for f in data["families"] if f["id"] == family)["licence"]


def _refused(change, text):
    with pytest.raises(ValueError, match=text):
        _contract(change)


@pytest.fixture(scope="module")
def contract():
    return load_training_contract()


# --- refusals -----------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["code", "weights"])
@pytest.mark.parametrize("bad", ["", "has space", "../x", "a/b", "-x", 3, None, "x" * 80])
def test_a_bad_code_or_weights_is_refused(key, bad):
    _refused(lambda d: _licence(d).update({key: bad}), rf"ultralytics.detect.*licence '{key}'")


@pytest.mark.parametrize("good", ["MIT", "Apache-2.0", "GPL-3.0-or-later", "LicenseRef-Vendor-1.2", "NOASSERTION"])
def test_spdx_ids_licence_refs_and_noassertion_load(good):
    contract = _contract(lambda d: _licence(d).update(code=good, weights=good))
    assert contract.family(DETECT).licence.code == good


@pytest.mark.parametrize("bad", ["maybe", "", None, 1, True, "Yes"])
def test_a_bad_hosted_use_value_is_refused(bad):
    _refused(lambda d: _licence(d).update(commercialHostedUse=bad), r"ultralytics.detect.*commercialHostedUse")


def test_an_unknown_obligation_is_refused():
    _refused(lambda d: _licence(d).update(obligations=["pay-us"]), r"ultralytics.detect.*unknown licence obligation 'pay-us'")
    _refused(lambda d: _licence(d).update(obligations="keep-notices"), r"ultralytics.detect.*'obligations' must be a list")
    _refused(lambda d: _licence(d).update(obligations=["keep-notices", "keep-notices"]), r"names an id twice")


def test_an_obligation_or_hosted_use_without_plain_text_is_refused():
    _refused(lambda d: d.update(obligations=[o for o in d["obligations"] if o["id"] != "attribution"]) or
             _licence(d).update(obligations=["attribution"]), r"obligation 'attribution' has no text")
    _refused(lambda d: d.update(hostedUse=[h for h in d["hostedUse"] if h["id"] != "needs-agreement"]),
             r"ultralytics.detect.*hosted use has no text")
    _refused(lambda d: d["obligations"].append({"id": "made-up", "label": "x", "help": "y"}), r"obligations\[7\].*unknown id")


def test_a_text_id_with_no_bundled_file_or_with_path_characters_is_refused():
    _refused(lambda d: _licence(d).update(texts=["MIT"]), r"ultralytics.detect.*licence text 'MIT' is not bundled")
    for bad in ("../x", "a/b", "a\\b", "..", ".", "", "x" * 80, "AGPL-3.0-only/"):
        _refused(lambda d, bad=bad: _licence(d).update(texts=[bad]), r"ultralytics.detect.*licence text")
    _refused(lambda d: _licence(d).update(texts="AGPL-3.0-only"), r"'texts' must be a list")
    _refused(lambda d: _licence(d).update(texts=[3]), r"'texts' must be a list")


@pytest.mark.parametrize("source", [
    "http://www.ultralytics.com/licensing", "ftp://x.test/a", "https:///nohost", "https://", "www.x.test/a", "",
    "https://user@x.test/a", "https://user:pw@x.test/a", "https://x.test/a b", "https://x.test/a\tb",
    "https://x.test/a\nb", "https://x.test/a\x00b", "javascript:alert(1)", "https://x.test/" + "a" * 300, 5, None,
])
def test_a_bad_source_is_refused(source):
    _refused(lambda d: _licence(d).update(source=source), r"ultralytics.detect.*licence 'source'")


def test_a_source_of_exactly_300_characters_loads():
    source = "https://x.test/" + "a" * 285
    assert len(source) == 300
    assert _contract(lambda d: _licence(d).update(source=source)).family(DETECT).licence.source == source


def test_a_future_or_malformed_checked_on_is_refused():
    tomorrow = (date.today() + timedelta(days=5)).isoformat()
    _refused(lambda d: _licence(d).update(checkedOn=tomorrow), r"ultralytics.detect.*'checkedOn' must not be in the future")
    for bad in ("2026-13-01", "yesterday", "", None, 20261221):
        _refused(lambda d, bad=bad: _licence(d).update(checkedOn=bad), r"ultralytics.detect.*'checkedOn' must be a date")
    assert _contract(lambda d: _licence(d).update(checkedOn=date.today().isoformat())).family(DETECT).licence.checked_on == date.today()


def test_an_overlong_or_non_text_warning_is_refused():
    _refused(lambda d: _licence(d).update(warning="x" * 401), r"ultralytics.detect.*'warning' is longer than 400")
    for bad in ("", "   ", 3, "bad\x07bell"):
        _refused(lambda d, bad=bad: _licence(d).update(warning=bad), r"ultralytics.detect.*'warning' must be plain text")
    assert _contract(lambda d: _licence(d).update(warning="x" * 400)).family(DETECT).licence.warning == "x" * 400


def test_a_string_licence_and_unknown_or_missing_keys_are_refused():
    _refused(lambda d: next(f for f in d["families"] if f["id"] == DETECT).update(licence="AGPL-3.0"), r"ultralytics.detect.*'licence' must be a mapping or null")
    _refused(lambda d: _licence(d).update(extra=1), r"unknown: extra")
    _refused(lambda d: _licence(d).pop("source"), r"missing: source")


@pytest.mark.parametrize("bad", ["premium", "", "Free", 3, True, ["free"]])
def test_an_unknown_tier_is_refused(bad):
    _refused(lambda d: next(f for f in d["families"] if f["id"] == DETECT).update(tier=bad), r"ultralytics.detect.*'tier' must be one of free, licensed")


# --- null and missing values --------------------------------------------------------------------

def test_a_null_or_missing_licence_and_tier_still_load_and_read_as_free():
    def blank(d):
        family = next(f for f in d["families"] if f["id"] == DETECT)
        family["licence"] = None
        family.pop("tier")
        other = next(f for f in d["families"] if f["id"] == SEGMENT)
        other.pop("licence")
        other["tier"] = None

    contract = _contract(blank)
    for family_id in (DETECT, SEGMENT):
        family = contract.family(family_id)
        assert family.licence is None and family.tier == "free"
    served = {f["id"]: f for f in contract.as_json()["families"]}
    assert served[DETECT]["licence"] is None and served[DETECT]["tier"] == "free"


def test_the_two_family_test_contract_still_parses():
    parse_training_contract((Path(__file__).with_name("training_contract_two_families.yaml")).read_text(encoding="utf-8"))


def test_a_copy_of_the_training_workers_stub_family_still_parses():
    def add(d):
        d["families"].append(copy.deepcopy(STUB_WORKER_FAMILY))
        d["parameters"][0]["families"].append("stub.detect")

    contract = _contract(add)
    stub = contract.family("stub.detect")
    assert stub.licence is None and stub.tier == "free"


# --- what ships ---------------------------------------------------------------------------------

def test_every_shipped_family_has_a_recorded_free_licence_with_a_source_and_a_date(contract):
    assert contract.families
    for family in contract.families:
        assert family.licence is not None, family.id
        assert family.licence.source.startswith("https://") and family.licence.checked_on <= date.today()
        assert family.tier == "free", family.id
        assert set(family.licence.texts) <= bundled_texts()


def test_the_bundled_agpl_text_is_the_official_one_byte_for_byte():
    data = (LICENCE_DIR / "AGPL-3.0-only.txt").read_bytes()
    assert hashlib.sha256(data).hexdigest() == AGPL_SHA256
    assert b"\r" not in data and data.startswith(b"                    GNU AFFERO GENERAL PUBLIC LICENSE")
    assert bundled_texts() == {"AGPL-3.0-only", "Apache-2.0"}


def test_the_bundled_apache_text_is_the_official_one_byte_for_byte():
    data = (LICENCE_DIR / "Apache-2.0.txt").read_bytes()
    assert hashlib.sha256(data).hexdigest() == APACHE_SHA256
    assert b"\r" not in data and b"Apache License" in data[:200]


def test_the_vocabularies_in_the_contract_are_complete_and_served(contract):
    assert tuple(o.id for o in contract.obligations) == OBLIGATIONS
    assert tuple(h.id for h in contract.hosted_use) == HOSTED_USE
    doc = contract.as_json()
    assert [o["id"] for o in doc["obligations"]] == list(OBLIGATIONS) and all(o["label"] and o["help"] for o in doc["obligations"])
    assert [h["id"] for h in doc["hostedUse"]] == list(HOSTED_USE) and all(h["label"] for h in doc["hostedUse"])
    detect = next(f for f in doc["families"] if f["id"] == DETECT)
    assert detect["licence"] == licence_json(contract.family(DETECT).licence) and detect["tier"] == "free"
    assert detect["licence"]["checkedOn"] == "2026-12-21" and detect["licence"]["commercialHostedUse"] == "needs-agreement"
    json.dumps(doc)


# --- catalogue overrides ------------------------------------------------------------------------

CATALOG_HEAD = (
    "version: 1\ntracking_models:\n  - {id: a, name: A, checkpoint: a.pt, config: a.yaml, default: true}\ntraining_models:\n"
)


# The shipped contract's ultralytics families take 'weights: catalog', so every model in these inline catalogues is pinned.
PIN = "weights: {file: m.pt, url: 'https://x.test/m.pt', sha256: '" + "b" * 64 + "'}"


def _catalog(*lines):
    return parse_catalog(CATALOG_HEAD + "\n".join(lines) + "\n")


def test_a_model_override_is_merged_with_the_family_and_the_rest_is_kept(contract, monkeypatch):
    cat = _catalog(
        f"  - {{id: plain, name: P, {PIN}}}",
        "  - id: special", "    name: S", f"    {PIN}",
        "    licence: {code: LicenseRef-Special, commercialHostedUse: 'yes', warning: Read the terms}",
    )
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: cat)
    family = contract.family(DETECT).licence
    assert effective_licence("plain") == family
    merged = effective_licence("special")
    assert (merged.code, merged.commercial_hosted_use, merged.warning) == ("LicenseRef-Special", "yes", "Read the terms")
    assert (merged.weights, merged.obligations, merged.texts, merged.source) == (family.weights, family.obligations, family.texts, family.source)


@pytest.mark.parametrize("override, text", [
    ("{code: 'bad code'}", r"training model 'm'.*licence 'code'"),
    ("{commercialHostedUse: maybe}", r"training model 'm'.*commercialHostedUse"),
    ("{texts: ['../x']}", r"training model 'm'.*licence text"),
    ("{source: 'http://x.test/a'}", r"training model 'm'.*licence 'source'"),
    ("{checkedOn: '2999-01-01'}", r"training model 'm'.*must not be in the future"),
    ("{surprise: 1}", r"training model 'm'.*unknown: surprise"),
    ("{}", r"training model 'm'.*mapping of the keys to change"),
    ("AGPL-3.0", r"training model 'm'.*mapping of the keys to change"),
])
def test_a_bad_model_override_is_refused_when_the_catalogue_is_read(override, text):
    with pytest.raises(ValueError, match=text):
        _catalog(f"  - {{id: m, name: M, {PIN}, licence: {override}}}")


def test_a_bad_model_tier_is_refused_and_a_licensed_model_makes_the_effective_tier_licensed(monkeypatch):
    with pytest.raises(ValueError, match=r"training model 'm'.*'tier' must be one of"):
        _catalog(f"  - {{id: m, name: M, {PIN}, tier: premium}}")
    cat = _catalog(
        f"  - {{id: free-one, name: F, {PIN}}}", f"  - {{id: locked, name: L, {PIN}, tier: licensed}}", f"  - {{id: explicit, name: E, {PIN}, tier: free}}",
    )
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: cat)
    assert [effective_tier(m) for m in ("free-one", "locked", "explicit")] == ["free", "licensed", "free"]


def test_a_licensed_family_makes_every_model_of_it_licensed(monkeypatch):
    def lock(d):
        next(f for f in d["families"] if f["id"] == DETECT)["tier"] = "licensed"

    locked = _contract(lock)
    monkeypatch.setattr("cvf_core.domain.training_contract.load_training_contract", lambda: locked)
    cat = _catalog(f"  - {{id: m, name: M, {PIN}}}", f"  - {{id: s, name: S, {PIN}, tier: free}}")
    monkeypatch.setattr(catalog_module, "load_catalog", lambda: cat)
    assert effective_tier("m") == effective_tier("s") == "licensed"


def test_the_shipped_catalogue_has_no_overrides_and_effective_licence_is_the_familys(contract):
    data = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    assert len(data["training_models"]) == 28
    # Only the timm models (each names its Hub card) and the RF-DETR segmentation sizes (each records its own
    # Apache-2.0 check) override the licence; none changes the tier.
    assert {m["id"] for m in data["training_models"] if "licence" in m} == {
        "timm-efficientnet-b0", "timm-convnext-tiny", "timm-vit-small",
        "rfdetr-seg-nano", "rfdetr-seg-small", "rfdetr-seg-medium", "rfdetr-seg-large", "rfdetr-seg-xlarge", "rfdetr-seg-2xlarge",
    }
    assert not any("tier" in m for m in data["training_models"])
    assert effective_licence("yolo26s-cls") == contract.family("ultralytics.classify").licence
    assert effective_licence("yolo26n") == contract.family(DETECT).licence
    assert effective_licence("yolo26n-seg") == contract.family(SEGMENT).licence
    assert effective_licence("yolo26n-obb") == contract.family("ultralytics.obb").licence
    assert effective_tier("yolo26m-obb") == "free"
    assert effective_tier("yolo26n") == "free"


def test_an_unknown_model_is_refused():
    with pytest.raises(ValueError, match="unknown training model 'nope'"):
        effective_licence("nope")
    with pytest.raises(ValueError, match="unknown training model"):
        effective_tier("nope")
    with pytest.raises(ValueError, match="unknown training model"):
        licence_files("nope", "run-1")


# --- licence files ------------------------------------------------------------------------------

def test_licence_files_hold_the_record_and_the_text_for_every_current_model():
    from cvf_core.domain.catalog import load_catalog

    for model_id in load_catalog().training_model_ids:
        files = licence_files(model_id, "run-1")
        text, digest = ("Apache-2.0.txt", APACHE_SHA256) if model_id.startswith(("rfdetr-", "timm-")) else ("AGPL-3.0-only.txt", AGPL_SHA256)
        assert sorted(files) == sorted([text, "licence.json"]), model_id
        assert hashlib.sha256(files[text]).hexdigest() == digest
        record = json.loads(files["licence.json"])
        assert set(record) == {"schema", "runId", "modelId", "family", "tier", "licence", "contractVersion", "coreVersion"}
        assert (record["schema"], record["runId"], record["modelId"], record["tier"]) == (1, "run-1", model_id, "free")
        assert record["licence"] == licence_json(effective_licence(model_id))
        assert record["contractVersion"] == 1 and record["coreVersion"]
    assert json.loads(licence_files("yolo26n-seg", "r")["licence.json"])["family"] == SEGMENT


def test_rfdetr_licence_files_are_apache_with_no_warning():
    files = licence_files("rfdetr-small", "r1")
    assert files["Apache-2.0.txt"] == (LICENCE_DIR / "Apache-2.0.txt").read_bytes()
    record = json.loads(files["licence.json"])
    assert record["family"] == "rfdetr.detect"
    assert record["licence"]["code"] == "Apache-2.0" and record["licence"]["weights"] == "Apache-2.0"
    assert record["licence"]["commercialHostedUse"] == "yes" and not record["licence"].get("warning")


def test_licence_files_for_a_model_without_a_recorded_licence_hold_only_the_record(monkeypatch):
    blank = _contract(lambda d: [f.update(licence=None) for f in d["families"]])
    monkeypatch.setattr("cvf_core.domain.training_contract.load_training_contract", lambda: blank)
    files = licence_files("yolo26n", "run-2")
    assert list(files) == ["licence.json"] and json.loads(files["licence.json"])["licence"] is None


def test_licence_files_are_stable_bytes():
    assert licence_files("yolo26n", "run-1") == licence_files("yolo26n", "run-1")


def test_a_built_wheel_carries_the_licence_texts(tmp_path):
    pytest.importorskip("build")
    import subprocess
    import sys
    import zipfile

    root = Path(__file__).parents[2]
    done = subprocess.run([sys.executable, "-m", "build", "--wheel", "--outdir", str(tmp_path), str(root)], capture_output=True)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-500:]
    wheel = next(tmp_path.glob("*.whl"))
    with zipfile.ZipFile(wheel) as z:
        assert hashlib.sha256(z.read("cvf_core/domain/licences/AGPL-3.0-only.txt")).hexdigest() == AGPL_SHA256
        assert hashlib.sha256(z.read("cvf_core/domain/licences/Apache-2.0.txt")).hexdigest() == APACHE_SHA256
    import tomllib
    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    assert f"-{version}-" in wheel.name


def test_a_trailing_newline_or_hidden_character_is_refused():
    for key in ("code", "weights"):
        _refused(lambda d, key=key: _licence(d).update({key: "MIT\n"}), rf"licence '{key}'")
    _refused(lambda d: _licence(d).update(texts=["AGPL-3.0-only\n"]), r"licence text")
    for bad in ("https://x.test/a\u200bb", "https://x.test/a\u2028b", "https://x.test/a\\b", "https://x.test:99999/a",
                "https://x.test:abc/a", "https://-x.test/a", "https://x..test/a", "https://x_y.test/a", "https://\u00e9.test/a"):
        _refused(lambda d, bad=bad: _licence(d).update(source=bad), r"licence 'source'")
    for bad in ("a\u200bb", "a\u2028b", "a\u2029b"):
        _refused(lambda d, bad=bad: _licence(d).update(warning=bad), r"'warning' must be plain text")
    assert _contract(lambda d: _licence(d).update(source="https://x.test:8443/a?b=1#c")).family(DETECT).licence.source.endswith("#c")


def test_checked_on_allows_one_day_of_slack_but_not_more():
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    assert _contract(lambda d: _licence(d).update(checkedOn=tomorrow)).family(DETECT).licence is not None
    _refused(lambda d: _licence(d).update(checkedOn=(date.today() + timedelta(days=3)).isoformat()), r"must not be in the future")


def test_an_override_whose_values_have_no_vocabulary_text_is_refused():
    def without(d, section, gone):
        d[section] = [e for e in d[section] if e["id"] != gone]

    contract_text = yaml.safe_load(CONTRACT_TEXT)
    without(contract_text, "obligations", "attribution")
    without(contract_text, "hostedUse", "no")
    contract = parse_training_contract(yaml.safe_dump(contract_text))
    with pytest.raises(ValueError, match=r"training model 'm'.*obligation 'attribution' has no text"):
        parse_catalog(CATALOG_HEAD + f"  - {{id: m, name: M, {PIN}, licence: {{obligations: [attribution]}}}}\n", contract)
    with pytest.raises(ValueError, match=r"training model 'm'.*hosted use has no text"):
        parse_catalog(CATALOG_HEAD + f"  - {{id: m, name: M, {PIN}, licence: {{commercialHostedUse: 'no'}}}}\n", contract)

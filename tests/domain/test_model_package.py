"""The model package schema: round trip, every refusal of the untrusted reader, class order, keys and checksums."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from cvf_core.blob.keys import package_key
from cvf_core.domain.model_package import (
    MAX_MANIFEST_BYTES,
    FileEntry,
    build_manifest,
    download_filename,
    model_class_names,
    package_path_ok,
    parse_manifest,
    sha256_chunks,
    sha256_file,
)
from cvf_core.domain.training_prep import class_id_remap, dataset_class_names

SHA = "9f" * 32
WEIGHTS = FileEntry("weights/best.pt", "models/best.pt", 22540123, SHA, "weights")
LICENCE = FileEntry("licence/licence.json", "models/package/licence/licence.json", 812, "ab" * 32, "licence")
TEXT = FileEntry("licence/AGPL-3.0-only.txt", "models/package/licence/AGPL-3.0-only.txt", 34523, "cd" * 32, "licence")


def build(**over):
    args = dict(
        run_id="train-3f2c", base_model="yolo26n", family="ultralytics.detect", task="detect",
        weights_file="best.pt", weights_format="ultralytics-pt", class_names=["forklift", "person", "pallet"],
        input_size=640, metrics={"map50": 0.871, "map5095": 0.642}, job_id="1001", version_id="dsv_2",
        files=[WEIGHTS, LICENCE, TEXT], created_at="2026-12-22T10:00:00+00:00",
    )
    args.update(over)
    return build_manifest(**args)


def raw(doc) -> bytes:
    return json.dumps(doc).encode("utf-8")


def test_the_example_round_trips():
    doc = build()
    assert doc["schema"] == "cvf.model-package" and doc["schemaVersion"] == 1 and doc["exports"] == []
    assert doc["coreVersion"] and doc["contractVersion"] == 1
    assert parse_manifest(raw(doc)) == doc


def mutate(fn):
    def apply(doc):
        doc = copy.deepcopy(doc)
        fn(doc)
        return doc

    return apply


def set_file(index, key, value):
    return mutate(lambda d: d["files"][index].__setitem__(key, value))


REFUSED = {
    "another schema": mutate(lambda d: d.__setitem__("schema", "other")),
    "another version": mutate(lambda d: d.__setitem__("schemaVersion", 2)),
    "version as bool": mutate(lambda d: d.__setitem__("schemaVersion", True)),
    "version as float": mutate(lambda d: d.__setitem__("schemaVersion", 1.0)),
    "extra key": mutate(lambda d: d.__setitem__("extra", 1)),
    "missing key": mutate(lambda d: d.pop("runId")),
    "run id as number": mutate(lambda d: d.__setitem__("runId", 5)),
    "empty run id": mutate(lambda d: d.__setitem__("runId", "")),
    "control in base model": mutate(lambda d: d.__setitem__("baseModel", "a\nb")),
    "input size bool": mutate(lambda d: d.__setitem__("inputSize", True)),
    "input size zero": mutate(lambda d: d.__setitem__("inputSize", 0)),
    "created at not a date": mutate(lambda d: d.__setitem__("createdAt", "yesterday")),
    "exports not empty": mutate(lambda d: d.__setitem__("exports", [{"path": "exports/m.onnx"}])),
    "exports not a list": mutate(lambda d: d.__setitem__("exports", {})),
    "dataset extra key": mutate(lambda d: d["dataset"].__setitem__("x", "y")),
    "too many class names": mutate(lambda d: d.__setitem__("classNames", ["a"] * 1001)),
    "class name too long": mutate(lambda d: d.__setitem__("classNames", ["a" * 101])),
    "class name with control": mutate(lambda d: d.__setitem__("classNames", ["a\x00b"])),
    "class name not text": mutate(lambda d: d.__setitem__("classNames", [1])),
    "too many metrics": mutate(lambda d: d.__setitem__("metrics", {f"m{i}": 1 for i in range(65)})),
    "metric key bad": mutate(lambda d: d["metrics"].__setitem__("a-b", 1)),
    "metric key long": mutate(lambda d: d["metrics"].__setitem__("a" * 41, 1)),
    "metric bool": mutate(lambda d: d["metrics"].__setitem__("map50", True)),
    "metric string": mutate(lambda d: d["metrics"].__setitem__("map50", "0.5")),
    "metric too big": mutate(lambda d: d["metrics"].__setitem__("map50", 2 ** 53)),
    "metric nested": mutate(lambda d: d["metrics"].__setitem__("map50", [1])),
    "weights file outside weights": mutate(lambda d: d["weights"].__setitem__("file", "licence/best.pt")),
    "weights file differs from entry": mutate(lambda d: d["weights"].__setitem__("file", "weights/other.pt")),
    "path traversal": set_file(0, "path", "weights/../x"),
    "path with backslash": set_file(1, "path", "licence\\x"),
    "path double slash": set_file(1, "path", "licence//x"),
    "path unknown folder": set_file(1, "path", "other/x"),
    "path trailing dot": set_file(1, "path", "licence/."),
    "path non ascii": set_file(1, "path", "licence/é.txt"),
    "path trailing newline": set_file(1, "path", "licence/a.txt\n"),
    "weights blob traversal": set_file(0, "blob", "../train-other/models/best.pt"),
    "weights blob in package": set_file(0, "blob", "models/package/weights/best.pt"),
    "weights blob absolute": set_file(0, "blob", "/models/best.pt"),
    "weights blob other run": set_file(0, "blob", "train-other/models/best.pt"),
    "licence blob elsewhere": set_file(1, "blob", "models/licence/licence.json"),
    "licence blob traversal": set_file(1, "blob", "models/package/../best.pt"),
    "role differs from folder": set_file(1, "role", "weights"),
    "unknown role": set_file(1, "role", "other"),
    "sha upper case": set_file(0, "sha256", "9F" * 32),
    "sha short": set_file(0, "sha256", "9f" * 31),
    "sha trailing newline": set_file(0, "sha256", "9f" * 32 + "\n"),
    "size negative": set_file(0, "size", -1),
    "size bool": set_file(0, "size", True),
    "size float": set_file(0, "size", 1.5),
    "size too big": set_file(0, "size", 2 ** 53),
    "file extra key": set_file(0, "extra", 1),
    "path listed twice": mutate(lambda d: d["files"].append(dict(d["files"][1]))),
    "two weights entries": mutate(
        lambda d: d["files"].append({**d["files"][0], "path": "weights/other.pt"})
    ),
    "no weights entry": mutate(lambda d: d["files"].pop(0)),
    "no files": mutate(lambda d: d.__setitem__("files", [])),
    "too many files": mutate(
        lambda d: d["files"].extend(
            {**d["files"][1], "path": f"licence/f{i}.txt", "blob": f"models/package/licence/f{i}.txt"} for i in range(32)
        )
    ),
    "too much text": mutate(lambda d: d.__setitem__("classNames", ["x" * 100] * 500)),
}


@pytest.mark.parametrize("name", REFUSED)
def test_the_reader_refuses(name):
    doc = REFUSED[name](build())
    assert parse_manifest(raw(doc)) is None


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"not json",
        b"[]",
        b"null",
        b"\xff\xfe",
        b'{"a":1,"a":2}',
        b"[" * 60000,
        b"1" * 5000,
        b"x" * (MAX_MANIFEST_BYTES + 1),
        None,
        "a string",
        12,
    ],
    ids=lambda p: repr(p)[:20],
)
def test_the_reader_never_raises_on_junk(payload):
    assert parse_manifest(payload) is None


def test_the_reader_refuses_nan_infinity_and_repeated_keys():
    text = json.dumps(build())
    assert parse_manifest(text.replace('"map50": 0.871', '"map50": NaN').encode()) is None
    assert parse_manifest(text.replace('"map50": 0.871', '"map50": Infinity').encode()) is None
    assert parse_manifest(text.replace('"map50": 0.871', '"map50": 1e999').encode()) is None
    assert parse_manifest(text.replace('"inputSize": 640', '"inputSize": 640, "inputSize": 320').encode()) is None
    assert parse_manifest(text.encode()) is not None


def test_the_reader_refuses_a_document_over_64_kib():
    assert parse_manifest(raw(build()) + b" " * MAX_MANIFEST_BYTES) is None


def test_the_builder_raises_for_what_the_reader_refuses():
    with pytest.raises(ValueError):
        build(metrics={"map50": float("nan")})
    with pytest.raises(ValueError):
        build(files=[LICENCE])
    with pytest.raises(ValueError):
        build(weights_file="../best.pt")
    with pytest.raises(ValueError):
        build(class_names=["a"] * 2000)
    with pytest.raises(ValueError):
        build(metrics={"bad key": 1})


def test_class_names_follow_the_model_index_order():
    assert model_class_names({"2": "b", "10": "c", "1": "a"}) == ["a", "b", "c"]
    assert model_class_names({2: "b", 10: "c", 1: "a"}) == ["a", "b", "c"]
    assert model_class_names({"x": "a", "-1": "b", "1.5": "c", "0": "ok", True: "t"}) == ["ok"]
    assert model_class_names({"0": "a\x00b\u202e" + "c" * 200}) == ["ab" + "c" * 98]
    assert model_class_names({"0": 5, "1": "kept"}) == ["kept"]


def test_class_names_match_class_id_remap_and_the_frozen_manifest(tmp_path):
    objects = [{"class_id": 10, "class_name": "c"}, {"class_id": 2, "class_name": "b"}, {"class_id": 1, "class_name": "a"}]
    (tmp_path / "objects.json").write_text(json.dumps(objects), encoding="utf-8")
    names = dataset_class_names(tmp_path)
    ordered = model_class_names(names)
    remap = class_id_remap(tmp_path)
    assert ordered == [names[raw_id] for raw_id in sorted(remap, key=remap.get)] == ["a", "b", "c"]
    # The API reads the same names from the version's manifest.json (string keys).
    manifest_names = {str(k): v for k, v in names.items()}
    assert model_class_names(manifest_names) == ordered


@pytest.mark.parametrize(
    "rel",
    ["model.json", "weights/best.pt", "licence/AGPL-3.0-only.txt", "licence/licence.json", "exports/model.onnx"],
)
def test_package_key_accepts(rel):
    assert package_key("train-1", rel) == f"train-1/models/package/{rel}"


@pytest.mark.parametrize(
    "rel",
    ["../x", "weights/../x", "licence//x", "licence\\x", "x", "weights/.", "weights/..", "", "model.json/", "licence/é",
     "/model.json", "Model.json", "licence/a\n", "licence/", "licence/a/b", "other/x", "licence/.hidden"],
)
def test_package_key_refuses(rel):
    with pytest.raises(ValueError):
        package_key("train-1", rel)


@pytest.mark.parametrize("run_id", ["", "a/b", "a\\b", "..", "."])
def test_package_key_refuses_a_bad_run_id(run_id):
    with pytest.raises(ValueError):
        package_key(run_id, "model.json")


def test_package_path_rules():
    assert package_path_ok("weights/best.pt") and package_path_ok("exports/a+b_c.onnx".replace("_", "-"))
    assert not package_path_ok(None) and not package_path_ok("weights/" + "a" * 101)


def test_sha256_helpers_equal_hashlib(tmp_path):
    data = b"weights" * 400000
    path = Path(tmp_path / "w.bin")
    path.write_bytes(data)
    expected = (len(data), hashlib.sha256(data).hexdigest())
    assert sha256_file(path) == expected
    assert sha256_chunks(iter([data[:1000], data[1000:]])) == expected
    assert sha256_chunks([]) == (0, hashlib.sha256(b"").hexdigest())


@pytest.mark.parametrize("bad", ['a"b', "a;b", "a\rb", "a\nb", "a\x00b", "..", "a" * 200, "a b", "é", ""])
def test_download_filename_falls_back(bad):
    assert download_filename(bad, "train-1", "best.pt") == "model-train-1.pt"


def test_download_filename():
    assert download_filename("yolo26n", "train-1", "best.pt") == "yolo26n-train-1.pt"
    assert download_filename("yolo26n", "train-1", "model.onnx") == "yolo26n-train-1.onnx"
    assert download_filename("yolo26n", 'x"y', "best.pt") == "model.pt"

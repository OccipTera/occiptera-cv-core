"""Export entries of a model package: the round trip, every refusal of the reader and the name helpers."""

import copy
import json

import pytest

from cvf_core.domain.model_package import (
    EXPORT_ID,
    MAX_EXPORTS,
    ExportEntry,
    FileEntry,
    build_manifest,
    export_download_filename,
    export_name,
    parse_manifest,
)

SHA = "9f" * 32
EXPORT_ID_A = "mx_0123456789abcdef"
EXPORT_ID_B = "mx_fedcba9876543210"
WEIGHTS = FileEntry("weights/best.pt", "models/best.pt", 22540123, SHA, "weights")
LICENCE = FileEntry("licence/licence.json", "models/package/licence/licence.json", 812, "ab" * 32, "licence")


def entry(export_id=EXPORT_ID_A, **over):
    path = export_name(export_id, ".onnx")
    fields = dict(format="onnx", path=path, blob="models/package/" + path, size=12345, sha256="cd" * 32)
    fields.update(over)
    return ExportEntry(**fields)


def build(exports=(), files=(WEIGHTS, LICENCE)):
    return build_manifest(
        run_id="train-3f2c", base_model="yolo26n", family="ultralytics.detect", task="detect",
        weights_file="best.pt", weights_format="ultralytics-pt", class_names=["a", "b"], input_size=640,
        metrics={"map50": 0.87}, job_id="1001", version_id="dsv_2", files=list(files),
        created_at="2026-12-22T10:00:00+00:00", exports=exports,
    )


def raw(doc) -> bytes:
    return json.dumps(doc).encode("utf-8")


def with_exports(rows):
    doc = build()
    doc["exports"] = rows
    return doc


def row(**over):
    out = {"format": "onnx", "path": f"exports/{EXPORT_ID_A}.onnx", "blob": f"models/package/exports/{EXPORT_ID_A}.onnx",
           "size": 10, "sha256": "ab" * 32}
    out.update(over)
    return out


def test_a_manifest_without_exports_still_has_an_empty_list():
    assert build()["exports"] == []


def test_one_onnx_export_round_trips():
    doc = build(exports=[entry()])
    assert doc["exports"] == [row(size=12345, sha256="cd" * 32)]
    assert parse_manifest(raw(doc)) == doc
    assert all(f["role"] != "exports" for f in doc["files"])  # exports never appear in files


def test_the_most_exports_round_trip():
    ids = [f"mx_{n:016x}" for n in range(MAX_EXPORTS)]
    doc = build(exports=[entry(i) for i in ids])
    assert len(parse_manifest(raw(doc))["exports"]) == MAX_EXPORTS


REFUSED = {
    "a format outside the vocabulary": row(format="tflite"),
    "an empty format": row(format=""),
    "a format that is not text": row(format=1),
    "a path with traversal": row(path="exports/../x", blob="models/package/exports/../x"),
    "a path outside exports": row(path="weights/x.onnx", blob="models/package/weights/x.onnx"),
    "a name that is not an export id": row(path="exports/model.onnx", blob="models/package/exports/model.onnx"),
    "an id with upper case hex": row(path="exports/mx_0123456789ABCDEF.onnx", blob="models/package/exports/mx_0123456789ABCDEF.onnx"),
    "an extension that does not match the format": row(path=f"exports/{EXPORT_ID_A}.pt", blob=f"models/package/exports/{EXPORT_ID_A}.pt"),
    "no extension": row(path=f"exports/{EXPORT_ID_A}", blob=f"models/package/exports/{EXPORT_ID_A}"),
    "a doubled extension": row(path=f"exports/{EXPORT_ID_A}.onnx.onnx", blob=f"models/package/exports/{EXPORT_ID_A}.onnx.onnx"),
    "a nested path": row(path="exports/a/b.onnx", blob="models/package/exports/a/b.onnx"),
    "a path that is not text": row(path=None),
    "a blob outside the package": row(blob=f"models/best.pt"),
    "a blob of another run's package": row(blob=f"../other/models/package/exports/{EXPORT_ID_A}.onnx"),
    "a blob without the package folder": row(blob=f"exports/{EXPORT_ID_A}.onnx"),
    "bad hex": row(sha256="zz" * 32),
    "upper case hex": row(sha256="AB" * 32),
    "a short hash": row(sha256="ab" * 31),
    "a negative size": row(size=-1),
    "a size that is a boolean": row(size=True),
    "a size that is a float": row(size=1.5),
    "an extra key": {**row(), "extra": 1},
    "a missing key": {k: v for k, v in row().items() if k != "size"},
}


@pytest.mark.parametrize("bad", list(REFUSED.values()), ids=list(REFUSED))
def test_the_reader_refuses_a_bad_entry(bad):
    assert parse_manifest(raw(with_exports([bad]))) is None


def test_the_reader_refuses_more_than_the_most_exports():
    rows = [row(path=f"exports/mx_{n:016x}.onnx", blob=f"models/package/exports/mx_{n:016x}.onnx") for n in range(MAX_EXPORTS + 1)]
    assert parse_manifest(raw(with_exports(rows))) is None


def test_the_reader_refuses_a_path_listed_twice():
    assert parse_manifest(raw(with_exports([row(), row()]))) is None
    assert parse_manifest(raw(with_exports([row(), row(path=f"exports/{EXPORT_ID_A.upper()}.onnx".replace("MX_", "mx_"),
                                                         blob=f"models/package/exports/{EXPORT_ID_A.upper()}.onnx".replace("MX_", "mx_"))]))) is None


def test_the_reader_refuses_an_export_path_also_listed_in_files():
    # The files reader already refuses an ``exports`` folder (it has no file role), so this is the role check at
    # work; the export reader's own "also in files" rule is a second line behind it and cannot be reached alone.
    doc = with_exports([row()])
    doc["files"].append({"path": f"exports/{EXPORT_ID_A}.onnx", "blob": f"models/package/exports/{EXPORT_ID_A}.onnx",
                         "role": "exports", "size": 1, "sha256": SHA})
    assert parse_manifest(raw(doc)) is None


def test_the_reader_refuses_exports_that_are_not_a_list():
    for value in ({}, "x", None, 5):
        doc = copy.deepcopy(build())
        doc["exports"] = value
        assert parse_manifest(raw(doc)) is None


def test_the_builder_refuses_what_the_reader_refuses():
    with pytest.raises(ValueError):
        build(exports=[entry(format="tflite")])
    with pytest.raises(ValueError):
        build(exports=[entry(), entry()])
    with pytest.raises(ValueError):
        build(exports=[entry(blob="models/best.pt")])


def test_an_export_id_must_match_whole():
    assert EXPORT_ID.fullmatch(EXPORT_ID_A)
    for bad in ("mx_0123456789abcde", "mx_0123456789abcdeg", "mx_0123456789ABCDEF", "xmx_0123456789abcdef",
                EXPORT_ID_A + "\n", EXPORT_ID_A + "0", ""):
        assert EXPORT_ID.fullmatch(bad) is None


def test_export_name_builds_the_package_path():
    assert export_name(EXPORT_ID_A, ".onnx") == f"exports/{EXPORT_ID_A}.onnx"


@pytest.mark.parametrize("export_id,extension", [
    (EXPORT_ID_A + "\n", ".onnx"), ("mx_short", ".onnx"), ("../x", ".onnx"), (None, ".onnx"),
    (EXPORT_ID_A, "/x"), (EXPORT_ID_A, ""), (EXPORT_ID_A, "onnx"), (EXPORT_ID_A, ".ONNX"), (EXPORT_ID_A, ".onnx/x"), (EXPORT_ID_A, "\\x"), (EXPORT_ID_A, ".o nnx"), (EXPORT_ID_A, None),
])
def test_export_name_refuses_a_bad_id_or_extension(export_id, extension):
    with pytest.raises(ValueError):
        export_name(export_id, extension)


def test_the_download_name_follows_the_weights_rule():
    assert export_download_filename("yolo26n", "train-3f2c", ".onnx") == "yolo26n-train-3f2c.onnx"
    assert export_download_filename("yo/lo", "train-3f2c", ".onnx") == "model-train-3f2c.onnx"
    assert export_download_filename("", "train-3f2c", ".onnx") == "model-train-3f2c.onnx"
    assert export_download_filename("a..b", "r1", ".onnx") == "model-r1.onnx"
    assert export_download_filename("yolo26n", "a/b", ".onnx") == "model.onnx"
    assert export_download_filename("yolo26n", "a\r\nb", ".onnx") == "model.onnx"

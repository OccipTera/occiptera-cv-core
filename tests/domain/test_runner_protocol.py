import json
import os

import pytest

from cvf_core.domain.runner_protocol import (
    MAX_EVENT_LINE_BYTES,
    MAX_RESULT_BYTES,
    PROTOCOL_VERSION,
    external_request,
    parse_event_line,
    parse_manifest,
    parse_result,
)

ALLOWED = ["trainBoxLoss", "map50", "maskMap50"]


def _request(**over):
    base = dict(
        run_id="r1", family="test.stub", task="detect", layout="coco-boxes", local_data_dir="/data",
        local_model_dir="/out", images="ready", parameters={"epochs": 3}, class_names=["a", "b"],
    )
    return external_request(**{**base, **over})


def test_the_external_request_holds_the_protocol_fields_and_nothing_else():
    request = _request(base_weights="/w/stub.pt")
    assert set(request) == {
        "protocol", "run_id", "family", "task", "layout", "local_data_dir", "local_model_dir", "images",
        "parameters", "class_names", "base_weights",
    }
    assert request["protocol"] == PROTOCOL_VERSION == 1
    assert request["base_weights"] == "/w/stub.pt" and _request()["base_weights"] is None
    json.dumps(request)


def test_the_external_request_refuses_a_field_of_the_wrong_kind():
    for over in (
        {"run_id": ""}, {"family": None}, {"local_data_dir": 3}, {"images": "later"}, {"parameters": []},
        {"class_names": "ab"}, {"class_names": [1]}, {"base_weights": ""}, {"base_weights": 5},
    ):
        with pytest.raises(ValueError, match="runner request"):
            _request(**over)


def _line(**record):
    return json.dumps(record)


def test_an_event_line_keeps_its_known_fields():
    record = parse_event_line(
        _line(
            timestamp="2026-12-19T10:00:00+00:00", level="warn", message="hello", curated=True, percent=12.5,
            source="x", run_id="r1", epochMetrics={"epoch": 2, "trainBoxLoss": 0.5, "map50": 1},
        ),
        ALLOWED,
    )
    assert record == {
        "timestamp": "2026-12-19T10:00:00+00:00", "level": "warn", "message": "hello", "curated": True,
        "percent": 12.5, "epochMetrics": {"epoch": 2, "trainBoxLoss": 0.5, "map50": 1},
    }
    assert parse_event_line(_line(message="x").encode(), ALLOWED) == {"level": "info", "message": "x"}


def test_an_oversize_line_is_ignored():
    at_limit = _line(message="x" * (MAX_EVENT_LINE_BYTES - 40))
    assert len(at_limit) <= MAX_EVENT_LINE_BYTES and parse_event_line(at_limit, ALLOWED) is not None
    assert parse_event_line(_line(message="x" * MAX_EVENT_LINE_BYTES), ALLOWED) is None
    assert parse_event_line((_line(message="x" * MAX_EVENT_LINE_BYTES)).encode(), ALLOWED) is None
    assert parse_event_line("é" * (MAX_EVENT_LINE_BYTES // 2 + 1), ALLOWED) is None


@pytest.mark.parametrize("raw", ["[1, 2]", '"text"', "42", "null", "", "not json", "{", b"\xff\xfe", '{"a": NaN}'])
def test_a_line_that_is_not_a_json_object_is_ignored(raw):
    assert parse_event_line(raw, ALLOWED) is None


def test_unknown_metric_ids_are_dropped():
    record = parse_event_line(_line(epochMetrics={"epoch": 1, "map50": 0.4, "madeUp": 1, "maskMap50": 0.2}), ["map50"])
    assert record["epochMetrics"] == {"epoch": 1, "map50": 0.4}
    assert parse_event_line(_line(epochMetrics={"epoch": 1, "map50": 0.4}), [])["epochMetrics"] == {"epoch": 1}


def test_a_non_finite_or_non_numeric_number_is_dropped():
    raw = '{"message": "m", "percent": 1e999, "epochMetrics": {"epoch": 1, "map50": 1e999, "trainBoxLoss": "0.5", "maskMap50": true}}'
    record = parse_event_line(raw, ALLOWED)
    assert record is not None and "percent" not in record and record["epochMetrics"] == {"epoch": 1}
    huge = _line(epochMetrics={"epoch": 1, "map50": 10 ** 400})
    assert parse_event_line(huge, ALLOWED)["epochMetrics"] == {"epoch": 1}
    assert parse_event_line('{"epochMetrics": {"epoch": 1, "map50": NaN}}', ALLOWED) is None


def test_epoch_metrics_need_a_whole_epoch_and_fields_are_checked():
    for epoch in (None, True, 1.5, "1", 0, -1):
        assert "epochMetrics" not in parse_event_line(_line(epochMetrics={"epoch": epoch, "map50": 0.4}), ALLOWED)
    assert "epochMetrics" not in parse_event_line(_line(epochMetrics={"map50": 0.4}), ALLOWED)
    assert "epochMetrics" not in parse_event_line(_line(epochMetrics=[1]), ALLOWED)
    record = parse_event_line(_line(level="loud", curated="yes", percent=101, timestamp=5, message=None), ALLOWED)
    assert record == {"level": "info", "message": ""}
    assert len(parse_event_line(_line(message="m" * 9000), ALLOWED)["message"]) == 4000


def _write(path, data):
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def test_a_result_resolves_its_weights_inside_the_output_folder(tmp_path):
    out = tmp_path / "out"
    (out / "models").mkdir(parents=True)
    weights = out / "models" / "best.pt"
    weights.write_bytes(b"w")
    for name in ("models/best.pt", str(weights)):
        result = parse_result(
            _write(out / "r.json", {"status": "completed", "bestWeightsFile": name, "metrics": {"map50": 0.5, "bad": "x"}}),
            out,
        )
        assert result.status == "completed" and result.best_weights_file == weights.resolve()
        assert result.metrics == {"map50": 0.5} and result.error is None
    failed = parse_result(_write(out / "r.json", {"status": "failed", "error": "boom"}), out)
    assert (failed.status, failed.error, failed.best_weights_file) == ("failed", "boom", None)
    assert parse_result(_write(out / "r.json", {"status": "cancelled"}), out).status == "cancelled"


def test_weights_outside_the_output_folder_are_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "secret.pt").write_bytes(b"s")
    for name in ("../secret.pt", "models/../../secret.pt", str(tmp_path / "secret.pt"), "/etc/passwd", ".", "", "a\x00b"):
        result = parse_result(_write(out / "r.json", {"status": "completed", "bestWeightsFile": name}), out)
        if name == "":
            assert result is not None and result.best_weights_file is None  # an empty name means no weights
        else:
            assert result is None, name


def test_weights_behind_a_link_out_of_the_folder_are_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (tmp_path / "secret.pt").write_bytes(b"s")
    try:
        os.symlink(tmp_path / "secret.pt", out / "best.pt")
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    assert parse_result(_write(out / "r.json", {"status": "completed", "bestWeightsFile": "best.pt"}), out) is None


def test_an_oversize_or_malformed_result_is_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    big = _write(out / "r.json", json.dumps({"status": "failed", "error": "x" * MAX_RESULT_BYTES}))
    assert big.stat().st_size > MAX_RESULT_BYTES and parse_result(big, out) is None
    for text in ('{"status": "running"}', '{"status": 1}', "{}", "[]", "nope", '{"status": NaN}'):
        assert parse_result(_write(out / "r.json", text), out) is None, text
    assert parse_result(tmp_path / "missing.json", out) is None
    assert parse_result(tmp_path, out) is None


def test_a_manifest_lists_only_files_inside_the_output_folder_with_known_types(tmp_path):
    out = tmp_path / "out"
    (out / "results").mkdir(parents=True)
    (tmp_path / "elsewhere.json").write_text("{}")
    for name in ("series", "masks", "again"):
        (out / "results" / f"{name}.json").write_text("{}")
    manifest = _write(out / "results.json", {"documents": [
        {"type": "metrics-series", "file": "results/series.json"},
        {"type": "confusion-matrix", "file": "../elsewhere.json"},
        {"type": "sample-predictions", "file": str(tmp_path / "elsewhere.json")},
        {"type": "mystery", "file": "results/x.json"},
        {"type": "sample-masks", "file": "results/masks.json"},
        {"type": "sample-masks", "file": "results/again.json"},
        {"type": 5, "file": "results/x.json"},
        {"type": "metrics-series"},
        "text",
    ]})
    entries = parse_manifest(manifest, out)
    assert [(e.type, e.file) for e in entries] == [
        ("metrics-series", (out / "results" / "series.json").resolve()),
        ("sample-masks", (out / "results" / "masks.json").resolve()),
    ]
    assert [e.type for e in parse_manifest(manifest, out, allowed_types=["sample-masks"])] == ["sample-masks"]


def test_an_unusable_manifest_gives_no_documents(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    assert parse_manifest(tmp_path / "missing.json", out) == []
    for text in ("nope", "[]", "{}", '{"documents": "x"}', '{"documents": {}}'):
        assert parse_manifest(_write(out / "m.json", text), out) == []
    too_many = {"documents": [{"type": "metrics-series", "file": f"{i}.json"} for i in range(51)]}
    assert parse_manifest(_write(out / "m.json", too_many), out) == []
    huge = _write(out / "m.json", json.dumps({"documents": [], "pad": "x" * (1024 * 1024)}))
    assert parse_manifest(huge, out) == []


def test_a_result_file_that_is_a_link_is_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    real = _write(tmp_path / "real.json", {"status": "completed"})
    try:
        os.symlink(real, out / "result.json")
    except (OSError, NotImplementedError):
        pytest.skip("symbolic links are not available here")
    assert parse_result(out / "result.json", out) is None
    assert parse_manifest(out / "result.json", out, ["a"]) == []


def test_a_manifest_outside_the_output_folder_is_refused(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    result = _write(tmp_path / "r.json", {"status": "completed"})
    manifest = _write(tmp_path / "m.json", {"documents": [{"type": "a", "file": "x.txt"}]})
    (out / "x.txt").write_text("x")
    assert parse_result(result, out) is not None  # the handler owns the result path
    assert parse_manifest(manifest, out, ["a"]) == []
    inside = _write(out / "m.json", {"documents": [{"type": "a", "file": "x.txt"}]})
    assert len(parse_manifest(inside, out, ["a"])) == 1


def test_a_folder_is_not_a_weights_or_document_file(tmp_path):
    out = tmp_path / "out"
    (out / "models").mkdir(parents=True)
    assert parse_result(_write(tmp_path / "r.json", {"status": "completed", "bestWeightsFile": "models"}), out) is None
    inside = _write(out / "m.json", {"documents": [{"type": "a", "file": "models"}, {"type": "b", "file": "gone.txt"}]})
    assert parse_manifest(inside, out, ["a", "b"]) == []


def test_metrics_are_capped_in_count_and_key_length_and_error_is_cut(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    metrics = {f"m{i}": float(i) for i in range(300)}
    metrics["k" * 65] = 1.0
    path = _write(out / "r.json", {"status": "failed", "metrics": metrics, "error": "e" * 5000})
    result = parse_result(path, out)
    assert len(result.metrics) == 100 and all(len(k) <= 64 for k in result.metrics)
    assert len(result.error) == 2000

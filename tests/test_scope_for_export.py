"""The model.export scope: exactly the export blob (write), the weights and the sample pictures (read)."""

import pytest

from cvf_core.domain.workloads import descriptor, scope_for
from cvf_core.queue.messages import QUEUE_FOR_KIND, JobKind

RUN = "train-3f2c"
EXPORT = "mx_0123456789abcdef"
REQUEST = {
    "training_run_id": RUN,
    "export_id": EXPORT,
    "weights_key": f"{RUN}/models/best.pt",
    "export_key": f"{RUN}/models/package/exports/{EXPORT}.onnx",
}


def scope(request=REQUEST):
    # job_id and run_id here are the export's own ids, never the training run's.
    return scope_for(JobKind.MODEL_EXPORT, request, "export-job", EXPORT)


def test_the_kind_rides_the_training_queue():
    assert QUEUE_FOR_KIND[JobKind.MODEL_EXPORT] == "jobs-training"
    assert JobKind.MODEL_EXPORT.value == "model.export"


def test_the_descriptor_matches_its_declaration():
    d = descriptor(JobKind.MODEL_EXPORT)
    assert (d.runtime, d.targets, d.priority, d.max_runtime_minutes, d.cancel_grace_seconds) == (
        "training", ("cloud", "machine"), 3, 15, 30)
    assert (d.resources.gpus, d.resources.min_ram_mb, d.resources.scratch_gb) == (0, 4000, 2)
    training = descriptor(JobKind.TRAINING_RUN)
    assert (d.min_connector, d.machine_default) == (training.min_connector, training.machine_default)


def test_exactly_three_things_are_allowed():
    s = scope()
    assert s.allows("training", REQUEST["export_key"], "write")
    assert s.allows("training", REQUEST["weights_key"], "read")
    assert s.allows("training", f"{RUN}/results/predictions/1.jpg", "read")
    assert s.allows("training", f"{RUN}/results/predictions/", "read")


@pytest.mark.parametrize("name,mode", [
    (f"{RUN}/models/best.pt", "write"),
    (f"{RUN}/models/package/model.json", "write"),
    (f"{RUN}/models/package/model.json", "read"),
    (f"{RUN}/models/package/licence/licence.json", "read"),
    (f"{RUN}/models/package/licence/x", "write"),
    (f"{RUN}/models/package/exports/{EXPORT}.onnx", "read"),
    (f"{RUN}/models/package/exports/mx_fedcba9876543210.onnx", "write"),
    (f"{RUN}/models/package/exports/{EXPORT}.onnx.x", "write"),
    (f"{RUN}/models/package/exports/", "write"),
    (f"model-exports/{RUN}/{EXPORT}.json", "read"),
    (f"model-exports/{RUN}/{EXPORT}.json", "write"),
    (f"{RUN}/results/predictions/1.jpg", "write"),
    (f"{RUN}/results/metrics-series.json", "read"),
    ("train-other/models/best.pt", "read"),
    ("train-other/models/package/exports/mx_0123456789abcdef.onnx", "write"),
    (f"{RUN}/models/last.pt", "read"),
    (f"/{RUN}/models/best.pt", "read"),
    (f"{RUN}/models/../models/best.pt", "read"),
])
def test_everything_else_is_refused(name, mode):
    assert not scope().allows("training", name, mode)


def test_another_container_is_refused():
    s = scope()
    assert not s.allows("datasets", REQUEST["weights_key"], "read")
    assert not s.allows("videos", REQUEST["export_key"], "write")


def test_the_dispatch_run_id_never_reaches_a_training_key():
    s = scope()
    assert not s.allows("training", f"{EXPORT}/anything", "write")
    assert not s.allows("training", f"{EXPORT}/anything", "read")


@pytest.mark.parametrize("field,value", [
    ("export_key", f"../x/models/package/exports/{EXPORT}.onnx"),
    ("export_key", f"{RUN}/../other/models/package/exports/{EXPORT}.onnx"),
    ("export_key", f"/{RUN}/models/package/exports/{EXPORT}.onnx"),
    ("export_key", f"{RUN}\\models\\package\\exports\\{EXPORT}.onnx"),
    ("weights_key", f"/{RUN}/models/best.pt"),
    ("weights_key", f"{RUN}\\models\\best.pt"),
    ("weights_key", f"{RUN}/../other/models/best.pt"),
    ("training_run_id", "../other"),
    ("training_run_id", "/other"),
    ("training_run_id", "a\\b"),
])
def test_a_hostile_template_value_yields_no_rule(field, value):
    s = scope({**REQUEST, field: value})
    hostile = REQUEST | {field: value}
    if field == "export_key":
        assert not s.allows("training", value, "write")
        assert not s.allows("training", value.replace("\\", "/").lstrip("/"), "write")
        # The other grants are untouched.
        assert s.allows("training", REQUEST["weights_key"], "read")
    elif field == "weights_key":
        assert not s.allows("training", value, "read")
        assert not s.allows("training", value.replace("\\", "/").lstrip("/"), "read")
        assert s.allows("training", REQUEST["export_key"], "write")
    else:
        assert not s.allows("training", f"{value}/results/predictions/1.jpg", "read")
        assert not s.allows("training", f"{value.replace(chr(92), '/').lstrip('/')}/results/predictions/1.jpg", "read")
    assert hostile[field] == value


def test_a_missing_field_removes_its_rule_only():
    no_export = {k: v for k, v in REQUEST.items() if k != "export_key"}
    s = scope(no_export)
    assert not s.allows("training", REQUEST["export_key"], "write")
    assert s.allows("training", REQUEST["weights_key"], "read")
    assert not scope({}).allows("training", REQUEST["weights_key"], "read")


def test_the_training_scope_cannot_reach_the_export_records():
    request = {"source_video": {"key": "1001/clip.mp4"}, "dataset_job_id": "1001"}
    s = scope_for(JobKind.TRAINING_RUN, request, "3003", RUN)
    assert s.allows("training", f"{RUN}/models/best.pt", "write")
    assert not s.allows("training", f"model-exports/{RUN}/{EXPORT}.json", "write")
    assert not s.allows("training", f"model-exports/{RUN}/{EXPORT}.json", "read")
    assert not s.allows("training", f"model-exports/{RUN}/", "write")


@pytest.mark.parametrize("value", [
    f"{RUN}/./models/best.pt", f"{RUN}//models/best.pt", f"{RUN}/models/best.pt\x00", f"{RUN}/models/best.pt\n",
    f"./{RUN}/models/best.pt", "",
])
def test_dot_empty_and_control_names_yield_no_rule_and_are_never_allowed(value):
    s = scope({**REQUEST, "weights_key": value})
    assert not s.allows("training", value, "read")
    assert not scope().allows("training", value, "read")
    assert not scope().allows("training", value.replace("best.pt", "x.jpg") if value else "x", "write")


def test_the_prefix_still_accepts_its_trailing_slash_only():
    s = scope()
    assert s.allows("training", f"{RUN}/results/predictions/", "read")
    assert not s.allows("training", f"{RUN}/results/predictions//", "read")
    assert not s.allows("training", f"{RUN}/results//predictions/1.jpg", "read")
    assert not s.allows("training", f"{RUN}/results/./predictions/1.jpg", "read")


@pytest.mark.parametrize("kind,request_,job,run,ok,mode,container", [
    (JobKind.TRACKING_RUN, {"video_key": "1001/abc.mp4"}, "1001", "a1", "1001/abc.mp4", "read", "videos"),
    (JobKind.TRAINING_RUN, {"source_video": {"key": "1001/abc.mp4"}, "dataset_job_id": "1001"}, "3003", "a3",
     "1001/abc.mp4", "read", "videos"),
])
def test_an_existing_kind_keeps_its_rule_for_a_normal_value_and_loses_it_for_a_hostile_one(
        kind, request_, job, run, ok, mode, container):
    assert scope_for(kind, request_, job, run).allows(container, ok, mode)
    key = "video_key" if kind is JobKind.TRACKING_RUN else "source_video"
    for hostile in ("/1001/abc.mp4", "1001\\abc.mp4", "1001//abc.mp4", "1001/./abc.mp4", "1001/../abc.mp4"):
        changed = {**request_, key: hostile if key == "video_key" else {"key": hostile}}
        assert not scope_for(kind, changed, job, run).allows(container, hostile, mode)
        assert not scope_for(kind, changed, job, run).allows(container, ok, mode)

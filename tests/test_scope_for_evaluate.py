"""The model.evaluate scope: one write prefix from the broker's own ids, and the version files, weights and video to read."""

import pytest

from cvf_core.domain.workloads import descriptor, offloadable, scope_for
from cvf_core.queue.messages import QUEUE_FOR_KIND, JobKind

JOB = "J"
EVAL = "ev_0123456789abcdef"
RUN = "train-" + "3f" * 16
VERSION_PREFIX = "J/dsv_0123456789ab/"
REQUEST = {
    "evaluation_id": EVAL,
    "model_run_id": RUN,
    "weights_key": f"{RUN}/models/best.pt",
    "version_prefix": VERSION_PREFIX,
    "source_video": {"key": "J/abc123.mp4"},
}


def scope(request=REQUEST, job=JOB, run=EVAL):
    return scope_for(JobKind.MODEL_EVALUATE, request, job, run)


def test_the_kind_is_machine_only_with_no_queue_entry_in_phase_1():
    assert JobKind.MODEL_EVALUATE.value == "model.evaluate"
    d = descriptor(JobKind.MODEL_EVALUATE)
    assert d.targets == ("machine",) and offloadable(JobKind.MODEL_EVALUATE)
    assert JobKind.MODEL_EVALUATE not in QUEUE_FOR_KIND


def test_the_descriptor_matches_its_declaration():
    d = descriptor(JobKind.MODEL_EVALUATE)
    assert (d.runtime, d.priority, d.max_runtime_minutes, d.cancel_grace_seconds) == ("training", 3, 20, 30)
    r = d.resources
    assert (r.gpus, r.min_vram_mb, r.min_compute_capability, r.min_ram_mb, r.scratch_gb) == (1, 2000, "7.5", 8000, 10)
    training = descriptor(JobKind.TRAINING_RUN)
    assert (d.min_connector, d.machine_default, d.visible) == (training.min_connector, training.machine_default, True)


@pytest.mark.parametrize("name", [
    f"evaluations/{JOB}/{EVAL}/evaluation.json",
    f"evaluations/{JOB}/{EVAL}/frames/1.jpg",
    f"evaluations/{JOB}/{EVAL}/frames/24.jpg",
])
def test_the_evaluations_own_prefix_is_writable(name):
    assert scope().allows("training", name, "write")


@pytest.mark.parametrize("name", [
    f"evaluations/{JOB}/{EVAL}.json",
    f"evaluations/{JOB}/ev_fedcba9876543210/x",
    f"evaluations/{JOB}/{EVAL}x/x",
    f"evaluations/{JOB}/{EVAL[:-1]}/x",
    "evaluations/",
    f"evaluations/{JOB}/",
    f"evaluations/other/{EVAL}/x",
    f"{RUN}/models/best.pt",
    f"{RUN}/models/package/model.json",
    f"{EVAL}/evaluation.json",
    f"/evaluations/{JOB}/{EVAL}/x",
    f"evaluations/{JOB}/{EVAL}/../ev_fedcba9876543210/x",
])
def test_everything_else_is_not_writable(name):
    assert not scope().allows("training", name, "write")


def test_the_prefix_comes_from_the_brokers_ids_never_the_request():
    # A request field that tries to name another folder changes nothing: only job_id and run_id build the prefix.
    hostile = {**REQUEST, "evaluation_prefix": "evaluations/J/ev_fedcba9876543210/", "run_id": "ev_fedcba9876543210"}
    s = scope(hostile)
    assert s.allows("training", f"evaluations/{JOB}/{EVAL}/evaluation.json", "write")
    assert not s.allows("training", "evaluations/J/ev_fedcba9876543210/evaluation.json", "write")


def test_nothing_is_writable_in_another_container():
    s = scope()
    for container in ("datasets", "videos", "dataset-versions", "requests"):
        assert not s.allows(container, f"evaluations/{JOB}/{EVAL}/evaluation.json", "write")


def test_reads_are_the_version_files_the_weights_and_the_video():
    s = scope()
    for name in ("objects.json", "split.json", "manifest.json", "labels/000001.txt"):
        assert s.allows("dataset-versions", VERSION_PREFIX + name, "read")
    assert s.allows("training", REQUEST["weights_key"], "read")
    assert s.allows("videos", "J/abc123.mp4", "read")
    assert s.allows("dataset-versions", "J/abc123.mp4", "read")


@pytest.mark.parametrize("container,name", [
    ("dataset-versions", VERSION_PREFIX + "masks/000001_obj1.png"),
    ("dataset-versions", VERSION_PREFIX + "manifest.json.bak"),
    ("dataset-versions", VERSION_PREFIX + "objects.jsonx"),
    ("dataset-versions", "J/dsv_fedcba987654/objects.json"),
    ("dataset-versions", "J/source/other.mp4"),
    ("dataset-versions", "J/source/"),
    ("videos", "J/other.mp4"),
    ("videos", "J/"),
    ("training", f"{RUN}/models/last.pt"),
    ("training", f"{RUN}/results/metrics-series.json"),
    ("training", f"evaluations/{JOB}/{EVAL}.json"),
    ("training", f"evaluations/{JOB}/{EVAL}/evaluation.json"),
    ("datasets", "J/objects.json"),
])
def test_nothing_else_is_readable(container, name):
    assert not scope().allows(container, name, "read")


def test_no_read_rule_covers_the_kept_source_folder_beyond_the_one_blob():
    d = descriptor(JobKind.MODEL_EVALUATE)
    for rule in d.artifacts.read:
        if rule.prefix is not None:
            assert not rule.prefix.startswith("{job_id}/source") and "source" not in rule.prefix
    s = scope()
    assert not s.allows("dataset-versions", "J/source/", "read")
    assert not s.allows("dataset-versions", "J/source/abc123.mp4.jpg", "read")


def test_a_request_without_the_fields_gets_no_reads_and_still_only_its_write_prefix():
    s = scope({"evaluation_id": EVAL})
    assert not s.allows("training", REQUEST["weights_key"], "read")
    assert not s.allows("videos", "J/abc123.mp4", "read")
    assert s.allows("training", f"evaluations/{JOB}/{EVAL}/evaluation.json", "write")


def test_a_hostile_weights_key_does_not_widen_the_scope():
    s = scope({**REQUEST, "weights_key": "../other/models/best.pt"})
    assert not s.allows("training", "../other/models/best.pt", "read")
    assert not s.allows("training", "other/models/best.pt", "read")

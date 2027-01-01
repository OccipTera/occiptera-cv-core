"""The model.predict scope: one write prefix from the broker's own ids, and the weights plus the one input to read."""

import pytest

from cvf_core.domain.workloads import descriptor, offloadable, scope_for
from cvf_core.queue.messages import QUEUE_FOR_KIND, JobKind

JOB = "J"
PRED = "pr_0123456789abcdef"
OTHER_PRED = "pr_fedcba9876543210"
RUN = "train-" + "3f" * 16
WEIGHTS = f"{RUN}/models/best.pt"
IMAGE_REQUEST = {
    "prediction_id": PRED,
    "model_run_id": RUN,
    "weights_key": WEIGHTS,
    "source_image_key": "J/some-upload",
}
VIDEO_REQUEST = {
    "prediction_id": PRED,
    "model_run_id": RUN,
    "weights_key": WEIGHTS,
    "source_video": {"key": "J/abc123.mp4"},
}


def scope(request=IMAGE_REQUEST, job=JOB, run=PRED):
    return scope_for(JobKind.MODEL_PREDICT, request, job, run)


def test_the_kind_is_machine_only_with_no_queue_entry_in_phase_1():
    assert JobKind.MODEL_PREDICT.value == "model.predict"
    d = descriptor(JobKind.MODEL_PREDICT)
    assert d.targets == ("machine",) and offloadable(JobKind.MODEL_PREDICT)
    assert JobKind.MODEL_PREDICT not in QUEUE_FOR_KIND


def test_the_descriptor_matches_its_declaration():
    d = descriptor(JobKind.MODEL_PREDICT)
    assert (d.runtime, d.priority, d.max_runtime_minutes, d.cancel_grace_seconds) == ("training", 3, 20, 30)
    r = d.resources
    assert (r.gpus, r.min_vram_mb, r.min_compute_capability, r.min_ram_mb, r.scratch_gb) == (1, 2000, "7.5", 8000, 10)
    training = descriptor(JobKind.TRAINING_RUN)
    assert (d.min_connector, d.machine_default, d.visible) == (training.min_connector, training.machine_default, True)


@pytest.mark.parametrize("name", [
    f"predictions/{JOB}/{PRED}/prediction.json",
    f"predictions/{JOB}/{PRED}/picture.jpg",
    f"predictions/{JOB}/{PRED}/frames/1.jpg",
])
def test_the_predictions_own_prefix_is_writable(name):
    assert scope().allows("training", name, "write")


@pytest.mark.parametrize("name", [
    f"predictions/{JOB}/{PRED}.json",
    f"predictions/{JOB}/{PRED}.img",
    f"predictions/{JOB}/{OTHER_PRED}/prediction.json",
    f"predictions/{JOB}/{PRED[:-1]}/prediction.json",
    f"predictions/{JOB}/{PRED}x/prediction.json",
    f"predictions/{OTHER_PRED}/{PRED}/prediction.json",
    f"prediction-sources/{JOB}/{JOB}/{PRED}",
    f"prediction-sources/other/{JOB}/{PRED}",
    WEIGHTS,
    f"{RUN}/models/package/model.json",
    f"{PRED}/prediction.json",
    f"/predictions/{JOB}/{PRED}/prediction.json",
    f"predictions/{JOB}/{PRED}/../{OTHER_PRED}/prediction.json",
])
def test_everything_else_is_not_writable(name):
    assert not scope().allows("training", name, "write")


def test_the_prefix_comes_from_the_brokers_ids_never_the_request():
    # A request field that tries to name another folder changes nothing: only job_id and run_id build the prefix.
    hostile = {**IMAGE_REQUEST, "prediction_prefix": f"predictions/{JOB}/{OTHER_PRED}/", "run_id": OTHER_PRED}
    s = scope(hostile)
    assert s.allows("training", f"predictions/{JOB}/{PRED}/prediction.json", "write")
    assert not s.allows("training", f"predictions/{JOB}/{OTHER_PRED}/prediction.json", "write")


def test_nothing_is_writable_in_another_container():
    s = scope()
    for container in ("datasets", "videos", "dataset-versions", "requests"):
        assert not s.allows(container, f"predictions/{JOB}/{PRED}/prediction.json", "write")


@pytest.mark.parametrize("container,name", [
    ("training", WEIGHTS),
    ("training", f"predictions/{JOB}/{PRED}.img"),
    ("training", f"predictions/{JOB}/{PRED}.json"),
    ("training", f"predictions/{JOB}/{OTHER_PRED}/prediction.json"),
    ("training", f"prediction-sources/{JOB}/{JOB}/{PRED}"),
    ("training", f"{RUN}/models/last.pt"),
    ("training", f"{RUN}/results/metrics-series.json"),
    ("videos", "J/abc123.mp4"),
    ("videos", "J/other.mp4"),
    ("dataset-versions", "J/abc123.mp4"),
    ("dataset-versions", "J/dsv_0123456789ab/objects.json"),
    ("datasets", "J/objects.json"),
])
def test_an_image_run_reads_only_its_weights_and_its_own_picture(container, name):
    # The picture a prediction was run on is readable only when the request says there is one, and never by name
    # from the request: the readable name is always the broker's own predictions/{job_id}/{run_id}.img.
    s = scope()
    assert s.allows(container, name, "read") is (name in (WEIGHTS, f"predictions/{JOB}/{PRED}.img"))


def test_a_video_run_reads_its_weights_and_its_video_but_no_picture():
    s = scope(VIDEO_REQUEST)
    assert s.allows("training", WEIGHTS, "read")
    assert s.allows("videos", "J/abc123.mp4", "read")
    assert not s.allows("training", f"predictions/{JOB}/{PRED}.img", "read")
    assert not s.allows("videos", "J/other.mp4", "read")


def test_a_request_without_the_fields_gets_no_reads_and_still_only_its_write_prefix():
    s = scope({"prediction_id": PRED})
    assert not s.allows("training", WEIGHTS, "read")
    assert not s.allows("videos", "J/abc123.mp4", "read")
    assert not s.allows("training", f"predictions/{JOB}/{PRED}.img", "read")
    assert s.allows("training", f"predictions/{JOB}/{PRED}/prediction.json", "write")


def test_a_hostile_weights_key_does_not_widen_the_scope():
    s = scope({**IMAGE_REQUEST, "weights_key": "../other/models/best.pt"})
    assert not s.allows("training", "../other/models/best.pt", "read")
    assert not s.allows("training", "other/models/best.pt", "read")


def test_a_hostile_source_image_key_does_not_name_another_blob():
    # `source_image_key` only decides whether the picture rule applies; the name it grants is the broker's own.
    s = scope({**IMAGE_REQUEST, "source_image_key": f"predictions/{JOB}/{OTHER_PRED}.img"})
    assert s.allows("training", f"predictions/{JOB}/{PRED}.img", "read")
    assert not s.allows("training", f"predictions/{JOB}/{OTHER_PRED}.img", "read")


def test_a_source_video_that_is_not_a_key_grants_no_video_read():
    s = scope({**IMAGE_REQUEST, "source_video": {"key": "../../other/video.mp4"}})
    assert not s.allows("videos", "../../other/video.mp4", "read")
    assert not s.allows("videos", "other/video.mp4", "read")

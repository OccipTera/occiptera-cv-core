"""A training run may read the source video from the live job or from the copy kept after the job was deleted, and nothing else."""

import pytest

from cvf_core.domain.workloads import scope_for
from cvf_core.queue.messages import JobKind

RUN = "train-" + "3f" * 16
REQUEST = {
    "version_prefix": "J/dsv_0123456789ab/",
    "dataset_job_id": "J",
    "source_video": {"key": "J/source/clip.mp4"},
}


def scope():
    return scope_for(JobKind.TRAINING_RUN, REQUEST, "J", RUN)


@pytest.mark.parametrize("container", ["videos", "dataset-versions"])
def test_the_named_source_video_is_readable_in_the_live_and_the_kept_container(container):
    assert scope().allows(container, "J/source/clip.mp4", "read")


@pytest.mark.parametrize("container,name", [
    ("videos", "J/source/other.mp4"),
    ("dataset-versions", "J/source/other.mp4"),
    ("dataset-versions", "K/source/clip.mp4"),
    ("dataset-versions", "J/source/"),
])
def test_no_other_video_is_readable(container, name):
    assert not scope().allows(container, name, "read")


def test_the_kept_video_is_never_writable():
    assert not scope().allows("dataset-versions", "J/source/clip.mp4", "write")
    assert not scope().allows("videos", "J/source/clip.mp4", "write")

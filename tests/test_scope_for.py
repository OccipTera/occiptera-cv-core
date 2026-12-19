"""The scope evaluator: what one run attempt may read and write through the broker.

Covers every offloadable kind, training with and without a published version,
hostile values and nested request fields.
"""

from cvf_core.domain.workloads import scope_for
from cvf_core.queue.messages import JobKind


def test_tracking_scope_allows_its_video_and_dataset_and_nothing_else():
    scope = scope_for(JobKind.TRACKING_RUN, {"video_key": "1001/abc.mp4"}, "1001", "a1")
    assert scope.allows("videos", "1001/abc.mp4", "read")
    assert scope.allows("datasets", "1001/masks/000001_obj1.png", "read")
    assert scope.allows("datasets", "1001/masks/000001_obj1.png", "write")
    assert not scope.allows("datasets", "1002/masks/000001_obj1.png", "read")
    assert not scope.allows("videos", "1002/other.mp4", "read")
    assert not scope.allows("training", "a1/models/best.pt", "read")
    assert not scope.allows("videos", "1001/abc.mp4", "write")


def test_reanchor_scope_uses_the_dataset_job_id_not_its_own():
    request = {"video_key": "2002/clip.mp4", "dataset_job_id": "1001"}
    scope = scope_for(JobKind.REANCHOR_RUN, request, "2002", "a2")
    assert scope.allows("videos", "2002/clip.mp4", "read")
    assert scope.allows("datasets", "1001/objects.json", "read")
    assert scope.allows("datasets", "1001/masks/000001_obj1.png", "write")
    assert not scope.allows("datasets", "2002/objects.json", "read")
    assert not scope.allows("datasets", "3003/objects.json", "write")


def test_training_scope_with_a_published_version_reads_the_version_not_the_draft():
    request = {
        "dataset_job_id": "1001",
        "version_prefix": "1001/dsv_20261125000000/",
        "source_video": {"key": "1001/abc.mp4"},
    }
    scope = scope_for(JobKind.TRAINING_RUN, request, "3003", "a3")
    assert scope.allows("dataset-versions", "1001/dsv_20261125000000/objects.json", "read")
    assert scope.allows("dataset-versions", "1001/dsv_20261125000000/split.json", "read")
    assert scope.allows("dataset-versions", "1001/dsv_20261125000000/labels/000000.txt", "read")
    # 'only' limits the version prefix to the listed files and folders.
    assert not scope.allows("dataset-versions", "1001/dsv_20261125000000/masks/000000_obj1.png", "read")
    assert not scope.allows("dataset-versions", "1001/dsv_20261125000000/objects.json.bak", "read")
    # The draft is not readable when a version was published.
    assert not scope.allows("datasets", "1001/objects.json", "read")
    assert scope.allows("videos", "1001/abc.mp4", "read")
    assert scope.allows("training", "a3/models/best.pt", "write")
    assert not scope.allows("training", "a4/models/best.pt", "write")
    assert not scope.allows("training", "a3/models/best.pt", "read")


def test_training_scope_without_a_version_reads_the_draft():
    request = {
        "dataset_job_id": "1001",
        "source_video": {"key": "1001/abc.mp4"},
    }
    scope = scope_for(JobKind.TRAINING_RUN, request, "3003", "a3")
    assert scope.allows("datasets", "1001/objects.json", "read")
    assert scope.allows("datasets", "1001/masks/000001_obj1.png", "read")
    assert not scope.allows("dataset-versions", "1001/dsv_20261125000000/objects.json", "read")
    assert scope.allows("videos", "1001/abc.mp4", "read")


def test_training_scope_with_a_non_string_version_prefix_falls_back_to_the_draft():
    request = {
        "dataset_job_id": "1001",
        "version_prefix": 42,  # not a string: the version rule does not apply
        "source_video": {"key": "1001/abc.mp4"},
    }
    scope = scope_for(JobKind.TRAINING_RUN, request, "3003", "a3")
    assert scope.allows("datasets", "1001/objects.json", "read")
    assert not scope.allows("dataset-versions", "1001/dsv_20261125000000/objects.json", "read")


def test_a_missing_nested_field_makes_the_rule_not_apply():
    # No source_video at all: the video rule does not apply, the rest still does.
    request = {"dataset_job_id": "1001"}
    scope = scope_for(JobKind.TRAINING_RUN, request, "3003", "a3")
    assert not scope.allows("videos", "1001/abc.mp4", "read")
    assert scope.allows("datasets", "1001/objects.json", "read")
    # A nested field that is not a dict: the dotted path does not resolve.
    request = {"dataset_job_id": "1001", "source_video": "not-a-dict"}
    scope = scope_for(JobKind.TRAINING_RUN, request, "3003", "a3")
    assert not scope.allows("videos", "1001/abc.mp4", "read")


def test_the_selftest_scope_writes_only_its_own_result_folder():
    scope = scope_for(JobKind.COMPUTE_SELFTEST, {}, "4004", "a4")
    assert scope.allows("requests", "selftest/a4/result.json", "write")
    assert not scope.allows("requests", "selftest/a5/result.json", "write")
    assert not scope.allows("requests", "selftest/a4/result.json", "read")
    assert not scope.allows("datasets", "1001/objects.json", "read")


def test_hostile_values_are_refused_or_make_the_rule_not_apply():
    scope = scope_for(JobKind.TRACKING_RUN, {"video_key": "1001/abc.mp4"}, "1001", "a1")
    # Path traversal never matches.
    assert not scope.allows("datasets", "../1001/objects.json", "read")
    assert not scope.allows("datasets", "1001/../../etc/passwd", "write")
    # A name that is not in normal form is refused, not repaired: "/1001/x" is a different blob from "1001/x".
    assert scope.allows("datasets", "1001/objects.json", "read")
    assert not scope.allows("datasets", "/1001/objects.json", "read")
    assert not scope.allows("datasets", "1001\\objects.json", "read")
    # A traversal hidden behind a backslash is still refused.
    assert not scope.allows("datasets", "1001\\..\\objects.json", "read")
    # A hostile video key in the request makes the video rule not apply,
    # it does not open a hole.
    scope = scope_for(JobKind.TRACKING_RUN, {"video_key": "../../other/video.mp4"}, "1001", "a1")
    assert not scope.allows("videos", "other/video.mp4", "read")
    assert not scope.allows("videos", "1001/abc.mp4", "read")
    # The dataset rule, built from the run's own job id, still applies.
    assert scope.allows("datasets", "1001/objects.json", "read")


def test_a_prefix_matches_only_whole_names_under_it():
    scope = scope_for(JobKind.TRACKING_RUN, {"video_key": "1001/abc.mp4"}, "1001", "a1")
    assert scope.allows("datasets", "1001/x", "read")
    assert not scope.allows("datasets", "10010/x", "read")


def test_an_unknown_mode_is_refused():
    scope = scope_for(JobKind.TRACKING_RUN, {"video_key": "1001/abc.mp4"}, "1001", "a1")
    try:
        scope.allows("datasets", "1001/objects.json", "delete")
    except ValueError as exc:
        assert "mode" in str(exc)
    else:
        raise AssertionError("a mode other than read/write must be refused")


def test_the_scope_is_pure():
    request = {"video_key": "1001/abc.mp4"}
    first = scope_for(JobKind.TRACKING_RUN, request, "1001", "a1")
    second = scope_for(JobKind.TRACKING_RUN, dict(request), "1001", "a1")
    assert first.allows("videos", "1001/abc.mp4", "read") == second.allows("videos", "1001/abc.mp4", "read")
    assert first.allows("datasets", "1001/objects.json", "write") == second.allows("datasets", "1001/objects.json", "write")


def test_training_scope_reads_masks_only_when_the_request_asks_for_them():
    request = {
        "dataset_job_id": "1001",
        "version_prefix": "1001/dsv_20261125000000/",
        "source_video": {"key": "1001/abc.mp4"},
    }
    plain = scope_for(JobKind.TRAINING_RUN, request, "3003", "a3")
    assert not plain.allows("dataset-versions", "1001/dsv_20261125000000/masks/000000_obj1.png", "read")

    wanted = scope_for(JobKind.TRAINING_RUN, {**request, "dataset_masks": "masks/"}, "3003", "a3")
    assert wanted.allows("dataset-versions", "1001/dsv_20261125000000/masks/000000_obj1.png", "read")
    assert wanted.allows("dataset-versions", "1001/dsv_20261125000000/labels/000000.txt", "read")
    # Read only, and only this run's own version.
    assert not wanted.allows("dataset-versions", "1001/dsv_20261125000000/masks/000000_obj1.png", "write")
    assert not wanted.allows("dataset-versions", "1002/dsv_20261125000000/masks/000000_obj1.png", "read")
    assert not wanted.allows("dataset-versions", "1001/dsv_20261125000000/objects.json.bak", "read")
    assert not wanted.allows("datasets", "1001/masks/000001_obj1.png", "read")

    not_text = scope_for(JobKind.TRAINING_RUN, {**request, "dataset_masks": True}, "3003", "a3")
    assert not not_text.allows("dataset-versions", "1001/dsv_20261125000000/masks/000000_obj1.png", "read")

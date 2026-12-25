"""The evaluation key builders: fixed shapes, every id checked, the record outside the evaluation's own folder."""

from __future__ import annotations

import pytest

from cvf_core.blob import keys
from cvf_core.domain.evaluation import MAX_WORST_FRAMES

JOB = "1001"
EVAL = "ev_0123456789abcdef"


def test_layouts():
    assert keys.evaluation_record_key(JOB, EVAL) == "evaluations/1001/ev_0123456789abcdef.json"
    assert keys.evaluation_prefix(JOB, EVAL) == "evaluations/1001/ev_0123456789abcdef/"
    assert keys.evaluation_document_key(JOB, EVAL) == "evaluations/1001/ev_0123456789abcdef/evaluation.json"
    assert keys.evaluation_frame_key(JOB, EVAL, 1) == "evaluations/1001/ev_0123456789abcdef/frames/1.jpg"
    assert keys.evaluation_frame_key(JOB, EVAL, 24).endswith("/frames/24.jpg")


def test_the_record_is_not_under_the_evaluations_own_prefix():
    assert not keys.evaluation_record_key(JOB, EVAL).startswith(keys.evaluation_prefix(JOB, EVAL))


def test_the_frame_limit_is_the_documents_worst_frame_limit():
    assert keys.MAX_EVALUATION_FRAMES == MAX_WORST_FRAMES


@pytest.mark.parametrize("bad", [
    "", "ev_", "ev_0123456789abcde", "ev_0123456789abcdef0", "ev_0123456789ABCDEF", "EV_0123456789abcdef",
    "ev_0123456789abcdef/", "ev_0123456789abcdef\n", "../ev_0123456789abcdef", "ev_0123456789abcdeg", " ev_0123456789abcdef",
    "train-0123456789abcdef0123456789abcdef", None, 5,
])
@pytest.mark.parametrize("builder", [
    keys.evaluation_record_key, keys.evaluation_prefix, keys.evaluation_document_key,
    lambda job, ev: keys.evaluation_frame_key(job, ev, 1),
])
def test_a_bad_evaluation_id_is_refused(builder, bad):
    with pytest.raises(ValueError, match="evaluation id"):
        builder(JOB, bad)


@pytest.mark.parametrize("job", ["", "a/b", "..", "a\\b", "a b", "a\n"])
def test_a_bad_job_id_is_refused(job):
    with pytest.raises(ValueError, match="job id"):
        keys.evaluation_prefix(job, EVAL)


@pytest.mark.parametrize("index", [0, 25, -1, True, 1.0, "1", None])
def test_a_frame_index_outside_1_to_24_is_refused(index):
    with pytest.raises(ValueError, match="index"):
        keys.evaluation_frame_key(JOB, EVAL, index)


def test_the_id_patterns():
    assert keys.EVALUATION_ID.fullmatch(EVAL)
    assert not keys.EVALUATION_ID.fullmatch(EVAL + "x")
    assert keys.TRAINING_RUN_ID.fullmatch("train-" + "0f" * 16)
    for bad in ("train-" + "0f" * 15, "train-" + "0F" * 16, "train-" + "0f" * 16 + "\n", "run-" + "0f" * 16):
        assert not keys.TRAINING_RUN_ID.fullmatch(bad)

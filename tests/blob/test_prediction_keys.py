"""The prediction key builders: fixed shapes, every id checked, the record and the uploaded picture outside the run's own folder."""

from __future__ import annotations

import pytest

from cvf_core.blob import keys

JOB = "1001"
SOURCE_JOB = "2002"
PRED = "pr_0123456789abcdef"


def test_layouts():
    assert keys.prediction_record_key(JOB, PRED) == "predictions/1001/pr_0123456789abcdef.json"
    assert keys.prediction_image_key(JOB, PRED) == "predictions/1001/pr_0123456789abcdef.img"
    assert keys.prediction_prefix(JOB, PRED) == "predictions/1001/pr_0123456789abcdef/"
    assert keys.prediction_document_key(JOB, PRED) == "predictions/1001/pr_0123456789abcdef/prediction.json"
    assert keys.prediction_picture_key(JOB, PRED) == "predictions/1001/pr_0123456789abcdef/picture.jpg"
    assert keys.prediction_source_key(SOURCE_JOB, JOB, PRED) == "prediction-sources/2002/1001/pr_0123456789abcdef"


def test_the_record_and_the_uploaded_picture_are_not_under_the_predictions_own_prefix():
    prefix = keys.prediction_prefix(JOB, PRED)
    assert not keys.prediction_record_key(JOB, PRED).startswith(prefix)
    assert not keys.prediction_image_key(JOB, PRED).startswith(prefix)


def test_the_source_marker_names_the_job_the_prediction_came_from():
    # The marker sits under the source job's own folder, so one job's markers never list another's.
    assert keys.prediction_source_key(SOURCE_JOB, JOB, PRED).startswith(f"prediction-sources/{SOURCE_JOB}/")
    assert not keys.prediction_source_key(JOB, SOURCE_JOB, PRED).startswith(f"prediction-sources/{SOURCE_JOB}/")


@pytest.mark.parametrize("bad", [
    "", "pr_", "pr_0123456789abcde", "pr_0123456789abcdef0", "pr_0123456789ABCDEF", "PR_0123456789abcdef",
    "pr_0123456789abcdef/", "pr_0123456789abcdef\n", "../pr_0123456789abcdef", "pr_0123456789abcdeg",
    " pr_0123456789abcdef", "ev_0123456789abcdef", None, 5,
])
@pytest.mark.parametrize("builder", [
    keys.prediction_record_key, keys.prediction_image_key, keys.prediction_prefix, keys.prediction_document_key,
    keys.prediction_picture_key,
    lambda job, pred: keys.prediction_source_key(SOURCE_JOB, job, pred),
])
def test_a_bad_prediction_id_is_refused(builder, bad):
    with pytest.raises(ValueError, match="prediction id"):
        builder(JOB, bad)


@pytest.mark.parametrize("job", ["", "a/b", "..", "a\\b", "a b", "a\n"])
def test_a_bad_job_id_is_refused(job):
    with pytest.raises(ValueError, match="job id"):
        keys.prediction_prefix(job, PRED)
    with pytest.raises(ValueError, match="job id"):
        keys.prediction_source_key(job, JOB, PRED)
    with pytest.raises(ValueError, match="job id"):
        keys.prediction_source_key(SOURCE_JOB, job, PRED)


def test_the_id_pattern():
    assert keys.PREDICTION_ID.fullmatch(PRED)
    assert not keys.PREDICTION_ID.fullmatch(PRED + "x")
    assert not keys.PREDICTION_ID.fullmatch(PRED[:-1])
    assert not keys.PREDICTION_ID.fullmatch("pr_" + "0123456789abcde\n")

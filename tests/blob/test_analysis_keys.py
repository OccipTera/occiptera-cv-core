"""The version and analysis key builders check their ids; the layouts are the contract the API and the media worker share."""

from __future__ import annotations

import pytest

from cvf_core.blob import keys

JOB = "1001"
VERSION = "dsv_0123456789ab"


def test_layouts():
    assert keys.version_prefix(JOB, VERSION) == "1001/dsv_0123456789ab/"
    assert keys.version_key(JOB, VERSION, "labels/000001.txt") == "1001/dsv_0123456789ab/labels/000001.txt"
    assert keys.version_analysis_prefix(JOB, VERSION) == "1001/analysis/dsv_0123456789ab/"
    assert keys.version_health_key(JOB, VERSION) == "1001/analysis/dsv_0123456789ab/health.json"
    assert keys.kept_video_key(JOB, "clip.mp4") == "1001/source/clip.mp4"


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "ver_1", "a\\b", "dsv_0123456789AB", "dsv_0123456789a", "dsv_0123456789abc", ".."])
def test_a_bad_version_id_is_refused_everywhere(bad):
    for call in (
        lambda: keys.version_prefix(JOB, bad),
        lambda: keys.version_key(JOB, bad, "objects.json"),
        lambda: keys.version_analysis_prefix(JOB, bad),
        lambda: keys.version_health_key(JOB, bad),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "a\\b", ".."])
def test_a_bad_job_id_is_refused_everywhere(bad):
    for call in (
        lambda: keys.version_prefix(bad, VERSION),
        lambda: keys.version_key(bad, VERSION, "objects.json"),
        lambda: keys.version_health_key(bad, VERSION),
        lambda: keys.kept_video_key(bad, "clip.mp4"),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("bad", ["a/b.mp4", "", "..", "a\\b.mp4", "../b.mp4", "source/clip.mp4"])
def test_a_bad_video_file_is_refused(bad):
    with pytest.raises(ValueError):
        keys.kept_video_key(JOB, bad)

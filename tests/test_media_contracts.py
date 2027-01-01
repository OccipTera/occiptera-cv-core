"""The #74 contracts: the new kind, old messages, the probe and playback documents and the tunables."""

import pytest
from pydantic import ValidationError

from cvf_core.domain.media_contracts import (
    PlaybackRequest,
    PlaybackResult,
    PlaybackState,
    ProbeFrameFields,
    ProbeRequest,
    ScrubLayout,
)
from cvf_core.domain.workloads import descriptor
from cvf_core.queue.messages import QUEUE_FOR_KIND, SCHEMA_VERSION, JobKind, JobMessage
from cvf_core.settings.tunables import load_tunables, render_reference


def test_the_playback_kind_is_cloud_only_on_its_own_queue():
    assert JobKind("media.playback") is JobKind.MEDIA_PLAYBACK
    assert QUEUE_FOR_KIND[JobKind.MEDIA_PLAYBACK] == "jobs-playback"
    d = descriptor(JobKind.MEDIA_PLAYBACK)
    assert (d.runtime, d.targets, d.offloadable, d.artifacts) == ("media", ("cloud",), False, None)


@pytest.mark.parametrize("kind", ["media.probe", "tracking.run", "dataset.export"])
def test_old_messages_read_unchanged(kind):
    wire = (f'{{"schemaVersion":1,"kind":"{kind}","jobId":"1001","attemptId":"a1",'
            '"requestRef":"1001/a1.json","enqueuedAt":"2026-01-01T00:00:00+00:00","traceId":""}')
    message = JobMessage.from_wire(wire)
    assert SCHEMA_VERSION == 1
    assert message.to_wire() == wire


def test_an_old_probe_request_and_result_still_read():
    old = {"job_id": "1", "video_id": "v.mp4", "video_container": "source-videos", "video_key": "1/v.mp4",
           "etag": "e", "size_bytes": 5, "limits": {}}
    assert ProbeRequest.model_validate(old).refresh is False
    assert ProbeRequest.model_validate({**old, "refresh": True}).refresh is True
    fields = ProbeFrameFields.model_validate({"width": 1920, "frameCount": 10, "video_id": "v.mp4"})
    assert fields.model_dump(exclude_none=True) == {}


def test_probe_fields_are_camel_case_on_the_wire():
    wire = {"frameTableKey": "1/v.mp4.frames.json.gz", "displayWidth": 2160, "displayHeight": 3840, "rotation": 90,
            "vfr": True, "maxDriftFrames": 6.5, "maxKeyframeGapSeconds": 0.5, "bitRate": 61_500_000,
            "pixFmt": "yuv420p", "profile": "High", "indexAtStart": False}
    assert ProbeFrameFields.model_validate(wire).model_dump(by_alias=True) == wire
    for bad in ({"rotation": 45}, {"displayWidth": 0}, {"maxDriftFrames": float("nan")}):
        with pytest.raises(ValidationError):
            ProbeFrameFields.model_validate({**wire, **bad})


def test_playback_documents():
    request = {"job_id": "1", "video_id": "v.mp4", "video_container": "source-videos", "video_key": "1/v.mp4",
               "etag": "e", "targetHeight": 1080, "maxrate": 8_000_000, "crf": 23}
    assert PlaybackRequest.model_validate(request).model_dump(by_alias=True) == request
    for bad in ({"etag": ""}, {"targetHeight": 10}, {"maxrate": 0}, {"crf": 99}):
        with pytest.raises(ValidationError):
            PlaybackRequest.model_validate({**request, **bad})

    ready = PlaybackResult.model_validate({"video_id": "v.mp4", "state": "ready", "playbackKey": "1/v.mp4.playback.mp4",
                                           "playbackEtag": "x", "sizeBytes": 9})
    assert ready.state is PlaybackState.READY
    assert ready.model_dump(by_alias=True)["playbackEtag"] == "x"
    failed = PlaybackResult.model_validate({"video_id": "v.mp4", "state": "failed", "reason": "frames_differ",
                                            "firstMismatch": 12})
    assert failed.first_mismatch == 12
    assert PlaybackResult.model_validate({"video_id": "v.mp4", "state": "skipped"}).playback_key is None
    for bad in ({"state": "ready"}, {"state": "done"}, {"state": "failed", "firstMismatch": -1}):
        with pytest.raises(ValidationError):
            PlaybackResult.model_validate({"video_id": "v.mp4", **bad})


def test_the_sprite_layout_is_typed_and_bounded():
    layout = {"cols": 10, "rows": 3, "count": 25, "tileWidth": 160, "tileHeight": 90, "intervalSeconds": 1.04}
    result = PlaybackResult.model_validate({"video_id": "v.mp4", "state": "skipped", "scrub": layout})
    assert isinstance(result.scrub, ScrubLayout)
    assert result.model_dump(by_alias=True)["scrub"] == layout
    for bad in ({"cols": 11}, {"count": 31}, {"count": 0}, {"rows": 401}, {"tileWidth": 5000},
                {"tileHeight": 1}, {"intervalSeconds": 0}, {"intervalSeconds": float("inf")}):
        with pytest.raises(ValidationError):
            ScrubLayout.model_validate({**layout, **bad})
    with pytest.raises(ValidationError):
        ScrubLayout.model_validate({"cols": 1})


def test_the_new_tunables_and_their_bounds():
    t = load_tunables({})
    assert (t.video_range_max_bytes, t.review_batch_max_frames) == (8 * 1024**2, 64)
    assert t.rate_limit_video_per_minute == 6000
    assert t.playback_copy_enabled is False
    assert (t.playback_copy_max_height, t.playback_copy_max_bitrate) == (1080, 12_000_000)
    assert (t.playback_copy_max_keyframe_seconds, t.playback_copy_crf, t.playback_copy_maxrate) == (2.0, 23, 14_000_000)
    assert (t.playback_copy_disk_budget_bytes, t.playback_copy_timeout_seconds) == (6 * 1024**3, 14400)
    assert load_tunables({"PLAYBACK_COPY_ENABLED": "True"}).playback_copy_enabled is True
    assert load_tunables({"PLAYBACK_COPY_ENABLED": "0"}).playback_copy_enabled is False
    for name, value in (
        ("PLAYBACK_COPY_ENABLED", "yes please"), ("VIDEO_RANGE_MAX_BYTES", "1048575"),
        ("VIDEO_RANGE_MAX_BYTES", str(64 * 1024**2 + 1)), ("REVIEW_BATCH_MAX_FRAMES", "65"),
    ):
        with pytest.raises(ValueError, match=name):
            load_tunables({name: value})
    assert "| `PLAYBACK_COPY_ENABLED` | bool | `false` |" in render_reference()


def test_the_dataset_health_tunables_and_their_bounds():
    t = load_tunables({})
    assert (t.health_auto_start, t.health_max_active_per_user, t.health_max_failed_per_version, t.health_max_seconds) == (True, 2, 3, 1200)
    assert load_tunables({"HEALTH_AUTO_START": "false"}).health_auto_start is False
    assert load_tunables({"HEALTH_MAX_ACTIVE_PER_USER": "0"}).health_max_active_per_user == 0
    for name, bad in (("HEALTH_MAX_ACTIVE_PER_USER", "-1"), ("HEALTH_MAX_FAILED_PER_VERSION", "0"), ("HEALTH_MAX_SECONDS", "10"), ("HEALTH_MAX_SECONDS", "99999")):
        with pytest.raises(Exception, match=name):
            load_tunables({name: bad})
    reference = render_reference()
    for env in ("HEALTH_AUTO_START", "HEALTH_MAX_ACTIVE_PER_USER", "HEALTH_MAX_FAILED_PER_VERSION", "HEALTH_MAX_SECONDS"):
        assert f"`{env}`" in reference


def test_the_dataset_health_staging_caps_are_tunables_with_bounds():
    t = load_tunables({})
    assert (t.health_max_staged_files, t.health_max_staged_bytes) == (50_000, 512 * 1024**2)
    changed = load_tunables({"HEALTH_MAX_STAGED_FILES": "1000", "HEALTH_MAX_STAGED_BYTES": str(2 * 1024**3)})
    assert (changed.health_max_staged_files, changed.health_max_staged_bytes) == (1000, 2 * 1024**3)
    for name, bad in (("HEALTH_MAX_STAGED_FILES", "10"), ("HEALTH_MAX_STAGED_FILES", "2000000"),
                      ("HEALTH_MAX_STAGED_BYTES", "1000"), ("HEALTH_MAX_STAGED_BYTES", str(32 * 1024**3))):
        with pytest.raises(Exception, match=name):
            load_tunables({name: bad})
    reference = render_reference()
    assert "`HEALTH_MAX_STAGED_FILES`" in reference and "`HEALTH_MAX_STAGED_BYTES`" in reference

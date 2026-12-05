"""The documents of the media probe and the playback copy: what the API asks and the media worker answers.

Request documents keep the envelope names the other requests use (``job_id``, ``video_key`` ...); the new
fields are camelCase on the wire. Every probe field is optional, so results written before them still read.
Dump with ``model_dump(by_alias=True)``.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel


class ProbeRequest(BaseModel):
    """The ``media.probe`` request document."""

    model_config = ConfigDict(extra="ignore")

    job_id: str = Field(min_length=1, max_length=64)
    video_id: str = Field(min_length=1, max_length=255)
    video_container: str = Field(min_length=1, max_length=63)
    video_key: str = Field(min_length=1, max_length=1024)
    etag: str = Field(default="", max_length=256)
    size_bytes: int = Field(default=0, ge=0)
    limits: dict[str, Any]
    # Rebuild only the frame table and the probe fields of a video that already passed: no limit re-check.
    refresh: bool = False


class _Wire(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore",
                              allow_inf_nan=False)


class ProbeFrameFields(_Wire):
    """The fields the probe result adds (beside ``width``, ``fps``, ``frameCount`` and the rest)."""

    frame_table_key: str | None = Field(default=None, max_length=1024)
    display_width: int | None = Field(default=None, ge=1)
    display_height: int | None = Field(default=None, ge=1)
    rotation: Literal[0, 90, 180, 270] | None = None  # degrees clockwise
    vfr: bool | None = None  # more than one distinct frame duration
    max_drift_frames: float | None = Field(default=None, ge=0)
    max_keyframe_gap_seconds: float | None = Field(default=None, ge=0)
    bit_rate: int | None = Field(default=None, ge=0)  # bits per second
    pix_fmt: str | None = Field(default=None, max_length=64)
    profile: str | None = Field(default=None, max_length=64)
    index_at_start: bool | None = None


class PlaybackRequest(BaseModel):
    """The ``media.playback`` request document."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    job_id: str = Field(min_length=1, max_length=64)
    video_id: str = Field(min_length=1, max_length=255)
    video_container: str = Field(min_length=1, max_length=63)
    video_key: str = Field(min_length=1, max_length=1024)
    etag: str = Field(min_length=1, max_length=256)  # the copy is made from exactly these bytes
    target_height: int = Field(alias="targetHeight", ge=144, le=4320)
    maxrate: int = Field(ge=100_000, le=200_000_000)  # bits per second
    crf: int = Field(ge=0, le=51)


class PlaybackState(str, Enum):
    READY = "ready"
    FAILED = "failed"
    SKIPPED = "skipped"


class ScrubLayout(_Wire):
    """How the timeline preview sprite is laid out: what the probe's ``scrub`` holds, and the playback copy's.

    The bounds follow the ``scrub_*`` settings (at most 400 pictures, ten to a row, 640 pixels wide).
    """

    cols: int = Field(ge=1, le=10)
    rows: int = Field(ge=1, le=400)
    count: int = Field(ge=1, le=400)
    tile_width: int = Field(ge=32, le=640)
    tile_height: int = Field(ge=2, le=65535)  # the largest side a JPEG can have
    interval_seconds: float = Field(gt=0, le=7 * 86400)

    @model_validator(mode="after")
    def _pictures_fit_the_grid(self) -> ScrubLayout:
        if self.count > self.cols * self.rows:
            raise ValueError("count does not fit in cols x rows")
        return self


class PlaybackResult(_Wire):
    """The ``media.playback`` result. ``ready`` always names the copy and its ETag."""

    video_id: str = Field(alias="video_id", min_length=1, max_length=255)
    state: PlaybackState
    playback_key: str | None = Field(default=None, max_length=1024)
    playback_etag: str | None = Field(default=None, max_length=256)
    size_bytes: int | None = Field(default=None, ge=0)
    reason: str | None = Field(default=None, max_length=200)  # a stable code, never tool output
    first_mismatch: int | None = Field(default=None, ge=0)  # the first frame the copy got wrong
    scrub: ScrubLayout | None = None  # the timeline sprite cut from the same decode

    @model_validator(mode="after")
    def _ready_has_a_copy(self) -> PlaybackResult:
        if self.state is PlaybackState.READY and not (self.playback_key and self.playback_etag):
            raise ValueError("a ready playback copy needs playbackKey and playbackEtag")
        return self


__all__ = ["PlaybackRequest", "PlaybackResult", "PlaybackState", "ProbeFrameFields", "ProbeRequest", "ScrubLayout"]

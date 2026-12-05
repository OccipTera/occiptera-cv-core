"""The frame table: the one truth for time <-> frame of a video (pure, no I/O).

Frame ``n`` is the n-th decoded frame in **presentation order** (0-based): the index tracking, export, boxes
and the player all use. The media worker builds the table during the probe, the API validates it before
serving it, and it is stored at ``keys.frame_table_key`` as gzip JSON::

    {"v":1,"timescale":90000,"firstPts":0,"count":105296,"runs":[[n,delta],...],"keyframes":[...],"rotation":0}

* ``timescale``: ticks per second of every time below.
* ``firstPts``: presentation time of frame 0 in ticks, after any edit list. It may be above or below zero.
* ``runs``: one duration per frame, in presentation order, run-length encoded as ``[frames, ticks]``. The
  duration of frame i is the gap to frame i+1; the last one is how long the last frame stays up. The frame
  counts sum to ``count`` and every duration is at least one tick, so times are strictly increasing.
* ``keyframes``: frame indexes (presentation order, increasing) of the keyframes.
* ``rotation``: degrees **clockwise** the stored picture is turned for display: 0, 90, 180 or 270.

A video whose frames cannot be put in a strict order (two with one presentation time) has no frame table:
:class:`FrameTableError` is raised and the consumer treats the video as not frame-exact.
"""

from __future__ import annotations

import gzip
import json
import operator
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

from cvf_core.settings.tunables import get_tunables

FRAME_TABLE_VERSION = 1
ROTATIONS = (0, 90, 180, 270)
MAX_TIMESCALE = 2**32 - 1
# The largest integer a browser holds exactly; no time in a table goes past it in either direction.
MAX_TICKS = 2**53 - 1
# Upper bound of the JSON a table of N frames can need: a run (``[1,<delta>],``) and a keyframe per frame.
_BYTES_PER_FRAME = 32
_BYTES_BASE = 1024


class FrameTableError(ValueError):
    """The data is not a valid frame table, or is larger than allowed."""


def _int(value: object, name: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise FrameTableError(f"{name} must be an integer from {low} to {high}")
    return value


def _index(value: object, name: str) -> int:
    """An integer of any integer type (a numpy one too), never a float or a bool."""
    if isinstance(value, bool):
        raise FrameTableError(f"{name} must be an integer")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise FrameTableError(f"{name} must be an integer") from None


@dataclass(frozen=True)
class FrameTable:
    """A validated frame table. Building one with inconsistent values raises :class:`FrameTableError`."""

    timescale: int
    first_pts: int
    count: int
    runs: list[tuple[int, int]]
    keyframes: list[int]
    rotation: int = 0
    v: int = FRAME_TABLE_VERSION

    def __post_init__(self) -> None:
        if type(self.v) is not int or self.v != FRAME_TABLE_VERSION:
            raise FrameTableError(f"unsupported frame table version {self.v!r}")
        _int(self.timescale, "timescale", 1, MAX_TIMESCALE)
        _int(self.first_pts, "firstPts", -MAX_TICKS, MAX_TICKS)
        _int(self.count, "count", 1, MAX_TICKS)
        if type(self.rotation) is not int or self.rotation not in ROTATIONS:
            raise FrameTableError(f"rotation must be one of {ROTATIONS}")

        if not isinstance(self.runs, (list, tuple)) or not 0 < len(self.runs) <= self.count:
            raise FrameTableError("runs must be a non-empty list no longer than count")
        runs: list[tuple[int, int]] = []
        frames = ticks = 0
        for run in self.runs:
            if not isinstance(run, (list, tuple)) or len(run) != 2:
                raise FrameTableError("each run must be [frames, ticks]")
            length = _int(run[0], "run length", 1, self.count)
            delta = _int(run[1], "frame duration", 1, MAX_TICKS)
            frames += length
            ticks += length * delta
            runs.append((length, delta))
        if frames != self.count:
            raise FrameTableError(f"runs cover {frames} frames, count says {self.count}")
        if self.first_pts + ticks > MAX_TICKS:
            raise FrameTableError("the video's end time is out of range")

        if not isinstance(self.keyframes, (list, tuple)) or len(self.keyframes) > self.count:
            raise FrameTableError("keyframes must be a list no longer than count")
        previous = -1
        for frame in self.keyframes:
            previous = _int(frame, "keyframe", previous + 1, self.count - 1)

        object.__setattr__(self, "runs", runs)
        object.__setattr__(self, "keyframes", list(self.keyframes))

    # -- building ---------------------------------------------------------------

    @classmethod
    def from_pts(
        cls,
        timescale: int,
        pts: Sequence[int],
        *,
        durations: Sequence[int] | None = None,
        keyframes: Sequence[int] = (),
        rotation: int = 0,
    ) -> FrameTable:
        """Build a table from per-frame presentation times given in **any order** (usually decode order).

        For an MP4: ``pts[i]`` is sample i's decode time (``stts``) plus its composition offset (``ctts``),
        moved by the edit list; frames the edit list leaves out are not passed in. ``durations`` and
        ``keyframes`` use the same order as ``pts`` (``keyframes`` are 0-based positions in ``pts``: an
        ``stss`` sample number minus one); both are re-mapped to presentation order here. Without
        ``durations``, or when the last frame's is not positive, the last frame lasts as long as the one
        before it. ``rotation`` is degrees clockwise and may be any multiple of 90.
        """
        times = [_index(value, "pts") for value in pts]
        count = len(times)
        if not count:
            raise FrameTableError("a frame table needs at least one frame")
        if durations is not None and len(durations) != count:
            raise FrameTableError("durations and pts differ in length")
        order = sorted(range(count), key=times.__getitem__)
        deltas = [times[order[i + 1]] - times[order[i]] for i in range(count - 1)]
        if any(delta <= 0 for delta in deltas):
            raise FrameTableError("two frames share one presentation time")
        last = _index(durations[order[-1]], "duration") if durations is not None else 0
        if last <= 0:
            last = deltas[-1] if deltas else 1
        deltas.append(last)

        runs: list[list[int]] = []
        for delta in deltas:
            if runs and runs[-1][1] == delta:
                runs[-1][0] += 1
            else:
                runs.append([1, delta])

        wanted = {_index(position, "keyframe") for position in keyframes}
        if any(not 0 <= position < count for position in wanted):
            raise FrameTableError("a keyframe position is outside the video")
        presented = [frame for frame, position in enumerate(order) if position in wanted]

        angle = _index(rotation, "rotation") % 360
        return cls(
            timescale=_index(timescale, "timescale"), first_pts=times[order[0]], count=count,
            runs=[(length, delta) for length, delta in runs], keyframes=presented, rotation=angle,
        )

    # -- reading ----------------------------------------------------------------

    def _ticks(self) -> list[int]:
        """The presentation time of every frame, in ticks."""
        times: list[int] = []
        now = self.first_pts
        for length, delta in self.runs:
            times.extend(range(now, now + length * delta, delta))
            now += length * delta
        return times

    def times(self) -> list[float]:
        """The presentation time of every frame in seconds, ``count`` long and strictly increasing."""
        return [tick / self.timescale for tick in self._ticks()]

    def same_frames(self, other: FrameTable, tolerance_ticks: int = 1) -> tuple[bool, int | None]:
        """Whether ``other`` holds the same frames at the same times: ``(True, None)`` or ``(False, index)``.

        Call it on the source's table with the copy's. Each frame's time is measured **from its own video's
        first frame**, so a copy that starts at another time (ffmpeg's ``-start_at_zero``) still matches:
        a player must therefore find each video's offset from its first presented frame. Times may differ by
        ``tolerance_ticks`` ticks of this table's timescale, and always by less than half this table's shortest
        frame duration, so a coarse timescale cannot hide a shifted frame (durations of 1 or 2 ticks need equal
        ticks). The timescales may differ (the comparison is exact integer arithmetic). ``index`` is the first frame that differs; when one video is just shorter, it is
        the first frame the other does not have. Rotation, keyframes and the last frame's duration are not
        compared: a copy is stored upright and has its own keyframes.
        """
        if tolerance_ticks < 0:
            raise ValueError("tolerance_ticks must not be negative")
        mine, theirs = self._ticks(), other._ticks()
        allowed = tolerance_ticks * other.timescale
        half_frame = min(delta for _, delta in self.runs) * other.timescale
        for index, (a, b) in enumerate(zip(mine, theirs)):
            apart = abs((a - mine[0]) * other.timescale - (b - theirs[0]) * self.timescale)
            if apart > allowed or 2 * apart >= half_frame:
                return False, index
        if self.count != other.count:
            return False, min(self.count, other.count)
        return True, None

    # -- wire -------------------------------------------------------------------

    def to_bytes(self) -> bytes:
        """The stored form: gzip JSON (the same table always gives the same bytes)."""
        document = {
            "v": self.v, "timescale": self.timescale, "firstPts": self.first_pts, "count": self.count,
            "runs": self.runs, "keyframes": self.keyframes, "rotation": self.rotation,
        }
        return gzip.compress(json.dumps(document, separators=(",", ":")).encode("ascii"), mtime=0)

    @classmethod
    def from_bytes(cls, data: bytes, *, max_frames: int | None = None) -> FrameTable:
        """Read and check a stored table. ``max_frames`` defaults to the ``media_max_frames`` setting.

        Every bound is checked before the work it limits: the compressed and decompressed sizes (a gzip
        bomb stops at the cap), the number of JSON elements, then ``count`` and the consistency of the table.
        """
        limit_frames = get_tunables().media_max_frames if max_frames is None else max_frames
        limit = _BYTES_BASE + limit_frames * _BYTES_PER_FRAME
        if len(data) > limit:
            raise FrameTableError("the frame table is too large")
        inflater = zlib.decompressobj(wbits=31)  # gzip only
        try:
            text = inflater.decompress(data, limit + 1)
        except zlib.error:
            raise FrameTableError("the frame table is not gzip data") from None
        if len(text) > limit:
            raise FrameTableError("the frame table is too large")
        if not inflater.eof or inflater.unused_data:
            raise FrameTableError("the frame table is cut short or has trailing data")
        # A run is two numbers and a keyframe one: more separators than that is not a table of this size.
        if text.count(b",") > 3 * limit_frames + 64 or text.count(b"[") > limit_frames + 16 or text.count(b"{") > 16:
            raise FrameTableError("the frame table is too large")
        try:
            document = json.loads(text)
        except (ValueError, RecursionError):
            raise FrameTableError("the frame table is not valid JSON") from None
        if not isinstance(document, dict):
            raise FrameTableError("the frame table must be a JSON object")
        try:
            version, timescale, first_pts = document["v"], document["timescale"], document["firstPts"]
            count, runs = document["count"], document["runs"]
            keyframes, rotation = document["keyframes"], document["rotation"]
        except KeyError as exc:
            raise FrameTableError(f"the frame table has no {exc.args[0]!r}") from None
        if type(count) is int and count > limit_frames:
            raise FrameTableError(f"the frame table has more than {limit_frames} frames")
        return cls(timescale=timescale, first_pts=first_pts, count=count, runs=runs,
                   keyframes=keyframes, rotation=rotation, v=version)


__all__ = ["FRAME_TABLE_VERSION", "ROTATIONS", "FrameTable", "FrameTableError"]

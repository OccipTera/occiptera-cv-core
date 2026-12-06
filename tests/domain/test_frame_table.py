"""The frame table: round trip, bounds, reordering and the copy check. Frame accuracy depends on these."""

import gzip
import json

import pytest

from cvf_core.domain.frame_table import FrameTable, FrameTableError

# 50 consecutive ``stts`` runs (entries 716-765) of the owner's 13.5 GB Arc Raiders recording (timescale 90000,
# 25483 entries, 105296 frames, no ``ctts``): jitter around 1500 ticks and two stalls of 6392 and 5894 ticks.
ARC_RAIDERS_RUNS = [
    (1, 1496), (1, 1507), (1, 1496), (1, 1512), (2, 1489), (1, 1516), (1, 1492), (3, 1503), (1, 1492), (1, 1511),
    (1, 1489), (109, 1500), (1, 1491), (2, 1503), (2, 1494), (3, 1505), (2, 1492), (1, 1511), (7, 1498), (1, 1513),
    (14, 1499), (1, 1517), (1, 1503), (1, 1487), (136, 1500), (1, 6392), (1, 1505), (1, 1534), (1, 1443), (1, 1487),
    (1, 5894), (1, 1495), (2, 1486), (1, 1536), (3, 1489), (2, 1532), (1, 1442), (1, 1488), (1, 1578), (1, 1441),
    (1, 1488), (1, 1579), (1, 1442), (1, 1488), (1, 1577), (1, 1444), (3, 1489), (2, 1532), (1, 1445), (1, 1489),
]


def sample_table(runs=ARC_RAIDERS_RUNS, **kwargs) -> FrameTable:
    """Built the way the media worker builds it from ``stts``: each sample's decode time and duration."""
    pts, durations, now = [], [], 0
    for length, delta in runs:
        for _ in range(length):
            pts.append(now)
            durations.append(delta)
            now += delta
    return FrameTable.from_pts(90000, pts, durations=durations, keyframes=range(0, len(pts), 30), **kwargs)


def document(**changes) -> dict:
    base = {"v": 1, "timescale": 90000, "firstPts": 0, "count": 4, "runs": [[4, 1500]], "keyframes": [0], "rotation": 0}
    return {**base, **changes}


def packed(doc) -> bytes:
    return gzip.compress(json.dumps(doc).encode())


def test_real_variable_rate_runs_round_trip():
    table = sample_table()
    assert table.runs == ARC_RAIDERS_RUNS
    assert table.count == sum(length for length, _ in ARC_RAIDERS_RUNS) == 327
    again = FrameTable.from_bytes(table.to_bytes())
    assert again == table
    assert table.to_bytes() == again.to_bytes()

    times = again.times()
    assert len(times) == 327
    assert times[0] == 0.0
    assert all(b > a for a, b in zip(times, times[1:]))
    # The stall: the frame before it stays up 6392 ticks (71 ms), and nothing is averaged away.
    stall = sum(length for length, _ in ARC_RAIDERS_RUNS[:25])
    assert times[stall + 1] - times[stall] == pytest.approx(6392 / 90000)


def test_wire_form_is_gzip_json_with_the_documented_keys():
    table = FrameTable.from_pts(1000, [7, 17, 27], keyframes=[0], rotation=90)
    assert json.loads(gzip.decompress(table.to_bytes())) == {
        "v": 1, "timescale": 1000, "firstPts": 7, "count": 3, "runs": [[3, 10]], "keyframes": [0], "rotation": 90,
    }


def test_ctts_reordering_gives_presentation_order():
    # Decode order I P B B P B B, composition offsets as x264 writes them (no edit list: the start is 3000).
    dts = [0, 1500, 3000, 4500, 6000, 7500, 9000]
    offsets = [3000, 6000, 1500, 1500, 6000, 1500, 1500]
    pts = [d + o for d, o in zip(dts, offsets)]
    assert pts == [3000, 7500, 4500, 6000, 12000, 9000, 10500]
    # Keyframes are positions in decode order: sample 0, and sample 4 (the P here marked as one).
    table = FrameTable.from_pts(90000, pts, durations=[1500] * 7, keyframes=[0, 4])
    assert table.first_pts == 3000
    assert table.runs == [(7, 1500)]
    assert table.keyframes == [0, 6]  # decode sample 4 is presented last
    assert table.times() == [(3000 + 1500 * n) / 90000 for n in range(7)]


def test_the_last_duration_is_that_of_the_frame_presented_last():
    table = FrameTable.from_pts(1000, [0, 20, 10], durations=[10, 99, 10])
    assert table.runs == [(2, 10), (1, 99)]
    assert FrameTable.from_pts(1000, [0, 10, 25]).runs == [(1, 10), (2, 15)]
    assert FrameTable.from_pts(1000, [0, 10], durations=[10, 0]).runs == [(2, 10)]
    assert FrameTable.from_pts(1000, [5]).runs == [(1, 1)]


def test_non_zero_and_negative_starts_are_kept():
    late = FrameTable.from_pts(1000, [1400, 1433, 1466])
    assert late.first_pts == 1400
    assert late.times() == [1.4, 1.433, 1.466]
    early = FrameTable.from_pts(1000, [-33, 0, 33])
    assert FrameTable.from_bytes(early.to_bytes()).times() == [-0.033, 0.0, 0.033]


@pytest.mark.parametrize("given, stored", [(0, 0), (90, 90), (180, 180), (270, 270), (-90, 270), (360, 0)])
def test_rotation_is_stored_clockwise_in_quarter_turns(given, stored):
    assert FrameTable.from_pts(1000, [0, 1], rotation=given).rotation == stored


@pytest.mark.parametrize("kwargs", [
    {"timescale": 1000, "pts": []},
    {"timescale": 1000, "pts": [0, 10, 10]},            # two frames at one time cannot be told apart
    {"timescale": 1000, "pts": [0.0, 1.0]},
    {"timescale": 0, "pts": [0]},
    {"timescale": 1000, "pts": [0], "rotation": 45},
    {"timescale": 1000, "pts": [0, 1], "keyframes": [2]},
    {"timescale": 1000, "pts": [0, 1], "durations": [1]},
])
def test_from_pts_refuses_what_cannot_be_exact(kwargs):
    with pytest.raises(FrameTableError):
        FrameTable.from_pts(kwargs.pop("timescale"), kwargs.pop("pts"), **kwargs)


@pytest.mark.parametrize("changes", [
    {"v": 2}, {"v": True},
    {"timescale": 0}, {"timescale": 90000.0}, {"timescale": 2**32},
    {"firstPts": 0.5}, {"firstPts": 2**53}, {"firstPts": 2**53 - 1},
    {"count": 0}, {"count": 3}, {"count": 5}, {"count": "4"},
    {"runs": []}, {"runs": [[4, 0]]}, {"runs": [[4, -1]]}, {"runs": [[0, 1500], [4, 1500]]},
    {"runs": [[4]]}, {"runs": [4, 1500]}, {"runs": {"4": 1500}}, {"runs": [[4, 1500.0]]},
    {"runs": [[2**60, 1500]]}, {"runs": [[4, 2**53]]},
    {"keyframes": [4]}, {"keyframes": [-1]}, {"keyframes": [2, 1]}, {"keyframes": [1, 1]}, {"keyframes": None},
    {"rotation": 45}, {"rotation": -90}, {"rotation": "0"},
])
def test_from_bytes_rejects_inconsistent_tables(changes):
    with pytest.raises(FrameTableError):
        FrameTable.from_bytes(packed(document(**changes)))


def test_from_bytes_rejects_what_is_not_a_table():
    good = FrameTable.from_bytes(packed(document())).to_bytes()
    missing = document()
    del missing["keyframes"]
    for data in (
        b"", b"not gzip", good[:-4], good + good, packed([1, 2]), packed(missing),
        gzip.compress(b"{"), gzip.compress(b"\xff\xfe\x00"), gzip.compress(b"[" * 5000),
        gzip.compress(b'{"v":' + b"9" * 6000 + b"}"),
    ):
        with pytest.raises(FrameTableError):
            FrameTable.from_bytes(data)


def test_from_bytes_bounds_the_frame_count_by_the_setting(monkeypatch):
    data = sample_table().to_bytes()
    assert FrameTable.from_bytes(data, max_frames=327).count == 327
    with pytest.raises(FrameTableError):
        FrameTable.from_bytes(data, max_frames=326)

    from cvf_core.settings.tunables import Tunables

    monkeypatch.setattr("cvf_core.domain.frame_table.get_tunables", lambda: Tunables({"media_max_frames": 100}))
    with pytest.raises(FrameTableError):
        FrameTable.from_bytes(data)


def test_from_bytes_stops_a_gzip_bomb_at_the_cap():
    bomb = gzip.compress(b" " * 50_000_000 + b"{}")
    assert len(bomb) < 100_000
    with pytest.raises(FrameTableError, match="too large"):
        FrameTable.from_bytes(bomb, max_frames=10_000)
    with pytest.raises(FrameTableError, match="too large"):
        FrameTable.from_bytes(b"x" * 2000, max_frames=1)  # compressed bytes are bounded too
    with pytest.raises(FrameTableError, match="too large"):
        FrameTable.from_bytes(gzip.compress(b"[" + b"0," * 400 + b"0]"), max_frames=10)  # element count


def test_the_largest_values_fit_the_size_cap():
    frames = 1000
    runs = [(1, 4_000_000_000 + n) for n in range(frames)]
    table = FrameTable(timescale=2**32 - 1, first_pts=0, count=frames, runs=runs, keyframes=list(range(frames)))
    assert FrameTable.from_bytes(table.to_bytes(), max_frames=frames) == table


def test_same_frames_accepts_a_copy_within_one_tick_and_another_start():
    source = sample_table()
    ticks = source._ticks()
    copy = FrameTable.from_pts(90000, [t + 9000 + (n % 2) for n, t in enumerate(ticks)])
    assert source.same_frames(copy) == (True, None)
    finer = FrameTable.from_pts(180000, [2 * t for t in ticks])
    assert source.same_frames(finer) == (True, None)
    upright = FrameTable.from_pts(90000, ticks, rotation=0)
    assert sample_table(rotation=90).same_frames(upright) == (True, None)


def test_same_frames_finds_the_first_differing_frame():
    source = sample_table()
    ticks = source._ticks()
    moved = list(ticks)
    moved[200] += 2
    moved[250] += 2
    assert source.same_frames(FrameTable.from_pts(90000, moved)) == (False, 200)
    assert source.same_frames(FrameTable.from_pts(90000, moved), tolerance_ticks=2) == (True, None)
    # A dropped frame shows where it went missing; a short copy at the first frame it lacks.
    assert source.same_frames(FrameTable.from_pts(90000, ticks[:100] + ticks[101:])) == (False, 100)
    assert source.same_frames(FrameTable.from_pts(90000, ticks[:-1])) == (False, 326)
    assert source.same_frames(FrameTable.from_pts(90000, [*ticks, ticks[-1] + 1500])) == (False, 327)
    # A constant-rate re-encode of a variable-rate source is not the same frames.
    constant = FrameTable.from_pts(90000, [1500 * n for n in range(source.count)])
    assert source.same_frames(constant) == (False, 1)
    with pytest.raises(ValueError):
        source.same_frames(source, tolerance_ticks=-1)


def test_same_frames_never_tolerates_half_a_frame_or_more_on_a_coarse_timescale():
    def table(timescale, ticks):
        return FrameTable.from_pts(timescale, ticks)

    source = table(30, [0, 1, 2, 3, 4])
    assert source.same_frames(table(30, [0, 2, 3, 4, 5])) == (False, 1)
    assert source.same_frames(table(30, [0, 2, 3, 4, 5]), tolerance_ticks=100) == (False, 1)
    assert source.same_frames(table(30, [7, 8, 9, 10, 11])) == (True, None)
    assert table(60, [0, 2, 4]).same_frames(table(60, [0, 3, 4])) == (False, 1)
    # Three ticks a frame leaves room for one tick; four ticks does not make two acceptable.
    assert table(90, [0, 3, 6]).same_frames(table(90, [0, 4, 6])) == (True, None)
    assert table(120, [0, 4, 8]).same_frames(table(120, [0, 6, 8]), tolerance_ticks=2) == (False, 1)
    # A finer copy: under half a source frame passes, half a frame does not.
    assert source.same_frames(table(300, [0, 14, 20, 30, 40])) == (True, None)
    assert source.same_frames(table(300, [0, 15, 20, 30, 40])) == (False, 1)


def test_same_frames_compares_the_running_time_not_each_gap():
    source = FrameTable.from_pts(1000, [0, 10, 20, 30])
    drifting = FrameTable.from_pts(1000, [0, 11, 22, 33])  # every gap within a tick, the times not
    assert source.same_frames(drifting) == (False, 2)

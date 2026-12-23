"""Dataset health: the checks on fixture versions, the hashes, the pair search, the document and its caps."""

from __future__ import annotations

import io
import json
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cvf_core.domain import dataset_health as dh

JOB = "1001"
VERSION = "dsv_0123456789ab"
W, H = 160, 120


def make_version(
    root: Path, train: list[int], val: list[int], *, masks: bool = True, object_of=lambda frame: 1,
    boxes: dict[int, list[str]] | None = None, empty_mask_frames: tuple[int, ...] = (), class_names: dict[str, str] | None = None,
) -> Path:
    """A version folder: one box per frame by default, a mask per box when asked, one object per frame's boxes."""
    (root / "labels").mkdir(parents=True)
    (root / "masks").mkdir()
    for f in sorted(set(train) | set(val)):
        rows = (boxes or {}).get(f, ["0 0.5 0.5 0.3 0.3"])
        (root / "labels" / f"{f:06d}.txt").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
        if masks:
            for n in range(len(rows)):
                array = np.zeros((H, W), dtype=np.uint8)
                if f not in empty_mask_frames:
                    array[40:80, 50:100] = 255
                Image.fromarray(array).save(root / "masks" / f"{f:06d}_obj{object_of(f) + n}.png")
    (root / "objects.json").write_text(json.dumps([{"object_id": 1, "class_id": 0, "class_name": "forklift", "start_frame": 0}]))
    (root / "split.json").write_text(json.dumps({"seed": 1, "valShare": 0.2, "train": train, "val": val}))
    (root / "manifest.json").write_text(json.dumps({
        "jobId": JOB, "versionId": VERSION, "frame": {"width": W, "height": H}, "classes": class_names or {"0": "forklift"},
    }))
    return root


def by_id(analysis: dict) -> dict[str, dict]:
    return {c["id"]: c for c in analysis["checks"]}


def interleaved(n: int = 100) -> tuple[list[int], list[int]]:
    val = list(range(0, n, 5))
    return [f for f in range(n) if f not in val], val


# --- the checks on fixture versions -------------------------------------------------------------------------------------

def test_interleaved_split_warns_neighbours_and_tracks(tmp_path):
    train, val = interleaved()
    analysis = dh.analyse_version(make_version(tmp_path / "v", train, val))
    checks = by_id(analysis)
    assert checks["split-neighbours"]["status"] == "warning"
    assert (checks["split-neighbours"]["count"], checks["split-neighbours"]["total"]) == (20, 20)
    assert checks["split-tracks"]["status"] == "warning"
    assert checks["split-tracks"]["reason"] == "The only object has frames in training and in validation."
    assert analysis["headline"]["title"] == "Validation frames are near copies of training frames"
    assert "20 of 20 have a training frame within 3 frames" in analysis["headline"]["text"]
    assert analysis["leakage"] == {
        "neighbourGap": 3, "valWithTrainNeighbour": 20, "tracks": 1, "tracksInBothSplits": 1, "hashDistance": 6, "valNearTrain": 0,
    }


def test_block_split_with_a_gap_passes_both(tmp_path):
    train, val = list(range(0, 80)), list(range(90, 110))
    root = make_version(tmp_path / "v", train, val, object_of=lambda f: 1 if f < 80 else 2)
    analysis = dh.analyse_version(root)
    checks = by_id(analysis)
    assert checks["split-neighbours"]["status"] == "passed" and checks["split-neighbours"]["count"] == 0
    assert checks["split-tracks"]["status"] == "passed"
    assert analysis["headline"] is None


def test_a_gap_of_three_frames_is_still_a_neighbour_and_four_is_not(tmp_path):
    near = dh.analyse_version(make_version(tmp_path / "a", [0, 1, 2], [5]))
    far = dh.analyse_version(make_version(tmp_path / "b", [0, 1, 2], [6]))
    assert by_id(near)["split-neighbours"]["count"] == 1
    assert by_id(far)["split-neighbours"]["count"] == 0


def test_without_masks_masks_are_skipped_and_tracks_fall_back_to_objects_json(tmp_path):
    train, val = interleaved(40)
    analysis = dh.analyse_version(make_version(tmp_path / "v", train, val, masks=False))
    checks = by_id(analysis)
    assert checks["masks"]["status"] == "skipped"
    assert checks["masks"]["reason"] == "Skipped: this version has no masks."
    assert analysis["inputs"] == {"labels": True, "masks": False, "split": True, "tracks": True, "frames": False}
    assert checks["split-tracks"]["status"] == "warning"
    assert "objects list" in checks["split-tracks"]["reason"]


def test_a_one_frame_version_and_an_all_train_version_do_not_crash(tmp_path):
    one = dh.analyse_version(make_version(tmp_path / "one", [5], [5]))
    assert one["summary"]["frames"] == 1
    all_train = dh.analyse_version(make_version(tmp_path / "all", list(range(10)), []))
    checks = by_id(all_train)
    assert checks["split-neighbours"]["status"] == "skipped"
    assert checks["split-neighbours"]["reason"] == "This version has no validation frames."
    assert checks["split-tracks"]["status"] == "skipped"
    assert all_train["summary"]["val"] == 0
    dh.build_health_document(JOB, VERSION, one)
    dh.build_health_document(JOB, VERSION, all_train)


def test_an_empty_folder_is_all_skipped(tmp_path):
    (tmp_path / "v").mkdir()
    analysis = dh.analyse_version(tmp_path / "v")
    assert {c["status"] for c in analysis["checks"]} <= {"skipped", "passed"}
    assert by_id(analysis)["split-neighbours"]["reason"] == "Skipped: this version has no train and validation split."


def test_label_and_mask_findings_and_the_flagged_list(tmp_path):
    train, val = interleaved(30)
    boxes = {
        3: ["0 0.5 0.5 0.3 0.3", "0 0.2 0.2 0.1 0.1"],   # second box has no mask below
        4: ["0 0.5 0.5 0.01 0.01"],                      # 1.6 px wide: tiny
        6: [],                                           # no boxes
        7: ["0 0.99 0.5 0.1 0.3"],                       # runs past the right edge
        8: ["0 0.5 0.5 0 0.3"],                          # no width
        9: ["oops", "0 0.5 0.5 0.3 0.3"],                # a row that cannot be read
    }
    root = make_version(tmp_path / "v", train, val, boxes=boxes, empty_mask_frames=(11,))
    (root / "masks" / "000003_obj2.png").unlink()
    analysis = dh.analyse_version(root)
    checks = by_id(analysis)
    assert checks["box-sanity"]["status"] == "warning" and checks["box-sanity"]["count"] == 3
    assert checks["tiny-boxes"]["status"] == "note" and checks["tiny-boxes"]["count"] == 1
    assert checks["empty-frames"]["status"] == "note" and checks["empty-frames"]["count"] == 1
    assert checks["masks"]["status"] == "warning"
    flagged = {f["frame"]: f for f in analysis["flagged"]}
    assert "Mask mismatch" in flagged[3]["reasons"] and flagged[3]["detail"] == "2 boxes, 1 mask"
    assert flagged[4]["reasons"] == ["Tiny box"] and flagged[4]["detail"] == "1 box under 8 px"
    assert flagged[6]["reasons"] == ["No boxes"]
    assert "Box problem" in flagged[7]["reasons"]
    assert flagged[11]["reasons"] == ["Empty mask"] and flagged[11]["detail"] == "Object 1 has an empty mask"
    # warnings first, then by frame number
    warn_first = [f["frame"] for f in analysis["flagged"]]
    assert warn_first.index(11) < warn_first.index(4)
    assert warn_first[:warn_first.index(4)] == sorted(warn_first[:warn_first.index(4)])
    # the neighbours check is counted, not listed
    assert not any("Validation next to training" in r for f in analysis["flagged"] for r in f["reasons"])


def test_masks_of_the_wrong_size_are_unusable_not_decoded(tmp_path):
    root = make_version(tmp_path / "v", [0, 1], [10])
    Image.fromarray(np.full((50, 50), 255, dtype=np.uint8)).save(root / "masks" / "000000_obj1.png")
    analysis = dh.analyse_version(root)
    flagged = {f["frame"]: f for f in analysis["flagged"]}
    assert flagged[0]["reasons"] == ["Unusable mask"]
    assert by_id(analysis)["masks"]["status"] == "warning"


def test_tiny_masks_are_a_note(tmp_path):
    root = make_version(tmp_path / "v", [0, 1], [10])
    small = np.zeros((H, W), dtype=np.uint8)
    small[5:8, 5:8] = 255
    Image.fromarray(small).save(root / "masks" / "000010_obj1.png")
    masks = by_id(dh.analyse_version(root))["masks"]
    assert masks["status"] == "note" and masks["count"] == 1


def test_class_balance_warns_for_a_class_without_validation_boxes(tmp_path):
    train, val = list(range(0, 20)), list(range(30, 40))
    boxes = {f: ["0 0.5 0.5 0.3 0.3", "1 0.2 0.2 0.2 0.2"] for f in train}
    boxes.update({f: ["0 0.5 0.5 0.3 0.3"] for f in val})
    root = make_version(tmp_path / "v", train, val, boxes=boxes, masks=False, class_names={"0": "forklift", "1": "person"})
    analysis = dh.analyse_version(root)
    balance = by_id(analysis)["class-balance"]
    assert balance["status"] == "warning" and balance["reason"].startswith("person has no or very few validation boxes")
    person = next(c for c in analysis["classes"] if c["id"] == 1)
    assert (person["trainInstances"], person["valInstances"], person["trainFrames"]) == (20, 0, 20)
    ok = dh.analyse_version(make_version(tmp_path / "w", train, val, masks=False))
    assert by_id(ok)["class-balance"]["status"] == "passed"


def test_histograms_cover_every_frame_once(tmp_path):
    train, val = interleaved(100)
    h = dh.analyse_version(make_version(tmp_path / "v", train, val))["histograms"]
    assert sum(h["timeline"]["train"]) == 80 and sum(h["timeline"]["val"]) == 20
    assert len(h["timeline"]["edges"]) == 61
    assert sum(h["objectsPerFrame"]["train"]) == 80 and h["objectsPerFrame"]["train"][1] == 80
    assert sum(h["boxArea"]["val"]) == 20  # 0.3 x 0.3 = 9% of the frame


# --- hashes and the pair search -----------------------------------------------------------------------------------------

def scene(seed: int, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    """A smooth, natural-looking grayscale picture: coarse random blobs, upscaled."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(6, 8), dtype=np.uint8)
    return np.asarray(Image.fromarray(coarse).resize(size, Image.BICUBIC))


def jpeg_and_shift(gray: np.ndarray, shift: int = 2, quality: int = 70) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(gray).save(buffer, "JPEG", quality=quality)
    out = np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("L"))
    return np.roll(out, shift, axis=1)


def test_the_same_picture_gives_the_same_hashes_and_they_are_64_bit():
    a = scene(1)
    first, second = dh.frame_hashes(a), dh.frame_hashes(a.copy())
    assert first == second
    assert all(0 <= v < 2 ** 64 for v in first)


def test_jpeg_noise_and_a_small_shift_stay_within_six_bits():
    for seed in range(8):
        a = scene(seed)
        p1, d1 = dh.frame_hashes(a)
        p2, d2 = dh.frame_hashes(jpeg_and_shift(a))
        assert dh.hamming(p1, p2) <= dh.HASH_DISTANCE, seed


def test_different_scenes_are_far_apart():
    hashes = [dh.frame_hashes(scene(seed))[0] for seed in range(10, 20)]
    distances = [dh.hamming(a, b) for i, a in enumerate(hashes) for b in hashes[i + 1:]]
    assert min(distances) > 20


def test_hashes_refuse_a_non_picture():
    with pytest.raises(ValueError):
        dh.frame_hashes(np.zeros((3, 3, 3), dtype=np.uint8))


def _random_hashes(n: int, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    values = [rng.getrandbits(64) for _ in range(n)]
    for i in range(0, n - 1, 7):  # plant near copies so there are pairs to find
        flips = rng.sample(range(64), rng.randint(0, 8))
        value = values[i]
        for bit in flips:
            value ^= 1 << bit
        values[i + 1] = value
    return np.array(values, dtype=np.uint64)


def test_pair_search_equals_brute_force_on_600_hashes():
    hashes = _random_hashes(600, 3)
    expected = sorted(
        (i, j) for i in range(600) for j in range(i + 1, 600) if dh.hamming(int(hashes[i]), int(hashes[j])) <= dh.HASH_DISTANCE
    )
    assert expected
    assert sorted(dh.near_duplicate_pairs(hashes)) == expected
    assert sorted(dh.near_duplicate_pairs(hashes, chunk=64)) == expected  # chunking does not change the answer


def test_pair_search_across_two_arrays_equals_brute_force():
    left, right = _random_hashes(300, 4), _random_hashes(250, 5)
    expected = sorted(
        (i, j) for i in range(300) for j in range(250) if dh.hamming(int(left[i]), int(right[j])) <= dh.HASH_DISTANCE
    )
    assert sorted(dh.near_duplicate_pairs(left, dh.HASH_DISTANCE, right, chunk=100)) == expected


def _brute_groups(hashes: np.ndarray) -> list[list[int]]:
    parent = list(range(len(hashes)))

    def find(x: int) -> int:
        while parent[x] != x:
            x = parent[x]
        return x

    for i, j in dh.near_duplicate_pairs(hashes):
        parent[find(j)] = find(i)
    members: dict[int, list[int]] = {}
    for i in range(len(hashes)):
        members.setdefault(find(i), []).append(i)
    return sorted((sorted(g) for g in members.values() if len(g) > 1), key=lambda g: (-len(g), g[0]))


def test_groups_equal_the_union_of_the_brute_force_pairs():
    for seed in (3, 6):
        hashes = _random_hashes(600, seed)
        groups, complete = dh.near_duplicate_groups(hashes, chunk=64)
        assert complete and groups == _brute_groups(hashes) and groups
    assert dh.near_duplicate_groups(np.array([0, 2 ** 64 - 1], dtype=np.uint64)) == ([], True)


def test_nearest_matches_equal_brute_force_and_skip_the_same_frame():
    left = _random_hashes(300, 4)
    right = np.concatenate([left[:100] ^ np.uint64(0b10101), _random_hashes(150, 5)])
    found = dh.nearest_matches(left, right, chunk=100)
    expected = {}
    for i in range(300):
        best = min(((dh.hamming(int(left[i]), int(right[j])), j) for j in range(250)))
        if best[0] <= dh.HASH_DISTANCE:
            expected[i] = (best[1], best[0])
    assert found == expected and found
    ids = np.arange(300)
    same = dh.nearest_matches(left, left, query_ids=ids, reference_ids=ids)
    assert all(i != j for i, (j, _) in same.items())


def test_five_thousand_identical_hashes_cost_no_pair_list():
    import time
    import tracemalloc

    hashes = np.full(5000, 0x0123456789ABCDEF, dtype=np.uint64)
    tracemalloc.start()
    started = time.time()
    groups, complete = dh.near_duplicate_groups(hashes)
    matches = dh.nearest_matches(hashes, hashes[:2500])
    elapsed, (_, peak) = time.time() - started, tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert complete and groups == [list(range(5000))]
    assert len(matches) == 5000
    assert elapsed < 10 and peak < 100 * 1024 * 1024


def test_the_group_search_stops_at_its_edge_budget_and_says_so():
    hashes = np.array([1 << b for b in range(60)] + [0], dtype=np.uint64)  # all within 2 bits of each other
    groups, complete = dh.near_duplicate_groups(hashes, max_edges=10)
    assert complete is False
    full, done = dh.near_duplicate_groups(hashes)
    assert done and full == [list(range(61))]


def _hashes_for(frames: list[int], like: dict[int, int]) -> dict[int, tuple[int, int]]:
    """A far-apart hash per frame, except frames in ``like`` which copy another frame's hash."""
    rng = random.Random(9)
    base = {f: rng.getrandbits(64) for f in frames}
    return {f: (base[like.get(f, f)], base[like.get(f, f)]) for f in frames}


def test_near_copies_across_splits_warn_and_are_flagged(tmp_path):
    train, val = interleaved(40)
    hashes = _hashes_for(train + val, {v: (v - 1 if v else 1) for v in val})
    analysis = dh.analyse_version(make_version(tmp_path / "v", train, val), hashes)
    across = by_id(analysis)["near-duplicates-across"]
    assert across["status"] == "warning" and (across["count"], across["total"]) == (8, 8)
    flagged = {f["frame"]: f for f in analysis["flagged"]}
    assert flagged[5]["reasons"] == ["Near copy"] and flagged[5]["detail"] == "Like training frame 000004 (0 bits)"
    assert "8 look nearly identical to a training frame" in analysis["headline"]["text"]
    within = by_id(analysis)["near-duplicates-within"]
    assert within["status"] == "passed"  # the copies are across splits, none inside one
    assert len(analysis["frameHashes"]) == 40 and analysis["inputs"]["frames"] is True
    doc = dh.build_health_document(JOB, VERSION, analysis)
    assert doc["frameHashes"][0]["phash"] == f"{hashes[0][0]:016x}"


def test_distinct_hashes_pass_and_duplicates_within_a_split_are_grouped(tmp_path):
    train, val = list(range(0, 30)), list(range(60, 70))
    hashes = _hashes_for(train + val, {f: 0 for f in range(1, 5)})  # frames 0..4 of train are one picture
    analysis = dh.analyse_version(make_version(tmp_path / "v", train, val), hashes)
    checks = by_id(analysis)
    assert checks["near-duplicates-across"]["status"] == "passed" and checks["near-duplicates-across"]["count"] == 0
    assert checks["near-duplicates-within"]["status"] == "note"
    assert analysis["duplicates"]["groups"] == [{"frames": [0, 1, 2, 3, 4], "train": 5, "val": 0}]
    assert (analysis["duplicates"]["distinctTrain"], analysis["duplicates"]["distinctVal"]) == (26, 10)


def test_hash_checks_say_why_they_are_skipped(tmp_path):
    train, val = interleaved(20)
    root = make_version(tmp_path / "v", train, val)
    none = by_id(dh.analyse_version(root))
    assert none["near-duplicates-across"]["reason"] == "Skipped: the video frames were not read."
    why = by_id(dh.analyse_version(root, None, "the video could not be opened"))
    assert why["near-duplicates-within"]["reason"] == "Skipped: the video could not be opened."


def test_above_the_frame_cap_both_hash_checks_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(dh, "MAX_HASH_FRAMES", 10)
    train, val = interleaved(40)
    checks = by_id(dh.analyse_version(make_version(tmp_path / "v", train, val), _hashes_for(train + val, {})))
    for check_id in ("near-duplicates-across", "near-duplicates-within"):
        assert checks[check_id]["status"] == "skipped"
        assert checks[check_id]["reason"] == "This version has more frames than the check compares."


# --- the document -------------------------------------------------------------------------------------------------------

@pytest.fixture()
def analysis(tmp_path):
    train, val = interleaved(40)
    return dh.analyse_version(make_version(tmp_path / "v", train, val), _hashes_for(train + val, {v: (v - 1 if v else 1) for v in val}))


def _document(analysis: dict) -> dict:
    return dh.build_health_document(JOB, VERSION, analysis, "2026-12-22T10:00:00+00:00")


def _encode(document: dict) -> bytes:
    return json.dumps(document).encode("utf-8")


def test_a_built_document_parses_and_has_the_wire_shape(analysis):
    document = _document(analysis)
    assert document["schema"] == "dataset-health" and document["version"] == 1
    assert document["jobId"] == JOB and document["versionId"] == VERSION
    parsed = dh.parse_health_document(dh.health_document_bytes(document), JOB, VERSION)
    assert parsed.summary.val == 8 and parsed.checks[0].status == "warning"
    assert set(document) >= {"frame", "inputs", "summary", "checks", "classes", "histograms", "leakage", "duplicates", "flagged", "frameHashes", "truncated"}


def test_parse_refuses_an_oversize_document(analysis):
    data = dh.health_document_bytes(_document(analysis))
    with pytest.raises(ValueError):
        dh.parse_health_document(data + b" " * dh.HEALTH_DOCUMENT_MAX_BYTES, JOB, VERSION)
    exact = data + b" " * (dh.HEALTH_DOCUMENT_MAX_BYTES - len(data))
    assert dh.parse_health_document(exact, JOB, VERSION)
    with pytest.raises(ValueError):
        dh.parse_health_document(exact + b" ", JOB, VERSION)


def test_parse_refuses_501_flagged_entries(analysis):
    document = _document(analysis)
    entry = {"frame": 1, "split": "val", "reasons": ["Near copy"], "detail": "x"}
    document["flagged"] = [entry] * dh.MAX_FLAGGED
    assert dh.parse_health_document(_encode(document), JOB, VERSION)
    document["flagged"] = [entry] * (dh.MAX_FLAGGED + 1)
    with pytest.raises(ValueError):
        dh.parse_health_document(_encode(document), JOB, VERSION)


@pytest.mark.parametrize("mutate", [
    lambda d: d["checks"][0].__setitem__("reason", "x" * 301),
    lambda d: d["frameHashes"][0].__setitem__("phash", "zz" * 8),
    lambda d: d["frameHashes"][0].__setitem__("phash", "ABCDEF0123456789"),
    lambda d: d["frameHashes"][0].__setitem__("dhash", "abc"),
    lambda d: d["summary"].__setitem__("frames", -1),
    lambda d: d["summary"].__setitem__("frames", dh.MAX_NUMBER + 1),
    lambda d: d["summary"].__setitem__("frames", True),
    lambda d: d["checks"][0].__setitem__("status", "fatal"),
    lambda d: d["flagged"].append({"frame": 1, "split": "other", "reasons": [], "detail": ""}),
    lambda d: d["classes"].append({"id": 1, "name": "n" * 101, "trainInstances": 0, "valInstances": 0, "trainFrames": 0, "valFrames": 0}),
    lambda d: d["histograms"]["timeline"].__setitem__("train", [0] * 101),
    lambda d: d["duplicates"].__setitem__("groups", [{"frames": list(range(201)), "train": 0, "val": 0}]),
    lambda d: d.__setitem__("extra", 1),
    lambda d: d.__setitem__("schema", "other"),
    lambda d: d.__setitem__("version", 2),
])
def test_parse_refuses_a_document_over_its_caps(analysis, mutate):
    document = _document(analysis)
    mutate(document)
    with pytest.raises(ValueError):
        dh.parse_health_document(_encode(document), JOB, VERSION)


def test_parse_refuses_other_ids_and_junk(analysis):
    data = _encode(_document(analysis))
    with pytest.raises(ValueError):
        dh.parse_health_document(data, JOB, "dsv_ffffffffffff")
    with pytest.raises(ValueError):
        dh.parse_health_document(data, "2002", VERSION)
    for junk in (b"", b"not json", b"[]", b'{"schema":"dataset-health"}', b'{"a":NaN}'):
        with pytest.raises(ValueError):
            dh.parse_health_document(junk, JOB, VERSION)


def test_the_error_never_repeats_the_documents_text(analysis):
    document = _document(analysis)
    document["checks"][0]["reason"] = "SECRET" * 100
    with pytest.raises(ValueError) as caught:
        dh.parse_health_document(_encode(document), JOB, VERSION)
    assert "SECRET" not in str(caught.value)


def test_build_refuses_bad_ids(analysis):
    with pytest.raises(ValueError):
        dh.build_health_document("../x", VERSION, analysis)
    with pytest.raises(ValueError):
        dh.build_health_document(JOB, "ver_1", analysis)


def test_build_drops_hashes_then_groups_to_fit_the_size_limit(analysis, monkeypatch):
    analysis["frameHashes"] = [{"frame": i, "split": "train", "phash": "a" * 16, "dhash": "b" * 16} for i in range(2000)]
    monkeypatch.setattr(dh, "HEALTH_DOCUMENT_MAX_BYTES", 40_000)
    document = dh.build_health_document(JOB, VERSION, analysis)
    assert 0 < len(document["frameHashes"]) < 2000
    assert document["truncated"]["frameHashes"] == 2000 - len(document["frameHashes"])


def test_every_check_has_a_stable_id_and_known_inputs():
    assert [c.id for c in dh.CHECKS] == [
        "split-neighbours", "split-tracks", "near-duplicates-across", "near-duplicates-within",
        "class-balance", "box-sanity", "tiny-boxes", "empty-frames", "masks",
    ]
    assert all(set(c.needs) <= set(dh.INPUT_NAMES) for c in dh.CHECKS)


def test_the_module_does_not_import_opencv():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(dh))
    names = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)} | {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any(str(n).startswith("cv2") for n in names)


# --- review fixes -------------------------------------------------------------------------------------------------------

def test_a_mask_over_the_pixel_cap_is_unusable_before_decoding_and_the_global_cap_is_untouched(tmp_path, monkeypatch):
    root = make_version(tmp_path / "v", [0, 1], [10])
    before = Image.MAX_IMAGE_PIXELS
    monkeypatch.setattr(dh, "MAX_MASK_PIXELS", W * H - 1)
    decoded = []
    monkeypatch.setattr(dh.np, "count_nonzero", lambda *a, **k: decoded.append(1) or 1)
    analysis = dh.analyse_version(root)
    assert not decoded
    assert Image.MAX_IMAGE_PIXELS == before
    assert by_id(analysis)["masks"]["status"] == "warning"
    assert {f["reasons"][0] for f in analysis["flagged"]} >= {"Unusable mask"}


def test_the_frame_size_fallback_is_also_under_the_cap(tmp_path, monkeypatch):
    root = make_version(tmp_path / "v", [0, 1], [10])
    (root / "manifest.json").write_text("{}")
    assert dh._frame_size_from(root / "masks" / "000000_obj1.png") == (W, H)
    monkeypatch.setattr(dh, "MAX_MASK_PIXELS", 10)
    assert dh._frame_size_from(root / "masks" / "000000_obj1.png") == (0, 0)
    assert dh.analyse_version(root)["checks"]


def test_the_headline_keeps_its_closing_sentence_with_five_digit_counts():
    results = {
        "split-neighbours": dh._Result("warning", "", "", 99_999, 99_999),
        "split-tracks": dh._Result("warning", "", "", 99_999, 99_999),
        "near-duplicates-across": dh._Result("warning", "", "", 99_999, 99_999),
    }
    text = dh._headline(dh._Ctx(), results)["text"]
    assert len(text) <= dh.MAX_STRING
    assert text.endswith("Scores measured on this validation set will look better than the model does on new footage.")
    assert text.startswith("Validation frames sit between training frames from the same video")


@pytest.mark.parametrize("bad", ["a b", "a\tb", "a\nb", "a\x00b", "a\x7fb", " a", "a "])
def test_ids_with_whitespace_or_control_characters_are_refused(bad):
    from cvf_core.blob import keys

    with pytest.raises(ValueError):
        keys.version_health_key(bad, VERSION)
    with pytest.raises(ValueError):
        keys.kept_video_key(JOB, bad)


def test_parse_refuses_a_deeply_nested_or_oversized_document(analysis):
    deep = b'{"schema":"dataset-health","x":' + b"[" * 200_000 + b"]" * 200_000 + b"}"
    assert len(deep) < dh.HEALTH_DOCUMENT_MAX_BYTES
    with pytest.raises(ValueError):
        dh.parse_health_document(deep, JOB, VERSION)
    with pytest.raises(ValueError):
        dh.parse_health_document(b"[" * (dh.HEALTH_DOCUMENT_MAX_BYTES + 1), JOB, VERSION)


def test_a_file_over_the_read_cap_is_unreadable_not_read(tmp_path, monkeypatch):
    root = make_version(tmp_path / "v", [0, 1], [10])
    monkeypatch.setattr(dh, "MAX_FILE_BYTES", 30)
    analysis = dh.analyse_version(root)
    assert analysis["inputs"]["split"] is False  # split.json is over the cap
    assert analysis["inputs"]["labels"] is True  # label files are 4 to 20 bytes, under the cap here


def test_an_objects_end_frame_limits_where_the_object_is(tmp_path):
    root = make_version(tmp_path / "v", list(range(0, 10)), list(range(20, 30)), masks=False)
    (root / "objects.json").write_text(json.dumps([{"object_id": 1, "class_id": 0, "start_frame": 0, "end_frame": 12}]))
    assert by_id(dh.analyse_version(root))["split-tracks"]["status"] == "passed"
    (root / "objects.json").write_text(json.dumps([{"object_id": 1, "class_id": 0, "start_frame": 0, "end_frame": None}]))
    assert by_id(dh.analyse_version(root))["split-tracks"]["status"] == "warning"


def test_a_class_id_out_of_range_is_an_unreadable_row_not_an_error(tmp_path):
    root = make_version(tmp_path / "v", [0, 1], [10], boxes={0: ["99999999999 0.5 0.5 0.3 0.3", "-1 0.5 0.5 0.3 0.3", "0 0.5 0.5 0.3 0.3"]}, masks=False)
    analysis = dh.analyse_version(root)
    assert by_id(analysis)["box-sanity"]["count"] == 2
    assert all(c["id"] <= dh.MAX_NUMBER for c in analysis["classes"])
    dh.build_health_document(JOB, VERSION, analysis)


def test_only_one_bit_gray_or_palette_pngs_are_masks(tmp_path):
    root = make_version(tmp_path / "v", [0, 1], [10])
    Image.fromarray(np.full((H, W, 3), 255, dtype=np.uint8)).save(root / "masks" / "000000_obj1.png")
    Image.fromarray(np.full((H, W), 255, dtype=np.uint8)).convert("1").save(root / "masks" / "000001_obj1.png")
    (root / "masks" / "000010_obj1.png").write_bytes(b"\xff\xd8\xff\xe0 not a png")
    flagged = {f["frame"]: f["reasons"] for f in dh.analyse_version(root)["flagged"]}
    assert flagged[0] == ["Unusable mask"] and flagged[10] == ["Unusable mask"]
    assert 1 not in flagged


def test_a_trailing_newline_is_refused_in_an_id():
    from cvf_core.blob import keys

    with pytest.raises(ValueError):
        keys.version_health_key(JOB, VERSION + "\n")
    with pytest.raises(ValueError):
        keys.version_health_key(JOB + "\n", VERSION)
    with pytest.raises(ValueError):
        keys.kept_video_key(JOB, "clip.mp4\n")

"""The detection scorer and the evaluation document builder, checked against a plain-Python reference."""

import json
import random
import time
import tracemalloc

import pytest

from cvf_core.domain import evaluation as ev
from cvf_core.domain.evaluation import ExpectedEvaluation, parse_evaluation_document
from cvf_core.domain.evaluation_scoring import (
    AP_THRESHOLDS,
    FrameData,
    build_class_map,
    evaluation_class_names,
    evaluation_document,
    score_detections,
)

EVAL = "ev_0123456789abcdef"
METRICS = ("precision", "recall", "map50", "map5095")
IDENTITY = {0: 0, 1: 1, 2: 2}


# ---- the reference: O(n^2), no numpy -----------------------------------------------------------------------------

def ref_iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0.0) * max(ih, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ref_ap(flags, objects):
    if objects == 0 or not flags:
        return 0.0
    tp = fp = 0
    recall, precision = [], []
    for flag in flags:
        tp += flag
        fp += not flag
        recall.append(tp / objects)
        precision.append(tp / (tp + fp))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    total = 0.0
    for point in range(101):
        r = point / 100
        for i, value in enumerate(recall):
            if value >= r:
                total += precision[i]
                break
    return total / 101


def reference(frames, class_map, iou_threshold=0.5):
    shared = sorted(set(class_map.values()))
    objects = {c: 0 for c in shared}
    object_frames = {c: 0 for c in shared}
    rows = {c: [] for c in shared}
    for f in frames:
        truths = [(c, b) for c, b in f.truths if c in objects]
        for c in shared:
            n = sum(1 for tc, _ in truths if tc == c)
            objects[c] += n
            object_frames[c] += n > 0
        preds = [(class_map[m], conf, b) for m, conf, b in f.predictions if m in class_map]
        for c in shared:
            mine = sorted((p for p in preds if p[0] == c), key=lambda p: -p[1])
            mine_truths = [b for tc, b in truths if tc == c]
            taken = [set() for _ in AP_THRESHOLDS]
            for _, conf, box in mine:
                flags = []
                for k, thr in enumerate(AP_THRESHOLDS):
                    best, best_iou = None, -1.0
                    for j, tb in enumerate(mine_truths):
                        if j in taken[k]:
                            continue
                        value = ref_iou(box, tb)
                        if value > best_iou:
                            best, best_iou = j, value
                    hit = best is not None and best_iou >= thr
                    if hit:
                        taken[k].add(best)
                    flags.append(hit)
                rows[c].append((conf, flags))
    for c in shared:
        rows[c].sort(key=lambda row: -row[0])
    scored = [c for c in shared if objects[c]]
    candidates = sorted({conf for c in shared for conf, _ in rows[c]}, reverse=True)

    def pr(c, threshold):
        kept = [flags[0] for conf, flags in rows[c] if conf >= threshold]
        tp = sum(kept)
        return (tp / len(kept) if kept else 0.0), (tp / objects[c] if objects[c] else 0.0)

    def f1(p, r):
        return 2 * p * r / (p + r) if p + r > 0 else 0.0

    chosen, best = 0.0, -1.0
    for cand in candidates:
        total = 0.0
        for c in scored:
            total += f1(*pr(c, cand))
        value = total / len(scored) if scored else 0.0
        if value > best:
            chosen, best = cand, value
    if candidates and best <= 0:
        chosen = candidates[-1]
    chosen = round(chosen, 4)
    per_class = {}
    for c in shared:
        p, r = pr(c, chosen) if candidates else (0.0, 0.0)
        aps = [ref_ap([flags[k] for _, flags in rows[c]], objects[c]) for k in range(len(AP_THRESHOLDS))]
        per_class[c] = {
            "objects": objects[c], "frames": object_frames[c], "precision": p, "recall": r,
            "map50": aps[0], "map5095": sum(aps) / len(aps),
        }

    def mean(key):
        return sum(per_class[c][key] for c in scored) / len(scored) if scored else 0.0

    index = {c: i for i, c in enumerate(shared)}
    background = len(shared)
    matrix = [[0] * (background + 1) for _ in range(background + 1)]
    errors = []
    for f in frames:
        truths = [(c, b) for c, b in f.truths if c in objects]
        preds = [(class_map[m], conf, b) for m, conf, b in f.predictions if m in class_map and conf >= chosen]
        pairs = []
        for t, (_, tb) in enumerate(truths):
            for p, (_, _, pb) in enumerate(preds):
                value = ref_iou(tb, pb)
                if value >= iou_threshold:
                    pairs.append((-value, t, p))
        pairs.sort()
        used_t, used_p, wrong_t, wrong_p = set(), set(), 0, 0
        for _, t, p in pairs:
            if t in used_t or p in used_p:
                continue
            used_t.add(t)
            used_p.add(p)
            matrix[index[truths[t][0]]][index[preds[p][0]]] += 1
            if truths[t][0] != preds[p][0]:
                wrong_t += 1
                wrong_p += 1
        for t, (c, _) in enumerate(truths):
            if t not in used_t:
                matrix[index[c]][background] += 1
        for p, (c, _, _) in enumerate(preds):
            if p not in used_p:
                matrix[background][index[c]] += 1
        misses = (len(truths) - len(used_t)) + wrong_t
        alarms = (len(preds) - len(used_p)) + wrong_p
        if misses + alarms:
            errors.append([f.frame, misses, alarms])
    errors.sort()
    return {
        "confidence": chosen,
        "metrics": {k: mean(k) for k in METRICS},
        "perClass": per_class, "matrix": matrix, "errorFrames": errors,
    }


def check(frames, class_map=IDENTITY, iou=0.5):
    got = score_detections(frames, class_map, iou=iou)
    want = reference(frames, class_map, iou)
    assert got["confidence"] == pytest.approx(want["confidence"], abs=1e-6)
    for key in METRICS:
        assert got["metrics"][key] == pytest.approx(want["metrics"][key], abs=1e-6), key
    assert sorted(got["perClass"]) == sorted(want["perClass"])
    for c, row in want["perClass"].items():
        for key, value in row.items():
            assert got["perClass"][c][key] == pytest.approx(value, abs=1e-6), (c, key)
    assert got["confusion"]["matrix"] == want["matrix"]
    assert got["errorFrames"] == want["errorFrames"]
    return got


# ---- fixtures ------------------------------------------------------------------------------------------------------

A = (0.1, 0.1, 0.4, 0.4)
B = (0.5, 0.5, 0.9, 0.9)
FAR = (0.0, 0.9, 0.1, 1.0)


def frame(n, truths=(), predictions=()):
    return FrameData(frame=n, width=640, height=480, truths=list(truths), predictions=list(predictions))


def test_perfect_predictions_score_one():
    frames = [frame(i, [(0, A), (1, B)], [(0, 0.9, A), (1, 0.8, B)]) for i in range(3)]
    got = check(frames)
    assert got["metrics"] == {"precision": 1.0, "recall": 1.0, "map50": 1.0, "map5095": 1.0}
    assert got["confusion"]["matrix"][0][1] == 0 and got["confusion"]["matrix"][1][0] == 0
    assert got["errorFrames"] == [] and got["worst"] == []


def test_no_predictions_miss_every_truth():
    frames = [frame(0, [(0, A), (1, B)]), frame(1, [(0, A)])]
    got = check(frames)
    assert got["confidence"] == 0.0
    assert got["metrics"] == {"precision": 0.0, "recall": 0.0, "map50": 0.0, "map5095": 0.0}
    assert got["errorFrames"] == [[0, 2, 0], [1, 1, 0]]
    assert {t[2] for w in got["worst"] for t in w["truths"]} == {"missed"}


def test_predictions_elsewhere_miss_every_truth():
    frames = [frame(0, [(0, A)], [(0, 0.9, FAR)]), frame(1, [(1, B)], [(1, 0.7, FAR)])]
    got = check(frames)
    assert got["metrics"]["map50"] == 0.0
    assert got["errorFrames"] == [[0, 1, 1], [1, 1, 1]]  # no true positive: the lowest confidence is chosen, so both boxes count


def test_wrong_class_counts_as_a_miss_and_a_false_alarm():
    frames = [frame(0, [(0, A)], [(1, 0.9, A)])]
    got = check(frames)
    assert got["confusion"]["matrix"][0][1] == 1
    assert got["errorFrames"] == [[0, 1, 1]]
    worst = got["worst"][0]
    assert worst["truths"][0][2] == "wrong-class" and worst["predictions"][0][3] == "wrong-class"


def test_a_duplicate_box_is_a_false_positive():
    frames = [frame(0, [(0, A)], [(0, 0.9, A), (0, 0.8, A)])]
    got = check(frames, {0: 0})
    assert got["confidence"] == 0.9  # the duplicate only lowers precision
    assert got["perClass"][0]["precision"] == 1.0
    low = [frame(0, [(0, A)], [(0, 0.9, FAR), (0, 0.8, A), (0, 0.7, A)])]
    got = check(low, {0: 0})
    assert got["perClass"][0]["objects"] == 1


def test_empty_frames_are_fine():
    frames = [frame(0), frame(1, [(0, A)], [(0, 0.9, A)]), frame(2)]
    got = check(frames)
    assert got["metrics"]["map50"] == 1.0 and got["errorFrames"] == []


def test_a_shared_class_without_objects_is_left_out_of_the_means():
    frames = [frame(0, [(0, A)], [(0, 0.9, A), (1, 0.9, B)])]
    got = check(frames)
    assert got["perClass"][1]["objects"] == 0 and got["perClass"][1]["map50"] == 0.0
    assert got["perClass"][2]["objects"] == 0
    assert got["metrics"]["map50"] == 1.0  # class 0 only


def test_model_only_and_version_only_classes_are_counted_not_scored():
    class_map = {0: 0, 2: 1}  # model class 1 and version class 2 are unshared
    frames = [
        frame(0, [(0, A), (2, B), (2, B)], [(0, 0.9, A), (1, 0.8, B), (1, 0.7, B)]),
        frame(1, [(1, A)], [(2, 0.6, A), (1, 0.5, A)]),
    ]
    got = check(frames, class_map)
    assert got["modelOnly"] == {1: 3}
    assert got["versionOnly"] == {2: 2}
    assert sorted(got["perClass"]) == [0, 1]
    assert got["errorFrames"] == []


def test_seeded_random_fixture():
    rng = random.Random(7)

    def jitter(box):
        out = [min(1.0, max(0.0, v + rng.uniform(-0.04, 0.04))) for v in box]
        return (min(out[0], out[2]), min(out[1], out[3]), max(out[0], out[2]), max(out[1], out[3]))

    frames = []
    for n in range(60):
        truths, predictions = [], []
        for _ in range(rng.randint(0, 4)):
            x, y = rng.uniform(0, 0.6), rng.uniform(0, 0.6)
            box = (x, y, x + rng.uniform(0.1, 0.4), y + rng.uniform(0.1, 0.4))
            box = tuple(min(1.0, v) for v in box)
            cls = rng.randint(0, 2)
            truths.append((cls, box))
            if rng.random() < 0.8:
                predictions.append((cls if rng.random() < 0.85 else rng.randint(0, 2), round(rng.uniform(0.05, 1), 3), jitter(box)))
        for _ in range(rng.randint(0, 3)):
            x, y = rng.uniform(0, 0.7), rng.uniform(0, 0.7)
            predictions.append((rng.randint(0, 2), round(rng.uniform(0.05, 1), 3), (x, y, x + 0.2, y + 0.2)))
        rng.shuffle(predictions)
        frames.append(frame(n, truths, predictions))
    got = check(frames)
    assert 0 < got["metrics"]["map50"] < 1


def test_hand_computed_average_precision():
    frames = [
        frame(0, [(0, A)], [(0, 0.9, A)]),
        frame(1, [(0, A)], [(0, 0.7, A)]),
        frame(2, [(0, A)], [(0, 0.5, A)]),
        frame(3, predictions=[(0, 0.8, FAR)]),
        frame(4, predictions=[(0, 0.6, FAR)]),
    ]
    got = check(frames, {0: 0})
    expected = (34 * 1 + 33 * (2 / 3) + 34 * 0.6) / 101
    assert expected == pytest.approx(0.756436, abs=1e-6)
    assert got["metrics"]["map50"] == pytest.approx(expected, abs=1e-6)
    assert got["metrics"]["map5095"] == pytest.approx(expected, abs=1e-6)


def test_the_best_f1_confidence_prefers_the_highest_on_a_tie():
    frames = [frame(0, [(0, A)], [(0, 0.9, A), (0, 0.5, A)])]
    assert score_detections(frames, {0: 0})["confidence"] == 0.9
    tie = [frame(0, [(0, A)], [(0, 0.9, A)]), frame(1, [(0, A)], [(0, 0.5, A)])]
    got = score_detections(tie, {0: 0})
    assert got["confidence"] == 0.5  # recall 1.0 beats 0.5 at 0.9


def test_more_than_the_matrix_limit_gives_pairs():
    count = ev.MAX_MATRIX_CLASSES + 1
    class_map = {i: i for i in range(count)}
    frames = [frame(n, [(n, A)], [((n + 1) % count, 0.9, A)]) for n in range(60)]
    got = score_detections(frames, class_map)
    assert got["confusion"]["matrix"] is None
    pairs = got["confusion"]["pairs"]
    assert len(pairs) == ev.MAX_CONFUSED_PAIRS
    assert pairs == sorted(pairs, key=lambda r: (-r[2], r[0], r[1]))
    assert pairs[0] == [0, 1, 1]


def test_worst_frames_are_capped_ordered_and_tie_broken_by_frame():
    frames = [frame(100 - n, [(0, A)] * (1 + (n % 3))) for n in range(30)] + [frame(200, [(0, A)] * 9)]
    got = score_detections(frames, {0: 0})
    assert len(got["worst"]) == ev.MAX_WORST_FRAMES
    assert got["worst"][0]["frame"] == 200
    keys = [(-(w["misses"] + w["falseAlarms"]), w["frame"]) for w in got["worst"]]
    assert keys == sorted(keys)
    assert [r[0] for r in got["errorFrames"]] == sorted(r[0] for r in got["errorFrames"])
    assert len(got["errorFrames"]) == 31


def test_a_worst_frame_keeps_the_first_hundred_boxes_of_each_kind():
    truths = [(0, (0.0, 0.0, 0.1, 0.1))] * 150
    preds = [(0, 0.9, (0.5, 0.5, 0.6, 0.6))] * 150
    got = score_detections([frame(0, truths, preds)], {0: 0})
    worst = got["worst"][0]
    assert len(worst["truths"]) == ev.MAX_BOXES_PER_FRAME == len(worst["predictions"])
    assert (worst["misses"], worst["falseAlarms"]) == (150, 150)


@pytest.mark.parametrize("bad", [
    lambda: score_detections([], IDENTITY),
    lambda: score_detections([frame(0)], {}),
    lambda: score_detections([frame(0)], IDENTITY, iou=0),
    lambda: score_detections([frame(0)], IDENTITY, iou=1.5),
    lambda: score_detections([frame(0), frame(0)], IDENTITY),
    lambda: score_detections([frame(0, [(0, (0.5, 0.1, 0.4, 0.4))])], IDENTITY),
    lambda: score_detections([frame(0, [(0, (0.1, 0.1, 1.4, 0.4))])], IDENTITY),
    lambda: score_detections([frame(0, [(0, (0.1, 0.1, 0.4))])], IDENTITY),
    lambda: score_detections([frame(0, predictions=[(0, 1.5, A)])], IDENTITY),
    lambda: score_detections([FrameData(frame=0, width=0, height=1)], IDENTITY),
    lambda: score_detections([FrameData(frame=-1, width=1, height=1)], IDENTITY),
])
def test_score_detections_refuses_bad_input(bad):
    with pytest.raises(ValueError):
        bad()


def test_class_map_and_names():
    assert build_class_map(["car", "bus"], ["bus", "bike", "car"]) == {0: 2, 1: 0}
    assert evaluation_class_names(["car", "bus"], ["bus", "bike", "car"]) == ["car", "bus", "bike"]
    with pytest.raises(ValueError):
        build_class_map(["car", "car"], ["car"])
    with pytest.raises(ValueError):
        build_class_map(["car"], ["car", "car"])
    with pytest.raises(ValueError):
        build_class_map(["car"], ["bike"])
    with pytest.raises(ValueError):
        evaluation_class_names(["car", "car"], ["bus"])


# ---- the document --------------------------------------------------------------------------------------------------

MODEL = ["car", "truck", "bike"]
VERSION = ["bike", "bus", "car"]


def mixed_frames():
    # version ids: bike 0, bus 1, car 2; model ids: car 0, truck 1, bike 2.
    return [
        frame(0, [(2, A), (0, B)], [(0, 0.9, A), (2, 0.8, B)]),
        frame(3, [(2, A), (1, B)], [(2, 0.9, A), (1, 0.6, B)]),
        frame(7, [(0, A)], [(0, 0.7, FAR)]),
    ]


def make_document(**changes):
    values = dict(
        evaluation_id=EVAL, split="val", model_names=MODEL, version_names=VERSION, frames=mixed_frames(),
        frames_in_split=10, collect_confidence=0.001, max_detections=100, image_size=640, metric_ids=METRICS,
    )
    values.update(changes)
    return evaluation_document(**values)


def test_the_document_round_trips_through_the_reader():
    doc = make_document(device="cpu")
    names = evaluation_class_names(MODEL, VERSION)
    raw = json.dumps(doc).encode()
    assert parse_evaluation_document(raw, ExpectedEvaluation(EVAL, "val", names, METRICS)) == doc
    assert names == ["car", "truck", "bike", "bus"]
    assert doc["frames"] == {"evaluated": 3, "inSplit": 10, "sampled": True}
    assert doc["settings"]["device"] == "cpu" and doc["settings"]["iou"] == 0.5
    assert [c["classId"] for c in doc["perClass"]] == [0, 2]
    assert doc["unmatched"] == {
        "modelOnly": [{"classId": 1, "predicted": 1}], "versionOnly": [{"classId": 3, "objects": 1}],
    }
    # Shared classes in document order (car, bike), then background; car (truth, wrong class) -> bike once.
    assert doc["confusion"]["classes"] == ["car", "bike", "background"]
    assert doc["confusion"]["matrix"][0][:2] == [1, 1]
    assert [row[0] for row in doc["errorFrames"]] == sorted(row[0] for row in doc["errorFrames"])
    assert [w["index"] for w in doc["worst"]] == list(range(1, len(doc["worst"]) + 1))


def test_the_device_is_left_out_when_not_given():
    assert "device" not in make_document()["settings"]


def test_metrics_follow_metric_ids_exactly():
    doc = make_document(metric_ids=("map50", "recall"))
    assert set(doc["metrics"]) == {"map50", "recall"}


def test_a_full_pair_document_for_many_classes_round_trips():
    count = ev.MAX_MATRIX_CLASSES + 5
    names = [f"c{i}" for i in range(count)]
    frames = [frame(n, [(n, A)], [((n + 1) % count, 0.9, A)]) for n in range(30)]
    doc = make_document(model_names=names, version_names=names, frames=frames, frames_in_split=30)
    assert "pairs" in doc["confusion"] and len(doc["confusion"]["pairs"]) == 30


def test_the_error_frames_are_capped_keeping_the_worst_in_ascending_order(monkeypatch):
    monkeypatch.setattr("cvf_core.domain.evaluation_scoring.MAX_ERROR_FRAMES", 2)
    frames = [frame(1, [(2, A)]), frame(2, [(2, A)] * 3), frame(3, [(2, A)] * 2), frame(4, [(2, A)] * 2)]
    doc = make_document(frames=frames, frames_in_split=4)
    assert [row[0] for row in doc["errorFrames"]] == [2, 3]


@pytest.mark.parametrize("changes", [
    {"split": "test"},
    {"evaluation_id": "nope"},
    {"frames": []},
    {"frames_in_split": 2},
    {"metric_ids": ("precision", "loss")},
    {"metric_ids": ()},
    {"model_names": ["car", "car", "bike"]},
    {"model_names": ["x"], "version_names": ["y"]},
    {"model_names": ["car\x07", "truck", "bike"], "version_names": ["car\x07"]},
    {"model_names": ["a" * 101], "version_names": ["a" * 101]},
    {"frames": [frame(0, [(2, A)]), frame(0, [(2, A)])], "frames_in_split": 5},
    {"collect_confidence": 2},
    {"image_size": 8},
    {"max_detections": 0},
])
def test_the_document_refuses_what_the_reader_would(changes):
    with pytest.raises(ValueError):
        make_document(**changes)


def test_more_classes_than_the_document_allows_is_refused():
    names = [f"c{i}" for i in range(ev.MAX_CLASSES + 1)]
    with pytest.raises(ValueError):
        make_document(model_names=names, version_names=names[:5])


# ---- speed and memory ----------------------------------------------------------------------------------------------

@pytest.mark.slow
def test_five_thousand_frames_of_a_hundred_detections_score_quickly():
    rng = random.Random(11)
    frames = []
    for n in range(5000):
        truths = []
        for _ in range(3):
            x, y = rng.uniform(0, 0.6), rng.uniform(0, 0.6)
            truths.append((rng.randint(0, 4), (x, y, x + rng.uniform(0.1, 0.35), y + rng.uniform(0.1, 0.35))))
        predictions = []
        for i in range(100):
            if i < 40:
                cls, box = truths[i % 3]
                d = [rng.uniform(-0.03, 0.03) for _ in range(4)]
                box = (box[0] + d[0], box[1] + d[1], box[2] + d[2], box[3] + d[3])
                box = (min(max(box[0], 0), 1), min(max(box[1], 0), 1), min(max(box[2], 0), 1), min(max(box[3], 0), 1))
                box = (min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3]))
            else:
                cls = rng.randint(0, 4)
                x, y = rng.uniform(0, 0.8), rng.uniform(0, 0.8)
                box = (x, y, x + rng.uniform(0.02, 0.2), y + rng.uniform(0.02, 0.2))
            predictions.append((cls, rng.random(), box))
        frames.append(FrameData(frame=n, width=1280, height=720, truths=truths, predictions=predictions))
    class_map = {i: i for i in range(5)}
    started = time.perf_counter()
    score_detections(frames, class_map)
    assert time.perf_counter() - started < 30
    tracemalloc.start()
    try:
        score_detections(frames, class_map)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1024 ** 3


# ---- review fixes ------------------------------------------------------------------------------------------------

def test_with_no_true_positive_the_lowest_confidence_is_chosen():
    result = score_detections([frame(0, [(0, A)], [(0, 0.9, FAR), (0, 0.3, FAR)])], {0: 0})
    assert result["confidence"] == 0.3


def test_the_chosen_confidence_is_rounded_once_and_the_counts_use_it():
    far2 = (0.0, 0.5, 0.1, 0.6)
    data = [frame(0, [(0, A)], [(0, 0.123456, FAR), (0, 0.1234561, far2)])]
    result = score_detections(data, {0: 0})
    assert result["confidence"] == round(result["confidence"], 4) == 0.1235 or result["confidence"] == 0.1234
    doc = make_document()
    assert doc["settings"]["confidence"] == doc["confusion"]["confidence"]


def test_worst_frame_predictions_are_cut_by_confidence_not_input_order():
    from cvf_core.domain.evaluation import MAX_BOXES_PER_FRAME

    boxes = [(0.0, 0.0, 0.01, 0.01 + i * 0.0001) for i in range(MAX_BOXES_PER_FRAME + 5)]
    predictions = [(0, 0.1 + 0.0001 * i, box) for i, box in enumerate(boxes)]  # ascending confidence in input order
    result = score_detections([frame(0, [(0, A)], predictions)], {0: 0})
    kept = [p[1] for p in result["worst"][0]["predictions"]]
    assert len(kept) == MAX_BOXES_PER_FRAME
    assert kept == sorted(kept, reverse=True)
    assert max(kept) == pytest.approx(0.1 + 0.0001 * (MAX_BOXES_PER_FRAME + 4))


@pytest.mark.parametrize(
    "truths, predictions",
    [([(3, A)], []), ([(-1, A)], []), ([], [(3, 0.5, A)]), ([], [(-1, 0.5, A)])],
)
def test_class_ids_outside_the_name_lists_are_refused(truths, predictions):
    with pytest.raises(ValueError):
        make_document(frames=[frame(0, truths, predictions)])


@pytest.mark.parametrize(
    "truths, predictions",
    [([(0,)], []), ([(0, A, 1)], []), ([5], []), ([], [(0, A)]), ([], [(0, 0.5, A, 1)]), ([], [None])],
)
def test_malformed_entries_raise_value_error(truths, predictions):
    with pytest.raises(ValueError):
        score_detections([frame(0, truths, predictions)], IDENTITY)
    with pytest.raises(ValueError):
        make_document(frames=[frame(0, truths, predictions)])

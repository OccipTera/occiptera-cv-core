"""The evaluation document reader: a good document round-trips, every refusal is covered."""

import copy
import json

import pytest

from cvf_core.blob import keys
from cvf_core.domain import evaluation as ev
from cvf_core.domain.evaluation import ExpectedEvaluation, parse_evaluation_document
from cvf_core.domain.training_results import MAX_DOCUMENT_BYTES, MAX_MATRIX_SIZE

EVAL = "ev_0123456789abcdef"
NAMES = ["car", "truck", "bike", "bus"]
METRICS = ("precision", "recall", "map50", "map5095")


def expected(**changes):
    values = dict(evaluation_id=EVAL, split="val", classes=NAMES, metrics=METRICS)
    values.update(changes)
    return ExpectedEvaluation(**values)


def box(class_id=0, outcome="found", **extra):
    return {"classId": class_id, "box": [0.1, 0.2, 0.5, 0.6], "outcome": outcome, **extra}


def good():
    """A small, valid document: car and bike are shared, truck is the model's only, bus the version's only."""
    return {
        "type": "evaluation", "version": 1, "scorerVersion": ev.SCORER_VERSION, "evaluationId": EVAL, "split": "val",
        "classes": [
            {"name": "car", "inModel": True, "inVersion": True}, {"name": "truck", "inModel": True, "inVersion": False},
            {"name": "bike", "inModel": True, "inVersion": True}, {"name": "bus", "inModel": False, "inVersion": True},
        ],
        "frames": {"evaluated": 100, "inSplit": 100, "sampled": False},
        "settings": {"confidence": 0.42, "iou": 0.5, "collectConfidence": 0.001, "maxDetections": 100, "imageSize": 640, "device": "cuda:0"},
        "metrics": {"precision": 0.8, "recall": 0.7, "map50": 0.75, "map5095": 0.5},
        "perClass": [
            {"classId": 0, "objects": 40, "frames": 30, "precision": 0.9, "recall": 0.8, "map50": 0.85, "map5095": 0.6},
            {"classId": 2, "objects": 10, "frames": 8, "precision": 0.7, "recall": 0.6, "map50": 0.65, "map5095": 0.4},
        ],
        "unmatched": {"modelOnly": [{"classId": 1, "predicted": 37}], "versionOnly": [{"classId": 3, "objects": 120}]},
        "confusion": {"confidence": 0.42, "iou": 0.5, "classes": ["car", "bike", "background"],
                      "matrix": [[30, 1, 2], [0, 6, 1], [3, 0, 0]]},
        "worst": [{
            "index": 1, "frame": 17, "width": 1920, "height": 1080, "misses": 1, "falseAlarms": 1,
            "truths": [box(0, "found"), box(2, "missed")],
            "predictions": [box(0, "found", confidence=0.9), box(0, "false-alarm", confidence=0.5)],
        }],
        "errorFrames": [[3, 1, 0], [17, 1, 1]],
    }


def dump(doc):
    return json.dumps(doc).encode()


def parse(doc, exp=None):
    return parse_evaluation_document(dump(doc) if not isinstance(doc, bytes) else doc, exp or expected())


def edit(change):
    doc = good()
    change(doc)
    return doc


def test_a_good_document_round_trips_unchanged():
    assert parse(good()) == good()


def test_the_constants():
    assert (ev.EVALUATION, ev.DOCUMENT_VERSION, ev.SCORER_VERSION) == ("evaluation", 1, 1)
    assert ev.MAX_WORST_FRAMES == 24 == keys.MAX_EVALUATION_FRAMES
    assert ev.SPLITS == ("val", "train", "all")
    assert ev.MAX_MATRIX_CLASSES + 1 == MAX_MATRIX_SIZE


def test_the_device_is_optional():
    doc = edit(lambda d: d["settings"].pop("device"))
    assert "device" not in parse(doc)["settings"]


def test_unknown_fields_are_refused_not_dropped():
    assert parse(edit(lambda d: d.update(extra=1))) is None
    assert parse(edit(lambda d: d["frames"].update(extra=1))) is None


@pytest.mark.parametrize("name", ["type", "version", "scorerVersion", "evaluationId", "split", "classes", "frames", "settings",
                                  "metrics", "perClass", "unmatched", "confusion", "worst", "errorFrames"])
def test_a_missing_field_is_refused(name):
    assert parse(edit(lambda d: d.pop(name))) is None


# --- bytes ------------------------------------------------------------------------------------------------

def test_not_bytes_or_not_json():
    assert parse_evaluation_document("{}", expected()) is None
    assert parse_evaluation_document(b"", expected()) is None
    assert parse_evaluation_document(b"not json", expected()) is None
    assert parse_evaluation_document(b"[]", expected()) is None
    assert parse_evaluation_document(b"\xff\xfe", expected()) is None
    assert parse_evaluation_document(b"[" * 100000, expected()) is None


def test_two_mib_plus_one_byte_is_refused_and_two_mib_is_not_read_as_too_big():
    doc = dump(good())
    padded = doc + b" " * (MAX_DOCUMENT_BYTES - len(doc))
    assert len(padded) == MAX_DOCUMENT_BYTES and parse_evaluation_document(padded, expected()) == good()
    assert parse_evaluation_document(padded + b" ", expected()) is None


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_a_non_finite_number_is_refused(constant):
    assert parse(dump(good()).replace(b"0.8,", constant.encode() + b",", 1)) is None


def test_a_duplicate_key_is_refused():
    raw = dump(good()).replace(b'"split": "val"', b'"split": "val", "split": "val"')
    assert b'"split": "val", "split"' in raw and parse(raw) is None


# --- identity ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    lambda d: d.update(type="other"), lambda d: d.update(version=2), lambda d: d.update(version=True),
    lambda d: d.update(evaluationId="ev_fedcba9876543210"), lambda d: d.update(split="train"),
    lambda d: d.update(split="test"), lambda d: d.update(scorerVersion=0), lambda d: d.update(scorerVersion=True),
    lambda d: d.update(scorerVersion="1"),
])
def test_a_document_for_another_evaluation_or_shape_is_refused(change):
    assert parse(edit(change)) is None


def test_another_scorer_version_is_read_not_refused():
    assert parse(edit(lambda d: d.update(scorerVersion=7)))["scorerVersion"] == 7


def test_an_unknown_expected_split_is_refused():
    assert parse(good(), expected(split="test")) is None
    assert parse(edit(lambda d: d.update(split="train")), expected(split="train"))["split"] == "train"


# --- classes ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("names", [
    ["truck", "car", "bike", "bus"], ["car", "truck", "bike"], ["car", "truck", "bike", "bus", "van"], ["car", "truck", "bike", "Bus"],
])
def test_permuted_or_different_class_lists_are_refused(names):
    assert parse(good(), expected(classes=names)) is None


def test_duplicate_or_unclean_expected_names_are_refused():
    assert parse(good(), expected(classes=["car", "car", "bike", "bus"])) is None
    assert parse(good(), expected(classes=["car", "tr\nuck", "bike", "bus"])) is None
    assert parse(good(), expected(classes=["car", "x" * 101, "bike", "bus"])) is None
    assert parse(good(), expected(classes=["car", "", "bike", "bus"])) is None


def test_a_name_of_100_characters_is_fine_and_a_control_character_is_not():
    long = "x" * 100
    names = ["car", long, "bike", "bus"]
    doc = edit(lambda d: d["classes"][1].update(name=long))
    assert parse(doc, expected(classes=names))["classes"][1]["name"] == long
    bad = ["car", "tru\x07ck", "bike", "bus"]
    assert parse(edit(lambda d: d["classes"][1].update(name="tru\x07ck")), expected(classes=bad)) is None


def test_html_in_a_name_is_kept_as_text():
    names = ["car", "<b>x</b>", "bike", "bus"]
    got = parse(edit(lambda d: d["classes"][1].update(name="<b>x</b>")), expected(classes=names))
    assert got["classes"][1]["name"] == "<b>x</b>"


@pytest.mark.parametrize("change", [
    lambda d: d["classes"][0].update(inModel="yes"), lambda d: d["classes"][0].update(inVersion=1),
    lambda d: d["classes"][1].update(inModel=False), lambda d: d["classes"][0].update(extra=1),
    lambda d: d["classes"][0].pop("inVersion"), lambda d: d["classes"][0].update(name="truck"),
    lambda d: d.update(classes="car"), lambda d: d.update(classes=[]),
])
def test_a_bad_class_row_is_refused(change):
    assert parse(edit(change)) is None


def test_no_shared_class_is_refused():
    def none_shared(d):
        d["classes"][0]["inVersion"] = False
        d["classes"][2]["inVersion"] = False

    assert parse(edit(none_shared)) is None


def test_more_than_1000_classes_are_refused():
    names = [f"c{i}" for i in range(1001)]
    doc = edit(lambda d: d.update(classes=[{"name": n, "inModel": True, "inVersion": True} for n in names]))
    assert parse(doc, expected(classes=names)) is None


# --- frames, settings, metrics ----------------------------------------------------------------------------

@pytest.mark.parametrize("frames", [
    {"evaluated": 0, "inSplit": 10, "sampled": True}, {"evaluated": 11, "inSplit": 10, "sampled": False},
    {"evaluated": 5, "inSplit": 10, "sampled": False}, {"evaluated": 10, "inSplit": 10, "sampled": True},
    {"evaluated": 20001, "inSplit": 30000, "sampled": True}, {"evaluated": True, "inSplit": 10, "sampled": False},
    {"evaluated": 10, "inSplit": 10, "sampled": 0}, {"evaluated": 1.5, "inSplit": 10, "sampled": True},
])
def test_bad_frame_counts_are_refused(frames):
    assert parse(edit(lambda d: d.update(frames=frames))) is None


def test_a_sampled_split_is_recorded():
    doc = edit(lambda d: d.update(frames={"evaluated": 100, "inSplit": 9000, "sampled": True}))
    assert parse(doc)["frames"] == {"evaluated": 100, "inSplit": 9000, "sampled": True}


@pytest.mark.parametrize("key,value", [
    ("confidence", 1.1), ("iou", -0.1), ("collectConfidence", True), ("maxDetections", 0), ("maxDetections", 301),
    ("imageSize", 31), ("imageSize", 4097), ("imageSize", 640.5), ("device", ""), ("device", "x" * 33), ("device", 3),
    ("device", "cu\nda"),
])
def test_bad_settings_are_refused(key, value):
    assert parse(edit(lambda d: d["settings"].update({key: value}))) is None


@pytest.mark.parametrize("metrics", [
    {}, {"precision": 0.8}, {"precision": 0.8, "recall": 0.7, "map50": 0.75, "map5095": 0.5, "extra": 0.1},
    {"precision": 1.1, "recall": 0.7, "map50": 0.75, "map5095": 0.5}, {"precision": True, "recall": 0.7, "map50": 0.75, "map5095": 0.5},
    {"precision": None, "recall": 0.7, "map50": 0.75, "map5095": 0.5}, {"precision": "0.8", "recall": 0.7, "map50": 0.75, "map5095": 0.5},
    {"precision": -0.001, "recall": 0.7, "map50": 0.75, "map5095": 0.5}, [],
])
def test_metrics_must_be_the_familys_and_in_range(metrics):
    assert parse(edit(lambda d: d.update(metrics=metrics))) is None


def test_without_a_family_metric_list_any_contract_metric_is_allowed_and_nothing_else():
    exp = expected(metrics=None)
    assert parse(edit(lambda d: d.update(metrics={"map50": 0.5})), exp)["metrics"] == {"map50": 0.5}
    assert parse(edit(lambda d: d.update(metrics={"notAMetric": 0.5})), exp) is None


# --- per class, unmatched ---------------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    lambda d: d["perClass"][0].update(classId=1), lambda d: d["perClass"][0].update(classId=3),
    lambda d: d["perClass"][0].update(classId=9), lambda d: d["perClass"][0].update(classId=True),
    lambda d: d["perClass"][1].update(classId=0), lambda d: d["perClass"][0].update(objects=-1),
    lambda d: d["perClass"][0].update(objects=True), lambda d: d["perClass"][0].update(frames=1.5),
    lambda d: d["perClass"][0].update(precision=1.5), lambda d: d["perClass"][0].update(map50=None),
    lambda d: d["perClass"][0].pop("recall"), lambda d: d["perClass"][0].update(extra=1),
    lambda d: d.update(perClass=d["perClass"] * 3),
])
def test_a_bad_per_class_row_is_refused(change):
    assert parse(edit(change)) is None


@pytest.mark.parametrize("change", [
    lambda d: d["unmatched"]["modelOnly"][0].update(classId=0),
    lambda d: d["unmatched"]["modelOnly"][0].update(classId=3),
    lambda d: d["unmatched"]["versionOnly"][0].update(classId=1),
    lambda d: d["unmatched"]["modelOnly"][0].update(predicted=-1),
    lambda d: d["unmatched"]["versionOnly"][0].update(objects=True),
    lambda d: d["unmatched"]["modelOnly"].append(dict(d["unmatched"]["modelOnly"][0])),
    lambda d: d["unmatched"]["modelOnly"][0].update(objects=3),
    lambda d: d["unmatched"].pop("versionOnly"),
    lambda d: d["unmatched"].update(extra=[]),
    lambda d: d.update(unmatched=[]),
])
def test_a_bad_unmatched_row_is_refused(change):
    assert parse(edit(change)) is None


def test_empty_unmatched_lists_are_fine():
    assert parse(edit(lambda d: d.update(unmatched={"modelOnly": [], "versionOnly": []}))) is not None


# --- confusion --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change", [
    lambda d: d["confusion"].update(classes=["bike", "car", "background"]),
    lambda d: d["confusion"].update(classes=["car", "bike", "other"]),
    lambda d: d["confusion"].update(matrix=[[1, 0], [0, 1]], classes=["car", "bike"]),
    lambda d: d["confusion"].update(matrix=[[30, 1, 2], [0, 6, 1]]),
    lambda d: d["confusion"].update(matrix=[[30, 1, -2], [0, 6, 1], [3, 0, 0]]),
    lambda d: d["confusion"].update(matrix=[[30, 1, 2.5], [0, 6, 1], [3, 0, 0]]),
    lambda d: d["confusion"].update(matrix=[[30, 1, True], [0, 6, 1], [3, 0, 0]]),
    lambda d: d["confusion"].update(confidence=2), lambda d: d["confusion"].update(iou=None),
    lambda d: d["confusion"].pop("iou"), lambda d: d["confusion"].update(extra=1),
    lambda d: d["confusion"].update(pairs=[]), lambda d: d.update(confusion=[]),
])
def test_a_bad_confusion_matrix_is_refused(change):
    assert parse(edit(change)) is None


def large(shared, with_matrix):
    names = [f"c{i}" for i in range(shared)]
    classes = [{"name": n, "inModel": True, "inVersion": True} for n in names]
    doc = good()
    doc["classes"] = classes
    doc["perClass"] = [
        {"classId": i, "objects": 1, "frames": 1, "precision": 0.5, "recall": 0.5, "map50": 0.5, "map5095": 0.5}
        for i in range(shared)
    ]
    doc["unmatched"] = {"modelOnly": [], "versionOnly": []}
    doc["worst"] = []
    doc["errorFrames"] = []
    if with_matrix:
        size = shared + 1
        doc["confusion"] = {"confidence": 0.4, "iou": 0.5, "classes": names + ["background"], "matrix": [[0] * size for _ in range(size)]}
    else:
        doc["confusion"] = {"confidence": 0.4, "iou": 0.5, "pairs": [{"trueClassId": 0, "predictedClassId": 1, "count": 5}]}
    return doc, names


def test_a_matrix_is_allowed_up_to_100_shared_classes():
    doc, names = large(100, True)
    assert parse(doc, expected(classes=names)) is not None


def test_above_100_shared_classes_the_matrix_is_refused_and_pairs_are_required():
    doc, names = large(101, True)
    assert parse(doc, expected(classes=names)) is None
    doc, names = large(101, False)
    got = parse(doc, expected(classes=names))
    assert got["confusion"]["pairs"] == [{"trueClassId": 0, "predictedClassId": 1, "count": 5}]


def test_pairs_are_refused_at_100_shared_classes_or_fewer():
    doc, names = large(100, False)
    assert parse(doc, expected(classes=names)) is None


@pytest.mark.parametrize("pairs", [
    [{"trueClassId": 0, "predictedClassId": 0, "count": 1}], [{"trueClassId": 0, "predictedClassId": 1, "count": 0}],
    [{"trueClassId": 0, "predictedClassId": 101, "count": 1}], [{"trueClassId": 0, "predictedClassId": 1, "count": True}],
    [{"trueClassId": 0, "predictedClassId": 1, "count": 1}] * 2,
    [{"trueClassId": i % 50, "predictedClassId": 50 + i // 50, "count": 1} for i in range(51)],
    [{"trueClassId": 0, "predictedClassId": 1}], "x",
])
def test_bad_pairs_are_refused(pairs):
    doc, names = large(101, False)
    doc["confusion"]["pairs"] = pairs
    assert parse(doc, expected(classes=names)) is None


def test_50_pairs_are_fine():
    doc, names = large(101, False)
    doc["confusion"]["pairs"] = [{"trueClassId": i, "predictedClassId": i + 1, "count": 1} for i in range(50)]
    assert len(parse(doc, expected(classes=names))["confusion"]["pairs"]) == 50


def test_a_document_with_1000_classes_stays_under_the_cap():
    doc, names = large(1000, False)
    doc["confusion"]["pairs"] = [{"trueClassId": i, "predictedClassId": i + 1, "count": 99999} for i in range(50)]
    doc["perClass"] = [
        {"classId": i, "objects": 99999, "frames": 99999, "precision": 0.123456, "recall": 0.123456, "map50": 0.123456, "map5095": 0.123456}
        for i in range(1000)
    ]
    doc["errorFrames"] = [[i, 99, 99] for i in range(5000)]
    doc["frames"] = {"evaluated": 5000, "inSplit": 5000, "sampled": False}
    raw = dump(doc)
    assert len(raw) < MAX_DOCUMENT_BYTES
    assert parse(raw, expected(classes=names)) is not None


# --- worst frames and error frames ------------------------------------------------------------------------

def worst(index=1, **changes):
    row = copy.deepcopy(good()["worst"][0])
    row.update(index=index, **changes)
    return row


@pytest.mark.parametrize("change", [
    lambda r: r.update(index=0), lambda r: r.update(index=25), lambda r: r.update(index=True), lambda r: r.update(frame=-1),
    lambda r: r.update(width=0), lambda r: r.update(height=16385), lambda r: r.update(misses=-1), lambda r: r.update(falseAlarms=1.5),
    lambda r: r.pop("truths"), lambda r: r.update(extra=1),
    lambda r: r["truths"][0].update(classId=1), lambda r: r["truths"][0].update(classId=3),
    lambda r: r["truths"][0].update(outcome="false-alarm"), lambda r: r["truths"][0].update(outcome="lost"),
    lambda r: r["truths"][0].update(box=[0.5, 0.2, 0.1, 0.6]), lambda r: r["truths"][0].update(box=[0.1, 0.2, 1.1, 0.6]),
    lambda r: r["truths"][0].update(box=[0.1, 0.2, 0.5]), lambda r: r["truths"][0].update(confidence=0.5),
    lambda r: r["predictions"][0].update(outcome="missed"), lambda r: r["predictions"][0].pop("confidence"),
    lambda r: r["predictions"][0].update(confidence=1.5), lambda r: r["predictions"][0].update(classId=1),
    lambda r: r.update(truths=[box(0)] * 101), lambda r: r.update(predictions=[box(0, "found", confidence=0.5)] * 101),
    lambda r: r.update(truths="x"),
])
def test_a_bad_worst_frame_is_refused(change):
    row = worst()
    change(row)
    assert parse(edit(lambda d: d.update(worst=[row]))) is None


def test_a_wrong_class_is_tagged_on_both_sides():
    row = worst(truths=[box(0, "wrong-class")], predictions=[box(2, "wrong-class", confidence=0.7)])
    got = parse(edit(lambda d: d.update(worst=[row])))
    assert got["worst"][0]["truths"][0]["outcome"] == "wrong-class"
    assert got["worst"][0]["predictions"][0]["outcome"] == "wrong-class"


def test_100_boxes_per_side_and_24_frames_are_fine_and_25_is_not():
    many = worst(truths=[box(0)] * 100, predictions=[box(0, "found", confidence=0.5)] * 100)
    assert parse(edit(lambda d: d.update(worst=[many]))) is not None
    rows = [worst(index=i, frame=i) for i in range(1, 25)]
    assert len(parse(edit(lambda d: d.update(worst=rows))) ["worst"]) == 24
    assert parse(edit(lambda d: d.update(worst=rows + [worst(index=1, frame=99)]))) is None


def test_a_repeated_worst_index_is_refused():
    assert parse(edit(lambda d: d.update(worst=[worst(1), worst(1, frame=18)]))) is None


def test_no_worst_frames_is_fine():
    assert parse(edit(lambda d: d.update(worst=[], errorFrames=[])))["worst"] == []


@pytest.mark.parametrize("rows", [
    [[1, 0]], [[1, 0, 0, 0]], [[-1, 0, 0]], [[1, -1, 0]], [[1, 0, 1.5]], [[True, 0, 0]], [[2, 0, 0], [1, 0, 0]],
    [[1, 0, 0], [1, 1, 0]], "x", [[1, 0, 0]] * 2, [[i, 1, 0] for i in range(101)],
])
def test_bad_error_frames_are_refused(rows):
    assert parse(edit(lambda d: d.update(errorFrames=rows))) is None


def test_5000_error_frames_are_fine_and_5001_is_not():
    doc = edit(lambda d: d.update(frames={"evaluated": 6000, "inSplit": 6000, "sampled": False},
                                  errorFrames=[[i, 1, 0] for i in range(5000)]))
    assert len(parse(doc)["errorFrames"]) == 5000
    doc["errorFrames"].append([5000, 1, 0])
    assert parse(doc) is None


def test_more_error_frames_than_frames_evaluated_is_refused():
    assert parse(edit(lambda d: d.update(frames={"evaluated": 1, "inSplit": 1, "sampled": False}))) is None


def test_worst_indexes_must_run_from_one_without_gaps():
    assert parse(edit(lambda d: d.update(worst=[worst(2)]))) is None
    assert parse(edit(lambda d: d.update(worst=[worst(1), worst(3, frame=18)]))) is None
    assert parse(edit(lambda d: d.update(worst=[worst(2), worst(1, frame=18)]))) is not None


def test_worst_frames_must_be_distinct_frames():
    assert parse(edit(lambda d: d.update(worst=[worst(1), worst(2)]))) is None


def test_per_class_needs_exactly_one_row_per_shared_class():
    assert parse(edit(lambda d: d.update(perClass=d["perClass"][:1]))) is None
    assert parse(edit(lambda d: d.update(perClass=[]))) is None
    assert parse(edit(lambda d: d.update(perClass=d["perClass"][::-1]))) is not None


@pytest.mark.parametrize("change", [
    lambda d: d.update(version=1.0), lambda d: d.update(version=True), lambda d: d.update(version="1"),
    lambda d: d.update(type=["evaluation"]), lambda d: d.update(type=None),
])
def test_version_and_type_are_compared_strictly(change):
    assert parse(edit(change)) is None

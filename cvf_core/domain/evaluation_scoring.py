"""Scores detections against ground truth and builds the evaluation document (v1).

Framework-neutral: boxes in, numbers out, no I/O. ``score_detections`` does the counting (class-aware COCO-style
greedy matching for the average precision, a class-agnostic pass at the chosen confidence for the confusion matrix
and the frame errors); ``evaluation_document`` turns its result into the document that
``cvf_core.domain.evaluation.parse_evaluation_document`` reads, and checks it with that reader before returning.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cvf_core.blob.keys import EVALUATION_ID
from cvf_core.domain.class_labels import safe_class_label
from cvf_core.domain.evaluation import (
    BACKGROUND,
    DOCUMENT_VERSION,
    EVALUATION,
    MAX_BOXES_PER_FRAME,
    MAX_CLASS_NAME,
    MAX_CLASSES,
    MAX_CONFUSED_PAIRS,
    MAX_ERROR_FRAMES,
    MAX_FRAMES,
    MAX_MATRIX_CLASSES,
    MAX_WORST_FRAMES,
    SCORER_VERSION,
    SPLITS,
    ExpectedEvaluation,
    parse_evaluation_document,
)
from cvf_core.domain.predictions import MAX_FRAME_SIDE, finite_number, unit_value

AP_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
MATCH_IOU = 0.5
METRIC_IDS = ("precision", "recall", "map50", "map5095")
_RECALL_POINTS = np.arange(101) / 100.0

Box = Sequence[float]


@dataclass(frozen=True)
class FrameData:
    """One evaluated frame. Truths are ``(version_class_id, box)``, predictions ``(model_class_id, confidence, box)``.

    Boxes are ``(x1, y1, x2, y2)`` in 0..1 of the frame.
    """

    frame: int
    width: int
    height: int
    truths: Sequence[tuple[int, Box]] = ()
    predictions: Sequence[tuple[int, float, Box]] = ()


def _duplicates(names: Sequence[str], side: str) -> None:
    if len(set(names)) != len(names):
        raise ValueError(f"{side} class names must be unique")


def build_class_map(model_names: Sequence[str], version_names: Sequence[str]) -> dict[int, int]:
    """Model class id -> version class id for every class both sides name the same (exact match)."""
    _duplicates(model_names, "model")
    _duplicates(version_names, "version")
    by_name = {name: i for i, name in enumerate(version_names)}
    mapping = {m: by_name[name] for m, name in enumerate(model_names) if name in by_name}
    if not mapping:
        raise ValueError("the model and the dataset version share no class")
    return mapping


def evaluation_class_names(model_names: Sequence[str], version_names: Sequence[str]) -> list[str]:
    """The document's ``classes`` order: every model name, then the version-only names in version order."""
    _duplicates(model_names, "model")
    _duplicates(version_names, "version")
    known = set(model_names)
    return list(model_names) + [name for name in version_names if name not in known]


def _box(value: Any) -> tuple[float, float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or not all(finite_number(v) for v in value):
        raise ValueError("a box must be four numbers")
    x1, y1, x2, y2 = (float(v) for v in value)
    if not all(0.0 <= v <= 1.0 for v in (x1, y1, x2, y2)) or x1 > x2 or y1 > y2:
        raise ValueError("a box must lie in 0..1 with x1 <= x2 and y1 <= y2")
    return x1, y1, x2, y2


def _whole(value: Any, low: int, high: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{what} must be a whole number from {low} to {high}")
    return value


class _Frame:
    """A validated frame: shared-class truths and predictions as arrays, plus the counts of the unshared ones."""

    __slots__ = (
        "frame", "width", "height", "t_cls", "t_box", "p_cls", "p_conf", "p_box", "p_order", "model_only", "version_only",
    )

    def __init__(self, data: FrameData, class_map: Mapping[int, int], version_ids: frozenset[int]):
        if not isinstance(data, FrameData):
            raise ValueError("frames must be FrameData")
        self.frame = _whole(data.frame, 0, 2 ** 31 - 1, "frame")
        self.width = _whole(data.width, 1, MAX_FRAME_SIDE, "width")
        self.height = _whole(data.height, 1, MAX_FRAME_SIDE, "height")
        t_cls: list[int] = []
        t_box: list[tuple[float, ...]] = []
        self.version_only: Counter[int] = Counter()
        for entry in data.truths:
            try:
                class_id, box = entry
            except (TypeError, ValueError):
                raise ValueError("a truth must be (class id, box)") from None
            _whole(class_id, 0, 2 ** 31 - 1, "a truth class id")
            checked = _box(box)
            if class_id in version_ids:
                t_cls.append(class_id)
                t_box.append(checked)
            else:
                self.version_only[class_id] += 1
        p_cls: list[int] = []
        p_conf: list[float] = []
        p_box: list[tuple[float, ...]] = []
        self.model_only: Counter[int] = Counter()
        for entry in data.predictions:
            try:
                class_id, confidence, box = entry
            except (TypeError, ValueError):
                raise ValueError("a prediction must be (class id, confidence, box)") from None
            _whole(class_id, 0, 2 ** 31 - 1, "a prediction class id")
            if not finite_number(confidence) or not 0 <= confidence <= 1:
                raise ValueError("a confidence must be a number from 0 to 1")
            checked = _box(box)
            if class_id in class_map:
                p_cls.append(class_map[class_id])
                p_conf.append(float(confidence))
                p_box.append(checked)
            else:
                self.model_only[class_id] += 1
        self.t_cls = np.asarray(t_cls, dtype=np.int64)
        self.t_box = np.asarray(t_box, dtype=np.float64).reshape(-1, 4)
        self.p_cls = np.asarray(p_cls, dtype=np.int64)
        self.p_conf = np.asarray(p_conf, dtype=np.float64)
        self.p_box = np.asarray(p_box, dtype=np.float64).reshape(-1, 4)
        # Descending confidence, ties in input order.
        self.p_order = np.argsort(-self.p_conf, kind="stable")


def _iou_matrix(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """IoU of every box of ``first`` (n, 4) with every box of ``second`` (m, 4); 0 where the union has no area."""
    if len(first) == 0 or len(second) == 0:
        return np.zeros((len(first), len(second)))
    iw = np.minimum(first[:, None, 2], second[None, :, 2]) - np.maximum(first[:, None, 0], second[None, :, 0])
    ih = np.minimum(first[:, None, 3], second[None, :, 3]) - np.maximum(first[:, None, 1], second[None, :, 1])
    inter = np.maximum(iw, 0.0) * np.maximum(ih, 0.0)
    area_a = (first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1])
    area_b = (second[:, 2] - second[:, 0]) * (second[:, 3] - second[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def _match_frame(frame: _Frame, sink: dict[int, tuple[list[float], list[tuple[bool, ...]]]]) -> None:
    """Greedy class-aware matching of one frame at every AP threshold; appends (confidence, tp flags) per class."""
    if len(frame.p_cls) == 0:
        return
    iou = _iou_matrix(frame.p_box, frame.t_box)
    same_class = frame.p_cls[:, None] == frame.t_cls[None, :]
    iou = np.where(same_class, iou, 0.0)
    near = iou >= MATCH_IOU
    candidates: dict[int, list[tuple[float, int]]] = {}
    for p in np.nonzero(near.any(axis=1))[0].tolist():
        js = np.nonzero(near[p])[0].tolist()
        ranked = sorted(((float(iou[p, j]), j) for j in js), key=lambda pair: (-pair[0], pair[1]))
        candidates[p] = ranked
    matched = [set() for _ in AP_THRESHOLDS]
    never = (False,) * len(AP_THRESHOLDS)
    for p in frame.p_order.tolist():
        cls = int(frame.p_cls[p])
        confs, flags = sink.setdefault(cls, ([], []))
        confs.append(float(frame.p_conf[p]))
        ranked = candidates.get(p)
        if not ranked:
            flags.append(never)
            continue
        row = []
        for k, threshold in enumerate(AP_THRESHOLDS):
            taken = matched[k]
            hit = False
            for value, j in ranked:
                if j in taken:
                    continue
                if value >= threshold:
                    taken.add(j)
                    hit = True
                break
            row.append(hit)
        flags.append(tuple(row))


def _average_precision(tp: np.ndarray, objects: int) -> float:
    """101-point interpolated AP of predictions already in descending confidence; ``tp`` flags true positives."""
    if objects == 0 or len(tp) == 0:
        return 0.0
    tpc = np.cumsum(tp)
    fpc = np.cumsum(~tp)
    recall = tpc / objects
    precision = tpc / (tpc + fpc)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, _RECALL_POINTS, side="left")
    values = np.where(idx < len(envelope), envelope[np.minimum(idx, len(envelope) - 1)], 0.0)
    return float(values.mean())


def _frame_outcomes(frame: _Frame, chosen: float, iou_threshold: float):
    """Class-agnostic matching of a frame at the chosen confidence.

    Returns ``(truth_outcomes, kept_prediction_indexes, prediction_outcomes, pairs)`` where ``pairs`` lists the matched
    ``(truth_index, prediction_index)``.
    """
    kept = np.nonzero(frame.p_conf >= chosen)[0]
    t_count = len(frame.t_cls)
    truth_out = ["missed"] * t_count
    pred_out = ["false-alarm"] * len(kept)
    pairs: list[tuple[int, int]] = []
    if t_count and len(kept):
        iou = _iou_matrix(frame.t_box, frame.p_box[kept])
        ts, ps = np.nonzero(iou >= iou_threshold)
        ranked = sorted(zip(ts.tolist(), ps.tolist()), key=lambda pair: (-float(iou[pair[0], pair[1]]), pair[0], pair[1]))
        used_t: set[int] = set()
        used_p: set[int] = set()
        for t, p in ranked:
            if t in used_t or p in used_p:
                continue
            used_t.add(t)
            used_p.add(p)
            outcome = "found" if frame.t_cls[t] == frame.p_cls[kept[p]] else "wrong-class"
            truth_out[t] = outcome
            pred_out[p] = outcome
            pairs.append((t, p))
    return truth_out, kept, pred_out, pairs


def _tagged(frame: _Frame, chosen: float, iou_threshold: float, misses: int, alarms: int) -> dict[str, Any]:
    truth_out, kept, pred_out, _ = _frame_outcomes(frame, chosen, iou_threshold)
    truths = [
        (int(frame.t_cls[t]), tuple(float(v) for v in frame.t_box[t]), truth_out[t])
        for t in range(min(len(truth_out), MAX_BOXES_PER_FRAME))
    ]
    predictions = [
        (int(frame.p_cls[p]), float(frame.p_conf[p]), tuple(float(v) for v in frame.p_box[p]), pred_out[i])
        for i, p in sorted(enumerate(kept.tolist()), key=lambda pair: (-float(frame.p_conf[pair[1]]), pair[0]))[:MAX_BOXES_PER_FRAME]
    ]
    return {
        "frame": frame.frame, "width": frame.width, "height": frame.height, "misses": misses, "falseAlarms": alarms,
        "truths": truths, "predictions": predictions,
    }


def score_detections(frames: Sequence[FrameData], class_map: Mapping[int, int], *, iou: float = MATCH_IOU) -> dict[str, Any]:
    """Score ``frames`` over the shared classes of ``class_map``; see the module docstring for the numbers returned.

    ``iou`` only drives the confusion pass and the frame errors (and the confidence-independent counts built from
    them); average precision and F1 always use ``MATCH_IOU`` (0.5) and the thresholds in ``AP_THRESHOLDS``. The
    confusion matrix is class-agnostic (a prediction matches the best-overlapping truth of any class), so its
    diagonal need not equal a class's per-class recall.

    Values are plain Python numbers, unrounded except the chosen ``confidence``, which is rounded to 4 decimals. Raises ValueError for no frames, an empty class map, an ``iou``
    outside (0, 1] or a bad frame (duplicate frame number, box outside 0..1, confidence outside 0..1, ...).
    """
    if not class_map:
        raise ValueError("the class map is empty")
    if not finite_number(iou) or not 0 < iou <= 1:
        raise ValueError("iou must be a number above 0 and at most 1")
    if not frames:
        raise ValueError("there are no frames to score")
    version_ids = frozenset(class_map.values())
    checked = [_Frame(data, class_map, version_ids) for data in frames]
    if len({f.frame for f in checked}) != len(checked):
        raise ValueError("frame numbers must be unique")
    shared = sorted(set(class_map.values()))

    objects: Counter[int] = Counter()
    object_frames: Counter[int] = Counter()
    model_only: Counter[int] = Counter()
    version_only: Counter[int] = Counter()
    sink: dict[int, tuple[list[float], list[tuple[bool, ...]]]] = {}
    for frame in checked:
        for cls in frame.t_cls.tolist():
            objects[cls] += 1
        for cls in set(frame.t_cls.tolist()):
            object_frames[cls] += 1
        model_only.update(frame.model_only)
        version_only.update(frame.version_only)
        _match_frame(frame, sink)

    per_class_ap: dict[int, tuple[float, float]] = {}
    sorted_conf: dict[int, np.ndarray] = {}
    cum_tp: dict[int, np.ndarray] = {}
    for cls in shared:
        confs, flags = sink.get(cls, ([], []))
        if not confs:
            per_class_ap[cls] = (0.0, 0.0)
            continue
        order = np.argsort(-np.asarray(confs), kind="stable")
        matrix = np.asarray(flags, dtype=bool)[order]
        sorted_conf[cls] = np.asarray(confs, dtype=np.float64)[order]
        cum_tp[cls] = np.cumsum(matrix[:, 0])
        aps = [_average_precision(matrix[:, k], objects[cls]) for k in range(len(AP_THRESHOLDS))]
        per_class_ap[cls] = (aps[0], float(sum(aps) / len(aps)))

    scored = [cls for cls in shared if objects[cls] > 0]
    candidates = (
        np.unique(np.concatenate([c for c in sorted_conf.values()]))[::-1] if sorted_conf else np.zeros(0)
    )

    def at(cls: int, confidence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Precision and recall of ``cls`` keeping the predictions with confidence >= each value."""
        zeros = np.zeros(len(confidence))
        if cls not in sorted_conf:
            return zeros, zeros.copy()
        kept = np.searchsorted(-sorted_conf[cls], -confidence, side="right")
        tp = np.where(kept > 0, cum_tp[cls][np.maximum(kept - 1, 0)], 0)
        precision = np.where(kept > 0, tp / np.maximum(kept, 1), 0.0)
        return precision, tp / max(objects[cls], 1)

    if len(candidates) and scored:
        total = np.zeros(len(candidates))
        for cls in scored:
            precision, recall = at(cls, candidates)
            denominator = precision + recall
            total = total + np.where(denominator > 0, 2 * precision * recall / np.where(denominator > 0, denominator, 1.0), 0.0)
        mean_f1 = total / len(scored)
        best = int(np.argmax(mean_f1))
        # Candidates run from the highest confidence down; with no true positive anywhere the lowest keeps the most.
        chosen = float(candidates[-1] if mean_f1[best] <= 0 else candidates[best])
        chosen = round(chosen, 4)
    else:
        chosen = 0.0

    at_chosen = np.asarray([chosen])
    per_class: dict[int, dict[str, Any]] = {}
    for cls in shared:
        if len(candidates):
            precision, recall = (float(v[0]) for v in at(cls, at_chosen))
        else:
            precision = recall = 0.0
        per_class[cls] = {
            "objects": objects[cls], "frames": object_frames[cls], "precision": precision, "recall": recall,
            "map50": per_class_ap[cls][0] if objects[cls] else 0.0,
            "map5095": per_class_ap[cls][1] if objects[cls] else 0.0,
        }

    def mean(key: str) -> float:
        return float(sum(per_class[c][key] for c in scored) / len(scored)) if scored else 0.0

    metrics = {"precision": mean("precision"), "recall": mean("recall"), "map50": mean("map50"), "map5095": mean("map5095")}

    # Class-agnostic pass at the chosen confidence: the confusion counts and the frame errors.
    counts: Counter[tuple[int, int]] = Counter()
    errors: list[tuple[int, int, int]] = []
    by_frame: dict[int, _Frame] = {}
    for frame in checked:
        truth_out, kept, pred_out, pairs = _frame_outcomes(frame, chosen, iou)
        for t, p in pairs:
            counts[(int(frame.t_cls[t]), int(frame.p_cls[kept[p]]))] += 1
        matched_t = {t for t, _ in pairs}
        matched_p = {p for _, p in pairs}
        for t in range(len(truth_out)):
            if t not in matched_t:
                counts[(int(frame.t_cls[t]), -1)] += 1
        for p in range(len(pred_out)):
            if p not in matched_p:
                counts[(-1, int(frame.p_cls[kept[p]]))] += 1
        misses = sum(1 for o in truth_out if o != "found")
        alarms = sum(1 for o in pred_out if o != "found")
        if misses + alarms:
            errors.append((frame.frame, misses, alarms))
            by_frame[frame.frame] = frame
    errors.sort()

    if len(shared) <= MAX_MATRIX_CLASSES:
        position = {cls: i for i, cls in enumerate(shared)}
        position[-1] = len(shared)
        matrix_rows = [[0] * (len(shared) + 1) for _ in range(len(shared) + 1)]
        for (true_id, predicted_id), count in counts.items():
            matrix_rows[position[true_id]][position[predicted_id]] += count
        confusion = {"classIds": shared, "matrix": matrix_rows, "pairs": []}
    else:
        pairs_ranked = sorted(
            ((t, p, c) for (t, p), c in counts.items() if t >= 0 and p >= 0 and t != p),
            key=lambda row: (-row[2], row[0], row[1]),
        )
        confusion = {"classIds": shared, "matrix": None, "pairs": [list(r) for r in pairs_ranked[:MAX_CONFUSED_PAIRS]]}

    worst_rows = sorted(errors, key=lambda row: (-(row[1] + row[2]), row[0]))[:MAX_WORST_FRAMES]
    worst = [_tagged(by_frame[frame], chosen, iou, misses, alarms) for frame, misses, alarms in worst_rows]

    return {
        "confidence": chosen, "metrics": metrics, "perClass": per_class,
        "modelOnly": dict(sorted(model_only.items())), "versionOnly": dict(sorted(version_only.items())),
        "confusion": confusion, "errorFrames": [list(row) for row in errors], "worst": worst,
    }


def _check_class(entry: Any, index: int, count: int, what: str) -> None:
    if not isinstance(entry, (list, tuple)) or not entry:
        raise ValueError(f"{what} must be a tuple starting with its class id")
    class_id = entry[index]
    if isinstance(class_id, bool) or not isinstance(class_id, int) or not 0 <= class_id < count:
        raise ValueError(f"{what} class id is not one of the {count} class names")


def _round(value: float) -> float:
    return unit_value(min(1.0, max(0.0, float(value)))) or 0.0


def _document_box(box: Sequence[float]) -> list[float]:
    return [_round(v) for v in box]


def evaluation_document(
    *,
    evaluation_id: str,
    split: str,
    model_names: Sequence[str],
    version_names: Sequence[str],
    frames: Sequence[FrameData],
    frames_in_split: int,
    collect_confidence: float,
    max_detections: int,
    image_size: int,
    metric_ids: Sequence[str],
    device: str | None = None,
) -> dict[str, Any]:
    """The evaluation document of ``frames``, checked by ``parse_evaluation_document`` (the returned dict is its result).

    Raises ValueError for anything the reader would refuse.
    """
    if not isinstance(evaluation_id, str) or not EVALUATION_ID.fullmatch(evaluation_id):
        raise ValueError("evaluation_id is not an evaluation id")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}")
    unknown = [m for m in metric_ids if m not in METRIC_IDS]
    if unknown or not metric_ids:
        raise ValueError("metric_ids must be a non-empty list of precision, recall, map50 or map5095")
    class_map = build_class_map(model_names, version_names)
    names = evaluation_class_names(model_names, version_names)
    if len(names) > MAX_CLASSES:
        raise ValueError(f"at most {MAX_CLASSES} classes")
    for name in names:
        if not isinstance(name, str) or not 0 < len(name) <= MAX_CLASS_NAME or name != safe_class_label(name):
            raise ValueError("a class name is empty, too long or has characters that are not printable")
    if not frames:
        raise ValueError("there are no frames to score")
    if len(frames) > MAX_FRAMES or not isinstance(frames_in_split, int) or isinstance(frames_in_split, bool):
        raise ValueError("too many frames, or frames_in_split is not a whole number")
    if len(frames) > frames_in_split:
        raise ValueError("more frames were evaluated than the split holds")

    for frame in frames:
        if not isinstance(frame, FrameData):
            raise ValueError("frames must be FrameData")
        for entry in frame.truths:
            _check_class(entry, 0, len(version_names), "a truth")
        for entry in frame.predictions:
            _check_class(entry, 0, len(model_names), "a prediction")

    scored = score_detections(frames, class_map)
    index_of = {name: i for i, name in enumerate(names)}
    version_index = {v: index_of[version_names[v]] for v in range(len(version_names))}
    model_index = {m: m for m in range(len(model_names))}
    shared_by_doc = sorted(class_map.values(), key=lambda v: version_index[v])

    unmatched_model = [m for m in range(len(model_names)) if m not in class_map]
    shared_versions = set(class_map.values())
    unmatched_version = [v for v in range(len(version_names)) if v not in shared_versions]
    confusion_in = scored["confusion"]
    confusion: dict[str, Any] = {"confidence": _round(scored["confidence"]), "iou": MATCH_IOU}
    if confusion_in["matrix"] is not None:
        positions = {cls: i for i, cls in enumerate(confusion_in["classIds"])}
        order = [positions[v] for v in shared_by_doc] + [len(shared_by_doc)]
        confusion["classes"] = [names[version_index[v]] for v in shared_by_doc] + [BACKGROUND]
        confusion["matrix"] = [[confusion_in["matrix"][r][c] for c in order] for r in order]
    else:
        confusion["pairs"] = [
            {"trueClassId": version_index[t], "predictedClassId": version_index[p], "count": c}
            for t, p, c in confusion_in["pairs"]
        ]

    kept_errors = sorted(
        sorted(scored["errorFrames"], key=lambda row: (-(row[1] + row[2]), row[0]))[:MAX_ERROR_FRAMES]
    )

    def truth_row(vid: int, box: Sequence[float], outcome: str) -> dict[str, Any]:
        return {"classId": version_index[vid], "box": _document_box(box), "outcome": outcome}

    def prediction_row(vid: int, confidence: float, box: Sequence[float], outcome: str) -> dict[str, Any]:
        return {"classId": version_index[vid], "box": _document_box(box), "outcome": outcome, "confidence": _round(confidence)}

    document = {
        "type": EVALUATION,
        "version": DOCUMENT_VERSION,
        "scorerVersion": SCORER_VERSION,
        "evaluationId": evaluation_id,
        "split": split,
        "classes": [
            {"name": name, "inModel": name in set(model_names), "inVersion": name in set(version_names)} for name in names
        ],
        "frames": {"evaluated": len(frames), "inSplit": frames_in_split, "sampled": len(frames) < frames_in_split},
        "settings": {
            "confidence": _round(scored["confidence"]), "iou": MATCH_IOU, "collectConfidence": collect_confidence,
            "maxDetections": max_detections, "imageSize": image_size,
        },
        "metrics": {key: _round(scored["metrics"][key]) for key in metric_ids},
        "perClass": [
            {
                "classId": version_index[v], "objects": scored["perClass"][v]["objects"],
                "frames": scored["perClass"][v]["frames"],
                **{k: _round(scored["perClass"][v][k]) for k in ("precision", "recall", "map50", "map5095")},
            }
            for v in shared_by_doc
        ],
        "unmatched": {
            "modelOnly": [{"classId": model_index[m], "predicted": scored["modelOnly"].get(m, 0)} for m in unmatched_model],
            "versionOnly": [
                {"classId": version_index[v], "objects": scored["versionOnly"].get(v, 0)} for v in unmatched_version
            ],
        },
        "confusion": confusion,
        "worst": [
            {
                "index": i + 1, "frame": row["frame"], "width": row["width"], "height": row["height"],
                "misses": row["misses"], "falseAlarms": row["falseAlarms"],
                "truths": [truth_row(*t) for t in row["truths"]],
                "predictions": [prediction_row(*p) for p in row["predictions"]],
            }
            for i, row in enumerate(scored["worst"])
        ],
        "errorFrames": kept_errors,
    }
    if device is not None:
        document["settings"]["device"] = device
    try:
        raw = json.dumps(document, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("the evaluation document is not valid JSON") from exc
    parsed = parse_evaluation_document(raw, ExpectedEvaluation(evaluation_id, split, names, tuple(metric_ids)))
    if parsed is None:
        raise ValueError("the evaluation document does not satisfy the document reader")
    return parsed


__all__ = [
    "AP_THRESHOLDS", "FrameData", "build_class_map", "evaluation_class_names", "score_detections", "evaluation_document",
]

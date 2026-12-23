"""Dataset health: checks on one frozen dataset version, the frame hashes they use, and the report document.

The version folder (``labels/``, ``masks/``, ``objects.json``, ``split.json``, ``manifest.json``) is only read. Each check
declares the inputs it needs (``labels``, ``masks``, ``split``, ``tracks``, ``frames``); when one is missing the check is
``skipped`` with a sentence that says what is missing, so a later label type adds inputs and checks without touching the
others. Every sentence a user reads (titles, findings, next steps, the headline) is written here: the API and the UI only
lay it out.

The split under measurement is ``version_build.split_frames``: kept frames of one video, shuffled per frame. For a tracked
video that puts almost every validation frame next to a training frame of the same objects, so the first three checks
measure exactly that (``split-neighbours``, ``split-tracks``, ``near-duplicates-across``).

Pure functions on numpy and Pillow only: no OpenCV import, so the API can import the document model. The worker decodes the
video, calls ``frame_hashes`` on each kept grayscale frame and hands the hashes to ``analyse_version``.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

SCHEMA = "dataset-health"
DOCUMENT_VERSION = 1

# --- Thresholds. Each one has its reason next to it. -------------------------------------------------------------------
# Frames this close in time are the same moment to the eye: a validation frame this near a training frame of the same
# video is answered from memory. 3 frames is 0.1 s at 30 fps.
NEIGHBOUR_GAP = 3
# At or above this share of validation frames next to a training frame, the validation scores are not independent evidence.
NEIGHBOUR_WARN_SHARE = 0.20
# 64-bit perceptual hashes: pictures of one scene that differ by compression or a small shift stay within this many bits,
# different scenes sit around 32.
HASH_DISTANCE = 6
NEAR_COPY_WARN_SHARE = 0.10
# A box shorter than this on its short side gives a detector next to nothing to learn from.
TINY_BOX_PX = 8
# ``mask_to_polygon`` drops parts under 16 px, so a mask this small yields no polygon.
TINY_MASK_PX = 16
# A box may overshoot the frame by this share of its size before it counts as outside (rounding in the labels).
BOX_OVERSHOOT = 0.01
# A class with fewer validation than this share of its training boxes is not measured fairly.
CLASS_VAL_MIN_SHARE = 0.05
# Above this many kept frames the hash checks are skipped (200 million comparisons at the cap, 10 to 20 s).
MAX_HASH_FRAMES = 20_000

# --- Limits of the document ---------------------------------------------------------------------------------------------
HEALTH_DOCUMENT_MAX_BYTES = 2 * 1024 * 1024
MAX_FLAGGED = 500
MAX_GROUPS = 500
MAX_GROUP_FRAMES = 200
MAX_STRING = 300
MAX_CLASS_NAME = 100
MAX_BINS = 100
MAX_NUMBER = 10_000_000
_TIMELINE_BINS = 60
_OBJECT_BINS = 21  # 0 to 19 boxes, then "20 or more"
_BOX_AREA_EDGES = [float(f"{e:.6g}") for e in np.logspace(-4, 0, 13)]  # share of the frame, 0.01% to 100%
_MASK_READ_THREADS = 8
# One mask is decoded to a byte per pixel (plus a grayscale copy). The header's size is compared to this before any decode,
# and the threads are scaled so that all masks in flight together stay inside the budget.
MAX_MASK_PIXELS = 64_000_000
_MASK_PIXEL_BUDGET = 256_000_000
# The version's JSON and label files are small; a bigger one is treated as unreadable instead of being read whole.
MAX_FILE_BYTES = 16 * 1024 * 1024
# Pairs of near-identical hashes the grouping examines before it stops and says the count is a lower bound.
MAX_GROUP_EDGES = 5_000_000
_TILE_COLUMNS = 2048
# Masks are 1-bit, grayscale or palette PNGs; anything else (RGB, CMYK, 16-bit) is not a mask this check decodes.
_MASK_MODES = ("1", "L", "P")

_LABEL_FILE = re.compile(r"^(\d{6})\.txt$")
_MASK_FILE = re.compile(r"^(\d{6})_obj(\d+)\.png$")
_HASH_TEXT = r"^[0-9a-f]{16}$"

INPUT_NAMES = ("labels", "masks", "split", "tracks", "frames")
_MISSING_WORDS = {
    "labels": "this version has no label files",
    "masks": "this version has no masks",
    "split": "this version has no train and validation split",
    "tracks": "this version has no object ids",
    "frames": "the video frames were not read",
}

Status = Literal["warning", "note", "passed", "skipped"]
SplitName = Literal["train", "val", "both"]


# --- Frame hashes --------------------------------------------------------------------------------------------------------

def _dct_matrix(n: int) -> np.ndarray:
    """The orthonormal DCT-II matrix of size n (built with numpy, no SciPy)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    matrix = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    matrix[0, :] /= np.sqrt(2.0)
    return matrix


_DCT32 = _dct_matrix(32)
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.ravel().tolist():
        value = (value << 1) | int(bool(bit))
    return value


def frame_hashes(gray: np.ndarray) -> tuple[int, int]:
    """``(phash, dhash)``, 64 bits each, of one grayscale picture (a 2-D array, any size, any numeric type).

    pHash: the top-left 8x8 of the 32x32 DCT-II of the picture shrunk with a box filter, one bit per coefficient above the
    median of the 63 AC coefficients. dHash: one bit per horizontal gradient of the picture shrunk to 9x8.
    """
    array = np.asarray(gray)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("frame_hashes needs a non-empty 2-D grayscale picture")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    picture = Image.fromarray(array)
    small = np.asarray(picture.resize((32, 32), Image.BOX), dtype=np.float64)
    coefficients = (_DCT32 @ small @ _DCT32.T)[:8, :8]
    median = float(np.median(coefficients.ravel()[1:]))
    phash = _bits_to_int(coefficients > median)
    row = np.asarray(picture.resize((9, 8), Image.BOX), dtype=np.float64)
    dhash = _bits_to_int(row[:, 1:] > row[:, :-1])
    return phash, dhash


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _distances(block: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Hamming distances (uint8) between each hash of ``block`` and each of ``columns``."""
    xor = block[:, None] ^ columns[None, :]
    return _POPCOUNT[xor.view(np.uint8).reshape(xor.shape + (8,))].sum(axis=-1, dtype=np.uint8)


def near_duplicate_pairs(
    hashes: np.ndarray, distance: int = HASH_DISTANCE, others: np.ndarray | None = None, chunk: int = 512
) -> list[tuple[int, int]]:
    """Index pairs whose 64-bit hashes differ in at most ``distance`` bits, as a list.

    One array: every pair ``(i, j)`` with ``i < j``. Two arrays: every ``(i, j)`` with ``i`` from the first and ``j`` from
    ``others``. The list holds every pair, so it is for small inputs and for tests; the checks use ``near_duplicate_groups``
    and ``nearest_matches``, which never build it. Compared in tiles with a 256-entry popcount table, so nothing depends on
    ``np.bitwise_count``.
    """
    left = np.ascontiguousarray(hashes, dtype=np.uint64)
    right = left if others is None else np.ascontiguousarray(others, dtype=np.uint64)
    pairs: list[tuple[int, int]] = []
    for start in range(0, len(left), chunk):
        block = left[start:start + chunk]
        for col in range(0, len(right), _TILE_COLUMNS):
            rows, cols = np.nonzero(_distances(block, right[col:col + _TILE_COLUMNS]) <= distance)
            for r, c in zip(rows.tolist(), cols.tolist()):
                i, j = start + r, col + c
                if others is None and j <= i:
                    continue
                pairs.append((i, j))
    return pairs


def near_duplicate_groups(
    hashes: np.ndarray, distance: int = HASH_DISTANCE, max_edges: int = MAX_GROUP_EDGES, chunk: int = 512
) -> tuple[list[list[int]], bool]:
    """Groups of two or more hashes joined by near-duplicate pairs, and whether the search finished.

    Identical hashes are merged first, so a static video costs one hash. The pair list is never built: each tile of the
    comparison is folded straight into a union-find. After ``max_edges`` pairs the search stops and returns the groups found
    so far with ``False`` (their sizes are then lower bounds). Each group is sorted; the largest come first.
    """
    values = np.ascontiguousarray(hashes, dtype=np.uint64)
    unique, inverse = np.unique(values, return_inverse=True)
    parent = list(range(len(unique)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = 0
    complete = True
    for start in range(0, len(unique), chunk):
        block = unique[start:start + chunk]
        for col in range(start, len(unique), _TILE_COLUMNS):
            rows, cols = np.nonzero(_distances(block, unique[col:col + _TILE_COLUMNS]) <= distance)
            keep = (cols + col) > (rows + start)
            rows, cols = rows[keep] + start, cols[keep] + col
            edges += len(rows)
            if edges > max_edges:
                complete = False
                break
            for a, b in zip(rows.tolist(), cols.tolist()):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        if not complete:
            break
    members: dict[int, list[int]] = {}
    for i, root in enumerate(inverse.reshape(-1).tolist()):
        members.setdefault(find(root), []).append(i)
    groups = [sorted(g) for g in members.values() if len(g) > 1]
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups, complete


def nearest_matches(
    queries: np.ndarray, references: np.ndarray, distance: int = HASH_DISTANCE,
    query_ids: np.ndarray | None = None, reference_ids: np.ndarray | None = None, chunk: int = 512,
) -> dict[int, tuple[int, int]]:
    """For each query within ``distance`` bits of a reference: ``{query index: (reference index, bits)}``, the nearest one.

    Ties go to the lowest reference index. When both id arrays are given, a reference with the same id as the query is
    ignored (the same frame in both splits). Keeps one best match per query, so memory does not grow with the matches.
    """
    left = np.ascontiguousarray(queries, dtype=np.uint64)
    right = np.ascontiguousarray(references, dtype=np.uint64)
    found: dict[int, tuple[int, int]] = {}
    if not len(left) or not len(right):
        return found
    for start in range(0, len(left), chunk):
        block = left[start:start + chunk]
        best = np.full(len(block), 255, dtype=np.int32)
        best_at = np.zeros(len(block), dtype=np.int64)
        for col in range(0, len(right), _TILE_COLUMNS):
            dist = _distances(block, right[col:col + _TILE_COLUMNS]).astype(np.int32)
            if query_ids is not None and reference_ids is not None:
                dist[query_ids[start:start + chunk][:, None] == reference_ids[col:col + _TILE_COLUMNS][None, :]] = 255
            at = dist.argmin(axis=1)
            low = dist[np.arange(len(block)), at]
            better = low < best
            best[better], best_at[better] = low[better], at[better] + col
        for r in np.nonzero(best <= distance)[0].tolist():
            found[start + r] = (int(best_at[r]), int(best[r]))
    return found


# --- Reading a version ---------------------------------------------------------------------------------------------------

def _read_text(path: Path) -> str | None:
    """The whole text of a small file, or None when it is missing, unreadable or over ``MAX_FILE_BYTES``."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def _read_json(path: Path) -> Any:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        return None


def _frame_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    return sorted({int(f) for f in value if isinstance(f, int) and not isinstance(f, bool) and 0 <= f <= MAX_NUMBER})


@dataclass
class _Flag:
    reason: str
    warning: bool
    detail: str


@dataclass
class _Result:
    status: Status
    reason: str
    next_step: str = ""
    count: int = 0
    total: int = 0


@dataclass
class _Ctx:
    width: int = 0
    height: int = 0
    train: list[int] = field(default_factory=list)
    val: list[int] = field(default_factory=list)
    label_frames: list[int] = field(default_factory=list)
    rows: dict[int, list[tuple[int, float, float, float, float]]] = field(default_factory=dict)
    bad_rows: dict[int, int] = field(default_factory=dict)
    class_names: dict[int, str] = field(default_factory=dict)
    mask_files: dict[int, dict[int, Path]] = field(default_factory=dict)
    objects: list[dict] = field(default_factory=list)
    hashes: dict[int, tuple[int, int]] = field(default_factory=dict)
    frames_reason: str = ""
    flags: dict[int, list[_Flag]] = field(default_factory=dict)
    # filled by checks for the document
    leakage: dict[str, int] = field(default_factory=dict)
    duplicates: dict[str, Any] = field(default_factory=lambda: {"groups": [], "distinctTrain": 0, "distinctVal": 0})
    classes: list[dict] = field(default_factory=list)
    mask_issues: dict[str, int] = field(default_factory=dict)

    def flag(self, frame: int, reason: str, warning: bool, detail: str) -> None:
        self.flags.setdefault(frame, []).append(_Flag(reason, warning, detail))

    @property
    def split_frames(self) -> list[int]:
        return sorted(set(self.train) | set(self.val))

    @property
    def kept(self) -> list[int]:
        return self.split_frames or self.label_frames


def _parse_row(line: str) -> tuple[int, float, float, float, float] | None:
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(parts[0])
        values = tuple(float(p) for p in parts[1:5])
    except ValueError:
        return None
    if not 0 <= cls <= MAX_NUMBER or not all(math.isfinite(v) for v in values):
        return None
    return cls, values[0], values[1], values[2], values[3]


def _load(version_dir: Path, hashes: dict[int, tuple[int, int]] | None, frames_reason: str | None) -> tuple[_Ctx, dict[str, bool]]:
    ctx = _Ctx()
    manifest = _read_json(version_dir / "manifest.json")
    manifest = manifest if isinstance(manifest, dict) else {}
    frame = manifest.get("frame") if isinstance(manifest.get("frame"), dict) else {}
    ctx.width = _bounded(frame.get("width"))
    ctx.height = _bounded(frame.get("height"))
    classes = manifest.get("classes") if isinstance(manifest.get("classes"), dict) else {}
    for key, name in classes.items():
        if str(key).isdigit():
            ctx.class_names[int(key)] = str(name)[:MAX_CLASS_NAME]

    split = _read_json(version_dir / "split.json")
    has_split = isinstance(split, dict) and ("train" in split or "val" in split)
    if has_split:
        ctx.train = _frame_list(split.get("train"))
        ctx.val = _frame_list(split.get("val"))
    objects = _read_json(version_dir / "objects.json")
    ctx.objects = [o for o in objects if isinstance(o, dict)] if isinstance(objects, list) else []
    for obj in ctx.objects:
        if isinstance(obj.get("class_id"), int) and obj.get("class_name") and obj["class_id"] not in ctx.class_names:
            ctx.class_names[obj["class_id"]] = str(obj["class_name"])[:MAX_CLASS_NAME]

    labels_dir = version_dir / "labels"
    if labels_dir.is_dir():
        for path in sorted(labels_dir.iterdir()):
            m = _LABEL_FILE.match(path.name)
            if not m:
                continue
            number = int(m.group(1))
            ctx.label_frames.append(number)
            rows: list[tuple[int, float, float, float, float]] = []
            bad = 0
            text = _read_text(path)
            if text is None:
                text, bad = "", 1
            for line in text.splitlines():
                if not line.strip():
                    continue
                row = _parse_row(line)
                if row is None:
                    bad += 1
                else:
                    rows.append(row)
            ctx.rows[number] = rows
            if bad:
                ctx.bad_rows[number] = bad
    masks_dir = version_dir / "masks"
    if masks_dir.is_dir():
        for path in sorted(masks_dir.iterdir()):
            m = _MASK_FILE.match(path.name)
            if m:
                ctx.mask_files.setdefault(int(m.group(1)), {})[int(m.group(2))] = path

    track_ids = bool(ctx.mask_files) or any(isinstance(o.get("object_id"), int) for o in ctx.objects)
    if hashes is not None and frames_reason is None:
        ctx.hashes = {int(f): (int(p), int(d)) for f, (p, d) in hashes.items()}
    elif frames_reason:
        ctx.frames_reason = frames_reason[:MAX_STRING - 20]
    inputs = {
        "labels": bool(ctx.label_frames),
        "masks": bool(ctx.mask_files),
        "split": has_split,
        "tracks": track_ids,
        "frames": bool(ctx.hashes),
    }
    return ctx, inputs


def _bounded(value: Any) -> int:
    return int(value) if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_NUMBER else 0


# --- Text helpers --------------------------------------------------------------------------------------------------------

def _num(n: int) -> str:
    return f"{n:,}"


def _count(n: int, singular: str, plural: str | None = None) -> str:
    return f"{_num(n)} {singular if n == 1 else (plural or singular + 's')}"


def _list_names(names: list[str], limit: int = 3) -> str:
    shown = names[:limit]
    text = ", ".join(shown)
    return text + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _class_name(ctx: _Ctx, class_id: int) -> str:
    return ctx.class_names.get(class_id) or f"class {class_id}"


# --- The checks ----------------------------------------------------------------------------------------------------------

def _no_val(ctx: _Ctx) -> _Result | None:
    if not ctx.val or not ctx.train:
        return _Result("skipped", "This version has no validation frames." if not ctx.val else "This version has no training frames.")
    return None


def _check_split_neighbours(ctx: _Ctx) -> _Result:
    empty = _no_val(ctx)
    if empty:
        return empty
    train = np.asarray(ctx.train)
    val = np.asarray(ctx.val)
    at = np.searchsorted(train, val)
    before = train[np.clip(at - 1, 0, len(train) - 1)]
    after = train[np.clip(at, 0, len(train) - 1)]
    near = (np.abs(val - before) <= NEIGHBOUR_GAP) | (np.abs(val - after) <= NEIGHBOUR_GAP)
    count, total = int(near.sum()), len(val)
    ctx.leakage["valWithTrainNeighbour"] = count
    sentence = f"{_num(count)} of {_num(total)} validation frames have a training frame within {NEIGHBOUR_GAP} frames."
    if count >= NEIGHBOUR_WARN_SHARE * total:
        return _Result(
            "warning", sentence,
            "Treat validation scores from this version as optimistic. To measure honestly, validate on a different video.",
            count, total,
        )
    return _Result("passed", sentence, "", count, total)


def _object_frames(ctx: _Ctx) -> dict[int, set[int]]:
    """Object id -> the split frames it appears in: from the mask file names, else from ``objects.json`` start frames."""
    ordered = ctx.split_frames
    wanted = set(ordered)
    found: dict[int, set[int]] = {}
    if ctx.mask_files:
        for frame, objects in ctx.mask_files.items():
            if frame in wanted:
                for object_id in objects:
                    found.setdefault(object_id, set()).add(frame)
        return found
    for obj in ctx.objects:
        object_id = obj.get("object_id")
        if not isinstance(object_id, int) or isinstance(object_id, bool):
            continue
        start = obj.get("start_frame") if isinstance(obj.get("start_frame"), int) else 0
        end = obj.get("end_frame") if isinstance(obj.get("end_frame"), int) and not isinstance(obj.get("end_frame"), bool) else None
        lo = bisect.bisect_left(ordered, start)
        hi = len(ordered) if end is None else bisect.bisect_right(ordered, end)
        frames = set(ordered[lo:hi])
        if frames:
            found[object_id] = frames
    return found


def _check_split_tracks(ctx: _Ctx) -> _Result:
    empty = _no_val(ctx)
    if empty:
        return empty
    train, val = set(ctx.train), set(ctx.val)
    tracks = _object_frames(ctx)
    total = len(tracks)
    both = sum(1 for frames in tracks.values() if frames & train and frames & val)
    ctx.leakage["tracks"] = total
    ctx.leakage["tracksInBothSplits"] = both
    if total == 0:
        return _Result("skipped", "No object appears in the frames of this version.")
    approximate = "" if ctx.mask_files else " (from the objects list, which gives where each object starts and, when known, ends)"
    if both:
        verb = "has" if both == 1 else "have"
        who = ("The only object" if total == 1 else f"All {_num(total)} objects") if both == total else f"{_num(both)} of {_num(total)} objects"
        return _Result(
            "warning", f"{who} {verb} frames in training and in validation{approximate}.",
            "Validate on a different video, or split by object or by time so that no object is in both.",
            both, total,
        )
    return _Result("passed", f"No object has frames in both splits{approximate}.", "", both, total)


def _ordered_hashes(ctx: _Ctx, frames: list[int]) -> tuple[list[int], np.ndarray]:
    used = [f for f in frames if f in ctx.hashes]
    return used, np.array([ctx.hashes[f][0] for f in used], dtype=np.uint64)


def _too_many_frames(ctx: _Ctx) -> _Result | None:
    if len(ctx.kept) > MAX_HASH_FRAMES:
        return _Result("skipped", "This version has more frames than the check compares.")
    return None


def _check_near_across(ctx: _Ctx) -> _Result:
    empty = _no_val(ctx) or _too_many_frames(ctx)
    if empty:
        return empty
    train_frames, train_hashes = _ordered_hashes(ctx, ctx.train)
    val_frames, val_hashes = _ordered_hashes(ctx, ctx.val)
    if not train_frames or not val_frames:
        return _Result("skipped", "No validation or training frame could be read from the video.")
    matches = nearest_matches(
        val_hashes, train_hashes, HASH_DISTANCE, np.asarray(val_frames), np.asarray(train_frames)
    )
    nearest = {val_frames[i]: (train_frames[j], d) for i, (j, d) in matches.items()}
    count, total = len(nearest), len(val_frames)
    ctx.leakage["valNearTrain"] = count
    warn = count >= NEAR_COPY_WARN_SHARE * total
    for vf, (tf, d) in sorted(nearest.items()):
        ctx.flag(vf, "Near copy", warn, f"Like training frame {tf:06d} ({_count(d, 'bit')})")
    sentence = f"{_num(count)} of {_num(total)} validation frames are within {HASH_DISTANCE} bits of a training frame."
    if warn:
        return _Result(
            "warning", sentence,
            "These frames test memory, not new footage. Validate on a different video, or drop the near copies from validation.",
            count, total,
        )
    return _Result("passed", sentence, "", count, total)


def _check_near_within(ctx: _Ctx) -> _Result:
    skipped = _too_many_frames(ctx)
    if skipped:
        return skipped
    groups_out: list[dict] = []
    distinct = {"train": 0, "val": 0}
    total_groups = 0
    complete = True
    covered = 0
    sides = (("train", ctx.train), ("val", ctx.val)) if ctx.train or ctx.val else (("train", ctx.label_frames),)
    for name, frames in sides:
        used, hashes = _ordered_hashes(ctx, frames)
        groups, done = near_duplicate_groups(hashes, HASH_DISTANCE) if len(used) > 1 else ([], True)
        complete = complete and done
        distinct[name] = len(used) - sum(len(g) - 1 for g in groups)
        total_groups += len(groups)
        covered += sum(len(g) for g in groups)
        for g in groups:
            groups_out.append({"frames": [used[i] for i in g[:MAX_GROUP_FRAMES]], "side": name})
    groups_out.sort(key=lambda g: (-len(g["frames"]), g["frames"][0]))
    train_set, val_set = set(ctx.train), set(ctx.val)
    ctx.duplicates = {
        "groups": [
            {"frames": g["frames"], "train": sum(f in train_set for f in g["frames"]), "val": sum(f in val_set for f in g["frames"])}
            for g in groups_out
        ],
        "distinctTrain": distinct["train"],
        "distinctVal": distinct["val"],
    }
    seen = len([f for f in ctx.kept if f in ctx.hashes])
    if total_groups == 0:
        return _Result("passed", "No frames within a split are near-identical.", "", 0, seen)
    views = distinct["train"] + distinct["val"]
    at_least = "" if complete else "at least "
    return _Result(
        "note",
        f"{_num(covered)} frames form {at_least}{_count(total_groups, 'group')} of near-identical frames: about {_count(views, 'distinct view')}"
        + ("." if complete else " or fewer (the search stopped early because so many frames are alike)."),
        "A small number of distinct views means more frames did not add more information.",
        total_groups, seen,
    )


def _check_class_balance(ctx: _Ctx) -> _Result:
    train, val = set(ctx.train), set(ctx.val)
    stats: dict[int, dict[str, int]] = {}
    for frame, rows in ctx.rows.items():
        if frame not in train and frame not in val:
            continue
        seen: set[int] = set()
        for cls, *_ in rows:
            entry = stats.setdefault(cls, {"trainInstances": 0, "valInstances": 0, "trainFrames": 0, "valFrames": 0})
            if frame in train:
                entry["trainInstances"] += 1
            if frame in val:
                entry["valInstances"] += 1
            seen.add(cls)
        for cls in seen:
            if frame in train:
                stats[cls]["trainFrames"] += 1
            if frame in val:
                stats[cls]["valFrames"] += 1
    ctx.classes = [{"id": cls, "name": _class_name(ctx, cls), **stats[cls]} for cls in sorted(stats)]
    if not stats:
        return _Result("skipped", "There are no boxes to count.")
    thin = [
        _class_name(ctx, cls) for cls in sorted(stats)
        if stats[cls]["valInstances"] == 0 or stats[cls]["valInstances"] < CLASS_VAL_MIN_SHARE * stats[cls]["trainInstances"]
    ]
    if thin:
        return _Result(
            "warning",
            f"{_list_names(thin)} {'has' if len(thin) == 1 else 'have'} no or very few validation boxes.",
            "Scores for these classes are unreliable. Add footage with them, or validate on a video that has them.",
            len(thin), len(stats),
        )
    return _Result("passed", "Every class has validation boxes.", "", 0, len(stats))


def _check_box_sanity(ctx: _Ctx) -> _Result:
    bad_rows = sum(ctx.bad_rows.values())
    degenerate = outside = 0
    for frame, rows in ctx.rows.items():
        d = o = 0
        for _, cx, cy, w, h in rows:
            if w <= 0 or h <= 0:
                d += 1
            elif (cx - w / 2 < -BOX_OVERSHOOT or cx + w / 2 > 1 + BOX_OVERSHOOT
                  or cy - h / 2 < -BOX_OVERSHOOT or cy + h / 2 > 1 + BOX_OVERSHOOT):
                o += 1
        degenerate += d
        outside += o
        parts = []
        if d:
            parts.append(f"{_count(d, 'box', 'boxes')} with no size")
        if o:
            parts.append(f"{_count(o, 'box', 'boxes')} outside the frame")
        if ctx.bad_rows.get(frame):
            parts.append(f"{_count(ctx.bad_rows[frame], 'row')} that cannot be read")
        if parts:
            ctx.flag(frame, "Box problem", True, "; ".join(parts))
    for frame, n in ctx.bad_rows.items():
        if frame not in ctx.rows or not ctx.rows[frame]:
            ctx.flag(frame, "Box problem", True, f"{_count(n, 'row')} that cannot be read")
    total = degenerate + outside + bad_rows
    if total == 0:
        return _Result("passed", "Every box is inside the frame and has a size.")
    parts = []
    if degenerate:
        parts.append(f"{_count(degenerate, 'box', 'boxes')} with no size")
    if outside:
        parts.append(f"{_count(outside, 'box', 'boxes')} outside the frame")
    if bad_rows:
        parts.append(f"{_count(bad_rows, 'label row')} that cannot be read")
    return _Result("warning", f"{', '.join(parts).capitalize()}.", "Fix these boxes in Review and publish a new version.", total)


def _check_tiny_boxes(ctx: _Ctx) -> _Result:
    if not (ctx.width and ctx.height):
        return _Result("skipped", "The frame size is not recorded in this version.")
    boxes = frames = 0
    for frame, rows in ctx.rows.items():
        n = sum(1 for _, _, _, w, h in rows if w > 0 and h > 0 and min(w * ctx.width, h * ctx.height) < TINY_BOX_PX)
        if n:
            boxes += n
            frames += 1
            ctx.flag(frame, "Tiny box", False, f"{_count(n, 'box', 'boxes')} under {TINY_BOX_PX} px")
    if not boxes:
        return _Result("passed", f"No box is under {TINY_BOX_PX} px on its short side.")
    return _Result(
        "note", f"{_count(boxes, 'box', 'boxes')} in {_count(frames, 'frame')} {'is' if boxes == 1 else 'are'} under {TINY_BOX_PX} px on their short side.",
        "Boxes this small are hard to learn. Check them in Review.", boxes, sum(len(r) for r in ctx.rows.values()),
    )


def _check_empty_frames(ctx: _Ctx) -> _Result:
    empty = [f for f in ctx.kept if f in ctx.rows and not ctx.rows[f]]
    for frame in empty:
        ctx.flag(frame, "No boxes", False, "No boxes in this frame")
    if not empty:
        return _Result("passed", "Every frame has at least one box.")
    return _Result(
        "note", f"{_count(len(empty), 'frame')} {'has' if len(empty) == 1 else 'have'} no boxes.",
        "Frames without boxes are used as background. That is fine when the objects are really absent.",
        len(empty), len(ctx.kept),
    )


def _mask_state(path: Path, size: tuple[int, int]) -> str:
    """``empty``, ``tiny``, ``ok`` or ``unusable`` (unreadable, over the pixel cap or not the frame's size).

    The size comes from the file header and is compared before any pixel is decoded.
    """
    try:
        with Image.open(path, formats=["PNG"]) as image:
            width, height = image.size
            if image.mode not in _MASK_MODES or width * height > MAX_MASK_PIXELS or (size[0] and size[1] and (width, height) != size):
                return "unusable"
            pixels = int(np.count_nonzero(np.asarray(image.convert("L"))))
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return "unusable"
    if pixels == 0:
        return "empty"
    return "tiny" if pixels < TINY_MASK_PX else "ok"


def _frame_size_from(path: Path) -> tuple[int, int]:
    """The header size of one mask, or (0, 0) when it cannot be read or is over the pixel cap."""
    try:
        with Image.open(path, formats=["PNG"]) as first:
            width, height = first.size
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return 0, 0
    return (width, height) if width * height <= MAX_MASK_PIXELS else (0, 0)


def _check_masks(ctx: _Ctx) -> _Result:
    wanted = set(ctx.kept)
    items = [(frame, obj, path) for frame, objs in sorted(ctx.mask_files.items()) if frame in wanted for obj, path in sorted(objs.items())]
    size = (ctx.width, ctx.height)
    if not (size[0] and size[1]) and items:
        size = _frame_size_from(items[0][2])
    pixels = size[0] * size[1] if size[0] and size[1] else MAX_MASK_PIXELS
    threads = max(1, min(_MASK_READ_THREADS, _MASK_PIXEL_BUDGET // max(1, pixels)))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        states = list(pool.map(lambda item: _mask_state(item[2], size), items))
    counts = {"empty": 0, "tiny": 0, "unusable": 0}
    for (frame, obj, _), state in zip(items, states):
        if state == "empty":
            ctx.flag(frame, "Empty mask", True, f"Object {obj} has an empty mask")
        elif state == "tiny":
            ctx.flag(frame, "Tiny mask", False, f"Object {obj} has a mask under {TINY_MASK_PX} px")
        elif state == "unusable":
            ctx.flag(frame, "Unusable mask", True, f"Object {obj} has a mask that cannot be read or has the wrong size")
        if state in counts:
            counts[state] += 1
    mismatched = 0
    for frame in sorted(wanted & set(ctx.rows)):
        boxes, masks = len(ctx.rows[frame]), len(ctx.mask_files.get(frame, {}))
        if boxes != masks:
            mismatched += 1
            ctx.flag(frame, "Mask mismatch", True, f"{_count(boxes, 'box', 'boxes')}, {_count(masks, 'mask')}")
    ctx.mask_issues = {**counts, "mismatched": mismatched}
    bad = counts["empty"] + counts["unusable"] + mismatched
    total = bad + counts["tiny"]
    if total == 0:
        return _Result("passed", "Every box has a mask with pixels set.", "", 0, len(items))
    parts = []
    if counts["empty"]:
        parts.append(f"{_count(counts['empty'], 'mask')} {'is' if counts['empty'] == 1 else 'are'} empty")
    if counts["unusable"]:
        parts.append(f"{_count(counts['unusable'], 'mask')} could not be read or {'has' if counts['unusable'] == 1 else 'have'} the wrong size")
    if counts["tiny"]:
        parts.append(f"{_num(counts['tiny'])} {'is' if counts['tiny'] == 1 else 'are'} under {TINY_MASK_PX} px")
    if mismatched:
        parts.append(f"{_count(mismatched, 'frame')} {'has' if mismatched == 1 else 'have'} a different number of boxes and masks")
    sentence = "; ".join(parts) + "."
    return _Result(
        "warning" if bad else "note", sentence[0].upper() + sentence[1:],
        "Masks under 16 px give no outline for segmentation training. Fix or remove them in Review." if bad else
        "Masks this small give no outline for segmentation training.",
        total, len(items),
    )


@dataclass(frozen=True)
class HealthCheck:
    id: str
    title: str
    needs: tuple[str, ...]
    run: Callable[[_Ctx], _Result]


CHECKS: tuple[HealthCheck, ...] = (
    HealthCheck("split-neighbours", "Validation next to training", ("split",), _check_split_neighbours),
    HealthCheck("split-tracks", "Tracks in both splits", ("split", "tracks"), _check_split_tracks),
    HealthCheck("near-duplicates-across", "Near copies across splits", ("split", "frames"), _check_near_across),
    HealthCheck("near-duplicates-within", "Near copies within a split", ("frames",), _check_near_within),
    HealthCheck("class-balance", "Class balance", ("labels", "split"), _check_class_balance),
    HealthCheck("box-sanity", "Box sanity", ("labels",), _check_box_sanity),
    HealthCheck("tiny-boxes", "Tiny boxes", ("labels",), _check_tiny_boxes),
    HealthCheck("empty-frames", "Frames without boxes", ("labels",), _check_empty_frames),
    HealthCheck("masks", "Masks", ("masks", "labels"), _check_masks),
)


def _missing_sentence(check: HealthCheck, inputs: dict[str, bool], frames_reason: str) -> str:
    missing = [n for n in check.needs if not inputs.get(n)]
    parts = []
    for name in missing:
        parts.append(frames_reason.rstrip(".") if name == "frames" and frames_reason else _MISSING_WORDS[name])
    return "Skipped: " + "; ".join(parts) + "."


def available_inputs(version_dir: Path | str, frames_available: bool = False) -> dict[str, bool]:
    """What a version folder has: ``labels``, ``masks``, ``split``, ``tracks`` and ``frames`` (whether the video was read)."""
    _, inputs = _load(Path(version_dir), None, None)
    inputs["frames"] = bool(frames_available)
    return inputs


# --- The analysis --------------------------------------------------------------------------------------------------------

def _histograms(ctx: _Ctx) -> dict[str, dict[str, list]]:
    train, val = set(ctx.train), set(ctx.val)

    def split_values(values: dict[int, list[float]], edges: list[float]) -> dict[str, list]:
        out = {"edges": edges, "train": [0] * (len(edges) - 1), "val": [0] * (len(edges) - 1)}
        for frame, items in values.items():
            for side, members in (("train", train), ("val", val)):
                if frame in members and items:
                    counts, _ = np.histogram(np.clip(items, edges[0], np.nextafter(edges[-1], 0)), bins=edges)
                    out[side] = [a + int(b) for a, b in zip(out[side], counts)]
        return out

    areas = {f: [w * h for _, _, _, w, h in rows if w > 0 and h > 0] for f, rows in ctx.rows.items()}
    per_frame = {f: [float(len(rows))] for f, rows in ctx.rows.items()}
    frames = ctx.split_frames
    if frames:
        low, high = frames[0], frames[-1] + 1
        bins = max(1, min(_TIMELINE_BINS, high - low))
        edges = [float(e) for e in np.linspace(low, high, bins + 1).round(3)]
        timeline = {
            "edges": edges,
            "train": [int(c) for c in np.histogram(ctx.train, bins=edges)[0]] if ctx.train else [0] * bins,
            "val": [int(c) for c in np.histogram(ctx.val, bins=edges)[0]] if ctx.val else [0] * bins,
        }
    else:
        timeline = {"edges": [0.0, 1.0], "train": [0], "val": [0]}
    return {
        "boxArea": split_values(areas, list(_BOX_AREA_EDGES)),
        "objectsPerFrame": split_values(per_frame, [float(i) for i in range(_OBJECT_BINS + 1)]),
        "timeline": timeline,
    }


def _headline(ctx: _Ctx, results: dict[str, _Result]) -> dict[str, str] | None:
    flagged = [r for r in (results.get("split-neighbours"), results.get("split-tracks"), results.get("near-duplicates-across")) if r and r.status == "warning"]
    if not flagged:
        return None
    near, tracks, copies = results.get("split-neighbours"), results.get("split-tracks"), results.get("near-duplicates-across")
    parts = []
    if near and near.status in ("warning", "passed"):
        parts.append(f"{_num(near.count)} of {_num(near.total)} have a training frame within {NEIGHBOUR_GAP} frames")
    if tracks and tracks.total and tracks.status in ("warning", "passed"):
        every = "all" if tracks.count == tracks.total else _num(tracks.count) + " of"
        parts.append(f"{every} {_count(tracks.total, 'tracked object')} appear{'s' if tracks.total == 1 and tracks.count == 1 else ''} in both splits")
    if copies and copies.status in ("warning", "passed"):
        parts.append(f"{_num(copies.count)} look nearly identical to a training frame")
    intro = "Validation frames sit between training frames from the same video"
    closing = "Scores measured on this validation set will look better than the model does on new footage."

    def sentence(chosen: list[str]) -> str:
        if not chosen:
            return f"{intro}. {closing}"
        joined = ", ".join(chosen[:-1]) + (", and " if len(chosen) > 1 else "") + chosen[-1]
        return f"{intro}: {joined}. {closing}"

    # The measured clauses give way to the fixed sentence, never the other way round.
    while parts and len(sentence(parts)) > MAX_STRING:
        parts.pop()
    return {
        "title": "Validation frames are near copies of training frames",
        "text": sentence(parts),
        "nextStep": "Treat validation scores from this version as optimistic. To measure honestly, validate on a different video.",
    }


def analyse_version(
    version_dir: Path | str,
    hashes: dict[int, tuple[int, int]] | None = None,
    frames_skipped_reason: str | None = None,
) -> dict[str, Any]:
    """Run every check on a version folder and return the analysis (the document minus its identity fields).

    ``hashes`` maps a kept frame number to ``(phash, dhash)`` (``frame_hashes`` of its grayscale picture). Without it, or
    with ``frames_skipped_reason`` (a short sentence such as "the video could not be read"), the two hash checks are
    skipped and say why. The version is only read.
    """
    version_dir = Path(version_dir)
    ctx, inputs = _load(version_dir, hashes, frames_skipped_reason)
    results: dict[str, _Result] = {}
    checks_out: list[dict] = []
    for check in CHECKS:
        if all(inputs.get(n) for n in check.needs):
            result = check.run(ctx)
        else:
            result = _Result("skipped", _missing_sentence(check, inputs, ctx.frames_reason))
        results[check.id] = result
        checks_out.append({
            "id": check.id, "title": check.title, "needs": list(check.needs), "status": result.status,
            "reason": result.reason[:MAX_STRING], "nextStep": result.next_step[:MAX_STRING],
            "count": min(result.count, MAX_NUMBER), "total": min(result.total, MAX_NUMBER),
        })
    order = {"warning": 0, "note": 1, "passed": 2, "skipped": 3}
    checks_out.sort(key=lambda c: order[c["status"]])
    # split-neighbours is counted, not listed: it is nearly every validation frame.
    train, val = set(ctx.train), set(ctx.val)
    flagged_all = []
    for frame in sorted(ctx.flags):
        flags = ctx.flags[frame]
        side = "both" if frame in train and frame in val else "val" if frame in val else "train"
        reasons = list(dict.fromkeys(f.reason for f in flags))
        flagged_all.append({
            "warn": any(f.warning for f in flags), "frame": frame, "split": side, "reasons": reasons,
            "detail": "; ".join(dict.fromkeys(f.detail for f in flags))[:MAX_STRING],
        })
    flagged_all.sort(key=lambda f: (not f.pop("warn"), f["frame"]))
    flagged = flagged_all[:MAX_FLAGGED]

    split_frames = ctx.split_frames
    hash_frames = [f for f in split_frames or ctx.label_frames if f in ctx.hashes][:MAX_HASH_FRAMES]
    frame_hash_rows = [
        {"frame": f, "split": "both" if f in train and f in val else "val" if f in val else "train",
         "phash": f"{ctx.hashes[f][0]:016x}", "dhash": f"{ctx.hashes[f][1]:016x}"}
        for f in hash_frames
    ]
    track_count = len(_object_frames(ctx)) if inputs["tracks"] and split_frames else (len(ctx.objects) or 0)
    groups = ctx.duplicates["groups"]
    leakage = {
        "neighbourGap": NEIGHBOUR_GAP, "valWithTrainNeighbour": 0, "tracks": 0, "tracksInBothSplits": 0,
        "hashDistance": HASH_DISTANCE, "valNearTrain": 0,
    }
    leakage.update(ctx.leakage)
    instances = sum(len(r) for f, r in ctx.rows.items() if f in set(ctx.kept))
    return {
        "frame": {"width": ctx.width, "height": ctx.height},
        "inputs": inputs,
        "summary": {
            "frames": len(ctx.kept), "train": len(ctx.train), "val": len(ctx.val), "instances": min(instances, MAX_NUMBER),
            "objects": min(track_count, MAX_NUMBER), "classes": len(ctx.classes),
            "warnings": sum(1 for c in checks_out if c["status"] == "warning"),
            "notes": sum(1 for c in checks_out if c["status"] == "note"),
            "flaggedFrames": len(flagged_all),
        },
        "checks": checks_out,
        "classes": ctx.classes[:1000],
        "histograms": _histograms(ctx),
        "headline": _headline(ctx, results),
        "leakage": leakage,
        "duplicates": {**ctx.duplicates, "groups": groups[:MAX_GROUPS]},
        "flagged": flagged,
        "frameHashes": frame_hash_rows,
        "truncated": {
            "flagged": len(flagged_all) - len(flagged), "groups": max(0, len(groups) - MAX_GROUPS),
            "frameHashes": max(0, len([f for f in split_frames or ctx.label_frames if f in ctx.hashes]) - len(frame_hash_rows)),
        },
    }


# --- The document --------------------------------------------------------------------------------------------------------

Count = Annotated[int, Field(strict=True, ge=0, le=MAX_NUMBER)]
Text = Annotated[str, Field(max_length=MAX_STRING)]
HashText = Annotated[str, Field(pattern=_HASH_TEXT)]
Edge = Annotated[float, Field(ge=0, le=MAX_NUMBER, allow_inf_nan=False)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FrameSize(_Model):
    width: Count
    height: Count


class Inputs(_Model):
    labels: bool
    masks: bool
    split: bool
    tracks: bool
    frames: bool


class Summary(_Model):
    frames: Count
    train: Count
    val: Count
    instances: Count
    objects: Count
    classes: Count
    warnings: Count
    notes: Count
    flaggedFrames: Count


class CheckResult(_Model):
    id: Annotated[str, Field(max_length=60)]
    title: Text
    needs: Annotated[list[Literal["labels", "masks", "split", "tracks", "frames"]], Field(max_length=len(INPUT_NAMES))]
    status: Status
    reason: Text
    nextStep: Text
    count: Count
    total: Count


class ClassRow(_Model):
    id: Count
    name: Annotated[str, Field(max_length=MAX_CLASS_NAME)]
    trainInstances: Count
    valInstances: Count
    trainFrames: Count
    valFrames: Count


class Histogram(_Model):
    edges: Annotated[list[Edge], Field(min_length=2, max_length=MAX_BINS + 1)]
    train: Annotated[list[Count], Field(max_length=MAX_BINS)]
    val: Annotated[list[Count], Field(max_length=MAX_BINS)]


class Histograms(_Model):
    boxArea: Histogram
    objectsPerFrame: Histogram
    timeline: Histogram


class Headline(_Model):
    title: Text
    text: Text
    nextStep: Text


class Leakage(_Model):
    neighbourGap: Count
    valWithTrainNeighbour: Count
    tracks: Count
    tracksInBothSplits: Count
    hashDistance: Count
    valNearTrain: Count


class DuplicateGroup(_Model):
    frames: Annotated[list[Count], Field(max_length=MAX_GROUP_FRAMES)]
    train: Count
    val: Count


class Duplicates(_Model):
    groups: Annotated[list[DuplicateGroup], Field(max_length=MAX_GROUPS)]
    distinctTrain: Count
    distinctVal: Count


class FlaggedFrame(_Model):
    frame: Count
    split: SplitName
    reasons: Annotated[list[Text], Field(max_length=10)]
    detail: Text


class FrameHash(_Model):
    frame: Count
    split: SplitName
    phash: HashText
    dhash: HashText


class Truncated(_Model):
    flagged: Count
    groups: Count
    frameHashes: Count


class HealthDocument(_Model):
    schema_: Literal["dataset-health"] = Field(alias="schema")
    version: Literal[1]
    jobId: Annotated[str, Field(min_length=1, max_length=MAX_STRING)]
    versionId: Annotated[str, Field(min_length=1, max_length=MAX_STRING)]
    createdAt: Text
    coreVersion: Annotated[str, Field(max_length=40)]
    frame: FrameSize
    inputs: Inputs
    summary: Summary
    checks: Annotated[list[CheckResult], Field(max_length=len(CHECKS))]
    classes: Annotated[list[ClassRow], Field(max_length=1000)]
    histograms: Histograms
    headline: Headline | None
    leakage: Leakage
    duplicates: Duplicates
    flagged: Annotated[list[FlaggedFrame], Field(max_length=MAX_FLAGGED)]
    frameHashes: Annotated[list[FrameHash], Field(max_length=MAX_HASH_FRAMES)]
    truncated: Truncated

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def health_document_bytes(document: dict[str, Any]) -> bytes:
    """The compact JSON a document is stored as. Raises ValueError over ``HEALTH_DOCUMENT_MAX_BYTES``."""
    data = json.dumps(document, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(data) > HEALTH_DOCUMENT_MAX_BYTES:
        raise ValueError("The health document is too large")
    return data


def build_health_document(
    job_id: str, version_id: str, analysis: dict[str, Any], created_at: str | None = None
) -> dict[str, Any]:
    """The stored document (a JSON-ready dict, validated by ``HealthDocument``) for an ``analyse_version`` result.

    A document that would not fit in ``HEALTH_DOCUMENT_MAX_BYTES`` loses frame hashes, then duplicate groups, until it
    does; the dropped counts are in ``truncated``. Raises ValueError when the ids or the analysis are not valid.
    """
    from cvf_core.blob import keys
    from cvf_core.domain.licences import _core_version

    keys.version_prefix(job_id, version_id)
    document: dict[str, Any] = {
        "schema": SCHEMA, "version": DOCUMENT_VERSION, "jobId": job_id, "versionId": version_id,
        "createdAt": created_at or datetime.now(timezone.utc).isoformat(), "coreVersion": str(_core_version())[:40],
        **{k: v for k, v in analysis.items()},
    }
    document["truncated"] = dict(document["truncated"])
    while True:
        try:
            parsed = HealthDocument.model_validate(document)
        except ValidationError as exc:
            raise ValueError(_validation_summary(exc)) from None
        out = parsed.model_dump(by_alias=True, mode="json")
        try:
            health_document_bytes(out)
            return out
        except ValueError:
            if document["frameHashes"]:
                keep = len(document["frameHashes"]) // 2
                document["truncated"]["frameHashes"] += len(document["frameHashes"]) - keep
                document["frameHashes"] = document["frameHashes"][:keep]
            elif document["duplicates"]["groups"]:
                groups = document["duplicates"]["groups"]
                keep = len(groups) // 2
                document["truncated"]["groups"] += len(groups) - keep
                document["duplicates"] = {**document["duplicates"], "groups": groups[:keep]}
            else:
                raise


def _validation_summary(exc: ValidationError) -> str:
    """Where a document is wrong, never what it contained."""
    places = ", ".join(".".join(str(p) for p in e["loc"]) for e in exc.errors()[:5])
    return f"The health document is not valid ({places})"


def parse_health_document(data: bytes, job_id: str, version_id: str) -> HealthDocument:
    """The validated document in ``data`` for this job and version. Raises ValueError for anything else.

    Refuses more than ``HEALTH_DOCUMENT_MAX_BYTES``, text that is not JSON, a ``schema`` other than ``dataset-health``,
    any list, string or number over its cap, and a ``jobId`` or ``versionId`` that is not the one asked for. The error
    never repeats the document's content.
    """
    if not isinstance(data, (bytes, bytearray)) or len(data) > HEALTH_DOCUMENT_MAX_BYTES:
        raise ValueError("The health document is too large")
    try:
        raw = json.loads(bytes(data).decode("utf-8"), parse_constant=_refuse_constant)
    except (ValueError, RecursionError):
        raise ValueError("The health document is not valid JSON") from None
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError("The health document has the wrong schema")
    try:
        document = HealthDocument.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(_validation_summary(exc)) from None
    if document.jobId != job_id or document.versionId != version_id:
        raise ValueError("The health document belongs to another version")
    return document


def _refuse_constant(name: str) -> Any:
    raise ValueError(name)

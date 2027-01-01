"""The training contract (``training_contract.yaml``): families, parameters, presets, metrics,
charts, tiles and result document types, with their plain text.

Framework neutral: the training worker maps these values onto a framework in an adapter, the API
serves the contract whole (``TrainingContract.as_json``) and checks requests with
``resolve_parameters`` and ``validate_parameters``, and the web app renders from it. The file is
validated once; any mistake raises ``ValueError`` naming the entry.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from cvf_core.domain.licences import (
    HOSTED_USE,
    OBLIGATIONS,
    Licence,
    licence_json,
    parse_licence,
    parse_tier,
)

TRAINING_CONTRACT_PATH = Path(__file__).with_name("training_contract.yaml")
DEFAULT_FAMILY = "ultralytics.detect"

_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_RUNNER_ID = re.compile(r"^[a-z][a-z0-9-]*$")
# The kinds of model a family may train. Closed: a new one needs code, so it is a change here.
TASKS = ("detect", "segment", "obb", "classify", "pose")
WEIGHTS_SOURCES = ("framework", "catalog")
# The dataset layouts core can build. Kept here because dataset_views needs numpy, which the API does not
# install; a test checks it equals dataset_views.LAYOUTS.
KNOWN_LAYOUTS = ("yolo-boxes", "yolo-polygons", "yolo-obb", "coco-boxes", "coco-segmentation", "classification-folders")
_TYPES = ("int", "float", "choice", "autoFloat")
# The minutes a family may cap a run at: 10 to 2880 (two days).
_MAX_RUN_MINUTES = (10, 2880)
_AUTO = "auto"
_WHERE = "training_contract.yaml"


@dataclass(frozen=True)
class Task:
    id: str
    label: str
    help: str


@dataclass(frozen=True)
class Tile:
    """A score tile: a metric, with a label of its own when the metric's label would be unclear."""

    metric: str
    label: str | None = None


@dataclass(frozen=True)
class Artifact:
    """How a family's trained weights are stored: the file name inside a model package, a format id and its plain label."""

    weights_file: str = "best.pt"
    format: str = "ultralytics-pt"
    format_label: str = "PyTorch weights (Ultralytics)"


# What a family can be exported to, and the code path that does it. Closed: a new format or exporter needs code
# in the training worker's export runner, so it is a change here too.
EXPORT_FORMATS = ("onnx",)
EXPORTERS = ("ultralytics",)
_EXTENSION = re.compile(r"\.[a-z0-9]{1,10}")


@dataclass(frozen=True)
class ExportFormat:
    """One format a family can be exported to: its id, plain label, file extension, exporter id and help line."""

    format: str
    label: str
    extension: str
    exporter: str
    help: str


# Who predicts for an evaluation: a closed list of predictor ids, each a runner the training worker registers. A new
# predictor needs code (a predict runner entry), so it is a change here too.
PREDICTORS = ("ultralytics",)
EVALUATION_SPLITS = ("val", "train", "all")
_MAX_EVALUATION_TEXT = 600


@dataclass(frozen=True)
class EvaluationSupport:
    """A family that can be evaluated: the predictor that runs its weights and the contract metrics a result reports."""

    predictor: str
    metrics: tuple[str, ...]


@dataclass(frozen=True)
class PredictionSupport:
    """A family whose weights can be run on one image or one video: the predictor that does it."""

    predictor: str


@dataclass(frozen=True)
class EvaluationSplit:
    id: str
    label: str
    help: str


@dataclass(frozen=True)
class EvaluationTexts:
    """Every text the Evaluate page shows. ``confusion`` holds ``{confidence}``, replaced by the page with a percentage."""

    title: str
    help: str
    splits: tuple[EvaluationSplit, ...]
    overlap_same_version: str
    overlap_same_video: str
    confusion: str
    worst_frames_help: str
    class_notice: str


@dataclass(frozen=True)
class Family:
    id: str
    label: str
    help: str
    task: str = "detect"
    layout: str = "yolo-boxes"
    runner: str = "ultralytics"
    weights: str = "framework"  # 'framework' or 'catalog'
    licence: Licence | None = None  # None: not recorded
    tier: str = "free"  # 'free' or 'licensed'
    best: str | None = None  # replaces the contract's 'best' for this family
    tiles: tuple[Tile, ...] | None = None  # replaces the contract's 'tiles' for this family
    max_run_minutes: int | None = None  # caps a run of this family; None: no cap of its own
    artifact: Artifact = Artifact()
    exports: tuple[ExportFormat, ...] = ()  # empty: the family cannot be exported yet
    evaluation: EvaluationSupport | None = None  # None: the family cannot be evaluated yet
    prediction: PredictionSupport | None = None  # None: the family cannot be run on one image or video yet


@dataclass(frozen=True)
class Vocabulary:
    """One word of a closed vocabulary (a licence obligation, a hosted-use answer) with its plain text."""

    id: str
    label: str
    help: str | None = None


@dataclass(frozen=True)
class Choice:
    id: str
    label: str


@dataclass(frozen=True)
class Parameter:
    id: str
    label: str
    help: str
    type: str
    families: tuple[str, ...]
    default: Any = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[Choice, ...] = ()
    advanced: bool = False
    legacy_key: str | None = None


@dataclass(frozen=True)
class Preset:
    id: str
    label: str
    help: str
    relative_time: float
    values: dict[str, Any]
    overrides: dict[str, dict[str, Any]]
    default: bool = False


@dataclass(frozen=True)
class Metric:
    id: str
    label: str
    help: str
    unit: str
    better: str
    families: tuple[str, ...]
    split: str | None = None
    quantity: str | None = None
    bands: tuple[float, float] | None = None  # (good at or above, fair at or above)


@dataclass(frozen=True)
class ChartView:
    id: str
    label: str
    metrics: tuple[str, ...]
    families: tuple[str, ...] | None = None  # None: every family


@dataclass(frozen=True)
class Chart:
    id: str
    title: str
    help: str
    y: tuple[float, float] | None  # None: automatic
    metrics: tuple[str, ...] = ()
    views: tuple[ChartView, ...] = ()
    overfitting: bool = False
    families: tuple[str, ...] | None = None  # None: every family


@dataclass(frozen=True)
class DocumentHelp:
    """A help text that replaces a document's own for the families named (``families``)."""

    families: tuple[str, ...]
    help: str


@dataclass(frozen=True)
class DocumentType:
    id: str
    title: str
    help: str
    help_for: tuple[DocumentHelp, ...] = ()


@dataclass(frozen=True)
class TrainingContract:
    version: int
    tasks: tuple[Task, ...]
    families: tuple[Family, ...]
    parameters: tuple[Parameter, ...]
    presets: tuple[Preset, ...]
    metrics: tuple[Metric, ...]
    best: str
    charts: tuple[Chart, ...]
    tiles: tuple[str, ...]
    documents: tuple[DocumentType, ...]
    obligations: tuple[Vocabulary, ...] = ()
    hosted_use: tuple[Vocabulary, ...] = ()
    evaluation: EvaluationTexts | None = None  # the Evaluate page's texts; present whenever a family can be evaluated

    def family(self, family_id: str) -> Family | None:
        """The family with its task, layout, runner, weights source, tiles and best; None when unknown."""
        return next((f for f in self.families if f.id == family_id), None)

    def task(self, task_id: str) -> Task | None:
        return next((t for t in self.tasks if t.id == task_id), None)

    def metric_ids_for(self, family_id: str) -> tuple[str, ...]:
        """The ids of the metrics ``family_id`` records, in contract order."""
        return tuple(m.id for m in self.metrics_for(family_id))

    def parameter(self, parameter_id: str) -> Parameter | None:
        return next((p for p in self.parameters if p.id == parameter_id), None)

    def parameters_for(self, family_id: str) -> tuple[Parameter, ...]:
        return tuple(p for p in self.parameters if family_id in p.families)

    def preset(self, preset_id: str) -> Preset | None:
        return next((p for p in self.presets if p.id == preset_id), None)

    @property
    def default_preset(self) -> Preset:
        return next(p for p in self.presets if p.default)

    def metric(self, metric_id: str) -> Metric | None:
        return next((m for m in self.metrics if m.id == metric_id), None)

    def metrics_for(self, family_id: str) -> tuple[Metric, ...]:
        return tuple(m for m in self.metrics if family_id in m.families)

    @property
    def metric_ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.metrics)

    def document_type(self, document_id: str) -> DocumentType | None:
        return next((d for d in self.documents if d.id == document_id), None)

    @property
    def document_type_ids(self) -> tuple[str, ...]:
        return tuple(d.id for d in self.documents)

    def as_json(self) -> dict[str, Any]:
        """The contract as the API serves it (camelCase)."""
        return {
            "version": self.version,
            "tasks": [{"id": t.id, "label": t.label, "help": t.help} for t in self.tasks],
            "families": [_family_json(f) for f in self.families],
            "parameters": [_parameter_json(p) for p in self.parameters],
            "presets": [
                {
                    "id": p.id, "label": p.label, "help": p.help, "relativeTime": p.relative_time,
                    "default": p.default, "values": dict(p.values),
                    "overrides": {k: dict(v) for k, v in p.overrides.items()},
                }
                for p in self.presets
            ],
            "metrics": [_metric_json(m) for m in self.metrics],
            "best": self.best,
            "charts": [_chart_json(c) for c in self.charts],
            "tiles": list(self.tiles),
            "documents": [_document_json(d) for d in self.documents],
            "obligations": [{"id": o.id, "label": o.label, "help": o.help} for o in self.obligations],
            "hostedUse": [{"id": h.id, "label": h.label} for h in self.hosted_use],
            **({"evaluation": _evaluation_json(self.evaluation)} if self.evaluation is not None else {}),
        }


def _family_json(f: Family) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": f.id, "label": f.label, "help": f.help, "task": f.task, "layout": f.layout,
        "runner": f.runner, "weights": f.weights,
        "licence": licence_json(f.licence) if f.licence else None, "tier": f.tier,
    }
    if f.best is not None:
        out["best"] = f.best
    if f.tiles is not None:
        out["tiles"] = [t.metric if t.label is None else {"metric": t.metric, "label": t.label} for t in f.tiles]
    if f.max_run_minutes is not None:
        out["maxRunMinutes"] = f.max_run_minutes
    out["artifact"] = {
        "weightsFile": f.artifact.weights_file, "format": f.artifact.format, "formatLabel": f.artifact.format_label,
    }
    out["exports"] = [
        {"format": e.format, "label": e.label, "extension": e.extension, "exporter": e.exporter, "help": e.help}
        for e in f.exports
    ]
    if f.evaluation is not None:
        out["evaluation"] = {"predictor": f.evaluation.predictor, "metrics": list(f.evaluation.metrics)}
    return out


def _evaluation_json(e: EvaluationTexts) -> dict[str, Any]:
    return {
        "title": e.title, "help": e.help,
        "splits": [{"id": x.id, "label": x.label, "help": x.help} for x in e.splits],
        "overlapNotes": {"sameVersion": e.overlap_same_version, "sameVideo": e.overlap_same_video},
        "confusion": e.confusion, "worstFramesHelp": e.worst_frames_help, "classNotice": e.class_notice,
    }


def _document_json(d: DocumentType) -> dict[str, Any]:
    out: dict[str, Any] = {"id": d.id, "title": d.title, "help": d.help}
    if d.help_for:
        out["helpFor"] = [{"families": list(h.families), "help": h.help} for h in d.help_for]
    return out


def _parameter_json(p: Parameter) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": p.id, "label": p.label, "help": p.help, "type": p.type, "default": p.default,
        "advanced": p.advanced, "families": list(p.families),
    }
    if p.type != "choice":
        out.update({"min": p.min, "max": p.max})
        if p.step is not None:
            out["step"] = p.step
    else:
        out["choices"] = [{"id": c.id, "label": c.label} for c in p.choices]
    if p.legacy_key:
        out["legacyKey"] = p.legacy_key
    return out


def _metric_json(m: Metric) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": m.id, "label": m.label, "help": m.help, "unit": m.unit, "better": m.better,
        "families": list(m.families),
    }
    if m.split:
        out["split"] = m.split
    if m.quantity:
        out["quantity"] = m.quantity
    if m.bands:
        out["bands"] = {"good": m.bands[0], "fair": m.bands[1]}
    return out


def _chart_json(c: Chart) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": c.id, "title": c.title, "help": c.help,
        "y": "auto" if c.y is None else list(c.y), "overfitting": c.overfitting,
    }
    if c.views:
        out["views"] = [_view_json(v) for v in c.views]
    else:
        out["metrics"] = list(c.metrics)
    if c.families is not None:
        out["families"] = list(c.families)
    return out


def _view_json(v: ChartView) -> dict[str, Any]:
    out: dict[str, Any] = {"id": v.id, "label": v.label, "metrics": list(v.metrics)}
    if v.families is not None:
        out["families"] = list(v.families)
    return out


# ---------------------------------------------------------------------------------------------
# Value checks (shared by the loader and validate_parameters)
# ---------------------------------------------------------------------------------------------

# Numbers are accepted only below this magnitude: math.isfinite(10**400) raises OverflowError, and an
# int this large cannot be held exactly as a float anyway.
_MAX_EXACT = 2 ** 53


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return abs(value) < _MAX_EXACT
    return math.isfinite(value) and abs(value) < _MAX_EXACT


def _check_value(p: Parameter, value: Any) -> Any:
    """The value as it is stored for ``p``, or ValueError naming the parameter."""
    name = p.id
    if p.type == "choice":
        if not isinstance(value, str) or value not in {c.id for c in p.choices}:
            allowed = ", ".join(c.id for c in p.choices)
            raise ValueError(f"parameter '{name}': {value!r} is not one of {allowed}")
        return value
    if p.type == "autoFloat" and value == _AUTO and isinstance(value, str):
        return _AUTO
    if p.type == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"parameter '{name}': must be a whole number")
    elif not _is_number(value):
        what = "'auto' or a number" if p.type == "autoFloat" else "a number"
        raise ValueError(f"parameter '{name}': must be {what}")
    assert p.min is not None and p.max is not None
    if value < p.min or value > p.max:
        raise ValueError(f"parameter '{name}': {value} is outside {p.min:g} to {p.max:g}")
    if p.step and p.step != 1 and (value - p.min) % p.step != 0:
        raise ValueError(f"parameter '{name}': {value} must be a multiple of {p.step:g}")
    return value


def validate_parameters(contract: TrainingContract, family: str, values: dict[str, Any]) -> dict[str, Any]:
    """Check ``values`` (parameter id to value) for ``family``; return them as a new dict.

    Raises ValueError naming the parameter for an unknown id, one the family does not support, a wrong
    type (a boolean is never a number), a value out of range or off its step, or an unknown choice.
    """
    if contract.family(family) is None:
        raise ValueError(f"unknown training family '{family}'")
    if not isinstance(values, dict):
        raise ValueError("parameters must be a mapping of parameter id to value")
    out: dict[str, Any] = {}
    for key, value in values.items():
        p = contract.parameter(key) if isinstance(key, str) else None
        if p is None:
            raise ValueError(f"parameter '{key}': unknown parameter")
        if family not in p.families:
            raise ValueError(f"parameter '{key}': not supported by {family}")
        out[key] = _check_value(p, value)
    return out


def resolve_parameters(
    contract: TrainingContract, family: str, preset: str | None, values: dict[str, Any] | None
) -> tuple[dict[str, Any], bool]:
    """Fill ``values`` from a preset: returns ``(resolved, preset_changed)``.

    With a preset, the result starts from that preset's values for ``family`` (its per-family
    overrides applied, parameters the family does not support dropped) and the given values replace
    them. Without one it starts from the defaults of the family's non-advanced parameters (today's
    50 epochs, batch 16, size 640) and nothing else: an advanced parameter left out stays the framework's
    own behaviour. ``preset_changed`` is True when a given value differs from the preset (always False
    without a preset). Nothing is range-checked here; call ``validate_parameters`` on the result. A
    given value for a parameter the family does not support is kept, so validation can refuse it.
    """
    if contract.family(family) is None:
        raise ValueError(f"unknown training family '{family}'")
    given = dict(values or {})
    base: dict[str, Any] = {}
    if preset is None:
        for p in contract.parameters_for(family):
            if not p.advanced and p.default is not None:
                base[p.id] = p.default
    else:
        chosen = contract.preset(preset)
        if chosen is None:
            raise ValueError(f"unknown preset '{preset}'")
        merged = {**chosen.values, **chosen.overrides.get(family, {})}
        supported = {p.id for p in contract.parameters_for(family)}
        base = {k: v for k, v in merged.items() if k in supported}
    resolved = {**base, **given}
    changed = preset is not None and any(k not in base or base[k] != v for k, v in given.items())
    return resolved, changed


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------

def _text(entry: dict[str, Any], key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} needs a non-empty '{key}'")
    return value


def _entries(raw: Any, section: str) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{_WHERE}: '{section}' must be a non-empty list")
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        where = f"{_WHERE}: {section}[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping")
        entry_id = _text(entry, "id", where)
        if not _ID.match(entry_id):
            raise ValueError(f"{where}: id {entry_id!r} may use letters, digits and _ . - only")
        if entry_id in seen:
            raise ValueError(f"{where}: duplicate id {entry_id!r}")
        seen.add(entry_id)
    return raw


def _id_list(raw: Any, where: str, known: set[str], what: str, *, empty_ok: bool = False) -> tuple[str, ...]:
    if not isinstance(raw, list) or (not raw and not empty_ok):
        raise ValueError(f"{where} must be a non-empty list of {what} ids")
    for item in raw:
        if not isinstance(item, str) or item not in known:
            raise ValueError(f"{where}: unknown {what} id {item!r}")
    if len(set(raw)) != len(raw):
        raise ValueError(f"{where}: duplicate {what} id")
    return tuple(raw)


def _number(entry: dict[str, Any], key: str, where: str, *, required: bool = True) -> float | None:
    value = entry.get(key)
    if value is None and not required:
        return None
    if not _is_number(value):
        raise ValueError(f"{where} needs a number '{key}'")
    return value


def _parameter(entry: dict[str, Any], index: int, families: set[str]) -> Parameter:
    where = f"{_WHERE}: parameters[{index}] ({entry['id']})"
    ptype = entry.get("type")
    if ptype not in _TYPES:
        raise ValueError(f"{where}: 'type' must be one of {', '.join(_TYPES)}")
    choices: tuple[Choice, ...] = ()
    low = high = step = None
    if ptype == "choice":
        raw = entry.get("choices")
        if not isinstance(raw, list) or not raw or not all(isinstance(c, dict) for c in raw):
            raise ValueError(f"{where} needs a non-empty list of 'choices'")
        choices = tuple(Choice(_text(c, "id", f"{where} choice"), _text(c, "label", f"{where} choice")) for c in raw)
        if len({c.id for c in choices}) != len(choices):
            raise ValueError(f"{where}: duplicate choice id")
    else:
        low, high = _number(entry, "min", where), _number(entry, "max", where)
        if low >= high:
            raise ValueError(f"{where}: 'min' must be below 'max'")
        step = _number(entry, "step", where, required=False)
        if step is not None and step <= 0:
            raise ValueError(f"{where}: 'step' must be above 0")
    legacy = entry.get("legacyKey")
    if legacy is not None and (not isinstance(legacy, str) or not legacy):
        raise ValueError(f"{where}: 'legacyKey' must be a non-empty string")
    param = Parameter(
        id=entry["id"], label=_text(entry, "label", where), help=_text(entry, "help", where), type=ptype,
        families=_id_list(entry.get("families"), f"{where}: 'families'", families, "family"),
        default=entry.get("default"), min=low, max=high, step=step, choices=choices,
        advanced=bool(entry.get("advanced", False)), legacy_key=legacy,
    )
    if param.default is not None:
        try:
            _check_value(param, param.default)
        except ValueError as exc:
            raise ValueError(f"{where}: default: {exc}") from None
    return param


def _preset(entry: dict[str, Any], index: int, params: dict[str, Parameter], families: set[str]) -> Preset:
    where = f"{_WHERE}: presets[{index}] ({entry['id']})"
    relative = _number(entry, "relativeTime", where)
    if relative <= 0:
        raise ValueError(f"{where}: 'relativeTime' must be above 0")
    values = entry.get("values")
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{where} needs a non-empty 'values' mapping")
    overrides = entry.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError(f"{where}: 'overrides' must map a family id to values")

    def check(block: Any, label: str, family: str | None) -> dict[str, Any]:
        if not isinstance(block, dict):
            raise ValueError(f"{where}: {label} must be a mapping")
        for key, value in block.items():
            p = params.get(key)
            if p is None:
                raise ValueError(f"{where}: {label}: unknown parameter id {key!r}")
            if family is not None and family not in p.families:
                raise ValueError(f"{where}: {label}: {key!r} is not supported by {family}")
            try:
                _check_value(p, value)
            except ValueError as exc:
                raise ValueError(f"{where}: {label}: {exc}") from None
        return dict(block)

    checked = check(values, "values", None)
    for key in checked:
        if not any(f in params[key].families for f in families):
            raise ValueError(f"{where}: values: {key!r} is supported by no family")
    checked_overrides: dict[str, dict[str, Any]] = {}
    for fam, block in overrides.items():
        if fam not in families:
            raise ValueError(f"{where}: overrides: unknown family id {fam!r}")
        checked_overrides[fam] = check(block, f"overrides[{fam}]", fam)
    return Preset(
        id=entry["id"], label=_text(entry, "label", where), help=_text(entry, "help", where),
        relative_time=relative, values=checked, overrides=checked_overrides,
        default=bool(entry.get("default", False)),
    )


def _metric(entry: dict[str, Any], index: int, families: set[str]) -> Metric:
    where = f"{_WHERE}: metrics[{index}] ({entry['id']})"
    if entry.get("unit") not in ("loss", "ratio"):
        raise ValueError(f"{where}: 'unit' must be loss or ratio")
    if entry.get("better") not in ("higher", "lower"):
        raise ValueError(f"{where}: 'better' must be higher or lower")
    split = entry.get("split")
    if split not in (None, "train", "val"):
        raise ValueError(f"{where}: 'split' must be train or val")
    quantity = entry.get("quantity")
    if quantity is not None and (not isinstance(quantity, str) or not quantity):
        raise ValueError(f"{where}: 'quantity' must be a non-empty string")
    bands = None
    if entry.get("bands") is not None:
        raw = entry["bands"]
        if not isinstance(raw, dict) or not _is_number(raw.get("good")) or not _is_number(raw.get("fair")):
            raise ValueError(f"{where}: 'bands' needs numbers 'good' and 'fair'")
        if raw["fair"] > raw["good"]:
            raise ValueError(f"{where}: 'bands': 'fair' must not be above 'good'")
        bands = (raw["good"], raw["fair"])
    return Metric(
        id=entry["id"], label=_text(entry, "label", where), help=_text(entry, "help", where),
        unit=entry["unit"], better=entry["better"], split=split, quantity=quantity, bands=bands,
        families=_id_list(entry.get("families"), f"{where}: 'families'", families, "family"),
    )


def _optional_families(entry: dict[str, Any], where: str, families: set[str]) -> tuple[str, ...] | None:
    if "families" not in entry:
        return None
    return _id_list(entry["families"], f"{where}: 'families'", families, "family")


def _task(entry: dict[str, Any], index: int) -> Task:
    where = f"{_WHERE}: tasks[{index}] ({entry['id']})"
    if entry["id"] not in TASKS:
        raise ValueError(f"{where}: unknown task; the tasks are {', '.join(TASKS)}")
    return Task(entry["id"], _text(entry, "label", where), _text(entry, "help", where))


def _tile(raw: Any, where: str, metrics: dict[str, Metric], family: str) -> Tile:
    if isinstance(raw, str):
        metric, label = raw, None
    elif isinstance(raw, dict) and set(raw) == {"metric", "label"} and isinstance(raw["metric"], str):
        metric, label = raw["metric"], _text(raw, "label", where)
    else:
        raise ValueError(f"{where}: a tile is a metric id or {{metric, label}}")
    _family_metric(metric, where, metrics, family)
    return Tile(metric, label)


def _family_metric(metric: Any, where: str, metrics: dict[str, Metric], family: str) -> None:
    if not isinstance(metric, str) or metric not in metrics:
        raise ValueError(f"{where}: unknown metric id {metric!r}")
    if family not in metrics[metric].families:
        raise ValueError(f"{where}: metric {metric!r} is not listed by {family}")


def _family(entry: dict[str, Any], index: int, tasks: set[str]) -> Family:
    where = f"{_WHERE}: families[{index}] ({entry['id']})"
    task = entry.get("task")
    if task not in tasks:
        raise ValueError(f"{where}: unknown task {task!r}; declare it under 'tasks'")
    layout = entry.get("layout")
    if layout not in KNOWN_LAYOUTS:
        raise ValueError(f"{where}: layout {layout!r} is not in the dataset-view registry ({', '.join(KNOWN_LAYOUTS)})")
    runner = entry.get("runner")
    if not isinstance(runner, str) or not _RUNNER_ID.match(runner):
        raise ValueError(f"{where}: runner {runner!r} must be lowercase letters, digits and - (starting with a letter)")
    weights = entry.get("weights")
    if weights not in WEIGHTS_SOURCES:
        raise ValueError(f"{where}: 'weights' must be one of {', '.join(WEIGHTS_SOURCES)}")
    licence = parse_licence(entry.get("licence"), where)
    tier = parse_tier(entry.get("tier"), where)
    return Family(
        id=entry["id"], label=_text(entry, "label", where), help=_text(entry, "help", where), task=task,
        layout=layout, runner=runner, weights=weights, licence=licence, tier=tier,
        max_run_minutes=_max_run_minutes(entry, where), artifact=_artifact(entry.get("artifact"), where),
        exports=_exports(entry.get("exports"), where),
    )


_MAX_DOCUMENT_HELP = 600


def _document(entry: dict[str, Any], index: int, families: set[str]) -> DocumentType:
    where = f"{_WHERE}: documents[{index}] ({entry['id']})"
    raw = entry.get("helpFor")
    help_for: list[DocumentHelp] = []
    if raw is not None:
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{where}: 'helpFor' must be a non-empty list")
        claimed: set[str] = set()
        for n, row in enumerate(raw):
            here = f"{where}: helpFor[{n}]"
            if not isinstance(row, dict) or set(row) != {"families", "help"}:
                raise ValueError(f"{here} must be a mapping of families and help")
            named = _id_list(row["families"], f"{here}: 'families'", families, "family")
            if claimed & set(named):
                raise ValueError(f"{here}: a family is given help twice")
            claimed |= set(named)
            text = row["help"]
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= _MAX_DOCUMENT_HELP:
                raise ValueError(f"{here}: 'help' must be text of 1 to {_MAX_DOCUMENT_HELP} characters")
            help_for.append(DocumentHelp(named, text))
    return DocumentType(entry["id"], _text(entry, "title", where), _text(entry, "help", where), tuple(help_for))


def _vocabulary(raw: Any, section: str, closed: tuple[str, ...], with_help: bool) -> tuple[Vocabulary, ...]:
    """The optional closed vocabulary ``section``: each id is one of ``closed``, with its plain text."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{_WHERE}: '{section}' must be a list")
    rows = _entries(raw, section)
    out = []
    for index, row in enumerate(rows):
        where = f"{_WHERE}: {section}[{index}] ({row['id']})"
        if row["id"] not in closed:
            raise ValueError(f"{where}: unknown id; the ids are {', '.join(closed)}")
        out.append(Vocabulary(row["id"], _text(row, "label", where), _text(row, "help", where) if with_help else None))
    return tuple(out)


_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,99}")
_FORMAT_ID = re.compile(r"[a-z0-9-]{1,40}")


def _artifact(raw: Any, where: str) -> Artifact:
    """The optional 'artifact' mapping; missing or null reads as the Ultralytics default."""
    if raw is None:
        return Artifact()
    if not isinstance(raw, dict) or set(raw) != {"weightsFile", "format", "formatLabel"}:
        raise ValueError(f"{where}: 'artifact' must be a mapping of weightsFile, format and formatLabel")
    name, fmt, label = raw["weightsFile"], raw["format"], raw["formatLabel"]
    if not isinstance(name, str) or not _FILE_NAME.fullmatch(name) or name in (".", ".."):
        raise ValueError(f"{where}: artifact 'weightsFile' must be a plain file name of letters, digits and . _ + -")
    if not isinstance(fmt, str) or not _FORMAT_ID.fullmatch(fmt):
        raise ValueError(f"{where}: artifact 'format' must be lowercase letters, digits and - (up to 40)")
    if not isinstance(label, str) or not label.strip() or len(label) > 80 or not label.isprintable():
        raise ValueError(f"{where}: artifact 'formatLabel' must be plain text of up to 80 characters")
    return Artifact(name, fmt, label)


def _exports(raw: Any, where: str) -> tuple[ExportFormat, ...]:
    """The optional 'exports' list of a family; missing or null reads as no export."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{where}: 'exports' must be a list")
    out: list[ExportFormat] = []
    for n, row in enumerate(raw):
        here = f"{where}: exports[{n}]"
        if not isinstance(row, dict) or set(row) != {"format", "label", "extension", "exporter", "help"}:
            raise ValueError(f"{here} must be a mapping of format, label, extension, exporter and help")
        fmt, exporter, extension = row["format"], row["exporter"], row["extension"]
        if fmt not in EXPORT_FORMATS:
            raise ValueError(f"{here}: format {fmt!r} is not one of {', '.join(EXPORT_FORMATS)}")
        if exporter not in EXPORTERS:
            raise ValueError(f"{here}: exporter {exporter!r} is not one of {', '.join(EXPORTERS)}")
        if not isinstance(extension, str) or not _EXTENSION.fullmatch(extension):
            raise ValueError(f"{here}: 'extension' must be a dot and lowercase letters or digits, such as .onnx")
        if fmt in {e.format for e in out}:
            raise ValueError(f"{here}: format {fmt!r} is listed twice")
        for key in ("label", "help"):
            value = row[key]
            if not isinstance(value, str) or not value.strip() or len(value) > 300 or not value.isprintable():
                raise ValueError(f"{here}: '{key}' must be plain text of up to 300 characters")
        out.append(ExportFormat(fmt, row["label"], extension, exporter, row["help"]))
    return tuple(out)


def _evaluation_text(raw: Any, where: str) -> str:
    if (
        not isinstance(raw, str) or not raw.strip() or len(raw) > _MAX_EVALUATION_TEXT or not raw.isprintable()
    ):
        raise ValueError(f"{where} must be plain text of up to {_MAX_EVALUATION_TEXT} characters")
    return raw


def _evaluation_support(raw: Any, where: str, family: str, metrics: dict[str, Metric]) -> EvaluationSupport | None:
    """The optional family 'evaluation': ``{predictor, metrics}``; missing or null reads as not evaluable."""
    if raw is None:
        return None
    here = f"{where}: evaluation"
    if not isinstance(raw, dict) or set(raw) != {"predictor", "metrics"}:
        raise ValueError(f"{here} must be a mapping of predictor and metrics")
    predictor = raw["predictor"]
    if predictor not in PREDICTORS:
        raise ValueError(f"{here}: predictor {predictor!r} is not one of {', '.join(PREDICTORS)}")
    listed = raw["metrics"]
    if not isinstance(listed, list) or not listed:
        raise ValueError(f"{here}: 'metrics' must be a non-empty list of metric ids")
    for metric in listed:
        _family_metric(metric, f"{here}: metrics", metrics, family)
    if len(set(listed)) != len(listed):
        raise ValueError(f"{here}: 'metrics' names a metric twice")
    return EvaluationSupport(predictor, tuple(listed))


def _prediction_support(raw: Any, where: str) -> PredictionSupport | None:
    """The optional family 'prediction': ``{predictor}``; missing or null reads as not runnable on one input."""
    if raw is None:
        return None
    here = f"{where}: prediction"
    if not isinstance(raw, dict) or set(raw) != {"predictor"}:
        raise ValueError(f"{here} must be a mapping of predictor")
    predictor = raw["predictor"]
    if predictor not in PREDICTORS:
        raise ValueError(f"{here}: predictor {predictor!r} is not one of {', '.join(PREDICTORS)}")
    return PredictionSupport(predictor)


def _evaluation_texts(raw: Any) -> EvaluationTexts | None:
    """The top-level 'evaluation' block; missing reads as None."""
    if raw is None:
        return None
    where = f"{_WHERE}: evaluation"
    keys = {"title", "help", "splits", "overlapNotes", "confusion", "worstFramesHelp", "classNotice"}
    if not isinstance(raw, dict) or set(raw) != keys:
        raise ValueError(f"{where} must be a mapping of {', '.join(sorted(keys))}")
    splits_raw = raw["splits"]
    if not isinstance(splits_raw, list) or [r.get("id") if isinstance(r, dict) else None for r in splits_raw] != list(EVALUATION_SPLITS):
        raise ValueError(f"{where}: 'splits' must list {', '.join(EVALUATION_SPLITS)}, in that order")
    splits = []
    for n, row in enumerate(splits_raw):
        if set(row) != {"id", "label", "help"}:
            raise ValueError(f"{where}: splits[{n}] must be a mapping of id, label and help")
        splits.append(EvaluationSplit(
            row["id"], _evaluation_text(row["label"], f"{where}: splits[{n}].label"),
            _evaluation_text(row["help"], f"{where}: splits[{n}].help"),
        ))
    notes = raw["overlapNotes"]
    if not isinstance(notes, dict) or set(notes) != {"sameVersion", "sameVideo"}:
        raise ValueError(f"{where}: 'overlapNotes' must be a mapping of sameVersion and sameVideo")
    confusion = _evaluation_text(raw["confusion"], f"{where}: confusion")
    if confusion.count("{confidence}") != 1:
        raise ValueError(f"{where}: 'confusion' must contain {{confidence}} once")
    return EvaluationTexts(
        title=_evaluation_text(raw["title"], f"{where}: title"), help=_evaluation_text(raw["help"], f"{where}: help"),
        splits=tuple(splits),
        overlap_same_version=_evaluation_text(notes["sameVersion"], f"{where}: overlapNotes.sameVersion"),
        overlap_same_video=_evaluation_text(notes["sameVideo"], f"{where}: overlapNotes.sameVideo"),
        confusion=confusion, worst_frames_help=_evaluation_text(raw["worstFramesHelp"], f"{where}: worstFramesHelp"),
        class_notice=_evaluation_text(raw["classNotice"], f"{where}: classNotice"),
    )


def _max_run_minutes(entry: dict[str, Any], where: str) -> int | None:
    """The optional 'maxRunMinutes': a whole number of minutes from 10 to 2880, or None when absent."""
    if "maxRunMinutes" not in entry:
        return None
    value = entry["maxRunMinutes"]
    if isinstance(value, bool) or not isinstance(value, int) or not _MAX_RUN_MINUTES[0] <= value <= _MAX_RUN_MINUTES[1]:
        raise ValueError(f"{where}: 'maxRunMinutes' must be a whole number from 10 to 2880")
    return value


def _family_choices(family: Family, entry: dict[str, Any], index: int, metrics: dict[str, Metric]) -> Family:
    """``family`` with its optional 'best' and 'tiles', checked against the metrics it lists."""
    where = f"{_WHERE}: families[{index}] ({family.id})"
    best = entry.get("best")
    if best is not None:
        _family_metric(best, f"{where}: 'best'", metrics, family.id)
    tiles = None
    if "tiles" in entry:
        raw = entry["tiles"]
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{where}: 'tiles' must be a non-empty list")
        tiles = tuple(_tile(t, f"{where}: tiles[{n}]", metrics, family.id) for n, t in enumerate(raw))
        if len({t.metric for t in tiles}) != len(tiles):
            raise ValueError(f"{where}: 'tiles' names a metric twice")
    evaluation = _evaluation_support(entry.get("evaluation"), where, family.id, metrics)
    prediction = _prediction_support(entry.get("prediction"), where)
    if evaluation is not None and prediction is None:
        raise ValueError(f"{where}: a family that declares 'evaluation' must also declare 'prediction'")
    return replace(family, best=best, tiles=tiles, evaluation=evaluation, prediction=prediction)


def _chart(entry: dict[str, Any], index: int, metrics: dict[str, Metric], families: set[str]) -> Chart:
    where = f"{_WHERE}: charts[{index}] ({entry['id']})"
    known = set(metrics)
    raw_y = entry.get("y", "auto")
    y = None
    if raw_y != "auto":
        if not (isinstance(raw_y, list) and len(raw_y) == 2 and all(_is_number(v) for v in raw_y) and raw_y[0] < raw_y[1]):
            raise ValueError(f"{where}: 'y' must be 'auto' or [min, max]")
        y = (raw_y[0], raw_y[1])
    has_metrics, has_views = "metrics" in entry, "views" in entry
    if has_metrics == has_views:
        raise ValueError(f"{where} needs exactly one of 'metrics' or 'views'")
    chart_metrics: tuple[str, ...] = ()
    views: tuple[ChartView, ...] = ()
    if has_metrics:
        chart_metrics = _id_list(entry["metrics"], f"{where}: 'metrics'", known, "metric")
    else:
        raw_views = _entries(entry["views"], f"{where}: views")
        views = tuple(
            ChartView(
                v["id"], _text(v, "label", f"{where} view {v['id']}"),
                _id_list(v.get("metrics"), f"{where} view {v['id']}: 'metrics'", known, "metric"),
                _optional_families(v, f"{where} view {v['id']}", families),
            )
            for v in raw_views
        )
    overfitting = bool(entry.get("overfitting", False))
    if overfitting:
        for names in [chart_metrics] if chart_metrics else [v.metrics for v in views]:
            splits = {metrics[n].split for n in names}
            if not {"train", "val"} <= splits:
                raise ValueError(f"{where}: 'overfitting' needs a training and a validation metric in each set")
    return Chart(
        id=entry["id"], title=_text(entry, "title", where), help=_text(entry, "help", where), y=y,
        metrics=chart_metrics, views=views, overfitting=overfitting,
        families=_optional_families(entry, where, families),
    )


def parse_training_contract(text: str) -> TrainingContract:
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError(f"{_WHERE}: expected a mapping with 'version: 1'")
    tasks = tuple(_task(e, i) for i, e in enumerate(_entries(data.get("tasks"), "tasks")))
    family_rows = _entries(data.get("families"), "families")
    families = tuple(_family(e, i, {t.id for t in tasks}) for i, e in enumerate(family_rows))
    family_ids = {f.id for f in families}
    parameters = tuple(_parameter(e, i, family_ids) for i, e in enumerate(_entries(data.get("parameters"), "parameters")))
    params = {p.id: p for p in parameters}
    presets = tuple(_preset(e, i, params, family_ids) for i, e in enumerate(_entries(data.get("presets"), "presets")))
    if sum(1 for p in presets if p.default) != 1:
        raise ValueError(f"{_WHERE}: exactly one preset must have 'default: true'")
    metrics = tuple(_metric(e, i, family_ids) for i, e in enumerate(_entries(data.get("metrics"), "metrics")))
    by_metric = {m.id: m for m in metrics}
    best = data.get("best")
    if best not in by_metric:
        raise ValueError(f"{_WHERE}: 'best' must name a declared metric id, not {best!r}")
    families = tuple(_family_choices(f, family_rows[i], i, by_metric) for i, f in enumerate(families))
    charts = tuple(_chart(e, i, by_metric, family_ids) for i, e in enumerate(_entries(data.get("charts"), "charts")))
    tiles = _id_list(data.get("tiles"), f"{_WHERE}: 'tiles'", set(by_metric), "metric")
    documents = tuple(_document(e, i, family_ids) for i, e in enumerate(_entries(data.get("documents"), "documents")))
    obligations = _vocabulary(data.get("obligations"), "obligations", OBLIGATIONS, True)
    hosted_use = _vocabulary(data.get("hostedUse"), "hostedUse", HOSTED_USE, False)
    evaluation = _evaluation_texts(data.get("evaluation"))
    if evaluation is None and any(f.evaluation is not None for f in families):
        raise ValueError(f"{_WHERE}: a family declares 'evaluation', so the file needs the top-level 'evaluation' texts")
    for family in families:
        if family.licence is None:
            continue
        said = {o.id for o in obligations}
        for needed in family.licence.obligations:
            if needed not in said:
                raise ValueError(f"{_WHERE}: family {family.id}: obligation {needed!r} has no text under 'obligations'")
        if family.licence.commercial_hosted_use not in {h.id for h in hosted_use}:
            raise ValueError(f"{_WHERE}: family {family.id}: hosted use has no text under 'hostedUse'")
    return TrainingContract(
        version=1, tasks=tasks, families=families, parameters=parameters, presets=presets, metrics=metrics, best=best,
        charts=charts, tiles=tiles, documents=documents,
        obligations=obligations, hosted_use=hosted_use, evaluation=evaluation,
    )


@lru_cache(maxsize=1)
def load_training_contract() -> TrainingContract:
    return parse_training_contract(TRAINING_CONTRACT_PATH.read_text(encoding="utf-8"))

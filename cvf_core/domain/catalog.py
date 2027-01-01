"""The model catalog (``catalog.yaml``): which models the product offers.

Lightweight on purpose (PyYAML only) so the API and the GPU workers share one
list. The file is validated once; any mistake raises ``ValueError`` naming the entry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from cvf_core.domain.licences import check_vocabulary, merge_licence, parse_tier

if TYPE_CHECKING:
    from cvf_core.domain.training_contract import TrainingContract

CATALOG_PATH = Path(__file__).with_name("catalog.yaml")
_ID = re.compile(r"^[a-z0-9][a-z0-9_.+-]{0,63}$")
# A timm model is fetched from the Hugging Face Hub at one pinned commit (never a branch such as main) as safetensors.
TIMM_FAMILY = "timm.classify"
TIMM_WEIGHTS_URL = re.compile(r"^https://huggingface\.co/timm/\w[\w.\-]*/resolve/[0-9a-f]{40}/model\.safetensors$", re.ASCII)


@dataclass(frozen=True)
class TrackingModel:
    id: str
    name: str
    description: str
    checkpoint: str
    config: str
    default: bool = False
    # Where the checkpoint can be fetched from, and its SHA-256. A worker downloads (and verifies) a
    # checkpoint that is not on disk yet; the default one is baked into the image.
    url: str = ""
    sha256: str = ""


@dataclass(frozen=True)
class ModelWeights:
    """A base-weights file a worker fetches and verifies (https only, pinned SHA-256)."""

    file: str
    url: str
    sha256: str


@dataclass(frozen=True)
class TrainingModel:
    id: str
    name: str
    # The training family (see training_contract.yaml) that trains this base model.
    family: str = "ultralytics.detect"
    # Required for every model of a family whose contract entry says 'weights: catalog'.
    weights: ModelWeights | None = None
    # 'licensed' hides the model until the account is entitled; 'free' (the default) needs nothing.
    tier: str | None = None
    # The licence keys (camelCase, as in the contract) that differ from the family's; checked when merged.
    licence: dict[str, Any] | None = None
    # The square size (pixels) the model works at natively, when the family does not let the user pick one.
    input_size: int | None = None
    # A short size hint comparing the models of one family by size only (optional, 1 to 60 characters).
    hint: str | None = None


@dataclass(frozen=True)
class Catalog:
    tracking_models: tuple[TrackingModel, ...]
    training_models: tuple[TrainingModel, ...]

    @property
    def default_tracking_model(self) -> TrackingModel:
        return next(m for m in self.tracking_models if m.default)

    def tracking_model(self, model_id: str | None) -> TrackingModel:
        """The named model, or the default for a missing or unknown id (legacy jobs)."""
        return next((m for m in self.tracking_models if m.id == model_id), self.default_tracking_model)

    def training_model(self, model_id: str | None) -> TrainingModel | None:
        return next((m for m in self.training_models if m.id == model_id), None)

    @property
    def training_model_ids(self) -> tuple[str, ...]:
        return tuple(m.id for m in self.training_models)


def _entries(raw: Any, section: str, required: tuple[str, ...]) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"catalog.yaml: '{section}' must be a non-empty list")
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        where = f"catalog.yaml: {section}[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping")
        for field in required:
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"{where} needs a non-empty '{field}'")
        if not _ID.match(entry["id"]):
            raise ValueError(f"{where}: id {entry['id']!r} may use lowercase letters, digits and _ . + - only")
        if entry["id"] in seen:
            raise ValueError(f"{where}: duplicate id {entry['id']!r}")
        seen.add(entry["id"])
    return raw


def _url(entry: dict[str, Any]) -> str:
    url = str(entry.get("url") or "")
    if url and not url.startswith("https://"):
        raise ValueError(f"catalog.yaml: model {entry['id']!r}: 'url' must be an https address")
    return url


def _sha256(entry: dict[str, Any]) -> str:
    digest = str(entry.get("sha256") or "").lower()
    if digest and not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"catalog.yaml: model {entry['id']!r}: 'sha256' must be 64 hex characters")
    if entry.get("url") and not digest:
        raise ValueError(f"catalog.yaml: model {entry['id']!r}: a 'url' needs its 'sha256'")
    return digest


def _weights(entry: dict[str, Any]) -> ModelWeights | None:
    raw = entry.get("weights")
    if raw is None:
        return None
    where = f"catalog.yaml: training model {entry['id']!r}: 'weights'"
    if not isinstance(raw, dict) or set(raw) != {"file", "url", "sha256"}:
        raise ValueError(f"{where} must hold exactly 'file', 'url' and 'sha256'")
    name = raw["file"]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", name):
        raise ValueError(f"{where}: 'file' must be a plain file name")
    if not isinstance(raw["url"], str) or not raw["url"]:
        raise ValueError(f"{where}: 'url' is required")
    pinned = {"id": entry["id"], "url": raw["url"], "sha256": raw["sha256"]}
    if not pinned["sha256"]:
        raise ValueError(f"{where}: 'sha256' is required")
    return ModelWeights(name, _url(pinned), _sha256(pinned))


def _licence_override(entry: dict[str, Any]) -> dict[str, Any] | None:
    raw = entry.get("licence")
    if raw is None:
        return None
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"catalog.yaml: training model {entry['id']!r}: 'licence' must be a mapping of the keys to change")
    return raw


def _input_size(entry: dict[str, Any]) -> int | None:
    raw = entry.get("inputSize")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or not 32 <= raw <= 4096:
        raise ValueError(f"catalog.yaml: training model {entry['id']!r}: 'inputSize' must be a whole number from 32 to 4096")
    return raw


def _hint(entry: dict[str, Any]) -> str | None:
    raw = entry.get("hint")
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 60 or not raw.isprintable():
        raise ValueError(f"catalog.yaml: training model {entry['id']!r}: 'hint' must be plain text of 1 to 60 characters")
    return raw


def _check_timm_weights(model: TrainingModel) -> None:
    where = f"catalog.yaml: training model {model.id!r}"
    if model.weights is None:
        raise ValueError(f"{where}: a timm model needs 'weights'")
    if not model.weights.file.endswith(".safetensors"):
        raise ValueError(f"{where}: a timm model's weights 'file' must end in .safetensors")
    if not TIMM_WEIGHTS_URL.fullmatch(model.weights.url):
        raise ValueError(
            f"{where}: a timm model's weights 'url' must be https://huggingface.co/timm/<name>/resolve/<40-hex commit>/model.safetensors"
        )


def parse_catalog(text: str, contract: TrainingContract | None = None) -> Catalog:
    """The catalogue in ``text``, checked against ``contract`` (the shipped one when not given)."""
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("catalog.yaml: expected a mapping with 'version: 1'")
    tracking = tuple(
        TrackingModel(
            id=e["id"], name=e["name"], description=e.get("description", ""),
            checkpoint=e["checkpoint"], config=e["config"], default=bool(e.get("default", False)),
            url=_url(e), sha256=_sha256(e),
        )
        for e in _entries(data.get("tracking_models"), "tracking_models", ("id", "name", "checkpoint", "config"))
    )
    if sum(1 for m in tracking if m.default) != 1:
        raise ValueError("catalog.yaml: exactly one tracking model must have 'default: true'")
    training = tuple(
        TrainingModel(
            id=e["id"], name=e["name"], family=e.get("family") or "ultralytics.detect", weights=_weights(e),
            tier=(parse_tier(e["tier"], f"catalog.yaml: training model {e['id']!r}") if e.get("tier") is not None else None),
            licence=_licence_override(e),
            input_size=_input_size(e),
            hint=_hint(e),
        )
        for e in _entries(data.get("training_models"), "training_models", ("id", "name"))
    )
    if contract is None:
        from cvf_core.domain.training_contract import load_training_contract

        contract = load_training_contract()
    families = {f.id: f for f in contract.families}
    for model in training:
        family = families.get(model.family)
        if family is None:
            raise ValueError(f"catalog.yaml: training model {model.id!r}: unknown family {model.family!r}")
        if family.weights == "catalog" and model.weights is None:
            raise ValueError(
                f"catalog.yaml: training model {model.id!r}: family {family.id!r} takes 'weights: catalog', "
                "so the model needs 'weights' with a file, an https url and a sha256"
            )
        if family.id == TIMM_FAMILY:
            _check_timm_weights(model)
        if model.licence:
            where = f"catalog.yaml: training model {model.id!r}"
            check_vocabulary(
                merge_licence(family.licence, model.licence, where),
                {o.id for o in contract.obligations}, {h.id for h in contract.hosted_use}, where,
            )
    return Catalog(tracking_models=tracking, training_models=training)


@lru_cache(maxsize=1)
def load_catalog() -> Catalog:
    return parse_catalog(CATALOG_PATH.read_text(encoding="utf-8"))

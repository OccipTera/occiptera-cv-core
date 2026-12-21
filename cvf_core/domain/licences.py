"""Licence records for model families and base models, and the licence files a completed run stores.

PyYAML and the standard library only, so the API can import it. A record is validated once, when the
training contract or the catalogue is read; every mistake raises ``ValueError`` naming the family or
model. The texts in ``licences/`` are static package data, never fetched at run time.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

LICENCE_DIR = Path(__file__).with_name("licences")

# Closed vocabularies: a new value needs code, so it is a change here (the plain text is in the contract).
OBLIGATIONS = (
    "include-licence-text", "keep-notices", "share-source-over-network", "same-licence", "state-changes",
    "attribution", "non-commercial-only",
)
HOSTED_USE = ("yes", "no", "needs-agreement", "unknown")
TIERS = ("free", "licensed")

_KEYS = ("code", "weights", "commercialHostedUse", "obligations", "texts", "source", "checkedOn")
_OPTIONAL_KEYS = ("warning",)
_SPDX = re.compile(r"NOASSERTION|LicenseRef-[A-Za-z0-9.-]+|[A-Za-z0-9][A-Za-z0-9.+-]{0,63}")
_TEXT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+-]{0,63}")
_HOST = re.compile(r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")
_MAX_SOURCE = 300
_MAX_WARNING = 400


@dataclass(frozen=True)
class Licence:
    code: str
    weights: str
    commercial_hosted_use: str
    obligations: tuple[str, ...]
    texts: tuple[str, ...]
    source: str
    checked_on: date
    warning: str | None = None


def licence_json(licence: Licence) -> dict[str, Any]:
    """The record as the API serves it (camelCase); ``warning`` only when there is one."""
    out: dict[str, Any] = {
        "code": licence.code, "weights": licence.weights, "commercialHostedUse": licence.commercial_hosted_use,
        "obligations": list(licence.obligations), "texts": list(licence.texts), "source": licence.source,
        "checkedOn": licence.checked_on.isoformat(),
    }
    if licence.warning is not None:
        out["warning"] = licence.warning
    return out


def bundled_texts() -> frozenset[str]:
    """The ids of the licence texts shipped in ``licences/`` (enumerated, never joined from input)."""
    if not LICENCE_DIR.is_dir():
        return frozenset()
    return frozenset(p.stem for p in LICENCE_DIR.iterdir() if p.is_file() and p.suffix == ".txt")


def _has_control(value: str) -> bool:
    """True for a control, format, line-separator or paragraph-separator character (Cc, Cf, Zl, Zp)."""
    return any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") for c in value)


def _spdx(raw: dict[str, Any], key: str, where: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not _SPDX.fullmatch(value):
        raise ValueError(f"{where}: licence '{key}' must be an SPDX id, LicenseRef-<name> or NOASSERTION")
    return value


def _id_list(raw: dict[str, Any], key: str, where: str) -> tuple[str, ...]:
    value = raw.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{where}: licence '{key}' must be a list of ids")
    if len(set(value)) != len(value):
        raise ValueError(f"{where}: licence '{key}' names an id twice")
    return tuple(value)


def _source(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}: licence 'source' must be an https address")
    if len(value) > _MAX_SOURCE:
        raise ValueError(f"{where}: licence 'source' is longer than {_MAX_SOURCE} characters")
    if any(c.isspace() for c in value) or _has_control(value) or "\\" in value:
        raise ValueError(f"{where}: licence 'source' must not hold spaces, backslashes or control characters")
    try:
        parsed = urlparse(value)
        host, user, password, _port = parsed.hostname, parsed.username, parsed.password, parsed.port
    except ValueError:
        raise ValueError(f"{where}: licence 'source' is not a valid address") from None
    if parsed.scheme != "https" or not host or not _HOST.fullmatch(host) or len(host) > 253:
        raise ValueError(f"{where}: licence 'source' must be an https address with a DNS host name")
    if user is not None or password is not None or "@" in parsed.netloc:
        raise ValueError(f"{where}: licence 'source' must not carry a user name or password")
    return value


def _checked_on(value: Any, where: str) -> date:
    parsed: date | None = None
    if isinstance(value, date) and not hasattr(value, "hour"):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            parsed = None
    if parsed is None:
        raise ValueError(f"{where}: licence 'checkedOn' must be a date (YYYY-MM-DD)")
    if parsed > date.today() + timedelta(days=1):  # a day of slack for time zones
        raise ValueError(f"{where}: licence 'checkedOn' must not be in the future")
    return parsed


def parse_licence(raw: Any, where: str) -> Licence | None:
    """The record in ``raw`` (None for 'not recorded'), or ValueError naming ``where``."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: 'licence' must be a mapping or null")
    extra = set(raw) - set(_KEYS) - set(_OPTIONAL_KEYS)
    missing = [k for k in _KEYS if k not in raw]
    if extra or missing:
        raise ValueError(
            f"{where}: 'licence' needs exactly {', '.join(_KEYS)} (and optionally warning)"
            + (f"; unknown: {', '.join(sorted(map(str, extra)))}" if extra else "")
            + (f"; missing: {', '.join(missing)}" if missing else "")
        )
    hosted = raw["commercialHostedUse"]
    if not isinstance(hosted, str) or hosted not in HOSTED_USE:
        raise ValueError(f"{where}: licence 'commercialHostedUse' must be one of {', '.join(HOSTED_USE)}")
    obligations = _id_list(raw, "obligations", where)
    unknown = [o for o in obligations if o not in OBLIGATIONS]
    if unknown:
        raise ValueError(f"{where}: unknown licence obligation {unknown[0]!r}; the obligations are {', '.join(OBLIGATIONS)}")
    texts = _id_list(raw, "texts", where)
    available = bundled_texts()
    for text_id in texts:
        if not _TEXT_ID.fullmatch(text_id):
            raise ValueError(f"{where}: licence text id {text_id!r} may use letters, digits and . + - only")
        if text_id not in available:
            raise ValueError(f"{where}: licence text {text_id!r} is not bundled in cvf_core/domain/licences")
    warning = raw.get("warning")
    if warning is not None:
        if not isinstance(warning, str) or not warning.strip() or _has_control(warning):
            raise ValueError(f"{where}: licence 'warning' must be plain text")
        if len(warning) > _MAX_WARNING:
            raise ValueError(f"{where}: licence 'warning' is longer than {_MAX_WARNING} characters")
    return Licence(
        code=_spdx(raw, "code", where), weights=_spdx(raw, "weights", where), commercial_hosted_use=hosted,
        obligations=obligations, texts=texts, source=_source(raw["source"], where),
        checked_on=_checked_on(raw["checkedOn"], where), warning=warning,
    )


def parse_tier(raw: Any, where: str) -> str:
    """``free`` or ``licensed``; None (missing or null) reads as ``free``."""
    if raw is None:
        return "free"
    if not isinstance(raw, str) or raw not in TIERS:
        raise ValueError(f"{where}: 'tier' must be one of {', '.join(TIERS)} (or null)")
    return raw


def merge_licence(base: Licence | None, override: dict[str, Any], where: str) -> Licence | None:
    """``base`` with the keys in ``override`` replaced, checked as a whole."""
    merged = {**(licence_json(base) if base else {}), **override}
    return parse_licence(merged, where)


def _core_version() -> str:
    try:
        return version("occiptera-cv-core")
    except PackageNotFoundError:
        return "unknown"


def _model_and_family(model_id: str):
    from cvf_core.domain.catalog import load_catalog
    from cvf_core.domain.training_contract import load_training_contract

    model = load_catalog().training_model(model_id)
    if model is None:
        raise ValueError(f"unknown training model {model_id!r}")
    family = load_training_contract().family(model.family)
    if family is None:
        raise ValueError(f"training model {model_id!r}: unknown family {model.family!r}")
    return model, family


def effective_licence(model_id: str) -> Licence | None:
    """The model's licence: its family's, with the keys the model overrides."""
    model, family = _model_and_family(model_id)
    if not model.licence:
        return family.licence
    return merge_licence(family.licence, model.licence, f"training model {model_id!r}")


def effective_tier(model_id: str) -> str:
    """``licensed`` when the family or the model says so, else ``free``."""
    model, family = _model_and_family(model_id)
    return "licensed" if "licensed" in (family.tier, model.tier) else "free"


def licence_files(model_id: str, run_id: str) -> dict[str, bytes]:
    """The files a completed run stores under ``models/licence/``: ``licence.json`` and one text per id."""
    from cvf_core.domain.training_contract import load_training_contract

    model, family = _model_and_family(model_id)
    licence = effective_licence(model_id)
    record = {
        "schema": 1, "runId": run_id, "modelId": model_id, "family": family.id, "tier": effective_tier(model_id),
        "licence": licence_json(licence) if licence else None,
        "contractVersion": load_training_contract().version, "coreVersion": _core_version(),
    }
    files = {"licence.json": (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")}
    available = bundled_texts()
    for text_id in licence.texts if licence else ():
        if text_id not in available:
            raise ValueError(f"licence text {text_id!r} is not bundled")
        files[f"{text_id}.txt"] = (LICENCE_DIR / f"{text_id}.txt").read_bytes()
    return files


def check_vocabulary(licence: Licence | None, obligation_ids: set[str], hosted_ids: set[str], where: str) -> None:
    """Every obligation and the hosted-use answer of ``licence`` has plain text in the contract's vocabularies."""
    if licence is None:
        return
    for needed in licence.obligations:
        if needed not in obligation_ids:
            raise ValueError(f"{where}: obligation {needed!r} has no text under 'obligations'")
    if licence.commercial_hosted_use not in hosted_ids:
        raise ValueError(f"{where}: hosted use has no text under 'hostedUse'")

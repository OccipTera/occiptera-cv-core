"""The training contract as one family sees it: its parameters, metrics, charts and views, tiles, best
and presets, without the bookkeeping fields that name other families. Used to prove that adding a
family leaves a detection run's contract exactly as it was."""

from __future__ import annotations

from typing import Any


def _plain(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k != "families"}


def _applies(entry: dict[str, Any], family: str) -> bool:
    return "families" not in entry or family in entry["families"]


def _document(entry: dict[str, Any], family: str) -> dict[str, Any]:
    """The document with the help that applies to ``family``; a ``helpFor`` aimed at other families is left out."""
    shown = {k: v for k, v in entry.items() if k != "helpFor"}
    for row in entry.get("helpFor", []):
        if family in row["families"]:
            shown["help"] = row["help"]
    return shown


def contract_for_family(doc: dict[str, Any], family: str) -> dict[str, Any]:
    """``doc`` is ``TrainingContract.as_json()``."""
    row = next(f for f in doc["families"] if f["id"] == family)
    params = [p for p in doc["parameters"] if family in p["families"]]
    supported = {p["id"] for p in params}
    charts = []
    for chart in doc["charts"]:
        if not _applies(chart, family):
            continue
        shown = _plain(chart)
        if "views" in chart:
            shown["views"] = [_plain(v) for v in chart["views"] if _applies(v, family)]
        charts.append(shown)
    presets = []
    for preset in doc["presets"]:
        values = {**preset["values"], **preset.get("overrides", {}).get(family, {})}
        presets.append({
            "id": preset["id"], "label": preset["label"], "help": preset["help"],
            "relativeTime": preset["relativeTime"], "default": preset["default"],
            "values": {k: v for k, v in values.items() if k in supported},
        })
    return {
        "family": {
            "id": row["id"], "label": row["label"], "help": row["help"], "licence": row["licence"], "tier": row["tier"],
            "artifact": row["artifact"], "exports": row["exports"], "evaluation": row.get("evaluation"),
        },
        "evaluation": doc.get("evaluation"),
        "obligations": doc["obligations"],
        "hostedUse": doc["hostedUse"],
        "parameters": [_plain(p) for p in params],
        "presets": presets,
        "metrics": [_plain(m) for m in doc["metrics"] if family in m["families"]],
        "best": row.get("best", doc["best"]),
        "charts": charts,
        "tiles": list(row.get("tiles", doc["tiles"])),
        "documents": [_document(d, family) for d in doc["documents"] if d["id"] in ("metrics-series", "confusion-matrix", "sample-predictions")],
    }

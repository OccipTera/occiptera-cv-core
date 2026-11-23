"""Reading a job's corrections (box overrides and exclusions) from its draft dataset.

Shared by the API, which edits the corrections, and by dataset-version builds, which freeze them.
Blocking storage calls: run them in a worker thread.
"""

from __future__ import annotations

import json
from typing import Any

from cvf_core.blob import keys
from cvf_core.domain.exclusions import Exclusions, parse_exclusions

OVERRIDES_KEY = "review/box_overrides.json"
EXCLUSIONS_KEY = "review/exclusions.json"


def _read_json(blob, container: str, key: str) -> Any:
    try:
        return json.loads(blob.download_bytes(container, key))
    except (FileNotFoundError, ValueError):
        return None


def exclusions_to_json(exclusions: Exclusions) -> dict[str, Any]:
    """The stored shape of exclusions (the inverse of ``parse_exclusions``)."""
    return {
        "ignoredFrames": sorted(exclusions.ignored_frames),
        "notVisible": {str(frame): sorted(ids) for frame, ids in sorted(exclusions.not_visible.items())},
    }


def read_corrections(blob, container: str, job_id: str) -> tuple[dict[str, dict[str, Any]], Exclusions]:
    overrides = _read_json(blob, container, keys.dataset_key(job_id, OVERRIDES_KEY))
    exclusions = _read_json(blob, container, keys.dataset_key(job_id, EXCLUSIONS_KEY))
    return (overrides if isinstance(overrides, dict) else {}), parse_exclusions(exclusions)

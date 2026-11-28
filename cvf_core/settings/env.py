"""Small helpers for reading typed values from the environment and the defaults files."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping


def load_json_defaults(path: Path) -> dict[str, Any]:
    """Read a committed defaults file (best-effort; missing or invalid -> empty)."""
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def _get(name: str) -> str | None:
    """The variable after the profile files and the store were merged into the environment (``source.py``)."""
    from cvf_core.settings.source import ensure_settings_sources

    ensure_settings_sources()
    return os.environ.get(name)


def env_str(name: str, default: str) -> str:
    value = _get(name)
    return value if value not in (None, "") else default


def env_int(name: str, default: int) -> int:
    raw = _get(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from None


def env_bool(name: str, default: bool) -> bool:
    raw = _get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def section(defaults: Mapping[str, Any] | None, name: str) -> dict[str, Any]:
    """One section of a parsed defaults file, or an empty dict."""
    value = (defaults or {}).get(name, {})
    return dict(value) if isinstance(value, dict) else {}

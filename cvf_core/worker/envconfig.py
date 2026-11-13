"""Lightweight environment parsing shared by the worker services.

Kept free of heavy imports (no torch) so the service wrappers can use it.
"""

from __future__ import annotations

import os
from pathlib import Path

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def env_flag(name: str, default: bool) -> bool:
    """Parse a boolean env var strictly: unset/empty -> ``default``;
    unknown text raises instead of silently counting as true."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean, got {raw!r}")


def jobs_dir() -> Path:
    """The shared queue directory (same default for every worker service)."""
    return Path(os.environ.get("TRACKING_JOBS_DIR", "/opt/tracking_jobs"))

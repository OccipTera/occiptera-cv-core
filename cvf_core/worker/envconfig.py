"""Lightweight environment parsing shared by the worker services.

Kept free of heavy imports (no torch) so the service wrappers can use it.
"""

from __future__ import annotations

import os

_TRUE = {"1", "true", "yes", "on"}


def _get(name: str) -> str | None:
    """The variable after the profile files and the store were merged into the environment (``cvf_core/settings/source.py``)."""
    from cvf_core.settings.source import ensure_settings_sources

    ensure_settings_sources()
    return os.environ.get(name)
_FALSE = {"0", "false", "no", "off"}


def env_flag(name: str, default: bool) -> bool:
    """Parse a boolean env var strictly: unset/empty -> ``default``;
    unknown text raises instead of silently counting as true."""
    raw = _get(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValueError(f"Environment variable {name} must be a boolean, got {raw!r}")


def child_env(**extra: str) -> dict[str, str]:
    """The environment for a child process, plus ``extra`` settings."""
    return {**os.environ, **extra}


def set_env(name: str, value: str) -> None:
    """Set a variable for this process and the code that reads it later (assigned mode maps its folders this way)."""
    os.environ[name] = value


def env_str(name: str, default: str = "") -> str:
    """A string setting; unset or blank gives ``default``."""
    raw = _get(name)
    return default if raw is None or raw.strip() == "" else raw.strip()


def env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    """An integer setting that fails naming the variable instead of defaulting silently."""
    raw = _get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be at least {minimum}, got {value}")
    return value


def env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = _get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from None
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be at least {minimum}, got {value}")
    return value


def env_list(name: str, default: str) -> list[str]:
    """A comma-separated list with blanks dropped."""
    return [item.strip() for item in env_str(name, default).split(",") if item.strip()]


def worker_mode() -> str:
    """``loop`` (keep polling), ``single`` (handle one message and exit) or ``assigned`` (run the one attempt a connector gave us)."""
    mode = env_str("WORKER_MODE", "loop").lower()
    if mode not in {"loop", "single", "assigned"}:
        raise ValueError(f"Environment variable WORKER_MODE must be 'loop', 'single' or 'assigned', got {mode!r}")
    return mode

"""A worker's "I am alive" file, for the container health check.

The runner touches the file every time it polls the queue and every time it sends a heartbeat for a running job, so
a worker that is idle or busy for hours keeps it fresh, while one that is stuck stops touching it. The container's
health check runs ``python -m cvf_core.worker.liveness`` and fails when the file is missing or older than ``--max-age``.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

from cvf_core.worker.envconfig import env_str


def liveness_path() -> Path:
    return Path(env_str("WORKER_LIVENESS_FILE", str(Path(tempfile.gettempdir()) / "cvf-worker-alive")))


def touch(path: Path | None = None) -> None:
    """Record that the worker is alive. Never raises: health reporting must not stop a job."""
    target = path or liveness_path()
    try:
        target.touch(exist_ok=True)
        os.utime(target, None)
    except OSError:
        pass


def age_seconds(path: Path | None = None, now: float | None = None) -> float | None:
    """Seconds since the file was touched, or ``None`` when it does not exist."""
    target = path or liveness_path()
    try:
        return (now if now is not None else time.time()) - target.stat().st_mtime
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Exit 0 if the worker touched its liveness file recently.")
    parser.add_argument("--max-age", type=float, default=180.0, help="seconds")
    args = parser.parse_args(argv)
    age = age_seconds()
    if age is None or age > args.max_age:
        print(f"worker not alive (age: {age})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

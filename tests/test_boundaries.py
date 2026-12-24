"""The core package stands alone: it never imports the API or a worker service."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "cvf_core"
FORBIDDEN = ("occiplab_api", "foundry_api", "media_worker", "tracking_worker", "training_worker")


def _imported_modules(path: Path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module


def test_core_does_not_import_the_api_or_a_worker_service():
    offenders = []
    for path in ROOT.rglob("*.py"):
        for module in _imported_modules(path):
            if module.split(".")[0] in FORBIDDEN:
                offenders.append(f"{path.relative_to(ROOT.parent)} imports {module}")
    assert not offenders, "\n".join(sorted(offenders))


def test_only_the_settings_modules_read_the_environment():
    allowed = {"settings/env.py", "settings/show.py", "settings/source.py", "settings/storage.py", "settings/tunables.py", "worker/envconfig.py"}
    offenders = []
    for path in ROOT.rglob("*.py"):
        relative = path.relative_to(ROOT).as_posix()
        if relative in allowed or "tests" in path.parts:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if ("os.environ" in line or "os.getenv" in line) and not line.lstrip().startswith("#"):
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "Read settings through the settings modules instead:\n" + "\n".join(offenders)

"""How a worker starts one of its own child programs (the model scripts) so it works from source and from a compiled runtime bundle.

A worker's heavy steps run in a child process: ``python <script>.py ...``. In a runtime bundle on a user's machine the worker's own code is
compiled to native modules and there is no ``.py`` file to run, and ``python -m package.module`` cannot run a compiled module either (it has no
code object to execute). A compiled module can only be imported, so the child is started as ``python -c "import package.module as m; m.main()"``.
Arguments land in ``sys.argv`` at the same positions as with a script (``sys.argv[0]`` is the placeholder ``-c``), so a child reads them the
same way. The child module must define ``main()``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_MODULE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")


def child_command(module: str, script: Path | str, *args: str) -> list[str]:
    """The command that runs a child: the script file when it exists (the container image, a developer's checkout), otherwise the module's
    ``main()`` by import (a compiled bundle). ``module`` is a dotted module name, never anything else: it is put into a ``-c`` program."""
    if not _MODULE.fullmatch(module):
        raise ValueError(f"not a module name: {module!r}")
    if Path(script).is_file():
        return [sys.executable, str(script), *args]
    return [sys.executable, "-c", f"import {module} as m; m.main()", *args]

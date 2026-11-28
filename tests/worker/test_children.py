"""Starting a child from source and from a compiled bundle."""

from __future__ import annotations

import subprocess
import sys

import pytest

from cvf_core.worker.children import child_command


def test_an_existing_script_is_run_as_a_file(tmp_path):
    script = tmp_path / "child.py"
    script.write_text("print('x')", encoding="utf-8")
    assert child_command("pkg.child", script, "a", "b") == [sys.executable, str(script), "a", "b"]


def test_a_missing_script_runs_the_modules_main_by_import(tmp_path):
    command = child_command("pkg.child", tmp_path / "missing.py", "a")
    assert command[:2] == [sys.executable, "-c"]
    assert command[2] == "import pkg.child as m; m.main()"
    assert command[3:] == ["a"]


@pytest.mark.parametrize("bad", ["", "pkg.child; import os", "pkg..child", "pkg/child", "1pkg", "pkg.child\n"])
def test_a_module_name_that_is_not_one_is_refused(bad, tmp_path):
    with pytest.raises(ValueError):
        child_command(bad, tmp_path / "missing.py")


def test_the_import_form_really_runs_a_module_that_cannot_be_run_as_a_file(tmp_path):
    package = tmp_path / "demo_child_pkg"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "child.py").write_text("import sys\n\ndef main():\n    print('args', sys.argv[1:])\n", encoding="utf-8")
    command = child_command("demo_child_pkg.child", tmp_path / "missing.py", "one", "two")
    result = subprocess.run(command, capture_output=True, text=True, env={"PYTHONPATH": str(tmp_path)}, check=True)
    assert result.stdout.strip() == "args ['one', 'two']"

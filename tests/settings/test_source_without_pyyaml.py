"""A worker image that names no profile may not ship PyYAML: reading settings must not import it."""

import subprocess
import sys

PROGRAM = """
import sys
sys.modules["yaml"] = None  # importing it now raises ImportError
from cvf_core.settings import env_str, apply_settings_sources
from cvf_core.worker.envconfig import env_int
assert env_str("NO_SUCH_SETTING", "x") == "x"
assert env_int("NO_SUCH_NUMBER", 3) == 3
assert apply_settings_sources({}).origins == {}
"""


def test_reading_settings_without_a_profile_does_not_import_pyyaml():
    done = subprocess.run([sys.executable, "-c", PROGRAM], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr

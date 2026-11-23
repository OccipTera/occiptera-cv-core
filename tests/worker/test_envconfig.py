import pytest

from cvf_core.worker.envconfig import env_flag


def test_env_flag_parses_booleans_strictly(monkeypatch):
    monkeypatch.delenv("X_FLAG", raising=False)
    assert env_flag("X_FLAG", True) is True
    for value, expected in (("0", False), ("no", False), ("OFF", False), ("1", True), ("Yes", True)):
        monkeypatch.setenv("X_FLAG", value)
        assert env_flag("X_FLAG", not expected) is expected
    monkeypatch.setenv("X_FLAG", "maybe")
    with pytest.raises(ValueError):
        env_flag("X_FLAG", True)


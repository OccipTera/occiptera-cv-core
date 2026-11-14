import pytest

from workers.envconfig import env_flag, jobs_dir


def test_env_flag_parses_booleans_strictly(monkeypatch):
    monkeypatch.delenv("X_FLAG", raising=False)
    assert env_flag("X_FLAG", True) is True
    for value, expected in (("0", False), ("no", False), ("OFF", False), ("1", True), ("Yes", True)):
        monkeypatch.setenv("X_FLAG", value)
        assert env_flag("X_FLAG", not expected) is expected
    monkeypatch.setenv("X_FLAG", "maybe")
    with pytest.raises(ValueError):
        env_flag("X_FLAG", True)


def test_jobs_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv("TRACKING_JOBS_DIR", str(tmp_path))
    assert jobs_dir() == tmp_path

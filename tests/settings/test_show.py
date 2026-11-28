"""The settings.show command: the summary line, the table, masked secrets and the error path."""

import pytest
import yaml

from cvf_core.settings import source
from cvf_core.settings.show import main
from cvf_core.settings.source import StoreItem


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in ("CVF_PROFILE", "CVF_CONFIG_DIR", "CVF_CONFIG_OVERLAYS", "CVF_SETTINGS_LOADED",
                 "APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL", "APP_CONFIG_CACHE_SECONDS", "WORKER_MODE",
                 "JOBS_PAGE_DEFAULT", "REDIS_PASSWORD"):
        monkeypatch.delenv(name, raising=False)


def write_profile(folder, name, mapping):
    (folder / name).write_text(yaml.safe_dump(mapping), encoding="utf-8")


def test_show_prints_the_summary_and_a_row_per_key(tmp_path, capsys, monkeypatch):
    write_profile(tmp_path, "local.yaml", {"JOBS_PAGE_DEFAULT": 7, "BLOB_VIDEO_CONTAINER": "source-videos"})
    monkeypatch.setenv("JOBS_PAGE_DEFAULT", "9")
    exit_code = main(["--profile", "local", "--config-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert out.splitlines()[0] == (
        "settings: profile=local files=local.yaml appconfig=none keys=2 env-overrides=1"
    )
    lines = out.splitlines()
    assert lines[1] == "KEY                   ORIGIN           VALUE"
    assert lines[2] == "BLOB_VIDEO_CONTAINER  file:local.yaml  source-videos"
    assert lines[3] == "JOBS_PAGE_DEFAULT     env              9"


def test_show_masks_a_store_secret_and_reveal_prints_it(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(source, "read_store", lambda endpoint, label: [StoreItem("REDIS_PASSWORD", secret_uri="https://vault/secrets/redis")])
    monkeypatch.setattr(source, "read_secret", lambda uri: "hunter2")
    monkeypatch.setenv("APP_CONFIG_ENDPOINT", "https://store")
    monkeypatch.setenv("APP_CONFIG_LABEL", "dev")
    exit_code = main([])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "REDIS_PASSWORD  appconfig:dev  ***" in out
    assert "hunter2" not in out
    capsys.readouterr()
    assert main(["--reveal"]) == 0
    assert "REDIS_PASSWORD  appconfig:dev  hunter2" in capsys.readouterr().out


def test_show_exits_one_with_only_the_message_on_a_missing_profile(tmp_path, capsys, monkeypatch):
    exit_code = main(["--profile", "ghost", "--config-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert exit_code == 1
    assert out.strip() == "CVF_PROFILE=ghost but " + str(tmp_path / "ghost.yaml") + " does not exist"
    assert "Traceback" not in out

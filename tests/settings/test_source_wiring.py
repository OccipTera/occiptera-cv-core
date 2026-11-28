"""The loaders and the worker's envconfig read the merged sources through the real os.environ."""

import os

import pytest
import yaml

from cvf_core.settings import load_blob_settings
from cvf_core.settings.source import reset_settings_sources
from cvf_core.settings.tunables import load_tunables
from cvf_core.worker import envconfig

AZURITE = "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=byNt;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"


@pytest.fixture
def profile(tmp_path, monkeypatch):
    # The module's cached report and the values it injected must not leak between tests.
    reset_settings_sources()
    yield tmp_path
    reset_settings_sources()


def write_profile(folder):
    (folder / "dev.yaml").write_text(yaml.safe_dump({
        "JOBS_PAGE_DEFAULT": 7,
        "AZURE_BLOB_ACCOUNT_URL": "http://127.0.0.1:10000/devstoreaccount1",
        "AZURE_BLOB_CONNECTION_STRING": AZURITE,
    }), encoding="utf-8")


def test_the_loaders_and_envconfig_read_the_profile_values(profile, monkeypatch):
    write_profile(profile)
    monkeypatch.setenv("CVF_PROFILE", "dev")
    monkeypatch.setenv("CVF_CONFIG_DIR", str(profile))
    assert load_tunables().jobs_page_default == 7
    assert load_blob_settings().account_url == "http://127.0.0.1:10000/devstoreaccount1"
    assert envconfig.env_str("AZURE_BLOB_ACCOUNT_URL") == "http://127.0.0.1:10000/devstoreaccount1"
    child = envconfig.child_env()
    assert child["AZURE_BLOB_ACCOUNT_URL"] == "http://127.0.0.1:10000/devstoreaccount1"
    assert child["CVF_SETTINGS_LOADED"] == "1"


def test_reset_takes_the_profile_values_back_out_of_the_environment(profile, monkeypatch):
    write_profile(profile)
    monkeypatch.setenv("CVF_PROFILE", "dev")
    monkeypatch.setenv("CVF_CONFIG_DIR", str(profile))
    load_tunables()
    assert os.environ["JOBS_PAGE_DEFAULT"] == "7"
    reset_settings_sources()
    assert "JOBS_PAGE_DEFAULT" not in os.environ
    assert "CVF_SETTINGS_LOADED" not in os.environ

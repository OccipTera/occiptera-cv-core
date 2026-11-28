"""The loaders and the worker's envconfig read the merged sources through the real os.environ."""

import json
import os

import pytest

from cvf_core.settings import load_blob_settings
from cvf_core.settings.source import register_service, reset_settings_sources
from cvf_core.settings.tunables import load_tunables
from cvf_core.worker import envconfig

AZURITE = "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=byNt;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"


@pytest.fixture
def service(tmp_path, monkeypatch):
    # The module's cached report, the registered file and the values they injected must not leak between tests.
    reset_settings_sources()
    for name in ("CVF_SETTINGS_LOADED", "CVF_SETTINGS_FILE", "APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL",
                 "APP_CONFIG_CACHE_SECONDS", "WORKER_MODE", "JOBS_PAGE_DEFAULT", "AZURE_BLOB_ACCOUNT_URL",
                 "AZURE_BLOB_CONNECTION_STRING"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "appsettings.json").write_text(json.dumps({
        "appConfig": {"endpoint": "", "label": "api"},
        "settings": {
            "JOBS_PAGE_DEFAULT": 7,
            "AZURE_BLOB_ACCOUNT_URL": "http://127.0.0.1:10000/devstoreaccount1",
            "AZURE_BLOB_CONNECTION_STRING": AZURITE,
        },
    }), encoding="utf-8")
    register_service(tmp_path / "appsettings.json")
    yield tmp_path
    reset_settings_sources()


def test_the_loaders_and_envconfig_read_the_defaults_file_values(service):
    assert load_tunables().jobs_page_default == 7
    assert load_blob_settings().account_url == "http://127.0.0.1:10000/devstoreaccount1"
    assert envconfig.env_str("AZURE_BLOB_ACCOUNT_URL") == "http://127.0.0.1:10000/devstoreaccount1"
    child = envconfig.child_env()
    assert child["AZURE_BLOB_ACCOUNT_URL"] == "http://127.0.0.1:10000/devstoreaccount1"
    assert child["CVF_SETTINGS_LOADED"] == "1"


def test_reset_takes_the_defaults_file_values_back_out_of_the_environment(service):
    load_tunables()
    assert os.environ["JOBS_PAGE_DEFAULT"] == "7"
    reset_settings_sources()
    assert "JOBS_PAGE_DEFAULT" not in os.environ
    assert "CVF_SETTINGS_LOADED" not in os.environ


def test_an_environment_value_set_before_the_first_read_wins(service, monkeypatch):
    monkeypatch.setenv("JOBS_PAGE_DEFAULT", "11")
    assert load_tunables().jobs_page_default == 11

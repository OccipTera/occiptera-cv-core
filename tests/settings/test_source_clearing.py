"""The store can clear a default of the settings file with an empty value, but cannot carry a secret as a plain value."""

import json

import pytest

from cvf_core.settings.source import SettingsSourceError, StoreItem, apply_settings_sources

AZURITE = "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=abc;"


def defaults(tmp_path):
    path = tmp_path / "appsettings.json"
    body = {"settings": {"AZURE_QUEUE_CONNECTION_STRING": AZURITE}}
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_an_empty_store_value_clears_a_file_default(tmp_path):
    env = {"APP_CONFIG_ENDPOINT": "https://s.azconfig.io"}
    apply_settings_sources(env, reader=lambda *_: [StoreItem("AZURE_QUEUE_CONNECTION_STRING", "")], defaults_file=defaults(tmp_path), label="api")
    assert env["AZURE_QUEUE_CONNECTION_STRING"] == ""


def test_a_non_empty_secret_in_the_store_is_still_refused(tmp_path):
    with pytest.raises(SettingsSourceError, match="Key Vault"):
        apply_settings_sources({"APP_CONFIG_ENDPOINT": "https://s.azconfig.io"}, reader=lambda *_: [StoreItem("AZURE_QUEUE_CONNECTION_STRING", "x")], defaults_file=defaults(tmp_path), label="api")

"""The worker's settings: blob and scratch directory only, no API configuration."""

import pytest

from cvf_core.settings import load_blob_settings, load_worker_settings


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in ("AZURE_BLOB_AUTH_MODE", "AZURE_BLOB_ACCOUNT_URL", "AUTH_REQUIRE_PRODUCTION", "UPLOAD_DIR",
                 "BLOB_VIDEO_CONTAINER", "AUTH_MODE", "CORS_ORIGINS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")


def test_a_worker_needs_no_table_or_auth_configuration(monkeypatch):
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.setenv("AUTH_MODE", "oidc")  # would make the API settings demand an issuer; a worker ignores it
    settings = load_worker_settings()
    assert settings.blob.video_container == "source-videos"
    assert settings.upload_dir == "/opt/uploads"


def test_environment_overrides_the_built_in_defaults(monkeypatch):
    monkeypatch.setenv("BLOB_VIDEO_CONTAINER", "videos-x")
    monkeypatch.setenv("UPLOAD_DIR", "/scratch")
    settings = load_worker_settings()
    assert settings.blob.video_container == "videos-x"
    assert settings.upload_dir == "/scratch"


def test_a_file_can_override_one_default_and_keep_the_rest():
    blob = load_blob_settings({"blob": {"videoContainer": "from-file"}})
    assert blob.video_container == "from-file"
    assert blob.dataset_container == "tracking-datasets"


def test_production_refuses_a_connection_string(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRE_PRODUCTION", "true")
    with pytest.raises(ValueError, match="managed identity"):
        load_worker_settings()


def test_production_accepts_managed_identity(monkeypatch):
    monkeypatch.setenv("AUTH_REQUIRE_PRODUCTION", "true")
    monkeypatch.setenv("AZURE_BLOB_AUTH_MODE", "managed_identity")
    assert load_worker_settings().blob.auth_mode == "managed_identity"

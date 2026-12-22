"""The per-service settings sources: the defaults file, the App Configuration store and the process environment."""

import json
import os
import time

import pytest
from azure.core.exceptions import ClientAuthenticationError, HttpResponseError, ServiceRequestError

from cvf_core.settings import source
from cvf_core.settings.source import (
    BOOTSTRAP_KEYS,
    PROCESS_KEYS,
    SettingsSourceError,
    SourceReport,
    StoreItem,
    apply_settings_sources,
    describe,
    read_defaults,
    reset_settings_sources,
    store_values,
)

AZURITE = "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=byNt;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"


def write_file(folder, mapping):
    (folder / "appsettings.json").write_text(json.dumps(mapping), encoding="utf-8")


def store_reader(items):
    def reader(endpoint, label):
        return list(items)

    return reader


def boom_reader(endpoint, label):
    raise AssertionError("the store must not be read")


def boom_secret(uri):
    raise AssertionError("no secret may be read")


# -- nothing named, nothing happens -----------------------------------------------------------------------------


def test_no_file_and_no_store_changes_nothing():
    env = {"PATH": "/bin"}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert report == SourceReport()
    assert env == {"PATH": "/bin"}
    assert "CVF_SETTINGS_LOADED" not in env


# -- the defaults file --------------------------------------------------------------------------------------------


def test_a_defaults_file_gives_its_settings(tmp_path):
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": 20}})
    assert read_defaults(tmp_path / "appsettings.json") == {"JOBS_PAGE_DEFAULT": "20"}


def test_a_null_in_a_defaults_file_skips_the_key(tmp_path):
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": None, "AUTH_MODE": "disabled"}})
    settings = read_defaults(tmp_path / "appsettings.json")
    assert settings == {"AUTH_MODE": "disabled"}


def test_a_bool_a_number_and_a_list_become_environment_strings(tmp_path):
    write_file(tmp_path, {"settings": {"FLAG": True, "OFF": False, "COUNT": 3, "RATIO": 0.5, "CODECS": ["h264", "hevc"]}})
    settings = read_defaults(tmp_path / "appsettings.json")
    assert settings == {"FLAG": "true", "OFF": "false", "COUNT": "3", "RATIO": "0.5", "CODECS": "h264,hevc"}


def test_an_unknown_top_level_key_is_rejected(tmp_path):
    write_file(tmp_path, {"settings": {}, "extra": {}})
    with pytest.raises(SettingsSourceError, match="unknown top-level keys"):
        read_defaults(tmp_path / "appsettings.json")


def test_an_app_config_section_in_the_file_is_rejected(tmp_path):
    write_file(tmp_path, {"appConfig": {"endpoint": "", "label": "api"}, "settings": {}})
    with pytest.raises(SettingsSourceError, match="APP_CONFIG_ENDPOINT"):
        read_defaults(tmp_path / "appsettings.json")


def test_a_non_object_file_is_rejected(tmp_path):
    (tmp_path / "appsettings.json").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(SettingsSourceError, match="must be an object"):
        read_defaults(tmp_path / "appsettings.json")


def test_invalid_json_is_rejected(tmp_path):
    (tmp_path / "appsettings.json").write_text("{", encoding="utf-8")
    with pytest.raises(SettingsSourceError, match="not valid JSON"):
        read_defaults(tmp_path / "appsettings.json")


def test_a_lower_case_name_is_rejected(tmp_path):
    write_file(tmp_path, {"settings": {"jobs_page_default": 1}})
    with pytest.raises(SettingsSourceError, match="not a setting name"):
        read_defaults(tmp_path / "appsettings.json")


@pytest.mark.parametrize("key", ["APP_CONFIG_ENDPOINT", "CVF_SETTINGS_FILE", "AZURE_CLIENT_SECRET"])
def test_a_bootstrap_key_in_the_file_is_rejected(tmp_path, key):
    assert key in BOOTSTRAP_KEYS
    write_file(tmp_path, {"settings": {key: "x"}})
    with pytest.raises(SettingsSourceError, match="is not a setting of the service"):
        read_defaults(tmp_path / "appsettings.json")


@pytest.mark.parametrize("key", ["WORKER_MODE", "WORKER_QUEUES", "API_PORT", "OCCIPLAB_JOB_ID", "OCCIPLAB_RUN_DIR", "OCCIPLAB_MODEL_DIR"])
def test_a_process_key_in_the_file_is_rejected(tmp_path, key):
    assert key in PROCESS_KEYS
    write_file(tmp_path, {"settings": {key: "x"}})
    with pytest.raises(SettingsSourceError, match="is not a setting of the service"):
        read_defaults(tmp_path / "appsettings.json")


@pytest.mark.parametrize("name", ["WORKER_SHARED_SECRET", "REDIS_PASSWORD", "RUN_TOKEN_SIGNING_KEY"])
def test_a_secret_key_in_a_defaults_file_is_rejected(tmp_path, name):
    write_file(tmp_path, {"settings": {name: "hunter2"}})
    with pytest.raises(SettingsSourceError, match="is a secret and must not be in a settings file"):
        read_defaults(tmp_path / "appsettings.json")


def test_an_azurite_connection_string_in_a_defaults_file_is_accepted(tmp_path):
    write_file(tmp_path, {"settings": {"AZURE_BLOB_CONNECTION_STRING": AZURITE}})
    settings = read_defaults(tmp_path / "appsettings.json")
    assert settings["AZURE_BLOB_CONNECTION_STRING"] == AZURITE


# -- precedence ----------------------------------------------------------------------------------------------------


def test_the_environment_beats_the_store_beats_the_file_and_the_origin_says_which(tmp_path):
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": 20, "BLOB_VIDEO_CONTAINER": "file"}})
    items = [StoreItem("BLOB_VIDEO_CONTAINER", "store"), StoreItem("JOBS_PAGE_DEFAULT", "99")]
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "api", "JOBS_PAGE_DEFAULT": "7"}
    report = apply_settings_sources(
        env, reader=store_reader(items), secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json",
    )
    assert env["JOBS_PAGE_DEFAULT"] == "7"
    assert report.origins["JOBS_PAGE_DEFAULT"] == "env"
    assert env["BLOB_VIDEO_CONTAINER"] == "store"
    assert report.origins["BLOB_VIDEO_CONTAINER"] == "appconfig:api"


def test_an_empty_environment_value_counts_as_unset(tmp_path):
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": 20}})
    env = {"JOBS_PAGE_DEFAULT": ""}
    report = apply_settings_sources(
        env, reader=boom_reader, secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json",
    )
    assert env["JOBS_PAGE_DEFAULT"] == "20"
    assert report.origins["JOBS_PAGE_DEFAULT"] == "file:appsettings.json"
    assert "JOBS_PAGE_DEFAULT" in report.injected


def test_a_store_labelled_key_beats_the_store_shared_key():
    # read_store lists the shared keys first and the labelled ones second; the merge keeps the last value.
    values, _ = store_values(
        "https://store", "api",
        reader=store_reader([StoreItem("BLOB_VIDEO_CONTAINER", "shared"), StoreItem("BLOB_VIDEO_CONTAINER", "labelled")]),
    )
    assert values == {"BLOB_VIDEO_CONTAINER": "labelled"}


def test_the_store_beats_the_file_for_a_shared_key(tmp_path):
    write_file(tmp_path, {"settings": {"BLOB_VIDEO_CONTAINER": "file"}})
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "api"}
    report = apply_settings_sources(
        env, reader=store_reader([StoreItem("BLOB_VIDEO_CONTAINER", "store")]), secret_reader=boom_secret,
        defaults_file=tmp_path / "appsettings.json",
    )
    assert env["BLOB_VIDEO_CONTAINER"] == "store"
    assert report.origins["BLOB_VIDEO_CONTAINER"] == "appconfig:api"


# -- the store's bootstrap values ----------------------------------------------------------------------------------


def test_the_environment_label_beats_the_services_own_label(tmp_path):
    write_file(tmp_path, {"settings": {}})
    env = {"APP_CONFIG_ENDPOINT": "https://env-store", "APP_CONFIG_LABEL": "env-label"}
    report = apply_settings_sources(
        env, reader=store_reader([]), secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json", label="api",
    )
    assert report.endpoint == "https://env-store"
    assert report.label == "env-label"


def test_a_blank_environment_label_falls_back_to_the_services_label_and_a_blank_endpoint_means_no_store(tmp_path):
    write_file(tmp_path, {"settings": {}})
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": ""}
    report = apply_settings_sources(
        env, reader=store_reader([]), secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json", label="api",
    )
    assert report.label == "api"
    blank = apply_settings_sources(
        {"APP_CONFIG_ENDPOINT": "  "}, reader=boom_reader, secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json", label="api",
    )
    assert blank.endpoint == ""


def test_cvf_settings_file_replaces_the_registered_file(tmp_path):
    reset_settings_sources()
    try:
        write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": 20}})
        (tmp_path / "other.json").write_text(json.dumps({"settings": {"JOBS_PAGE_DEFAULT": 5}}), encoding="utf-8")
        source.register_service(tmp_path / "appsettings.json")
        env = {"CVF_SETTINGS_FILE": str(tmp_path / "other.json")}
        report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
        assert report.file == "other.json"
        assert env["JOBS_PAGE_DEFAULT"] == "5"
    finally:
        reset_settings_sources()


def test_an_endpoint_with_no_valid_label_raises():
    env = {"APP_CONFIG_ENDPOINT": "https://store"}
    with pytest.raises(SettingsSourceError, match="lower-case letters, digits and dashes"):
        apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)


def test_an_invalid_label_is_rejected():
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "API"}
    with pytest.raises(SettingsSourceError, match="lower-case letters, digits and dashes"):
        apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)


def test_a_file_and_no_endpoint_uses_the_file_without_a_store_call(tmp_path):
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": 20}})
    env = {}
    report = apply_settings_sources(
        env, reader=boom_reader, secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json",
    )
    assert report.endpoint == ""
    assert env["JOBS_PAGE_DEFAULT"] == "20"
    assert "CVF_SETTINGS_LOADED" in env


def test_a_non_numeric_cache_time_is_rejected(tmp_path):
    write_file(tmp_path, {"settings": {}})
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_CACHE_SECONDS": "soon"}
    with pytest.raises(SettingsSourceError, match="APP_CONFIG_CACHE_SECONDS must be a number of seconds"):
        apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json", label="api")


# -- secrets in the store ------------------------------------------------------------------------------------------


def test_a_plain_secret_value_in_the_store_is_rejected():
    with pytest.raises(SettingsSourceError, match="holds a secret as a plain value"):
        store_values("https://store", "api", reader=store_reader([StoreItem("REDIS_PASSWORD", "hunter2")]))


def test_a_key_vault_reference_goes_through_the_secret_reader():
    values, cached = store_values(
        "https://store", "api",
        reader=store_reader([StoreItem("REDIS_PASSWORD", secret_uri="https://vault/secrets/redis")]),
        secret_reader=lambda uri: "from-vault",
    )
    assert values == {"REDIS_PASSWORD": "from-vault"}
    assert cached is False


@pytest.mark.parametrize("key", ["APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL", "AZURE_CLIENT_SECRET", "CVF_SETTINGS_FILE"])
def test_the_store_may_not_hold_a_bootstrap_key(key):
    assert key in BOOTSTRAP_KEYS
    with pytest.raises(SettingsSourceError, match="must not be in the store"):
        store_values("https://store", "api", reader=store_reader([StoreItem(key, "x")]))


@pytest.mark.parametrize("key", ["WORKER_MODE", "WORKER_QUEUES", "API_PORT", "OCCIPLAB_JOB_ID", "OCCIPLAB_WORKER_ID", "OCCIPLAB_RUN_DIR", "OCCIPLAB_MODEL_DIR"])
def test_the_store_may_not_hold_a_process_key(key):
    assert key in PROCESS_KEYS
    with pytest.raises(SettingsSourceError, match="must not be in the store"):
        store_values("https://store", "api", reader=store_reader([StoreItem(key, "x")]))


# -- assigned mode and inheritance -----------------------------------------------------------------------------------


def test_assigned_mode_in_the_environment_reads_no_file_and_no_store(tmp_path):
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": 20}})
    env = {"WORKER_MODE": "assigned"}
    report = apply_settings_sources(
        env, reader=boom_reader, secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json",
    )
    assert report == SourceReport()
    assert "JOBS_PAGE_DEFAULT" not in env
    assert "CVF_SETTINGS_LOADED" not in env


def test_a_process_started_with_the_marker_inherits_and_reads_nothing(tmp_path):
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": 20}})
    env = {"CVF_SETTINGS_LOADED": "1"}
    report = apply_settings_sources(
        env, reader=boom_reader, secret_reader=boom_secret, defaults_file=tmp_path / "appsettings.json",
    )
    assert report.inherited is True
    assert report.summary() == "settings: inherited from the parent process"
    assert "JOBS_PAGE_DEFAULT" not in env


# -- the local cache -------------------------------------------------------------------------------------------------


def test_a_second_load_within_the_cache_window_does_not_read_the_store(tmp_path, monkeypatch):
    monkeypatch.setenv("CVF_CACHE_DIR", str(tmp_path / "cache"))
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "api", "APP_CONFIG_CACHE_SECONDS": "600"}
    first = apply_settings_sources(
        dict(env), reader=store_reader([StoreItem("JOBS_PAGE_DEFAULT", "42")]), secret_reader=boom_secret,
    )
    assert first.cached is False
    second = apply_settings_sources(dict(env), reader=boom_reader, secret_reader=boom_secret)
    assert second.cached is True


def test_the_cache_file_never_holds_a_resolved_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("CVF_CACHE_DIR", str(tmp_path / "cache"))
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "api", "APP_CONFIG_CACHE_SECONDS": "600"}
    apply_settings_sources(
        env,
        reader=store_reader([StoreItem("REDIS_PASSWORD", secret_uri="https://vault/secrets/redis")]),
        secret_reader=lambda uri: "hunter2",
    )
    files = list((tmp_path / "cache").glob("*.json"))
    assert len(files) == 1
    body = files[0].read_text(encoding="utf-8")
    assert "hunter2" not in body
    assert "https://vault/secrets/redis" in body


def test_an_expired_cache_reads_the_store_again(tmp_path, monkeypatch):
    monkeypatch.setenv("CVF_CACHE_DIR", str(tmp_path / "cache"))
    env = {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "api", "APP_CONFIG_CACHE_SECONDS": "600"}
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    apply_settings_sources(dict(env), reader=store_reader([StoreItem("JOBS_PAGE_DEFAULT", "42")]), secret_reader=boom_secret)
    monkeypatch.setattr(time, "time", lambda: 1000.0 + 601.0)
    report = apply_settings_sources(
        dict(env), reader=store_reader([StoreItem("JOBS_PAGE_DEFAULT", "43")]), secret_reader=boom_secret,
    )
    assert report.cached is False


# -- store failure messages -------------------------------------------------------------------------------------------


class _Response:
    status_code = 403
    reason = "Forbidden"


def test_a_failed_login_says_to_run_az_login():
    error = source._store_failure("https://store", "api", ClientAuthenticationError("no token"))
    assert "az login" in str(error)


def test_a_forbidden_store_read_names_the_reader_role():
    error = source._store_failure("https://store", "api", HttpResponseError("nope", _Response()))
    assert "App Configuration Data Reader" in str(error)


def test_a_throttled_store_names_the_free_tier_limit():
    response = _Response()
    response.status_code = 429
    response.reason = "Too Many Requests"
    error = source._store_failure("https://store", "api", HttpResponseError("nope", response))
    assert "1,000" in str(error)


def test_an_unreachable_store_names_the_endpoint_variable():
    error = source._store_failure("https://store", "api", ServiceRequestError("connection refused"))
    assert "APP_CONFIG_ENDPOINT" in str(error)


# -- describe and reset ------------------------------------------------------------------------------------------------


def test_describe_masks_secrets_unless_revealed():
    report = SourceReport(origins={"REDIS_PASSWORD": "appconfig:api", "JOBS_PAGE_DEFAULT": "file:appsettings.json"})
    env = {"REDIS_PASSWORD": "hunter2", "JOBS_PAGE_DEFAULT": "20"}
    rows = describe(report, env)
    assert rows == [("JOBS_PAGE_DEFAULT", "file:appsettings.json", "20"), ("REDIS_PASSWORD", "appconfig:api", "***")]
    assert describe(report, env, reveal=True)[1][2] == "hunter2"


def test_describe_keeps_an_azurite_connection_string_unmasked():
    report = SourceReport(origins={"AZURE_BLOB_CONNECTION_STRING": "file:appsettings.json"})
    rows = describe(report, {"AZURE_BLOB_CONNECTION_STRING": AZURITE})
    assert rows[0][2] == AZURITE


def test_reset_takes_the_injected_values_back_out_and_forgets_the_load(tmp_path, monkeypatch):
    # A loader in another test may have left the module's cached report set; start clean.
    reset_settings_sources()
    write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": "7"}})
    monkeypatch.setenv("CVF_SETTINGS_FILE", str(tmp_path / "appsettings.json"))
    try:
        report = apply_settings_sources()
        assert "JOBS_PAGE_DEFAULT" in report.injected
        assert source.settings_report() is report
        reset_settings_sources()
        assert source.settings_report() is None
        assert "CVF_SETTINGS_LOADED" not in os.environ
        assert "JOBS_PAGE_DEFAULT" not in os.environ
    finally:
        reset_settings_sources()


def test_reset_forgets_the_registered_file(tmp_path):
    reset_settings_sources()
    try:
        write_file(tmp_path, {"settings": {"JOBS_PAGE_DEFAULT": "7"}})
        source.register_service(tmp_path / "appsettings.json")
        reset_settings_sources()
        env = {"PATH": "/bin"}
        report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
        assert report == SourceReport()
        assert "JOBS_PAGE_DEFAULT" not in env
    finally:
        reset_settings_sources()


def test_the_store_clients_do_not_retry_a_429():
    assert 429 not in source._FAIL_FAST["retry_on_status_codes"]
    assert source._FAIL_FAST["retry_total"] <= 2


def test_a_429_from_the_store_stops_the_start_with_the_quota_message():
    from azure.core.exceptions import HttpResponseError

    class Response:
        status_code = 429
        reason = "Too Many Requests"
        headers: dict = {}

        def text(self):
            return ""

    error = HttpResponseError(response=Response())
    assert "429" in str(source._store_failure("https://store", "api", error))

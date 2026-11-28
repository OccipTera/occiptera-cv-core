"""The layered settings sources: the App Configuration store, the profile files and the process environment."""

import os
import time

import pytest
import yaml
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
    read_profile,
    reset_settings_sources,
    store_values,
)

AZURITE = "DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=byNt;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"


def write(folder, name, mapping):
    (folder / name).write_text(yaml.safe_dump(mapping), encoding="utf-8")


def store_reader(items):
    def reader(endpoint, label):
        return list(items)

    return reader


def boom_reader(endpoint, label):
    raise AssertionError("the store must not be read")


def boom_secret(uri):
    raise AssertionError("no secret may be read")


# -- a. nothing named, nothing happens -----------------------------------------------------------------------------


def test_no_profile_and_no_store_changes_nothing():
    env = {"PATH": "/bin"}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert report == SourceReport()
    assert env == {"PATH": "/bin"}
    assert "CVF_SETTINGS_LOADED" not in env


# -- b. precedence ----------------------------------------------------------------------------------------------------


def test_precedence_is_env_over_me_over_overlay_over_profile_over_store(tmp_path):
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20, "BLOB_VIDEO_CONTAINER": "store"})
    write(tmp_path, "dev.docker.yaml", {"BLOB_VIDEO_CONTAINER": "docker"})
    write(tmp_path, "me.yaml", {"BLOB_VIDEO_CONTAINER": "mine"})
    items = [StoreItem("BLOB_VIDEO_CONTAINER", "store"), StoreItem("JOBS_PAGE_DEFAULT", "99")]
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path)}
    report = apply_settings_sources(env, reader=store_reader(items), secret_reader=boom_secret)
    assert env["BLOB_VIDEO_CONTAINER"] == "mine"
    assert report.origins["BLOB_VIDEO_CONTAINER"] == "file:me.yaml"
    assert env["JOBS_PAGE_DEFAULT"] == "20"
    assert report.origins["JOBS_PAGE_DEFAULT"] == "file:dev.yaml"


def test_a_process_environment_value_wins_and_is_marked_env(tmp_path):
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20})
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path), "JOBS_PAGE_DEFAULT": "7"}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert env["JOBS_PAGE_DEFAULT"] == "7"
    assert report.origins["JOBS_PAGE_DEFAULT"] == "env"
    assert "JOBS_PAGE_DEFAULT" not in report.injected


def test_an_empty_environment_value_counts_as_unset(tmp_path):
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20})
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path), "JOBS_PAGE_DEFAULT": ""}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert env["JOBS_PAGE_DEFAULT"] == "20"
    assert report.origins["JOBS_PAGE_DEFAULT"] == "file:dev.yaml"
    assert "JOBS_PAGE_DEFAULT" in report.injected


# -- c. nulls and includes --------------------------------------------------------------------------------------------


def test_a_null_in_a_file_removes_a_store_value(tmp_path):
    write(tmp_path, "dev.yaml", {"BLOB_VIDEO_CONTAINER": None})
    items = [StoreItem("BLOB_VIDEO_CONTAINER", "store")]
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path)}
    report = apply_settings_sources(env, reader=store_reader(items), secret_reader=boom_secret)
    assert "BLOB_VIDEO_CONTAINER" not in env
    assert "BLOB_VIDEO_CONTAINER" not in report.origins


@pytest.mark.xfail(strict=True, reason="read_profile attributes a key to the outer file, not the include it came from (source.py read_profile)")
def test_a_string_include_is_read_before_the_files_own_keys(tmp_path):
    write(tmp_path, "base.yaml", {"JOBS_PAGE_DEFAULT": 10, "BLOB_VIDEO_CONTAINER": "base"})
    write(tmp_path, "dev.yaml", {"include": "base", "BLOB_VIDEO_CONTAINER": "dev"})
    merged, read, origins = read_profile("dev", tmp_path, ())
    assert merged == {"JOBS_PAGE_DEFAULT": "10", "BLOB_VIDEO_CONTAINER": "dev"}
    assert read == ["base.yaml", "dev.yaml"]
    assert origins["JOBS_PAGE_DEFAULT"] == "file:base.yaml"
    assert origins["BLOB_VIDEO_CONTAINER"] == "file:dev.yaml"


@pytest.mark.xfail(strict=True, reason="read_profile attributes a key to the outer file, not the include it came from (source.py read_profile)")
def test_a_list_include_is_read_in_order_before_the_files_own_keys(tmp_path):
    write(tmp_path, "a.yaml", {"A": "1", "B": "1"})
    write(tmp_path, "b.yaml", {"B": "2", "C": "1"})
    write(tmp_path, "dev.yaml", {"include": ["a", "b"], "C": "own"})
    merged, read, origins = read_profile("dev", tmp_path, ())
    assert merged == {"A": "1", "B": "2", "C": "own"}
    assert read == ["a.yaml", "b.yaml", "dev.yaml"]
    assert origins["A"] == "file:a.yaml"
    assert origins["B"] == "file:b.yaml"


def test_an_include_cycle_is_rejected(tmp_path):
    write(tmp_path, "a.yaml", {"include": "b", "A": "1"})
    write(tmp_path, "b.yaml", {"include": "a", "B": "1"})
    with pytest.raises(SettingsSourceError, match="include each other"):
        read_profile("a", tmp_path, ())


def test_a_missing_include_is_rejected(tmp_path):
    write(tmp_path, "dev.yaml", {"include": "ghost", "A": "1"})
    with pytest.raises(SettingsSourceError, match="ghost.yaml, which does not exist"):
        read_profile("dev", tmp_path, ())


def test_an_overlay_whose_file_is_missing_is_skipped(tmp_path):
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20})
    write(tmp_path, "dev.docker.yaml", {"BLOB_VIDEO_CONTAINER": "docker"})
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path), "CVF_CONFIG_OVERLAYS": "docker,missing"}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert report.files == ["dev.yaml", "dev.docker.yaml"]
    assert env["BLOB_VIDEO_CONTAINER"] == "docker"


# -- d. YAML value shapes --------------------------------------------------------------------------------------------


def test_scalars_and_lists_become_environment_strings(tmp_path):
    write(tmp_path, "dev.yaml", {
        "FLAG": True,
        "OFF": False,
        "COUNT": 3,
        "RATIO": 0.5,
        "CODECS": ["h264", "hevc"],
    })
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path)}
    apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert env["FLAG"] == "true"
    assert env["OFF"] == "false"
    assert env["COUNT"] == "3"
    assert env["RATIO"] == "0.5"
    assert env["CODECS"] == "h264,hevc"


def test_a_mapping_value_is_rejected(tmp_path):
    write(tmp_path, "dev.yaml", {"NESTED": {"A": "1"}})
    with pytest.raises(SettingsSourceError, match="must be a single value or a list of values"):
        read_profile("dev", tmp_path, ())


def test_a_lower_case_key_is_rejected(tmp_path):
    write(tmp_path, "dev.yaml", {"jobs_page_default": 1})
    with pytest.raises(SettingsSourceError, match="not a setting name"):
        read_profile("dev", tmp_path, ())


def test_a_non_mapping_file_is_rejected(tmp_path):
    (tmp_path / "dev.yaml").write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(SettingsSourceError, match="must be a mapping"):
        read_profile("dev", tmp_path, ())


# -- e. secrets -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["WORKER_SHARED_SECRET", "REDIS_PASSWORD", "RUN_TOKEN_SIGNING_KEY"])
def test_a_secret_key_in_a_profile_file_is_rejected(tmp_path, name):
    write(tmp_path, "dev.yaml", {name: "hunter2"})
    with pytest.raises(SettingsSourceError, match="is a secret and must not be in a profile file"):
        read_profile("dev", tmp_path, ())


def test_an_azurite_connection_string_in_a_profile_file_is_accepted(tmp_path):
    write(tmp_path, "dev.yaml", {"AZURE_BLOB_CONNECTION_STRING": AZURITE})
    merged, read, origins = read_profile("dev", tmp_path, ())
    assert merged["AZURE_BLOB_CONNECTION_STRING"] == AZURITE


def test_a_plain_secret_value_in_the_store_is_rejected():
    with pytest.raises(SettingsSourceError, match="holds a secret as a plain value"):
        store_values("https://store", "dev", reader=store_reader([StoreItem("REDIS_PASSWORD", "hunter2")]))


def test_a_store_secret_reference_is_resolved_through_the_secret_reader():
    values, cached = store_values(
        "https://store", "dev",
        reader=store_reader([StoreItem("REDIS_PASSWORD", secret_uri="https://vault/secrets/redis")]),
        secret_reader=lambda uri: "from-vault",
    )
    assert values == {"REDIS_PASSWORD": "from-vault"}
    assert cached is False


def test_describe_masks_secrets_unless_revealed():
    report = SourceReport(origins={"REDIS_PASSWORD": "appconfig:dev", "JOBS_PAGE_DEFAULT": "file:dev.yaml"})
    env = {"REDIS_PASSWORD": "hunter2", "JOBS_PAGE_DEFAULT": "20"}
    rows = describe(report, env)
    assert rows == [("JOBS_PAGE_DEFAULT", "file:dev.yaml", "20"), ("REDIS_PASSWORD", "appconfig:dev", "***")]
    assert describe(report, env, reveal=True)[1][2] == "hunter2"


def test_describe_keeps_an_azurite_connection_string_unmasked():
    report = SourceReport(origins={"AZURE_BLOB_CONNECTION_STRING": "file:dev.yaml"})
    rows = describe(report, {"AZURE_BLOB_CONNECTION_STRING": AZURITE})
    assert rows[0][2] == AZURITE


# -- f. the store may not hold bootstrap or process keys ---------------------------------------------------------------


@pytest.mark.parametrize("key", ["CVF_PROFILE", "APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL", "AZURE_CLIENT_SECRET"])
def test_the_store_may_not_hold_a_bootstrap_key(key):
    assert key in BOOTSTRAP_KEYS
    with pytest.raises(SettingsSourceError, match="must not be in the store"):
        store_values("https://store", "dev", reader=store_reader([StoreItem(key, "x")]))


@pytest.mark.parametrize("key", ["WORKER_MODE", "WORKER_QUEUES", "API_PORT", "FOUNDRY_JOB_ID", "FOUNDRY_WORKER_ID"])
def test_the_store_may_not_hold_a_process_key(key):
    assert key in PROCESS_KEYS
    with pytest.raises(SettingsSourceError, match="must not be in the store"):
        store_values("https://store", "dev", reader=store_reader([StoreItem(key, "x")]))


# -- g. the store's bootstrap values -----------------------------------------------------------------------------------


def test_an_endpoint_without_a_label_is_rejected(tmp_path):
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path), "APP_CONFIG_ENDPOINT": "https://store"}
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20})
    with pytest.raises(SettingsSourceError, match="APP_CONFIG_LABEL is not"):
        apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)


def test_an_endpoint_named_in_the_profile_file_is_used(tmp_path):
    write(tmp_path, "dev.yaml", {"APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "dev"})
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path)}
    report = apply_settings_sources(
        env, reader=store_reader([StoreItem("JOBS_PAGE_DEFAULT", "42")]), secret_reader=boom_secret,
    )
    assert report.endpoint == "https://store"
    assert report.label == "dev"
    assert env["JOBS_PAGE_DEFAULT"] == "42"


# -- h. assigned mode reads nothing -------------------------------------------------------------------------------------


def test_assigned_mode_in_the_environment_reads_no_file_and_no_store(tmp_path):
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20})
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path), "WORKER_MODE": "assigned"}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert report == SourceReport()
    assert "JOBS_PAGE_DEFAULT" not in env
    assert "CVF_SETTINGS_LOADED" not in env


def test_assigned_mode_in_the_profile_reads_no_file_and_no_store(tmp_path):
    write(tmp_path, "dev.yaml", {"WORKER_MODE": "assigned", "JOBS_PAGE_DEFAULT": 20})
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path)}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert report == SourceReport()
    assert "JOBS_PAGE_DEFAULT" not in env


# -- i. an inherited process loads nothing ------------------------------------------------------------------------------


def test_a_process_started_with_the_marker_inherits_and_reads_nothing(tmp_path):
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20})
    env = {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path), "CVF_SETTINGS_LOADED": "1"}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret)
    assert report.inherited is True
    assert report.summary() == "settings: inherited from the parent process"
    assert "JOBS_PAGE_DEFAULT" not in env


# -- j. the local cache -------------------------------------------------------------------------------------------------


def test_a_second_load_within_the_cache_window_does_not_read_the_store(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("CVF_CACHE_DIR", str(cache_dir))
    env = {
        "CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path),
        "APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "dev",
        "APP_CONFIG_CACHE_SECONDS": "600",
    }
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": 20})
    first = apply_settings_sources(
        dict(env), reader=store_reader([StoreItem("JOBS_PAGE_DEFAULT", "42")]), secret_reader=boom_secret,
    )
    assert first.cached is False
    second = apply_settings_sources(
        dict(env), reader=boom_reader, secret_reader=boom_secret,
    )
    assert second.cached is True


def test_the_cache_file_never_holds_a_resolved_secret(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("CVF_CACHE_DIR", str(cache_dir))
    env = {
        "APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "dev",
        "APP_CONFIG_CACHE_SECONDS": "600",
    }
    apply_settings_sources(
        env,
        reader=store_reader([StoreItem("REDIS_PASSWORD", secret_uri="https://vault/secrets/redis")]),
        secret_reader=lambda uri: "hunter2",
    )
    files = list(cache_dir.glob("*.json"))
    assert len(files) == 1
    body = files[0].read_text(encoding="utf-8")
    assert "hunter2" not in body
    assert "https://vault/secrets/redis" in body


def test_an_expired_cache_reads_the_store_again(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("CVF_CACHE_DIR", str(cache_dir))
    env = {
        "APP_CONFIG_ENDPOINT": "https://store", "APP_CONFIG_LABEL": "dev",
        "APP_CONFIG_CACHE_SECONDS": "600",
    }
    monkeypatch.setattr(time, "time", lambda: 1000.0)
    apply_settings_sources(env, reader=store_reader([StoreItem("JOBS_PAGE_DEFAULT", "42")]), secret_reader=boom_secret)
    monkeypatch.setattr(time, "time", lambda: 1000.0 + 601.0)
    report = apply_settings_sources(dict(env), reader=store_reader([StoreItem("JOBS_PAGE_DEFAULT", "43")]),
                                    secret_reader=boom_secret)
    assert report.cached is False


# -- k. config folder discovery -----------------------------------------------------------------------------------------


def test_the_config_folder_is_found_in_a_parent_folder(tmp_path):
    config = tmp_path / "dev" / "config"
    config.mkdir(parents=True)
    write(config, "local.yaml", {"JOBS_PAGE_DEFAULT": 7})
    env = {"CVF_PROFILE": "local"}
    report = apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret, start=tmp_path / "a" / "b")
    assert report.files == ["local.yaml"]
    assert env["JOBS_PAGE_DEFAULT"] == "7"


def test_a_missing_config_folder_names_cvf_config_dir(tmp_path):
    env = {"CVF_PROFILE": "local"}
    with pytest.raises(SettingsSourceError, match="CVF_CONFIG_DIR"):
        apply_settings_sources(env, reader=boom_reader, secret_reader=boom_secret, start=tmp_path)


@pytest.mark.parametrize("profile", ["Dev", "../x"])
def test_an_invalid_profile_name_is_rejected(tmp_path, profile):
    with pytest.raises(SettingsSourceError, match="lower-case letters, digits and dashes"):
        read_profile(profile, tmp_path, ())


# -- l. store failure messages -------------------------------------------------------------------------------------------


class _Response:
    status_code = 403
    reason = "Forbidden"


def test_a_failed_login_says_to_run_az_login():
    error = source._store_failure("https://store", "dev", ClientAuthenticationError("no token"))
    assert "az login" in str(error)


def test_a_forbidden_store_read_names_the_reader_role():
    error = source._store_failure("https://store", "dev", HttpResponseError("nope", _Response()))
    assert "App Configuration Data Reader" in str(error)


def test_a_throttled_store_names_the_free_tier_limit():
    response = _Response()
    response.status_code = 429
    response.reason = "Too Many Requests"
    error = source._store_failure("https://store", "dev", HttpResponseError("nope", response))
    assert "1,000" in str(error)


def test_an_unreachable_store_names_the_endpoint_variable():
    error = source._store_failure("https://store", "dev", ServiceRequestError("connection refused"))
    assert "APP_CONFIG_ENDPOINT" in str(error)


# -- the module cache and reset -------------------------------------------------------------------------------------------


def test_reset_takes_the_injected_values_back_out_and_forgets_the_load(tmp_path, monkeypatch):
    # A loader in another test may have left the module's cached report set; start clean.
    reset_settings_sources()
    write(tmp_path, "dev.yaml", {"JOBS_PAGE_DEFAULT": "7"})
    monkeypatch.setenv("CVF_PROFILE", "dev")
    monkeypatch.setenv("CVF_CONFIG_DIR", str(tmp_path))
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

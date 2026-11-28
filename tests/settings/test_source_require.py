"""A profile can require settings that a personal file or the environment must supply."""

import pytest

from cvf_core.settings.source import SettingsSourceError, apply_settings_sources


def make(tmp_path, main="require: [DISPATCH_QUEUE_PREFIX]\nAUTH_MODE: disabled\n", me=None, name="dev.me.yaml"):
    (tmp_path / "dev.yaml").write_text(main, encoding="utf-8")
    if me is not None:
        (tmp_path / name).write_text(me, encoding="utf-8")
    return {"CVF_PROFILE": "dev", "CVF_CONFIG_DIR": str(tmp_path)}


def test_a_missing_required_setting_stops_the_start_and_names_the_fix(tmp_path):
    with pytest.raises(SettingsSourceError, match=r"DISPATCH_QUEUE_PREFIX.*dev\.yaml.*dev\.me\.yaml"):
        apply_settings_sources(make(tmp_path))


def test_the_personal_file_satisfies_it(tmp_path):
    env = make(tmp_path, me="DISPATCH_QUEUE_PREFIX: alex-\n")
    apply_settings_sources(env)
    assert env["DISPATCH_QUEUE_PREFIX"] == "alex-"


def test_the_environment_satisfies_it(tmp_path):
    env = make(tmp_path) | {"DISPATCH_QUEUE_PREFIX": "alex-"}
    apply_settings_sources(env)


def test_a_null_in_a_later_file_does_not_satisfy_it(tmp_path):
    with pytest.raises(SettingsSourceError):
        apply_settings_sources(make(tmp_path, me="DISPATCH_QUEUE_PREFIX: null\n"))


def test_an_included_profile_can_require_too(tmp_path):
    (tmp_path / "base.yaml").write_text("require: [REDIS_HOST]\n", encoding="utf-8")
    env = make(tmp_path, main="include: base\n")
    with pytest.raises(SettingsSourceError, match="REDIS_HOST"):
        apply_settings_sources(env)


def test_require_must_be_a_list_of_setting_names(tmp_path):
    with pytest.raises(SettingsSourceError, match="list"):
        apply_settings_sources(make(tmp_path, main="require: DISPATCH_QUEUE_PREFIX\n"))
    with pytest.raises(SettingsSourceError, match="UPPER_CASE"):
        apply_settings_sources(make(tmp_path, main="require: [prefix]\n"))


def test_a_personal_file_of_one_profile_does_not_reach_another(tmp_path):
    (tmp_path / "dev-remote.yaml").write_text("AUTH_MODE: oidc\n", encoding="utf-8")
    (tmp_path / "dev.me.yaml").write_text("DISPATCH_QUEUE_PREFIX: alex-\n", encoding="utf-8")
    (tmp_path / "me.yaml").write_text("LOG_LEVEL: DEBUG\n", encoding="utf-8")
    env = {"CVF_PROFILE": "dev-remote", "CVF_CONFIG_DIR": str(tmp_path)}
    apply_settings_sources(env)
    assert "DISPATCH_QUEUE_PREFIX" not in env  # dev.me.yaml belongs to the dev profile only
    assert env["LOG_LEVEL"] == "DEBUG"  # me.yaml is for every profile


def test_the_profile_personal_file_wins_over_me_yaml(tmp_path):
    env = make(tmp_path, me="DISPATCH_QUEUE_PREFIX: alex-\n")
    (tmp_path / "me.yaml").write_text("DISPATCH_QUEUE_PREFIX: other-\n", encoding="utf-8")
    apply_settings_sources(env)
    assert env["DISPATCH_QUEUE_PREFIX"] == "alex-"

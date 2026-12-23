"""The daily cloud cap on model exports: a default in code, at least 0."""

import pytest

from cvf_core.settings.tunables import load_tunables


def test_the_default_is_ten(monkeypatch):
    monkeypatch.delenv("MODEL_EXPORT_DAILY_CLOUD_LIMIT", raising=False)
    assert load_tunables().model_export_daily_cloud_limit == 10


def test_zero_means_no_cloud_exports(monkeypatch):
    monkeypatch.setenv("MODEL_EXPORT_DAILY_CLOUD_LIMIT", "0")
    assert load_tunables().model_export_daily_cloud_limit == 0


def test_a_negative_value_is_refused_by_name(monkeypatch):
    monkeypatch.setenv("MODEL_EXPORT_DAILY_CLOUD_LIMIT", "-1")
    with pytest.raises(Exception, match="MODEL_EXPORT_DAILY_CLOUD_LIMIT"):
        load_tunables()

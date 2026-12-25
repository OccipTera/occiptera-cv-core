"""The most frames one evaluation scores: a default in code, bounded."""

import pytest

from cvf_core.settings.tunables import TUNABLES, load_tunables


def test_the_default_is_5000(monkeypatch):
    monkeypatch.delenv("MODEL_EVALUATION_MAX_FRAMES", raising=False)
    assert load_tunables().model_evaluation_max_frames == 5000


def test_it_can_be_lowered(monkeypatch):
    monkeypatch.setenv("MODEL_EVALUATION_MAX_FRAMES", "100")
    assert load_tunables().model_evaluation_max_frames == 100


@pytest.mark.parametrize("value", ["0", "-1", "20001"])
def test_a_value_out_of_bounds_is_refused_by_name(monkeypatch, value):
    monkeypatch.setenv("MODEL_EVALUATION_MAX_FRAMES", value)
    with pytest.raises(Exception, match="MODEL_EVALUATION_MAX_FRAMES"):
        load_tunables()


def test_phase_1_has_no_daily_cloud_limit():
    assert "model_evaluation_daily_cloud_limit" not in {t.key for t in TUNABLES}

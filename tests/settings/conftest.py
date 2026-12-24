import pytest

from cvf_core.settings import source


@pytest.fixture(autouse=True)
def no_default_cache(monkeypatch):
    # The store is cached on disk by default; a test that wants the cache asks for it with APP_CONFIG_CACHE_SECONDS.
    monkeypatch.setattr(source, "DEFAULT_CACHE_SECONDS", 0.0)

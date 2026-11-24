"""Catalog model sources: a download URL is only accepted with its hash, over https."""

import pytest

from cvf_core.domain.catalog import parse_catalog


def test_a_catalog_url_needs_its_hash_and_must_be_https():
    base = "version: 1\ntracking_models:\n  - {id: a, name: A, checkpoint: a.pt, config: a.yaml, default: true, %s}\ntraining_models:\n  - {id: y, name: Y}\n"
    with pytest.raises(ValueError, match="needs its 'sha256'"):
        parse_catalog(base % "url: https://x.test/a.pt")
    with pytest.raises(ValueError, match="https"):
        parse_catalog(base % ("url: http://x.test/a.pt, sha256: " + "a" * 64))
    with pytest.raises(ValueError, match="64 hex"):
        parse_catalog(base % "sha256: abc")
    assert parse_catalog(base % ("url: https://x.test/a.pt, sha256: " + "A" * 64)).tracking_models[0].sha256 == "a" * 64

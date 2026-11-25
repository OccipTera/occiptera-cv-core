# Project instructions: occiptera-cv-core

Shared Python package (`cvf_core`) used by the API and the worker services: queue messages and adapter, blob client and keys,
settings and tunables, domain rules (quality check, overrides, training prep, dataset versions), auth, logging, the worker runtime
and test fakes (`cvf_core.testing`).

## Commands
- Install: `pip install -e ".[test]"`
- Tests: `python -m pytest -q`
- Defect lint (what CI runs): `ruff check --select E9,F63,F7,F82,F401,I .`

## Rules
1. Confirm every path, function and field with a search before using it.
2. Make focused changes; add or update tests for changed behaviour; never say a test passed unless you ran it.
3. Never read environment variables outside `cvf_core/settings/` and `cvf_core/worker/envconfig.py`.
4. Never put secrets or machine-specific paths in committed files.
5. Commit messages never mention an AI tool and carry no `Co-Authored-By` trailer. Do not push, and do not touch `development` or `main`; you work only on `qwen/lane-1`.

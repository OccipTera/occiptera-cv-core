# occiptera-cv-core

The code the CV Foundry API and its workers share. Install it from a release tag:

```
pip install "occiptera-cv-core @ git+https://github.com/OccipTera/occiptera-cv-core.git@v0.4.0"
```

| Package | What it holds |
|---|---|
| `cvf_core.settings` | Storage connections, tunables, the worker's settings |
| `cvf_core.blob` | Blob client, key layout, local staging |
| `cvf_core.queue` | Queue messages and the Azure Storage Queue adapter |
| `cvf_core.domain` | Models, quality check, overrides, training preparation, dataset versions, catalogue |
| `cvf_core.worker` | The queue loop, runner, events, liveness, environment helpers, job I/O |
| `cvf_core.auth` | Token claims, ownership, the auth pipeline |
| `cvf_core.logging` | Log events, sanitising, metrics |
| `cvf_core.testing` | Fakes for tests in every repository (never imported by production code) |

## Develop
```
pip install -e ".[test]"
python -m pytest -q
```

## Release
Bump `version` in `pyproject.toml`, merge to `main`, then push the tag `vX.Y.Z`. The release workflow checks that the tag matches the
version, runs the tests, builds the package and creates a GitHub release. Services update their pinned tag through a pull request.

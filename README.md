# occiptera-cv-core

The code the CV Foundry API and its workers share. Install it from a release tag:

```
pip install "occiptera-cv-core @ git+https://github.com/OccipTera/occiptera-cv-core.git@v0.4.1"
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

## Where settings come from
The loaders read the process environment, which `cvf_core.settings.source` merges once per process from three layers; later
layers win, and the code defaults in the loaders sit below all of them:

1. **Azure App Configuration** — every key with the label `APP_CONFIG_LABEL` in the store at `APP_CONFIG_ENDPOINT`; secrets are
   Key Vault references, resolved at load time.
2. **Profile files** — `<CVF_CONFIG_DIR>/<CVF_PROFILE>.yaml`, then `<profile>.<overlay>.yaml` for each name in
   `CVF_CONFIG_OVERLAYS` that exists, then the personal files `me.yaml` (every profile) and `<profile>.me.yaml` (that profile
   only) if they exist. A file may `include` other profiles of the same folder, a key set to null removes the value a lower layer
   gave it, and `require: [NAME, ...]` makes start-up fail, naming the fix, when a listed setting has no value after the merge.
3. **The process environment** — an empty value counts as unset, so a profile or store value still applies.

The merged values are written into the environment only where it is unset, and `CVF_SETTINGS_LOADED=1` is set when a profile or a
store was used; a process that starts with it set loads nothing. The bootstrap variables (`CVF_PROFILE`, `CVF_CONFIG_DIR`,
`CVF_CONFIG_OVERLAYS`, `APP_CONFIG_ENDPOINT`, `APP_CONFIG_LABEL`, `APP_CONFIG_CACHE_SECONDS`) may come from the environment or a
profile file, never from the store; `APP_CONFIG_CACHE_SECONDS` keeps the fetched store values (without resolved secrets) in a
local cache file. A key that looks like a secret may only come from Key Vault or the environment, never from a profile file or a
plain store value, except Azurite's public development connection string. A worker in `WORKER_MODE=assigned` reads no profile and
no store. `python -m cvf_core.settings.show [--profile NAME] [--config-dir DIR] [--overlays a,b] [--reveal]` prints the summary
line and every key with its origin and value, secrets masked unless `--reveal`.

## Develop
```
pip install -e ".[test]"
python -m pytest -q
```

## Release
Bump `version` in `pyproject.toml`, merge to `main`, then push the tag `vX.Y.Z`. The release workflow checks that the tag matches the
version, runs the tests, builds the package and creates a GitHub release. Services update their pinned tag through a pull request.

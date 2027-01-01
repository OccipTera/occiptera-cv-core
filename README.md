# occiptera-cv-core

The code the OccipLab API and its workers share. Install it from a release tag:

```
pip install "occiptera-cv-core @ git+https://github.com/OccipTera/occiptera-cv-core.git@v0.8.0"
```

| Package | What it holds |
|---|---|
| `cvf_core.settings` | Storage connections, tunables, the worker's settings |
| `cvf_core.blob` | Blob client, key layout, local staging |
| `cvf_core.queue` | Queue messages and the Azure Storage Queue adapter |
| `cvf_core.domain` | Models, quality check, overrides, training preparation, dataset versions, catalogue (each base model carries a short size hint), frame table, media contracts, the model package (`model_package.py`: `model.json` schema, its untrusted reader, package file rules, checksums); the training families in `training_contract.yaml` (`ultralytics.detect`, `ultralytics.segment`, `ultralytics.obb`, and `rfdetr.detect` with its four Apache-2.0 base models and pinned weights in `catalog.yaml`; refresh the pins with `scripts/pin_rfdetr_weights.py`; the classification families `ultralytics.classify` and `timm.classify`, whose three timm models pin a Hugging Face commit, refreshed with `scripts/pin_timm_weights.py`; the `crop-summary` and `sample-classes` result documents; `class_labels.safe_class_label` for class names in documents) |
| `cvf_core.worker` | The queue loop, runner, events, liveness, environment helpers, job I/O |
| `cvf_core.auth` | Token claims, ownership, the auth pipeline |
| `cvf_core.logging` | Log events, sanitising, metrics |
| `cvf_core.testing` | Fakes for tests in every repository (never imported by production code) |

## Where settings come from
Each service commits one defaults file next to its package, `appsettings.json`, with one section, `settings`: the service's values,
keyed by environment variable name. The service's package calls `cvf_core.settings.register_service(path, label)` on import, where
`label` names its keys in the App Configuration store (`api`, `media-worker`, ...); `CVF_SETTINGS_FILE` names a different file. The
loaders read the process environment, which `cvf_core.settings.source` merges once per process from
three layers; later layers win, and the code defaults in the loaders sit below all of them:

1. **The defaults file** — its `settings` section; a null skips the key, a bool becomes `true`/`false`, a list is comma-joined.
2. **Azure App Configuration** — when an endpoint is set: the keys without a label (shared), then the keys labelled with the
   service's label, which win; secrets are Key Vault references, resolved at load time.
3. **The process environment** — it always wins; an empty value counts as unset, so a file or store value still applies.

The merged values are written into the environment only where it is unset, and `CVF_SETTINGS_LOADED=1` is set when a file or a
store was used; a process that starts with it set loads nothing. The bootstrap variables (`CVF_SETTINGS_FILE`,
`CVF_SETTINGS_LOADED`, `APP_CONFIG_ENDPOINT`, `APP_CONFIG_LABEL`, `APP_CONFIG_CACHE_SECONDS`, `AZURE_TENANT_ID`,
`AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`) come from the environment only, never from the file or the store: `APP_CONFIG_ENDPOINT` names the store (unset means no store),
`APP_CONFIG_LABEL` overrides the service's label and `APP_CONFIG_CACHE_SECONDS` its cache time.
The fetched store values (without resolved secrets) are kept in a local cache file for 600 seconds by default; `APP_CONFIG_CACHE_SECONDS=0` turns that off. A key that looks like
a secret may only come from Key Vault or the environment, never from the file or a plain store value, except Azurite's public
development connection string; an empty store value is allowed and clears a default of the file (an emulator connection string). A worker in `WORKER_MODE=assigned` reads no file and no store. `python -m cvf_core.settings.show
[--file PATH] [--endpoint URL] [--label NAME] [--reveal]` prints the summary line and every key with its origin and value,
secrets masked unless `--reveal`.

## Develop
```
pip install -e ".[test]"
python -m pytest -q
```

## Changes
- **0.24.0** Trying a trained model (#267): the `model.predict` job kind and its grants, the prediction result document and its blob keys, the COCO and YOLO export builders, `cut_frames` with `missing_ok`, and a `prediction` field on a model family. Additive; no change to an existing message.
- **0.23.2** The mask pixel cap is 72,000,000, so an 8192x8192 mask is readable (#608). No schema or contract change.
- **0.23.1** A training run may also read the source video from the copy kept after its job was deleted (#686). No tunable, schema or contract change.
- **0.23.0** The 15 Ultralytics base models (detect, segment, oriented box, classify) pin their weights in the catalogue (`weights: {file, url, sha256}`, from the `ultralytics/assets` release v8.4.0), and the four Ultralytics families move from `weights: framework` to `weights: catalog` in the training contract; the catalogue validator refuses an Ultralytics model without a pin. Callers that read the catalogue's `weights` for these families fetch the file through `ensure_file` (#602).
- **0.22.0** The dataset health staging caps are tunables: `health_max_staged_files` (`HEALTH_MAX_STAGED_FILES`, default 50000) and `health_max_staged_bytes` (`HEALTH_MAX_STAGED_BYTES`, default 512 MiB), both worker scope. The classification validation loss metric is labelled "Validation loss" in the training contract. No schema change (#555, #617).
- **0.21.2** The sample-predictions help in the training contract says "rotated boxes" and what the angle means for oriented-box runs (`helpFor` for `ultralytics.obb`). Text only, no schema change (#593, #670).
- **0.21.1** The preview reads in the quality check, the review index and training prep treat an oversized or damaged image as unreadable instead of raising (`cvf_core/domain/image_size.py`); the first readable preview gives the frame size. No contract change (#607).
- **0.21.0** RF-DETR instance segmentation: the family `rfdetr.segment` (layout `coco-segmentation`, Apache-2.0) and six pinned Seg models (`rfdetr-seg-nano` to `rfdetr-seg-2xlarge`), each with its own licence record and a catalogue `inputSize`; `ensure_file` takes `verify_existing` (re-hash a cached file) and refuses a download that ends at a non-https address; `rfdetr.detect`'s help text no longer compares it with YOLO. Additive; the detection families are unchanged.
- **0.20.0** Model evaluation: the `model.evaluate` job kind and its contract entries, the predictions line reader, the detection scorer and the `EvaluationDocument` v1 builder and reader. Additive; no change for callers that do not evaluate.
- **0.19.0** `StagingArea.stage_prefix` takes optional `max_bytes` and `max_files` and raises `StagingLimitExceeded` before downloading anything; `stage_dataset` applies the new tunables `staging_dataset_max_bytes` (default 2 GiB) and `staging_dataset_max_files` (default 20000), 0 meaning no limit. Callers that pass no limits (the workers) are unchanged.
- **0.18.0** Image classification: the `classify` task, the `ultralytics.classify` and `timm.classify` families (layout `classification-folders`), the metrics `trainLoss`, `valLoss`, `top1Accuracy` and `top5Accuracy`, the `class` loss view and the `classAccuracy` chart, `helpFor` on a document type, the `crop-summary` and `sample-classes` documents with their builders and parsers, `safe_class_label`, three `yolo26*-cls` and three `timm-*` catalogue models (the timm weights pinned to a Hub commit), and `ensure_file` limits (`max_bytes`, `deadline_seconds`, https-only redirects). All additive; detection, segmentation, oriented boxes and RF-DETR are unchanged.
- **0.17.1** Every mask is read through one bounded reader (`cvf_core/domain/mask_io.py`), and a frame is left out of a version when none of its masks can be read.

## Release
Bump `version` in `pyproject.toml`, merge to `main`, then push the tag `vX.Y.Z`. The release workflow checks that the tag matches the
version, runs the tests, builds the package and creates a GitHub release. Services update their pinned tag through a pull request.

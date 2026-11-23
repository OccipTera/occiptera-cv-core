"""A worker test environment: fake blob, worker settings and staging, no API import.

The worker services' tests used to borrow the API suite's ``fake_container``
fixture, which dragged ``foundry_api`` into every worker repository. This module
is the worker-side replacement: :func:`make_worker_env` builds a
:class:`WorkerTestEnv` over a temp tree, and :func:`make_dataset` writes the
same minimal 2-frame/2-object dataset the API's training-route tests use,
freezing it as version 1 through :func:`cvf_core.domain.version_build.build_version`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cvf_core.blob.staging import StagingArea
from cvf_core.domain.version_build import build_version
from cvf_core.settings import WorkerSettings, load_worker_settings
from cvf_core.settings.env import env_str
from cvf_core.testing.blob import FakeBlobClient

__all__ = ["WorkerTestEnv", "make_worker_env", "make_dataset"]


@dataclass(frozen=True)
class WorkerTestEnv:
    """What a worker test needs: the fake blob store, the worker settings and the staging area."""

    blob_client: FakeBlobClient
    settings: WorkerSettings
    staging: StagingArea


def make_worker_env(tmp_path: Path, monkeypatch) -> WorkerTestEnv:
    """Build a worker test environment over a temp tree.

    Sets ``UPLOAD_DIR`` to ``tmp_path/"uploads"`` and, when no blob connection
    is configured yet, ``AZURE_BLOB_CONNECTION_STRING=UseDevelopmentStorage=true``
    so :func:`cvf_core.settings.load_worker_settings` succeeds. The blob client
    is a :class:`FakeBlobClient` over ``tmp_path/"blob"`` with the video,
    dataset, training and dataset-version containers created.
    """
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    if not env_str("AZURE_BLOB_CONNECTION_STRING", ""):
        monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    settings = load_worker_settings()
    blob_client = FakeBlobClient(tmp_path / "blob")
    blob_client.ensure_containers(
        (
            settings.blob.video_container,
            settings.blob.dataset_container,
            settings.blob.training_container,
            settings.blob.dataset_version_container,
        )
    )
    staging = StagingArea(blob_client, settings)
    return WorkerTestEnv(blob_client=blob_client, settings=settings, staging=staging)


def make_dataset(env: WorkerTestEnv, job_id: str, *, with_overrides: bool = False, publish_version: bool = True) -> Path:
    """Create a minimal staged dataset for a job (2 frames, 2 objects) and freeze it as version 1.

    Same content as the API suite's training-route dataset: the draft is written
    through the staging area into the dataset container, then (unless
    ``publish_version`` is off) frozen with :func:`build_version` as
    ``dsv_test00000001``. Returns the local draft directory.
    """
    dataset_dir = Path(env.settings.upload_dir) / "tracking" / job_id
    (dataset_dir / "masks").mkdir(parents=True)
    (dataset_dir / "labels").mkdir()
    (dataset_dir / "previews").mkdir()

    # objects.json: object 1 -> class 0, object 2 -> class 1.
    (dataset_dir / "objects.json").write_text(json.dumps([
        {"object_id": 1, "class_id": 0, "class_name": "cord",
         "start_frame": 0, "end_frame": 1},
        {"object_id": 2, "class_id": 1, "class_name": "clip",
         "start_frame": 0, "end_frame": 0},
    ]), encoding="utf-8")

    # YOLO labels (source-video 320x240), matching the mask bboxes below:
    #   frame 0: obj1 mask (10,20,40,60) -> 0 0.078125 0.166667 0.093750 0.166667
    #            obj2 mask (100,50,250,130) -> 1 0.546875 0.375000 0.468750 0.333333
    #   frame 1: obj1 mask (10,20,40,60)
    (dataset_dir / "labels" / "000000.txt").write_text(
        "0 0.078125 0.166667 0.093750 0.166667\n1 0.546875 0.375000 0.468750 0.333333",
        encoding="utf-8",
    )
    (dataset_dir / "labels" / "000001.txt").write_text(
        "0 0.078125 0.166667 0.093750 0.166667",
        encoding="utf-8",
    )

    # Fake mask PNGs (320x240) so the mask-anchored override rebuild works.
    import numpy as np
    from PIL import Image

    def _mask(x1: int, y1: int, x2: int, y2: int) -> Image.Image:
        arr = np.zeros((240, 320), dtype=np.uint8)
        arr[y1:y2, x1:x2] = 255
        return Image.fromarray(arr)

    _mask(10, 20, 40, 60).save(dataset_dir / "masks" / "000000_obj1.png")
    _mask(100, 50, 250, 130).save(dataset_dir / "masks" / "000000_obj2.png")
    _mask(10, 20, 40, 60).save(dataset_dir / "masks" / "000001_obj1.png")

    # A preview (320x240) so the frame-size lookup works.
    Image.new("RGB", (320, 240), (0, 0, 0)).save(dataset_dir / "previews" / "000000.jpg")
    Image.new("RGB", (320, 240), (0, 0, 0)).save(dataset_dir / "previews" / "000001.jpg")

    if with_overrides:
        # Move obj1 on frame 0 to (20, 30, 40, 50); delete obj2 on frame 0.
        (dataset_dir / "review").mkdir()
        (dataset_dir / "review" / "box_overrides.json").write_text(json.dumps({
            "000000": {"1": [20.0, 30.0, 40.0, 50.0], "2": None},
        }), encoding="utf-8")

    env.staging.publish_directory(
        env.settings.blob.dataset_container, f"{job_id}/", dataset_dir
    )
    if publish_version:
        build_version(
            env.blob_client,
            dataset_container=env.settings.blob.dataset_container,
            version_container=env.settings.blob.dataset_version_container,
            job_id=job_id, version_id="dsv_test00000001", number=1, val_share=0.2, seed=42,
        )
    return dataset_dir

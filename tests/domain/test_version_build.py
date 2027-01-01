import json

import pytest
from PIL import Image

from cvf_core.blob import keys
from cvf_core.domain.version_build import NothingToPublish, build_version
from cvf_core.testing.blob import FakeBlobClient

DATA, VERSIONS, JOB = "datasets", "versions", "job1"
VID = "dsv_0123456789ab"


def _mask(path, mode, size=(40, 30)):
    colour = 255 if mode == "L" else (255, 255, 255, 255)
    Image.new(mode, size, colour).save(path)


def _stage(tmp_path, frames):
    """frames: {frame: mode of its mask}. Every frame has one label row for object 1."""
    blob = FakeBlobClient(tmp_path / "blob")
    blob.ensure_containers([DATA, VERSIONS])
    blob.upload_bytes(json.dumps([{"object_id": 1, "class_id": 0}]).encode(), DATA, keys.dataset_key(JOB, "objects.json"))
    for frame, mode in frames.items():
        key = f"{frame:06d}"
        blob.upload_bytes(b"0 0.5 0.5 0.2 0.2", DATA, keys.dataset_key(JOB, f"labels/{key}.txt"))
        local = tmp_path / f"{key}.png"
        _mask(local, mode)
        blob.upload_bytes(local.read_bytes(), DATA, keys.dataset_key(JOB, f"masks/{key}_obj1.png"))
    return blob


def _build(blob):
    return build_version(
        blob, dataset_container=DATA, version_container=VERSIONS, job_id=JOB,
        version_id=VID, number=1, val_share=0.2, seed=1, workers=1,
    )


def _override(blob, frame):
    blob.upload_bytes(
        json.dumps({f"{frame:06d}": {"1": [2, 2, 10, 10]}}).encode(), DATA, keys.dataset_key(JOB, "review/box_overrides.json"),
    )


def test_a_frame_with_an_override_and_only_unusable_masks_is_never_published_unedited(tmp_path):
    blob = _stage(tmp_path, {0: "RGBA", 1: "L"})
    _override(blob, 0)
    manifest = _build(blob)
    assert manifest["frameCount"] == 1
    assert not blob.exists(VERSIONS, keys.version_key(JOB, VID, "labels/000000.txt"))
    assert blob.exists(VERSIONS, keys.version_key(JOB, VID, "labels/000001.txt"))


def test_a_lone_frame_with_unusable_masks_fails_the_build(tmp_path):
    blob = _stage(tmp_path, {0: "RGBA"})
    _override(blob, 0)
    with pytest.raises(NothingToPublish):
        _build(blob)

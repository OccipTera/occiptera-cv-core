"""The worker test environment and dataset builder (plan 22 phase 1d)."""

import json

import pytest

from cvf_core.testing.datasets import WorkerTestEnv, make_dataset, make_worker_env


@pytest.fixture()
def env(tmp_path, monkeypatch):
    return make_worker_env(tmp_path, monkeypatch)


def test_make_worker_env_builds_the_worker_settings_and_containers(tmp_path, monkeypatch):
    env = make_worker_env(tmp_path, monkeypatch)
    assert isinstance(env, WorkerTestEnv)
    assert env.settings.upload_dir == str(tmp_path / "uploads")
    assert env.blob_client.containers == {
        env.settings.blob.video_container,
        env.settings.blob.dataset_container,
        env.settings.blob.training_container,
        env.settings.blob.dataset_version_container,
    }
    # The staging area stages under the configured upload dir.
    assert env.staging.root == tmp_path / "uploads" / "staging"


def test_make_dataset_publishes_the_draft_and_freezes_version_one(env):
    make_dataset(env, "job-1")
    names = {b["name"] for b in env.blob_client.list_blobs(env.settings.blob.dataset_container, "job-1/")}
    assert {
        "job-1/objects.json",
        "job-1/labels/000000.txt",
        "job-1/labels/000001.txt",
        "job-1/masks/000000_obj1.png",
        "job-1/masks/000000_obj2.png",
        "job-1/masks/000001_obj1.png",
    } <= names
    manifest = json.loads(
        env.blob_client.download_bytes(
            env.settings.blob.dataset_version_container, "job-1/dsv_test00000001/manifest.json"
        )
    )
    assert manifest["jobId"] == "job-1"
    assert manifest["versionId"] == "dsv_test00000001"
    assert manifest["number"] == 1
    assert manifest["frameCount"] == 2
    assert manifest["split"] == {"seed": 42, "valShare": 0.2, "train": 1, "val": 1}


def test_make_dataset_with_overrides_keeps_the_review_file_in_the_draft(env):
    make_dataset(env, "job-1", with_overrides=True)
    overrides = json.loads(
        env.blob_client.download_bytes(
            env.settings.blob.dataset_container, "job-1/review/box_overrides.json"
        )
    )
    assert overrides == {"000000": {"1": [20.0, 30.0, 40.0, 50.0], "2": None}}


def test_make_dataset_without_publishing_leaves_the_version_container_empty(env):
    make_dataset(env, "job-1", publish_version=False)
    assert env.blob_client.list_blobs(env.settings.blob.dataset_version_container, "job-1/") == []

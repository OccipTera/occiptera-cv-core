"""The brokered client against a real API on Azurite, compared byte for byte with the real client.

The comparison scenario of design 03 §3: stage a prefix, publish a directory and delete a stale file, run it
with the real ``BlobClient`` and with the brokered client (through the API's artifact broker), and compare the
resulting blobs. It needs a live stack, so it skips unless the environment names one:

- ``AZURITE_URL`` — the Azurite blob endpoint (default ``http://127.0.0.1:10000``); the test also skips when
  nothing answers there.
- ``BROKER_API_URL`` — the API that hosts the artifact broker routes.
- ``BROKER_RUN_TOKEN`` — the run token of an attempt the API has already claimed.
- ``BROKER_JOB_ID`` / ``BROKER_ATTEMPT_ID`` — that attempt (the API's scope for it must cover the test's
  ``1001/`` dataset prefix and the video the run was claimed for).

It is not run in the normal suite.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

from cvf_core.blob import StagingArea, build_blob_client
from cvf_core.settings import load_worker_settings
from cvf_core.worker.artifacts.brokered import BrokeredBlobClient
from cvf_core.worker.artifacts.context import AssignedContext, TokenHolder

AZURITE_URL = os.environ.get("AZURITE_URL", "http://127.0.0.1:10000")
BROKER_API_URL = os.environ.get("BROKER_API_URL", "")
BROKER_RUN_TOKEN = os.environ.get("BROKER_RUN_TOKEN", "")
BROKER_JOB_ID = os.environ.get("BROKER_JOB_ID", "")
BROKER_ATTEMPT_ID = os.environ.get("BROKER_ATTEMPT_ID", "")

# The dataset prefix the scenario uses: the run's own job prefix (the broker's scope covers it by template).
PREFIX = f"{BROKER_JOB_ID or '1001'}/"


def _azurite_reachable() -> bool:
    hostport = AZURITE_URL.replace("http://", "").replace("https://", "").split("/")[0]
    host, _, port_s = hostport.partition(":")
    port = int(port_s or (443 if AZURITE_URL.startswith("https") else 80))
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


needs_stack = pytest.mark.skipif(
    not (BROKER_API_URL and BROKER_RUN_TOKEN and BROKER_JOB_ID and BROKER_ATTEMPT_ID),
    reason="needs AZURITE_URL, BROKER_API_URL, BROKER_RUN_TOKEN, BROKER_JOB_ID and BROKER_ATTEMPT_ID",
)
azurite_down = pytest.mark.skipif(
    not _azurite_reachable(), reason=f"no Azurite reachable at {AZURITE_URL}"
)


def _real_client():
    settings = load_worker_settings()
    return build_blob_client(settings), settings


def _brokered_client(settings):
    context = AssignedContext(
        api_url=BROKER_API_URL,
        job_id=BROKER_JOB_ID,
        attempt_id=BROKER_ATTEMPT_ID,
        holder=TokenHolder(BROKER_RUN_TOKEN),
    )
    return BrokeredBlobClient(context), settings


def _scenario(client, settings, tmp_path: Path) -> dict[str, bytes]:
    """Stage a prefix, publish a directory, delete a stale file; return the resulting blobs."""
    container = settings.blob.dataset_container
    staging = StagingArea(client, settings)

    # 1. Stage a prefix the real client published first (the remote source of truth).
    source = tmp_path / "source"
    (source / "masks").mkdir(parents=True)
    for i in range(8):
        (source / "masks" / f"{i:06d}_obj1.png").write_bytes(f"mask-{i}".encode())
    (source / "objects.json").write_bytes(b'{"objects": 8}')
    staging.publish_directory(container, PREFIX, source)

    # 2. Stage it back down with the client under test.
    staged = tmp_path / "staged"
    staging.stage_prefix(container, PREFIX, staged)

    # 3. Publish a changed directory (one file changed, one new, one stale to delete).
    changed = tmp_path / "changed"
    (changed / "masks").mkdir(parents=True)
    (changed / "masks" / "000000_obj1.png").write_bytes(b"mask-0-v2")
    (changed / "masks" / "000007_obj1.png").write_bytes(b"mask-7")
    (changed / "masks" / "000008_obj1.png").write_bytes(b"mask-8-new")
    (changed / "objects.json").write_bytes(b'{"objects": 9}')
    staging.publish_directory(container, PREFIX, changed)

    # 4. Delete a stale file.
    client.delete(container, f"{PREFIX}objects.json")

    return {
        item["name"]: client.download_bytes(container, item["name"])
        for item in client.list_blobs(container, PREFIX)
    }


@needs_stack
@azurite_down
def test_brokered_client_matches_the_real_client_byte_for_byte(tmp_path):
    real, settings = _real_client()
    real_container = settings.blob.dataset_container

    # The real client runs the scenario first and defines the expected blobs.
    expected = _scenario(real, settings, tmp_path / "real")

    # The brokered client runs the same scenario against the same store (the broker scopes it to the run).
    brokered, brokered_settings = _brokered_client(settings)
    actual = _scenario(brokered, brokered_settings, tmp_path / "brokered")

    assert actual == expected
    for name, data in expected.items():
        assert actual[name] == data, f"blob {name} differs between the real and the brokered client"

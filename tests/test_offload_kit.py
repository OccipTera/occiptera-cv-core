"""The offload conformance kit tested against itself: one good toy handler and five
bad ones, each proving one failure mode of ``assert_offloadable``. The kit runs the
handler through ``Runner.run_assigned`` (the ``assigned`` mode of the worker runtime).
"""

import tempfile
import threading
from pathlib import Path

import pytest

from cvf_core.queue.messages import JobKind
from cvf_core.testing.offload import (
    EnvViolation,
    FolderViolation,
    ScopeViolation,
    assert_offloadable,
)

TRACKING_REQUEST = {"video_key": "1001/abc.mp4"}


def test_a_good_handler_passes_the_conformance():
    def good(ctx, env):
        ctx.check_cancel()
        env.blob.upload_bytes(b"dataset", "datasets", f"{ctx.job_id}/objects.json")
        ctx.check_cancel()
        return {"objects": 1}

    assert_offloadable(JobKind.TRACKING_RUN, good, TRACKING_REQUEST)


def test_a_handler_reading_a_blob_outside_the_scope_fails():
    def bad(ctx, env):
        env.blob.download_bytes("datasets", "9999/objects.json")  # another user's job
        return {}

    with pytest.raises(ScopeViolation):
        assert_offloadable(JobKind.TRACKING_RUN, bad, TRACKING_REQUEST)


def test_a_handler_building_a_storage_client_outside_the_factory_fails():
    def bad(ctx, env):
        from cvf_core.blob import build_blob_client
        from cvf_core.settings import load_worker_settings

        build_blob_client(load_worker_settings())  # the call itself is the violation
        return {}

    with pytest.raises(AssertionError, match="build_blob_client"):
        assert_offloadable(JobKind.TRACKING_RUN, bad, TRACKING_REQUEST)


def test_a_handler_reading_an_environment_variable_outside_the_allowlist_fails():
    def bad(ctx, env):
        env.env["AZURE_STORAGE_CONNECTION_STRING"]  # storage credentials never reach a machine
        return {}

    with pytest.raises(EnvViolation):
        assert_offloadable(JobKind.TRACKING_RUN, bad, TRACKING_REQUEST)


def test_a_handler_writing_outside_its_folders_fails():
    def bad(ctx, env):
        env.folders.check_write(env.run_dir.parent / "elsewhere.txt")
        return {}

    with pytest.raises(FolderViolation):
        assert_offloadable(JobKind.TRACKING_RUN, bad, TRACKING_REQUEST)


def test_a_handler_that_ignores_the_cancel_fails():
    # The grace check is the kit's cancel leg: a pre-cancelled context must stop the
    # handler within the descriptor's cancel_grace_seconds. (assert_offloadable's
    # happy-path leg would hang on such a handler, so the leg is exercised directly.)
    stop = threading.Event()

    def bad(ctx, env):
        # Never checks the cancel: it keeps working past the grace window.
        while not stop.is_set():
            threading.Event().wait(0.01)
        return {}

    try:
        with pytest.raises(AssertionError, match="did not stop"):
            from cvf_core.testing.offload import _run_once

            cancel = threading.Event()
            cancel.set()
            _run_once(
                JobKind.TRACKING_RUN, bad, TRACKING_REQUEST,
                Path(tempfile.mkdtemp(prefix="offload-kit-")), "1001", "a1",
                cancel_event=cancel, grace_seconds=1,
            )
    finally:
        stop.set()


def test_a_handler_that_calls_the_factory_directly_is_checked_against_the_kits_broker():
    from cvf_core.worker.artifacts import worker_blob_client

    def handler(ctx, env):
        # The generic path a new handler is expected to use: the factory, not job_io's cached client.
        worker_blob_client().upload_bytes(b"ok", "datasets", f"{ctx.job_id}/out.txt")
        return {}

    assert_offloadable("tracking.run", handler, TRACKING_REQUEST)


def test_a_handler_using_the_settings_container_names_is_checked_against_the_logical_scope():
    from cvf_core.settings import load_worker_settings

    def handler(ctx, env):
        # What real handlers do: the container names of the worker settings, not the descriptor's logical ones.
        env.blob.upload_bytes(b"d", load_worker_settings().blob.dataset_container, f"{ctx.job_id}/objects.json")
        return {}

    assert_offloadable(JobKind.TRACKING_RUN, handler, TRACKING_REQUEST)

    def outside(ctx, env):
        env.blob.upload_bytes(b"d", load_worker_settings().blob.training_container, "someone-else/model.pt")
        return {}

    with pytest.raises(Exception, match="outside the scope"):
        assert_offloadable(JobKind.TRACKING_RUN, outside, TRACKING_REQUEST)


def test_a_handler_that_crashes_in_the_happy_path_leg_fails_instead_of_passing_silently():
    def crashing(ctx, env):
        raise RuntimeError("the video could not be fetched")

    with pytest.raises(AssertionError, match="did not complete the happy-path run"):
        assert_offloadable(JobKind.TRACKING_RUN, crashing, TRACKING_REQUEST)

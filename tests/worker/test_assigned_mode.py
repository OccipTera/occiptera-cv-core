"""WORKER_MODE=assigned: one attempt a connector already claimed, no queue, a run token that rotates."""

from __future__ import annotations

import functools
import io
import re
from pathlib import Path

import httpx
import pytest

from cvf_core.queue.messages import JobKind
from cvf_core.worker import main as worker_main
from cvf_core.worker.artifacts import forbidden_environment, worker_blob_client
from cvf_core.worker.artifacts.brokered import BrokeredBlobClient
from cvf_core.worker.artifacts.context import AssignedContext, TokenHolder, set_assigned_context
from cvf_core.worker.envconfig import worker_mode
from cvf_core.worker.runner import (
    ApiConflict,
    Cancelled,
    HttpWorkerApi,
    NonRetryable,
    Runner,
    RunnerConfig,
)

KIND = JobKind.TRACKING_RUN


class FakeApi:
    def __init__(self, *, request_error=None, beat_error=None):
        self.calls: list[str] = []
        self.request_error = request_error
        self.beat_error = beat_error
        self.failed: dict | None = None
        self.completed: dict | None = None

    def get_request(self, job_id, attempt_id):
        self.calls.append("get_request")
        if self.request_error:
            raise self.request_error
        return {"request": {"video_key": "1001/v.mp4"}, "leaseSeconds": 300, "heartbeatSeconds": 60}

    def claim(self, *a, **k):  # an assigned run must never claim
        raise AssertionError("claim must not be called in assigned mode")

    def heartbeat(self, job_id, attempt_id, worker_id, **progress):
        self.calls.append("heartbeat")
        if self.beat_error:
            raise self.beat_error
        return {"cancelRequested": False}

    def events(self, *a, **k):
        return {}

    def complete(self, job_id, attempt_id, worker_id, result):
        self.calls.append("complete")
        self.completed = result
        return {}

    def fail(self, job_id, attempt_id, worker_id, *, safe_message, retryable, cancelled=False):
        self.calls.append("fail")
        self.failed = {"message": safe_message, "retryable": retryable, "cancelled": cancelled}
        return {}


def _runner(api, handler):
    config = RunnerConfig(lease_seconds=300, heartbeat_seconds=3600, worker_id="connector:AG1")
    return Runner(None, api, {KIND: handler}, [], config)


def test_a_completed_run_exits_zero_and_uses_no_queue():
    api = FakeApi()
    code = _runner(api, lambda ctx: {"ok": ctx.request["video_key"]}).run_assigned("1001", "a1", KIND)
    assert code == 0 and api.completed == {"ok": "1001/v.mp4"}
    assert api.calls == ["get_request", "heartbeat", "complete"]


def test_a_cancelled_run_exits_two_and_is_reported_cancelled():
    def handler(ctx):
        raise Cancelled()

    api = FakeApi()
    assert _runner(api, handler).run_assigned("1001", "a1", KIND) == 2
    assert api.failed["cancelled"] is True and api.failed["retryable"] is False


def test_a_non_retryable_failure_exits_one():
    def handler(ctx):
        raise NonRetryable("The video could not be read.")

    api = FakeApi()
    assert _runner(api, handler).run_assigned("1001", "a1", KIND) == 1
    assert api.failed == {"message": "The video could not be read.", "retryable": False, "cancelled": False}


def test_a_crash_is_reported_retryable_and_exits_one():
    def handler(ctx):
        raise RuntimeError("boom")

    api = FakeApi()
    assert _runner(api, handler).run_assigned("1001", "a1", KIND) == 1
    assert api.failed["retryable"] is True


def test_a_run_that_is_no_longer_ours_exits_three_without_running_the_handler():
    ran = []
    api = FakeApi(request_error=ApiConflict("lease_lost"))
    assert _runner(api, lambda ctx: ran.append(1) or {}).run_assigned("1001", "a1", KIND) == 3
    assert ran == [] and api.calls == ["get_request"]


def test_a_lost_lease_during_the_run_exits_three_and_reports_nothing():
    api = FakeApi()
    runner = _runner(api, lambda ctx: ctx.cancel_event.wait(5) and {})
    runner.config.heartbeat_seconds = 0.05
    # The first heartbeat works; later ones say the lease is gone.
    original = api.heartbeat
    state = {"n": 0}

    def beat(job_id, attempt_id, worker_id, **progress):
        state["n"] += 1
        if state["n"] > 1:
            raise ApiConflict("lease_lost")
        return original(job_id, attempt_id, worker_id, **progress)

    api.heartbeat = beat
    assert runner.run_assigned("1001", "a1", KIND) == 3
    assert "complete" not in api.calls and "fail" not in api.calls


def _http_api(monkeypatch, seen, holder):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization", ""))
        if request.url.path.endswith("/heartbeat"):
            return httpx.Response(200, json={"cancelRequested": False, "runToken": "token-two"})
        return httpx.Response(200, json={"request": {}})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", functools.partial(real, transport=httpx.MockTransport(handler)))
    return HttpWorkerApi("http://api.test", token_holder=holder)


def test_the_run_token_is_sent_and_replaced_by_each_heartbeat_answer(monkeypatch):
    seen: list[str] = []
    holder = TokenHolder("token-one")
    api = _http_api(monkeypatch, seen, holder)
    api.get_request("1001", "a1")
    api.heartbeat("1001", "a1", "connector:AG1")
    api.heartbeat("1001", "a1", "connector:AG1")
    assert seen == ["Bearer token-one", "Bearer token-one", "Bearer token-two"]
    assert holder.get() == "token-two"


def test_the_holder_never_shows_its_token():
    assert "secret-token" not in repr(TokenHolder("secret-token"))


def test_the_token_is_read_from_one_json_line_on_stdin():
    assert worker_main.read_run_token(io.StringIO('{"runToken": "abc.def.ghi"}\n')) == "abc.def.ghi"
    for bad in ("", "not json\n", '{"other": 1}\n', '{"runToken": ""}\n', "[1]\n"):
        with pytest.raises(SystemExit):
            worker_main.read_run_token(io.StringIO(bad))


def test_assigned_is_a_worker_mode(monkeypatch):
    monkeypatch.setenv("WORKER_MODE", "assigned")
    assert worker_mode() == "assigned"
    monkeypatch.setenv("WORKER_MODE", "warm")
    with pytest.raises(ValueError):
        worker_mode()


@pytest.mark.parametrize("name", [
    "AZURE_QUEUE_CONNECTION_STRING", "AZURE_STORAGE_CONNECTION_STRING", "AZURE_BLOB_CONNECTION_STRING",
    "AZURE_QUEUE_ACCOUNT_URL", "WORKER_SHARED_SECRET",
])
def test_a_storage_credential_in_the_environment_stops_the_worker_before_anything_runs(monkeypatch, name):
    monkeypatch.setenv(name, "super-secret-value")
    assert name in forbidden_environment()
    loaded = []
    with pytest.raises(SystemExit) as stop:
        worker_main.run_assigned_worker(lambda: loaded.append(1) or {})
    assert name in str(stop.value) and "super-secret-value" not in str(stop.value)
    assert loaded == []


def test_the_run_folders_are_mapped_for_the_handlers(monkeypatch, tmp_path):
    monkeypatch.setenv("OCCIPLAB_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("OCCIPLAB_CACHE_DIR", str(tmp_path / "cache"))
    worker_main.prepare_assigned_environment()
    import os

    assert os.environ["UPLOAD_DIR"] == str(tmp_path / "run")
    assert Path(os.environ["SAM2_VIDEO_CACHE_DIR"]) == tmp_path / "cache" / "videos"
    assert os.environ["WORKER_VIDEO_CACHE_PERSIST"] == "1"
    monkeypatch.delenv("OCCIPLAB_RUN_DIR")
    with pytest.raises(SystemExit):
        worker_main.prepare_assigned_environment()


def test_the_model_folder_becomes_the_checkpoint_folder_unless_one_is_set(monkeypatch, tmp_path):
    import os

    monkeypatch.setenv("OCCIPLAB_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("OCCIPLAB_MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("SAM2_CHECKPOINT_DIR", raising=False)
    try:
        worker_main.prepare_assigned_environment()
        assert Path(os.environ["SAM2_CHECKPOINT_DIR"]) == tmp_path / "models" / "checkpoints"
        # An explicit setting is not overridden.
        os.environ["SAM2_CHECKPOINT_DIR"] = str(tmp_path / "elsewhere")
        worker_main.prepare_assigned_environment()
        assert Path(os.environ["SAM2_CHECKPOINT_DIR"]) == tmp_path / "elsewhere"
    finally:
        os.environ.pop("SAM2_CHECKPOINT_DIR", None)


def test_the_factory_gives_the_brokered_client_only_in_assigned_mode(monkeypatch):
    set_assigned_context(None)
    sentinel = object()
    monkeypatch.setattr("cvf_core.blob.build_blob_client", lambda settings: sentinel)
    monkeypatch.setattr("cvf_core.settings.load_worker_settings", lambda: object())
    assert worker_blob_client() is sentinel
    set_assigned_context(AssignedContext("http://api.test", "1001", "a1", TokenHolder("t")))
    try:
        client = worker_blob_client()
        assert isinstance(client, BrokeredBlobClient)
        with pytest.raises(NotImplementedError, match="exists is not available in assigned mode"):
            client.exists("videos", "x")
    finally:
        set_assigned_context(None)


def test_no_worker_module_builds_a_storage_client_except_the_factory():
    root = Path(__file__).resolve().parents[2] / "cvf_core" / "worker"
    offenders = [
        f"{path.relative_to(root).as_posix()}:{number}"
        for path in root.rglob("*.py")
        if path.relative_to(root).as_posix() != "artifacts/__init__.py"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if re.search(r"\bbuild_blob_client\(", line) and not line.lstrip().startswith("#")
    ]
    assert offenders == []


def test_assigned_mode_loads_the_worker_settings_without_any_storage_configuration(monkeypatch):
    from cvf_core.settings import load_worker_settings

    for name in ("AZURE_BLOB_CONNECTION_STRING", "AZURE_BLOB_ACCOUNT_URL", "AZURE_BLOB_AUTH_MODE", "AZURE_STORAGE_CONNECTION_STRING"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError):  # the cloud and local modes still insist on a storage connection
        load_worker_settings()
    monkeypatch.setenv("WORKER_MODE", "assigned")
    blob = load_worker_settings().blob
    assert blob.auth_mode == "brokered" and blob.connection_string is None and blob.account_key is None
    assert blob.account_url == "" and blob.video_container  # no address, but the container names the handlers use


def test_assigned_mode_ignores_a_storage_connection_that_is_present(monkeypatch):
    from cvf_core.settings import load_worker_settings

    monkeypatch.setenv("AZURE_BLOB_CONNECTION_STRING", "UseDevelopmentStorage=true")
    monkeypatch.setenv("WORKER_MODE", "assigned")
    blob = load_worker_settings().blob
    assert blob.connection_string is None and blob.auth_mode == "brokered"


def test_the_factory_can_be_pointed_at_a_kit_client_and_goes_back_afterwards():
    from cvf_core.worker.artifacts import override_blob_client

    sentinel = object()
    set_assigned_context(None)
    with override_blob_client(sentinel):
        assert worker_blob_client() is sentinel
    set_assigned_context(AssignedContext("http://api.test", "1001", "a1", TokenHolder("t")))
    try:
        assert isinstance(worker_blob_client(), BrokeredBlobClient)  # no override left behind
    finally:
        set_assigned_context(None)


# The retired spelling, built from parts so the leftover check does not allow it back by accident.
_OLD = "FOUND" + "RY_"
_NEW_IDS = ("OCCIPLAB_JOB_ID", "OCCIPLAB_ATTEMPT_ID", "OCCIPLAB_KIND", "OCCIPLAB_WORKER_ID")


def test_only_the_old_run_folder_name_stops_the_worker_and_names_the_new_one(monkeypatch, tmp_path):
    monkeypatch.delenv("OCCIPLAB_RUN_DIR", raising=False)
    monkeypatch.setenv(_OLD + "RUN_DIR", str(tmp_path / "run"))
    with pytest.raises(SystemExit) as stop:
        worker_main.prepare_assigned_environment()
    assert "OCCIPLAB_RUN_DIR" in str(stop.value)


def test_only_the_old_id_names_stop_the_worker_and_name_the_new_ones(monkeypatch):
    for name in _NEW_IDS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WORKER_API_URL", "https://api.example")
    for suffix in ("JOB_ID", "ATTEMPT_ID", "KIND", "WORKER_ID"):
        monkeypatch.setenv(_OLD + suffix, "x")
    loaded = []
    with pytest.raises(SystemExit) as stop:
        worker_main.run_assigned_worker(lambda: loaded.append(1) or {})
    assert all(name in str(stop.value) for name in _NEW_IDS)
    assert loaded == []

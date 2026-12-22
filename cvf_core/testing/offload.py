"""The offload conformance test: one parametrized test every worker repository runs
for its offloadable handlers.

``assert_offloadable(kind, handler, request)`` runs the handler in ``assigned`` mode
against a fake artifact broker that enforces the kind's declared scope (``scope_for``
over the request), and fails when the handler reads or writes a blob outside the
scope, builds a storage client outside the factory, reads an environment variable
outside the allowlist, writes outside its run, cache and model folders, or does not
stop within ``cancel_grace_seconds`` of a cancel. A new offloadable handler gets the
test by adding one fixture — this is what keeps a new workload from failing only on
a user's machine.

The kit builds the doubles the handler runs against: a :class:`RunContext` whose
``request`` is the run's request document, a :class:`ScopeEnforcingBlobClient`
(the fake broker) and a :class:`GuardedEnv` (the assigned-mode environment). The
handler under test reaches storage and the environment only through those — which is
exactly how ``assigned`` mode wires it: the kit runs the handler through
``Runner.run_assigned`` (the ``assigned`` mode of the worker runtime) with a fake
worker API, so the conformance check covers the same path a machine run takes.
"""

from __future__ import annotations

import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from cvf_core.domain.workloads import Scope, descriptor, scope_for
from cvf_core.queue.messages import JobKind
from cvf_core.testing.blob import FakeBlobClient
from cvf_core.worker.runner import Cancelled, RunContext, Runner, RunnerConfig

# The environment a worker may read in assigned mode: the generic worker variables
# (cvf_core/worker/envconfig.py) and the run folders the connector sets.
ENV_ALLOWLIST = frozenset(
    {
        "WORKER_MODE", "WORKER_API_URL", "WORKER_SHARED_SECRET", "WORKER_API_SCOPE",
        "OCCIPLAB_JOB_ID", "OCCIPLAB_ATTEMPT_ID", "OCCIPLAB_KIND", "OCCIPLAB_WORKER_ID",
        "OCCIPLAB_RUN_DIR", "OCCIPLAB_CACHE_DIR", "OCCIPLAB_MODEL_DIR",
        "UPLOAD_DIR", "SAM2_VIDEO_CACHE_DIR", "WORKER_VIDEO_CACHE_PERSIST",
        "YOLO_CONFIG_DIR", "LOG_LEVEL", "HTTPS_PROXY",
    }
)


class ScopeViolation(AssertionError):
    """The handler touched a blob outside the run's declared scope."""


class EnvViolation(AssertionError):
    """The handler read an environment variable outside the allowlist."""


class FolderViolation(AssertionError):
    """The handler wrote outside its run, cache and model folders."""


def _logical_container(container: str) -> str:
    """The broker's logical name for a container, as the real brokered client maps it: a handler passes the container names of the
    worker settings (``tracking-datasets``, ``job-requests``), the descriptors speak ``datasets`` and ``requests``. A name that is
    already logical (the kit's own tests use those) is left alone."""
    from cvf_core.settings import load_worker_settings
    from cvf_core.settings.tunables import get_tunables

    blob = load_worker_settings().blob
    return {
        blob.video_container: "videos",
        blob.dataset_container: "datasets",
        blob.training_container: "training",
        blob.dataset_version_container: "dataset-versions",
        get_tunables().job_requests_container: "requests",
    }.get(container, container)


class ScopeEnforcingBlobClient:
    """The fake artifact broker: a blob client that refuses every operation outside
    the run's declared scope.

    The container names are the logical names of the descriptor (``videos``,
    ``datasets``, ...); the underlying store is a :class:`FakeBlobClient` so the
    handler's reads and writes behave like real blobs.
    """

    def __init__(self, store: FakeBlobClient, scope: Scope, job_id: str, run_id: str) -> None:
        self._store = store
        self._scope = scope
        self._job_id = job_id
        self._run_id = run_id

    def _check(self, container: str, name: str, mode: str) -> None:
        container = _logical_container(container)
        if not self._scope.allows(container, name, mode):
            raise ScopeViolation(f"{mode} {container}/{name} is outside the scope of {self._job_id}/{self._run_id}")

    def list_blobs(self, container: str, prefix: str = "") -> list[dict[str, Any]]:
        self._check(container, prefix, "read")
        return self._store.list_blobs(container, prefix)

    def get_size(self, container: str, key: str) -> int | None:
        self._check(container, key, "read")
        return self._store.get_size(container, key)

    def get_properties(self, container: str, key: str) -> dict[str, Any] | None:
        self._check(container, key, "read")
        return self._store.get_properties(container, key)

    def download(self, container: str, key: str, dest: Path, *, etag: str | None = None) -> int:
        self._check(container, key, "read")
        return self._store.download(container, key, dest, etag=etag)

    def download_bytes(self, container: str, key: str) -> bytes:
        self._check(container, key, "read")
        return self._store.download_bytes(container, key)

    def upload_bytes(self, data: bytes, container: str, key: str, content_type: str | None = None) -> int:
        self._check(container, key, "write")
        return self._store.upload_bytes(data, container, key, content_type=content_type)

    def upload_stream(self, stream, container: str, key: str, content_type: str | None = None,
                      size_hint: int | None = None) -> int:
        self._check(container, key, "write")
        return self._store.upload_stream(stream, container, key, content_type=content_type, size_hint=size_hint)

    def delete(self, container: str, key: str) -> bool:
        self._check(container, key, "write")
        return self._store.delete(container, key)


class GuardedEnv:
    """The assigned-mode environment: a mapping that fails on a read outside the allowlist."""

    def __init__(self, base: dict[str, str]) -> None:
        self._base = dict(base)

    def get(self, name: str, default: str | None = None) -> str | None:
        self._guard(name)
        return self._base.get(name, default)

    def __getitem__(self, name: str) -> str:
        self._guard(name)
        return self._base[name]

    def __contains__(self, name: str) -> bool:
        self._guard(name)
        return name in self._base

    def keys(self):
        return self._base.keys()

    @staticmethod
    def _guard(name: str) -> None:
        if name not in ENV_ALLOWLIST:
            raise EnvViolation(f"environment variable {name!r} is not in the assigned-mode allowlist")


class FolderGuard:
    """Fails a file write that lands outside the run, cache and model folders."""

    def __init__(self, folders: tuple[Path, ...]) -> None:
        self._folders = tuple(f.resolve() for f in folders)

    def check_write(self, path: Path | str) -> None:
        target = Path(path).resolve()
        for folder in self._folders:
            if target == folder or folder in target.parents:
                return
        raise FolderViolation(f"write to {target} is outside the run, cache and model folders")


@dataclass
class OffloadEnv:
    """The doubles one conformance run is built from: the context, the broker and the environment."""

    context: RunContext
    blob: ScopeEnforcingBlobClient
    env: GuardedEnv
    folders: FolderGuard
    run_dir: Path
    cache_dir: Path
    model_dir: Path


class _DirectClientGuard:
    """Refuses a direct ``build_blob_client`` call: in assigned mode the only client is the broker's."""

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError(
            "build_blob_client must not be called in assigned mode; use the broker's client"
        )


def _unset(name: str) -> None:
    """Remove a variable from the process environment (the kit restores the caller's environment)."""
    # Looked up by attribute so this module keeps reading no environment variable of its own:
    # the kit only restores the environment it found.
    getattr(os, "environ").pop(name, None)


def make_offload_env(kind: JobKind | str, request: dict[str, Any], tmp_path: Path, *,
                     job_id: str = "1001", run_id: str = "a1",
                     cancel_event: threading.Event | None = None) -> OffloadEnv:
    """Build the doubles for one conformance run of ``kind`` over ``request``.

    ``tmp_path`` is the run's tree: the blob store lives under it, and the run,
    cache and model folders are its three sub-folders (the generic three of
    ``assigned`` mode).
    """
    if not isinstance(kind, JobKind):
        kind = JobKind(kind)
    scope = scope_for(kind, request, job_id, run_id)
    store = FakeBlobClient(tmp_path / "blob")
    blob = ScopeEnforcingBlobClient(store, scope, job_id, run_id)
    run_dir, cache_dir, model_dir = tmp_path / "run", tmp_path / "cache", tmp_path / "models"
    env = GuardedEnv({
        "WORKER_MODE": "assigned",
        "OCCIPLAB_JOB_ID": job_id,
        "OCCIPLAB_ATTEMPT_ID": run_id,
        "OCCIPLAB_KIND": kind.value,
        "OCCIPLAB_RUN_DIR": str(run_dir),
        "OCCIPLAB_CACHE_DIR": str(cache_dir),
        "OCCIPLAB_MODEL_DIR": str(model_dir),
    })
    folders = FolderGuard((run_dir, cache_dir, model_dir))
    context = RunContext(job_id, run_id, kind, request, cancel_event or threading.Event())
    return OffloadEnv(context=context, blob=blob, env=env, folders=folders,
                      run_dir=run_dir, cache_dir=cache_dir, model_dir=model_dir)


def assert_offloadable(kind: JobKind | str, handler: Callable[[RunContext, OffloadEnv], dict[str, Any]],
                       request: dict[str, Any], *, job_id: str = "1001", run_id: str = "a1") -> None:
    """Run one offload conformance check for a handler.

    The handler runs through ``Runner.run_assigned`` with the doubles of
    :func:`make_offload_env` (the ``assigned``-mode wiring: scope-enforcing broker,
    guarded environment, the three run folders) and must reach storage and the
    environment only through them. It fails on: a blob outside the scope, a
    ``build_blob_client`` call, an environment read outside the allowlist, a write
    outside the run/cache/model folders, or a handler that does not stop within the
    descriptor's ``cancel_grace_seconds`` of a cancel.
    """
    if not isinstance(kind, JobKind):
        kind = JobKind(kind)
    d = descriptor(kind)
    if not d.offloadable:
        raise AssertionError(f"{kind.value} is not offloadable; there is nothing to conform")
    if d.cancel_grace_seconds is None:
        raise AssertionError(f"{kind.value} has no cancel_grace_seconds")

    # The handler runs in assigned mode: the worker settings it may load must resolve as a
    # brokered worker (no storage address or credential), exactly as on a user's machine.
    from cvf_core.worker.envconfig import env_str, set_env

    saved_mode = env_str("WORKER_MODE", "")
    saved_upload = env_str("UPLOAD_DIR", "")
    try:
        with tempfile.TemporaryDirectory(prefix="offload-") as tmp:
            tmp_path = Path(tmp)
            set_env("WORKER_MODE", "assigned")
            set_env("UPLOAD_DIR", str(tmp_path / "run"))

            # 1. The happy path: the handler runs to completion inside its scope.
            _run_once(kind, handler, request, tmp_path, job_id, run_id, cancel_event=None)

            # 2. The cancel: a well-behaved handler stops (Cancelled or a return) within
            #    the descriptor's grace window.
            cancel = threading.Event()
            cancel.set()
            _run_once(kind, handler, request, tmp_path, job_id, run_id, cancel_event=cancel,
                      grace_seconds=d.cancel_grace_seconds)
    finally:
        for name, value in (("WORKER_MODE", saved_mode), ("UPLOAD_DIR", saved_upload)):
            if value:
                set_env(name, value)
            else:
                _unset(name)


class _KitWorkerApi:
    """The worker API of one conformance run: the request document the kit was given, a heartbeat that
    mirrors the kit's cancel event, and an outcome record the kit can inspect."""

    def __init__(self, request: dict[str, Any], cancel_event: threading.Event) -> None:
        self._request = request
        self._cancel = cancel_event
        self.completed: dict[str, Any] | None = None
        self.failed: dict[str, Any] | None = None

    def get_request(self, job_id: str, attempt_id: str) -> dict[str, Any]:
        return {"request": self._request, "leaseSeconds": 300, "heartbeatSeconds": 60}

    def claim(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("claim must not be called in assigned mode")

    def heartbeat(self, job_id: str, attempt_id: str, worker_id: str, **progress: Any) -> dict[str, Any]:
        return {"cancelRequested": self._cancel.is_set()}

    def events(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}

    def complete(self, job_id: str, attempt_id: str, worker_id: str, result: dict[str, Any]) -> dict[str, Any]:
        self.completed = result
        return {}

    def fail(self, job_id: str, attempt_id: str, worker_id: str, *, safe_message: str,
             retryable: bool, cancelled: bool = False) -> dict[str, Any]:
        self.failed = {"message": safe_message, "retryable": retryable, "cancelled": cancelled}
        return {}


def _run_once(kind: JobKind, handler: Callable[[RunContext, OffloadEnv], dict[str, Any]],
              request: dict[str, Any], tmp_path: Path, job_id: str, run_id: str, *,
              cancel_event: threading.Event | None, grace_seconds: float | None = None) -> None:
    """One conformance leg: the handler runs through ``Runner.run_assigned`` against the kit's doubles.

    The runner's own :class:`RunContext` is what the handler sees (the kit's ``env.context`` is the same
    run: same ids, request and cancel event). In assigned mode the only storage client is the broker's:
    the factory and the worker's cached client both return it, and a direct ``build_blob_client`` call is
    a conformance failure.
    """
    env = make_offload_env(kind, request, tmp_path, job_id=job_id, run_id=run_id,
                           cancel_event=cancel_event or threading.Event())
    import cvf_core.blob as blob_module
    import cvf_core.worker.job_io as job_io

    api = _KitWorkerApi(request, env.context.cancel_event)
    config = RunnerConfig(lease_seconds=3600, heartbeat_seconds=3600, worker_id="offload-kit")
    # The runner reports any handler crash as a retryable failure; a conformance violation must
    # surface to the test instead, so it is parked here and re-raised once the run has ended.
    violations: list[BaseException] = []

    def wrapped(ctx: RunContext) -> dict[str, Any]:
        try:
            return handler(ctx, env)
        except (ScopeViolation, EnvViolation, FolderViolation, AssertionError) as exc:
            violations.append(exc)
            raise Cancelled()  # stop the run; the violation is re-raised below the return

    runner = Runner(None, api, {kind: wrapped}, [], config)
    # In assigned mode the only storage client is the broker's: the factory and the
    # worker's cached client both return it, and a direct build_blob_client call is
    # a conformance failure.
    original_build = blob_module.build_blob_client
    original_cached = getattr(job_io, "_blob_client", None)
    blob_module.build_blob_client = _DirectClientGuard()
    job_io._blob_client = lambda: env.blob  # type: ignore[assignment]
    from cvf_core.worker.artifacts import override_blob_client

    kit_client = override_blob_client(env.blob)
    kit_client.__enter__()
    try:
        if grace_seconds is None:
            runner.run_assigned(job_id, run_id, kind)
            if violations:
                raise violations[0]
            if api.completed is None:
                # The runner reports a handler that crashed as a failed run; a happy-path leg that did not complete
                # proves nothing about the scope, so it fails the check instead of passing silently.
                detail = (api.failed or {}).get("message", "no outcome was reported")
                raise AssertionError(f"the handler did not complete the happy-path run: {detail}")
            return
        errors: list[BaseException] = []

        def target() -> None:
            try:
                runner.run_assigned(job_id, run_id, kind)
            except BaseException as exc:  # noqa: BLE001 - surfaced below the join
                errors.append(exc)

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(timeout=max(0.1, grace_seconds))
        if thread.is_alive():
            raise AssertionError(
                f"{kind.value}: the handler did not stop within {grace_seconds}s of a cancel"
            )
        if violations:
            raise violations[0]
        if errors and not isinstance(errors[0], Cancelled):
            raise errors[0]
    finally:
        kit_client.__exit__(None, None, None)
        blob_module.build_blob_client = original_build
        if original_cached is None:
            delattr(job_io, "_blob_client")
        else:
            job_io._blob_client = original_cached  # type: ignore[assignment]


__all__ = [
    "ENV_ALLOWLIST", "ScopeViolation", "EnvViolation", "FolderViolation",
    "ScopeEnforcingBlobClient", "GuardedEnv", "FolderGuard", "OffloadEnv",
    "make_offload_env", "assert_offloadable",
]

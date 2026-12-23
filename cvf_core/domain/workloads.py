"""The workload descriptors (``workloads.yaml``): where each workload may run, what it
needs and what it may read and write.

Loaded once and validated like ``catalog.yaml`` beside it. The API (placement, the
broker's scope, the targets list), the worker repositories (the offload conformance
test) and the bundle build all read this same declaration, so making a workload
offloadable is a change to the file plus its handler. Any mistake raises ``ValueError``
naming the entry.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from cvf_core.queue.messages import QUEUE_FOR_KIND, JobKind

WORKLOADS_PATH = Path(__file__).with_name("workloads.yaml")

_TARGETS = ("cloud", "machine")
_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
# A template: literal text with {placeholders} for the run's own ids and request fields.
_PLACEHOLDER = re.compile(r"\{([a-zA-Z0-9_.]+)\}")
# A version prefix the API built for a frozen dataset version (``{job_id}/{version_id}/``).
_VERSION_PREFIX = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_-]*/dsv_[0-9]+/$")


@dataclass(frozen=True)
class Resources:
    """What one run needs on a machine; the server matches it against what a connector offers."""

    gpus: int
    min_vram_mb: int
    min_compute_capability: str
    min_ram_mb: int
    scratch_gb: int


@dataclass(frozen=True)
class ArtifactRule:
    """One read or write grant, as a template over the run's request document.

    ``blob`` names one blob; ``prefix`` names a folder (and ``only`` limits it to the
    listed files and folders). ``when``/``unless`` name a request field: the rule applies
    only when that field is present (``when``) or absent (``unless``).
    """

    container: str
    blob: str | None = None
    prefix: str | None = None
    only: tuple[str, ...] = ()
    when: str | None = None
    unless: str | None = None


@dataclass(frozen=True)
class Artifacts:
    read: tuple[ArtifactRule, ...]
    write: tuple[ArtifactRule, ...]


@dataclass(frozen=True)
class WorkloadDescriptor:
    """The declaration of one workload (one ``JobKind``)."""

    kind: JobKind
    runtime: str
    targets: tuple[str, ...]
    resources: Resources | None
    # The order in a pool's waiting line (lower first); only offloadable kinds have one.
    priority: int | None
    max_runtime_minutes: int | None
    cancel_grace_seconds: int | None
    min_connector: str | None
    machine_default: bool
    visible: bool
    artifacts: Artifacts | None

    @property
    def offloadable(self) -> bool:
        """``machine`` among the targets: the kind may be sent to a connector."""
        return "machine" in self.targets


def _resources(raw: Any, where: str) -> Resources:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: 'resources' must be a mapping")
    gpus = raw.get("gpus")
    min_vram_mb = raw.get("min_vram_mb")
    min_ram_mb = raw.get("min_ram_mb")
    scratch_gb = raw.get("scratch_gb")
    for name, value in (
        ("gpus", gpus), ("min_vram_mb", min_vram_mb), ("min_ram_mb", min_ram_mb), ("scratch_gb", scratch_gb),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{where}: 'resources.{name}' must be a non-negative integer")
    capability = raw.get("min_compute_capability")
    if not isinstance(capability, str) or not re.fullmatch(r"\d+\.\d+", capability):
        raise ValueError(f"{where}: 'resources.min_compute_capability' must be a 'major.minor' string")
    return Resources(gpus, min_vram_mb, capability, min_ram_mb, scratch_gb)


def _rule(raw: Any, where: str) -> ArtifactRule:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping")
    container = raw.get("container")
    if not isinstance(container, str) or not container.strip():
        raise ValueError(f"{where} needs a non-empty 'container'")
    blob = raw.get("blob")
    prefix = raw.get("prefix")
    if (blob is None) == (prefix is None):
        raise ValueError(f"{where} needs exactly one of 'blob' or 'prefix'")
    for name, value in (("blob", blob), ("prefix", prefix)):
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{where}: '{name}' must be a non-empty string")
    only = raw.get("only")
    if only is not None:
        if not isinstance(only, list) or not all(isinstance(item, str) and item for item in only):
            raise ValueError(f"{where}: 'only' must be a list of non-empty strings")
    else:
        only = []
    when = raw.get("when")
    unless = raw.get("unless")
    if when is not None and not isinstance(when, str):
        raise ValueError(f"{where}: 'when' must be a field name")
    if unless is not None and not isinstance(unless, str):
        raise ValueError(f"{where}: 'unless' must be a field name")
    return ArtifactRule(container, blob, prefix, tuple(only), when, unless)


def _artifacts(raw: Any, where: str) -> Artifacts:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: 'artifacts' must be a mapping with 'read' and 'write'")
    read = raw.get("read")
    write = raw.get("write")
    for name, rules in (("read", read), ("write", write)):
        if not isinstance(rules, list):
            raise ValueError(f"{where}: 'artifacts.{name}' must be a list")
    return Artifacts(tuple(_rule(r, f"{where}: artifacts.{name}[{i}]") for i, r in enumerate(read)),
                     tuple(_rule(r, f"{where}: artifacts.write[{i}]") for i, r in enumerate(write)))


def _descriptor(kind: JobKind, raw: Any, where: str) -> WorkloadDescriptor:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be a mapping")
    known = {"runtime", "targets", "resources", "priority", "max_runtime_minutes", "cancel_grace_seconds",
             "min_connector", "machine_default", "visible", "artifacts"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    runtime = raw.get("runtime")
    if not isinstance(runtime, str) or not runtime.strip():
        raise ValueError(f"{where} needs a non-empty 'runtime'")
    targets = raw.get("targets")
    if not isinstance(targets, list) or not targets or not set(targets) <= set(_TARGETS) or len(set(targets)) != len(targets):
        raise ValueError(f"{where}: 'targets' must be a non-empty list drawn from {list(_TARGETS)}")
    offloadable = "machine" in targets

    resources = _resources(raw["resources"], where) if "resources" in raw else None
    priority = raw.get("priority")
    if priority is not None and (not isinstance(priority, int) or isinstance(priority, bool) or priority < 0):
        raise ValueError(f"{where}: 'priority' must be a non-negative integer")
    max_runtime = raw.get("max_runtime_minutes")
    if max_runtime is not None and (not isinstance(max_runtime, int) or isinstance(max_runtime, bool) or max_runtime <= 0):
        raise ValueError(f"{where}: 'max_runtime_minutes' must be a positive integer")
    grace = raw.get("cancel_grace_seconds")
    if grace is not None and (not isinstance(grace, int) or isinstance(grace, bool) or grace < 0):
        raise ValueError(f"{where}: 'cancel_grace_seconds' must be a non-negative integer")
    min_connector = raw.get("min_connector")
    if min_connector is not None and (not isinstance(min_connector, str) or not _VERSION.fullmatch(min_connector)):
        raise ValueError(f"{where}: 'min_connector' must be a 'major.minor.patch' string")
    # YAML 1.1 reads a bare ``on``/``off`` as a boolean, so accept both spellings.
    machine_default = raw.get("machine_default", "off")
    if machine_default not in ("on", "off", True, False):
        raise ValueError(f"{where}: 'machine_default' must be 'on' or 'off'")
    visible = raw.get("visible", True)
    if not isinstance(visible, bool):
        raise ValueError(f"{where}: 'visible' must be a boolean")
    artifacts = _artifacts(raw["artifacts"], where) if "artifacts" in raw else None

    if offloadable:
        missing = [name for name, value in (
            ("resources", resources), ("artifacts", artifacts), ("priority", priority),
            ("max_runtime_minutes", max_runtime), ("min_connector", min_connector),
        ) if value is None]
        if missing:
            raise ValueError(f"{where}: an offloadable kind must declare {missing}")
    else:
        extra = [name for name, value in (
            ("resources", resources), ("artifacts", artifacts), ("priority", priority),
            ("max_runtime_minutes", max_runtime), ("min_connector", min_connector),
        ) if value is not None]
        if extra:
            raise ValueError(f"{where}: a kind that never runs on a machine must not declare {extra}")

    return WorkloadDescriptor(
        kind, runtime, tuple(targets), resources, priority, max_runtime, grace,
        min_connector, machine_default in ("on", True), visible, artifacts,
    )


def parse_workloads(text: str) -> dict[JobKind, WorkloadDescriptor]:
    """Parse and validate the file. Every rule of the descriptor contract is checked here."""
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("workloads.yaml: expected a mapping with 'version: 1'")
    raw = data.get("workloads")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("workloads.yaml: 'workloads' must be a non-empty mapping")

    descriptors: dict[JobKind, WorkloadDescriptor] = {}
    for name, entry in raw.items():
        where = f"workloads.yaml: {name}"
        try:
            kind = JobKind(name)
        except ValueError:
            raise ValueError(f"{where} is not a JobKind") from None
        if kind in descriptors:
            raise ValueError(f"{where}: duplicate descriptor")
        descriptors[kind] = _descriptor(kind, entry, where)

    missing = [kind.value for kind in JobKind if kind not in descriptors]
    if missing:
        raise ValueError(f"workloads.yaml: no descriptor for {missing}")

    for kind, descriptor in descriptors.items():
        if not descriptor.offloadable:
            continue
        if descriptor.artifacts is None or (not descriptor.artifacts.read and not descriptor.artifacts.write):
            raise ValueError(f"workloads.yaml: {kind.value}: an offloadable kind needs at least one artifact rule")
        for rule in (*descriptor.artifacts.read, *descriptor.artifacts.write):
            for value in (rule.blob, rule.prefix):
                if value is None:
                    continue
                for placeholder in _PLACEHOLDER.findall(value):
                    if placeholder not in ("job_id", "run_id"):
                        # Anything else is a dotted path into the request document.
                        if not re.fullmatch(r"[a-zA-Z0-9_]+(\.[a-zA-Z0-9_]+)*", placeholder):
                            raise ValueError(
                                f"workloads.yaml: {kind.value}: template placeholder {placeholder!r} may only be "
                                "'job_id', 'run_id' or a dotted path of the request document"
                            )
            # A prefix must end in '/' after substitution; the one exception is a template
            # that names a version prefix the API built (``{version_prefix}``), whose value
            # already ends in '/'.
            if rule.prefix is not None and not (
                rule.prefix.endswith("/") or rule.prefix.endswith("{version_prefix}")
            ):
                raise ValueError(f"workloads.yaml: {kind.value}: a 'prefix' template must end in '/'")
            if rule.only and rule.blob is not None:
                raise ValueError(f"workloads.yaml: {kind.value}: 'only' limits a 'prefix', not a 'blob'")
            if rule.when and rule.unless:
                raise ValueError(f"workloads.yaml: {kind.value}: a rule cannot have both 'when' and 'unless'")

    for kind in JobKind:
        d = descriptors[kind]
        if "cloud" in d.targets and kind not in QUEUE_FOR_KIND:
            raise ValueError(f"workloads.yaml: {kind.value} runs in the cloud but has no queue entry")
        if "cloud" not in d.targets and kind in QUEUE_FOR_KIND:
            raise ValueError(f"workloads.yaml: {kind.value} never runs in the cloud but has a queue entry")

    return descriptors


@dataclass(frozen=True)
class _ResolvedRule:
    """An artifact rule after substitution and normalization."""

    container: str
    blob: str | None
    prefix: str | None
    only: tuple[str, ...]


def _normalize(name: str) -> str:
    """A blob name or prefix in its one normal form, or ValueError.

    Refused: an empty name, a backslash, a control character, and an empty, ``.`` or ``..`` segment (so no leading
    ``/`` and no ``//``). One trailing ``/`` is allowed, because a prefix ends in it. The name is never repaired:
    the broker signs the name it is asked about, so a repaired spelling would be a blob the rules never named.
    """
    if not isinstance(name, str) or not name or "\\" in name or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError(f"hostile blob name: {name!r}")
    body = name[:-1] if name.endswith("/") else name
    if not body or any(part in ("", ".", "..") for part in body.split("/")):
        raise ValueError(f"hostile blob name: {name!r}")
    return name


def _lookup(document: dict[str, Any], dotted: str) -> Any:
    """Follow a dotted path into the request document; ``None`` when missing."""
    value: Any = document
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _substitute(template: str, request: dict[str, Any], job_id: str, run_id: str) -> str | None:
    """Substitute the placeholders; ``None`` when a referenced request field is missing or not a string."""
    missing = False

    def replace(match: re.Match[str]) -> str:
        nonlocal missing
        name = match.group(1)
        if name == "job_id":
            return job_id
        if name == "run_id":
            return run_id
        value = _lookup(request, name)
        if not isinstance(value, str) or not value:
            missing = True
            return ""
        return value

    if _PLACEHOLDER.search(template) is None:
        return template
    result = _PLACEHOLDER.sub(replace, template)
    return None if missing else result


class Scope:
    """What one run attempt may read and write through the artifact broker."""

    def __init__(self, read: tuple[_ResolvedRule, ...], write: tuple[_ResolvedRule, ...]) -> None:
        self._read = read
        self._write = write

    def allows(self, container: str, name: str, mode: str) -> bool:
        """Whether the run may touch ``container/name`` in ``mode`` (``"read"`` or ``"write"``)."""
        if mode not in ("read", "write"):
            raise ValueError(f"mode must be 'read' or 'write', got {mode!r}")
        # A name that is not already in normal form is refused, not repaired: "/key" and "key" are two different
        # blobs in storage, and the broker signs the name it was asked about, so approving the repaired spelling
        # would approve a blob the rules never named.
        try:
            normalized = _normalize(name)
        except ValueError:
            return False
        if normalized != name:
            return False
        for rule in self._read if mode == "read" else self._write:
            if rule.container != container:
                continue
            if rule.blob is not None:
                if normalized == rule.blob:
                    return True
            elif rule.prefix is not None:
                if not normalized.startswith(rule.prefix):
                    continue
                if not rule.only:
                    return True
                rest = normalized[len(rule.prefix):]
                # A listed folder (ending '/') matches by prefix; a listed file matches exactly.
                if any(rest == item or (item.endswith("/") and rest.startswith(item)) for item in rule.only):
                    return True
        return False


def scope_for(kind: JobKind | str, request: dict[str, Any], job_id: str, run_id: str) -> Scope:
    """Evaluate the kind's artifact templates over the run's request document.

    Pure: the same inputs always give the same scope. A template whose request field
    is missing or not a string makes that rule not apply (``when``/``unless`` make that
    explicit). Every value is normalized (no ``..``, no leading ``/``, no backslash);
    a ``prefix`` must end in ``/`` after substitution unless it names a version prefix
    the API built.
    """
    d = descriptor(kind)
    if d.artifacts is None:
        return Scope((), ())

    def resolve(rules: tuple[ArtifactRule, ...]) -> tuple[_ResolvedRule, ...]:
        resolved: list[_ResolvedRule] = []
        for rule in rules:
            if rule.when is not None and not isinstance(_lookup(request, rule.when), str):
                continue
            if rule.unless is not None and isinstance(_lookup(request, rule.unless), str):
                continue
            blob = _substitute(rule.blob, request, job_id, run_id) if rule.blob is not None else None
            prefix = _substitute(rule.prefix, request, job_id, run_id) if rule.prefix is not None else None
            if (rule.blob is not None and blob is None) or (rule.prefix is not None and prefix is None):
                continue
            try:
                # A substituted name must already be in normal form: a leading '/' or a backslash would be
                # repaired by _normalize into a different blob than the one the request named, so the rule
                # does not apply at all.
                if blob is not None and _normalize(blob) != blob:
                    raise ValueError("name is not in normal form")
                if prefix is not None and _normalize(prefix) != prefix:
                    raise ValueError("name is not in normal form")
            except ValueError:
                # A substituted value that cannot be normalized (traversal, absolute path,
                # backslash) makes the rule not apply: fail closed, never widen the scope.
                continue
            if prefix is not None and not prefix.endswith("/") and not _VERSION_PREFIX.fullmatch(prefix):
                raise ValueError(f"scope for {d.kind.value}: prefix {prefix!r} does not end in '/'")
            resolved.append(_ResolvedRule(rule.container, blob, prefix, rule.only))
        return tuple(resolved)

    return Scope(resolve(d.artifacts.read), resolve(d.artifacts.write))


@lru_cache(maxsize=1)
def load_workloads() -> dict[JobKind, WorkloadDescriptor]:
    return parse_workloads(WORKLOADS_PATH.read_text(encoding="utf-8"))


def descriptor(kind: JobKind | str) -> WorkloadDescriptor:
    """The declaration of one workload; every JobKind has exactly one."""
    if not isinstance(kind, JobKind):
        kind = JobKind(kind)
    return load_workloads()[kind]


def offloadable(kind: JobKind | str) -> bool:
    """Whether the kind may be sent to a connector by any path."""
    return descriptor(kind).offloadable


def visible_offloadable() -> tuple[JobKind, ...]:
    """The offloadable kinds the UI may offer in a picker (the canary is not among them)."""
    return tuple(
        kind for kind, d in load_workloads().items() if d.offloadable and d.visible
    )


__all__ = [
    "ArtifactRule", "Artifacts", "Resources", "Scope", "WorkloadDescriptor",
    "descriptor", "offloadable", "scope_for", "visible_offloadable", "parse_workloads", "load_workloads",
]

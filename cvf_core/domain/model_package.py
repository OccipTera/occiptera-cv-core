"""The model package: what a finished training run stores next to its weights, and how to read it back safely.

A package is a ``model.json`` (schema ``cvf.model-package`` version 1) plus the files it lists: the weights, in
the family's own format, and the licence record and texts. ``model.json`` is camelCase JSON; every file has a
size and a SHA-256. The weights keep their existing blob (``models/best.pt``): the manifest names them
``weights/<name>`` and says where they are, so nothing is copied. ``exports`` lists converted copies of the
weights (``exports/<name>``, one ``ExportEntry`` each; empty until a run is exported). Exports never appear in ``files``.

``build_manifest`` is the trusted writer (it refuses anything the reader would refuse). ``parse_manifest`` is the
untrusted reader: the stored bytes can be written by a connector on a user's machine, so it never raises and
returns ``None`` for anything it does not fully accept. Standard library only, so the API can import it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from cvf_core.domain.training_contract import _EXTENSION, EXPORT_FORMATS, load_training_contract

SCHEMA = "cvf.model-package"
SCHEMA_VERSION = 1
PACKAGE_DIR = "models/package/"
MANIFEST_FILE = "model.json"
WEIGHTS_BLOB = "models/best.pt"
MAX_MANIFEST_BYTES = 64 * 1024
MAX_FILES = 32
MAX_EXPORTS = 16
MAX_CLASS_NAMES = 1000
MAX_CLASS_NAME = 100
MAX_METRICS = 64
MAX_STRING_BYTES = 48 * 1024
_MAX_EXACT = 2 ** 53
_MAX_TEXT = 200
_MAX_INPUT_SIZE = 16384
_KINDS = ("weights", "licence", "exports")
_ROLES = {"weights": "weights", "licence": "licence"}  # file role by its folder; exports have their own list
# An export's id: ``mx_`` and 16 lowercase hex digits. Always matched with fullmatch.
EXPORT_ID = re.compile(r"mx_[0-9a-f]{16}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,99}", re.ASCII)
_METRIC_KEY = re.compile(r"[A-Za-z0-9_]{1,40}", re.ASCII)
_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_DOWNLOAD_NAME = re.compile(r"[A-Za-z0-9._+-]{1,150}", re.ASCII)
_DIGITS = re.compile(r"[0-9]+", re.ASCII)
_TOP_KEYS = {
    "schema", "schemaVersion", "runId", "baseModel", "family", "task", "weights", "classNames", "inputSize",
    "metrics", "dataset", "contractVersion", "coreVersion", "createdAt", "files", "exports",
}


@dataclass(frozen=True)
class FileEntry:
    """One file of a package: its name inside the package, the blob that holds it, its size and SHA-256."""

    path: str
    blob: str
    size: int
    sha256: str
    role: str


@dataclass(frozen=True)
class ExportEntry:
    """One export of a package: its format, its name inside the package, the blob that holds it, size and SHA-256."""

    format: str
    path: str
    blob: str
    size: int
    sha256: str


def package_path_ok(path: Any) -> bool:
    """True for ``weights/<name>``, ``licence/<name>`` or ``exports/<name>`` with a plain ASCII file name."""
    if not isinstance(path, str):
        return False
    kind, sep, name = path.partition("/")
    if not sep or kind not in _KINDS:
        return False
    return _NAME.fullmatch(name) is not None and name not in (".", "..")


def _has_control(value: str) -> bool:
    return any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") for c in value)


def _clean(value: str) -> str:
    return "".join(c for c in value if unicodedata.category(c) not in ("Cc", "Cf", "Zl", "Zp"))


def model_class_names(names: Mapping[Any, Any]) -> list[str]:
    """The class names in model index order: sorted by integer class id, as ``class_id_remap`` numbers them.

    Control characters are removed and each name is cut to 100 characters; a key that is not a whole number
    (or a value that is not text) is skipped.
    """
    by_id: dict[int, str] = {}
    for key, value in names.items():
        if isinstance(key, bool) or not isinstance(value, str):
            continue
        if isinstance(key, int):
            class_id = key
        elif isinstance(key, str) and _DIGITS.fullmatch(key) and len(key) <= 18:
            class_id = int(key)
        else:
            continue
        if class_id < 0:
            continue
        by_id[class_id] = _clean(value)[:MAX_CLASS_NAME]
    return [by_id[k] for k in sorted(by_id)]


def sha256_chunks(chunks: Iterable[bytes]) -> tuple[int, str]:
    """``(size, hex digest)`` of the bytes in ``chunks``."""
    digest = hashlib.sha256()
    size = 0
    for chunk in chunks:
        digest.update(chunk)
        size += len(chunk)
    return size, digest.hexdigest()


def sha256_file(path: str | os.PathLike[str]) -> tuple[int, str]:
    """``(size, hex digest)`` of a file, read in 1 MiB pieces."""

    def pieces() -> Iterable[bytes]:
        with open(path, "rb") as handle:
            while chunk := handle.read(1024 * 1024):
                yield chunk

    return sha256_chunks(pieces())


def download_filename(base_model: str, run_id: str, weights_file: str) -> str:
    """The file name a weights download is saved as: ``<base_model>-<run_id><extension>``.

    Used in a ``Content-Disposition`` header, so the whole name must be plain (letters, digits and ``._+-``,
    at most 150, no ``..``); otherwise ``model-<run_id>.pt`` (or ``model.pt`` when the run id is not plain).
    """
    extension = os.path.splitext(weights_file)[1] if isinstance(weights_file, str) else ""
    name = f"{base_model}-{run_id}{extension}"
    if base_model and _plain_name(name):
        return name
    fallback = f"model-{run_id}.pt"
    return fallback if _plain_name(fallback) else "model.pt"


def export_name(export_id: str, extension: str) -> str:
    """The package path of an export: ``exports/<export_id><extension>``.

    Raises ValueError unless ``export_id`` is a whole ``mx_`` id, ``extension`` is a dot and lowercase letters or
    digits (the contract's rule) and the result passes ``package_path_ok``.
    """
    if not isinstance(export_id, str) or EXPORT_ID.fullmatch(export_id) is None:
        raise ValueError("not an export id")
    if not isinstance(extension, str) or _EXTENSION.fullmatch(extension) is None:
        raise ValueError("not an export file extension")
    path = f"exports/{export_id}{extension}"
    if not package_path_ok(path):
        raise ValueError("not a package path")
    return path


def export_download_filename(base_model: str, run_id: str, extension: str) -> str:
    """The file name an export download is saved as: ``<base_model>-<run_id><extension>``.

    The rule of ``download_filename``: the whole name must be plain, otherwise ``model-<run_id><extension>``
    (or ``model<extension>`` when that is not plain either).
    """
    name = f"{base_model}-{run_id}{extension}"
    if base_model and _plain_name(name):
        return name
    fallback = f"model-{run_id}{extension}"
    if _plain_name(fallback):
        return fallback
    return f"model{extension}" if _plain_name(f"model{extension}") else "model"


def _plain_name(name: Any) -> bool:
    return isinstance(name, str) and _DOWNLOAD_NAME.fullmatch(name) is not None and ".." not in name


def build_manifest(
    *,
    run_id: str,
    base_model: str,
    family: str,
    task: str,
    weights_file: str,
    weights_format: str,
    class_names: list[str],
    input_size: int,
    metrics: Mapping[str, Any],
    job_id: str,
    version_id: str,
    files: Iterable[FileEntry],
    created_at: str,
    exports: Iterable[ExportEntry] = (),
) -> dict[str, Any]:
    """The ``model.json`` document for one run. Raises ValueError for anything ``parse_manifest`` would refuse."""
    from cvf_core.domain.licences import _core_version
    document = {
        "schema": SCHEMA,
        "schemaVersion": SCHEMA_VERSION,
        "runId": run_id,
        "baseModel": base_model,
        "family": family,
        "task": task,
        "weights": {"file": f"weights/{weights_file}", "format": weights_format},
        "classNames": list(class_names),
        "inputSize": input_size,
        "metrics": dict(metrics),
        "dataset": {"jobId": job_id, "versionId": version_id},
        "contractVersion": load_training_contract().version,
        "coreVersion": _core_version(),
        "createdAt": created_at,
        "files": [
            {"path": f.path, "blob": f.blob, "role": f.role, "size": f.size, "sha256": f.sha256} for f in files
        ],
        "exports": [
            {"format": e.format, "path": e.path, "blob": e.blob, "size": e.size, "sha256": e.sha256}
            for e in exports
        ],
    }
    try:
        text = json.dumps(document, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"model package is not plain JSON: {type(exc).__name__}") from None
    if parse_manifest(text.encode("utf-8")) is None:
        raise ValueError("model package does not satisfy the model.json rules")
    return document


# ---------------------------------------------------------------------------------------------
# The untrusted reader
# ---------------------------------------------------------------------------------------------


def _refuse_constant(_name: str) -> Any:
    raise ValueError("NaN and Infinity are not allowed")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and abs(value) < _MAX_EXACT


class _RefusedError(Exception):
    pass


def _text(value: Any, budget: list[int], limit: int = _MAX_TEXT) -> str:
    """A plain non-empty string within ``limit`` characters; its length is taken from the string budget."""
    if not isinstance(value, str) or not value or len(value) > limit or _has_control(value):
        raise _RefusedError
    budget[0] += len(value.encode("utf-8"))
    return value


def _check(doc: Any) -> None:
    if not isinstance(doc, dict) or set(doc) != _TOP_KEYS:
        raise _RefusedError
    budget = [0]
    if doc["schema"] != SCHEMA or not _is_int(doc["schemaVersion"]) or doc["schemaVersion"] != SCHEMA_VERSION:
        raise _RefusedError
    for key in ("runId", "baseModel", "family", "task"):
        _text(doc[key], budget)
    if not _is_int(doc["inputSize"]) or not 1 <= doc["inputSize"] <= _MAX_INPUT_SIZE:
        raise _RefusedError
    if not _is_int(doc["contractVersion"]) or not 1 <= doc["contractVersion"] < _MAX_EXACT:
        raise _RefusedError
    _text(doc["coreVersion"], budget, 40)
    created = _text(doc["createdAt"], budget, 64)
    try:
        datetime.fromisoformat(created)
    except ValueError:
        raise _RefusedError from None
    dataset = doc["dataset"]
    if not isinstance(dataset, dict) or set(dataset) != {"jobId", "versionId"}:
        raise _RefusedError
    _text(dataset["jobId"], budget)
    _text(dataset["versionId"], budget)
    names = doc["classNames"]
    if not isinstance(names, list) or len(names) > MAX_CLASS_NAMES:
        raise _RefusedError
    for name in names:
        if not isinstance(name, str) or len(name) > MAX_CLASS_NAME or _has_control(name):
            raise _RefusedError
        budget[0] += len(name.encode("utf-8"))
    metrics = doc["metrics"]
    if not isinstance(metrics, dict) or len(metrics) > MAX_METRICS:
        raise _RefusedError
    for key, value in metrics.items():
        if not _METRIC_KEY.fullmatch(key) or not _is_number(value):
            raise _RefusedError
        budget[0] += len(key)
    weights = doc["weights"]
    if not isinstance(weights, dict) or set(weights) != {"file", "format"}:
        raise _RefusedError
    weights_file = _text(weights["file"], budget)
    _text(weights["format"], budget, 40)
    if not package_path_ok(weights_file) or not weights_file.startswith("weights/"):
        raise _RefusedError
    file_paths = _check_files(doc["files"], weights_file, budget)
    _check_exports(doc["exports"], file_paths, budget)
    if budget[0] > MAX_STRING_BYTES:
        raise _RefusedError


def _check_files(files: Any, weights_file: str, budget: list[int]) -> set[str]:
    if not isinstance(files, list) or not 1 <= len(files) <= MAX_FILES:
        raise _RefusedError
    seen: set[str] = set()
    weights_entries = 0
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "blob", "role", "size", "sha256"}:
            raise _RefusedError
        path, blob, role = entry["path"], entry["blob"], entry["role"]
        if not package_path_ok(path) or not isinstance(role, str) or path.lower() in seen:
            raise _RefusedError
        seen.add(path.lower())
        folder = path.partition("/")[0]
        if _ROLES.get(folder) != role:
            raise _RefusedError
        if role == "weights":
            weights_entries += 1
            if path != weights_file or blob != WEIGHTS_BLOB:
                raise _RefusedError
        elif blob != PACKAGE_DIR + path:
            raise _RefusedError
        if not _is_int(entry["size"]) or not 0 <= entry["size"] < _MAX_EXACT:
            raise _RefusedError
        if not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"]):
            raise _RefusedError
        budget[0] += len(path) + len(blob) + len(role) + 64
    if weights_entries != 1:
        raise _RefusedError
    return seen


def _export_extensions() -> dict[str, str]:
    """The file extension the contract gives each export format."""
    return {e.format: e.extension for f in load_training_contract().families for e in f.exports}


def _check_exports(exports: Any, file_paths: set[str], budget: list[int]) -> None:
    if not isinstance(exports, list) or len(exports) > MAX_EXPORTS:
        raise _RefusedError
    seen: set[str] = set()
    for entry in exports:
        if not isinstance(entry, dict) or set(entry) != {"format", "path", "blob", "size", "sha256"}:
            raise _RefusedError
        fmt, path, blob = entry["format"], entry["path"], entry["blob"]
        if not isinstance(fmt, str) or fmt not in EXPORT_FORMATS:
            raise _RefusedError
        extension = _export_extensions().get(fmt)
        if extension is None or not isinstance(path, str) or not path.startswith("exports/"):
            raise _RefusedError
        stem = path[len("exports/"):]
        if not stem.endswith(extension) or EXPORT_ID.fullmatch(stem[: -len(extension)]) is None:
            raise _RefusedError
        if not package_path_ok(path):
            raise _RefusedError
        # One name once, whatever its case, and never one a file already has.
        if path.lower() in seen or path.lower() in file_paths:
            raise _RefusedError
        seen.add(path.lower())
        if blob != PACKAGE_DIR + path:
            raise _RefusedError
        if not _is_int(entry["size"]) or not 0 <= entry["size"] < _MAX_EXACT:
            raise _RefusedError
        if not isinstance(entry["sha256"], str) or not _SHA256.fullmatch(entry["sha256"]):
            raise _RefusedError
        budget[0] += len(fmt) + len(path) + len(blob) + 64


def parse_manifest(raw: Any) -> dict[str, Any] | None:
    """The parsed ``model.json`` when every rule holds, else ``None``. Never raises.

    ``raw`` is untrusted bytes. Refused: more than 64 KiB, not UTF-8 JSON, NaN or Infinity, a repeated key,
    another schema or version, a wrong type anywhere (a boolean is not a number), a path or blob outside the
    package rules, a bad checksum, more than 32 files, a repeated path, not exactly one weights entry, an export
    that is not exactly ``format``, ``path``, ``blob``, ``size`` and ``sha256`` with a known format, an
    ``exports/mx_<16 hex><extension>`` path with the extension the contract gives that format, its own blob, a good size and checksum, more than 16 exports, an export path repeated or
    also listed in ``files``, too many or too long class names, too many or malformed metrics, or more than 48 KiB of
    text in all.
    """
    try:
        if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_MANIFEST_BYTES:
            return None
        doc = json.loads(
            bytes(raw).decode("utf-8"), parse_constant=_refuse_constant, object_pairs_hook=_no_duplicates
        )
        _check(doc)
        return doc
    except (_RefusedError, ValueError, RecursionError, OverflowError, UnicodeError, TypeError, KeyError, AttributeError):
        return None


__all__ = [
    "SCHEMA", "SCHEMA_VERSION", "PACKAGE_DIR", "MANIFEST_FILE", "WEIGHTS_BLOB", "MAX_MANIFEST_BYTES", "MAX_FILES",
    "MAX_CLASS_NAMES", "MAX_CLASS_NAME", "MAX_METRICS", "MAX_EXPORTS", "EXPORT_ID", "FileEntry", "ExportEntry",
    "export_name", "export_download_filename", "build_manifest", "parse_manifest",
    "model_class_names", "package_path_ok", "sha256_file", "sha256_chunks", "download_filename",
]

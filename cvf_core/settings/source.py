"""Where settings come from: the environment's App Configuration store, local profile files and the process environment.

Layers, later ones win (the code defaults in the loaders sit below all of them):

1. Azure App Configuration: every key with the label ``APP_CONFIG_LABEL`` in the store at ``APP_CONFIG_ENDPOINT``. Secrets are
   Key Vault references, resolved here with the same credential.
2. Profile files (local runs only): ``<CVF_CONFIG_DIR>/<CVF_PROFILE>.yaml``, then ``<profile>.<overlay>.yaml`` for each name in
   ``CVF_CONFIG_OVERLAYS`` that exists, then the personal files ``me.yaml`` (every profile) and ``<profile>.me.yaml`` (this
   profile only), when they exist. A file may ``include`` other profiles of the same folder.
   A key set to null removes the value a lower layer gave it, so the code default applies. ``require: [NAME, ...]`` lists settings that
   must have a value after all layers are merged (for example a developer's own queue prefix, which lives in ``me.yaml``).
3. The process environment.

:func:`apply_settings_sources` runs once per process. It writes every value from layers 1 and 2 into ``os.environ`` unless the
environment already sets that variable (an empty value counts as unset, as it does for the loaders). The loaders keep reading the
environment exactly as before, child processes inherit the merged result without another fetch, and when no profile and no store
are named nothing changes at all.

A worker in ``assigned`` mode (a user's machine) never reads a store or a profile: it holds no Azure credential and the connector
gives it everything it needs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, MutableMapping

logger = logging.getLogger("cvf_core.settings")

# Read from the environment or a profile file only; a store cannot say which store to read, or who this process is.
BOOTSTRAP_KEYS = frozenset({
    "CVF_PROFILE", "CVF_CONFIG_DIR", "CVF_CONFIG_OVERLAYS", "CVF_SETTINGS_LOADED",
    "APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL", "APP_CONFIG_CACHE_SECONDS",
    "AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET",
})
# What this process is rather than where the environment's resources are: set by compose or the deployment, never by a store.
PROCESS_KEYS = frozenset({
    "WORKER_MODE", "WORKER_QUEUES", "CUDA_VISIBLE_DEVICES", "API_HOST", "API_PORT", "UPLOAD_DIR",
    "WORKER_LIVENESS_FILE", "FOUNDRY_RUN_DIR", "FOUNDRY_CACHE_DIR", "FOUNDRY_JOB_ID", "FOUNDRY_ATTEMPT_ID", "FOUNDRY_KIND",
    "FOUNDRY_WORKER_ID",
})
LOADED_MARKER = "CVF_SETTINGS_LOADED"
KEYVAULT_REF_CONTENT_TYPE = "application/vnd.microsoft.appconfig.keyvaultref+json"
_KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")
_PROFILE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_DELETE = object()


class SettingsSourceError(ValueError):
    """A settings source is named but cannot be read, or holds something it must not. The message says what to change."""


def looks_secret(name: str) -> bool:
    """A setting whose value is a credential: it may come from Key Vault or the environment, never from a file or a plain value."""
    return (
        name.endswith(("_SECRET", "_KEY", "_PASSWORD", "_TOKEN"))
        or "CONNECTION_STRING" in name
        or name in {"AZURE_STORAGE_SAS_TOKEN"}
    )


def _is_emulator_value(value: str) -> bool:
    """Azurite's well-known development account (a public key, documented by Microsoft) may sit in a local profile."""
    return "AccountName=devstoreaccount1" in value or value.strip() == "UseDevelopmentStorage=true"


@dataclass
class SourceReport:
    """What :func:`apply_settings_sources` did: which files and store it read, and where each value it knows of came from."""

    profile: str = ""
    files: list[str] = field(default_factory=list)
    endpoint: str = ""
    label: str = ""
    cached: bool = False
    inherited: bool = False
    # key -> "appconfig:<label>" | "file:<name>" | "env"; names only, never values.
    origins: dict[str, str] = field(default_factory=dict)
    # Keys this process wrote into the environment (removed again by reset_settings_sources).
    injected: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.inherited:
            return "settings: inherited from the parent process"
        store = f"{self.endpoint} [{self.label}]" + (" (cached)" if self.cached else "") if self.endpoint else "none"
        overridden = sum(1 for origin in self.origins.values() if origin == "env")
        return (
            f"settings: profile={self.profile or 'none'} files={','.join(self.files) or 'none'} appconfig={store} "
            f"keys={len(self.origins)} env-overrides={overridden}"
        )


# -- profile files ------------------------------------------------------------------------------------------------------


def _find_config_dir(profile: str, start: Path) -> Path:
    """``config/`` or ``dev/config/`` holding ``<profile>.yaml``, in ``start`` or one of its parents (runs from an IDE)."""
    for folder in (start, *start.parents):
        for candidate in (folder / "config", folder / "dev" / "config"):
            if (candidate / f"{profile}.yaml").is_file():
                return candidate
    raise SettingsSourceError(
        f"CVF_PROFILE={profile} but no {profile}.yaml was found in config/ or dev/config/ of {start} or its parents. "
        "Set CVF_CONFIG_DIR to the folder that holds the profiles (the workspace's dev/config)."
    )


def _as_list(path: Path, key: str, value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    raise SettingsSourceError(f"{path.name}: {key} must be a list")


def _scalar(path: Path, key: str, value: Any) -> Any:
    if value is None:
        return _DELETE
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    if isinstance(value, list) and all(isinstance(item, (int, float, str)) and not isinstance(item, bool) for item in value):
        return ",".join(str(item) for item in value)
    raise SettingsSourceError(f"{path.name}: {key} must be a single value or a list of values")


def _read_profile_file(path: Path, folder: Path, seen: tuple[Path, ...], read: list[str],
                       required: list[tuple[str, str]], origins: dict[str, str]) -> dict[str, Any]:
    """The values of one file with its includes first; ``origins`` gets the file each key was last set by."""
    # Imported here: only a process that reads a profile file needs it, and a worker image that names none may not ship PyYAML.
    import yaml

    if path in seen:
        raise SettingsSourceError(f"{path.name}: the profiles include each other ({' -> '.join(p.name for p in (*seen, path))})")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as error:
        raise SettingsSourceError(f"{path.name} is not valid YAML: {error}") from None
    if not isinstance(data, dict):
        raise SettingsSourceError(f"{path.name} must be a mapping of SETTING: value")
    values: dict[str, Any] = {}
    for name in _as_list(path, "require", data.pop("require", None)):
        if not isinstance(name, str) or not _KEY.match(name):
            raise SettingsSourceError(f"{path.name}: require lists setting names (UPPER_CASE), got {name!r}")
        required.append((name, path.name))
    includes = data.pop("include", None) or []
    for name in [includes] if isinstance(includes, str) else includes:
        if not isinstance(name, str) or not _PROFILE.match(name.removesuffix(".yaml")):
            raise SettingsSourceError(f"{path.name}: include names a profile in the same folder, got {name!r}")
        included = folder / f"{name.removesuffix('.yaml')}.yaml"
        if not included.is_file():
            raise SettingsSourceError(f"{path.name} includes {included.name}, which does not exist in {folder}")
        values.update(_read_profile_file(included, folder, (*seen, path), read, required, origins))
    for key, raw in data.items():
        if not isinstance(key, str) or not _KEY.match(key):
            raise SettingsSourceError(f"{path.name}: {key!r} is not a setting name (UPPER_CASE)")
        value = _scalar(path, key, raw)
        if value is not _DELETE and looks_secret(key) and not _is_emulator_value(value):
            raise SettingsSourceError(
                f"{path.name}: {key} is a secret and must not be in a profile file. Put it in dev/.secrets.env (local) "
                "or Key Vault (referenced from App Configuration)."
            )
        values[key] = value
        origins[key] = f"file:{path.name}"
    read.append(path.name)
    return values


def read_profile(profile: str, config_dir: Path | None, overlays: Iterable[str], *, start: Path | None = None,
                 required: list[tuple[str, str]] | None = None,
                 ) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """The merged profile values (null = remove), the file names read in order, and the file each key came from.

    ``required`` collects the ``require`` entries as (setting, file that asked for it)."""
    if not _PROFILE.match(profile):
        raise SettingsSourceError(f"CVF_PROFILE must be lower-case letters, digits and dashes, got {profile!r}")
    folder = config_dir or _find_config_dir(profile, start or Path.cwd())
    main = folder / f"{profile}.yaml"
    if not main.is_file():
        raise SettingsSourceError(f"CVF_PROFILE={profile} but {main} does not exist")
    paths = [main]
    for overlay in overlays:
        if not _PROFILE.match(overlay):
            raise SettingsSourceError(f"CVF_CONFIG_OVERLAYS lists {overlay!r}, which is not a valid name")
        candidate = folder / f"{profile}.{overlay}.yaml"
        if candidate.is_file():
            paths.append(candidate)
    for personal in ("me.yaml", f"{profile}.me.yaml"):
        if (folder / personal).is_file():
            paths.append(folder / personal)
    merged: dict[str, Any] = {}
    origins: dict[str, str] = {}
    read: list[str] = []
    asked = required if required is not None else []
    for path in paths:
        merged.update(_read_profile_file(path, folder, (), read, asked, origins))
    return merged, read, origins


# -- App Configuration ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreItem:
    """One key-value as the store holds it: a plain value, or a Key Vault reference (``secret_uri``)."""

    key: str
    value: str = ""
    secret_uri: str = ""


# (endpoint, label) -> the store's items. Tests and tools pass their own.
StoreReader = Callable[[str, str], list[StoreItem]]
# secret uri -> the secret's value.
SecretReader = Callable[[str], str]


def _credential():
    from azure.identity import DefaultAzureCredential

    return DefaultAzureCredential(exclude_interactive_browser_credential=True)


def _store_failure(endpoint: str, label: str, error: Exception) -> SettingsSourceError:
    from azure.core.exceptions import ClientAuthenticationError, HttpResponseError, ServiceRequestError

    where = f"App Configuration {endpoint} (label {label})"
    if isinstance(error, ClientAuthenticationError):
        return SettingsSourceError(
            f"{where}: could not get a token. From an IDE or a terminal run `az login`; in a container set AZURE_TENANT_ID, "
            "AZURE_CLIENT_ID and AZURE_CLIENT_SECRET (dev/.secrets.env, written by the infrastructure repository's "
            "scripts/setup-local-dev.sh)."
        )
    if isinstance(error, HttpResponseError) and error.status_code in (401, 403):
        return SettingsSourceError(
            f"{where}: this identity may not read the store. It needs the 'App Configuration Data Reader' role on it "
            "(scripts/setup-local-dev.sh grants it to you and to the local service principal)."
        )
    if isinstance(error, HttpResponseError) and error.status_code == 429:
        return SettingsSourceError(
            f"{where}: the store refused the request (429). A Free store allows 1,000 requests a day and resets at midnight "
            "UTC. For local runs set APP_CONFIG_CACHE_SECONDS, or switch to the local profile until then."
        )
    if isinstance(error, ServiceRequestError):
        return SettingsSourceError(f"{where}: the store cannot be reached ({error}). Check APP_CONFIG_ENDPOINT.")
    return SettingsSourceError(f"{where}: reading the store failed: {error}")


def read_store(endpoint: str, label: str) -> list[StoreItem]:
    """Every key with ``label``, Key Vault references left unresolved. Feature flags (keys starting with ``.``) are skipped."""
    from azure.appconfiguration import AzureAppConfigurationClient

    try:
        client = AzureAppConfigurationClient(endpoint, _credential())
        items: list[StoreItem] = []
        for setting in client.list_configuration_settings(key_filter="*", label_filter=label):
            if setting.key.startswith("."):
                continue
            if (setting.content_type or "").startswith(KEYVAULT_REF_CONTENT_TYPE):
                try:
                    uri = json.loads(setting.value or "{}").get("uri", "")
                except ValueError:
                    uri = ""
                if not uri:
                    raise SettingsSourceError(f"App Configuration {endpoint}: {setting.key} is a Key Vault reference without a uri")
                items.append(StoreItem(setting.key, secret_uri=uri))
            else:
                items.append(StoreItem(setting.key, value=setting.value or ""))
        return items
    except SettingsSourceError:
        raise
    except Exception as error:  # noqa: BLE001 - every failure becomes one message that names the store and the fix
        raise _store_failure(endpoint, label, error) from error


_SECRET_URI = re.compile(r"^(https://[^/]+)/secrets/([^/?#]+)(?:/([^/?#]+))?/?$")


def read_secret(uri: str) -> str:
    """The value of the Key Vault secret at ``uri`` (``https://<vault>/secrets/<name>[/<version>]``)."""
    match = _SECRET_URI.match(uri)
    if not match:
        raise SettingsSourceError(f"{uri} is not a Key Vault secret address (https://<vault>/secrets/<name>[/<version>])")
    from azure.core.exceptions import HttpResponseError
    from azure.keyvault.secrets import SecretClient

    vault, name, version = match.groups()
    try:
        return SecretClient(vault, _credential()).get_secret(name, version).value or ""
    except HttpResponseError as error:
        if error.status_code in (401, 403):
            raise SettingsSourceError(
                f"Key Vault {vault}: this identity may not read the secret {name}. It needs 'Key Vault Secrets User' on the vault."
            ) from error
        raise SettingsSourceError(f"Key Vault {vault}: reading the secret {name} failed: {error}") from error
    except Exception as error:  # noqa: BLE001
        raise SettingsSourceError(f"Key Vault {vault}: reading the secret {name} failed: {error}") from error


def _cache_path(endpoint: str, label: str) -> Path:
    base = Path(os.environ.get("CVF_CACHE_DIR") or Path.home() / ".cache" / "cvf")
    digest = hashlib.sha256(f"{endpoint}\n{label}".encode()).hexdigest()[:16]
    return base / f"appconfig-{digest}.json"


def _read_cache(path: Path, max_age: float) -> list[StoreItem] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - float(data["fetched"]) > max_age:
            return None
        return [StoreItem(item["key"], item.get("value", ""), item.get("secret_uri", "")) for item in data["items"]]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_cache(path: Path, items: list[StoreItem]) -> None:
    """Plain values and the addresses of secrets, never a secret's value."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {"fetched": time.time(), "items": [item.__dict__ for item in items]}
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".appconfig-")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(body, handle)
        os.replace(temporary, path)
    except OSError as error:  # a cache is an optimisation; failing to write one must not stop the service
        logger.warning("settings: could not write the App Configuration cache %s: %s", path, error)


def store_values(endpoint: str, label: str, *, cache_seconds: float = 0, reader: StoreReader | None = None,
                 secret_reader: SecretReader | None = None) -> tuple[dict[str, str], bool]:
    """The store's values with the secrets resolved, and whether the items came from the local cache."""
    items: list[StoreItem] | None = None
    cache = _cache_path(endpoint, label) if cache_seconds > 0 else None
    if cache is not None:
        items = _read_cache(cache, cache_seconds)
    cached = items is not None
    if items is None:
        items = (reader or read_store)(endpoint, label)
        if cache is not None:
            _write_cache(cache, items)
    values: dict[str, str] = {}
    for item in items:
        if not _KEY.match(item.key):
            raise SettingsSourceError(f"App Configuration {endpoint}: {item.key!r} is not a setting name (UPPER_CASE)")
        if item.key in BOOTSTRAP_KEYS or item.key in PROCESS_KEYS:
            raise SettingsSourceError(
                f"App Configuration {endpoint}: {item.key} must not be in the store (label {label}); it says which store to read "
                "or what this process is, so compose or the deployment sets it. Remove it from the store."
            )
        if item.secret_uri:
            values[item.key] = (secret_reader or read_secret)(item.secret_uri)
        elif looks_secret(item.key):
            raise SettingsSourceError(
                f"App Configuration {endpoint}: {item.key} holds a secret as a plain value. Store it in Key Vault and make the "
                "key a Key Vault reference."
            )
        else:
            values[item.key] = item.value
    return values, cached


# -- putting it together -------------------------------------------------------------------------------------------------

_report: SourceReport | None = None


def _blank(value: str | None) -> bool:
    return value is None or value.strip() == ""


def _overlays(raw: str | None) -> list[str]:
    return [name.strip() for name in (raw or "").split(",") if name.strip()]


def apply_settings_sources(environ: MutableMapping[str, str] | None = None, *, reader: StoreReader | None = None,
                           secret_reader: SecretReader | None = None, start: Path | None = None) -> SourceReport:
    """Merge the store and the profile files into the environment (once per process) and say where each value came from."""
    global _report
    env = os.environ if environ is None else environ
    if environ is None and _report is not None:
        return _report
    report = SourceReport()
    if env.get(LOADED_MARKER) == "1":
        report.inherited = True
        if environ is None:
            _report = report
        return report

    profile = (env.get("CVF_PROFILE") or "").strip()
    file_values: dict[str, Any] = {}
    file_origins: dict[str, str] = {}
    required: list[tuple[str, str]] = []
    if profile:
        config_dir = Path(env["CVF_CONFIG_DIR"]) if not _blank(env.get("CVF_CONFIG_DIR")) else None
        file_values, report.files, file_origins = read_profile(
            profile, config_dir, _overlays(env.get("CVF_CONFIG_OVERLAYS")), start=start, required=required,
        )
        report.profile = profile

    def boot(name: str) -> str:
        """A bootstrap value: the environment, else the profile."""
        value = env.get(name)
        if not _blank(value):
            return str(value).strip()
        from_file = file_values.get(name)
        return "" if from_file in (None, _DELETE) else str(from_file).strip()

    mode = boot("WORKER_MODE").lower()
    if mode == "assigned":
        if profile or boot("APP_CONFIG_ENDPOINT"):
            logger.warning("settings: WORKER_MODE=assigned reads no profile and no store; CVF_PROFILE / APP_CONFIG_ENDPOINT ignored")
        report = SourceReport()
        if environ is None:
            _report = report
        return report

    store: dict[str, str] = {}
    endpoint = boot("APP_CONFIG_ENDPOINT").rstrip("/")
    if endpoint:
        label = boot("APP_CONFIG_LABEL")
        if not label:
            raise SettingsSourceError(f"APP_CONFIG_ENDPOINT={endpoint} is set but APP_CONFIG_LABEL is not (dev, prod, ...)")
        raw_cache = boot("APP_CONFIG_CACHE_SECONDS") or "0"
        try:
            cache_seconds = float(raw_cache)
        except ValueError:
            raise SettingsSourceError(f"APP_CONFIG_CACHE_SECONDS must be a number of seconds, got {raw_cache!r}") from None
        store, report.cached = store_values(endpoint, label, cache_seconds=cache_seconds, reader=reader,
                                            secret_reader=secret_reader)
        report.endpoint, report.label = endpoint, label

    merged: dict[str, str] = dict(store)
    origins = {key: f"appconfig:{report.label}" for key in store}
    for key, value in file_values.items():
        if value is _DELETE:
            merged.pop(key, None)
            origins.pop(key, None)
        else:
            merged[key] = value
            origins[key] = file_origins[key]

    for key, value in merged.items():
        if _blank(env.get(key)):
            env[key] = value
            report.injected.append(key)
        else:
            origins[key] = "env"
    report.origins = origins
    for name, asked_by in required:
        if _blank(env.get(name)):
            raise SettingsSourceError(
                f"{name} must be set for the profile {profile} ({asked_by} requires it). Put it in {profile}.me.yaml in the config "
                "folder (your own file, not committed), or in the environment."
            )
    if profile or endpoint:
        env[LOADED_MARKER] = "1"
        report.injected.append(LOADED_MARKER)
        logger.info(report.summary())
    if environ is None:
        _report = report
    return report


def ensure_settings_sources() -> SourceReport:
    """:func:`apply_settings_sources` for this process if it has not run yet; cheap after the first call."""
    return _report if _report is not None else apply_settings_sources()


def settings_report() -> SourceReport | None:
    """What this process loaded, or None before the first load."""
    return _report


def reset_settings_sources(environ: MutableMapping[str, str] | None = None) -> None:
    """Forget the load and take the values it wrote back out of the environment (tests and tools only)."""
    global _report
    env = os.environ if environ is None else environ
    if _report is not None:
        for key in _report.injected:
            env.pop(key, None)
    _report = None


def describe(report: SourceReport, environ: Mapping[str, str] | None = None, *, reveal: bool = False) -> list[tuple[str, str, str]]:
    """(key, origin, value) for every key the sources know of, sorted, secrets masked unless ``reveal``."""
    env = os.environ if environ is None else environ
    rows = []
    for key in sorted(report.origins):
        value = env.get(key, "")
        shown = value if reveal or not looks_secret(key) or _is_emulator_value(value) else ("***" if value else "")
        rows.append((key, report.origins[key], shown))
    return rows


__all__ = [
    "BOOTSTRAP_KEYS",
    "PROCESS_KEYS",
    "SettingsSourceError",
    "SourceReport",
    "StoreItem",
    "apply_settings_sources",
    "describe",
    "ensure_settings_sources",
    "looks_secret",
    "read_profile",
    "read_secret",
    "read_store",
    "reset_settings_sources",
    "settings_report",
    "store_values",
]

"""Where settings come from: a defaults file per service, the environment's App Configuration store, and the process environment.

Layers, later ones win:

1. The service's own defaults file (``appsettings.json`` next to its package), registered with :func:`register_service`::

       { "settings": { "AZURE_BLOB_ACCOUNT_URL": "http://127.0.0.1:10000/devstoreaccount1", "AUTH_MODE": "disabled" } }

   Setting names are the environment variable names. The service's label is not in the file: its package passes it to
   :func:`register_service`. To run without the hosted store, leave ``APP_CONFIG_ENDPOINT`` unset and edit the defaults.
2. Azure App Configuration, when an endpoint is set: the keys without a label (shared) and then the keys labelled with the service's
   label (``api``, ``media-worker``, ...). Secrets are Key Vault references, resolved here with the same credential.
3. The process environment (compose, a shell, the platform). It always wins, so a container or a developer can override any value.

:func:`apply_settings_sources` runs once per process, on the first settings read. It writes every value from layers 1 and 2 into
``os.environ`` unless the environment already sets that variable (an empty value counts as unset, as it does for the loaders). The
loaders keep reading the environment exactly as before and child processes inherit the merged result without another fetch. A
service that registered nothing and names no store changes nothing at all.

The store is named by ``APP_CONFIG_ENDPOINT`` in the environment (nothing else can say which store to read). ``APP_CONFIG_LABEL`` overrides
the service's label and ``APP_CONFIG_CACHE_SECONDS`` its cache time (default 600; 0 turns the cache off); ``CVF_SETTINGS_FILE`` names
another defaults file.

A worker in ``assigned`` mode (a user's machine) reads neither the file nor the store: it holds no Azure credential and the
connector gives it everything it needs.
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
from typing import Any, Callable, Mapping, MutableMapping

logger = logging.getLogger("cvf_core.settings")

# Read from the environment only; a store cannot say which store to read.
BOOTSTRAP_KEYS = frozenset({
    "CVF_SETTINGS_FILE", "CVF_SETTINGS_LOADED",
    "APP_CONFIG_ENDPOINT", "APP_CONFIG_LABEL", "APP_CONFIG_CACHE_SECONDS",
    "AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET",
})
# What this process is rather than where the environment's resources are: set by compose or the deployment, never by a file or a store.
PROCESS_KEYS = frozenset({
    "WORKER_MODE", "WORKER_QUEUES", "CUDA_VISIBLE_DEVICES", "API_HOST", "API_PORT", "UPLOAD_DIR",
    "WORKER_LIVENESS_FILE", "OCCIPLAB_RUN_DIR", "OCCIPLAB_CACHE_DIR", "OCCIPLAB_JOB_ID", "OCCIPLAB_ATTEMPT_ID", "OCCIPLAB_KIND",
    "OCCIPLAB_WORKER_ID", "OCCIPLAB_MODEL_DIR",
})
LOADED_MARKER = "CVF_SETTINGS_LOADED"
KEYVAULT_REF_CONTENT_TYPE = "application/vnd.microsoft.appconfig.keyvaultref+json"
_KEY = re.compile(r"^[A-Z][A-Z0-9_]*$")
_LABEL = re.compile(r"^[a-z0-9][a-z0-9-]*$")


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
    """Azurite's well-known development account (a public key, documented by Microsoft) may sit in a defaults file."""
    return "AccountName=devstoreaccount1" in value or value.strip() == "UseDevelopmentStorage=true"


@dataclass
class SourceReport:
    """What :func:`apply_settings_sources` did: which file and store it read, and where each value it knows of came from."""

    file: str = ""
    endpoint: str = ""
    label: str = ""
    cached: bool = False
    inherited: bool = False
    # key -> "file:<name>" | "appconfig:<label>" | "env"; names only, never values.
    origins: dict[str, str] = field(default_factory=dict)
    # Keys this process wrote into the environment (removed again by reset_settings_sources).
    injected: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if self.inherited:
            return "settings: inherited from the parent process"
        store = f"{self.endpoint} [{self.label}]" + (" (cached)" if self.cached else "") if self.endpoint else "none"
        overridden = sum(1 for origin in self.origins.values() if origin == "env")
        return f"settings: file={self.file or 'none'} appconfig={store} keys={len(self.origins)} env-overrides={overridden}"


# -- the defaults file --------------------------------------------------------------------------------------------------

DEFAULT_CACHE_SECONDS = 600.0

_registered: Path | None = None
_registered_label: str = ""
_report: SourceReport | None = None


def register_service(defaults_file: str | Path, label: str = "") -> None:
    """Name the defaults file and the store label of this service (its package calls this when it is imported, before any setting is read)."""
    global _registered, _registered_label
    _registered = Path(defaults_file)
    _registered_label = label
    if _report is not None:
        logger.warning("settings: %s was registered after the settings were loaded; it is not used", defaults_file)


def _scalar(path: Path, key: str, value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, str)):
        return str(value)
    if isinstance(value, list) and all(isinstance(item, (int, float, str)) and not isinstance(item, bool) for item in value):
        return ",".join(str(item) for item in value)
    raise SettingsSourceError(f"{path.name}: {key} must be a single value or a list of values")


def read_defaults(path: Path) -> dict[str, str]:
    """The file's ``settings``, as strings."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise SettingsSourceError(f"the settings file {path} cannot be read: {error}") from None
    except ValueError as error:
        raise SettingsSourceError(f"{path.name} is not valid JSON: {error}") from None
    if not isinstance(data, dict):
        raise SettingsSourceError(f"{path.name} must be an object with \"settings\"")
    unknown = set(data) - {"settings"}
    if unknown:
        raise SettingsSourceError(
            f"{path.name}: unknown top-level keys {sorted(unknown)} (expected settings only: the store's endpoint is APP_CONFIG_ENDPOINT "
            "and the label is given by the service's package)"
        )
    values = data.get("settings") or {}
    if not isinstance(values, dict):
        raise SettingsSourceError(f"{path.name}: settings must be an object")
    settings: dict[str, str] = {}
    for key, raw in values.items():
        if not _KEY.match(key):
            raise SettingsSourceError(f"{path.name}: {key!r} is not a setting name (UPPER_CASE)")
        if key in PROCESS_KEYS or key in BOOTSTRAP_KEYS:
            raise SettingsSourceError(f"{path.name}: {key} is not a setting of the service; compose or the deployment sets it")
        value = _scalar(path, key, raw)
        if value is None:
            continue
        if looks_secret(key) and not _is_emulator_value(value):
            raise SettingsSourceError(
                f"{path.name}: {key} is a secret and must not be in a settings file. Put it in the environment "
                "(dev/.secrets.env) or in Key Vault (referenced from App Configuration)."
            )
        settings[key] = value
    return settings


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
            "UTC. Set APP_CONFIG_CACHE_SECONDS for local runs, or clear APP_CONFIG_ENDPOINT to use the defaults file until then."
        )
    if isinstance(error, ServiceRequestError):
        return SettingsSourceError(f"{where}: the store cannot be reached ({error}). Check APP_CONFIG_ENDPOINT.")
    return SettingsSourceError(f"{where}: reading the store failed: {error}")


# A start-up must not hang on the store: a few quick retries for a passing fault, none for 429 (a Free store's daily quota stays
# used until midnight UTC, and every retry counts against it), and a short wait if the service asks for one.
_FAIL_FAST = {
    "retry_total": 2,
    "retry_backoff_factor": 0.5,
    "retry_backoff_max": 5,
    "retry_on_status_codes": [408, 500, 502, 503, 504],
    "connection_timeout": 10,
    "read_timeout": 20,
}


def read_store(endpoint: str, label: str) -> list[StoreItem]:
    """The keys without a label, then the keys with ``label`` (which win); Key Vault references left unresolved.
    Feature flags (keys starting with ``.``) are skipped."""
    from azure.appconfiguration import AzureAppConfigurationClient

    try:
        client = AzureAppConfigurationClient(endpoint, _credential(), **_FAIL_FAST)
        found: dict[str, StoreItem] = {}
        for label_filter in ("\0", label):
            for setting in client.list_configuration_settings(key_filter="*", label_filter=label_filter):
                if setting.key.startswith("."):
                    continue
                if (setting.content_type or "").startswith(KEYVAULT_REF_CONTENT_TYPE):
                    try:
                        uri = json.loads(setting.value or "{}").get("uri", "")
                    except ValueError:
                        uri = ""
                    if not uri:
                        raise SettingsSourceError(f"App Configuration {endpoint}: {setting.key} is a Key Vault reference without a uri")
                    found[setting.key] = StoreItem(setting.key, secret_uri=uri)
                else:
                    found[setting.key] = StoreItem(setting.key, value=setting.value or "")
        return list(found.values())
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
        return SecretClient(vault, _credential(), **_FAIL_FAST).get_secret(name, version).value or ""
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
        elif looks_secret(item.key) and item.value != "":
            raise SettingsSourceError(
                f"App Configuration {endpoint}: {item.key} holds a secret as a plain value. Store it in Key Vault and make the "
                "key a Key Vault reference. (An empty value is allowed: it clears a default from the settings file, such as an emulator "
                "connection string.)"
            )
        else:
            values[item.key] = item.value
    return values, cached


# -- putting it together -------------------------------------------------------------------------------------------------


def _blank(value: str | None) -> bool:
    return value is None or value.strip() == ""


def apply_settings_sources(environ: MutableMapping[str, str] | None = None, *, reader: StoreReader | None = None,
                           secret_reader: SecretReader | None = None, defaults_file: Path | None = None,
                           label: str | None = None) -> SourceReport:
    """Merge the defaults file and the store into the environment (once per process) and say where each value came from."""
    global _report
    env = os.environ if environ is None else environ
    if environ is None and _report is not None:
        return _report
    report = SourceReport()

    def finish(done: SourceReport) -> SourceReport:
        global _report
        if environ is None:
            _report = done
        return done

    if env.get(LOADED_MARKER) == "1":
        report.inherited = True
        return finish(report)
    if (env.get("WORKER_MODE") or "").strip().lower() == "assigned":
        return finish(report)

    named = env.get("CVF_SETTINGS_FILE")
    path = Path(named) if not _blank(named) else (defaults_file or _registered)
    file_settings: dict[str, str] = {}
    if path is not None:
        file_settings = read_defaults(path)
        report.file = path.name

    def boot(name: str, default: str) -> str:
        """A store setting: the environment, else the service's own value."""
        value = env.get(name)
        return str(value).strip() if not _blank(value) else default

    store: dict[str, str] = {}
    endpoint = boot("APP_CONFIG_ENDPOINT", "").rstrip("/")
    if endpoint:
        label = boot("APP_CONFIG_LABEL", label if label is not None else _registered_label)
        if not _LABEL.match(label):
            raise SettingsSourceError(
                f"App Configuration {endpoint} needs the service's label (register_service(path, label) in its package, "
                f"or APP_CONFIG_LABEL): lower-case letters, digits and dashes, got {label!r}"
            )
        raw_cache = boot("APP_CONFIG_CACHE_SECONDS", str(DEFAULT_CACHE_SECONDS))
        try:
            cache_seconds = float(raw_cache)
        except ValueError:
            raise SettingsSourceError(f"APP_CONFIG_CACHE_SECONDS must be a number of seconds, got {raw_cache!r}") from None
        store, report.cached = store_values(endpoint, label, cache_seconds=cache_seconds, reader=reader, secret_reader=secret_reader)
        report.endpoint, report.label = endpoint, label

    merged = dict(file_settings)
    merged.update(store)
    origins = {key: f"file:{report.file}" for key in file_settings}
    origins.update({key: f"appconfig:{report.label}" for key in store})
    for key, value in merged.items():
        if _blank(env.get(key)):
            env[key] = value
            report.injected.append(key)
        else:
            origins[key] = "env"
    report.origins = origins
    if path is not None or endpoint:
        env[LOADED_MARKER] = "1"
        report.injected.append(LOADED_MARKER)
        logger.info(report.summary())
    return finish(report)


def ensure_settings_sources() -> SourceReport:
    """:func:`apply_settings_sources` for this process if it has not run yet; cheap after the first call."""
    return _report if _report is not None else apply_settings_sources()


def settings_report() -> SourceReport | None:
    """What this process loaded, or None before the first load."""
    return _report


def reset_settings_sources(environ: MutableMapping[str, str] | None = None) -> None:
    """Forget the load and the registered file, and take the values the load wrote back out of the environment (tests and tools only)."""
    global _report, _registered, _registered_label
    env = os.environ if environ is None else environ
    if _report is not None:
        for key in _report.injected:
            env.pop(key, None)
    _report = None
    _registered = None
    _registered_label = ""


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
    "read_defaults",
    "read_secret",
    "read_store",
    "register_service",
    "reset_settings_sources",
    "settings_report",
    "store_values",
]

"""Files fetched once, checked against a pinned SHA-256, and kept on disk.

A file is downloaded the first time it is asked for, checked against its pinned SHA-256, and kept on
disk so the next run (and the next container) finds it without fetching it again.

A download is bounded: every address it visits, including each redirect, must be https, the body may not
exceed ``max_bytes`` and the whole fetch may not take longer than ``deadline_seconds``.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import urllib.request
from pathlib import Path

CHUNK = 1024 * 1024
MAX_DOWNLOAD_BYTES = 1024 ** 3
DOWNLOAD_DEADLINE_SECONDS = 900.0
# Read in small pieces so the deadline is checked often even when the server sends a few bytes at a time.
_READ_SIZE = 64 * 1024


class DownloadError(RuntimeError):
    """The file is missing and cannot be fetched, or what was fetched is not the expected file."""


class DownloadRefused(DownloadError):
    """Trying again cannot help: no download is listed, the address is not https, or the file does not match its pinned SHA-256."""


class DownloadTransportError(DownloadError):
    """The fetch itself failed (network, server error, disk); trying again later may work."""


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only when the address it points to is https (a hop to http, ftp or file is refused)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise DownloadRefused("Refusing to follow a redirect to an address that is not https.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _https_opener(*extra: urllib.request.BaseHandler) -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_HttpsOnlyRedirect, *extra)


def _open_https_only(url, timeout=None):
    return _https_opener().open(url, timeout=timeout)


def _declared_length(response) -> int | None:
    headers = getattr(response, "headers", None)
    value = headers.get("Content-Length") if headers is not None else None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_file(
    path: str,
    url: str,
    sha256: str,
    *,
    opener=None,
    timeout: float = 60.0,
    max_bytes: int = MAX_DOWNLOAD_BYTES,
    deadline_seconds: float = DOWNLOAD_DEADLINE_SECONDS,
    verify_existing: bool = False,
) -> str:
    """Return ``path`` once the file exists, downloading it from ``url`` first when it does not.

    The download goes to a temporary name beside the target and is moved into place only after its
    SHA-256 matches, so a partial or wrong file is never used and two workers fetching at once cannot
    leave a torn file.

    ``opener(url, timeout=...)`` returns the response; the default follows redirects to https addresses
    only. The download is refused (``DownloadRefused``) and the partial file removed when the body is larger
    than ``max_bytes`` or the fetch runs past ``deadline_seconds``, and also when the response says it came
    from an address that is not https.

    A file already at ``path`` is returned as it is. With ``verify_existing`` it is hashed first and, when it
    does not match ``sha256``, fetched again (a file that is cached but changed on disk is never trusted).
    """
    target = Path(path)
    if target.is_file():
        if not verify_existing or not sha256 or file_sha256(target) == sha256.lower():
            return str(target)
        if not url:
            raise DownloadRefused(f"Checkpoint {target.name} does not match its pinned SHA-256 and the catalogue has no download for it.")
    if not url or not sha256:
        raise DownloadRefused(f"Checkpoint {target.name} is not at {target.parent} and the catalogue has no download for it.")
    if not url.startswith("https://"):
        raise DownloadRefused(f"Refusing to download {target.name} over a non-https address.")

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=target.parent, prefix=f"{target.name}.", suffix=".part")
    os.close(descriptor)
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    opener = opener or _open_https_only
    started = time.monotonic()
    received = 0
    try:
        with opener(url, timeout=timeout) as response, open(temporary, "wb") as out:
            final_url = getattr(response, "geturl", None)
            if callable(final_url):
                final = final_url()
                if isinstance(final, str) and not final.lower().startswith("https://"):
                    raise DownloadRefused(f"Refusing {target.name}: the download ended at an address that is not https.")
            declared = _declared_length(response)
            if declared is not None and declared > max_bytes:
                raise DownloadRefused(f"{target.name} is larger than the {max_bytes} bytes a download may be; it was not fetched.")
            read = getattr(response, "read1", None) or response.read
            while True:
                if time.monotonic() - started > deadline_seconds:
                    raise DownloadRefused(f"Downloading {target.name} took longer than {deadline_seconds:g} seconds; it was discarded.")
                block = read(_READ_SIZE)
                if not block:
                    break
                received += len(block)
                if received > max_bytes:
                    raise DownloadRefused(f"{target.name} is larger than the {max_bytes} bytes a download may be; it was discarded.")
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != sha256.lower():
            raise DownloadRefused(f"Downloaded {target.name} does not match its expected SHA-256; it was discarded.")
        os.replace(temporary, target)
    except DownloadError:
        raise
    except OSError as exc:
        raise DownloadTransportError(f"Could not download {target.name}: {exc}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    return str(target)

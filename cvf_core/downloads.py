"""Files fetched once, checked against a pinned SHA-256, and kept on disk.

A file is downloaded the first time it is asked for, checked against its pinned SHA-256, and kept on
disk so the next run (and the next container) finds it without fetching it again.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

CHUNK = 1024 * 1024


class DownloadError(RuntimeError):
    """The file is missing and cannot be fetched, or what was fetched is not the expected file."""


class DownloadRefused(DownloadError):
    """Trying again cannot help: no download is listed, the address is not https, or the file does not match its pinned SHA-256."""


class DownloadTransportError(DownloadError):
    """The fetch itself failed (network, server error, disk); trying again later may work."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_file(path: str, url: str, sha256: str, *, opener=urllib.request.urlopen, timeout: float = 60.0) -> str:
    """Return ``path`` once the file exists, downloading it from ``url`` first when it does not.

    The download goes to a temporary name beside the target and is moved into place only after its
    SHA-256 matches, so a partial or wrong file is never used and two workers fetching at once cannot
    leave a torn file.
    """
    target = Path(path)
    if target.is_file():
        return str(target)
    if not url or not sha256:
        raise DownloadRefused(f"Checkpoint {target.name} is not at {target.parent} and the catalogue has no download for it.")
    if not url.startswith("https://"):
        raise DownloadRefused(f"Refusing to download {target.name} over a non-https address.")

    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=target.parent, prefix=f"{target.name}.", suffix=".part")
    os.close(descriptor)
    temporary = Path(temporary_name)
    digest = hashlib.sha256()
    try:
        with opener(url, timeout=timeout) as response, open(temporary, "wb") as out:
            for block in iter(lambda: response.read(CHUNK), b""):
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

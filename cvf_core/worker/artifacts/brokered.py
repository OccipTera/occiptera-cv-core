"""A blob client for a worker with no storage credentials: every read and write goes through the API's signed links.

The operations a worker uses are the ones of :class:`cvf_core.blob.client.BlobClient` that the handlers and the staging
helper call: ``list_blobs``, ``get_size``, ``get_properties``, ``download``, ``download_bytes``, ``upload_bytes``,
``upload_stream``, ``delete``, ``generate_download_sas`` and the staging hook ``prepare``. Anything else raises
``NotImplementedError`` and never reaches for a storage credential.

The broker speaks the **logical** container names of the workload descriptors; the worker's configured container
names are mapped onto them here. The run token is read from the shared holder on every broker call (the heartbeat
rotates it) and is never cached or logged; the same is true of the signed links, whose query string is stripped
before any URL reaches a log line or an exception message.
"""

from __future__ import annotations

import base64
import io
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit, urlunsplit

import httpx

from cvf_core.blob.client import BlobModifiedError, BlobStorageError
from cvf_core.settings.tunables import get_tunables
from cvf_core.worker.artifacts.context import AssignedContext

logger = logging.getLogger(__name__)

# How many names one broker call asks for links for (the API's per-call limit).
PREPARE_BATCH_SIZE = 500
# How many times a 5xx or a timeout is retried before the operation fails.
RETRY_MAX_ATTEMPTS = 3
# The backoff between retries, in seconds (doubled after each attempt).
RETRY_BACKOFF_SECONDS = 0.5
# A blob larger than this is fetched as parallel range reads instead of one stream.
RANGE_DOWNLOAD_THRESHOLD = 64 * 1024**2
# The size of each range read of a large blob.
RANGE_READ_SIZE = 16 * 1024**2
# A blob larger than this is uploaded as blocks (Put Block + Put Block List) instead of one PUT.
BLOCK_UPLOAD_THRESHOLD = 64 * 1024**2
# The size of each block of a block upload.
BLOCK_UPLOAD_SIZE = 8 * 1024**2
# A held link is dropped 60 seconds before the broker's expiry, so a slow transfer never
# uses a link that is about to die (an expired link is simply asked for again).
LINK_EXPIRY_MARGIN_SECONDS = 60


def _http2_available() -> bool:
    try:
        import h2  # noqa: F401
        return True
    except ImportError:
        return False


def log_url(url: str) -> str:
    """A URL with its query string removed, for log lines: a signed link's query carries its signature."""
    parts = urlsplit(str(url))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", parts.fragment))


def _parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _block_list_headers(upload_headers: dict[str, str]) -> dict[str, str]:
    """The headers of Put Block List: its body is XML, and the blob's own content type travels as ``x-ms-blob-content-type``.

    ``x-ms-blob-type`` belongs to Put Blob only: storage answers a Put Block List that carries it with HTTP 400 InvalidHeaderValue
    (checked against the real service).
    """
    headers = {"Content-Type": "application/xml"}
    blob_content_type = upload_headers.get("Content-Type")
    if blob_content_type:
        headers["x-ms-blob-content-type"] = blob_content_type
    return headers


class _HeldLinks:
    """The signed links a ``prepare`` call asked for, kept until shortly before they expire.

    Thread-safe: the staging pool calls ``download``/``upload_stream`` on it from 16 threads at once.
    """

    def __init__(self, mode: str, links: dict[str, str], expires_at: datetime | None) -> None:
        self._mode = mode
        self._lock = threading.Lock()
        self._links = dict(links)
        self._valid_until = (
            expires_at - timedelta(seconds=LINK_EXPIRY_MARGIN_SECONDS) if expires_at is not None else None
        )

    def _usable(self) -> bool:
        if not self._links:
            return False
        if self._valid_until is None:
            return True
        return datetime.now(timezone.utc) <= self._valid_until

    def get(self, name: str) -> str | None:
        with self._lock:
            if not self._usable():
                return None
            return self._links.get(name)

    def put(self, name: str, link: str, expires_at: datetime | None) -> None:
        with self._lock:
            self._links[name] = link
            if expires_at is not None:
                self._valid_until = expires_at - timedelta(seconds=LINK_EXPIRY_MARGIN_SECONDS)


class BrokeredBlobClient:
    """The blob client of an ``assigned`` run: brokered links in, plain HTTPS transfers out.

    One shared ``httpx.Client`` (keep-alive; HTTP/2 when the ``h2`` package is present) serves every transfer
    thread, so a 16-wide staging pool does not pay a TLS handshake per blob.
    """

    def __init__(self, context: AssignedContext) -> None:
        self._context = context
        self._base_url = f"{context.api_url.rstrip('/')}/internal/v1/worker/jobs/{context.job_id}/attempts/{context.attempt_id}"
        try:
            self._client = httpx.Client(
                timeout=httpx.Timeout(30.0, read=60.0),
                http2=_http2_available(),
            )
        except (ImportError, httpx.LocalProtocolError):
            self._client = httpx.Client(timeout=httpx.Timeout(30.0, read=60.0))
        self._held: dict[str, _HeldLinks] = {}
        self._held_lock = threading.Lock()
        self._settings_cache = None

    # -- container mapping ----------------------------------------------------

    def _settings(self):
        # The worker settings (container names) are stable for the life of the run; they are read once
        # and cached. The lookup goes through the settings module on every miss, so a patch on it applies.
        if self._settings_cache is None:
            from cvf_core.settings import load_worker_settings

            self._settings_cache = load_worker_settings()
        return self._settings_cache

    def _logical(self, container: str) -> str:
        """The broker's logical name for the worker's configured container (anything else is a hard error)."""
        blob = self._settings().blob
        logical = {
            blob.video_container: "videos",
            blob.dataset_container: "datasets",
            blob.training_container: "training",
            blob.dataset_version_container: "dataset-versions",
            get_tunables().job_requests_container: "requests",
        }
        name = logical.get(container)
        if name is None:
            raise BlobStorageError(f"container {container!r} has no brokered name in assigned mode")
        return name

    # -- broker calls ---------------------------------------------------------

    def _bearer(self) -> str:
        # Read on every call: the heartbeat rotates the token, so a cached one goes stale.
        return self._context.holder.get()

    def _broker(self, action: str, body: dict[str, Any]) -> dict[str, Any]:
        """One POST to the artifact broker, with the run token and bounded retries on 5xx/timeouts."""
        url = f"{self._base_url}/{action}"
        attempt = 0
        while True:
            try:
                response = self._client.post(url, json=body, headers={"Authorization": f"Bearer {self._bearer()}"})
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise BlobStorageError(f"broker {action} failed after {attempt + 1} attempt(s)") from exc
                delay = RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning("Broker %s unreachable (attempt %d/%d), retrying in %.2fs", action, attempt + 1, RETRY_MAX_ATTEMPTS, delay)
                time.sleep(delay)
                attempt += 1
                continue
            if response.status_code == 403:
                # A name outside the run's scope (or a refused container): the whole call fails, and the names
                # must not be repeated here — they are the user's data, not ours to log.
                raise BlobStorageError(f"broker {action} refused: the requested names are outside this run's scope")
            if response.status_code == 401:
                raise BlobStorageError("broker call refused: the run token is not valid for this run")
            if response.status_code == 429:
                raise BlobStorageError("broker call refused: too many links have been requested for this run")
            if 500 <= response.status_code < 600:
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise BlobStorageError(f"broker {action} failed with HTTP {response.status_code} after {attempt + 1} attempt(s)")
                delay = RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning("Broker %s answered %d (attempt %d/%d), retrying in %.2fs", action, response.status_code, attempt + 1, RETRY_MAX_ATTEMPTS, delay)
                time.sleep(delay)
                attempt += 1
                continue
            if response.status_code >= 400:
                raise BlobStorageError(f"broker {action} failed with HTTP {response.status_code}")
            return response.json()

    # -- prepare (the staging hook) -------------------------------------------

    def prepare(self, container: str, names: list[str], mode: str) -> None:
        """Ask the broker for links for the names staging is about to move, and hold them.

        Called by :class:`cvf_core.blob.staging.StagingArea` in batches of 500 before the transfers start; the
        held links are used by ``download``/``upload_stream`` and dropped 60 s before they expire.
        """
        logical = self._logical(container)
        action = "artifacts:read" if mode == "read" else "artifacts:write"
        all_links: dict[str, str] = {}
        expires_at: datetime | None = None
        for start in range(0, len(names), PREPARE_BATCH_SIZE):
            answer = self._broker(action, {"container": logical, "names": list(names[start : start + PREPARE_BATCH_SIZE])})
            all_links.update(answer.get("links") or {})
            batch_expiry = _parse_iso(answer.get("expiresAt"))
            if batch_expiry is not None and (expires_at is None or batch_expiry < expires_at):
                expires_at = batch_expiry
        with self._held_lock:
            held = self._held.get(logical)
            if held is None or held._mode != mode:
                held = _HeldLinks(mode, dict(all_links), expires_at)
                self._held[logical] = held
            else:
                for name, link in all_links.items():
                    held.put(name, link, expires_at)

    def _held_link(self, container: str, name: str, mode: str) -> str | None:
        logical = self._logical(container)
        with self._held_lock:
            held = self._held.get(logical)
        if held is None or held._mode != mode:
            return None
        return held.get(name)

    def _link_for(self, container: str, name: str, mode: str) -> str:
        """A usable link for one blob: the held one when there is one, a fresh single-link call otherwise."""
        held = self._held_link(container, name, mode)
        if held is not None:
            return held
        logical = self._logical(container)
        answer = self._broker("artifacts:read" if mode == "read" else "artifacts:write", {"container": logical, "names": [name]})
        links = answer.get("links") or {}
        link = links.get(name)
        if not link:
            raise BlobStorageError(f"broker returned no link for {log_url(f'{logical}/{name}')}")
        return link

    # -- transfers --------------------------------------------------------------

    def _get(self, link: str, *, headers: dict[str, str] | None = None):
        """A GET on a signed link with bounded retries on 5xx/timeouts.

        Returns the (streamed) response. The link's query string never reaches a log line. A body that dies
        mid-stream (a short read) is not retried here: the caller verifies the size against Content-Length.
        """
        attempt = 0
        while True:
            try:
                request = self._client.build_request("GET", link, headers=headers or {})
                response = self._client.send(request, stream=True)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise BlobStorageError(f"GET {log_url(link)} failed after {attempt + 1} attempt(s)") from exc
                delay = RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning("GET %s unreachable (attempt %d/%d), retrying in %.2fs", log_url(link), attempt + 1, RETRY_MAX_ATTEMPTS, delay)
                time.sleep(delay)
                attempt += 1
                continue
            if 500 <= response.status_code < 600:
                response.close()
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise BlobStorageError(f"GET {log_url(link)} failed with HTTP {response.status_code} after {attempt + 1} attempt(s)")
                delay = RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning("GET %s answered %d (attempt %d/%d), retrying in %.2fs", log_url(link), response.status_code, attempt + 1, RETRY_MAX_ATTEMPTS, delay)
                time.sleep(delay)
                attempt += 1
                continue
            return response

    def _put(self, link: str, content: bytes, *, headers: dict[str, str] | None = None):
        """A PUT on a signed link with bounded retries on 5xx/timeouts. Returns the response."""
        attempt = 0
        while True:
            try:
                response = self._client.put(link, content=content, headers=headers or {})
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise BlobStorageError(f"PUT {log_url(link)} failed after {attempt + 1} attempt(s)") from exc
                delay = RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning("PUT %s unreachable (attempt %d/%d), retrying in %.2fs", log_url(link), attempt + 1, RETRY_MAX_ATTEMPTS, delay)
                time.sleep(delay)
                attempt += 1
                continue
            if 500 <= response.status_code < 600:
                response.close()
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise BlobStorageError(f"PUT {log_url(link)} failed with HTTP {response.status_code} after {attempt + 1} attempt(s)")
                delay = RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning("PUT %s answered %d (attempt %d/%d), retrying in %.2fs", log_url(link), response.status_code, attempt + 1, RETRY_MAX_ATTEMPTS, delay)
                time.sleep(delay)
                attempt += 1
                continue
            return response

    # -- download ---------------------------------------------------------------

    def download(self, container: str, key: str, dest: Path, *, etag: str | None = None) -> int:
        """Stream a blob to a local file. Returns the byte count.

        With ``etag`` the download is conditional (``If-Match``): a 412 raises :class:`BlobModifiedError` and the
        partial file is removed, exactly as the real client does. A blob over
        :data:`RANGE_DOWNLOAD_THRESHOLD` is fetched as 4 parallel range reads into the same file.
        """
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        link = self._link_for(container, key, "read")
        headers = {"If-Match": etag} if etag else None
        try:
            return self._download_to(link, dest, headers=headers)
        except (BlobStorageError, BlobModifiedError, FileNotFoundError):
            dest.unlink(missing_ok=True)
            raise

    def _download_to(self, link: str, dest: Path, *, headers: dict[str, str] | None = None) -> int:
        response = self._get(link, headers=headers)
        try:
            status = response.status_code
            if status == 412:
                raise BlobModifiedError(f"blob changed since it was checked: {log_url(link)}")
            if status == 404:
                raise FileNotFoundError(f"blob not found: {log_url(link)}")
            if status >= 400:
                raise BlobStorageError(f"GET {log_url(link)} failed with HTTP {status}")
            expected = response.headers.get("Content-Length")
            expected_size = int(expected) if expected is not None else None
            if expected_size is not None and expected_size > RANGE_DOWNLOAD_THRESHOLD and headers is None:
                written = self._download_ranged(link, dest, expected_size, headers=headers)
            else:
                with dest.open("wb") as out:
                    written = 0
                    try:
                        for chunk in response.iter_bytes():
                            out.write(chunk)
                            written += len(chunk)
                    except httpx.RemoteProtocolError as exc:
                        # The connection died before Content-Length bytes arrived: a short body, not a clean end.
                        raise BlobStorageError(
                            f"download of {log_url(link)} ended after {written} of {expected_size} bytes"
                        ) from exc
            if expected_size is not None and written != expected_size:
                dest.unlink(missing_ok=True)
                raise BlobStorageError(f"downloaded {written} of {expected_size} bytes for {log_url(link)}")
            return written
        finally:
            response.close()

    def _download_ranged(self, link: str, dest: Path, size: int, *, headers: dict[str, str] | None = None) -> int:
        """Fetch ``size`` bytes as parallel :data:`RANGE_READ_SIZE` range reads into the same file."""
        from concurrent.futures import ThreadPoolExecutor

        ranges = []
        offset = 0
        while offset < size:
            length = min(RANGE_READ_SIZE, size - offset)
            ranges.append((offset, length))
            offset += length

        errors: list[BaseException] = []
        error_lock = threading.Lock()

        def fetch_range(offset: int, length: int) -> None:
            try:
                response = self._get(link, headers={**(headers or {}), "Range": f"bytes={offset}-{offset + length - 1}"})
                try:
                    if response.status_code not in (200, 206):
                        raise BlobStorageError(f"range read of {log_url(link)} answered HTTP {response.status_code}")
                    data = response.read()
                    if len(data) != length:
                        raise BlobStorageError(f"range read of {log_url(link)} returned {len(data)} of {length} bytes")
                    with open(dest, "r+b") as out:
                        out.seek(offset)
                        out.write(data)
                finally:
                    response.close()
            except BaseException as exc:  # noqa: BLE001 - surfaced below the join
                with error_lock:
                    errors.append(exc)

        # Create the file with its final size so the parallel writers can seek into it.
        dest.write_bytes(b"")
        with dest.open("r+b") as out:
            out.truncate(size)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(fetch_range, offset, length) for offset, length in ranges]
            for future in futures:
                future.result()
        if errors:
            raise errors[0]
        return size

    def download_bytes(self, container: str, key: str) -> bytes:
        """Download a blob fully into memory (small files only)."""
        link = self._link_for(container, key, "read")
        response = self._get(link)
        try:
            if response.status_code == 404:
                raise FileNotFoundError(f"blob not found: {log_url(link)}")
            if response.status_code >= 400:
                raise BlobStorageError(f"GET {log_url(link)} failed with HTTP {response.status_code}")
            return response.read()
        finally:
            response.close()

    def get_size(self, container: str, key: str) -> int | None:
        """Return the blob's size in bytes, or None when it does not exist."""
        link = self._link_for(container, key, "read")
        response = self._head(link)
        try:
            if response.status_code == 404:
                return None
            if response.status_code >= 400:
                raise BlobStorageError(f"HEAD {log_url(link)} failed with HTTP {response.status_code}")
            length = response.headers.get("Content-Length")
            return int(length) if length is not None else 0
        finally:
            response.close()

    def get_properties(self, container: str, key: str) -> dict[str, Any] | None:
        """``{size, etag, content_type}`` of a blob, or None when it does not exist (a HEAD on a read link)."""
        link = self._link_for(container, key, "read")
        response = self._head(link)
        try:
            if response.status_code == 404:
                return None
            if response.status_code >= 400:
                raise BlobStorageError(f"HEAD {log_url(link)} failed with HTTP {response.status_code}")
            etag = response.headers.get("ETag")
            return {
                "size": int(response.headers.get("Content-Length") or 0),
                "etag": str(etag).strip('"') if etag else "",
                "content_type": response.headers.get("Content-Type"),
            }
        finally:
            response.close()

    def _head(self, link: str):
        attempt = 0
        while True:
            try:
                return self._client.head(link)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt >= RETRY_MAX_ATTEMPTS:
                    raise BlobStorageError(f"HEAD {log_url(link)} failed after {attempt + 1} attempt(s)") from exc
                delay = RETRY_BACKOFF_SECONDS * (2**attempt)
                logger.warning("HEAD %s unreachable (attempt %d/%d), retrying in %.2fs", log_url(link), attempt + 1, RETRY_MAX_ATTEMPTS, delay)
                time.sleep(delay)
                attempt += 1
                continue

    # -- upload -------------------------------------------------------------------

    def upload_bytes(self, data: bytes, container: str, key: str, content_type: str | None = None) -> int:
        """Upload an in-memory byte buffer. Returns the byte count."""
        return self.upload_stream(io.BytesIO(data), container, key, content_type=content_type, size_hint=len(data))

    def upload_stream(
        self,
        stream: BinaryIO,
        container: str,
        key: str,
        content_type: str | None = None,
        size_hint: int | None = None,
    ) -> int:
        """Upload a stream. One PUT up to :data:`BLOCK_UPLOAD_THRESHOLD`; above it, Put Block (8 MiB blocks) then
        Put Block List, using one write link for the blob (the link covers ``comp=block`` and ``comp=blocklist``).
        """
        link = self._link_for(container, key, "write")
        headers = {"x-ms-blob-type": "BlockBlob"}
        if content_type:
            headers["Content-Type"] = content_type
        if size_hint is not None and size_hint <= BLOCK_UPLOAD_THRESHOLD:
            data = stream.read()
            if len(data) > BLOCK_UPLOAD_THRESHOLD:
                # The hint lied: fall back to the block upload with what we have.
                return self._upload_block(link, io.BytesIO(data), headers, len(data))
            response = self._put(link, data, headers=headers)
            try:
                if response.status_code >= 400:
                    raise BlobStorageError(f"PUT {log_url(link)} failed with HTTP {response.status_code}")
            finally:
                response.close()
            return len(data)
        return self._upload_block(link, stream, headers, size_hint)

    def _upload_block(self, link: str, stream: BinaryIO, headers: dict[str, str], size_hint: int | None) -> int:
        """Put Block (8 MiB blocks, base64 block ids of equal length) then Put Block List. Returns the byte count."""
        block_ids: list[str] = []
        written = 0
        index = 0
        while True:
            chunk = stream.read(BLOCK_UPLOAD_SIZE)
            if not chunk:
                break
            # Equal-length base64 block ids: zero-padded index, base64-encoded.
            block_id = base64.b64encode(f"{index:07d}".encode("ascii")).decode("ascii")
            response = self._put(f"{link}{'&' if '?' in link else '?'}comp=block&blockid={block_id}", chunk)
            try:
                if response.status_code >= 400:
                    raise BlobStorageError(f"Put Block {log_url(link)} failed with HTTP {response.status_code}")
            finally:
                response.close()
            block_ids.append(block_id)
            written += len(chunk)
            index += 1
        if size_hint is not None and written != size_hint:
            raise BlobStorageError(f"upload of {log_url(link)} sent {written} of {size_hint} bytes")
        # Storage reads only this shape (a BlockList of Latest entries); any other element name is refused with HTTP 400.
        payload = '<?xml version="1.0" encoding="utf-8"?><BlockList>' + "".join(f"<Latest>{bid}</Latest>" for bid in block_ids) + "</BlockList>"
        response = self._put(
            f"{link}{'&' if '?' in link else '?'}comp=blocklist",
            payload.encode("utf-8"),
            headers=_block_list_headers(headers),
        )
        try:
            if response.status_code >= 400:
                raise BlobStorageError(f"Put Block List {log_url(link)} failed with HTTP {response.status_code}")
        finally:
            response.close()
        return written

    # -- delete / list ------------------------------------------------------------

    def delete(self, container: str, key: str) -> bool:
        """Delete a single blob through the broker (the worker never gets delete rights on a link)."""
        logical = self._logical(container)
        answer = self._broker("artifacts:delete", {"container": logical, "names": [key]})
        return int(answer.get("deleted") or 0) > 0

    def list_blobs(self, container: str, prefix: str = "") -> list[dict[str, Any]]:
        """List blobs under ``prefix`` as ``[{name, size, last_modified}]``, paging through the broker."""
        logical = self._logical(container)
        results: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            body: dict[str, Any] = {"container": logical, "prefix": prefix or ""}
            if cursor is not None:
                body["cursor"] = cursor
            answer = self._broker("artifacts:list", body)
            for item in answer.get("items") or []:
                modified = _parse_iso(item.get("lastModified"))
                results.append({"name": item["name"], "size": int(item.get("size") or 0), "last_modified": modified})
            cursor = answer.get("next")
            if not cursor:
                break
        return results

    # -- SAS ------------------------------------------------------------------------

    def generate_download_sas(self, container: str, key: str, expiry_seconds: int | None = None, *, internal: bool = False) -> str:
        """A read link for the blob, from the broker (the worker hands ffmpeg a URL this way)."""
        return self._link_for(container, key, "read")

    # -- what the brokered client does not do ------------------------------------------

    def __getattr__(self, name: str):
        # Anything not implemented here is refused by name, so a handler that starts using a new operation fails loudly
        # in its own tests instead of falling back to storage credentials.
        if name.startswith("_"):
            raise AttributeError(name)

        def refuse(*_args, **_kwargs):
            raise NotImplementedError(f"{name} is not available in assigned mode")

        return refuse


__all__ = ["BrokeredBlobClient", "log_url"]

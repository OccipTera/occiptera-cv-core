"""FakeBlobClient: a local-directory stand-in for BlobClient (unit tests).

Implements the same method surface as :class:`BlobClient` but stores blobs as
plain files under a temp root, so the existing unit-test suite keeps working
without Azurite (mirrors the existing table-fake pattern in
``tests/fakes/tables.py``).

The fake honours the same error contract: a missing blob raises
``FileNotFoundError`` from ``download``/``download_bytes`` and returns False /
None from ``exists``/``get_size``; a down store is simulated by setting
``healthy = False`` (then every op raises ``BlobStorageError``).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterator
from urllib.parse import urlencode

from cvf_core.blob.client import (
    _DISPOSITION,
    _DOWNLOAD_TYPES,
    _INLINE_TYPE,
    RANGE_STREAM_CHUNK_BYTES,
    BlobModifiedError,
    BlobRangeError,
    BlobStorageError,
    RangeStream,
    check_range_arguments,
)


class FakeBlobClient:
    def __init__(self, root: Path | str, *, latency_seconds: float = 0.0) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self.healthy = True
        self.containers: set[str] = set()
        # Download links minted with a content disposition or type, for tests to assert on.
        self.download_links: list[dict[str, str]] = []
        # Simulated per-call network latency for the transfer operations
        # (upload / download / delete); 0 keeps the fake instant.
        self.latency_seconds = float(latency_seconds)
        # One entry per storage call ("<operation> <container>/<key>"), so a test can count them.
        self.calls: list[str] = []

    def _blob_path(self, container: str, key: str) -> Path:
        return self._root / container / key

    def _check(self, context: str) -> None:
        self.calls.append(context)
        if not self.healthy:
            raise BlobStorageError(f"{context}: store is down (fake)")

    def _sleep(self) -> None:
        if self.latency_seconds:
            time.sleep(self.latency_seconds)

    # -- container handling -------------------------------------------------

    def ensure_containers(self, names) -> None:
        self._check("ensure_containers")
        for name in names:
            self.containers.add(name)
            (self._root / name).mkdir(parents=True, exist_ok=True)

    def ensure_cors(self, container: str, origins) -> None:
        # No-op for the fake (no real HTTP endpoint / CORS).
        self._check("ensure_cors")

    def health_check(self) -> bool:
        return self.healthy

    # -- upload -------------------------------------------------------------

    def upload_stream(
        self,
        stream: BinaryIO,
        container: str,
        key: str,
        content_type: str | None = None,
        size_hint: int | None = None,
    ) -> int:
        self._check(f"upload {container}/{key}")
        self._sleep()
        dest = self._blob_path(container, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        blocks = dest.parent / f"{key}.blocks"
        if blocks.is_dir():
            shutil.rmtree(blocks, ignore_errors=True)
        written = 0
        with dest.open("wb") as out:
            while chunk := stream.read(1024 * 1024):
                out.write(chunk)
                written += len(chunk)
        return written

    def upload_bytes(
        self, data: bytes, container: str, key: str, content_type: str | None = None
    ) -> int:
        import io

        return self.upload_stream(
            io.BytesIO(data), container, key, content_type=content_type, size_hint=len(data)
        )

    # -- download -----------------------------------------------------------

    def exists(self, container: str, key: str) -> bool:
        self._check(f"exists {container}/{key}")
        return self._blob_path(container, key).is_file()

    def download(self, container: str, key: str, dest: Path, *, etag: str | None = None) -> int:
        self._check(f"download {container}/{key}")
        self._sleep()
        src = self._blob_path(container, key)
        if not src.is_file():
            raise FileNotFoundError(f"blob not found: {container}/{key}")
        if etag:
            current = self.get_properties(container, key)
            if current is None or current["etag"] != etag.strip('"'):
                raise BlobModifiedError(f"blob changed since it was checked: {container}/{key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        return dest.stat().st_size

    def download_bytes(self, container: str, key: str) -> bytes:
        self._check(f"download_bytes {container}/{key}")
        src = self._blob_path(container, key)
        if not src.is_file():
            raise FileNotFoundError(f"blob not found: {container}/{key}")
        return src.read_bytes()

    def get_size(self, container: str, key: str) -> int | None:
        self._check(f"get_size {container}/{key}")
        src = self._blob_path(container, key)
        return src.stat().st_size if src.is_file() else None

    def get_properties(self, container: str, key: str) -> dict[str, Any] | None:
        self._check(f"get_properties {container}/{key}")
        path = self._blob_path(container, key)
        if not path.is_file():
            return None
        return {"size": path.stat().st_size, "etag": self._etag(path), "content_type": None}

    @staticmethod
    def _etag(path: Path) -> str:
        stat = path.stat()
        return hashlib.md5(f"{stat.st_size}-{stat.st_mtime_ns}".encode()).hexdigest()

    def open_range_stream(
        self,
        container: str,
        key: str,
        offset: int,
        length: int,
        *,
        chunk_size: int = RANGE_STREAM_CHUNK_BYTES,
        etag: str | None = None,
    ) -> RangeStream:
        """Mirrors ``BlobClient.open_range_stream`` (the range is read when it is opened)."""
        check_range_arguments(offset, length, chunk_size)
        self._check(f"open_range_stream {container}/{key}")
        self._sleep()
        src = self._blob_path(container, key)
        if not src.is_file():
            raise FileNotFoundError(f"blob not found: {container}/{key}")
        current = self._etag(src)
        if etag and current != etag.strip('"'):
            raise BlobModifiedError(f"blob changed since it was checked: {container}/{key}")
        stat = src.stat()
        if offset >= stat.st_size:
            raise BlobRangeError(f"open_range_stream {container}/{key}: range starts past the end", stat.st_size)
        with src.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(length)

        def _chunks() -> Iterator[bytes]:
            for start in range(0, len(data), chunk_size):
                yield data[start:start + chunk_size]

        return RangeStream(
            size=stat.st_size, offset=offset, length=len(data), etag=current,
            last_modified=datetime.fromtimestamp(stat.st_mtime, timezone.utc), chunks=_chunks(),
        )

    # -- locks ----------------------------------------------------------------

    def acquire_lock(self, container: str, key: str, seconds: int = 30) -> str | None:
        import time
        import uuid

        self._check("acquire_lock")
        locks = self.__dict__.setdefault("_locks", {})
        held = locks.get((container, key))
        if held and held[1] > time.monotonic():
            return None
        lease_id = uuid.uuid4().hex
        locks[(container, key)] = (lease_id, time.monotonic() + max(15, min(60, seconds)))
        return lease_id

    def renew_lock(self, container: str, key: str, lease_id: str) -> bool:
        import time

        self._check("renew_lock")
        locks = self.__dict__.setdefault("_locks", {})
        held = locks.get((container, key))
        if not held or held[0] != lease_id or held[1] <= time.monotonic():
            return False
        locks[(container, key)] = (lease_id, time.monotonic() + 30)
        return True

    def release_lock(self, container: str, key: str, lease_id: str) -> None:
        locks = self.__dict__.setdefault("_locks", {})
        if locks.get((container, key), ("",))[0] == lease_id:
            locks.pop((container, key), None)

    def copy(self, src_container: str, src_key: str, dest_container: str, dest_key: str) -> None:
        self._check(f"copy {src_container}/{src_key}")
        src = self._blob_path(src_container, src_key)
        if not src.is_file():
            raise FileNotFoundError(src_key)
        dest = self._blob_path(dest_container, dest_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    def download_range(self, container: str, key: str, offset: int, length: int) -> bytes:
        self._check(f"download_range {container}/{key}")
        src = self._blob_path(container, key)
        if not src.is_file():
            raise FileNotFoundError(f"blob not found: {container}/{key}")
        with src.open("rb") as f:
            f.seek(offset)
            return f.read(length)

    def stage_block(self, container: str, key: str, block_id: str, data: BinaryIO, size: int | None = None) -> None:
        self._check(f"stage_block {container}/{key}")
        block_file = self._blob_path(container, key).parent / f"{key}.blocks" / block_id
        block_file.parent.mkdir(parents=True, exist_ok=True)
        with block_file.open("wb") as out:
            while chunk := data.read(1024 * 1024):
                out.write(chunk)

    def get_stored_blocks(self, container: str, key: str) -> list[tuple[str, int | None]]:
        self._check(f"get_stored_blocks {container}/{key}")
        blocks_dir = self._blob_path(container, key).parent / f"{key}.blocks"
        if not blocks_dir.is_dir():
            return []
        return sorted(
            (path.name, path.stat().st_size) for path in blocks_dir.iterdir() if path.is_file()
        )

    def commit_block_list(self, container: str, key: str, block_ids: list[str], content_type: str | None = None) -> None:
        self._check(f"commit_block_list {container}/{key}")
        blocks_dir = self._blob_path(container, key).parent / f"{key}.blocks"
        dest = self._blob_path(container, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as out:
            for block_id in block_ids:
                block_file = blocks_dir / block_id
                if not block_file.is_file():
                    raise FileNotFoundError(f"block not found: {block_id}")
                with block_file.open("rb") as src:
                    shutil.copyfileobj(src, out)
        shutil.rmtree(blocks_dir, ignore_errors=True)

    # -- move ---------------------------------------------------------------

    def move(self, container: str, src_key: str, dest_key: str) -> bool:
        """Relocate a blob within a container (mirrors BlobClient.move)."""
        self._check(f"move {container}/{src_key} -> {dest_key}")
        src = self._blob_path(container, src_key)
        if not src.is_file():
            return False
        dest = self._blob_path(container, dest_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        return True

    # -- delete -------------------------------------------------------------

    def delete(self, container: str, key: str) -> bool:
        self._check(f"delete {container}/{key}")
        self._sleep()
        src = self._blob_path(container, key)
        blocks = src.parent / f"{key}.blocks"
        if blocks.is_dir():
            shutil.rmtree(blocks, ignore_errors=True)
        if src.is_file():
            src.unlink()
            return True
        return False

    def delete_prefix(self, container: str, prefix: str) -> int:
        self._check(f"delete_prefix {container}/{prefix}")
        deleted = 0
        for blob in self.list_blobs(container, prefix):
            self.delete(container, blob["name"])
            deleted += 1
        return deleted

    # -- list ---------------------------------------------------------------

    def list_blobs(self, container: str, prefix: str = "") -> list[dict[str, Any]]:
        self._check(f"list {container}/{prefix}")
        base = self._root / container
        if not base.is_dir():
            return []
        results = []
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            name = path.relative_to(base).as_posix()
            if prefix and not name.startswith(prefix):
                continue
            results.append(
                {
                    "name": name,
                    "size": path.stat().st_size,
                    "last_modified": datetime.now(timezone.utc),
                }
            )
        results.sort(key=lambda item: item["name"])
        return results

    # -- SAS (presigned) URLs ----------------------------------------------

    def generate_upload_sas(
        self, container: str, key: str, expiry_seconds: int | None = None, *, allow_read: bool = False
    ) -> str:
        # The fake has no real HTTP endpoint; return a deterministic URL the
        # tests can assert on. The browser-PUT leg is only exercised in the
        # Azurite integration tests.
        self._check(f"generate_upload_sas {container}/{key}")
        return f"fake://blob/{container}/{key}"

    def generate_download_sas(
        self, container: str, key: str, expiry_seconds: int | None = None, *, internal: bool = False,
        content_disposition: str | None = None, content_type: str | None = None,
    ) -> str:
        """Same refusals as the real client; the headers asked for are recorded and added to the link as ``rscd``/``rsct``."""
        self._check(f"generate_download_sas {container}/{key}")
        if content_disposition is not None and not re.fullmatch(_DISPOSITION, content_disposition):
            raise ValueError('content_disposition must be: attachment or inline; filename="<plain name>"')
        if content_type is not None and content_type not in _DOWNLOAD_TYPES:
            raise ValueError("content_type is not one of the allowed download types")
        if content_disposition is not None and content_disposition.startswith("inline") and content_type != _INLINE_TYPE:
            raise ValueError("an inline link needs content_type image/jpeg")
        link = f"fake://blob/{container}/{key}"
        headers = {}
        if content_disposition is not None:
            headers["rscd"] = content_disposition
        if content_type is not None:
            headers["rsct"] = content_type
        if headers:
            self.download_links.append({"container": container, "key": key, **headers})
            link += "?" + urlencode(headers)
        return link

    # -- test helpers -------------------------------------------------------

    def reset(self) -> None:
        shutil.rmtree(self._root, ignore_errors=True)
        self._root.mkdir(parents=True, exist_ok=True)
        self.containers.clear()
        self.download_links.clear()


__all__ = ["FakeBlobClient"]

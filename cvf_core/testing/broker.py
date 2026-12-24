"""The doubles for the brokered blob client's tests: a fake artifact broker and a fake blob HTTP server.

Both are in-process ``http.server`` instances on ``127.0.0.1`` with an ephemeral port (never 5173 or 8000). The
fake blob server speaks just enough of the Azure Blob HTTP protocol for the client: GET (with ``Range`` and
``If-Match``), HEAD, PUT blob, Put Block and Put Block List. The fake broker checks the bearer token, enforces a
scope table the test passes in, counts its calls, and hands out signed links to the fake blob server — the same
routes and bodies the real API's artifact broker answers (design 03 §2).
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

# How long a fake link stays valid (the real broker signs for 30 minutes).
LINK_TTL_SECONDS = 1800


class FakeBlobServer:
    """An in-memory blob store over plain HTTP: GET/HEAD/PUT blob, Put Block, Put Block List."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # container -> name -> {"data": bytes, "content_type": str | None, "etag": str}
        self._blobs: dict[str, dict[str, dict[str, Any]]] = {}
        # container -> name -> {block_id: bytes} (uncommitted blocks)
        self._blocks: dict[str, dict[str, dict[str, bytes]]] = {}
        # Fault injection: the next N GET/HEAD/PUT answers are this status (then the request is served normally).
        self.fail_next: dict[str, int] = {}
        self.fail_status = 503
        self.requests: list[str] = []  # one entry per HTTP request: "METHOD path"

    # -- store helpers ---------------------------------------------------------

    def put(self, container: str, name: str, data: bytes, content_type: str | None = None,
            last_modified: datetime | None = None) -> None:
        with self._lock:
            self._blobs.setdefault(container, {})[name] = {
                "data": data,
                "content_type": content_type,
                "etag": self._etag(data),
                "last_modified": last_modified,
            }

    def get(self, container: str, name: str) -> bytes | None:
        with self._lock:
            blob = self._blobs.get(container, {}).get(name)
            return None if blob is None else bytes(blob["data"])

    def content_type(self, container: str, name: str) -> str | None:
        with self._lock:
            blob = self._blobs.get(container, {}).get(name)
            return None if blob is None else blob["content_type"]

    def etag(self, container: str, name: str) -> str | None:
        with self._lock:
            blob = self._blobs.get(container, {}).get(name)
            return None if blob is None else blob["etag"]

    def list(self, container: str, prefix: str = "") -> list[dict[str, Any]]:
        with self._lock:
            items = []
            for name, blob in sorted(self._blobs.get(container, {}).items()):
                if prefix and not name.startswith(prefix):
                    continue
                modified = blob.get("last_modified") or datetime.now(timezone.utc)
                items.append({
                    "name": name,
                    "size": len(blob["data"]),
                    "lastModified": modified.isoformat(),
                    "etag": blob["etag"],
                })
            return items

    @staticmethod
    def _etag(data: bytes) -> str:
        return hashlib.md5(data).hexdigest()

    # -- HTTP server -------------------------------------------------------------

    def start(self) -> str:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # no per-request stderr noise
                pass

            def _send(self, status: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _blob(self) -> tuple[str, str] | None:
                # /{container}/{name}
                parts = urlsplit(self.path).path.strip("/").split("/", 1)
                if len(parts) != 2 or not parts[0] or not parts[1]:
                    return None
                return parts[0], parts[1]

            def _maybe_fail(self) -> bool:
                key = self.command
                remaining = server.fail_next.get(key, 0)
                if remaining > 0:
                    server.fail_next[key] = remaining - 1
                    self._send(server.fail_status)
                    return True
                return False

            def do_GET(self) -> None:
                server.requests.append(f"GET {self.path}")
                if self._maybe_fail():
                    return
                target = self._blob()
                if target is None:
                    self._send(404)
                    return
                container, name = target
                with server._lock:
                    blob = server._blobs.get(container, {}).get(name)
                    if blob is None:
                        self._send(404)
                        return
                    data = blob["data"]
                    etag = blob["etag"]
                    content_type = blob["content_type"] or "application/octet-stream"
                if_match = self.headers.get("If-Match")
                if if_match and if_match.strip('"') != etag:
                    self._send(412)
                    return
                range_header = self.headers.get("Range")
                if range_header:
                    # bytes=START-END (the only form the client sends)
                    spec = range_header.split("=", 1)[1]
                    start_s, end_s = spec.split("-", 1)
                    start = int(start_s)
                    end = int(end_s) if end_s else len(data) - 1
                    end = min(end, len(data) - 1)
                    if start > end or start >= len(data):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(data)}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    chunk = data[start : end + 1]
                    self._send(
                        206,
                        chunk,
                        {
                            "Content-Range": f"bytes {start}-{end}/{len(data)}",
                            "ETag": etag,
                            "Content-Type": content_type,
                        },
                    )
                    return
                self._send(
                    200,
                    data,
                    {"ETag": etag, "Content-Type": content_type},
                )

            def do_HEAD(self) -> None:
                server.requests.append(f"HEAD {self.path}")
                if self._maybe_fail():
                    return
                target = self._blob()
                if target is None:
                    self._send(404)
                    return
                container, name = target
                with server._lock:
                    blob = server._blobs.get(container, {}).get(name)
                    if blob is None:
                        self._send(404)
                        return
                    data = blob["data"]
                    etag = blob["etag"]
                    content_type = blob["content_type"] or "application/octet-stream"
                # A HEAD carries the blob's Content-Length, not the (empty) body's.
                self.send_response(200)
                self.send_header("ETag", etag)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()

            def do_PUT(self) -> None:
                server.requests.append(f"PUT {self.path}")
                if self._maybe_fail():
                    return
                split = urlsplit(self.path)
                query = parse_qs(split.query)
                target = self._blob()
                if target is None:
                    self._send(404)
                    return
                container, name = target
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                if query.get("comp") == ["block"]:
                    block_id = (query.get("blockid") or [""])[0]
                    with server._lock:
                        server._blocks.setdefault(container, {}).setdefault(name, {})[block_id] = body
                    self._send(201)
                    return
                if query.get("comp") == ["blocklist"]:
                    # Real storage reads only <BlockList><Latest>id</Latest>...</BlockList>; anything else is a 400.
                    import re

                    if self.headers.get("x-ms-blob-type"):
                        # Real storage refuses this Put Block List header (HTTP 400 InvalidHeaderValue).
                        self._send(400)
                        return
                    text = body.decode("utf-8")
                    ids = re.findall(r"<Latest>(.*?)</Latest>", text)
                    if not re.fullmatch(r"(<\?xml[^>]*\?>)?<BlockList>(<Latest>[^<]*</Latest>)+</BlockList>", text):
                        self._send(400)
                        return
                    with server._lock:
                        staged = server._blocks.get(container, {}).get(name, {})
                        data = b"".join(staged[bid] for bid in ids)
                        server._blobs.setdefault(container, {})[name] = {
                            "data": data,
                            "content_type": self.headers.get("x-ms-blob-content-type"),
                            "etag": server._etag(data),
                        }
                        server._blocks.get(container, {}).pop(name, None)
                    self._send(201)
                    return
                with server._lock:
                    server._blobs.setdefault(container, {})[name] = {
                        "data": body,
                        "content_type": self.headers.get("Content-Type"),
                        "etag": server._etag(body),
                    }
                self._send(201)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "FakeBlobServer":
        self.url = self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()


class FakeBroker:
    """The fake artifact broker: the routes of design 03 §2 over an in-process HTTP server.

    ``scope`` is a mapping ``container -> set of names`` (a name is in scope when it is listed or starts with a
    listed entry that ends in ``/``). The bearer must equal ``token()`` (a callable, so a test can rotate the
    token between calls). Every call is counted in ``calls`` (``action -> count``).
    """

    def __init__(self, blob: FakeBlobServer, scope: dict[str, set[str]], token: Any = "t0") -> None:
        self._blob = blob
        self._scope = scope
        self._token = token
        self.calls: dict[str, int] = {}
        self._lock = threading.Lock()
        self._seen_tokens: list[str] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _count(self, action: str) -> None:
        with self._lock:
            self.calls[action] = self.calls.get(action, 0) + 1

    def _expected_token(self) -> str:
        return self._token() if callable(self._token) else self._token

    def _in_scope(self, container: str, name: str) -> bool:
        allowed = self._scope.get(container)
        if allowed is None:
            return False
        return any(name == entry or (entry.endswith("/") and name.startswith(entry)) for entry in allowed)

    def _links(self, container: str, names: list[str], mode: str) -> dict[str, str]:
        base = self._blob.url
        links = {}
        for name in names:
            query = f"sig={hashlib.md5(f'{mode}:{container}:{name}'.encode()).hexdigest()[:16]}"
            links[name] = f"{base}/{container}/{name}?{query}"
        return links

    def _handle(self, action: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self._count(action)
        container = body.get("container", "")
        if action == "artifacts:list":
            prefix = body.get("prefix", "")
            cursor = body.get("cursor")
            items = self._blob.list(container, prefix)
            if cursor:
                items = [item for item in items if item["name"] > cursor]
            page = items[:5000]
            nxt = page[-1]["name"] if len(items) > len(page) else None
            return 200, {"items": page, "next": nxt}
        names = body.get("names") or []
        if len(names) > 500:
            return 400, {"detail": "too many names"}
        if any(not self._in_scope(container, name) for name in names):
            return 403, {"detail": "worker.artifact_scope"}
        if action == "artifacts:delete":
            deleted = 0
            for name in names:
                with self._blob._lock:
                    if self._blob._blobs.get(container, {}).pop(name, None) is not None:
                        deleted += 1
            return 200, {"deleted": deleted}
        # read / write
        expires = (datetime.now(timezone.utc) + timedelta(seconds=LINK_TTL_SECONDS)).isoformat()
        return 200, {"links": self._links(container, names, "read" if action == "artifacts:read" else "write"), "expiresAt": expires}

    def start(self) -> str:
        broker = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                path = urlsplit(self.path).path
                # /internal/v1/worker/jobs/{job}/attempts/{attempt}/{action}
                parts = path.strip("/").split("/")
                if len(parts) != 8 or parts[0] != "internal" or parts[5] != "attempts":
                    self._answer(404, {})
                    return
                action = parts[7]
                bearer = (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip()
                with broker._lock:
                    broker._seen_tokens.append(bearer)
                if bearer != broker._expected_token():
                    self._answer(401, {"detail": "worker.token_invalid"})
                    return
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                status, payload = broker._handle(action, body)
                self._answer(status, payload)

            def _answer(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def stop(self) -> None:
        assert self._httpd is not None
        self._httpd.shutdown()
        self._httpd.server_close()
        assert self._thread is not None
        self._thread.join(timeout=5)

    def __enter__(self) -> "FakeBroker":
        self.url = self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()


__all__ = ["FakeBlobServer", "FakeBroker"]

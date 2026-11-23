"""How a worker proves itself to the API: the shared secret (local) or a fresh Entra token per request (cloud)."""

import functools

import httpx

from cvf_core.worker.runner import HttpWorkerApi


def _api(monkeypatch, seen: list[str], **kwargs) -> HttpWorkerApi:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization", ""))
        return httpx.Response(200, json={"ok": True})

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", functools.partial(real, transport=httpx.MockTransport(handler)))
    return HttpWorkerApi("http://api.test", **kwargs)


def test_the_shared_secret_is_sent_as_a_bearer_header(monkeypatch):
    seen: list[str] = []
    api = _api(monkeypatch, seen, secret="local-secret")
    api.heartbeat("1001", "a1", "w1")
    assert seen == ["Bearer local-secret"]


def test_a_token_provider_is_asked_for_every_request(monkeypatch):
    seen: list[str] = []
    tokens = iter(["token-one", "token-two", "token-three"])
    api = _api(monkeypatch, seen, token_provider=lambda: next(tokens))
    api.heartbeat("1001", "a1", "w1")
    api.heartbeat("1001", "a1", "w1")
    api.claim("1001", "a1", "w1", 1)
    assert seen == ["Bearer token-one", "Bearer token-two", "Bearer token-three"]


def test_with_a_token_provider_the_secret_is_not_used(monkeypatch):
    seen: list[str] = []
    api = _api(monkeypatch, seen, secret="ignored", token_provider=lambda: "entra-token")
    api.heartbeat("1001", "a1", "w1")
    assert seen == ["Bearer entra-token"]

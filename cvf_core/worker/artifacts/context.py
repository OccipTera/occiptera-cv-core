"""What a worker in ``assigned`` mode knows about its run, shared by the HTTP client and the brokered blob client.

The run token lives in one thread-safe holder: the worker API client replaces it with the fresh one every heartbeat
answers with, and the brokered blob client reads it on every call (never caching it), so neither can hold a stale token.
The token is never logged and never put in the environment.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


class TokenHolder:
    def __init__(self, token: str = "") -> None:
        self._lock = threading.Lock()
        self._token = token

    def get(self) -> str:
        with self._lock:
            return self._token

    def set(self, token: str) -> None:
        with self._lock:
            self._token = token

    def __repr__(self) -> str:  # never show the token in a log line or a traceback
        return "TokenHolder(<hidden>)"


@dataclass(frozen=True)
class AssignedContext:
    api_url: str
    job_id: str
    attempt_id: str
    holder: TokenHolder


_context: AssignedContext | None = None


def set_assigned_context(context: AssignedContext | None) -> None:
    global _context
    _context = context


def get_assigned_context() -> AssignedContext | None:
    return _context


__all__ = ["AssignedContext", "TokenHolder", "get_assigned_context", "set_assigned_context"]

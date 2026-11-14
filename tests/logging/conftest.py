"""Pytest path setup + shared fixtures for the common_logging suite.

No NATS server and no network: the publisher runs against a
:class:`FakeTransport`. Async tests use ``asyncio.run`` per test (the
project has no pytest-asyncio dependency).
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


class FakeTransport:
    """In-memory Transport double: records publishes, can be forced down."""

    def __init__(self) -> None:
        self.published: list[tuple[str, dict]] = []
        self.down = False
        self.closed = False
        self.publish_calls = 0

    @property
    def connected(self) -> bool:
        return not self.down and not self.closed

    async def publish(self, subject: str, data: bytes) -> None:
        from common_logging.transport import TransportDown

        self.publish_calls += 1
        if self.down:
            raise TransportDown("forced down")
        self.published.append((subject, json.loads(data)))

    async def close(self) -> None:
        self.closed = True

    def events_for(self, subject: str) -> list[dict]:
        return [payload for subj, payload in self.published if subj == subject]

    async def wait_until(self, predicate, timeout: float = 3.0) -> None:
        """Await (inside the scenario's loop) until the predicate holds."""
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"condition not met within {timeout}s")


@pytest.fixture()
def fake_transport() -> FakeTransport:
    return FakeTransport()


def run_async(coro, timeout: float = 10.0):
    """Run an async scenario to completion in a fresh event loop."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(asyncio.wait_for(coro, timeout=timeout))
    finally:
        loop.close()


@pytest.fixture()
def run():
    return run_async

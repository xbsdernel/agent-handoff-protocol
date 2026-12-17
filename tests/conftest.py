"""Shared test helpers (R-19).

Single home for the fakes/predicates that several test modules previously
duplicated (`FailingSink` existed in three copies). Migrate new tests to
these helpers instead of defining local variants.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from telemetry.interfaces import Event, EventSink


class FailingSink(EventSink):
    """Sink whose ``emit`` always raises an operational failure."""

    def __init__(self, exc: BaseException | None = None) -> None:
        self._exc = exc if exc is not None else RuntimeError("telemetry writer failed")
        self.calls = 0

    async def emit(self, event: Event) -> None:
        self.calls += 1
        raise self._exc

    async def flush(self) -> None:
        return None


class RecordingSink(EventSink):
    """Capturing sink that records every emitted event."""

    def __init__(self) -> None:
        self.events: list[Event] = []
        self.invalid = 0

    async def emit(self, event: Event) -> None:
        self.events.append(event)

    async def flush(self) -> None:
        return None

    def note_invalid_event(self) -> None:
        self.invalid += 1

    def event_types(self) -> list[str]:
        return [event.event_type for event in self.events]

    def of_type(self, event_type: str) -> list[Event]:
        return [event for event in self.events if event.event_type == event_type]


async def wait_until(
    predicate: Callable[[], bool] | Callable[[], Awaitable[bool]],
    *,
    timeout: float = 2.0,
    interval: float = 0.01,
) -> None:
    """Poll ``predicate`` until true; raise ``AssertionError`` on timeout."""

    deadline = time.monotonic() + timeout
    while True:
        result = predicate()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(f"condition not met within {timeout}s")
        await asyncio.sleep(interval)


@pytest.fixture(autouse=True)
async def _no_leaked_tasks() -> Any:
    """Assert an async test leaves no unexpectedly pending asyncio tasks.

    Allowlist: the current task itself. Anything spawned during the test
    (router consumers/handlers, sink writers, driver workers, collectors)
    must be stopped/cancelled/awaited by the test — leaks are real bugs
    (R-19 §6.4), not fixture noise.
    """

    try:
        before = asyncio.all_tasks()
    except RuntimeError:  # pragma: no cover - no running loop in sync tests
        before = set()
    yield
    # Grace poll: framework finalizers (e.g. httpx async-generator cleanup
    # tasks) finish a tick later; genuine leaks persist and still fail.
    deadline = time.monotonic() + 0.5
    while True:
        await asyncio.sleep(0)
        try:
            after = asyncio.all_tasks()
        except RuntimeError:  # pragma: no cover
            return
        current = asyncio.current_task()
        leaked = after - before - ({current} if current is not None else set())
        leaked = {t for t in leaked if not t.done()}
        if not leaked or time.monotonic() >= deadline:
            break
        await asyncio.sleep(0.01)
    assert not leaked, f"leaked asyncio tasks: {[t.get_name() for t in leaked]}"

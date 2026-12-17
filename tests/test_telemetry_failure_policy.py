"""Tests for the fail-open telemetry policy (R-07).

Covers the shared ``safe_emit`` helper and the background collectors'
visibility/counting behaviour. No network, GPU or Docker is required.
"""

from __future__ import annotations

import logging
import sys
from types import ModuleType
from typing import Any

import pytest

from telemetry.engine_scraper import EngineScraper
from telemetry.gpu_sampler import GPUSampler
from telemetry.interfaces import Event, EventSink
from telemetry.models import LLMCallEvent
from telemetry.safe_emit import safe_emit


class _RecordingSink(EventSink):
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.run_id = "run-1"
        self.invalid = 0

    async def emit(self, event: Event) -> None:
        self.events.append(event)

    async def flush(self) -> None:
        return None

    def note_invalid_event(self) -> None:
        self.invalid += 1


class _WriterFailingSink(EventSink):
    async def emit(self, event: Event) -> None:
        raise RuntimeError("telemetry writer failed")

    async def flush(self) -> None:
        return None


class _ProgrammingErrorSink(EventSink):
    def __init__(self) -> None:
        self.invalid = 0

    async def emit(self, event: Event) -> None:
        raise TypeError("bad event")

    async def flush(self) -> None:
        return None

    def note_invalid_event(self) -> None:
        self.invalid += 1


def _event() -> LLMCallEvent:
    return LLMCallEvent(event_type="llm_call", run_id="run-1")


# ---------------------------------------------------------------------------
# safe_emit
# ---------------------------------------------------------------------------


async def test_safe_emit_swallows_writer_failure() -> None:
    """Operational sink failures are swallowed (fail-open)."""

    assert await safe_emit(_WriterFailingSink(), _event()) is False


async def test_safe_emit_propagates_programming_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Programming errors are logged at ERROR, counted, and re-raised."""

    sink = _ProgrammingErrorSink()
    with (
        caplog.at_level(logging.ERROR, logger="telemetry.safe_emit"),
        pytest.raises(TypeError, match="bad event"),
    ):
        await safe_emit(sink, _event())

    assert sink.invalid == 1
    errors = [
        record
        for record in caplog.records
        if record.name == "telemetry.safe_emit" and record.levelno == logging.ERROR
    ]
    assert len(errors) == 1
    assert "bad event" in errors[0].getMessage()


# ---------------------------------------------------------------------------
# Collectors
# ---------------------------------------------------------------------------


async def test_scraper_logs_after_repeated_failures(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Repeated scrape failures are counted and warned about once."""

    sink = _RecordingSink()
    scraper = EngineScraper(sink, "http://example.invalid/metrics")  # type: ignore[arg-type]
    iterations = {"count": 0}

    def fail_fetch(*args: Any, **kwargs: Any) -> str:
        raise OSError("connection refused")

    async def stop_after_three(_delay: float) -> None:
        iterations["count"] += 1
        if iterations["count"] >= 3:
            scraper._running = False

    monkeypatch.setattr(scraper, "_fetch", fail_fetch)
    monkeypatch.setattr("telemetry.engine_scraper.asyncio.sleep", stop_after_three)

    scraper._running = True
    with caplog.at_level(logging.WARNING, logger="telemetry.engine_scraper"):
        await scraper._run_loop()

    stats = scraper.stats()
    assert stats["scrapes"] == 3
    assert stats["failures"] == 3
    assert stats["invalid_events"] == 0
    warnings = [
        record
        for record in caplog.records
        if record.name == "telemetry.engine_scraper" and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "connection refused" in warnings[0].getMessage()


async def test_sampler_counts_invalid_events(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A malformed sample event is logged at ERROR and counted, not hidden."""

    sink = _RecordingSink()
    sampler = GPUSampler(sink)  # type: ignore[arg-type]

    monkeypatch.setattr(
        sampler,
        "_read_all_devices",
        lambda: [{"device_index": 0, "memory_used_bytes": -1}],
    )

    async def stop_after_one(_delay: float) -> None:
        sampler._running = False

    monkeypatch.setattr("telemetry.gpu_sampler.asyncio.sleep", stop_after_one)

    sampler._running = True
    with caplog.at_level(logging.ERROR, logger="telemetry.safe_emit"):
        await sampler._run_loop()

    stats = sampler.stats()
    assert stats["samples"] == 1
    assert stats["invalid_events"] == 1
    assert sink.invalid == 1
    errors = [
        record
        for record in caplog.records
        if record.name == "telemetry.safe_emit" and record.levelno == logging.ERROR
    ]
    assert len(errors) == 1


async def test_sampler_stop_logs_shutdown_failure(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failing ``nvmlShutdown`` is logged, not silently swallowed (R-07 AC)."""

    fake_pynvml = ModuleType("pynvml")

    def fail_shutdown() -> None:
        raise RuntimeError("nvml shutdown exploded")

    fake_pynvml.nvmlShutdown = fail_shutdown  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)

    sampler = GPUSampler(_RecordingSink())  # type: ignore[arg-type]
    sampler._initialised = True

    with caplog.at_level(logging.WARNING, logger="telemetry.gpu_sampler"):
        await sampler.stop()

    warnings = [
        record
        for record in caplog.records
        if record.name == "telemetry.gpu_sampler" and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "shutdown failed" in warnings[0].getMessage()
    assert "nvml shutdown exploded" in warnings[0].getMessage()

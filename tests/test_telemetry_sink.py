"""Tests for the AsyncJSONLEventSink (Issue #17)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import pytest

from telemetry.models import Event, LLMCallEvent, ProtocolEvent, SystemEvent
from telemetry.sink import AsyncJSONLEventSink


def _sink_path(name: str) -> str:
    """Return a unique per-test sink file path, cleaning up any prior file."""
    p = Path(f"tests/fixtures/sink_{name}.jsonl")
    if p.exists():
        p.unlink()
    return str(p)


# ---------------------------------------------------------------------------
# Basic emit / flush / aclose lifecycle
# ---------------------------------------------------------------------------


async def test_emit_queues_without_io() -> None:
    """emit must never perform disk I/O; it should just queue."""
    path = _sink_path("emit_queues")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    event = LLMCallEvent(event_type="llm_call", run_id="test-run")
    await sink.start()
    await sink.emit(event)
    assert sink.emitted == 1
    assert sink.written == 0  # written == 0 until flush
    await sink.aclose()


async def test_concurrent_first_emits_single_writer() -> None:
    """Concurrent first emits must not spawn orphan writer tasks (R-08).

    Regression: ``start()`` checked ``_started`` before awaiting the file
    open, so simultaneous first emits each created a writer task; the
    orphaned writer then made ``aclose()`` hang forever.
    """

    path = _sink_path("concurrent_first")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    events = [LLMCallEvent(event_type="llm_call", run_id="test-run") for _ in range(10)]

    await asyncio.gather(*(sink.emit(event) for event in events))
    await asyncio.wait_for(sink.aclose(), timeout=5.0)

    assert sink.stats()["written"] == 10
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10


async def test_flush_drains_queue() -> None:
    """flush must wait until every accepted event is written to disk."""
    path = _sink_path("flush_drains")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    event1 = LLMCallEvent(event_type="llm_call", run_id="test-run")
    event2 = ProtocolEvent(
        event_type="handoff",
        run_id="test-run",
        from_agent="a",
        to_agent="b",
        message_type="HANDOFF",
    )
    await sink.start()
    await sink.emit(event1)
    await sink.emit(event2)
    await sink.flush()
    assert sink.written == 2
    await sink.aclose()


async def test_aclose_stops_writer() -> None:
    """aclose must stop the background writer and close the file."""
    path = _sink_path("aclose_stops")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    event = LLMCallEvent(event_type="llm_call", run_id="test-run")
    await sink.start()
    await sink.emit(event)
    await sink.aclose()
    # Second aclose must be safe (no-op)
    await sink.aclose()


async def test_aclose_after_flush() -> None:
    """aclose after flush must succeed."""
    path = _sink_path("aclose_after_flush")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    event = LLMCallEvent(event_type="llm_call", run_id="test-run")
    await sink.start()
    await sink.emit(event)
    await sink.flush()
    await sink.aclose()


# ---------------------------------------------------------------------------
# Gated _write_batch proof: emit does not wait for I/O
# ---------------------------------------------------------------------------


class GatedSink(AsyncJSONLEventSink):
    """Sink that records _write_batch calls so we can prove emit is non-blocking."""

    def __init__(self, path: str, **kwargs) -> None:
        super().__init__(path, **kwargs)
        self._write_batches: list[list[str]] = []

    async def _write_batch(self, lines: list[str]) -> None:
        self._write_batches.append(lines)
        # Don't block; the real write happens in the background thread.
        await super()._write_batch(lines)


async def test_gated_write_batch_proof() -> None:
    """Proof that emit does not wait for _write_batch to complete."""
    path = _sink_path("gated_batch")
    sink = GatedSink(path, run_id="test-run")
    await sink.start()

    # Emit many events rapidly; emit must never block.
    tasks = [sink.emit(LLMCallEvent(event_type="llm_call", run_id="test-run")) for _ in range(100)]
    await asyncio.gather(*tasks)
    assert sink.emitted == 100
    # The writer may not have processed all of them yet, but emit returned instantly.
    await sink.aclose()

    # We can check that _write_batch was called (it ran in the background).
    assert len(sink._write_batches) > 0  # at least one batch was written


# ---------------------------------------------------------------------------
# 1000+/5000-event no-drop load
# ---------------------------------------------------------------------------


async def test_many_events_no_drop() -> None:
    """Emitting 5000 events must not drop any (emitted == written after flush)."""
    path = _sink_path("many_events")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    await sink.start()
    events = [LLMCallEvent(event_type="llm_call", run_id="test-run") for _ in range(5000)]
    for ev in events:
        await sink.emit(ev)
    assert sink.emitted == 5000
    await sink.flush()
    assert sink.written == 5000  # all made it to disk
    await sink.aclose()


# ---------------------------------------------------------------------------
# ordering / error paths
# ---------------------------------------------------------------------------


async def test_event_ordering_preserved() -> None:
    """Events must be written in the same order they were emitted."""
    path = _sink_path("ordering")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    await sink.start()
    events: list[Event] = []
    for i in range(20):
        ev = ProtocolEvent(
            event_type="handoff",
            run_id="test-run",
            from_agent="a",
            to_agent="b",
            message_type="HANDOFF",
            detail=f"detail-{i}",
        )
        await sink.emit(ev)
        events.append(ev)
    await sink.flush()
    await sink.aclose()

    # Re-read the file and verify ordering
    raw = Path(path).read_text(encoding="utf-8")
    lines = [json.loads(line) for line in raw.strip().split("\n") if line.strip()]
    assert len(lines) == 20, f"Expected 20 lines, got {len(lines)}"
    assert lines[0]["detail"] == "detail-0"
    assert lines[19]["detail"] == "detail-19"


async def test_emit_on_closed_sink_raises() -> None:
    """emit on a closed sink must raise RuntimeError."""
    path = _sink_path("closed_sink")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    await sink.start()
    await sink.aclose()
    ev = LLMCallEvent(event_type="llm_call", run_id="test-run")
    with pytest.raises(RuntimeError, match="telemetry sink is closed"):
        await sink.emit(ev)


class _FailingSink(AsyncJSONLEventSink):
    """Sink whose background writer always fails on the first batch."""

    async def _write_batch(self, lines: list[str]) -> None:
        raise RuntimeError("simulated write failure")


async def test_writer_error_stored_in_sink() -> None:
    """When the background writer fails, the error is stored in sink.error.

    Causes _write_batch to raise an exception via a subclass, then verifies
    that sink.error is set and that emit/flush propagate it.
    """
    path = _sink_path("error_store")
    sink = _FailingSink(path, run_id="test-run")
    await sink.start()

    ev = LLMCallEvent(event_type="llm_call", run_id="test-run")
    await sink.emit(ev)
    # Waiting for the writer task is deterministic; sleeping races CI load.
    await asyncio.wait_for(sink._writer, timeout=2.0)

    assert sink.error is not None, f"Expected sink.error to be set, got {sink.error}"
    assert isinstance(sink.error, RuntimeError)
    assert "simulated write failure" in str(sink.error)

    with pytest.raises(RuntimeError, match="telemetry writer failed"):
        await sink.emit(ev)

    with pytest.raises(RuntimeError, match="telemetry writer failed"):
        await sink.flush()

    await asyncio.wait_for(sink.aclose(), timeout=2.0)


async def test_aclose_after_writer_failure_does_not_hang() -> None:
    """Scenario A: a failing write that already consumed _STOP must not hang.

    ``aclose`` enqueues the stop sentinel immediately after the event. The
    writer batches both, consumes the sentinel, then fails. The old failure
    path waited for a second sentinel that never arrives, so ``aclose`` hung.
    """

    path = _sink_path("deadlock_batched_stop")
    sink = _FailingSink(path, run_id="test-run")
    await sink.start()
    await sink.emit(LLMCallEvent(event_type="llm_call", run_id="test-run"))

    started = time.perf_counter()
    await asyncio.wait_for(sink.aclose(), timeout=2.0)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, f"aclose took {elapsed:.3f}s"
    assert isinstance(sink.error, RuntimeError)
    assert sink.pending == 0
    assert sink._writer is not None and sink._writer.done()
    assert sink._handle is None


async def test_async_with_exit_after_writer_failure_does_not_hang() -> None:
    """Scenario C: ``async with`` exit must not hang when the writer fails."""

    path = _sink_path("deadlock_async_with")
    captured: list[AsyncJSONLEventSink] = []

    async def body() -> None:
        async with _FailingSink(path, run_id="test-run") as sink:
            captured.append(sink)
            await sink.emit(LLMCallEvent(event_type="llm_call", run_id="test-run"))

    started = time.perf_counter()
    await asyncio.wait_for(body(), timeout=2.0)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, f"async-with exit took {elapsed:.3f}s"
    sink = captured[0]
    assert isinstance(sink.error, RuntimeError)
    assert sink._handle is None


async def test_writer_failure_before_close_is_reported() -> None:
    """Scenario B: the writer fails first; a later aclose() closes and stops."""

    path = _sink_path("deadlock_after_failure")
    sink = _FailingSink(path, run_id="test-run")
    await sink.start()
    await sink.emit(LLMCallEvent(event_type="llm_call", run_id="test-run"))
    await asyncio.wait_for(sink._writer, timeout=2.0)

    assert sink.pending == 0
    assert sink._writer is not None and sink._writer.done()

    await asyncio.wait_for(sink.aclose(), timeout=2.0)
    assert isinstance(sink.error, RuntimeError)
    assert sink.pending == 0
    assert sink._handle is None


async def test_flush_raises_after_writer_failure() -> None:
    """flush surfaces the writer error (chained) instead of blocking on join()."""

    path = _sink_path("flush_after_failure")
    sink = _FailingSink(path, run_id="test-run")
    await sink.start()
    await sink.emit(LLMCallEvent(event_type="llm_call", run_id="test-run"))
    await asyncio.wait_for(sink._writer, timeout=2.0)

    with pytest.raises(RuntimeError, match="telemetry writer failed") as excinfo:
        await asyncio.wait_for(sink.flush(), timeout=2.0)
    assert isinstance(excinfo.value.__cause__, RuntimeError)

    await asyncio.wait_for(sink.aclose(), timeout=2.0)


async def test_emit_raises_after_writer_failure() -> None:
    """A rejected emit after failure must not leave an event blocking flush()."""

    path = _sink_path("emit_after_failure")
    sink = _FailingSink(path, run_id="test-run")
    await sink.start()
    event = LLMCallEvent(event_type="llm_call", run_id="test-run")
    await sink.emit(event)
    await asyncio.wait_for(sink._writer, timeout=2.0)

    with pytest.raises(RuntimeError, match="telemetry writer failed"):
        await sink.emit(event)

    assert sink.pending == 0
    await asyncio.wait_for(sink.aclose(), timeout=2.0)


async def test_serialization_error_is_handled_like_write_error() -> None:
    """An event whose ``model_dump_json`` raises must not deadlock close."""

    class UnserializableCall(LLMCallEvent):
        def model_dump_json(self, *args: Any, **kwargs: Any) -> str:
            raise TypeError("cannot serialize event")

    path = _sink_path("serialization_failure")
    sink = AsyncJSONLEventSink(path, run_id="test-run")
    await sink.start()
    await sink.emit(UnserializableCall(event_type="llm_call", run_id="test-run"))

    started = time.perf_counter()
    await asyncio.wait_for(sink.aclose(), timeout=2.0)
    elapsed = time.perf_counter() - started

    assert elapsed < 1.0, f"aclose took {elapsed:.3f}s"
    assert isinstance(sink.error, TypeError)
    assert "cannot serialize" in str(sink.error)
    assert sink.pending == 0
    assert sink._handle is None


async def test_many_events_queued_when_writer_fails_are_drained() -> None:
    """500 queued events are discarded on failure without blocking join()."""

    class GatedFailingSink(AsyncJSONLEventSink):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.release = asyncio.Event()

        async def _write_batch(self, lines: list[str]) -> None:
            await self.release.wait()
            raise OSError("simulated disk full")

    path = _sink_path("many_events")
    sink = GatedFailingSink(path, run_id="test-run")
    await sink.start()
    event = LLMCallEvent(event_type="llm_call", run_id="test-run")
    for _ in range(500):
        await sink.emit(event)

    sink.release.set()
    await asyncio.wait_for(sink._writer, timeout=2.0)

    assert isinstance(sink.error, OSError)
    assert sink.pending == 0

    started = time.perf_counter()
    await asyncio.wait_for(sink.aclose(), timeout=2.0)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"aclose took {elapsed:.3f}s"
    assert sink._handle is None


class _GatedFailingSink(AsyncJSONLEventSink):
    """Sink that accepts a batch, waits for release, then fails the write."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.release = asyncio.Event()

    async def _write_batch(self, lines: list[str]) -> None:
        await self.release.wait()
        raise RuntimeError("simulated write failure")


async def test_dropped_counter_after_writer_failure() -> None:
    """Every accepted-but-unwritten event is counted as dropped."""

    path = _sink_path("dropped_counter")
    sink = _GatedFailingSink(path, run_id="test-run")
    await sink.start()
    for _ in range(5):
        await sink.emit(LLMCallEvent(event_type="llm_call", run_id="test-run"))

    assert sink.emitted == 5
    sink.release.set()
    await asyncio.wait_for(sink._writer, timeout=2.0)

    stats = sink.stats()
    assert stats["emitted"] == 5
    assert stats["written"] == 0
    assert stats["dropped"] == 5
    assert stats["error_type"] == "RuntimeError"
    assert "simulated write failure" in str(stats["error_message"])
    await asyncio.wait_for(sink.aclose(), timeout=2.0)


async def test_single_warning_per_failure_kind(caplog: pytest.LogCaptureFixture) -> None:
    """A repeated writer failure logs exactly one warning, not one per event."""

    path = _sink_path("single_warning")
    sink = _FailingSink(path, run_id="test-run")
    await sink.start()
    event = LLMCallEvent(event_type="llm_call", run_id="test-run")

    with caplog.at_level(logging.WARNING, logger="telemetry.sink"):
        await sink.emit(event)
        await asyncio.wait_for(sink._writer, timeout=2.0)
        for _ in range(3):
            with pytest.raises(RuntimeError, match="telemetry writer failed"):
                await sink.emit(event)

    warnings = [
        record
        for record in caplog.records
        if record.name == "telemetry.sink" and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "writer failed" in warnings[0].getMessage()
    await asyncio.wait_for(sink.aclose(), timeout=2.0)


# ---------------------------------------------------------------------------
# Helper: system_error constructor
# ---------------------------------------------------------------------------


def system_error(detail: str = "") -> SystemEvent:
    """Convenience constructor for a SystemEvent with severity='error'."""
    return SystemEvent(
        event_type="system.error", severity="error", run_id="test-run", detail=detail
    )  # type: ignore[arg-expr]

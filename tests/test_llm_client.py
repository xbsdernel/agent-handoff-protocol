"""Tests for the unified streaming LLM client (Issue #12).

Everything runs against the in-process mock OpenAI app over an ASGI transport:
no network, GPU or real engine is required.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIStatusError

from engine.client import (
    LLMCallEvent,
    LLMResponseError,
    UnifiedLLMClient,
    build_response_format,
    infer_engine_name,
)
from engine.interfaces import LLMClient
from engine.mock_server import MockServerConfig, create_app
from telemetry.interfaces import Event, EventSink
from telemetry.sink import AsyncJSONLEventSink


class RecordingSink(EventSink):
    def __init__(self) -> None:
        self.events: list[Event] = []

    async def emit(self, event: Event) -> None:
        self.events.append(event)

    async def flush(self) -> None:
        return None


class FailingWriterSink(AsyncJSONLEventSink):
    """Sink whose background writer always fails (simulated disk failure)."""

    async def _write_batch(self, lines: list[str]) -> None:
        raise RuntimeError("simulated write failure")


def make_client(
    config: MockServerConfig | None = None,
    **kwargs: Any,
) -> UnifiedLLMClient:
    """Build a client wired to a fresh mock app through ASGI."""

    app = create_app(config or MockServerConfig(ttft_ms=0.0, inter_token_delay_ms=0.0))
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    kwargs.setdefault("api_key", "test")
    kwargs.setdefault("model", "mock-model")
    return UnifiedLLMClient(base_url="http://test/v1", http_client=http, **kwargs)


def make_fake_engine_client(
    create: Any,
    sink: EventSink | None = None,
) -> UnifiedLLMClient:
    """Build a client whose ``chat.completions.create`` is a local fake."""

    engine = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=lambda: None,
    )
    return UnifiedLLMClient(
        base_url="http://127.0.0.1:9/v1",
        model="fake-model",
        client=engine,  # type: ignore[arg-type] - only chat.completions is used
        event_sink=sink,
        run_id="run-cancel",
    )


class HangingEngine:
    """Fake engine whose completion blocks until the caller cancels it."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def create(self, **kwargs: Any) -> Any:
        self.started.set()
        await asyncio.sleep(30)
        raise AssertionError("hanging completion must be cancelled")


class FailingStream:
    """Async stream that raises after the client has begun reading."""

    def __aiter__(self) -> FailingStream:
        return self

    async def __anext__(self) -> Any:
        raise RuntimeError("stream exploded")


class MidStreamFailureEngine:
    """Fake engine that hands back a stream which fails mid-flight."""

    async def create(self, **kwargs: Any) -> Any:
        return FailingStream()


@pytest.fixture
async def client() -> AsyncIterator[UnifiedLLMClient]:
    instance = make_client()
    try:
        yield instance
    finally:
        await instance.aclose()


# ---------------------------------------------------------------------------
# Sending, streaming and usage
# ---------------------------------------------------------------------------


async def test_chat_streams_text_with_timing_and_usage(client: UnifiedLLMClient) -> None:
    result = await client.chat([{"role": "user", "content": "hello streaming world"}])

    assert result.text
    assert result.ttft_ms > 0.0
    assert result.total_latency_ms >= result.ttft_ms
    assert result.total_latency_ms > 0.0
    assert result.prompt_tokens > 0
    assert result.completion_tokens > 0
    assert result.total_tokens == result.prompt_tokens + result.completion_tokens
    assert result.tokens_per_second > 0.0
    assert result.finish_reason == "stop"
    assert result.model_name == "mock-model"
    assert result.engine_name == "unknown"


async def test_tokens_per_second_uses_the_decoding_window(client: UnifiedLLMClient) -> None:
    result = await client.chat([{"role": "user", "content": "measure my throughput"}])

    expected = result.completion_tokens / (result.generation_ms / 1000)
    assert result.tokens_per_second == pytest.approx(expected)
    assert result.generation_ms == pytest.approx(result.total_latency_ms - result.ttft_ms)


async def test_ttft_tracks_the_engine_delay() -> None:
    client = make_client(MockServerConfig(ttft_ms=60.0, inter_token_delay_ms=0.0))
    try:
        result = await client.chat([{"role": "user", "content": "wait first"}])
    finally:
        await client.aclose()

    # Windows timers can wake sleeps a few milliseconds early.
    assert result.ttft_ms >= 40.0
    assert result.total_latency_ms >= result.ttft_ms


async def test_usage_can_be_disabled_without_losing_text() -> None:
    client = make_client(include_usage=False)
    try:
        result = await client.chat([{"role": "user", "content": "no usage please"}])
    finally:
        await client.aclose()

    assert result.text
    assert result.prompt_tokens == 0
    assert result.completion_tokens == 0
    assert result.total_tokens == 0
    assert result.tokens_per_second == 0.0


async def test_default_headers_are_forwarded_to_the_engine() -> None:
    client = make_client(default_headers={"x-mock-mode": "echo"})
    try:
        result = await client.chat([{"role": "user", "content": "echo this sentence"}])
    finally:
        await client.aclose()

    assert result.text == "echo this sentence"


async def test_empty_messages_are_rejected(client: UnifiedLLMClient) -> None:
    with pytest.raises(ValueError):
        await client.chat([])


async def test_client_satisfies_the_llm_client_protocol(client: UnifiedLLMClient) -> None:
    assert isinstance(client, LLMClient)


# ---------------------------------------------------------------------------
# Engine identification and response formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:8001/v1", "vllm"),
        ("http://localhost:8002/v1", "sglang"),
        ("http://localhost:8003/v1", "llama-server"),
        ("http://localhost:8000/v1", "mock"),
        ("http://gpu-box:9000/v1", "unknown"),
        ("https://api.example.com/v1", "unknown"),
    ],
)
def test_engine_name_is_inferred_from_the_compose_ports(url: str, expected: str) -> None:
    assert infer_engine_name(url) == expected


def test_engine_name_can_be_overridden() -> None:
    client = UnifiedLLMClient(
        base_url="http://gpu-box:9000/v1",
        engine_name="vllm",
        client=object(),  # type: ignore[arg-type] - constructor only tags the name
    )
    assert client.engine_name == "vllm"


def test_build_response_format_supports_both_engine_dialects() -> None:
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    structured = build_response_format(schema)
    assert structured["type"] == "json_schema"
    assert structured["json_schema"]["schema"] == schema
    assert structured["json_schema"]["strict"] is False

    assert build_response_format(schema, "json_object") == {"type": "json_object"}
    with pytest.raises(ValueError):
        build_response_format(schema, "bogus")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------

STRUCTURED_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"enum": ["refund", "no_refund", "escalate"]},
        "amount": {"type": "number", "minimum": 0},
    },
    "required": ["decision", "amount"],
    "additionalProperties": False,
}


async def test_structured_output_is_parsed_and_validated(client: UnifiedLLMClient) -> None:
    result = await client.chat(
        [{"role": "user", "content": "decide the refund"}],
        schema=STRUCTURED_SCHEMA,
    )

    assert result.structured_data is not None
    assert result.structured_data == json.loads(result.text)
    assert result.structured_data["decision"] == "refund"
    assert result.structured_data["amount"] >= 0


async def test_json_object_mode_still_validates_client_side() -> None:
    client = make_client(
        MockServerConfig(
            ttft_ms=0.0,
            inter_token_delay_ms=0.0,
            json_response={"status": "ok"},
        ),
        schema_mode="json_object",
    )
    try:
        result = await client.chat(
            [{"role": "user", "content": "status please"}],
            schema={
                "type": "object",
                "properties": {"status": {"const": "ok"}},
                "required": ["status"],
            },
        )
    finally:
        await client.aclose()

    assert result.structured_data == {"status": "ok"}


async def test_malformed_structured_output_raises() -> None:
    client = make_client(MockServerConfig(corrupt_json=True), max_retries=0)
    try:
        with pytest.raises(LLMResponseError, match="not valid JSON"):
            await client.chat(
                [{"role": "user", "content": "give me json"}],
                schema=STRUCTURED_SCHEMA,
            )
    finally:
        await client.aclose()


async def test_schema_violations_raise() -> None:
    # The mock ignores `pattern`, so it returns "mock", which this schema rejects.
    schema = {
        "type": "object",
        "properties": {"code": {"type": "string", "pattern": "^Z"}},
        "required": ["code"],
    }
    client = make_client()
    try:
        with pytest.raises(LLMResponseError, match="violates the response schema"):
            await client.chat([{"role": "user", "content": "code"}], schema=schema)
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------


async def test_successful_call_emits_one_llm_call_event() -> None:
    sink = RecordingSink()
    client = make_client(event_sink=sink, run_id="run-42", workflow_id="wf-7")
    try:
        result = await client.chat([{"role": "user", "content": "emit an event"}])
    finally:
        await client.aclose()

    assert len(sink.events) == 1
    event = sink.events[0]
    assert isinstance(event, LLMCallEvent)
    assert event.event_type == "llm_call"
    assert event.run_id == "run-42"
    assert event.workflow_id == "wf-7"
    assert event.engine_name == "unknown"
    assert event.model_name == "mock-model"
    assert event.success is True
    assert event.error is None
    assert event.ttft_ms == pytest.approx(result.ttft_ms)
    assert event.latency_ms == pytest.approx(result.total_latency_ms)
    assert event.completion_tokens == result.completion_tokens
    assert event.finish_reason == "stop"


async def test_workflow_id_attribution_under_shared_client() -> None:
    """Per-run views of one client stamp distinct workflow ids and agent names."""

    sink = RecordingSink()
    client = make_client(event_sink=sink, run_id="run-shared")
    view_a = client.with_workflow("workflow-a", agent_name="agent-a")
    view_b = client.with_workflow("workflow-b", agent_name="agent-b")

    try:
        await asyncio.gather(
            view_a.chat([{"role": "user", "content": "one"}]),
            view_b.chat([{"role": "user", "content": "two"}]),
        )

        assert {event.workflow_id for event in sink.events} == {"workflow-a", "workflow-b"}
        assert {event.agent_name for event in sink.events} == {"agent-a", "agent-b"}
        assert all(isinstance(event, LLMCallEvent) for event in sink.events)

        # A per-call override wins over the instance default.
        await client.chat([{"role": "user", "content": "three"}], workflow_id="workflow-c")
        assert sink.events[-1].workflow_id == "workflow-c"

        # Closing a view must not close the shared HTTP client.
        await view_a.aclose()
        await view_b.aclose()
        result = await client.chat([{"role": "user", "content": "still alive"}])
        assert result.text
        assert sink.events[-1].workflow_id is None
    finally:
        await client.aclose()


async def test_client_survives_failed_sink_and_logs_once(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A failed sink never breaks ``chat`` and logs one warning, not per call."""

    sink = FailingWriterSink(tmp_path / "events.jsonl", run_id="run-1")
    client = make_client(event_sink=sink)
    try:
        with caplog.at_level(logging.WARNING, logger="telemetry.sink"):
            first = await client.chat([{"role": "user", "content": "one"}])
            assert first.text
            await asyncio.wait_for(sink._writer, timeout=2.0)

            # Subsequent calls hit the already-failed writer; they must still work.
            second = await client.chat([{"role": "user", "content": "two"}])
            assert second.text

        warnings = [
            record
            for record in caplog.records
            if record.name == "telemetry.sink" and record.levelno == logging.WARNING
        ]
        assert len(warnings) == 1
        assert "writer failed" in warnings[0].getMessage()
        assert sink.stats()["dropped"] >= 1
    finally:
        await asyncio.wait_for(sink.aclose(), timeout=2.0)
        await client.aclose()


async def test_failed_call_emits_an_error_event_and_reraises() -> None:
    sink = RecordingSink()
    client = make_client(MockServerConfig(error_status=500), event_sink=sink)
    try:
        with pytest.raises(APIStatusError):
            await client.chat([{"role": "user", "content": "fail"}])
    finally:
        await client.aclose()

    assert len(sink.events) == 1
    event = sink.events[0]
    assert isinstance(event, LLMCallEvent)
    assert event.success is False
    assert event.error is not None
    assert "500" in event.error or "APIStatusError" in event.error
    assert event.latency_ms > 0.0


async def test_telemetry_failures_never_break_inference() -> None:
    class BrokenSink(EventSink):
        async def emit(self, event: Event) -> None:
            raise RuntimeError("telemetry down")

        async def flush(self) -> None:
            return None

    client = make_client(event_sink=BrokenSink())
    try:
        result = await client.chat([{"role": "user", "content": "still works"}])
    finally:
        await client.aclose()

    assert result.text


# ---------------------------------------------------------------------------
# Cancellation, timeouts and failure classification (R-05)
# ---------------------------------------------------------------------------


async def test_timeout_cancellation_recorded_as_failure() -> None:
    """A workflow timeout must produce one ``success=False`` event (R-05)."""

    sink = RecordingSink()
    engine = HangingEngine()
    client = make_fake_engine_client(engine.create, sink)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            client.chat([{"role": "user", "content": "hang"}]),
            timeout=0.2,
        )

    assert len(sink.events) == 1
    event = sink.events[0]
    assert isinstance(event, LLMCallEvent)
    assert event.success is False
    assert event.error is not None
    assert "Cancelled" in event.error


async def test_task_cancel_recorded_as_failure_and_propagates() -> None:
    """``task.cancel()`` must emit a failure event and still propagate (R-05)."""

    sink = RecordingSink()
    engine = HangingEngine()
    client = make_fake_engine_client(engine.create, sink)

    task = asyncio.create_task(client.chat([{"role": "user", "content": "hang"}]))
    await asyncio.wait_for(engine.started.wait(), timeout=1.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(sink.events) == 1
    event = sink.events[0]
    assert isinstance(event, LLMCallEvent)
    assert event.success is False
    assert event.error is not None
    assert "Cancelled" in event.error


async def test_midstream_error_recorded_as_failure() -> None:
    """An error after streaming starts is a failure, not a success (R-05)."""

    sink = RecordingSink()
    client = make_fake_engine_client(MidStreamFailureEngine().create, sink)

    with pytest.raises(RuntimeError, match="stream exploded"):
        await client.chat([{"role": "user", "content": "explode"}])

    assert len(sink.events) == 1
    event = sink.events[0]
    assert event.success is False
    assert event.error is not None
    assert "stream exploded" in event.error
    assert event.ttft_ms == 0.0


async def test_emit_failure_does_not_mask_original_exception() -> None:
    """A telemetry failure inside ``finally`` must not replace the real error."""

    class BrokenSink(EventSink):
        async def emit(self, event: Event) -> None:
            raise RuntimeError("telemetry down")

        async def flush(self) -> None:
            return None

    client = make_fake_engine_client(MidStreamFailureEngine().create, BrokenSink())

    with pytest.raises(RuntimeError, match="stream exploded"):
        await client.chat([{"role": "user", "content": "explode"}])


async def test_emit_failure_does_not_mask_cancellation() -> None:
    """A telemetry failure while recording a cancellation still times out."""

    class BrokenSink(EventSink):
        async def emit(self, event: Event) -> None:
            raise RuntimeError("telemetry down")

        async def flush(self) -> None:
            return None

    engine = HangingEngine()
    client = make_fake_engine_client(engine.create, BrokenSink())

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            client.chat([{"role": "user", "content": "hang"}]),
            timeout=0.2,
        )


async def test_success_path_unchanged() -> None:
    """A normal completion still records exactly one successful event (R-05)."""

    sink = RecordingSink()
    client = make_client(event_sink=sink, run_id="run-ok")
    try:
        result = await client.chat([{"role": "user", "content": "hello success"}])
    finally:
        await client.aclose()

    assert result.text
    assert len(sink.events) == 1
    event = sink.events[0]
    assert isinstance(event, LLMCallEvent)
    assert event.success is True
    assert event.error is None


async def test_cancellation_during_successful_emit_propagates() -> None:
    """Cancelling a successful call while telemetry is emitted must propagate.

    The call already completed, so there is no original exception to protect.
    A ``CancelledError`` delivered while awaiting ``emit`` must reach the
    caller instead of being swallowed and reported as a normal result (R-05).
    """

    class BlockingSink(EventSink):
        def __init__(self) -> None:
            self.events: list[Event] = []
            self.entered = asyncio.Event()

        async def emit(self, event: Event) -> None:
            self.events.append(event)
            self.entered.set()
            await asyncio.sleep(30)

        async def flush(self) -> None:
            return None

    sink = BlockingSink()
    client = make_client(event_sink=sink, run_id="run-cancel-emit")
    try:
        task = asyncio.create_task(client.chat([{"role": "user", "content": "hello success"}]))
        await asyncio.wait_for(sink.entered.wait(), timeout=2.0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert len(sink.events) == 1
        event = sink.events[0]
        assert isinstance(event, LLMCallEvent)
        assert event.success is True
        assert event.error is None
    finally:
        await client.aclose()

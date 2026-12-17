"""Strongly-typed telemetry events shared by every harness layer.

The base :class:`~telemetry.interfaces.Event` envelope carries the identity and
ordering fields (``run_id``, ``event_id``, ``timestamp_ns``). This module adds
the concrete event families used by the router, the engine client, workflow
orchestrators and the run-directory writer.

Events are deliberately strict (``extra="forbid"``): a producer that adds an
unexpected field fails at construction time instead of silently writing an
unqueryable row. :func:`parse_event` re-validates a persisted JSON object back
into the narrowest matching model, which is how the test suite and downstream
scorers guarantee that ``events.jsonl`` stays schema-clean.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from telemetry.interfaces import Event

#: Event types accepted by :class:`WorkflowEvent`.
WORKFLOW_EVENT_TYPES: tuple[str, ...] = ("started", "completed", "failed")

#: Event types accepted by :class:`SystemEvent`.
SYSTEM_EVENT_TYPES: tuple[str, ...] = (
    "system.error",
    "system.retry",
    "system.escalation",
    "agent.error",
)

Severity = Literal["info", "warning", "error", "critical"]


class ProtocolEvent(Event):
    """Router and fault-injection lifecycle event.

    This is the shared replacement for the router-local ``RouterEvent``. Every
    field is optional because the same envelope is used for transport events,
    state-machine transitions and fault decisions.
    """

    event_type: str
    message_id: str | None = None
    acknowledged_message_id: str | None = None
    message_type: str | None = None
    from_agent: str | None = None
    to_agent: str | None = None
    hop_count: int | None = Field(default=None, ge=0)
    attempt: int | None = Field(default=None, ge=1)
    error_code: str | None = None
    state: str | None = None
    detail: str | None = None
    valid_schema: bool = True


class HandoffEvent(ProtocolEvent):
    """A protocol handoff was sent, received, retried or rejected."""

    event_type: str = "handoff"
    from_agent: str
    to_agent: str
    message_type: str
    hop_count: int = Field(default=0, ge=0)


class WorkflowEvent(Event):
    """High-level workflow lifecycle event."""

    event_type: Literal["started", "completed", "failed"]
    workflow_id: str
    detail: str = ""
    #: ``True`` for warm-up tasks, which analysis must exclude from summaries
    #: (R-08). Defaulted so events written before the field existed validate.
    warmup: bool = False


class LLMCallEvent(Event):
    """One completion request, with the metrics needed for latency analysis.

    ``success`` is ``False`` for ordinary exceptions *and* for cancellations
    (for example a workflow timeout), with the reason in ``error``. Calls that
    fail before the first token report ``ttft_ms=0.0`` because the field is
    non-nullable; aggregations must filter on ``success`` instead of treating
    ``0.0`` as a real measurement.
    """

    event_type: Literal["llm_call"] = "llm_call"
    #: Which agent issued the call (per-run attribution from R-06). Optional so
    #: events produced before the field existed still validate.
    agent_name: str | None = None
    engine_name: str = "unknown"
    model_name: str = "unknown"
    ttft_ms: float = Field(default=0.0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0)
    tokens_per_second: float = Field(default=0.0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    finish_reason: str | None = None
    success: bool = True
    error: str | None = None


class SystemEvent(ProtocolEvent):
    """Errors, retries and escalations raised outside a normal handoff."""

    event_type: str = "system.error"
    severity: Severity = "error"


class EngineMetricsEvent(Event):
    """One Prometheus scrape sample (R-09).

    Carries the logical gauge fields every engine is mapped onto (see
    ``telemetry/engine_scraper.py``'s per-engine metric map; verified names
    are R-10's job) plus ``values`` with every aggregated series keyed by
    logical name. There is deliberately **no** ``concurrency`` field: load
    level comes from the run config, not from a scrape (R-09 §6).
    """

    event_type: Literal["engine.metrics"] = "engine.metrics"
    engine_name: str = "unknown"
    num_requests_running: float | None = Field(default=None, ge=0)
    num_requests_waiting: float | None = Field(default=None, ge=0)
    kv_cache_usage: float | None = None
    prefix_cache_hit_rate: float | None = None
    values: dict[str, float] = Field(default_factory=dict)


class ScoreSummaryEvent(Event):
    """Aggregate outcome of scoring one run (R-14).

    Appended to the run's ``events.jsonl`` by ``bench.scorer.score_run``.
    """

    event_type: Literal["score.summary"] = "score.summary"
    n_scored: int = Field(default=0, ge=0)
    success_rate: float = Field(default=0.0, ge=0, le=1)
    counts: dict[str, int] = Field(default_factory=dict)


class GPUMetricsEvent(Event):
    """One NVML sample for one device (R-11).

    Memory is carried in both units, correctly labelled: raw NVML **bytes**
    (``memory_*_bytes``, the R-08 contract) and derived MiB
    (``memory_*_mib`` = bytes / 1048576, the R-11 AC). There is no
    ``concurrency`` field (R-11 §6).
    """

    event_type: Literal["gpu.metrics"] = "gpu.metrics"
    device_index: int = Field(default=0, ge=0)
    memory_used_bytes: int | None = Field(default=None, ge=0)
    memory_total_bytes: int | None = Field(default=None, ge=0)
    memory_used_mib: float | None = Field(default=None, ge=0)
    memory_total_mib: float | None = Field(default=None, ge=0)
    utilization_percent: float | None = Field(default=None, ge=0, le=100)
    temperature_c: float | None = None
    power_w: float | None = Field(default=None, ge=0)


def parse_event(data: Event | str | bytes | Mapping[str, Any]) -> Event:
    """Validate one persisted event into its narrowest matching model.

    ``event_type`` selects the model. Unknown families fall back to the
    permissive :class:`ProtocolEvent`, which still rejects unknown fields.
    """

    if isinstance(data, Event):
        return data
    if isinstance(data, bytes):
        data = data.decode("utf-8")
    if isinstance(data, str):
        payload = json.loads(data)
    elif isinstance(data, Mapping):
        payload = dict(data)
    else:
        raise TypeError(f"event must be JSON, a mapping or Event, got {type(data).__name__}")
    if not isinstance(payload, Mapping):
        raise ValueError(f"event must be a JSON object, got {type(payload).__name__}")

    event_type = str(payload.get("event_type", ""))
    if event_type == "llm_call":
        model: type[Event] = LLMCallEvent
    elif event_type in WORKFLOW_EVENT_TYPES:
        model = WorkflowEvent
    elif event_type.startswith("handoff.") or event_type == "handoff":
        model = HandoffEvent
    elif event_type in SYSTEM_EVENT_TYPES or event_type.startswith("system."):
        model = SystemEvent
    elif event_type == "engine.metrics":
        model = EngineMetricsEvent
    elif event_type == "gpu.metrics":
        model = GPUMetricsEvent
    elif event_type.startswith("score."):
        model = ScoreSummaryEvent
    else:
        model = ProtocolEvent
    return model.model_validate(payload)


def load_events(path: str | Path) -> list[Event]:
    """Read a JSONL event file and re-validate every row."""

    events: list[Event] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                events.append(parse_event(stripped))
            except ValueError as exc:
                raise ValueError(f"invalid telemetry event on line {line_number}: {exc}") from exc
    return events


__all__ = [
    "SYSTEM_EVENT_TYPES",
    "WORKFLOW_EVENT_TYPES",
    "EngineMetricsEvent",
    "GPUMetricsEvent",
    "HandoffEvent",
    "LLMCallEvent",
    "ProtocolEvent",
    "Severity",
    "ScoreSummaryEvent",
    "SystemEvent",
    "WorkflowEvent",
    "load_events",
    "parse_event",
]

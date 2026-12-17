"""Telemetry: strongly-typed events, sinks and run-folder bookkeeping.

Telemetry failure policy (R-07)
-------------------------------
Telemetry is **fail-open with accounting**. A broken sink must never break
inference, routing or a background collector, but data loss must be visible:

* Operational sink failures (a failed writer raising ``RuntimeError``, or an
  ``OSError``) are swallowed by :func:`telemetry.safe_emit`. The sink counts
  the lost events (``dropped``), exposes them through ``stats()`` and logs one
  rate-limited ``WARNING`` per failure kind.
* Programming errors (``ValidationError``, ``TypeError`` and other unexpected
  exceptions raised while building or emitting an event) are **not** hidden:
  they are logged at ``ERROR`` with a traceback, counted as ``invalid_events``
  and re-raised. Call sites on the hot path catch them after accounting so the
  run keeps going.
* Background collectors use the same helper and expose their own ``stats()``.

The composition layer (R-08) writes a ``telemetry_health.json`` summarising
these counters for each run.
"""

from telemetry.interfaces import Event, EventSink
from telemetry.models import (
    SYSTEM_EVENT_TYPES,
    WORKFLOW_EVENT_TYPES,
    EngineMetricsEvent,
    GPUMetricsEvent,
    HandoffEvent,
    LLMCallEvent,
    ProtocolEvent,
    ScoreSummaryEvent,
    SystemEvent,
    WorkflowEvent,
    load_events,
    parse_event,
)
from telemetry.run_context import (
    DEFAULT_RUNS_DIR,
    RunContext,
    collect_environment,
    default_run_id,
)
from telemetry.safe_emit import SINK_ERRORS, record_invalid_event, safe_emit
from telemetry.sink import AsyncJSONLEventSink

__all__ = [
    "DEFAULT_RUNS_DIR",
    "SINK_ERRORS",
    "SYSTEM_EVENT_TYPES",
    "WORKFLOW_EVENT_TYPES",
    "AsyncJSONLEventSink",
    "EngineMetricsEvent",
    "Event",
    "EventSink",
    "GPUMetricsEvent",
    "HandoffEvent",
    "LLMCallEvent",
    "ProtocolEvent",
    "RunContext",
    "ScoreSummaryEvent",
    "SystemEvent",
    "WorkflowEvent",
    "collect_environment",
    "default_run_id",
    "load_events",
    "parse_event",
    "record_invalid_event",
    "safe_emit",
]

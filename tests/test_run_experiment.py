"""End-to-end tests for the single-run composition layer (R-08).

All fakes are in-process (the existing prompt-driven role fakes from the
workflow test modules, multiplexed by system prompt); no GPU, Docker or
network is required.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import test_bug_fix_loop as bug_tests
import test_research_fork_join as research_tests
import test_support_chain as support_tests

from bench.run_config import RunConfig
from bench.run_experiment import run_experiment
from engine.models import LLMResult
from harness.workflows.bug_fix_loop import (
    BUG_TRIAGE_PROMPT,
    DEVELOPER_PROMPT,
    TESTER_PROMPT,
    load_bug_reports,
)
from harness.workflows.research_fork_join import (
    LEAD_RESEARCH_PROMPT,
    REVIEWER_RESEARCH_PROMPT,
    TOPIC_RESEARCH_PROMPT,
    load_research_topics,
)
from harness.workflows.support_chain import (
    BILLING_PROMPT,
    REPLY_PROMPT,
    TRIAGE_PROMPT,
)
from telemetry.models import (
    EngineMetricsEvent,
    GPUMetricsEvent,
    WorkflowEvent,
    parse_event,
)
from telemetry.run_context import RunContext

DATA = Path("data")


class _MultiplexLLM:
    """One ``LLMClient`` delegating to per-role fakes by system prompt."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self._routes = routes

    async def chat(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
    ) -> LLMResult:
        system = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        for prompt, fake in self._routes.items():
            if prompt in system:
                return await fake.chat(messages, schema=schema, temperature=temperature)
        raise AssertionError(f"no fake route for system prompt: {system[:120]!r}")

    async def aclose(self) -> None:
        return None


def _support_fake() -> _MultiplexLLM:
    return _MultiplexLLM(
        {
            TRIAGE_PROMPT: support_tests.ChainLLM("triage"),
            BILLING_PROMPT: support_tests.ChainLLM("billing"),
            REPLY_PROMPT: support_tests.ChainLLM("reply"),
        }
    )


def _research_fake() -> _MultiplexLLM:
    tasks = {t.task_id: t for t in load_research_topics(DATA / "research_topics.jsonl")}
    return _MultiplexLLM(
        {
            LEAD_RESEARCH_PROMPT: research_tests.ResearchLLM("lead", tasks=tasks),
            TOPIC_RESEARCH_PROMPT: research_tests.ResearchLLM("topic", tasks=tasks),
            REVIEWER_RESEARCH_PROMPT: research_tests.ResearchLLM("reviewer", tasks=tasks),
        }
    )


def _bug_fake() -> _MultiplexLLM:
    reports = {r.task_id: r for r in load_bug_reports(DATA / "bug_reports.jsonl")}
    return _MultiplexLLM(
        {
            BUG_TRIAGE_PROMPT: bug_tests.BugLLM("triage", reports=reports),
            DEVELOPER_PROMPT: bug_tests.BugLLM("developer", reports=reports),
            TESTER_PROMPT: bug_tests.BugLLM("tester", reports=reports),
        }
    )


def _config(tmp_path: Path, workflow: str, **overrides: Any) -> RunConfig:
    dataset = {
        "support_chain": DATA / "support_tickets.jsonl",
        "research_fork_join": DATA / "research_topics.jsonl",
        "bug_fix_loop": DATA / "bug_reports.jsonl",
    }[workflow]
    values: dict[str, Any] = {
        "workflow": workflow,
        "dataset_path": dataset,
        "output_dir": tmp_path,
        "n_tasks": 3,
        "concurrency": 3,
        "per_workflow_timeout_s": 30.0,
    }
    values.update(overrides)
    return RunConfig.model_validate(values)


def _read_results(ctx: RunContext) -> list[dict[str, Any]]:
    return [json.loads(line) for line in ctx.results_path.read_text().splitlines() if line.strip()]


def _read_events(ctx: RunContext) -> list[Any]:
    text = ctx.events_path.read_text()
    return [parse_event(line) for line in text.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Metric sinks (RunContext, R-08)
# ---------------------------------------------------------------------------


async def test_metric_sinks_round_trip(tmp_path: Path) -> None:
    ctx = RunContext.create(run_id="metric-sinks", root=tmp_path)

    engine_sink = ctx.engine_metrics_sink()
    gpu_sink = ctx.gpu_metrics_sink()
    await engine_sink.emit(
        EngineMetricsEvent(
            run_id=ctx.run_id,
            engine_name="vllm",
            num_requests_running=2.0,
            values={"vllm:num_requests_running": 2.0},
        )
    )
    await gpu_sink.emit(
        GPUMetricsEvent(
            run_id=ctx.run_id,
            device_index=1,
            memory_used_bytes=8 * 1024**3,
            memory_total_bytes=24 * 1024**3,
            memory_used_mib=8192.0,
            memory_total_mib=24576.0,
            utilization_percent=42.0,
        )
    )
    await engine_sink.aclose()
    await gpu_sink.aclose()

    engine_events = [
        parse_event(line)
        for line in ctx.engine_metrics_path.read_text().splitlines()
        if line.strip()
    ]
    gpu_events = [
        parse_event(line) for line in ctx.gpu_metrics_path.read_text().splitlines() if line.strip()
    ]
    assert isinstance(engine_events[0], EngineMetricsEvent)
    assert engine_events[0].values == {"vllm:num_requests_running": 2.0}
    assert engine_events[0].num_requests_running == 2.0
    assert engine_events[0].engine_name == "vllm"
    assert isinstance(gpu_events[0], GPUMetricsEvent)
    assert gpu_events[0].device_index == 1
    assert gpu_events[0].memory_used_bytes == 8 * 1024**3
    assert gpu_events[0].memory_used_mib == 8192.0

    # metric_sink(kind) resolves to the same files; unknown kinds raise.
    assert ctx.metric_sink("engine").path == ctx.engine_metrics_path
    assert ctx.metric_sink("gpu").path == ctx.gpu_metrics_path
    with pytest.raises(ValueError, match="unknown metric sink"):
        ctx.metric_sink("bogus")


# ---------------------------------------------------------------------------
# End-to-end per workflow (closed loop, concurrency 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("workflow", "factory"),
    [
        ("support_chain", _support_fake),
        ("research_fork_join", _research_fake),
        ("bug_fix_loop", _bug_fake),
    ],
)
async def test_run_experiment_end_to_end(tmp_path: Path, workflow: str, factory: Any) -> None:
    before = asyncio.all_tasks()
    ctx = await run_experiment(
        _config(tmp_path, workflow),
        llm_factory=lambda sink, run_id: factory(),
    )

    results = _read_results(ctx)
    assert len(results) == 3
    assert {r["status"] for r in results} == {"completed"}
    assert {r["workflow"] for r in results} == {workflow}
    assert all(r["matches_ground_truth"] is not None for r in results)
    assert all(r["final_result"] is not None for r in results)

    events = [e for e in _read_events(ctx) if isinstance(e, WorkflowEvent)]
    started = {e.workflow_id for e in events if e.event_type == "started"}
    completed = {e.workflow_id for e in events if e.event_type == "completed"}
    assert started == completed == {r["task_id"] for r in results}

    summary = json.loads(ctx.summary_path.read_text())
    assert summary["total"] == 3
    assert summary["completed"] == 3

    health = json.loads(ctx.telemetry_health_path.read_text())
    assert health["events"]["dropped"] == 0
    assert health["has_dropped_events"] is False

    await asyncio.sleep(0)
    assert asyncio.all_tasks() == before


async def test_run_experiment_open_loop_smoke(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        "support_chain",
        mode="open_loop",
        arrival_rate=1000.0,
        concurrency=1,
        n_tasks=2,
    )
    ctx = await run_experiment(config, llm_factory=lambda s, rid: _support_fake())
    results = _read_results(ctx)
    assert len(results) == 2
    assert {r["status"] for r in results} == {"completed"}


async def test_run_experiment_warmup_marker(tmp_path: Path) -> None:
    config = _config(tmp_path, "support_chain", warmup_tasks=1, n_tasks=2)
    ctx = await run_experiment(config, llm_factory=lambda s, rid: _support_fake())

    results = _read_results(ctx)
    assert len(results) == 3
    assert [r["warmup"] for r in results].count(True) == 1

    events = [e for e in _read_events(ctx) if isinstance(e, WorkflowEvent)]
    warmup_events = [e for e in events if e.warmup]
    assert warmup_events
    assert all(e.event_type in {"started", "completed"} for e in warmup_events)


# ---------------------------------------------------------------------------
# Timeout / failure isolation
# ---------------------------------------------------------------------------


class _SlowLLM:
    async def chat(self, messages: Any, schema: Any = None, temperature: float = 0.0) -> LLMResult:
        await asyncio.sleep(5)
        return LLMResult(text="{}")

    async def aclose(self) -> None:
        return None


async def test_run_experiment_timeout_isolation(tmp_path: Path) -> None:
    config = _config(
        tmp_path, "support_chain", n_tasks=2, concurrency=2, per_workflow_timeout_s=0.2
    )
    ctx = await run_experiment(config, llm_factory=lambda s, rid: _SlowLLM())

    results = _read_results(ctx)
    assert len(results) == 2
    assert {r["status"] for r in results} == {"timeout"}
    events = [e for e in _read_events(ctx) if isinstance(e, WorkflowEvent)]
    assert {e.event_type for e in events} == {"started", "failed"}


class _SelectiveFailureLLM(_MultiplexLLM):
    """Support fake that raises only for SUP-002."""

    async def chat(self, messages: Any, schema: Any = None, temperature: float = 0.0) -> LLMResult:
        if "SUP-002" in str(messages):
            raise RuntimeError("boom for SUP-002")
        return await super().chat(messages, schema=schema, temperature=temperature)


async def test_run_experiment_failure_isolation(tmp_path: Path) -> None:
    fake = _SelectiveFailureLLM(_support_fake()._routes)  # noqa: SLF001
    ctx = await run_experiment(_config(tmp_path, "support_chain"), llm_factory=lambda s, rid: fake)

    results = {r["task_id"]: r for r in _read_results(ctx)}
    assert results["SUP-002"]["status"] == "failed"
    assert "boom" in str(results["SUP-002"]["error"])
    assert results["SUP-001"]["status"] == "completed"
    assert results["SUP-003"]["status"] == "completed"

    summary = json.loads(ctx.summary_path.read_text())
    assert summary["failed"] == 1
    assert summary["completed"] == 2


# ---------------------------------------------------------------------------
# Teardown: factory exception and external cancellation
# ---------------------------------------------------------------------------


async def test_run_experiment_teardown_on_factory_exception(tmp_path: Path) -> None:
    def boom_factory(sink: Any, run_id: str) -> Any:
        raise RuntimeError("factory boom")

    before = asyncio.all_tasks()
    with pytest.raises(RuntimeError, match="factory boom"):
        await run_experiment(
            _config(tmp_path, "support_chain"), llm_factory=boom_factory, run_id="teardown-test"
        )

    run_dir = tmp_path / "teardown-test"
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "telemetry_health.json").exists()
    await asyncio.sleep(0)
    assert asyncio.all_tasks() == before


async def test_run_experiment_teardown_on_cancellation(tmp_path: Path) -> None:
    config = _config(tmp_path, "support_chain", n_tasks=2, per_workflow_timeout_s=30.0)
    before = asyncio.all_tasks()
    task = asyncio.create_task(
        run_experiment(config, llm_factory=lambda s, rid: _SlowLLM(), run_id="cancel-test")
    )
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.sleep(0.1)
    leaked = asyncio.all_tasks() - before
    assert leaked == set()
    assert (tmp_path / "cancel-test" / "telemetry_health.json").exists()

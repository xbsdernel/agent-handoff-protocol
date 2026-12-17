"""Single-run composition layer (R-08).

``run_experiment`` connects the pieces that previously only existed in
isolation: it creates the :class:`~telemetry.run_context.RunContext`, starts
the events sink plus the optional engine/GPU collectors, drives one workflow
over a dataset through :mod:`bench.workload_driver`, and always tears
everything down — even on exception or cancellation.

Per task it emits ``WorkflowEvent`` started/completed/failed records and
appends one ``results.jsonl`` line
``{task_id, workflow, status, warmup, started_ns, finished_ns, final_result,
error, matches_ground_truth}`` with ``status`` in
``completed|failed|timeout``. At the end of the run it writes
``telemetry_health.json`` (R-07 sink/collector counters) and ``summary.json``
(status counts). Scoring stays in :mod:`bench.scorer` (R-14); this module
records raw ``final_result`` only.

The per-workflow timeout is enforced here, around each workflow call, rather
than relying on the workload driver's hard-coded guard (driver hardening is
R-17, which R-08 does not depend on — see the decision recorded on #43).
Task ids passed to the driver are contiguous positions, so the driver's
id-indexing defect is not triggered.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bench.run_config import RunConfig
from bench.workload_driver import run_closed_loop, run_open_loop
from engine.client import UnifiedLLMClient
from engine.interfaces import LLMClient
from harness.workflows.bug_fix_loop import BugFixLoop, load_bug_reports
from harness.workflows.research_fork_join import ResearchForkJoin, load_research_topics
from harness.workflows.support_chain import SupportChain, load_support_tickets
from telemetry.engine_scraper import EngineScraper
from telemetry.gpu_sampler import GPUSampler
from telemetry.interfaces import EventSink
from telemetry.models import WorkflowEvent
from telemetry.run_context import DEFAULT_RUNS_DIR, RunContext
from telemetry.safe_emit import safe_emit

logger = logging.getLogger(__name__)

#: Builds the ``LLMClient`` for one run from the run's events sink and id.
LLMFactory = Callable[[EventSink, str], LLMClient]

_WORKFLOW_NAMES = ("support_chain", "research_fork_join", "bug_fix_loop")


def _load_tasks(
    config: RunConfig,
) -> tuple[list[Any], Callable[[Any, Any], Any], Callable[[Any], str]]:
    """Return ``(tasks, run_one, task_id_of)`` for the configured workflow."""

    if config.workflow == "support_chain":
        return (
            load_support_tickets(config.dataset_path),
            (lambda o, t: o.run_ticket(t)),
            (lambda t: t.task_id),
        )
    if config.workflow == "research_fork_join":
        return (
            load_research_topics(config.dataset_path),
            (lambda o, t: o.run_task(t)),
            (lambda t: t.task_id),
        )
    return (
        load_bug_reports(config.dataset_path),
        (lambda o, t: o.run_report(t)),
        (lambda t: t.task_id),
    )


def _make_orchestrator(config: RunConfig, llm: LLMClient) -> Any:
    kwargs: dict[str, Any] = {"timeout_s": config.per_workflow_timeout_s}
    if config.workflow == "support_chain":
        return SupportChain.from_shared_llm(llm, **kwargs)
    if config.workflow == "research_fork_join":
        return ResearchForkJoin.from_shared_llm(llm, **kwargs)
    return BugFixLoop.from_shared_llm(llm, **kwargs)


def _default_factory(config: RunConfig) -> LLMFactory:
    def factory(sink: EventSink, run_id: str) -> LLMClient:
        return UnifiedLLMClient(
            base_url=config.base_url,
            model=config.model,
            event_sink=sink,
            run_id=run_id,
        )

    return factory


def _metrics_url(config: RunConfig) -> str:
    if config.engine_metrics_url:
        return config.engine_metrics_url
    base = config.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return f"{base}/metrics"


async def run_experiment(
    config: RunConfig,
    *,
    llm_factory: LLMFactory | None = None,
    run_id: str | None = None,
) -> RunContext:
    """Run one configured experiment and return its :class:`RunContext`.

    ``llm_factory(sink, run_id)`` builds the run's LLM client (tests inject
    fakes or an in-process mock-server client). When omitted, a
    :class:`UnifiedLLMClient` for ``config.base_url``/``config.model`` is
    created and closed by this function; a factory-supplied client stays the
    caller's responsibility.
    """

    all_tasks, run_one, task_id_of = _load_tasks(config)
    measured = config.effective_task_count(len(all_tasks))
    warmup_count = min(config.warmup_tasks, len(all_tasks))
    selected = all_tasks[:warmup_count] + all_tasks[warmup_count : warmup_count + measured]
    if not selected:
        raise ValueError(f"no tasks selected from dataset {config.dataset_path}")

    root = config.output_dir if config.output_dir is not None else DEFAULT_RUNS_DIR
    ctx = RunContext.create(
        run_id=run_id,
        root=root,
        config=config.model_dump(mode="json"),
    )

    owns_llm = llm_factory is None
    factory = llm_factory if llm_factory is not None else _default_factory(config)

    events_sink = ctx.event_sink()
    engine_sink = ctx.engine_metrics_sink()
    gpu_sink = ctx.gpu_metrics_sink()
    scraper: EngineScraper | None = None
    sampler: GPUSampler | None = None
    llm: LLMClient | None = None
    orchestrator: Any = None

    records: list[dict[str, Any]] = []
    records_lock = asyncio.Lock()
    results_handle = ctx.results_path.open("a", encoding="utf-8", newline="\n")
    baseline_tasks = asyncio.all_tasks()

    async def _append_record(record: dict[str, Any]) -> None:
        async with records_lock:
            records.append(record)
            results_handle.write(json.dumps(record, sort_keys=True) + "\n")

    def _task_for(index: int) -> Any:
        return selected[index]

    async def _workflow_fn(index: int) -> dict[str, Any]:
        task = _task_for(index)
        task_id = str(task_id_of(task))
        warmup = index < warmup_count
        started_ns = time.time_ns()
        await safe_emit(
            events_sink,
            WorkflowEvent(
                event_type="started",
                run_id=ctx.run_id,
                workflow_id=task_id,
                warmup=warmup,
            ),
        )
        status = "completed"
        final_result: Any = None
        error: str | None = None
        matches: bool | None = None
        try:
            result = await asyncio.wait_for(
                run_one(orchestrator, task), timeout=config.per_workflow_timeout_s
            )
            final_result = result.done.final_result
            matches = bool(result.matches_ground_truth)
        except TimeoutError:
            status = "timeout"
            error = f"timed out after {config.per_workflow_timeout_s}s"
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - one task must not kill the batch
            status = "failed"
            error = str(exc)

        record: dict[str, Any] = {
            "task_id": task_id,
            "workflow": config.workflow,
            "status": status,
            "warmup": warmup,
            "started_ns": started_ns,
            "finished_ns": time.time_ns(),
            "final_result": final_result,
            "error": error,
            "matches_ground_truth": matches,
        }
        await _append_record(record)
        await safe_emit(
            events_sink,
            WorkflowEvent(
                event_type="completed" if status == "completed" else "failed",
                run_id=ctx.run_id,
                workflow_id=task_id,
                detail=status if status != "completed" else "",
                warmup=warmup,
            ),
        )
        return record

    try:
        llm = factory(events_sink, ctx.run_id)
        orchestrator = _make_orchestrator(config, llm)

        if config.scrape_engine_metrics:
            scraper = EngineScraper(engine_sink, _metrics_url(config), concurrency=ctx.run_id)
            await scraper.start()
        if config.sample_gpu:
            sampler = GPUSampler(gpu_sink)
            await sampler.start()

        indices = list(range(len(selected)))

        async def _drive() -> None:
            if config.mode == "closed_loop":
                await run_closed_loop(_workflow_fn, indices, concurrency=config.concurrency)
            else:
                assert config.arrival_rate is not None  # validated by RunConfig
                await run_open_loop(
                    _workflow_fn,
                    indices,
                    arrival_rate_lambda=config.arrival_rate,
                    seed=config.seed,
                )

        driver_task = asyncio.create_task(_drive())
        try:
            await driver_task
        except asyncio.CancelledError:
            # The closed-loop driver spawns fire-and-forget worker tasks
            # (hardened in R-17); cancel everything this run spawned so
            # teardown leaves no leaked tasks behind (R-08 AC).
            driver_task.cancel()
            current = asyncio.current_task()
            spawned = [
                task
                for task in asyncio.all_tasks()
                if task not in baseline_tasks and task is not current
            ]
            for task in spawned:
                task.cancel()
            await asyncio.gather(driver_task, *spawned, return_exceptions=True)
            raise
    finally:
        try:
            results_handle.flush()
            results_handle.close()
        except Exception:  # noqa: BLE001 - file already broken; teardown continues
            logger.debug("closing results.jsonl failed", exc_info=True)
        if sampler is not None:
            await sampler.stop()
        if scraper is not None:
            await scraper.stop()
        _write_summary(ctx, records)
        _write_health(ctx, events_sink, engine_sink, gpu_sink, scraper, sampler)
        for sink in (events_sink, engine_sink, gpu_sink):
            try:
                await sink.aclose()
            except Exception:  # noqa: BLE001 - teardown must continue for every sink
                logger.warning("closing telemetry sink failed", exc_info=True)
        if owns_llm and llm is not None:
            try:
                await llm.aclose()
            except Exception:  # noqa: BLE001 - best-effort client cleanup
                logger.debug("closing default LLM client failed", exc_info=True)

    return ctx


def _write_summary(ctx: RunContext, records: list[dict[str, Any]]) -> None:
    counts = {"completed": 0, "failed": 0, "timeout": 0}
    warmup = 0
    for record in records:
        status = str(record.get("status", "failed"))
        counts[status] = counts.get(status, 0) + 1
        if record.get("warmup"):
            warmup += 1
    summary = {
        "workflow": ctx.config.get("workflow"),
        "run_id": ctx.run_id,
        "total": len(records),
        "warmup": warmup,
        **counts,
    }
    Path(ctx.summary_path).write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _write_health(
    ctx: RunContext,
    events_sink: Any,
    engine_sink: Any,
    gpu_sink: Any,
    scraper: EngineScraper | None,
    sampler: GPUSampler | None,
) -> None:
    def sink_stats(sink: Any) -> dict[str, Any]:
        stats = getattr(sink, "stats", None)
        return dict(stats()) if callable(stats) else {}

    events = sink_stats(events_sink)
    engine = sink_stats(engine_sink)
    gpu = sink_stats(gpu_sink)
    health = {
        "run_id": ctx.run_id,
        "events": events,
        "engine_metrics": engine,
        "gpu_metrics": gpu,
        "scraper": scraper.stats() if scraper is not None else None,
        "sampler": sampler.stats() if sampler is not None else None,
        "has_dropped_events": any(
            int(s.get("dropped", 0) or 0) > 0 or int(s.get("invalid_events", 0) or 0) > 0
            for s in (events, engine, gpu)
        ),
    }
    Path(ctx.telemetry_health_path).write_text(
        json.dumps(health, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


__all__ = ["LLMFactory", "run_experiment"]

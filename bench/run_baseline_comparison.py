"""AHP vs No-AHP baseline comparison runner (R-22).

Runs the same support tickets through both pipelines (AHP ``SupportChain``
and the free-text ``NaiveSupportChain``) with the same seed/concurrency and
LLM factory settings, writes two comparable run directories, scores both
with the R-14 scorer, and emits ``comparison.json`` + ``comparison.md`` with
per-arm metrics and AHP-minus-baseline deltas.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bench.scorer import score_run
from engine.client import UnifiedLLMClient
from engine.interfaces import LLMClient
from harness.baseline.naive_agents import (
    NaiveSupportChain,
    fact_omission_rate,
)
from harness.workflows.support_chain import SupportChain, SupportTicket, load_support_tickets
from telemetry.interfaces import EventSink
from telemetry.models import WorkflowEvent
from telemetry.run_context import RunContext
from telemetry.safe_emit import safe_emit

LLMFactory = Callable[[EventSink, str], LLMClient]


def _ahp_handoff_texts(result: Any) -> list[str]:
    texts = []
    for message in result.agent_handoffs:
        texts.append(message.summary + " " + json.dumps(message.facts, sort_keys=True))
    return texts


def _ahp_valid_rate(result: Any) -> float:
    handoffs = list(result.agent_handoffs)
    if not handoffs:
        return 0.0
    valid = sum(
        1 for m in handoffs if m.goal and m.summary and isinstance(m.facts, dict) and m.facts
    )
    return valid / len(handoffs)


def _empty_metrics() -> dict[str, Any]:
    return {
        "valid_handoff_rate": 0.0,
        "task_completion_rate": 0.0,
        "decision_accuracy": 0.0,
        "unparseable_output_count": 0,
        "fact_omission_rate": 1.0,
    }


async def _run_ahp_arm(
    tickets: list[SupportTicket],
    *,
    llm_factory: LLMFactory,
    output_dir: Path,
    concurrency: int,
) -> tuple[Path, list[dict[str, Any]], dict[str, list[str]]]:
    ctx = RunContext.create(
        run_id="ahp",
        root=output_dir,
        config={"workflow": "support_chain", "protocol": "ahp", "concurrency": concurrency},
    )
    sink = ctx.event_sink()
    llm = llm_factory(sink, ctx.run_id)
    chain = SupportChain.from_shared_llm(llm, timeout_s=60.0)
    semaphore = asyncio.Semaphore(concurrency)
    records: list[dict[str, Any]] = []
    omission_texts: dict[str, list[str]] = {}

    async def one(ticket: SupportTicket) -> None:
        async with semaphore:
            started = time.time_ns()
            await safe_emit(
                sink,
                WorkflowEvent(event_type="started", run_id=ctx.run_id, workflow_id=ticket.task_id),
            )
            status, final_result, error, matches = "completed", None, None, None
            try:
                result = await chain.run_ticket(ticket)
                final_result = result.done.final_result
                matches = bool(result.matches_ground_truth)
                omission_texts[ticket.task_id] = _ahp_handoff_texts(result)
                valid_rate = _ahp_valid_rate(result)
            except Exception as exc:  # noqa: BLE001 - recorded per task
                status, error = "failed", str(exc)
                omission_texts[ticket.task_id] = []
                valid_rate = 0.0
            await safe_emit(
                sink,
                WorkflowEvent(
                    event_type="completed" if status == "completed" else "failed",
                    run_id=ctx.run_id,
                    workflow_id=ticket.task_id,
                    detail="" if status == "completed" else (error or ""),
                ),
            )
            records.append(
                {
                    "task_id": ticket.task_id,
                    "workflow": "support_chain",
                    "protocol": "ahp",
                    "status": status,
                    "warmup": False,
                    "started_ns": started,
                    "finished_ns": time.time_ns(),
                    "final_result": final_result,
                    "error": error,
                    "matches_ground_truth": matches,
                    "_valid_rate": valid_rate,
                }
            )

    try:
        await asyncio.gather(*(one(t) for t in tickets))
    finally:
        await sink.aclose()
    records.sort(key=lambda r: r["task_id"])
    return ctx.path, records, omission_texts


async def _run_baseline_arm(
    tickets: list[SupportTicket],
    *,
    llm_factory: LLMFactory,
    output_dir: Path,
    concurrency: int,
    lenient_extractor: bool,
) -> tuple[Path, list[dict[str, Any]], dict[str, list[str]]]:
    ctx = RunContext.create(
        run_id="baseline",
        root=output_dir,
        config={
            "workflow": "support_chain",
            "protocol": "baseline",
            "concurrency": concurrency,
            "lenient_extractor": lenient_extractor,
        },
    )
    sink = ctx.event_sink()
    llm = llm_factory(sink, ctx.run_id)
    chain = NaiveSupportChain(
        llm, event_sink=sink, run_id=ctx.run_id, lenient_extractor=lenient_extractor
    )
    semaphore = asyncio.Semaphore(concurrency)
    records: list[dict[str, Any]] = []
    omission_texts: dict[str, list[str]] = {}

    async def one(ticket: SupportTicket) -> None:
        async with semaphore:
            started = time.time_ns()
            result = await chain.run_ticket(ticket)
            downstream = [h for h in result.handoffs if h.from_agent != "customer"]
            omission_texts[ticket.task_id] = [h.text for h in downstream]
            records.append(
                {
                    "task_id": ticket.task_id,
                    "workflow": "support_chain",
                    "protocol": "baseline",
                    "status": result.status,
                    "warmup": False,
                    "started_ns": started,
                    "finished_ns": time.time_ns(),
                    "final_result": result.final_result,
                    "error": result.error,
                    "matches_ground_truth": result.matches_ground_truth,
                    "_valid_handoffs": sum(1 for h in downstream if h.valid_schema),
                    "_handoff_count": len(downstream),
                    "_parseable": bool(result.extraction and result.extraction.parseable),
                }
            )

    try:
        await asyncio.gather(*(one(t) for t in tickets))
    finally:
        await sink.aclose()
    records.sort(key=lambda r: r["task_id"])
    return ctx.path, records, omission_texts


def _metrics(
    tickets: list[SupportTicket],
    records: list[dict[str, Any]],
    omission_texts: dict[str, list[str]],
    *,
    arm: str,
) -> dict[str, Any]:
    if not tickets:
        return _empty_metrics()
    by_id = {t.task_id: t for t in tickets}
    completed = sum(1 for r in records if r["status"] == "completed")
    correct = 0
    unparseable = 0
    omission_total = 0.0
    for record in records:
        ticket = by_id[record["task_id"]]
        final = record.get("final_result") or {}
        decision = final.get("decision") if isinstance(final, dict) else None
        if decision is None:
            unparseable += 1
        elif decision == ticket.expected_decision:
            correct += 1
        omission_total += fact_omission_rate(omission_texts.get(record["task_id"], []), ticket)
    if arm == "ahp":
        valid_rate = (
            sum(float(r.get("_valid_rate", 0.0)) for r in records) / len(records)
            if records
            else 0.0
        )
    else:
        total_handoffs = sum(int(r.get("_handoff_count", 0)) for r in records)
        valid_handoffs = sum(int(r.get("_valid_handoffs", 0)) for r in records)
        valid_rate = valid_handoffs / total_handoffs if total_handoffs else 0.0
    return {
        "valid_handoff_rate": valid_rate,
        "task_completion_rate": completed / len(records) if records else 0.0,
        "decision_accuracy": correct / len(records) if records else 0.0,
        "unparseable_output_count": unparseable,
        "fact_omission_rate": omission_total / len(records) if records else 1.0,
    }


def _deltas(ahp: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    deltas: dict[str, Any] = {}
    for key in ahp:
        a, b = float(ahp[key]), float(baseline[key])
        deltas[key] = {
            "absolute": a - b,
            "relative": ((a - b) / b) if b != 0 else None,
        }
    return deltas


def _write_records(run_dir: Path, records: list[dict[str, Any]]) -> None:
    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in clean), encoding="utf-8"
    )


async def run_comparison(
    *,
    llm_factory: LLMFactory,
    dataset_path: str | Path = "data/support_tickets.jsonl",
    output_dir: str | Path,
    concurrency: int = 5,
    lenient_extractor: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run both arms over the same tickets and return the comparison dict."""

    tickets = load_support_tickets(dataset_path)
    if limit is not None:
        tickets = tickets[:limit]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ahp_dir, ahp_records, ahp_texts = await _run_ahp_arm(
        tickets, llm_factory=llm_factory, output_dir=out, concurrency=concurrency
    )
    base_dir, base_records, base_texts = await _run_baseline_arm(
        tickets,
        llm_factory=llm_factory,
        output_dir=out,
        concurrency=concurrency,
        lenient_extractor=lenient_extractor,
    )
    _write_records(ahp_dir, ahp_records)
    _write_records(base_dir, base_records)

    # Both run directories must validate through R-14 scoring.
    score_run(ahp_dir, dataset_path, workflow="support_chain")
    score_run(base_dir, dataset_path, workflow="support_chain")

    ahp_metrics = _metrics(tickets, ahp_records, ahp_texts, arm="ahp")
    base_metrics = _metrics(tickets, base_records, base_texts, arm="baseline")
    comparison: dict[str, Any] = {
        "ahp": ahp_metrics,
        "baseline": base_metrics,
        "deltas": _deltas(ahp_metrics, base_metrics),
        "n_tickets": len(tickets),
        "concurrency": concurrency,
        "lenient_extractor": lenient_extractor,
    }
    (out / "comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out / "comparison.md").write_text(_render_markdown(comparison), encoding="utf-8")
    return comparison


def _render_markdown(comparison: dict[str, Any]) -> str:
    lines = [
        "# AHP vs No-AHP baseline comparison",
        "",
        "| Metric | AHP | Baseline | Δ absolute | Δ relative |",
        "|---|---|---|---|---|",
    ]
    for key in (
        "valid_handoff_rate",
        "task_completion_rate",
        "decision_accuracy",
        "unparseable_output_count",
        "fact_omission_rate",
    ):
        delta = comparison["deltas"][key]
        rel = "n/a" if delta["relative"] is None else f"{delta['relative']:+.2%}"
        lines.append(
            f"| {key} | {comparison['ahp'][key]} | {comparison['baseline'][key]} "
            f"| {delta['absolute']:+g} | {rel} |"
        )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench.run_baseline_comparison")
    parser.add_argument("--dataset", default="data/support_tickets.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--engine-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="mock-model")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--lenient-extractor", action="store_true")
    parser.add_argument("--seed", type=int, default=1)
    return parser


async def _amain(args: argparse.Namespace) -> int:
    import httpx

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(args.engine_url.rstrip("/") + "/models")
        if response.status_code >= 500:
            raise RuntimeError("engine unavailable")
    except Exception as exc:  # noqa: BLE001 - fatal infrastructure error
        print(f"engine unreachable at {args.engine_url}: {exc}", file=sys.stderr)
        return 3

    def factory(sink: EventSink, run_id: str) -> LLMClient:
        return UnifiedLLMClient(
            base_url=args.engine_url,
            model=args.model,
            event_sink=sink,
            run_id=run_id,
        )

    try:
        comparison = await run_comparison(
            llm_factory=factory,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            concurrency=args.concurrency,
            lenient_extractor=args.lenient_extractor,
            limit=args.limit,
        )
    except (OSError, ValueError) as exc:
        print(f"fatal comparison error: {exc}", file=sys.stderr)
        return 4
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())

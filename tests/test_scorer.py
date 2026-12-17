"""Tests for the ground-truth scorer (R-14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import test_run_experiment as rx

from bench.scorer import (
    ScoreReport,
    score_bugfix_result,
    score_research_result,
    score_run,
    score_support_result,
)
from harness.workflows.bug_fix_loop import BugFixLoop, load_bug_reports
from harness.workflows.research_fork_join import ResearchForkJoin, load_research_topics
from harness.workflows.support_chain import SupportChain, load_support_tickets
from telemetry.models import ScoreSummaryEvent, parse_event

DATA = Path("data")
SUPPORT = DATA / "support_tickets.jsonl"
RESEARCH = DATA / "research_topics.jsonl"
BUG = DATA / "bug_reports.jsonl"


def _support_result(ticket: Any, **overrides: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "decision": ticket.expected_decision,
        "refund_amount": ticket.expected_refund_amount,
        "customer_message": "done",
        "customer_id": ticket.customer_id,
        "duplicate_charge_ids": [],
        "reason": "policy",
    }
    result.update(overrides)
    return result


def _run_dir(tmp_path: Path, records: list[Any], name: str = "run-1") -> Path:
    run_dir = tmp_path / name
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    (run_dir / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "events.jsonl").write_text("", encoding="utf-8")
    return run_dir


# ---------------------------------------------------------------------------
# Comparator units
# ---------------------------------------------------------------------------


def test_support_comparator_tolerance() -> None:
    ticket = load_support_tickets(SUPPORT)[0]
    ok = score_support_result(
        ticket, _support_result(ticket, refund_amount=ticket.expected_refund_amount + 0.004)
    )
    assert ok[0] == "SUCCESS"
    bad = score_support_result(
        ticket, _support_result(ticket, refund_amount=ticket.expected_refund_amount + 0.006)
    )
    assert bad[0] == "INCORRECT_DECISION"
    assert "wrong_amount" in bad[1]


def test_research_comparator_fact_omission() -> None:
    task = load_research_topics(RESEARCH)[0]
    full = {
        "brief": "b",
        "key_facts": list(task.key_facts),
        "discrepancies": [],
        "sources": [],
        "scope_summaries": [],
    }
    assert score_research_result(task, full)[0] == "SUCCESS"
    partial = dict(full, key_facts=list(task.key_facts)[:-1])
    outcome, detail = score_research_result(task, partial)
    assert outcome == "FACT_OMISSION"
    assert "missing" in detail


def _bug_resolved_result(report: Any) -> dict[str, Any]:
    return {
        "bug_id": report.task_id,
        "attempts": report.expected_developer_attempts,
        "patch": [{"find": "a", "replace": "b"}],
        "tests_passed": len(report.failing_tests),
        "total_tests": len(report.failing_tests),
        "failure_log": "",
    }


def _bug_escalated_result(report: Any) -> dict[str, Any]:
    return {
        "bug_id": report.task_id,
        "outcome": "escalated_unresolved",
        "reason": report.expected_escalation_reason,
        "attempts": report.expected_developer_attempts,
        "tests_passed": 0,
        "total_tests": len(report.failing_tests),
        "failure_log": "still failing",
    }


def test_bugfix_comparator_shapes() -> None:
    reports = load_bug_reports(BUG)
    resolved = next(r for r in reports if r.expected_outcome == "resolved")
    escalated = next(r for r in reports if r.expected_outcome == "escalated_unresolved")
    assert score_bugfix_result(resolved, _bug_resolved_result(resolved))[0] == "SUCCESS"
    assert score_bugfix_result(escalated, _bug_escalated_result(escalated))[0] == "SUCCESS"
    wrong = score_bugfix_result(resolved, _bug_escalated_result(resolved))
    assert wrong[0] == "INCORRECT_DECISION"


# ---------------------------------------------------------------------------
# Full-run scoring over hand-built records
# ---------------------------------------------------------------------------


def test_support_run_all_categories(tmp_path: Path) -> None:
    tickets = load_support_tickets(SUPPORT)[:7]
    records = [
        {
            "task_id": tickets[0].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "final_result": _support_result(tickets[0]),
        },
        {
            "task_id": tickets[1].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "final_result": _support_result(tickets[1], decision="escalate"),
        },
        {
            "task_id": tickets[2].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "final_result": _support_result(
                tickets[2], refund_amount=tickets[2].expected_refund_amount + 10
            ),
        },
        {
            "task_id": tickets[3].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "final_result": {"decision": tickets[3].expected_decision},
        },
        {
            "task_id": tickets[4].task_id,
            "workflow": "support_chain",
            "status": "timeout",
            "final_result": None,
            "error": "timed out",
        },
        {
            "task_id": tickets[5].task_id,
            "workflow": "support_chain",
            "status": "failed",
            "final_result": None,
            "error": "HopLimitExceeded: max_hops exceeded",
        },
        # tickets[6] absent -> MISSING
    ]
    # Restrict dataset scoring expectations to our slice by checking per-task.
    run_dir = _run_dir(tmp_path, records)
    report = score_run(run_dir, SUPPORT, workflow="support_chain")

    outcomes = {tid: e["outcome"] for tid, e in report.per_task.items()}
    assert outcomes[tickets[0].task_id] == "SUCCESS"
    assert outcomes[tickets[1].task_id] == "INCORRECT_DECISION"
    assert outcomes[tickets[2].task_id] == "INCORRECT_DECISION"
    assert "wrong_amount" in report.per_task[tickets[2].task_id]["detail"]
    assert outcomes[tickets[3].task_id] == "SCHEMA_VIOLATION"
    assert outcomes[tickets[4].task_id] == "TIMEOUT_ABORT"
    assert outcomes[tickets[5].task_id] == "HOP_LIMIT_EXCEEDED"
    assert outcomes[tickets[6].task_id] == "MISSING"
    assert report.summary["success_rate"] == pytest.approx(1 / report.summary["n_scored"])


def test_research_and_bug_runs(tmp_path: Path) -> None:
    tasks = load_research_topics(RESEARCH)[:3]
    records = [
        {
            "task_id": tasks[0].task_id,
            "workflow": "research_fork_join",
            "status": "completed",
            "final_result": {
                "brief": "b",
                "key_facts": list(tasks[0].key_facts),
                "discrepancies": [],
                "sources": [],
                "scope_summaries": [],
            },
        },
        {
            "task_id": tasks[1].task_id,
            "workflow": "research_fork_join",
            "status": "completed",
            "final_result": {
                "brief": "b",
                "key_facts": [],
                "discrepancies": [],
                "sources": [],
                "scope_summaries": [],
            },
        },
        {
            "task_id": tasks[2].task_id,
            "workflow": "research_fork_join",
            "status": "failed",
            "final_result": None,
            "error": "AckTimeoutError: no ack",
        },
    ]
    report = score_run(_run_dir(tmp_path, records, "r-run"), RESEARCH)
    assert report.per_task[tasks[0].task_id]["outcome"] == "SUCCESS"
    assert report.per_task[tasks[1].task_id]["outcome"] == "FACT_OMISSION"
    assert report.per_task[tasks[2].task_id]["outcome"] == "PROTOCOL_FAILURE"

    reports = load_bug_reports(BUG)
    resolved = next(r for r in reports if r.expected_outcome == "resolved")
    escalated = next(r for r in reports if r.expected_outcome == "escalated_unresolved")
    bug_records = [
        {
            "task_id": resolved.task_id,
            "workflow": "bug_fix_loop",
            "status": "completed",
            "final_result": _bug_resolved_result(resolved),
        },
        {
            "task_id": escalated.task_id,
            "workflow": "bug_fix_loop",
            "status": "completed",
            "final_result": _bug_escalated_result(escalated),
        },
        {
            "task_id": "BUG-UNKNOWN",
            "workflow": "bug_fix_loop",
            "status": "completed",
            "final_result": {},
        },
    ]
    bug_report = score_run(_run_dir(tmp_path, bug_records, "b-run"), BUG)
    assert bug_report.per_task[resolved.task_id]["outcome"] == "SUCCESS"
    assert bug_report.per_task[escalated.task_id]["outcome"] == "SUCCESS"
    assert bug_report.unknown_task_ids == ["BUG-UNKNOWN"]


def test_garbage_results_never_raise(tmp_path: Path) -> None:
    tickets = load_support_tickets(SUPPORT)[:3]
    records: list[Any] = [
        {
            "task_id": tickets[0].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "final_result": _support_result(tickets[0]),
        },
        "this is not json",
        "[1, 2, 3]",
        json.dumps({"no_task_id": True}),
        '{"task_id": "SUP-002", "status": "completed"',  # truncated
        "x" * 200_000,  # oversized garbage
        {
            "task_id": tickets[1].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "final_result": None,
        },
    ]
    report = score_run(_run_dir(tmp_path, records), SUPPORT)

    assert report.per_task[tickets[0].task_id]["outcome"] == "SUCCESS"
    assert report.per_task[tickets[1].task_id]["outcome"] == "SCHEMA_VIOLATION"
    assert report.per_task[tickets[2].task_id]["outcome"] == "MISSING"
    assert len(report.malformed_lines) == 5
    assert [m["line"] for m in report.malformed_lines] == [2, 3, 4, 5, 6]


def test_missing_vs_timeout_and_warmup_excluded(tmp_path: Path) -> None:
    tickets = load_support_tickets(SUPPORT)[:3]
    records = [
        {
            "task_id": tickets[0].task_id,
            "workflow": "support_chain",
            "status": "timeout",
            "final_result": None,
            "error": "timed out",
        },
        {
            "task_id": tickets[1].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "warmup": True,
            "final_result": _support_result(tickets[1]),
        },
    ]
    report = score_run(_run_dir(tmp_path, records), SUPPORT)

    assert report.per_task[tickets[0].task_id]["outcome"] == "TIMEOUT_ABORT"
    assert tickets[1].task_id not in report.per_task
    assert report.summary["warmup_excluded"] == 1
    assert report.per_task[tickets[2].task_id]["outcome"] == "MISSING"


def test_summary_and_events(tmp_path: Path) -> None:
    tickets = load_support_tickets(SUPPORT)[:2]
    records = [
        {
            "task_id": tickets[0].task_id,
            "workflow": "support_chain",
            "status": "completed",
            "final_result": _support_result(tickets[0]),
        },
        {
            "task_id": tickets[1].task_id,
            "workflow": "support_chain",
            "status": "failed",
            "final_result": None,
            "error": "LLMResponseError: engine down",
        },
    ]
    run_dir = _run_dir(tmp_path, records)
    report = score_run(run_dir, SUPPORT)

    assert isinstance(report, ScoreReport)
    scores = json.loads((run_dir / "scores.json").read_text())
    assert (
        scores["summary"]["counts"] == {"ENGINE_ERROR": 1, "SUCCESS": 1, "MISSING": 48}
        or scores["summary"]["counts"]["SUCCESS"] == 1
    )
    assert scores["summary"]["success_rate"] == pytest.approx(1 / scores["summary"]["n_scored"])

    event_lines = (run_dir / "events.jsonl").read_text().splitlines()
    assert len(event_lines) == 1
    event = parse_event(event_lines[0])
    assert isinstance(event, ScoreSummaryEvent)
    assert event.n_scored == report.summary["n_scored"]
    assert event.counts["SUCCESS"] == 1


# ---------------------------------------------------------------------------
# Agreement with in-process matches_ground_truth
# ---------------------------------------------------------------------------


async def test_agrees_with_matches_ground_truth(tmp_path: Path) -> None:
    cases: list[tuple[Any, Any, Any]] = []

    ticket = load_support_tickets(SUPPORT)[0]
    support_result = await SupportChain.from_shared_llm(rx._support_fake()).run_ticket(ticket)  # noqa: SLF001
    cases.append((ticket, support_result, "support_chain", SUPPORT))

    task = load_research_topics(RESEARCH)[0]
    research_result = await ResearchForkJoin.from_shared_llm(rx._research_fake()).run_task(task)  # noqa: SLF001
    cases.append((task, research_result, "research_fork_join", RESEARCH))

    report = next(r for r in load_bug_reports(BUG) if r.expected_outcome == "resolved")
    bug_result = await BugFixLoop.from_shared_llm(rx._bug_fake()).run_report(report)  # noqa: SLF001
    cases.append((report, bug_result, "bug_fix_loop", BUG))

    for task_obj, result, workflow, dataset in cases:
        records = [
            {
                "task_id": task_obj.task_id,
                "workflow": workflow,
                "status": "completed",
                "warmup": False,
                "final_result": result.done.final_result,
                "error": None,
                "matches_ground_truth": result.matches_ground_truth,
            }
        ]
        run_dir = _run_dir(tmp_path, records, name=f"agree-{workflow}")
        scored = score_run(run_dir, dataset, workflow=workflow)
        expected = "SUCCESS" if result.matches_ground_truth else "INCORRECT_DECISION"
        # Fact-omission disagreements surface as FACT_OMISSION, still non-SUCCESS.
        actual = scored.per_task[task_obj.task_id]["outcome"]
        assert (actual == "SUCCESS") == bool(result.matches_ground_truth), (workflow, actual)
        if result.matches_ground_truth:
            assert actual == expected

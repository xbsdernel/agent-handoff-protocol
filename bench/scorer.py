"""Ground-truth scorer for workflow runs (R-14).

Input contract: a run directory produced by the R-08 composition layer,
containing ``results.jsonl`` (one record per task: ``task_id, workflow,
status, warmup, final_result, error, ...``), plus a frozen dataset JSONL
whose rows carry inputs **and** ground truth.

Outcome taxonomy (per task):

- ``SUCCESS`` — ground truth matched.
- ``INCORRECT_DECISION`` — a well-formed result that disagrees with ground
  truth (support: wrong decision, or right decision with wrong refund
  amount beyond ±0.005; bug-fix: wrong outcome/attempts/escalation reason).
- ``FACT_OMISSION`` — research brief missing ground-truth key facts.
- ``SCHEMA_VIOLATION`` — `final_result` missing/mistyped keys required by
  that workflow's own reply schema, or a non-dict/unparsable result.
- ``TIMEOUT_ABORT`` — recorded status ``timeout``.
- ``HOP_LIMIT_EXCEEDED`` — recorded error class/message indicates the hop
  limit (``HopLimitExceeded``).
- ``PROTOCOL_FAILURE`` — `AckTimeoutError`/`AgentError`/`AgentReplyError`.
- ``ENGINE_ERROR`` — engine/transport failures (`LLMResponseError`,
  `APIStatusError`, connection/rate-limit errors, …).
- ``MISSING`` — task absent from `results.jsonl` (never conflated with
  timeout).

Warm-up records are excluded from scoring and counts. Results with unknown
task ids are reported separately. Missing/malformed/truncated/wrong-type
`results.jsonl` lines never raise; they are collected in the report.

Output: ``scores.json`` (per-task outcomes + summary incl. `success_rate`
and the outcome distribution) and one typed ``score.summary`` event appended
to the run's ``events.jsonl``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness.workflows.bug_fix_loop import BugReport, load_bug_reports
from harness.workflows.research_fork_join import ResearchTask, load_research_topics
from harness.workflows.support_chain import SupportTicket, load_support_tickets
from telemetry.models import ScoreSummaryEvent

OUTCOME_CHOICES = (
    "SUCCESS",
    "INCORRECT_DECISION",
    "SCHEMA_VIOLATION",
    "TIMEOUT_ABORT",
    "HOP_LIMIT_EXCEEDED",
    "FACT_OMISSION",
    "MISSING",
    "PROTOCOL_FAILURE",
    "ENGINE_ERROR",
)

_REFUND_TOLERANCE = 0.005

_SUPPORT_REQUIRED = (
    "decision",
    "refund_amount",
    "customer_message",
    "customer_id",
    "duplicate_charge_ids",
    "reason",
)
_RESEARCH_REQUIRED = ("brief", "key_facts", "discrepancies", "sources", "scope_summaries")
_BUG_RESOLVED_REQUIRED = ("bug_id", "attempts", "patch", "tests_passed", "total_tests")
_BUG_ESCALATED_REQUIRED = ("bug_id", "outcome", "attempts", "tests_passed", "total_tests")

_WORKFLOWS = ("support_chain", "research_fork_join", "bug_fix_loop")


@dataclass(frozen=True, slots=True)
class ScoreReport:
    """Result of scoring one run."""

    per_task: dict[str, dict[str, str]]
    summary: dict[str, Any]
    unknown_task_ids: list[str] = field(default_factory=list)
    malformed_lines: list[dict[str, Any]] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return float(self.summary.get("success_rate", 0.0))

    def as_dict(self) -> dict[str, Any]:
        return {
            "per_task": self.per_task,
            "summary": self.summary,
            "unknown_task_ids": self.unknown_task_ids,
            "malformed_lines": self.malformed_lines,
        }


# ---------------------------------------------------------------------------
# Pure comparators (one per workflow)
# ---------------------------------------------------------------------------


def _schema_problem(final_result: Any, required: tuple[str, ...]) -> str | None:
    if not isinstance(final_result, dict):
        return f"final_result is not an object (got {type(final_result).__name__})"
    missing = [key for key in required if key not in final_result]
    if missing:
        return f"final_result missing required keys: {', '.join(missing)}"
    return None


def score_support_result(ticket: SupportTicket, final_result: Any) -> tuple[str, str]:
    """Grade one support `final_result` against its ticket."""

    problem = _schema_problem(final_result, _SUPPORT_REQUIRED)
    if problem:
        return "SCHEMA_VIOLATION", problem
    if not isinstance(final_result.get("decision"), str):
        return "SCHEMA_VIOLATION", "decision must be a string"
    amount = final_result.get("refund_amount")
    if not isinstance(amount, int | float) or isinstance(amount, bool):
        return "SCHEMA_VIOLATION", "refund_amount must be a number"
    if final_result["decision"] != ticket.expected_decision:
        return (
            "INCORRECT_DECISION",
            f"decision {final_result['decision']!r} != expected {ticket.expected_decision!r}",
        )
    if abs(float(amount) - ticket.expected_refund_amount) > _REFUND_TOLERANCE:
        return (
            "INCORRECT_DECISION",
            f"wrong_amount: refund {amount} != expected {ticket.expected_refund_amount}",
        )
    return "SUCCESS", "decision and refund amount match ground truth"


def score_research_result(task: ResearchTask, final_result: Any) -> tuple[str, str]:
    """Grade one research `final_result` against its task."""

    problem = _schema_problem(final_result, _RESEARCH_REQUIRED)
    if problem:
        return "SCHEMA_VIOLATION", problem
    key_facts = final_result.get("key_facts")
    if not isinstance(key_facts, list) or not all(isinstance(f, str) for f in key_facts):
        return "SCHEMA_VIOLATION", "key_facts must be a list of strings"
    missing = sorted(set(task.key_facts) - set(key_facts))
    if missing:
        return "FACT_OMISSION", f"missing key facts: {missing}"
    return "SUCCESS", "all ground-truth key facts present"


def _bug_outcome(final_result: dict[str, Any]) -> str | None:
    outcome = final_result.get("outcome")
    if isinstance(outcome, str):
        return outcome
    passed = final_result.get("tests_passed")
    total = final_result.get("total_tests")
    if isinstance(passed, int) and isinstance(total, int) and passed == total:
        return "resolved"
    return None


def score_bugfix_result(report: BugReport, final_result: Any) -> tuple[str, str]:
    """Grade one bug-fix `final_result` against its report."""

    if not isinstance(final_result, dict):
        return (
            "SCHEMA_VIOLATION",
            f"final_result is not an object (got {type(final_result).__name__})",
        )
    required = _BUG_ESCALATED_REQUIRED if "outcome" in final_result else _BUG_RESOLVED_REQUIRED
    problem = _schema_problem(final_result, required)
    if problem:
        return "SCHEMA_VIOLATION", problem
    attempts = final_result.get("attempts", final_result.get("developer_attempts"))
    if not isinstance(attempts, int) or isinstance(attempts, bool):
        return "SCHEMA_VIOLATION", "attempts must be an integer"
    outcome = _bug_outcome(final_result)
    if outcome is None:
        return "SCHEMA_VIOLATION", "cannot determine outcome from final_result"
    if outcome != report.expected_outcome:
        return (
            "INCORRECT_DECISION",
            f"outcome {outcome!r} != expected {report.expected_outcome!r}",
        )
    if attempts != report.expected_developer_attempts:
        return (
            "INCORRECT_DECISION",
            f"attempts {attempts} != expected {report.expected_developer_attempts}",
        )
    reason = final_result.get("reason") if outcome == "escalated_unresolved" else None
    if reason != report.expected_escalation_reason:
        return (
            "INCORRECT_DECISION",
            f"escalation reason {reason!r} != expected {report.expected_escalation_reason!r}",
        )
    return "SUCCESS", "outcome, attempts and escalation reason match ground truth"


_COMPARATORS: dict[str, Callable[[Any, Any], tuple[str, str]]] = {
    "support_chain": score_support_result,
    "research_fork_join": score_research_result,
    "bug_fix_loop": score_bugfix_result,
}

_LOADERS: dict[str, Callable[[Any], list[Any]]] = {
    "support_chain": load_support_tickets,
    "research_fork_join": load_research_topics,
    "bug_fix_loop": load_bug_reports,
}


# ---------------------------------------------------------------------------
# Record classification
# ---------------------------------------------------------------------------


def _classify_record(workflow: str, task: Any, record: dict[str, Any] | None) -> tuple[str, str]:
    if record is None:
        return "MISSING", "no result recorded for this task"
    status = str(record.get("status", ""))
    if status == "timeout":
        return "TIMEOUT_ABORT", str(record.get("error") or "recorded as timeout")
    error_text = str(record.get("error") or "")
    lowered = error_text.lower()
    if (
        "hoplimitexceeded" in lowered.replace("_", "")
        or "hop limit" in lowered
        or "max_hops" in lowered
    ):
        return "HOP_LIMIT_EXCEEDED", error_text
    if (
        "acktimeout" in lowered.replace("_", "")
        or "agenterror" in lowered
        or "agentreplyerror" in lowered
    ):
        return "PROTOCOL_FAILURE", error_text
    if (
        any(
            marker in error_text
            for marker in (
                "LLMResponseError",
                "APIStatusError",
                "APIConnectionError",
                "RateLimitError",
            )
        )
        or "connection" in lowered
    ):
        return "ENGINE_ERROR", error_text
    # Unknown failure with no final result: protocol failure is the
    # documented catch-all infrastructure category.
    if status == "failed" and error_text and record.get("final_result") is None:
        return "PROTOCOL_FAILURE", error_text
    return _COMPARATORS[workflow](task, record.get("final_result"))


def _infer_workflow(records: list[dict[str, Any]], dataset_path: Path) -> str:
    for record in records:
        workflow = record.get("workflow")
        if isinstance(workflow, str) and workflow in _WORKFLOWS:
            return workflow
    name = dataset_path.name.lower()
    if "support" in name:
        return "support_chain"
    if "research" in name:
        return "research_fork_join"
    if "bug" in name:
        return "bug_fix_loop"
    raise ValueError("cannot infer workflow: pass workflow= or record it in results.jsonl")


def _read_results(run_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    malformed: list[dict[str, Any]] = []
    path = run_path / "results.jsonl"
    if not path.is_file():
        return records, malformed
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except (ValueError, MemoryError) as exc:
            malformed.append({"line": line_number, "error": f"unparsable: {exc}"})
            continue
        if not isinstance(parsed, dict):
            malformed.append({"line": line_number, "error": "record is not a JSON object"})
            continue
        if not isinstance(parsed.get("task_id"), str) or not parsed.get("task_id"):
            malformed.append({"line": line_number, "error": "record missing task_id"})
            continue
        records.append(parsed)
    return records, malformed


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def score_run(
    run_dir: str | Path,
    dataset_path: str | Path,
    workflow: str | None = None,
    *,
    output_path: str | Path | None = None,
) -> ScoreReport:
    """Score the run in ``run_dir`` against ``dataset_path``.

    Writes ``scores.json`` into the run directory and appends a typed
    ``score.summary`` event to ``events.jsonl``. Never raises on missing,
    malformed, truncated, or wrong-type result records.
    """

    run_path = Path(run_dir)
    ds_path = Path(dataset_path)
    records, malformed = _read_results(run_path)

    resolved_workflow = workflow or _infer_workflow(records, ds_path)
    if resolved_workflow not in _WORKFLOWS:
        raise ValueError(f"unknown workflow {resolved_workflow!r}")

    tasks: list[Any] = _LOADERS[resolved_workflow](ds_path)
    task_by_id = {task.task_id: task for task in tasks}

    record_by_id: dict[str, dict[str, Any]] = {}
    warmup_ids: set[str] = set()
    for record in records:
        task_id = str(record["task_id"])
        if record.get("warmup") is True:
            warmup_ids.add(task_id)
            continue
        record_by_id[task_id] = record  # last record wins (documented)

    unknown = sorted(tid for tid in record_by_id if tid not in task_by_id)

    per_task: dict[str, dict[str, str]] = {}
    for task_id, task in task_by_id.items():
        if task_id in warmup_ids:
            continue
        outcome, detail = _classify_record(resolved_workflow, task, record_by_id.get(task_id))
        per_task[task_id] = {"outcome": outcome, "detail": detail}

    counts = Counter(entry["outcome"] for entry in per_task.values())
    n_scored = len(per_task)
    success_rate = (counts.get("SUCCESS", 0) / n_scored) if n_scored else 0.0
    summary: dict[str, Any] = {
        "workflow": resolved_workflow,
        "n_scored": n_scored,
        "success_rate": success_rate,
        "counts": dict(sorted(counts.items())),
        "warmup_excluded": len(warmup_ids & set(task_by_id)),
        "unknown_task_ids": unknown,
        "n_malformed_lines": len(malformed),
    }
    report = ScoreReport(
        per_task=per_task,
        summary=summary,
        unknown_task_ids=unknown,
        malformed_lines=malformed,
    )

    out_path = Path(output_path) if output_path is not None else run_path / "scores.json"
    out_path.write_text(
        json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    event = ScoreSummaryEvent(
        run_id=run_path.name,
        n_scored=n_scored,
        success_rate=success_rate,
        counts={k: int(v) for k, v in counts.items()},
    )
    with (run_path / "events.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(event.model_dump_json() + "\n")

    return report


__all__ = [
    "OUTCOME_CHOICES",
    "ScoreReport",
    "score_bugfix_result",
    "score_research_result",
    "score_run",
    "score_support_result",
]

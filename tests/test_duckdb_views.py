"""Tests for the DuckDB analytical views (R-13)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml

from telemetry.duckdb_pipeline import (
    ingest_run_metadata,
    ingest_scores,
    register_views,
    run_pipeline,
)
from telemetry.models import (
    Event,
    LLMCallEvent,
    ProtocolEvent,
    WorkflowEvent,
)


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _fixture_events() -> list[Event]:
    events: list[Event] = []
    base = 1_000_000_000
    for i in range(10):
        wf = f"wf-{i}"
        start = base + i * 10_000_000_000
        events.append(
            WorkflowEvent(
                event_type="started", run_id="run-views", workflow_id=wf, timestamp_ns=start
            )
        )
        events.append(
            WorkflowEvent(
                event_type="completed" if i < 5 else "failed",
                run_id="run-views",
                workflow_id=wf,
                timestamp_ns=start + 2_000_000_000,
            )
        )
    # Warm-up workflow: excluded from default summaries.
    events.append(
        WorkflowEvent(
            event_type="started",
            run_id="run-views",
            workflow_id="wf-warm",
            timestamp_ns=base,
            warmup=True,
        )
    )
    events.append(
        WorkflowEvent(
            event_type="completed",
            run_id="run-views",
            workflow_id="wf-warm",
            timestamp_ns=base + 1,
            warmup=True,
        )
    )

    ttfts = [10.0, 20.0, 30.0, 40.0]
    for j, ttft in enumerate(ttfts):
        events.append(
            LLMCallEvent(
                event_type="llm_call",
                run_id="run-views",
                workflow_id="wf-0",
                agent_name="triage_agent",
                engine_name="mock",
                model_name="m",
                ttft_ms=ttft,
                latency_ms=100.0 * (j + 1),
                tokens_per_second=5.0 + 10 * j,
                total_tokens=10,
                success=True,
                timestamp_ns=base + 1000 + j,
            )
        )
    # Failed call: excluded from percentiles, counted in num_failed.
    events.append(
        LLMCallEvent(
            event_type="llm_call",
            run_id="run-views",
            workflow_id="wf-0",
            agent_name="triage_agent",
            engine_name="mock",
            model_name="m",
            ttft_ms=9999.0,
            latency_ms=9999.0,
            tokens_per_second=9999.0,
            total_tokens=10,
            success=False,
            error="boom",
            timestamp_ns=base + 9999,
        )
    )

    for k in range(3):
        events.append(
            ProtocolEvent(
                event_type="handoff.sent",
                run_id="run-views",
                workflow_id="wf-0",
                timestamp_ns=base + 2000 + k,
                hop_count=1,
                valid_schema=True,
            )
        )
    for k in range(4):
        events.append(
            ProtocolEvent(
                event_type="handoff.sent",
                run_id="run-views",
                workflow_id="wf-0",
                timestamp_ns=base + 3000 + k,
                valid_schema=False,
            )
        )
    for k in range(2):
        events.append(
            ProtocolEvent(
                event_type="handoff.retry",
                run_id="run-views",
                workflow_id="wf-0",
                timestamp_ns=base + 4000 + k,
                valid_schema=True,
            )
        )
    events.append(
        ProtocolEvent(
            event_type="handoff.ack_timeout",
            run_id="run-views",
            workflow_id="wf-0",
            timestamp_ns=base + 5000,
            valid_schema=True,
        )
    )
    events.append(
        ProtocolEvent(
            event_type="handoff.duplicate",
            run_id="run-views",
            workflow_id="wf-0",
            timestamp_ns=base + 6000,
            valid_schema=True,
        )
    )
    wf5_start = base + 5 * 10_000_000_000
    events.append(
        ProtocolEvent(
            event_type="workflow.escalated",
            run_id="run-views",
            workflow_id="wf-5",
            timestamp_ns=wf5_start + 7000,
        )
    )
    events.append(
        ProtocolEvent(
            event_type="agent.error",
            run_id="run-views",
            workflow_id="wf-5",
            timestamp_ns=wf5_start + 8000,
        )
    )
    events.append(
        ProtocolEvent(event_type="system.error", run_id="run-views", timestamp_ns=base + 9000)
    )
    return events


def _load(tmp_path: Path) -> tuple[Any, Path]:
    run_dir = tmp_path / "run-views"
    run_dir.mkdir(parents=True)
    events = _fixture_events()
    (run_dir / "events.jsonl").write_text(
        "\n".join(e.model_dump_json() for e in events) + "\n", encoding="utf-8"
    )
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "engine": "mock",
                "workflow": "support_chain",
                "concurrency": 3,
                "seed": 7,
                "mode": "closed_loop",
                "warmup_tasks": 1,
                "model": "mock-model",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps({"git_commit": "abc123"}), encoding="utf-8"
    )
    (run_dir / "scores.json").write_text(
        json.dumps(
            {
                "per_task": {
                    "wf-0": {"outcome": "SUCCESS", "detail": "ok"},
                    "wf-5": {"outcome": "TIMEOUT_ABORT", "detail": "slow"},
                }
            }
        ),
        encoding="utf-8",
    )
    result = run_pipeline(run_dir / "events.jsonl", duckdb_path=tmp_path / "views.duckdb")
    assert result.rows == len(events)
    con = duckdb.connect(str(tmp_path / "views.duckdb"))
    return con, run_dir


def _rows(con: Any, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row, strict=True)) for row in cur.fetchall()]


def test_views_created_and_persist(tmp_path: Path) -> None:
    con, _ = _load(tmp_path)
    created = register_views(con)
    assert set(created) == {
        "vw_workflow_summary",
        "vw_llm_metrics",
        "vw_protocol_health",
        "runs",
        "scores",
    }

    names = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_type = 'VIEW'"
        ).fetchall()
    }
    assert {"vw_workflow_summary", "vw_llm_metrics", "vw_protocol_health"} <= names
    con.close()

    reopened = duckdb.connect(str(tmp_path / "views.duckdb"), read_only=True)
    names2 = {
        r[0]
        for r in reopened.execute("SELECT table_name FROM information_schema.tables").fetchall()
    }
    assert {"vw_workflow_summary", "vw_llm_metrics", "vw_protocol_health", "runs"} <= names2
    assert _rows(reopened, "SELECT * FROM vw_workflow_summary LIMIT 1")
    reopened.close()


def test_workflow_summary_ground_truth(tmp_path: Path) -> None:
    con, run_dir = _load(tmp_path)
    register_views(con)
    ingest_scores(con, run_dir)

    rows = {r["workflow_id"]: r for r in _rows(con, "SELECT * FROM vw_workflow_summary")}
    assert "wf-warm" not in rows  # warm-up excluded
    assert len(rows) == 10
    for i in range(10):
        row = rows[f"wf-{i}"]
        assert row["status"] == ("completed" if i < 5 else "failed")
        assert row["duration_ms"] == 2000.0
    assert rows["wf-0"]["llm_call_count"] == 5
    assert rows["wf-0"]["score_outcome"] == "SUCCESS"
    assert rows["wf-5"]["score_outcome"] == "TIMEOUT_ABORT"
    assert rows["wf-1"]["score_outcome"] is None
    con.close()


def test_llm_metrics_percentiles_exclude_failures(tmp_path: Path) -> None:
    con, run_dir = _load(tmp_path)
    register_views(con)
    ingest_run_metadata(con, run_dir)

    rows = _rows(con, "SELECT * FROM vw_llm_metrics")
    assert len(rows) == 1
    row = rows[0]
    assert row["engine"] == "mock"
    assert row["agent_name"] == "triage_agent"
    assert row["concurrency"] == 3
    assert row["num_calls"] == 5
    assert row["num_failed"] == 1
    assert row["total_tokens"] == 50
    for q, col in ((0.5, "p50_ttft_ms"), (0.9, "p90_ttft_ms"), (0.95, "p95_ttft_ms")):
        assert row[col] == pytest.approx(_quantile([10.0, 20.0, 30.0, 40.0], q))
    assert row["p50_latency_ms"] == pytest.approx(250.0)
    assert row["p50_tokens_per_second"] == pytest.approx(20.0)
    con.close()


def test_protocol_health_counts(tmp_path: Path) -> None:
    con, _ = _load(tmp_path)
    register_views(con)

    rows = _rows(con, "SELECT * FROM vw_protocol_health")
    assert len(rows) == 1
    row = rows[0]
    assert row["handoff_count"] == 11  # 3 valid sent + 4 malformed + 2 retry + ack + dup
    assert row["valid_handoffs"] == 7
    assert row["malformed_handoffs"] == 4
    assert row["retries"] == 2
    assert row["ack_timeouts"] == 1
    assert row["duplicates"] == 1
    assert row["escalations"] == 1
    assert row["agent_errors"] == 1
    assert row["system_events"] == 1
    assert row["valid_handoff_ratio"] == pytest.approx(7 / 11)
    assert row["escalation_rate"] == pytest.approx(1 / 11)
    con.close()


def test_warmup_excluded(tmp_path: Path) -> None:
    con, _ = _load(tmp_path)
    register_views(con)
    rows = _rows(con, "SELECT * FROM vw_workflow_summary WHERE workflow_id = 'wf-warm'")
    assert rows == []
    con.close()


def test_runs_metadata_ingest(tmp_path: Path) -> None:
    con, run_dir = _load(tmp_path)
    register_views(con)
    run_id = ingest_run_metadata(con, run_dir)

    assert run_id == "run-views"
    rows = _rows(con, "SELECT * FROM runs")
    assert len(rows) == 1
    assert rows[0]["engine"] == "mock"
    assert rows[0]["concurrency"] == 3
    assert rows[0]["seed"] == 7
    assert rows[0]["mode"] == "closed_loop"
    assert rows[0]["warmup_count"] == 1
    assert rows[0]["git_sha"] == "abc123"
    con.close()


def test_views_without_optional_event_families(tmp_path: Path) -> None:
    run_dir = tmp_path / "run-plain"
    run_dir.mkdir()
    events = [
        WorkflowEvent(
            event_type="started", run_id="run-plain", workflow_id="wf-0", timestamp_ns=10
        ),
        WorkflowEvent(
            event_type="completed", run_id="run-plain", workflow_id="wf-0", timestamp_ns=20
        ),
    ]
    (run_dir / "events.jsonl").write_text(
        "\n".join(e.model_dump_json() for e in events) + "\n", encoding="utf-8"
    )
    run_pipeline(run_dir / "events.jsonl", duckdb_path=tmp_path / "plain.duckdb")
    con = duckdb.connect(str(tmp_path / "plain.duckdb"))
    register_views(con)

    assert _rows(con, "SELECT * FROM vw_llm_metrics") == []
    health = _rows(con, "SELECT * FROM vw_protocol_health")
    assert health[0]["handoff_count"] == 0
    assert health[0]["valid_handoff_ratio"] is None
    assert _rows(con, "SELECT * FROM vw_workflow_summary")[0]["status"] == "completed"
    con.close()


def test_views_on_table_lacking_optional_columns(tmp_path: Path) -> None:
    con = duckdb.connect(str(tmp_path / "minimal.duckdb"))
    con.execute(
        "CREATE TABLE events_table (run_id VARCHAR, workflow_id VARCHAR,"
        " event_type VARCHAR, timestamp_ns BIGINT)"
    )
    con.execute(
        "INSERT INTO events_table VALUES "
        "('r1', 'wf-0', 'started', 10), ('r1', 'wf-0', 'completed', 20)"
    )
    created = register_views(con)
    assert "vw_workflow_summary" in created
    rows = _rows(con, "SELECT * FROM vw_workflow_summary")
    assert rows[0]["status"] == "completed"
    con.close()


def test_view_query_performance(tmp_path: Path) -> None:
    con, _ = _load(tmp_path)
    register_views(con)
    con.execute("INSERT INTO events_table SELECT e.* FROM events_table e CROSS JOIN range(10)")
    con.execute("INSERT INTO events_table SELECT e.* FROM events_table e CROSS JOIN range(10)")
    con.execute("INSERT INTO events_table SELECT e.* FROM events_table e CROSS JOIN range(25)")
    count = con.execute("SELECT count(*) FROM events_table").fetchone()[0]
    assert count >= 100_000

    for view in ("vw_workflow_summary", "vw_llm_metrics", "vw_protocol_health"):
        start = time.perf_counter()
        rows = _rows(con, f"SELECT * FROM {view}")
        elapsed = time.perf_counter() - start
        assert rows
        assert elapsed < 0.15, f"{view} took {elapsed:.3f}s at {count} rows"
    con.close()

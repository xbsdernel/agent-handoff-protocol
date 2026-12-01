"""Tests for the events.jsonl → Parquet → DuckDB pipeline (R-12)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import pytest

from telemetry.duckdb_pipeline import PipelineError, PipelineResult, run_pipeline
from telemetry.models import (
    HandoffEvent,
    LLMCallEvent,
    ProtocolEvent,
    SystemEvent,
    WorkflowEvent,
)
from telemetry.sink import AsyncJSONLEventSink


async def _write_all_families(path: Path, count: int) -> None:
    """Write every event family this repo can emit through the real sink."""

    async with AsyncJSONLEventSink(path, run_id="r1") as sink:
        for i in range(count):
            await sink.emit(WorkflowEvent(event_type="started", run_id="r1", workflow_id=f"w{i}"))
            await sink.emit(
                HandoffEvent(
                    run_id="r1",
                    from_agent="a",
                    to_agent="b",
                    message_type="HANDOFF",
                    valid_schema=(i % 3 != 0),
                )
            )
            await sink.emit(
                SystemEvent(
                    run_id="r1",
                    event_type="system.error",
                    severity="warning",
                    detail=f"error {i}",
                )
            )
            await sink.emit(
                ProtocolEvent(
                    run_id="r1",
                    event_type="handoff.ack",
                    message_id=f"m{i}",
                    acknowledged_message_id=f"m{i}",
                )
            )
            await sink.emit(
                LLMCallEvent(
                    run_id="r1",
                    engine_name="vllm",
                    model_name="model",
                    ttft_ms=10.0 + i,
                    latency_ms=100.5,
                    success=(i % 2 == 0),
                )
            )
            await sink.emit(WorkflowEvent(event_type="completed", run_id="r1", workflow_id=f"w{i}"))


def _describe(duckdb_path: Path) -> dict[str, str]:
    con = duckdb.connect(str(duckdb_path))
    try:
        return {name: type_ for name, type_, *_ in con.execute("DESCRIBE events_table").fetchall()}
    finally:
        con.close()


def _table_rows(duckdb_path: Path) -> int:
    con = duckdb.connect(str(duckdb_path))
    try:
        return int(con.execute("SELECT count(*) FROM events_table").fetchone()[0])
    finally:
        con.close()


async def test_roundtrip_all_event_families(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    await _write_all_families(events, count=10)

    result = run_pipeline(
        events,
        parquet_path=tmp_path / "events.parquet",
        duckdb_path=tmp_path / "events.duckdb",
    )

    assert isinstance(result, PipelineResult)
    assert result.rows == 60
    assert result.rejected_lines == 0
    assert result.parquet_path.is_file()

    con = duckdb.connect(str(result.duckdb_path))
    try:
        table_types = {
            row[0] for row in con.execute("SELECT DISTINCT event_type FROM events_table").fetchall()
        }
    finally:
        con.close()

    file_types = {
        json.loads(line)["event_type"]
        for line in events.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert table_types == file_types
    assert "llm_call" in table_types
    assert "handoff" in table_types
    assert "system.error" in table_types


async def test_bool_columns_typed_boolean(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    await _write_all_families(events, count=3)

    result = run_pipeline(
        events,
        parquet_path=tmp_path / "events.parquet",
        duckdb_path=tmp_path / "events.duckdb",
    )
    describe = _describe(result.duckdb_path)

    assert describe["valid_schema"] == "BOOLEAN"
    assert describe["success"] == "BOOLEAN"
    assert describe["timestamp_ns"] == "BIGINT"
    assert describe["hop_count"] == "BIGINT"
    assert describe["attempt"] == "BIGINT"
    assert describe["prompt_tokens"] == "BIGINT"
    assert describe["ttft_ms"] == "DOUBLE"
    assert describe["latency_ms"] == "DOUBLE"
    assert describe["tokens_per_second"] == "DOUBLE"
    assert describe["event_id"] == "VARCHAR"
    assert describe["engine_name"] == "VARCHAR"


def test_mixed_numeric_types_promoted(tmp_path: Path) -> None:
    """Raw JSON mixing ``0`` and ``0.5`` for a numeric field must yield DOUBLE."""

    events = tmp_path / "events.jsonl"
    lines = [
        json.dumps({"event_type": "llm_call", "run_id": "r1", "ttft_ms": 0}),
        json.dumps({"event_type": "llm_call", "run_id": "r1", "ttft_ms": 0.5}),
    ]
    events.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = run_pipeline(
        events,
        parquet_path=tmp_path / "events.parquet",
        duckdb_path=tmp_path / "events.duckdb",
    )

    assert result.rows == 2
    assert result.rejected_lines == 0
    assert _describe(result.duckdb_path)["ttft_ms"] == "DOUBLE"

    con = duckdb.connect(str(result.duckdb_path))
    try:
        values = sorted(
            value for (value,) in con.execute("SELECT ttft_ms FROM events_table").fetchall()
        )
    finally:
        con.close()
    assert values == [0.0, 0.5]


async def test_rejected_lines_counted(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    await _write_all_families(events, count=5)
    lines = events.read_text(encoding="utf-8").splitlines()
    lines.insert(3, "not json at all")
    lines.insert(10, "GARBAGE{")
    lines.insert(20, "[1, 2, 3]")
    events.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = run_pipeline(
        events,
        parquet_path=tmp_path / "events.parquet",
        duckdb_path=tmp_path / "events.duckdb",
    )

    assert result.rows == 30
    assert result.rejected_lines == 3
    assert _table_rows(result.duckdb_path) == 30


def test_empty_and_missing_file(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")

    result = run_pipeline(
        empty,
        parquet_path=tmp_path / "empty.parquet",
        duckdb_path=tmp_path / "empty.duckdb",
    )

    assert result.rows == 0
    assert result.rejected_lines == 0
    assert _table_rows(result.duckdb_path) == 0
    assert _describe(result.duckdb_path)["event_type"] == "VARCHAR"

    with pytest.raises(PipelineError):
        run_pipeline(
            tmp_path / "missing.jsonl",
            parquet_path=tmp_path / "missing.parquet",
            duckdb_path=tmp_path / "missing.duckdb",
        )


async def test_table_persisted_in_duckdb_file(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    await _write_all_families(events, count=2)

    result = run_pipeline(
        events,
        parquet_path=tmp_path / "events.parquet",
        duckdb_path=tmp_path / "events.duckdb",
    )

    assert result.duckdb_path.is_file()
    con = duckdb.connect(str(result.duckdb_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        assert "events_table" in tables
        assert con.execute("SELECT count(*) FROM events_table").fetchone()[0] == 12
    finally:
        con.close()


async def test_path_with_quotes(tmp_path: Path) -> None:
    directory = tmp_path / "it's here"
    directory.mkdir()
    events = directory / "events.jsonl"
    await _write_all_families(events, count=1)

    result = run_pipeline(
        events,
        parquet_path=directory / "o'ut.parquet",
        duckdb_path=directory / "d'b.duckdb",
    )

    assert result.rows == 6
    assert result.parquet_path.is_file()
    assert result.duckdb_path.is_file()


async def test_idempotent_rerun(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    await _write_all_families(events, count=3)
    parquet = tmp_path / "events.parquet"
    database = tmp_path / "events.duckdb"

    first = run_pipeline(events, parquet_path=parquet, duckdb_path=database)
    second = run_pipeline(events, parquet_path=parquet, duckdb_path=database)

    assert first.rows == second.rows == 18
    assert _table_rows(database) == 18


def test_100k_events_performance(tmp_path: Path) -> None:
    events = tmp_path / "events.jsonl"
    with events.open("w", encoding="utf-8") as handle:
        for i in range(100_000):
            event = LLMCallEvent(
                run_id="r1",
                engine_name="vllm",
                ttft_ms=float(i % 50),
                latency_ms=100.5,
                success=(i % 3 != 0),
            )
            handle.write(event.model_dump_json() + "\n")

    started = time.perf_counter()
    result = run_pipeline(
        events,
        parquet_path=tmp_path / "events.parquet",
        duckdb_path=tmp_path / "events.duckdb",
    )
    elapsed = time.perf_counter() - started

    assert result.rows == 100_000
    assert result.rejected_lines == 0
    assert elapsed < 4.0, f"100k conversion took {elapsed:.2f}s"

    con = duckdb.connect(str(result.duckdb_path))
    try:
        started = time.perf_counter()
        con.execute("SELECT count(*) FROM events_table").fetchone()
        assert time.perf_counter() - started < 0.5
    finally:
        con.close()

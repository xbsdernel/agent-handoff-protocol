"""DuckDB pipeline for events.jsonl → events.parquet → DuckDB (Issue #19, R-12).

Converts raw ``events.jsonl`` logs into a Parquet file and a persisted DuckDB
``events_table`` using DuckDB's JSON reader, so no hand-rolled Arrow type
inference (and no ``pyarrow`` import) is required.

The column schema is **declared** from the telemetry event models rather than
inferred from the data. Every known column is always present (NULL when not
applicable), so analytical views never fail on a missing column and mixed
schema versions load side by side.

Typical use::

    result = run_pipeline("runs/abc/events.jsonl")
    print(result.rows, result.rejected_lines)

Failures raise :class:`PipelineError` instead of degrading to a warning string.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

#: Declared DuckDB column schema for every telemetry event family this repo can
#: emit (``telemetry/models.py``). Types are stable regardless of the values in
#: a particular file; unknown extra JSON keys are ignored.
EVENT_COLUMNS: Final[dict[str, str]] = {
    # Base envelope (telemetry.interfaces.Event).
    "schema_version": "VARCHAR",
    "event_id": "VARCHAR",
    "run_id": "VARCHAR",
    "workflow_id": "VARCHAR",
    "event_type": "VARCHAR",
    "timestamp_ns": "BIGINT",
    # Protocol / handoff / system events (ProtocolEvent and subclasses).
    "message_id": "VARCHAR",
    "acknowledged_message_id": "VARCHAR",
    "message_type": "VARCHAR",
    "from_agent": "VARCHAR",
    "to_agent": "VARCHAR",
    "hop_count": "BIGINT",
    "attempt": "BIGINT",
    "error_code": "VARCHAR",
    "state": "VARCHAR",
    "detail": "VARCHAR",
    "valid_schema": "BOOLEAN",
    "severity": "VARCHAR",
    # LLM call metrics (LLMCallEvent).
    "agent_name": "VARCHAR",
    "engine_name": "VARCHAR",
    "model_name": "VARCHAR",
    "ttft_ms": "DOUBLE",
    "latency_ms": "DOUBLE",
    "tokens_per_second": "DOUBLE",
    "prompt_tokens": "BIGINT",
    "completion_tokens": "BIGINT",
    "total_tokens": "BIGINT",
    "finish_reason": "VARCHAR",
    "success": "BOOLEAN",
    "error": "VARCHAR",
}


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Outcome of one ``events.jsonl`` conversion."""

    rows: int
    rejected_lines: int
    parquet_path: Path
    duckdb_path: Path


class PipelineError(RuntimeError):
    """The events file could not be converted into Parquet / DuckDB."""


def _quote(value: str | Path) -> str:
    """Return a SQL string literal, doubling embedded single quotes."""

    return "'" + str(value).replace("'", "''") + "'"


def _column_map_sql() -> str:
    """DuckDB ``columns={...}`` literal built from :data:`EVENT_COLUMNS`."""

    entries = ", ".join(f"{_quote(name)}: {_quote(type_)}" for name, type_ in EVENT_COLUMNS.items())
    return "{" + entries + "}"


def _empty_table_sql() -> str:
    """DDL for an empty ``events_table`` with the declared schema."""

    columns = ", ".join(f"{name} {type_}" for name, type_ in EVENT_COLUMNS.items())
    return f"CREATE OR REPLACE TABLE events_table ({columns})"


def _count_non_blank_lines(path: Path) -> int:
    """Count non-empty lines so ``rejected_lines`` can be derived exactly."""

    count = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def run_pipeline(
    events_path: str | Path,
    *,
    parquet_path: str | Path | None = None,
    duckdb_path: str | Path | None = None,
) -> PipelineResult:
    """Convert ``events.jsonl`` to Parquet and a persisted DuckDB table.

    Parameters
    ----------
    events_path:
        Path to the raw ``events.jsonl`` file. Must exist.
    parquet_path:
        Output Parquet path. Defaults to ``events_path`` with a ``.parquet``
        suffix. An existing file is overwritten.
    duckdb_path:
        DuckDB database file. Defaults to ``events_path`` with a ``.duckdb``
        suffix. The ``events_table`` is created (or replaced) inside it.

    Returns
    -------
    PipelineResult:
        ``rows`` loaded, ``rejected_lines`` skipped, and the resolved output
        paths.

    Raises
    ------
    PipelineError:
        If the input file is missing or the conversion fails.
    """

    events_path = Path(events_path)
    if not events_path.is_file():
        raise PipelineError(f"events file not found: {events_path}")

    parquet_path = (
        Path(parquet_path) if parquet_path is not None else events_path.with_suffix(".parquet")
    )
    duckdb_path = (
        Path(duckdb_path) if duckdb_path is not None else events_path.with_suffix(".duckdb")
    )
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover - duckdb is a declared dependency
        raise PipelineError("duckdb is required for the telemetry pipeline") from exc

    non_blank_lines = _count_non_blank_lines(events_path)

    try:
        con = duckdb.connect()
        try:
            if non_blank_lines == 0:
                con.execute(_empty_table_sql())
                con.execute(
                    f"COPY events_table TO {_quote(parquet_path)} "
                    "(FORMAT PARQUET, COMPRESSION ZSTD)"
                )
            else:
                source = (
                    f"read_json({_quote(events_path)}, columns={_column_map_sql()}, "
                    "format='newline_delimited', ignore_errors=true)"
                )
                # ``ignore_errors=true`` yields an all-NULL row for an
                # unparsable line; a real event always has an ``event_type``,
                # so this filter drops exactly the rejected lines.
                con.execute(
                    f"COPY (SELECT * FROM {source} WHERE event_type IS NOT NULL) "
                    f"TO {_quote(parquet_path)} (FORMAT PARQUET, COMPRESSION ZSTD)"
                )
            rows = int(
                con.execute(
                    f"SELECT count(*) FROM read_parquet({_quote(parquet_path)})"
                ).fetchone()[0]
            )
        finally:
            con.close()

        con = duckdb.connect(str(duckdb_path))
        try:
            con.execute(
                "CREATE OR REPLACE TABLE events_table AS "
                f"SELECT * FROM read_parquet({_quote(parquet_path)})"
            )
        finally:
            con.close()
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001 - re-raised as a typed pipeline error
        raise PipelineError(f"failed to build the telemetry pipeline: {exc}") from exc

    rejected_lines = max(0, non_blank_lines - rows)
    logger.info(
        "telemetry pipeline: %d rows, %d rejected, parquet=%s duckdb=%s",
        rows,
        rejected_lines,
        parquet_path,
        duckdb_path,
    )
    return PipelineResult(
        rows=rows,
        rejected_lines=rejected_lines,
        parquet_path=parquet_path,
        duckdb_path=duckdb_path,
    )


# ---------------------------------------------------------------------------
# Pre-built DuckDB SQL views (R-13 owns the view SQL)
# ---------------------------------------------------------------------------

VIEW_DEFINITIONS: dict[str, str] = {
    "vw_workflow_summary": (
        "SELECT "
        "run_id, "
        "MIN(timestamp_ns) AS start_time, "
        "MAX(timestamp_ns) AS end_time, "
        "COUNT(*) AS event_count, "
        "MAX(CASE WHEN event_type = 'workflow.completed' THEN 1 ELSE 0 END) AS success, "
        "MAX(gpu_utilization_percent) AS max_gpu_util_pct "
        "FROM events_table "
        "GROUP BY run_id"
    ),
    "vw_llm_metrics": (
        "SELECT "
        "engine_name AS engine, "
        "concurrency, "
        "PERCENTILE_CONT_TD(ttft_ms, 0.5) AS p50_ttft_ms, "
        "PERCENTILE_CONT_TD(ttft_ms, 0.9) AS p90_ttft_ms, "
        "PERCENTILE_CONT_TD(ttft_ms, 0.95) AS p95_ttft_ms, "
        "AVG(latency_ms) AS avg_latency_ms, "
        "SUM(total_tokens) AS total_tokens, "
        "COUNT(*) AS num_calls "
        "FROM events_table "
        "WHERE event_type = 'llm_call' "
        "GROUP BY engine_name, concurrency"
    ),
    "vw_protocol_health": (
        "SELECT "
        "COUNT(*) AS total_events, "
        "MAX(CASE WHEN valid_schema THEN 1 ELSE 0 END) AS valid_count, "
        "MAX(CASE WHEN NOT valid_schema THEN 1 ELSE 0 END) AS malformed_count, "
        "MAX(CASE WHEN event_type LIKE 'handoff.%' THEN 1 ELSE 0 END) AS handoff_count, "
        "MAX(CASE WHEN event_type LIKE 'system.%' THEN 1 ELSE 0 END) AS system_count "
        "FROM events_table"
    ),
}


def register_views(
    con: Any,  # duckdb.DuckDBPyConnection
    parquet_path: str,
) -> dict[str, Any]:
    """Register the three pre-built DuckDB views over the given Parquet file.

    Returns a dict mapping view name → query result (as list of dicts).
    """

    results: dict[str, Any] = {}
    for view_name, sql in VIEW_DEFINITIONS.items():
        try:
            con.execute(sql)
            # Fetch result set
            rows = con.execute(f"SELECT * FROM {view_name}").fetchall()
            cols = [desc[0] for desc in con.execute(f"SELECT * FROM {view_name}").description]
            results[view_name] = [dict(zip(cols, row, strict=False)) for row in rows]
        except Exception as exc:  # noqa: BLE001 - view creation should not crash
            results[view_name] = {"error": str(exc)}
    return results

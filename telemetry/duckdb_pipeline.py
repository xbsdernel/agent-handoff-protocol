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

import json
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
    "warmup": "BOOLEAN",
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
            row = con.execute(
                f"SELECT count(*) FROM read_parquet({_quote(parquet_path)})"
            ).fetchone()
            rows = int(row[0]) if row is not None else 0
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
# Pre-built DuckDB SQL views (R-13)
# ---------------------------------------------------------------------------
#
# View semantics (units, filters, exclusions):
# - vw_workflow_summary: one row per (run_id, workflow_id) over workflow
#   lifecycle + llm_call + protocol events sharing that workflow_id.
#   Warm-up workflows excluded (COALESCE(warmup, false) = false). Status is
#   'completed' when a 'completed' (R-08 WorkflowEvent) or
#   'workflow.completed' (router) event exists, else 'failed' when a
#   'failed'/'workflow.failed' exists, else 'unfinished'. duration_ms is
#   (max-min timestamp_ns)/1e6. LEFT JOINs `scores` (ingest_scores) for the
#   R-14 outcome when present.
# - vw_llm_metrics: per (engine_name, workflow_id, agent_name) plus run
#   concurrency from the `runs` metadata table. Percentiles use
#   quantile_cont over SUCCESSFUL calls only; failed calls are counted in
#   num_failed and never enter percentiles.
# - vw_protocol_health: per run_id counts (not flags) of handoffs, retries,
#   ack timeouts, duplicates, escalations, agent errors and system events,
#   with valid_handoff_ratio and escalation_rate.
# - runs: run parameters ingested from config.yaml/environment.json
#   (ingest_run_metadata); concurrency lives here, never on events.
#
# register_views first adds any missing optional columns to events_table so
# views also succeed on tables built by read_json_auto from older runs.

#: Columns views rely on; added with ALTER ... IF NOT EXISTS when absent.
_OPTIONAL_VIEW_COLUMNS: Final[tuple[str, ...]] = (
    "workflow_id",
    "hop_count",
    "valid_schema",
    "warmup",
    "agent_name",
    "engine_name",
    "ttft_ms",
    "latency_ms",
    "tokens_per_second",
    "total_tokens",
    "success",
)

_RUNS_DDL = """CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR,
    engine VARCHAR,
    workflow VARCHAR,
    concurrency INTEGER,
    seed INTEGER,
    mode VARCHAR,
    warmup_count INTEGER,
    git_sha VARCHAR,
    model VARCHAR
)"""

_SCORES_DDL = """CREATE TABLE IF NOT EXISTS scores (
    run_id VARCHAR,
    task_id VARCHAR,
    outcome VARCHAR
)"""


def _pct(column: str, q: float, alias: str) -> str:
    """Successful-only percentile fragment for ``vw_llm_metrics``."""

    return f"quantile_cont(e.{column}, {q}) FILTER (WHERE COALESCE(e.success, true)) AS {alias}, "


def _llm_metrics_sql() -> str:
    parts = [
        "CREATE OR REPLACE VIEW vw_llm_metrics AS ",
        "SELECT ",
        "e.run_id AS run_id, ",
        "e.engine_name AS engine, ",
        "e.workflow_id AS workflow_id, ",
        "e.agent_name AS agent_name, ",
        "r.concurrency AS concurrency, ",
        "COUNT(*) AS num_calls, ",
        "COUNT(*) FILTER (WHERE NOT COALESCE(e.success, true)) AS num_failed, ",
    ]
    for label, column in (
        ("ttft_ms", "ttft_ms"),
        ("latency_ms", "latency_ms"),
        ("tokens_per_second", "tokens_per_second"),
    ):
        for q, tag in ((0.5, "p50"), (0.9, "p90"), (0.95, "p95")):
            parts.append(_pct(column, q, f"{tag}_{label}"))
    parts.extend(
        [
            "SUM(e.total_tokens) AS total_tokens ",
            "FROM events_table e ",
            "LEFT JOIN runs r ON r.run_id = e.run_id ",
            "WHERE e.event_type = 'llm_call' ",
            "GROUP BY e.run_id, e.engine_name, e.workflow_id, e.agent_name, r.concurrency",
        ]
    )
    return "".join(parts)


VIEW_DEFINITIONS: dict[str, str] = {
    "vw_workflow_summary": (
        "CREATE OR REPLACE VIEW vw_workflow_summary AS "
        "SELECT "
        "e.run_id AS run_id, "
        "e.workflow_id AS workflow_id, "
        "MIN(e.timestamp_ns) AS start_ns, "
        "MAX(e.timestamp_ns) AS end_ns, "
        "(MAX(e.timestamp_ns) - MIN(e.timestamp_ns)) / 1000000.0 AS duration_ms, "
        "CASE "
        "WHEN bool_or(e.event_type IN ('completed', 'workflow.completed')) THEN 'completed' "
        "WHEN bool_or(e.event_type IN ('failed', 'workflow.failed')) THEN 'failed' "
        "ELSE 'unfinished' END AS status, "
        "COUNT(*) AS event_count, "
        "MAX(e.hop_count) AS max_hop_count, "
        "COUNT(*) FILTER (WHERE e.event_type = 'llm_call') AS llm_call_count, "
        "s.outcome AS score_outcome "
        "FROM events_table e "
        "LEFT JOIN scores s ON s.run_id = e.run_id AND s.task_id = e.workflow_id "
        "WHERE e.workflow_id IS NOT NULL AND NOT COALESCE(e.warmup, false) "
        "GROUP BY e.run_id, e.workflow_id, s.outcome"
    ),
    "vw_llm_metrics": _llm_metrics_sql(),
    "vw_protocol_health": (
        "CREATE OR REPLACE VIEW vw_protocol_health AS "
        "SELECT "
        "run_id, "
        "COUNT(*) AS total_events, "
        "COUNT(*) FILTER (WHERE event_type LIKE 'handoff.%') AS handoff_count, "
        "COUNT(*) FILTER (WHERE event_type LIKE 'handoff.%' "
        "AND COALESCE(valid_schema, true)) AS valid_handoffs, "
        "COUNT(*) FILTER (WHERE event_type LIKE 'handoff.%' "
        "AND valid_schema = false) AS malformed_handoffs, "
        "COUNT(*) FILTER (WHERE event_type = 'handoff.retry') AS retries, "
        "COUNT(*) FILTER (WHERE event_type = 'handoff.ack_timeout') AS ack_timeouts, "
        "COUNT(*) FILTER (WHERE event_type = 'handoff.duplicate') AS duplicates, "
        "COUNT(*) FILTER (WHERE event_type IN ('workflow.escalated', 'system.escalation')) "
        "AS escalations, "
        "COUNT(*) FILTER (WHERE event_type = 'agent.error') AS agent_errors, "
        "COUNT(*) FILTER (WHERE event_type LIKE 'system.%') AS system_events, "
        "COUNT(*) FILTER (WHERE event_type LIKE 'handoff.%' AND COALESCE(valid_schema, true)) "
        "  * 1.0 / NULLIF(COUNT(*) FILTER (WHERE event_type LIKE 'handoff.%'), 0) "
        "AS valid_handoff_ratio, "
        "COUNT(*) FILTER (WHERE event_type IN ('workflow.escalated', 'system.escalation')) "
        "  * 1.0 / NULLIF(COUNT(*) FILTER (WHERE event_type LIKE 'handoff.%'), 0) "
        "AS escalation_rate "
        "FROM events_table "
        "GROUP BY run_id"
    ),
}


def _ensure_metadata_tables(con: Any) -> None:
    con.execute(_RUNS_DDL)
    con.execute(_SCORES_DDL)


def _ensure_optional_columns(con: Any) -> None:
    for column in _OPTIONAL_VIEW_COLUMNS:
        con.execute(
            f"ALTER TABLE events_table ADD COLUMN IF NOT EXISTS {column} {EVENT_COLUMNS[column]}"
        )


def register_views(con: Any) -> list[str]:
    """Create the analytical views (and metadata tables) on ``con``.

    The connection must already hold ``events_table`` (see
    :func:`run_pipeline`). Views are created with ``CREATE OR REPLACE VIEW``
    so they persist in file-backed databases. Returns the created view
    names (plus ``runs``/``scores`` tables). Raises :class:`PipelineError`
    on any SQL failure.
    """

    try:
        _ensure_metadata_tables(con)
        _ensure_optional_columns(con)
        created: list[str] = []
        for view_name, sql in VIEW_DEFINITIONS.items():
            con.execute(sql)
            created.append(view_name)
        created.extend(["runs", "scores"])
        return created
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001 - surfaced as a typed pipeline error
        raise PipelineError(f"failed to register DuckDB views: {exc}") from exc


def ingest_run_metadata(con: Any, run_dir: str | Path) -> str:
    """Load one run's parameters into the ``runs`` table; return its run_id."""

    import yaml

    run_path = Path(run_dir)
    config: dict[str, Any] = {}
    config_path = run_path / "config.yaml"
    if config_path.is_file():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            config = loaded
    environment: dict[str, Any] = {}
    env_path = run_path / "environment.json"
    if env_path.is_file():
        loaded_env = json.loads(env_path.read_text(encoding="utf-8"))
        if isinstance(loaded_env, dict):
            environment = loaded_env

    run_id = run_path.name
    _ensure_metadata_tables(con)
    con.execute("DELETE FROM runs WHERE run_id = ?", [run_id])
    con.execute(
        "INSERT INTO runs (run_id, engine, workflow, concurrency, seed, mode,"
        " warmup_count, git_sha, model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            run_id,
            config.get("engine"),
            config.get("workflow"),
            config.get("concurrency"),
            config.get("seed"),
            config.get("mode"),
            config.get("warmup_tasks", 0),
            environment.get("git_commit") or environment.get("git_sha"),
            config.get("model"),
        ],
    )
    return run_id


def ingest_scores(con: Any, run_dir: str | Path) -> int:
    """Load a run's ``scores.json`` (R-14) into the ``scores`` table."""

    run_path = Path(run_dir)
    scores_path = run_path / "scores.json"
    if not scores_path.is_file():
        return 0
    payload = json.loads(scores_path.read_text(encoding="utf-8"))
    per_task = payload.get("per_task", {}) if isinstance(payload, dict) else {}
    _ensure_metadata_tables(con)
    con.execute("DELETE FROM scores WHERE run_id = ?", [run_path.name])
    loaded = 0
    for task_id, entry in per_task.items():
        if not isinstance(entry, dict):
            continue
        con.execute(
            "INSERT INTO scores (run_id, task_id, outcome) VALUES (?, ?, ?)",
            [run_path.name, str(task_id), str(entry.get("outcome", ""))],
        )
        loaded += 1
    return loaded

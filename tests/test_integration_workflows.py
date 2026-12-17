"""End-to-end workflow integration against the mock server (R-20 §C).

Runs each workflow through the R-08 composition layer with a real
``UnifiedLLMClient`` talking ASGI to the mock OpenAI server and a real
``AsyncJSONLEventSink`` on disk. No GPU/Docker/network.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from bench.run_config import RunConfig
from bench.run_experiment import run_experiment
from engine.client import UnifiedLLMClient
from engine.mock_server import MockServerConfig, create_app
from telemetry.models import ProtocolEvent, WorkflowEvent, load_events

DATA = Path("data")

_REQUIRED_KEYS = {
    "support_chain": {"decision", "refund_amount", "customer_message"},
    "research_fork_join": {"brief", "key_facts"},
    "bug_fix_loop": {"bug_id", "attempts", "tests_passed", "total_tests"},
}


def _make_factory(clients: list[UnifiedLLMClient]) -> Any:
    app = create_app(MockServerConfig(ttft_ms=0.0, inter_token_delay_ms=0.0))

    def factory(sink: Any, run_id: str) -> UnifiedLLMClient:
        http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        client = UnifiedLLMClient(
            base_url="http://test/v1",
            http_client=http,
            api_key="test",
            model="mock-model",
            event_sink=sink,
            run_id=run_id,
        )
        clients.append(client)
        return client

    return factory


@pytest.mark.parametrize(
    ("workflow", "dataset"),
    [
        ("support_chain", DATA / "support_tickets.jsonl"),
        ("research_fork_join", DATA / "research_topics.jsonl"),
        ("bug_fix_loop", DATA / "bug_reports.jsonl"),
    ],
)
async def test_workflow_against_mock_server(tmp_path: Path, workflow: str, dataset: Path) -> None:
    config = RunConfig.model_validate(
        {
            "workflow": workflow,
            "dataset_path": dataset,
            "output_dir": tmp_path,
            "n_tasks": 2,
            "concurrency": 2,
            "per_workflow_timeout_s": 30.0,
        }
    )
    clients: list[UnifiedLLMClient] = []
    try:
        ctx = await run_experiment(config, llm_factory=_make_factory(clients))
    finally:
        for client in clients:
            await client.aclose()

    import json

    results = [
        json.loads(line) for line in ctx.results_path.read_text().splitlines() if line.strip()
    ]
    assert len(results) == 2
    assert {r["status"] for r in results} <= {"completed", "failed", "timeout"}
    # The mock server samples schema-shaped replies, but sampled tool actions
    # need not be workflow-valid, so tasks may legitimately record `failed`.
    # Whatever the outcome, the pipeline must record it faithfully.
    for record in results:
        if record["status"] == "completed":
            assert _REQUIRED_KEYS[workflow] <= set(record["final_result"].keys())
        else:
            assert record["error"]

    # The produced run directory is scorer-compatible (R-14).
    from bench.scorer import score_run

    report = score_run(ctx.path, dataset, workflow=workflow)
    assert {r["task_id"] for r in results} <= set(report.per_task)

    # Every persisted event parses through the typed models.
    events = load_events(ctx.events_path)
    assert events

    lifecycle: dict[str, list[str]] = {}
    for event in events:
        if isinstance(event, WorkflowEvent):
            lifecycle.setdefault(event.workflow_id, []).append(event.event_type)
    for record in results:
        sequence = lifecycle[record["task_id"]]
        assert sequence[0] == "started"
        assert sequence[-1] in {"completed", "failed"}

    sent_ids = {
        e.message_id
        for e in events
        if isinstance(e, ProtocolEvent) and e.event_type == "handoff.sent"
    }
    received_ids = {
        e.message_id
        for e in events
        if isinstance(e, ProtocolEvent) and e.event_type == "handoff.received"
    }
    assert received_ids <= sent_ids

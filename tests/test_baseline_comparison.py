"""Tests for the No-AHP baseline and comparison runner (R-22)."""

from __future__ import annotations

import asyncio
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import test_run_experiment as rx
import uvicorn

from bench.run_baseline_comparison import run_comparison
from bench.scorer import score_run
from engine.models import LLMResult
from harness.baseline.extractor import extract_decision
from harness.baseline.naive_agents import (
    NaiveSupportChain,
    critical_facts,
    fact_omission_rate,
)
from harness.baseline.naive_router import NaiveRouter
from harness.workflows.support_chain import load_support_tickets
from telemetry.duckdb_pipeline import run_pipeline
from telemetry.models import parse_event

DATA = Path("data/support_tickets.jsonl")
_AMOUNT = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)")
_CUSTOMER = re.compile(r"CUST-\d+")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _facts_in(text: str) -> dict[str, str]:
    found: dict[str, str] = {}
    if m := _CUSTOMER.search(text):
        found["customer"] = m.group(0)
    if m := _AMOUNT.search(text):
        found["amount"] = f"{float(m.group(1)):.2f}"
    if m := _DATE.search(text):
        found["date"] = m.group(0)
    return found


class FakeBaselineLLM:
    """Deterministic free-text fake; ``lossy`` drops facts at billing."""

    def __init__(self, *, lossy: bool = False) -> None:
        self.lossy = lossy

    async def chat(
        self, messages: list[dict[str, Any]], schema: Any = None, temperature: float = 0.0
    ) -> LLMResult:
        await asyncio.sleep(0)
        system = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        body = "\n".join(str(m.get("content", "")) for m in messages)
        facts = _facts_in(body)
        if "ROLE: triage" in system:
            text = (
                f"Hi, {facts.get('customer', 'a customer')} was charged "
                f"${facts.get('amount', '0.00')} on {facts.get('date', 'a recent date')}."
            )
        elif "ROLE: billing" in system:
            if self.lossy:
                text = f"I checked on {facts.get('date', 'that date')} and sorted the decision."
            elif "no_refund" in body:
                text = f"Checked for {facts.get('customer', 'the customer')}: no refund is due."
            elif "decision=refund" in body:
                text = (
                    f"Checked for {facts.get('customer', 'the customer')}: "
                    f"refund of ${facts.get('amount', '0.00')} on "
                    f"{facts.get('date', 'that date')}."
                )
            else:
                text = f"Checked on {facts.get('date', 'that date')}: escalating."
        elif "ROLE: reply" in system:
            if "no refund" in body.lower():
                text = "Sorry, no refund is due on your account."
            elif "escalat" in body.lower():
                text = "I am escalating this to a human specialist."
            else:
                text = (
                    f"We will refund ${facts.get('amount', '0.00')} to "
                    f"{facts.get('customer', 'you')} for the duplicate charge "
                    f"on {facts.get('date', 'that date')}."
                )
        else:
            raise AssertionError(f"unknown role prompt: {system[:80]!r}")
        return LLMResult(text=text)

    async def aclose(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "decision", "amount"),
    [
        ("We will refund $49.00 to your card.", "refund", 49.0),
        ("No refund is due here.", "no_refund", 0.0),
        ("I am escalating this to a human.", "escalate", 0.0),
        ("Refund of 12.50 dollars issued.", "refund", 12.5),
    ],
)
def test_extractor_clear_cases(text: str, decision: str, amount: float) -> None:
    result = extract_decision(text)
    assert result.parseable
    assert result.decision == decision
    assert result.refund_amount == amount


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Thanks for contacting us, anything else?",
        "We will refund you soon.",  # refund without amount (strict)
        "Refund $10 or maybe $20, not sure.",  # contradictory amounts
        "We refund $10. Actually no refund at all.",  # contradictory signals
    ],
)
def test_extractor_unparseable_cases(text: str) -> None:
    result = extract_decision(text)
    assert not result.parseable
    assert result.decision is None


def test_extractor_lenient_variant() -> None:
    result = extract_decision("We will refund you soon.", lenient=True)
    assert result.parseable
    assert result.decision == "refund"
    assert result.refund_amount == 0.0


# ---------------------------------------------------------------------------
# NaiveRouter unit behaviour
# ---------------------------------------------------------------------------


async def test_naive_router_hop_cap_and_records() -> None:
    router = NaiveRouter(hop_cap=1)

    async def echo(text: str) -> str:
        return text.upper()

    router.register("echo", echo)
    reply = await router.send(
        "hello",
        to_agent="echo",
        from_agent="customer",
        conversation_id="c1",
        validity=lambda t: "hell" in t,
    )
    assert reply == "HELLO"
    assert router.handoffs[0].valid_schema is True
    with pytest.raises(RuntimeError, match="hop cap"):
        await router.send(
            "x", to_agent="echo", from_agent="customer", conversation_id="c1", hop_count=2
        )


# ---------------------------------------------------------------------------
# Baseline chain fakes: fact preservation / omission accounting
# ---------------------------------------------------------------------------


async def test_baseline_preserves_facts(tmp_path: Path) -> None:
    ticket = load_support_tickets(DATA)[0]
    chain = NaiveSupportChain(FakeBaselineLLM(), run_id="base-test")
    result = await chain.run_ticket(ticket)

    assert result.status == "completed"
    assert result.matches_ground_truth
    downstream = [h.text for h in result.handoffs if h.from_agent != "customer"]
    assert fact_omission_rate(downstream, ticket) == 0.0
    assert all(h.valid_schema for h in result.handoffs if h.from_agent != "customer")


async def test_baseline_lossy_fake_omission_fraction() -> None:
    ticket = load_support_tickets(DATA)[0]
    chain = NaiveSupportChain(FakeBaselineLLM(lossy=True), run_id="base-test")
    result = await chain.run_ticket(ticket)

    downstream = [h.text for h in result.handoffs if h.from_agent != "customer"]
    facts = critical_facts(ticket)
    # triage text keeps all facts; billing (lossy) keeps only the date, so
    # customer id + amount are missing from 1 of 2 downstream handoffs.
    expected_missing = 2
    expected = expected_missing / (len(downstream) * len(facts))
    assert fact_omission_rate(downstream, ticket) == pytest.approx(expected)
    assert not result.extraction.parseable or not result.matches_ground_truth


# ---------------------------------------------------------------------------
# Comparison runner (all 50 tickets, deterministic fakes, concurrency 5)
# ---------------------------------------------------------------------------


async def test_comparison_all_tickets_deterministic(tmp_path: Path) -> None:
    def factory(sink: Any, run_id: str) -> Any:
        if run_id == "baseline":
            return FakeBaselineLLM()
        return rx._support_fake()  # noqa: SLF001

    comparison = await run_comparison(
        llm_factory=factory,
        dataset_path=DATA,
        output_dir=tmp_path / "cmp1",
        concurrency=5,
    )
    assert comparison["n_tickets"] == 50
    for arm in ("ahp", "baseline"):
        metrics = comparison[arm]
        assert set(metrics) == {
            "valid_handoff_rate",
            "task_completion_rate",
            "decision_accuracy",
            "unparseable_output_count",
            "fact_omission_rate",
        }
    assert comparison["ahp"]["decision_accuracy"] == 1.0
    # 6 of 50 tickets deliberately omit the customer id from the free-text
    # input (requires_customer_lookup): the baseline telephone game loses it
    # and escalates, while AHP triage recovers it from the ticket record.
    # Deterministic fakes -> exactly 44/50 baseline decisions correct.
    assert comparison["baseline"]["decision_accuracy"] == pytest.approx(44 / 50)
    assert comparison["baseline"]["fact_omission_rate"] > 0.0
    assert comparison["ahp"]["task_completion_rate"] == 1.0
    assert comparison["baseline"]["task_completion_rate"] == 1.0

    for key, delta in comparison["deltas"].items():
        assert delta["absolute"] == pytest.approx(
            comparison["ahp"][key] - comparison["baseline"][key]
        )

    # Both run directories validate through R-14 scoring and R-12 ingestion.
    for arm in ("ahp", "baseline"):
        run_dir = tmp_path / "cmp1" / arm
        report = score_run(run_dir, DATA, workflow="support_chain")
        assert len(report.per_task) == 50
        result = run_pipeline(
            run_dir / "events.jsonl",
            parquet_path=tmp_path / f"{arm}.parquet",
            duckdb_path=tmp_path / f"{arm}.duckdb",
        )
        assert result.rows > 0

    # Identical inputs -> identical metrics (timestamps excluded by design).
    comparison2 = await run_comparison(
        llm_factory=factory,
        dataset_path=DATA,
        output_dir=tmp_path / "cmp2",
        concurrency=5,
    )
    assert comparison == comparison2
    assert (tmp_path / "cmp1" / "comparison.json").exists()
    assert (tmp_path / "cmp1" / "comparison.md").exists()
    events = [
        parse_event(line)
        for line in (tmp_path / "cmp1" / "baseline" / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert events


def test_cli_against_mock_server(tmp_path: Path) -> None:
    from engine.mock_server import MockServerConfig, create_app

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    app = create_app(MockServerConfig(ttft_ms=0.0, inter_token_delay_ms=0.0))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "bench.run_baseline_comparison",
                "--output-dir",
                str(tmp_path / "cli-out"),
                "--engine-url",
                f"http://127.0.0.1:{port}/v1",
                "--limit",
                "2",
                "--concurrency",
                "2",
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert completed.returncode == 0, completed.stderr
    payload = json.loads((tmp_path / "cli-out" / "comparison.json").read_text())
    assert payload["n_tickets"] == 2

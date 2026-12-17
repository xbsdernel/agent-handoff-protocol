"""Free-text ("No-AHP") baseline agents for the support workflow (R-22).

Same roles, same tools (fresh seeded SQLite mock + ``assess_refund`` per
ticket) and same LLM client settings as the AHP ``SupportChain`` — the only
independent variable is the protocol: agents exchange colloquial plain text
through :class:`~harness.baseline.naive_router.NaiveRouter` instead of
schema-validated AHP messages with ACKs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from engine.interfaces import LLMClient
from harness.baseline.extractor import ExtractionResult, extract_decision
from harness.baseline.naive_router import NaiveHandoff, NaiveRouter
from harness.tools import SQLiteMockDB
from harness.workflows.support_chain import SupportTicket, assess_refund
from telemetry.interfaces import EventSink
from telemetry.models import WorkflowEvent
from telemetry.safe_emit import safe_emit

TRIAGE_FREE_PROMPT = (
    "ROLE: triage\n"
    "You are a support triage agent. Summarize the customer's issue in plain "
    "conversational text (no JSON, no structured fields). Mention the "
    "customer id, the charge amount and the charge date exactly as given."
)
BILLING_FREE_PROMPT = (
    "ROLE: billing\n"
    "You are a billing agent. In plain conversational text (no JSON), state "
    "what you found and your decision. If refunding, state the exact amount "
    "and the customer id."
)
REPLY_FREE_PROMPT = (
    "ROLE: reply\n"
    "You are a support reply agent. Write the final plain-text answer to the "
    "customer (no JSON). If refunding, state the exact refund amount."
)

_CUSTOMER_RE = re.compile(r"CUST-\d+")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def critical_facts(ticket: SupportTicket) -> list[str]:
    """Ground-truth critical facts a faithful handoff must preserve (R-22 §5)."""

    facts = [ticket.customer_id, f"{ticket.expected_refund_amount:.2f}"]
    for date in _DATE_RE.findall(ticket.input_text):
        if date not in facts:
            facts.append(date)
    return facts


def fact_present(fact: str, text: str) -> bool:
    if fact in text:
        return True
    try:
        wanted = float(fact)
    except ValueError:
        return False
    return any(abs(float(token) - wanted) < 1e-9 for token in _NUMBER_RE.findall(text))


def handoff_contains_all_facts(text: str, ticket: SupportTicket) -> bool:
    """Baseline 'valid handoff': text contains every critical fact."""

    return all(fact_present(fact, text) for fact in critical_facts(ticket))


def fact_omission_rate(texts: list[str], ticket: SupportTicket) -> float:
    """Fraction of (handoff × critical-fact) checks that are absent."""

    facts = critical_facts(ticket)
    if not texts or not facts:
        return 1.0
    missing = sum(1 for text in texts for fact in facts if not fact_present(fact, text))
    return missing / (len(texts) * len(facts))


@dataclass(frozen=True, slots=True)
class NaiveRunResult:
    ticket: SupportTicket
    status: str  # completed | failed
    final_text: str
    extraction: ExtractionResult | None
    handoffs: tuple[NaiveHandoff, ...]
    error: str | None = None

    @property
    def final_result(self) -> dict[str, Any]:
        """Scorer-shaped result (R-14): unparseable replies lack required keys."""

        if self.extraction is None or not self.extraction.parseable:
            return {"unparseable": True, "customer_message": self.final_text}
        facts = self.ticket.ground_truth_facts or {}
        charge_ids = facts.get("expected_charge_ids") or []
        return {
            "decision": self.extraction.decision,
            "refund_amount": self.extraction.refund_amount,
            "customer_message": self.final_text,
            "customer_id": self.ticket.customer_id,
            "duplicate_charge_ids": list(charge_ids),
            "reason": self.extraction.reason,
        }

    @property
    def matches_ground_truth(self) -> bool:
        ext = self.extraction
        return bool(
            ext
            and ext.parseable
            and ext.decision == self.ticket.expected_decision
            and ext.refund_amount is not None
            and abs(ext.refund_amount - self.ticket.expected_refund_amount) <= 0.005
        )


class NaiveSupportChain:
    """Free-text triage -> billing -> reply chain over a :class:`NaiveRouter`."""

    def __init__(
        self,
        llm: LLMClient,
        *,
        event_sink: EventSink | None = None,
        run_id: str = "run",
        lenient_extractor: bool = False,
        hop_cap: int = 10,
    ) -> None:
        self._llm = llm
        self._sink = event_sink
        self.run_id = run_id
        self.lenient_extractor = lenient_extractor
        self.hop_cap = hop_cap

    async def _chat(self, system: str, user: str) -> str:
        result = await self._llm.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        text = getattr(result, "text", "") or ""
        return str(text)

    async def run_ticket(self, ticket: SupportTicket) -> NaiveRunResult:
        conversation_id = f"baseline-{ticket.task_id}"
        if self._sink is not None:
            await safe_emit(
                self._sink,
                WorkflowEvent(
                    event_type="started",
                    run_id=self.run_id,
                    workflow_id=ticket.task_id,
                ),
            )
        db = SQLiteMockDB()
        router = NaiveRouter(event_sink=self._sink, run_id=self.run_id, hop_cap=self.hop_cap)
        checker = lambda text: handoff_contains_all_facts(text, ticket)  # noqa: E731

        async def triage(text: str) -> str:
            return await self._chat(TRIAGE_FREE_PROMPT, text)

        async def billing(text: str) -> str:
            context = text
            match = _CUSTOMER_RE.search(text)
            if match:
                decision = assess_refund(db, match.group(0))
                context += (
                    f"\nTool result: decision={decision.decision} "
                    f"amount=${decision.refund_amount:.2f} customer={match.group(0)}"
                )
            return await self._chat(BILLING_FREE_PROMPT, context)

        async def reply(text: str) -> str:
            return await self._chat(REPLY_FREE_PROMPT, text)

        router.register("triage", triage)
        router.register("billing", billing)
        router.register("reply", reply)

        status = "completed"
        final_text = ""
        extraction: ExtractionResult | None = None
        error: str | None = None
        try:
            text1 = await router.send(
                ticket.input_text,
                to_agent="triage",
                from_agent="customer",
                conversation_id=conversation_id,
                hop_count=0,
                validity=checker,
            )
            text2 = await router.send(
                text1,
                to_agent="billing",
                from_agent="triage",
                conversation_id=conversation_id,
                hop_count=1,
                validity=checker,
            )
            final_text = await router.send(
                text2,
                to_agent="reply",
                from_agent="billing",
                conversation_id=conversation_id,
                hop_count=2,
                validity=checker,
            )
            extraction = extract_decision(final_text, lenient=self.lenient_extractor)
        except Exception as exc:  # noqa: BLE001 - recorded, batch continues
            status = "failed"
            error = str(exc)
        finally:
            db.close()

        if self._sink is not None:
            await safe_emit(
                self._sink,
                WorkflowEvent(
                    event_type="completed" if status == "completed" else "failed",
                    run_id=self.run_id,
                    workflow_id=ticket.task_id,
                    detail="" if status == "completed" else (error or ""),
                ),
            )
        return NaiveRunResult(
            ticket=ticket,
            status=status,
            final_text=final_text,
            extraction=extraction,
            handoffs=tuple(router.handoffs),
            error=error,
        )


__all__ = [
    "BILLING_FREE_PROMPT",
    "REPLY_FREE_PROMPT",
    "TRIAGE_FREE_PROMPT",
    "NaiveRunResult",
    "NaiveSupportChain",
    "critical_facts",
    "fact_omission_rate",
    "fact_present",
    "handoff_contains_all_facts",
]

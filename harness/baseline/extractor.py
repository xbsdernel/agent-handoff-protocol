"""Deterministic decision extraction from free-text baseline replies (R-22).

The baseline's final reply is unconstrained text, so a documented,
rule-based extractor converts it to ``{decision, refund_amount}``:

Strict mode (default)
    * decision signals: refund (unnegated), no-refund (negated), escalate.
      More than one distinct signal => ``unparseable`` (ambiguous).
    * amounts: ``$`` amounts (or ``N dollars``). More than one distinct
      amount => ``unparseable`` (contradictory). A refund decision with
      no amount anywhere => ``unparseable``.
    * empty/whitespace replies => ``unparseable``.

Lenient mode
    First decision signal wins (by position), first amount wins, and a
    refund without an amount yields ``0.0``. Reported sensitivity: run the
    comparison with ``--lenient-extractor`` to see how much the lenient
    variant favors the baseline.

Unparseable outputs are counted (``parseable=False``), never coerced.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_AMOUNT_RE = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)|(\d+(?:\.\d{1,2})?)\s*(?:dollars|usd)\b", re.I)
_REFUND_RE = re.compile(r"\brefund\w*\b", re.I)
_ESCALATE_RE = re.compile(r"\bescalat\w*\b", re.I)
_NEGATIONS = ("no ", "not ", "never ", "won't ", "wont ", "n't ")


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    decision: str | None
    refund_amount: float | None
    parseable: bool
    reason: str


def _unparseable(reason: str) -> ExtractionResult:
    return ExtractionResult(decision=None, refund_amount=None, parseable=False, reason=reason)


def extract_decision(text: str, *, lenient: bool = False) -> ExtractionResult:
    """Convert a free-text final reply into a decision (see module docstring)."""

    if not text or not text.strip():
        return _unparseable("empty reply")

    lowered = text.lower()
    signals: list[tuple[int, str]] = []  # (position, decision)
    for match in _REFUND_RE.finditer(lowered):
        window = lowered[max(0, match.start() - 12) : match.start()]
        decision = "no_refund" if any(neg in window for neg in _NEGATIONS) else "refund"
        signals.append((match.start(), decision))
    for match in _ESCALATE_RE.finditer(lowered):
        signals.append((match.start(), "escalate"))
    signals.sort()

    amounts: list[float] = []
    for match in _AMOUNT_RE.finditer(text):
        raw = match.group(1) or match.group(2)
        amounts.append(round(float(raw), 2))
    distinct_amounts = sorted(set(amounts))

    if not signals:
        return _unparseable("no decision signal found")
    distinct_decisions = {d for _, d in signals}
    if len(distinct_decisions) > 1 and not lenient:
        return _unparseable(f"ambiguous decision signals: {sorted(distinct_decisions)}")
    decision = signals[0][1] if lenient else next(iter(distinct_decisions))

    if len(distinct_amounts) > 1 and not lenient:
        return _unparseable(f"contradictory amounts: {distinct_amounts}")
    if decision == "refund" and not amounts:
        if not lenient:
            return _unparseable("refund decision without any amount")
        return ExtractionResult("refund", 0.0, True, "lenient: amount defaulted to 0.0")
    amount = distinct_amounts[0] if amounts else 0.0
    return ExtractionResult(decision, amount, True, "extracted")


__all__ = ["ExtractionResult", "extract_decision"]

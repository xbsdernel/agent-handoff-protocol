"""No-AHP free-text baseline for the support workflow (R-22)."""

from harness.baseline.extractor import ExtractionResult, extract_decision
from harness.baseline.naive_agents import (
    NaiveRunResult,
    NaiveSupportChain,
    critical_facts,
    fact_omission_rate,
    handoff_contains_all_facts,
)
from harness.baseline.naive_router import NaiveHandoff, NaiveRouter

__all__ = [
    "ExtractionResult",
    "NaiveHandoff",
    "NaiveRouter",
    "NaiveRunResult",
    "NaiveSupportChain",
    "critical_facts",
    "extract_decision",
    "fact_omission_rate",
    "handoff_contains_all_facts",
]

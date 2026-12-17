"""Validated single-run configuration for the composition layer (R-08).

``bench.run_workload`` loads a YAML document into :class:`RunConfig`; the
Pydantic model rejects unknown keys and invalid combinations up front so the
CLI can exit non-zero on bad input before touching the filesystem or an
engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

WorkflowName = Literal["support_chain", "research_fork_join", "bug_fix_loop"]
RunMode = Literal["closed_loop", "open_loop"]


class RunConfig(BaseModel):
    """Configuration for one experiment run (single-run orchestrator, R-08)."""

    model_config = ConfigDict(extra="forbid")

    workflow: WorkflowName
    dataset_path: Path
    engine: str = "mock"
    base_url: str = "http://127.0.0.1:8001/v1"
    model: str = "mock-model"
    mode: RunMode = "closed_loop"
    #: Closed-loop in-flight bound. Ignored in open-loop mode.
    concurrency: int = Field(default=1, ge=1)
    #: Open-loop Poisson arrival rate (tasks/second). Required there.
    arrival_rate: float | None = Field(default=None, gt=0)
    n_tasks: int | None = Field(default=None, ge=1)
    max_tasks: int | None = Field(default=None, ge=1)
    seed: int | None = None
    per_workflow_timeout_s: float = Field(default=60.0, gt=0)
    warmup_tasks: int = Field(default=0, ge=0)
    scrape_engine_metrics: bool = False
    sample_gpu: bool = False
    engine_metrics_url: str | None = None
    output_dir: Path | None = None

    @model_validator(mode="after")
    def _check_mode(self) -> RunConfig:
        if self.mode == "open_loop" and self.arrival_rate is None:
            raise ValueError("arrival_rate is required for open_loop mode")
        if self.mode == "closed_loop" and self.arrival_rate is not None:
            # Tolerate an arrival_rate in YAML for closed-loop runs? No: a
            # silently ignored setting is how configs lie. Reject it.
            raise ValueError("arrival_rate is only valid for open_loop mode")
        return self

    def effective_task_count(self, available: int) -> int:
        """Number of measured tasks to run out of ``available`` dataset rows."""

        count = available if self.n_tasks is None else min(self.n_tasks, available)
        if self.max_tasks is not None:
            count = min(count, self.max_tasks)
        return count


def load_run_config(path: str | Path) -> RunConfig:
    """Load and validate a :class:`RunConfig` from a YAML file."""

    raw: Any = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"run config in {path} must be a YAML mapping")
    return RunConfig.model_validate(raw)


__all__ = ["RunConfig", "RunMode", "WorkflowName", "load_run_config"]

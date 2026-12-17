"""CLI for the single-run composition layer (R-08).

Usage::

    python -m bench.run_workload --config <yaml> \
        [--engine-url URL] [--output-dir DIR] [--workflow NAME] \
        [--model NAME] [--n-tasks N] [--concurrency N]

Flags override the YAML values. Exit code is non-zero only for fatal
infrastructure errors (invalid config, uncreatable run directory, engine
unreachable at start); individual workflow failures/timeouts are recorded in
``results.jsonl`` and still exit 0.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from bench.run_config import RunConfig, load_run_config
from bench.run_experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench.run_workload")
    parser.add_argument("--config", required=True, help="YAML run config")
    parser.add_argument("--engine-url", default=None, help="Override engine base URL")
    parser.add_argument("--output-dir", default=None, help="Override output root dir")
    parser.add_argument("--workflow", default=None, help="Override workflow name")
    parser.add_argument("--model", default=None, help="Override model name")
    parser.add_argument("--n-tasks", type=int, default=None, help="Override measured task count")
    parser.add_argument("--concurrency", type=int, default=None, help="Override concurrency")
    return parser


def apply_overrides(config: RunConfig, args: argparse.Namespace) -> RunConfig:
    updates: dict[str, Any] = {}
    if args.engine_url is not None:
        updates["base_url"] = args.engine_url
    if args.output_dir is not None:
        updates["output_dir"] = Path(args.output_dir)
    if args.workflow is not None:
        updates["workflow"] = args.workflow
    if args.model is not None:
        updates["model"] = args.model
    if args.n_tasks is not None:
        updates["n_tasks"] = args.n_tasks
    if args.concurrency is not None:
        updates["concurrency"] = args.concurrency
    if not updates:
        return config
    return config.model_copy(update=updates)


async def _probe_engine(base_url: str) -> bool:
    """Return True when the engine answers ``GET <base_url>/models``."""

    url = base_url.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(url)
    except Exception:  # noqa: BLE001 - any transport failure means unreachable
        return False
    return response.status_code < 500


async def _amain(args: argparse.Namespace) -> int:
    try:
        config = apply_overrides(load_run_config(args.config), args)
        # Re-validate after overrides (model_copy does not validate).
        config = RunConfig.model_validate(config.model_dump(mode="json"))
    except (OSError, ValueError, ValidationError) as exc:
        print(f"invalid config: {exc}", file=sys.stderr)
        return 2

    if not await _probe_engine(config.base_url):
        print(f"engine unreachable at {config.base_url}", file=sys.stderr)
        return 3

    try:
        ctx = await run_experiment(config)
    except (OSError, ValueError, ValidationError) as exc:
        print(f"fatal run error: {exc}", file=sys.stderr)
        return 4
    print(ctx.path)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())

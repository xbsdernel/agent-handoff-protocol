"""CLI tests for ``bench.run_workload`` (R-08).

The CLI is exercised as a subprocess against a real (loopback) uvicorn
instance of the mock OpenAI server, so the probe, flag overrides and exit
codes are tested exactly as a user runs them. The mock server returns plain
text, so workflow tasks may fail schema validation — the CLI must still exit
0 and record the failures.
"""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import uvicorn
import yaml


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture()
def mock_engine_url() -> Any:
    """Serve the mock OpenAI app on a loopback port for the test's duration."""

    from engine.mock_server import MockServerConfig, create_app

    app = create_app(MockServerConfig(ttft_ms=0.0, inter_token_delay_ms=0.0))
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        import time

        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}/v1"
    server.should_exit = True
    thread.join(timeout=5)


def _write_config(path: Path, **overrides: Any) -> Path:
    values: dict[str, Any] = {
        "workflow": "support_chain",
        "dataset_path": "data/support_tickets.jsonl",
        "engine": "mock",
        "base_url": "http://127.0.0.1:9/v1",
        "model": "mock-model",
        "mode": "closed_loop",
        "concurrency": 2,
        "n_tasks": 2,
        "per_workflow_timeout_s": 10.0,
    }
    values.update(overrides)
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "bench.run_workload", *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_cli_runs_and_exits_zero_despite_task_failures(
    tmp_path: Path, mock_engine_url: str
) -> None:
    out_dir = tmp_path / "yaml-out"
    config = _write_config(tmp_path / "config.yaml", output_dir=str(out_dir))

    result = _run_cli("--config", str(config), "--engine-url", mock_engine_url)

    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in out_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    results = [
        json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines() if line
    ]
    assert len(results) == 2
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "telemetry_health.json").exists()
    assert (run_dir / "events.jsonl").exists()


def test_cli_output_dir_flag_overrides_yaml(tmp_path: Path, mock_engine_url: str) -> None:
    yaml_out = tmp_path / "yaml-out"
    flag_out = tmp_path / "flag-out"
    config = _write_config(tmp_path / "config.yaml", output_dir=str(yaml_out))

    result = _run_cli(
        "--config",
        str(config),
        "--engine-url",
        mock_engine_url,
        "--output-dir",
        str(flag_out),
    )

    assert result.returncode == 0, result.stderr
    assert flag_out.exists()
    assert not yaml_out.exists()


def test_cli_invalid_config_exits_nonzero(tmp_path: Path) -> None:
    config = _write_config(tmp_path / "config.yaml", workflow="nonsense")

    result = _run_cli("--config", str(config))

    assert result.returncode != 0
    assert "invalid config" in result.stderr


def test_cli_unreachable_engine_exits_nonzero(tmp_path: Path) -> None:
    config = _write_config(tmp_path / "config.yaml")  # base_url points at port 9 (closed)

    result = _run_cli("--config", str(config))

    assert result.returncode != 0
    assert "unreachable" in result.stderr

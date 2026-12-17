"""Tests for the engine Prometheus scraper (R-09).

Uses a loopback ``http.server`` on an ephemeral port; no external network,
GPU or real engine is required.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from telemetry.engine_scraper import EngineScraper, _parse_prometheus_text
from telemetry.models import EngineMetricsEvent, parse_event
from telemetry.sink import AsyncJSONLEventSink

LABELLED = (
    'vllm:num_requests_running{model_name="Qwen/Qwen2.5-7B-Instruct"} 3.0\n'
    'vllm:num_requests_waiting{model_name="x"} 1.0\n'
    'vllm:gpu_cache_usage_factor{model_name="x"} 0.42\n'
)


class _Handler(BaseHTTPRequestHandler):
    body = LABELLED.encode()
    status = 200
    delay_s = 0.0

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.delay_s:
            time.sleep(self.delay_s)
        self.send_response(self.status)
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args: Any) -> None:
        pass


@contextmanager
def _server(body: bytes = LABELLED.encode(), status: int = 200, delay_s: float = 0.0):
    handler = type("H", (_Handler,), {"body": body, "status": status, "delay_s": delay_s})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/metrics"
    finally:
        server.shutdown()
        thread.join(timeout=5)


def _sink(tmp_path: Path) -> AsyncJSONLEventSink:
    return AsyncJSONLEventSink(tmp_path / "engine_metrics.jsonl", run_id="run-1")


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def test_parse_labelled_samples() -> None:
    result = _parse_prometheus_text(LABELLED)
    assert result == {
        "num_requests_running": 3.0,
        "num_requests_waiting": 1.0,
        "kv_cache_usage": 0.42,
    }


def test_parse_escaped_label_values() -> None:
    text = (
        'vllm:num_requests_running{model_name="Qwen \\"big\\", {v2} model"} 7.0\n'
        'vllm:num_requests_waiting{model_name="a,b c"} 2.0\n'
    )
    result = _parse_prometheus_text(text)
    assert result == {"num_requests_running": 7.0, "num_requests_waiting": 2.0}


def test_parse_nan_inf_and_timestamps() -> None:
    text = (
        "vllm:num_requests_running NaN 1710000000000\n"
        "vllm:num_requests_waiting +Inf\n"
        'vllm:gpu_cache_usage_factor{model_name="x"} 0.5 1710000000000\n'
        "# HELP vllm:num_requests_running ignored\n"
        "garbage line without value\n"
        "vllm:unknown_metric 9.0\n"
    )
    result = _parse_prometheus_text(text)
    assert result["num_requests_running"] != result["num_requests_running"]  # NaN
    assert result["num_requests_waiting"] == float("inf")
    assert result["kv_cache_usage"] == 0.5
    assert len(result) == 3


def test_multi_series_aggregation() -> None:
    text = (
        'vllm:num_requests_running{model_name="a"} 1.0\n'
        'vllm:num_requests_running{model_name="b"} 2.0\n'
        'vllm:gpu_cache_usage_factor{model_name="a"} 0.3\n'
        'vllm:gpu_cache_usage_factor{model_name="b"} 0.8\n'
    )
    result = _parse_prometheus_text(text)
    # Counts sum; ratios take max (documented rule).
    assert result["num_requests_running"] == 3.0
    assert result["kv_cache_usage"] == 0.8


def test_parse_with_custom_metric_map() -> None:
    text = 'sglang:prefix_cache_hit_rate{model="m"} 0.9\n'
    assert _parse_prometheus_text(text) == {}
    result = _parse_prometheus_text(
        text, metric_map={"prefix_cache_hit_rate": "sglang:prefix_cache_hit_rate"}
    )
    assert result == {"prefix_cache_hit_rate": 0.9}


# ---------------------------------------------------------------------------
# Scraping against a loopback server
# ---------------------------------------------------------------------------


async def test_scrape_emits_typed_event(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    with _server() as url:
        scraper = EngineScraper(sink, url)
        await scraper._scrape_one()
    await sink.aclose()

    events = [parse_event(line) for line in sink.path.read_text().splitlines() if line.strip()]
    assert len(events) == 1
    assert isinstance(events[0], EngineMetricsEvent)
    assert events[0].engine_name == "vllm"
    assert events[0].num_requests_running == 3.0
    assert events[0].num_requests_waiting == 1.0
    assert events[0].kv_cache_usage == 0.42
    assert scraper.stats() == {"scrapes": 1, "failures": 0, "invalid_events": 0}


async def test_event_roundtrip_through_parse_event(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    with _server() as url:
        scraper = EngineScraper(sink, url, engine_name="vllm")
        await scraper.start()
        await asyncio.sleep(2.5)
        await scraper.stop()
    await sink.aclose()

    lines = [line for line in sink.path.read_text().splitlines() if line.strip()]
    assert len(lines) >= 2
    events = [parse_event(line) for line in lines]
    assert all(isinstance(e, EngineMetricsEvent) for e in events)
    assert all(e.num_requests_running == 3.0 for e in events)


async def test_slow_endpoint_does_not_block_event_loop(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    lags: list[float] = []

    async def ticker() -> None:
        while True:
            start = time.monotonic()
            await asyncio.sleep(0.05)
            lags.append(time.monotonic() - start - 0.05)

    with _server(delay_s=3.0) as url:
        scraper = EngineScraper(sink, url, interval=0.2)
        tick_task = asyncio.create_task(ticker())
        await scraper.start()
        await asyncio.sleep(1.0)
        await scraper.stop()
        tick_task.cancel()
        await asyncio.gather(tick_task, return_exceptions=True)
    await sink.aclose()

    assert lags, "ticker never ran"
    assert max(lags) < 0.05


async def test_stop_cancels_inflight_request(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    before = asyncio.all_tasks()
    with _server(delay_s=3.0) as url:
        scraper = EngineScraper(sink, url, interval=0.2)
        await scraper.start()
        await asyncio.sleep(0.3)
        start = time.monotonic()
        await scraper.stop()
        elapsed = time.monotonic() - start
    await sink.aclose()

    assert elapsed < 0.3
    assert asyncio.all_tasks() == before


async def test_failure_modes_are_counted_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    modes: list[tuple[str, Any]] = []

    with _server(status=500) as url_500:
        modes.append(("http500", url_500))
    with _server(body=b"this is not prometheus\n") as url_garbage:
        modes.append(("garbage", url_garbage))
    modes.append(("refused", "http://127.0.0.1:9/metrics"))

    for name, url in modes:
        sink = _sink(tmp_path / name)
        scraper = EngineScraper(sink, url, interval=0.1, fetch_timeout_s=1.0)
        iterations = {"count": 0}

        async def stop_after_two(_delay: float, _s=scraper, _i=iterations) -> None:
            _i["count"] += 1
            if _i["count"] >= 2:
                _s._running = False

        monkeypatch.setattr("telemetry.engine_scraper.asyncio.sleep", stop_after_two)
        scraper._running = True
        with caplog.at_level(logging.WARNING, logger="telemetry.engine_scraper"):
            await scraper._run_loop()
        await sink.aclose()

        stats = scraper.stats()
        assert stats["scrapes"] == 2, name
        assert stats["failures"] == 2, name
        assert stats["invalid_events"] == 0, name

    warnings = [
        r
        for r in caplog.records
        if r.name == "telemetry.engine_scraper" and r.levelno == logging.WARNING
    ]
    # One warning per distinct failure kind, not per scrape.
    assert 1 <= len(warnings) <= 3

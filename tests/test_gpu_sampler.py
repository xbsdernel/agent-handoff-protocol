"""Tests for the NVML GPU sampler (R-11) using an injected fake NVML."""

from __future__ import annotations

import asyncio
import logging
import sys
import time
import types
from pathlib import Path
from typing import Any

import pytest

from telemetry.gpu_sampler import GPUSampler
from telemetry.models import GPUMetricsEvent, parse_event
from telemetry.sink import AsyncJSONLEventSink

GIB = 1024**3


def _fake_nvml(
    *,
    devices: int = 1,
    with_optional: bool = True,
    init_calls: list[int] | None = None,
    shutdown_calls: list[int] | None = None,
) -> types.ModuleType:
    fake = types.ModuleType("pynvml")

    def nvml_init() -> None:
        if init_calls is not None:
            init_calls.append(1)

    def nvml_shutdown() -> None:
        if shutdown_calls is not None:
            shutdown_calls.append(1)

    fake.nvmlInit = nvml_init  # type: ignore[attr-defined]
    fake.nvmlShutdown = nvml_shutdown  # type: ignore[attr-defined]
    fake.nvmlDeviceGetCount = lambda: devices  # type: ignore[attr-defined]
    fake.nvmlDeviceGetHandleByIndex = lambda i: i  # type: ignore[attr-defined]
    fake.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(  # type: ignore[attr-defined]
        used=8 * GIB, total=24 * GIB
    )
    fake.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=77)  # type: ignore[attr-defined]
    if with_optional:
        fake.nvmlDeviceGetTemperature = lambda h, t: 55  # type: ignore[attr-defined]
        fake.nvmlDeviceGetPowerUsage = lambda h: 150_000  # type: ignore[attr-defined]
    return fake


def _sink(tmp_path: Path) -> AsyncJSONLEventSink:
    return AsyncJSONLEventSink(tmp_path / "gpu_metrics.jsonl", run_id="run-1")


def _events(sink: AsyncJSONLEventSink) -> list[Any]:
    return [parse_event(line) for line in sink.path.read_text().splitlines() if line.strip()]


async def test_emits_typed_events_with_fake_nvml(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    sampler = GPUSampler(sink, interval=0.1, nvml_module=_fake_nvml())
    await sampler.start()
    assert sampler.available is True
    await asyncio.sleep(0.6)
    await sampler.stop()
    await sink.aclose()

    events = _events(sink)
    assert len(events) >= 4
    assert all(isinstance(e, GPUMetricsEvent) for e in events)
    assert sampler.stats()["failures"] == 0
    assert sampler.stats()["invalid_events"] == 0


async def test_unit_conversion(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    sampler = GPUSampler(sink, interval=0.1, nvml_module=_fake_nvml())
    await sampler.start()
    reading = sampler._read_device(0)
    await sampler.stop()
    await sink.aclose()

    # 8 GiB used / 24 GiB total, reported both as bytes and as MiB.
    assert reading["memory_used_bytes"] == 8 * GIB
    assert reading["memory_total_bytes"] == 24 * GIB
    assert reading["memory_used_mib"] == 8192.0
    assert reading["memory_total_mib"] == 24576.0
    assert reading["utilization_percent"] == 77.0
    assert reading["temperature_c"] == 55.0
    assert reading["power_w"] == 150.0


async def test_multi_gpu(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    sampler = GPUSampler(sink, interval=0.1, nvml_module=_fake_nvml(devices=2))
    await sampler.start()
    await sampler._sample_one()
    await sampler.stop()
    await sink.aclose()

    events = _events(sink)
    assert len(events) == 2
    assert {e.device_index for e in events} == {0, 1}


async def test_explicit_device_subset(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    sampler = GPUSampler(sink, interval=0.1, devices=[1], nvml_module=_fake_nvml(devices=2))
    await sampler.start()
    await sampler._sample_one()
    await sampler.stop()
    await sink.aclose()

    events = _events(sink)
    assert [e.device_index for e in events] == [1]


async def test_unavailable_nvml_is_inert_and_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setitem(sys.modules, "pynvml", None)
    sink = _sink(tmp_path)
    sampler = GPUSampler(sink, interval=0.1)

    with caplog.at_level(logging.WARNING, logger="telemetry.gpu_sampler"):
        await sampler.start()
        await sampler.stop()  # must not raise

    assert sampler.available is False
    assert sampler.stats()["available"] is False
    warnings = [
        r
        for r in caplog.records
        if r.name == "telemetry.gpu_sampler" and r.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "not available" in warnings[0].getMessage()
    await sink.aclose()


async def test_stop_is_prompt(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    before = asyncio.all_tasks()
    sampler = GPUSampler(sink, interval=5.0, nvml_module=_fake_nvml())
    await sampler.start()
    await asyncio.sleep(0.1)
    start = time.monotonic()
    await sampler.stop()
    elapsed = time.monotonic() - start
    await sink.aclose()

    assert elapsed < 0.3
    assert asyncio.all_tasks() == before


async def test_nvml_error_for_optional_metric_degrades(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    fake = _fake_nvml(with_optional=False)
    sampler = GPUSampler(sink, interval=0.1, nvml_module=fake)
    await sampler.start()
    await sampler._sample_one()
    await sampler.stop()
    await sink.aclose()

    events = _events(sink)
    assert len(events) == 1
    assert events[0].temperature_c is None
    assert events[0].power_w is None
    assert sampler.stats()["failures"] == 0


async def test_event_roundtrip(tmp_path: Path) -> None:
    sink = _sink(tmp_path)
    sampler = GPUSampler(sink, interval=0.1, nvml_module=_fake_nvml())
    await sampler.start()
    await sampler._sample_one()
    await sampler.stop()
    await sink.aclose()

    lines = sink.path.read_text().splitlines()
    assert len(lines) == 1
    event = parse_event(lines[0])
    assert isinstance(event, GPUMetricsEvent)
    assert event.memory_used_mib == 8192.0
    assert event.utilization_percent == 77.0


async def test_init_and_shutdown_called_once_per_cycle(tmp_path: Path) -> None:
    init_calls: list[int] = []
    shutdown_calls: list[int] = []
    sink = _sink(tmp_path)
    sampler = GPUSampler(
        sink,
        interval=0.1,
        nvml_module=_fake_nvml(init_calls=init_calls, shutdown_calls=shutdown_calls),
    )
    await sampler.start()
    await sampler.start()  # no-op while running
    await sampler.stop()
    await sampler.stop()  # second stop must not shut down again
    await sink.aclose()

    assert len(init_calls) == 1
    assert len(shutdown_calls) == 1

"""Async NVML GPU sampler (R-11).

Background task that samples NVML (default 2 Hz) for every visible GPU and
emits one typed :class:`~telemetry.models.GPUMetricsEvent` per device per
tick to the run's ``gpu_metrics.jsonl`` sink.

Units: NVML reports memory in **bytes**; events carry both the raw bytes
(``memory_*_bytes``) and the derived MiB values (``memory_*_mib`` =
bytes / 1048576). Utilization is a percent; temperature is °C and power is
watts (NVML reports milliwatts, converted here). Optional metrics
(temperature/power) degrade to ``None`` when NVML does not support them.

Devices: by default all visible devices; pass ``devices=[0, 2]`` to sample
a subset. If NVML/`pynvml` is unavailable the sampler is inert:
``available`` is ``False``, one WARNING is logged, and ``start()``/``stop()``
are safe no-ops. ``nvmlInit`` runs once per start cycle and
``nvmlShutdown`` once per stop; ``stop()`` cancels promptly instead of
sleeping out the interval. NVML reads run via ``asyncio.to_thread``.

Failure policy (R-07): sampling failures are counted and logged once per
kind at WARNING; malformed events/programming errors are logged at ERROR
and counted as ``invalid_events``. Nothing is silently swallowed and the
sampler never raises into the run.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from collections.abc import Iterable
from typing import Any

from telemetry.models import GPUMetricsEvent
from telemetry.safe_emit import record_invalid_event, safe_emit
from telemetry.sink import AsyncJSONLEventSink

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_NVML_TEMPERATURE_GPU = 0


def _resolve_nvml(injected: Any) -> Any | None:
    """Return the NVML module: injected, else imported ``pynvml``, else None."""

    if injected is not None:
        return injected
    try:
        return importlib.import_module("pynvml")
    except Exception:  # noqa: BLE001 - unavailable NVML is a normal CPU-only case
        return None


class GPUSampler:
    """Background GPU metric sampler using NVML (``pynvml``).

    Parameters
    ----------
    sink:
        Sink wired to the run's ``gpu_metrics.jsonl``
        (:meth:`telemetry.run_context.RunContext.gpu_metrics_sink`).
    interval:
        Seconds between samples (default 0.5 = 2 Hz).
    devices:
        ``None``/``"all"`` for every visible device, or an iterable of
        device indices.
    nvml_module:
        Optional injected NVML module (tests pass a fake). ``None`` imports
        the real ``pynvml``.
    """

    def __init__(
        self,
        sink: AsyncJSONLEventSink,
        interval: float = 0.5,
        *,
        devices: Iterable[int] | str | None = None,
        nvml_module: Any = None,
    ) -> None:
        self.sink = sink
        self.interval = interval
        self._devices_arg = devices
        self._devices: list[int] = [0]
        self._nvml_injected = nvml_module
        self._nvml: Any = None
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._initialised = False
        self._shutdown_done = False
        self._available = False
        self._samples = 0
        self._failures = 0
        self._invalid_events = 0
        self._warned: set[str] = set()

    @property
    def available(self) -> bool:
        """True when NVML initialised successfully and the sampler is live."""

        return self._available

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Resolve/init NVML (once) and launch the sampling task."""
        if self._running:
            return
        self._nvml = _resolve_nvml(self._nvml_injected)
        if self._nvml is None:
            self._available = False
            self._warn_once("unavailable", "GPU sampler disabled: pynvml not available")
            return
        if not self._initialised:
            try:
                self._nvml.nvmlInit()
            except Exception as exc:  # noqa: BLE001 - init failure is non-fatal
                self._available = False
                self._warn_once("init", f"GPU sampler disabled: nvmlInit failed: {exc}")
                return
            self._initialised = True
            self._shutdown_done = False
        self._devices = self._resolve_devices()
        self._available = True
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="gpu-sampler")

    async def stop(self) -> None:
        """Cancel sampling promptly, then shut NVML down (once)."""
        self._running = False
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        self._running = False
        self._available = False
        if self._initialised and not self._shutdown_done:
            self._shutdown_done = True
            self._initialised = False
            nvml = self._nvml if self._nvml is not None else _resolve_nvml(self._nvml_injected)
            try:
                if nvml is not None:
                    nvml.nvmlShutdown()
            except Exception as exc:  # noqa: BLE001 - cleanup, but visible (R-07)
                logger.warning("GPU sampler shutdown failed: %s", exc)

    def stats(self) -> dict[str, Any]:
        """Return sample/failure/invalid counters plus availability."""

        return {
            "samples": self._samples,
            "failures": self._failures,
            "invalid_events": self._invalid_events,
            "available": self._available,
            "devices": list(self._devices),
        }

    # -- internals -----------------------------------------------------------

    def _resolve_devices(self) -> list[int]:
        if isinstance(self._devices_arg, str):
            wanted = None  # "all"
        elif self._devices_arg is None:
            wanted = None
        else:
            wanted = [int(i) for i in self._devices_arg]
        if wanted is not None:
            return wanted
        try:
            count = int(self._nvml.nvmlDeviceGetCount())
        except Exception:  # noqa: BLE001 - fall back to device 0
            logger.debug("nvmlDeviceGetCount failed; sampling device 0 only")
            return [0]
        return list(range(count)) if count > 0 else [0]

    async def _run_loop(self) -> None:
        """Sample every ``interval`` seconds while running."""
        while self._running:
            try:
                await self._sample_one()
            except asyncio.CancelledError:
                raise
            except (OSError, RuntimeError) as exc:
                self._record_failure(exc)
            except Exception as exc:  # noqa: BLE001 - log, count, keep running
                record_invalid_event(self.sink, exc)
                self._invalid_events += 1
            await asyncio.sleep(self.interval)

    def _read_all_devices(self) -> list[dict[str, Any]]:
        return [self._read_device(index) for index in self._devices]

    def _read_device(self, index: int) -> dict[str, Any]:
        """Read one device's metrics (sync NVML; call via ``to_thread``)."""
        nvml = self._nvml
        if nvml is None:
            raise RuntimeError("NVML not initialised")
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        memory = nvml.nvmlDeviceGetMemoryInfo(handle)
        util = nvml.nvmlDeviceGetUtilizationRates(handle)
        used = int(memory.used)
        total = int(memory.total)
        return {
            "device_index": index,
            "memory_used_bytes": used,
            "memory_total_bytes": total,
            "memory_used_mib": used / _MIB,
            "memory_total_mib": total / _MIB,
            "utilization_percent": float(util.gpu),
            "temperature_c": self._optional_temperature(handle),
            "power_w": self._optional_power(handle),
        }

    def _optional_temperature(self, handle: Any) -> float | None:
        try:
            return float(self._nvml.nvmlDeviceGetTemperature(handle, _NVML_TEMPERATURE_GPU))
        except Exception:  # noqa: BLE001 - optional metric; degrades to None
            logger.debug("GPU temperature unavailable", exc_info=True)
            return None

    def _optional_power(self, handle: Any) -> float | None:
        try:
            return float(self._nvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
        except Exception:  # noqa: BLE001 - optional metric; degrades to None
            logger.debug("GPU power unavailable", exc_info=True)
            return None

    async def _sample_one(self) -> None:
        """One sampling tick: read all devices, emit one event per device."""
        self._samples += 1
        try:
            readings = await asyncio.to_thread(self._read_all_devices)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - hardware/sampling failure
            self._record_failure(exc)
            return

        for reading in readings:
            try:
                event = GPUMetricsEvent(run_id=self.sink.run_id, **reading)
            except Exception as exc:  # noqa: BLE001 - a malformed event is a bug
                record_invalid_event(self.sink, exc)
                self._invalid_events += 1
                continue
            try:
                await safe_emit(self.sink, event)
            except Exception:  # noqa: BLE001 - safe_emit already logged and counted
                self._invalid_events += 1

    def _record_failure(self, exc: BaseException) -> None:
        self._failures += 1
        self._warn_once(f"failure:{type(exc).__name__}", f"GPU sampler failed: {exc}")

    def _warn_once(self, kind: str, message: str) -> None:
        if kind in self._warned:
            return
        self._warned.add(kind)
        logger.warning("%s", message)

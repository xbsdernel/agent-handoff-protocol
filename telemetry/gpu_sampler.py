"""Async NVML GPU sampler (Issue #18).

Background task that samples ``pynvml`` at 2 Hz during active runs and
appends time-series points to ``gpu_metrics.jsonl``.

If ``pynvml`` is unavailable (CPU-only host) or cannot be initialised, the
sampler gracefully disables itself and logs a diagnostic message — it never
throws an exception that would break the experiment run.

Failure policy (R-07): sampling/hardware failures are logged at ``WARNING``
(rate-limited) and counted; malformed events or other programming errors are
logged at ``ERROR`` with a traceback and counted as ``invalid_events``.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
from typing import Any

from telemetry.models import ProtocolEvent
from telemetry.safe_emit import record_invalid_event, safe_emit
from telemetry.sink import AsyncJSONLEventSink

logger = logging.getLogger(__name__)

_PNVML_AVAILABLE = importlib.util.find_spec("pynvml") is not None


# ---------------------------------------------------------------------------
# Helper: initialise pynvml once (lazy, process-global)
# ---------------------------------------------------------------------------


def _init_pynvml() -> bool:
    """Initialise pynvml if available; return True on success."""
    if not _PNVML_AVAILABLE:
        return False
    try:
        import pynvml as _pv  # type: ignore[assignment]

        _pv.nvmlInit()
        return True
    except Exception:  # noqa: BLE001 - initialisation failure is non-fatal
        logger.debug("pynvml init failed")
        return False


# ---------------------------------------------------------------------------
# GPUSampler
# ---------------------------------------------------------------------------


class GPUSampler:
    """Background GPU metric sampler using ``pynvml``.

    Emits a ``ProtocolEvent(event_type="gpu.metrics")`` every ``1/2`` second.
    If pynvml is unavailable or initialisation fails, the sampler quietly
    stops and logs a debug message.
    """

    def __init__(
        self,
        sink: AsyncJSONLEventSink,
        interval: float = 0.5,  # 2 Hz
    ) -> None:
        self.sink = sink
        self.interval = interval
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._initialised = False
        self._samples = 0
        self._failures = 0
        self._invalid_events = 0
        self._warned: set[str] = set()

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Initialise pynvml and launch the sampling task."""
        if self._running:
            return
        # Try to initialise pynvml; if it fails, stop gracefully.
        if not _init_pynvml():
            logger.debug("GPU sampler disabled: pynvml not available or init failed")
            return

        self._initialised = True
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="gpu-sampler")

    async def stop(self) -> None:
        """Signal the task to stop and wait for exit."""
        self._running = False
        if self._task is not None:
            await self._task
            self._task = None
        self._running = False
        if self._initialised:
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup, but visible
                logger.warning("GPU sampler shutdown failed: %s", exc)

    def stats(self) -> dict[str, int]:
        """Return sample/failure/invalid-event counters for health reporting."""

        return {
            "samples": self._samples,
            "failures": self._failures,
            "invalid_events": self._invalid_events,
        }

    # -- internals -----------------------------------------------------------

    async def _run_loop(self) -> None:
        """Sample GPU metrics every ``self.interval`` seconds while running."""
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

    def _read_nvml(self) -> dict[str, Any]:
        """Read the current pynvml metrics; returns a dict keyed by metric name."""
        import pynvml

        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)

        return {
            "gpu_memory_used_mb": memory_info.used,
            "gpu_memory_total_mb": memory_info.total,
            "gpu_utilization_percent": util.gpu,
        }

    async def _sample_one(self) -> None:
        """One sampling tick: read NVML, build event, emit via sink."""
        self._samples += 1
        try:
            metrics = self._read_nvml()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - hardware/sampling failure
            self._record_failure(exc)
            return

        event_dict: dict[str, Any] = {
            "timestamp_ns": __import__("time").time_ns(),
            "concurrency": self.sink.run_id if hasattr(self.sink, "run_id") else "unknown",
        }
        metrics.update(event_dict)

        try:
            event = ProtocolEvent(
                event_type="gpu.metrics",
                run_id=self.sink.run_id,
                **metrics,
            )
        except Exception as exc:  # noqa: BLE001 - a malformed event is a bug
            record_invalid_event(self.sink, exc)
            self._invalid_events += 1
            return

        try:
            await safe_emit(self.sink, event)
        except Exception:  # noqa: BLE001 - safe_emit already logged and counted
            self._invalid_events += 1

    def _record_failure(self, exc: BaseException) -> None:
        self._failures += 1
        key = f"failure:{type(exc).__name__}"
        if key in self._warned:
            return
        self._warned.add(key)
        logger.warning("GPU sampler failed: %s", exc)

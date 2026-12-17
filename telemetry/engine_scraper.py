"""Async engine Prometheus metrics scraper (Issue #18).

Periodically polls the engine's Prometheus /metrics endpoint at 1 Hz during
active runs, parses the Prometheus text format, and appends time-series
points to ``engine_metrics.jsonl``.

Failure policy (R-07): network/hardware failures are logged at ``WARNING``
(rate-limited) and counted; malformed events or other programming errors are
logged at ``ERROR`` with a traceback, counted as ``invalid_events`` and never
silently swallowed. The scraper itself never raises into the run.

Depends on Issue #17 (shared telemetry models & async JSONL sink).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from telemetry.models import ProtocolEvent
from telemetry.safe_emit import record_invalid_event, safe_emit
from telemetry.sink import AsyncJSONLEventSink

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prometheus text-format parsing
# ---------------------------------------------------------------------------

_PROMETHEUS_GAUGES: tuple[str, ...] = (
    "vllm:num_requests_waiting",
    "vllm:num_requests_running",
    "vllm:gpu_cache_usage_factor",
    "sglang:prefix_cache_hit_rate",
)


def _parse_prometheus_text(text: str) -> dict[str, float]:
    """Parse a Prometheus text-format dump into a dict of gauge values.

    Returns only the metrics listed in ``_PROMETHEUS_GAUGES``. A malformed
    sample value is skipped (per line) rather than aborting the whole dump.
    """
    result: dict[str, float] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Prometheus format: metric{labels} value [timestamp]
        # We strip labels and just keep the bare metric name + value
        parts = line.split()
        if len(parts) < 2:
            continue
        metric_name = parts[0].rstrip("{").rstrip("}")
        if metric_name not in _PROMETHEUS_GAUGES:
            continue
        try:
            result[metric_name] = float(parts[1])
        except ValueError:
            continue
    return result


# ---------------------------------------------------------------------------
# EngineScraper
# ---------------------------------------------------------------------------


class EngineScraper:
    """Background scraper that polls an engine's Prometheus /metrics endpoint.

    Parameters
    ----------
    sink:
        AsyncJSONLEventSink wired to the run's ``engine_metrics.jsonl``.
    url:
        Prometheus ``/metrics`` endpoint base URL (e.g. ``http://127.0.0.1:8000/v1/metrics``).
    concurrency:
        Identifier for the concurrent load (used as a label in the event).
    """

    def __init__(
        self,
        sink: AsyncJSONLEventSink,
        url: str,
        concurrency: str = "unknown",
    ) -> None:
        self.sink = sink
        self.url = url
        self.concurrency = concurrency
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self._scrapes = 0
        self._failures = 0
        self._invalid_events = 0
        self._warned: set[str] = set()

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Launch the periodic polling task."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="engine-scraper")

    async def stop(self) -> None:
        """Signal the task to stop and wait for it to exit."""
        self._running = False
        if self._task is not None:
            await self._task
            self._task = None
        self._running = False

    def stats(self) -> dict[str, int]:
        """Return scrape/failure/invalid-event counters for health reporting."""

        return {
            "scrapes": self._scrapes,
            "failures": self._failures,
            "invalid_events": self._invalid_events,
        }

    # -- internals -----------------------------------------------------------

    async def _run_loop(self) -> None:
        """Poll ``/metrics`` every second while ``_running`` is True."""
        while self._running:
            try:
                await self._scrape_one()
            except asyncio.CancelledError:
                raise
            except (OSError, TimeoutError) as exc:
                self._record_failure(exc)
            except Exception as exc:  # noqa: BLE001 - log, count, keep running
                record_invalid_event(self.sink, exc)
                self._invalid_events += 1
            await asyncio.sleep(1.0)

    async def _scrape_one(self) -> None:
        """Fetch ``/metrics``, parse, and emit one event."""
        self._scrapes += 1
        body = self._fetch()

        gauges = _parse_prometheus_text(body)
        if not gauges:
            return

        # Build a compact event dict; we reuse the shared sink to write JSONL.
        event_dict: dict[str, Any] = {
            "concurrency": self.concurrency,
            "timestamp_ns": __import__("time").time_ns(),
            **gauges,
        }

        try:
            event = ProtocolEvent(
                event_type="engine.metrics",
                run_id=self.sink.run_id,
                **event_dict,
            )
        except Exception as exc:  # noqa: BLE001 - a malformed event is a bug
            record_invalid_event(self.sink, exc)
            self._invalid_events += 1
            return

        try:
            await safe_emit(self.sink, event)
        except Exception:  # noqa: BLE001 - safe_emit already logged and counted
            self._invalid_events += 1

    def _fetch(self) -> str:
        """Fetch the metrics body; network errors propagate to the loop."""
        import urllib.request

        req = urllib.request.Request(self.url)
        # Add a simple user-agent so simple servers don't 403 us
        req.add_header("User-Agent", "ahp-telemeta-1.0")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def _record_failure(self, exc: BaseException) -> None:
        self._failures += 1
        key = f"failure:{type(exc).__name__}"
        if key in self._warned:
            return
        self._warned.add(key)
        logger.warning("engine scraper failed: %s", exc)


# ---------------------------------------------------------------------------
# Convenience helper: launch scraper from a RunContext
# ---------------------------------------------------------------------------


async def launch_engine_scraper(
    ctx: Any,
    *,
    url: str = "http://127.0.0.1:8000/v1/metrics",
    concurrency: str = "run-1",
) -> tuple:
    """Start an ``EngineScraper`` tied to ``ctx``'s metric sink.

    Returns ``(scraper, sink)`` so the caller can ``await scraper.stop()``
    when the experiment ends.
    """
    sink = ctx.engine_metrics_sink()  # wired to the run's engine_metrics.jsonl (R-08)
    scraper = EngineScraper(sink=sink, url=url, concurrency=concurrency)
    await scraper.start()
    return scraper, sink

"""Async engine Prometheus metrics scraper (R-09).

Polls an engine's Prometheus ``/metrics`` endpoint, parses the text
exposition format, and emits one typed
:class:`~telemetry.models.EngineMetricsEvent` per successful scrape to the
run's ``engine_metrics.jsonl`` sink.

Parsing / aggregation
    Labelled samples (``name{model_name="..."} 3.0``) are supported,
    including quoted label values containing spaces, commas, braces or
    escaped quotes. ``NaN``/``+Inf``/``-Inf`` values and optional trailing
    timestamps are handled. When one logical metric has several series,
    counts/queues (``num_requests_running``/``num_requests_waiting``) are
    **summed** and ratios (``kv_cache_usage``/``prefix_cache_hit_rate``)
    take the **max**.

Metric names
    Per-engine configurable map (``ENGINE_METRIC_MAPS``: engine ->
    {logical name: Prometheus name}); callers may pass ``metric_map=`` to
    override. Actual names are verified against real engines in R-10.

Failure policy (R-07)
    The HTTP fetch runs in a worker thread (``asyncio.to_thread``) so a slow
    engine never stalls the event loop. Connection/timeout/non-200/empty
    failures are counted and logged once per kind at WARNING; malformed
    events and other programming errors are logged at ERROR and counted as
    ``invalid_events``. The scraper never raises into the run, and ``stop()``
    cancels an in-flight scrape promptly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from telemetry.models import EngineMetricsEvent
from telemetry.safe_emit import record_invalid_event, safe_emit
from telemetry.sink import AsyncJSONLEventSink

logger = logging.getLogger(__name__)

#: Logical-name -> Prometheus-name map per engine (R-10 verifies the names).
ENGINE_METRIC_MAPS: dict[str, dict[str, str]] = {
    "vllm": {
        "num_requests_running": "vllm:num_requests_running",
        "num_requests_waiting": "vllm:num_requests_waiting",
        "kv_cache_usage": "vllm:gpu_cache_usage_factor",
    },
    "sglang": {
        "prefix_cache_hit_rate": "sglang:prefix_cache_hit_rate",
    },
    "llama-server": {},
}

#: Aggregation rule per logical metric for multi-series samples.
AGGREGATION: dict[str, str] = {
    "num_requests_running": "sum",
    "num_requests_waiting": "sum",
    "kv_cache_usage": "max",
    "prefix_cache_hit_rate": "max",
}

_DEFAULT_MAP = ENGINE_METRIC_MAPS["vllm"]


# ---------------------------------------------------------------------------
# Prometheus text-format parsing (pure function)
# ---------------------------------------------------------------------------


def _split_sample(line: str) -> tuple[str, str] | None:
    """Split one exposition line into ``(metric_name, value_token)``.

    Handles an optional label block, respecting quoted label values that may
    contain spaces, commas, braces and escaped quotes. Returns ``None`` for
    lines that are not samples.
    """

    i = 0
    n = len(line)
    while i < n and not line[i].isspace() and line[i] != "{":
        i += 1
    name = line[:i]
    if not name:
        return None
    if i < n and line[i] == "{":
        in_quote = False
        escaped = False
        closed = False
        i += 1
        while i < n:
            ch = line[i]
            if escaped:
                escaped = False
            elif ch == "\\" and in_quote:
                escaped = True
            elif ch == '"':
                in_quote = not in_quote
            elif ch == "}" and not in_quote:
                closed = True
                i += 1
                break
            i += 1
        if not closed:
            return None
    rest = line[i:].split()
    if len(rest) < 1:
        return None
    return name, rest[0]


def _parse_prometheus_text(
    text: str,
    metric_map: dict[str, str] | None = None,
) -> dict[str, float]:
    """Parse exposition text into aggregated logical gauge values.

    ``metric_map`` maps logical names to Prometheus names (defaults to the
    vLLM map). Malformed sample lines are skipped individually.
    """

    mapping = metric_map if metric_map is not None else _DEFAULT_MAP
    prom_to_logical = {prom: logical for logical, prom in mapping.items()}
    result: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        sample = _split_sample(line)
        if sample is None:
            continue
        prom_name, value_token = sample
        logical = prom_to_logical.get(prom_name)
        if logical is None:
            continue
        try:
            value = float(value_token)
        except ValueError:
            continue
        if logical not in result:
            result[logical] = value
        elif AGGREGATION.get(logical) == "max":
            result[logical] = max(result[logical], value)
        else:  # default: sum
            result[logical] = result[logical] + value
    return result


# ---------------------------------------------------------------------------
# EngineScraper
# ---------------------------------------------------------------------------


class EngineScraper:
    """Background scraper for one engine's Prometheus endpoint.

    Parameters
    ----------
    sink:
        Sink wired to the run's ``engine_metrics.jsonl``
        (:meth:`telemetry.run_context.RunContext.engine_metrics_sink`).
    url:
        Full ``/metrics`` endpoint URL.
    concurrency:
        Accepted for compatibility with earlier callers. Not recorded on
        events (R-09 §6: load level lives in the run config).
    engine_name:
        Selects the default metric map from ``ENGINE_METRIC_MAPS``.
    metric_map:
        Optional explicit logical->Prometheus map overriding the default.
    interval:
        Seconds between scrape *starts* (default 1.0).
    fetch_timeout_s:
        HTTP timeout per scrape (default 5.0).
    """

    def __init__(
        self,
        sink: AsyncJSONLEventSink,
        url: str,
        concurrency: str = "unknown",
        *,
        engine_name: str = "vllm",
        metric_map: dict[str, str] | None = None,
        interval: float = 1.0,
        fetch_timeout_s: float = 5.0,
    ) -> None:
        self.sink = sink
        self.url = url
        self.concurrency = concurrency
        self.engine_name = engine_name
        self.metric_map = (
            dict(metric_map)
            if metric_map is not None
            else dict(ENGINE_METRIC_MAPS.get(engine_name, {}))
        )
        self.interval = interval
        self.fetch_timeout_s = fetch_timeout_s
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
        """Cancel the polling task (even mid-scrape) and wait for it."""
        self._running = False
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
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
        """Poll every ``interval`` seconds, measured from scrape start."""
        while self._running:
            started = time.monotonic()
            try:
                await self._scrape_one()
            except asyncio.CancelledError:
                raise
            except (OSError, TimeoutError, RuntimeError) as exc:
                self._record_failure(exc)
            except Exception as exc:  # noqa: BLE001 - log, count, keep running
                record_invalid_event(self.sink, exc)
                self._invalid_events += 1
            delay = self.interval - (time.monotonic() - started)
            await asyncio.sleep(max(0.0, delay))

    async def _scrape_one(self) -> None:
        """Fetch ``/metrics`` (off-loop), parse, and emit one event."""
        self._scrapes += 1
        body = await asyncio.to_thread(self._fetch)

        gauges = _parse_prometheus_text(body, self.metric_map)
        if not gauges:
            self._record_failure(RuntimeError("empty gauge set in metrics response"))
            return

        try:
            event = EngineMetricsEvent(
                run_id=self.sink.run_id,
                engine_name=self.engine_name,
                num_requests_running=gauges.get("num_requests_running"),
                num_requests_waiting=gauges.get("num_requests_waiting"),
                kv_cache_usage=gauges.get("kv_cache_usage"),
                prefix_cache_hit_rate=gauges.get("prefix_cache_hit_rate"),
                values=dict(gauges),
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
        """Fetch the metrics body synchronously (run via ``to_thread``)."""
        import urllib.request

        req = urllib.request.Request(self.url)
        req.add_header("User-Agent", "ahp-telemetry-1.0")
        with urllib.request.urlopen(req, timeout=self.fetch_timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if status != 200:
                raise RuntimeError(f"metrics endpoint returned HTTP {status}")
            return resp.read().decode("utf-8", errors="replace")

    def _record_failure(self, exc: BaseException) -> None:
        self._failures += 1
        kind_key = f"failure:{type(exc).__name__}"
        if kind_key in self._warned:
            return
        self._warned.add(kind_key)
        logger.warning("engine scraper failed: %s", exc)


# ---------------------------------------------------------------------------
# Convenience helper: launch scraper from a RunContext
# ---------------------------------------------------------------------------


async def launch_engine_scraper(
    ctx: Any,
    *,
    url: str = "http://127.0.0.1:8001/metrics",
    concurrency: str = "run-1",
    engine_name: str = "vllm",
) -> tuple:
    """Start an ``EngineScraper`` tied to ``ctx``'s engine-metric sink.

    Returns ``(scraper, sink)`` so the caller can ``await scraper.stop()``
    when the experiment ends.
    """
    sink = ctx.engine_metrics_sink()
    scraper = EngineScraper(sink=sink, url=url, concurrency=concurrency, engine_name=engine_name)
    await scraper.start()
    return scraper, sink

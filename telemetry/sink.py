"""Non-blocking JSONL event sink.

``emit`` never performs disk I/O: it appends the event to an ``asyncio.Queue``
and returns. A single background writer task drains the queue in batches and
hands each batch to a worker thread, so file writes cannot stall the event
loop even under thousands of events per second.

``flush`` waits until every accepted event has been written and the file handle
has been flushed. The queue is unbounded by default, which is what guarantees
that high load never drops events; pass ``max_queue_size`` to opt into
cooperative backpressure instead.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from types import TracebackType
from typing import Any, Final

from telemetry.interfaces import Event, EventSink

logger = logging.getLogger(__name__)

_STOP: Final[object] = object()


class AsyncJSONLEventSink(EventSink):
    """Buffered, asyncio-native JSONL sink.

    Parameters
    ----------
    path:
        Destination ``events.jsonl``-style file. Parent directories are created
        on :meth:`start`.
    run_id:
        Run identifier recorded by the sink for diagnostics. Events keep their
        own ``run_id``; this value is not used to rewrite them.
    max_queue_size:
        ``0`` (default) means unbounded. A positive value applies cooperative
        backpressure from :meth:`emit`.
    fsync:
        Call ``os.fsync`` after each :meth:`flush`. Slower, but useful when a
        crash must not lose the tail of the log.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        run_id: str = "run",
        max_queue_size: int = 0,
        fsync: bool = False,
    ) -> None:
        if max_queue_size < 0:
            raise ValueError("max_queue_size must be >= 0")
        self.path = Path(path)
        self.run_id = run_id
        self.fsync = fsync
        self._queue: asyncio.Queue[Event | object] = asyncio.Queue(maxsize=max_queue_size)
        self._handle: Any | None = None
        self._writer: asyncio.Task[None] | None = None
        self._started = False
        self._closed = False
        self._start_lock = asyncio.Lock()
        self._error: BaseException | None = None
        self._emitted = 0
        self._written = 0
        self._dropped = 0
        self._invalid_events = 0
        self._warned: set[str] = set()

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Open the file and launch the writer task. Safe to call twice.

        Concurrent first ``emit`` calls race here: without the lock, two
        callers both pass the ``_started`` check across the ``to_thread``
        await and each spawn a writer, orphaning one (exposed by R-08's
        concurrent composition; ``aclose`` then hangs on the orphan).
        """

        if self._closed:
            raise RuntimeError("telemetry sink is closed")
        if self._started:
            return
        async with self._start_lock:
            if self._closed:
                raise RuntimeError("telemetry sink is closed")
            if self._started:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = await asyncio.to_thread(
                self.path.open,
                "a",
                encoding="utf-8",
                newline="\n",
            )
            self._started = True
            self._writer = asyncio.create_task(
                self._run_writer(),
                name=f"telemetry-sink-{self.path.name}",
            )

    async def emit(self, event: Event) -> None:
        """Queue ``event`` without touching the filesystem.

        Rejected events are counted as ``dropped``. A closed sink logs one
        warning per sink instance; a writer failure was already logged by the
        background writer, so it is not logged per event.
        """

        if self._closed:
            self._dropped += 1
            self._warn_once("closed", "telemetry sink is closed; dropping event")
            raise RuntimeError("telemetry sink is closed")
        if self._error is not None:
            self._dropped += 1
            raise RuntimeError("telemetry writer failed") from self._error
        if not isinstance(event, Event):
            self.note_invalid_event()
            raise TypeError(f"event must be an Event, got {type(event).__name__}")
        await self.start()
        await self._queue.put(event)
        if self._error is not None:
            # The writer may have failed while a bounded queue blocked us.
            # Drain (and count) the item we just queued so flush() cannot hang.
            self._drain_queue()
            raise RuntimeError("telemetry writer failed") from self._error
        self._emitted += 1

    async def flush(self) -> None:
        """Wait until every accepted event is written and flushed to disk."""

        if not self._started:
            return
        if self._error is not None:
            self._drain_queue()
            raise RuntimeError("telemetry writer failed") from self._error
        await self._queue.join()
        await self._flush_file()
        if self._error is not None:
            raise RuntimeError("telemetry writer failed") from self._error

    async def aclose(self) -> None:
        """Stop the writer and close the file. Safe to call more than once.

        The writer may already have exited after storing an error. In that
        case no stop sentinel is queued: waiting for one would deadlock
        because the only consumer is gone.
        """

        if self._closed:
            return
        self._closed = True
        if not self._started:
            return

        writer = self._writer
        if writer is not None and not writer.done():
            await self._queue.put(_STOP)
        if writer is not None:
            await writer
        # Remove a sentinel that raced with writer exit, plus any events the
        # dead writer could not consume, so queue.join() can never block.
        self._drain_queue()
        await self._flush_file()
        if self._handle is not None:
            handle = self._handle
            self._handle = None
            await asyncio.to_thread(handle.close)
        self._started = False

    async def __aenter__(self) -> AsyncJSONLEventSink:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    # -- writer --------------------------------------------------------------

    async def _run_writer(self) -> None:
        while True:
            try:
                item = await self._queue.get()
            except asyncio.CancelledError:
                raise

            if item is _STOP:
                self._queue.task_done()
                return

            batch: list[Event] = [item]  # type: ignore[list-item]
            stop = False
            while True:
                try:
                    following = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if following is _STOP:
                    self._queue.task_done()
                    stop = True
                    break
                batch.append(following)  # type: ignore[arg-type]

            try:
                lines = [event.model_dump_json() for event in batch]
                await self._write_batch(lines)
                self._written += len(batch)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 - surfaced through flush()
                self._error = exc
                self._dropped += len(batch)
                self._warn_once(
                    "writer",
                    f"telemetry writer failed; {len(batch)} event(s) dropped: {exc}",
                )
                # The stop sentinel may already have been consumed into this
                # batch (``stop=True`` above). Waiting for another one would
                # hang forever, so discard whatever is queued and exit.
                self._drain_queue()
                return
            finally:
                for _ in batch:
                    self._queue.task_done()

            if stop:
                return

    def _drain_queue(self) -> None:
        """Discard queued items without blocking, counting dropped events."""

        while True:
            try:
                item = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if item is not _STOP:
                self._dropped += 1
            self._queue.task_done()

    async def _write_batch(self, lines: list[str]) -> None:
        """Persist one batch off the event loop.

        Subclasses may override this to gate or redirect writes in tests.
        """

        await asyncio.to_thread(self._write_lines, lines)

    def _write_lines(self, lines: list[str]) -> None:
        if self._handle is None:
            raise RuntimeError("telemetry sink has no open file")
        self._handle.write("\n".join(lines) + "\n")

    async def _flush_file(self) -> None:
        if self._handle is None:
            return
        handle = self._handle
        await asyncio.to_thread(handle.flush)
        if self.fsync:
            await asyncio.to_thread(os.fsync, handle.fileno())

    # -- observability -------------------------------------------------------

    @property
    def emitted(self) -> int:
        """Events accepted by :meth:`emit`."""

        return self._emitted

    @property
    def written(self) -> int:
        """Events successfully persisted."""

        return self._written

    @property
    def pending(self) -> int:
        """Events still waiting in the queue."""

        return self._queue.qsize()

    @property
    def error(self) -> BaseException | None:
        """The writer exception, if the background task failed."""

        return self._error

    @property
    def dropped(self) -> int:
        """Events accepted but never persisted (or rejected after failure)."""

        return self._dropped

    @property
    def invalid_events(self) -> int:
        """Events rejected because they were not valid ``Event`` instances."""

        return self._invalid_events

    def note_invalid_event(self) -> None:
        """Count a programming error detected by :mod:`telemetry.safe_emit`."""

        self._invalid_events += 1

    def stats(self) -> dict[str, Any]:
        """Return the sink's accounting counters and failure details."""

        error = self._error
        return {
            "emitted": self._emitted,
            "written": self._written,
            "dropped": self._dropped,
            "pending": self.pending,
            "invalid_events": self._invalid_events,
            "closed": self._closed,
            "error_type": type(error).__name__ if error is not None else None,
            "error_message": str(error) if error is not None else None,
        }

    def _warn_once(self, kind: str, message: str) -> None:
        """Log at most one WARNING per distinct failure kind for this sink."""

        if kind in self._warned:
            return
        self._warned.add(kind)
        logger.warning("%s", message)


__all__ = ["AsyncJSONLEventSink"]

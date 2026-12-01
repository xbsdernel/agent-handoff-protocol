"""Fail-open telemetry policy with accounting.

Telemetry is best-effort: a broken sink must never break inference, routing or
a background collector. The single policy implemented here is:

* **Operational sink failures** (a failed writer raising ``RuntimeError``, or
  an ``OSError`` such as a full disk) are swallowed. The sink itself records
  the loss (``dropped``) and logs one rate-limited warning per failure kind, so
  :func:`safe_emit` does not log again.
* **Programming errors** (``ValidationError``, ``TypeError`` and other
  unexpected exceptions raised while building or emitting an event) are *not*
  hidden: they are logged at ``ERROR`` with a traceback, counted as
  ``invalid_events`` on the sink, and re-raised so the bug surfaces.

Call sites that must never fail the run (the LLM client and router) catch the
re-raised programming error and keep going after it has been recorded; the
background collectors do the same and continue their loop.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Final

from telemetry.interfaces import Event, EventSink

logger = logging.getLogger(__name__)

#: Exceptions that mean "the telemetry destination failed", not "our code is
#: wrong". Only these are swallowed by :func:`safe_emit`.
SINK_ERRORS: Final[tuple[type[BaseException], ...]] = (RuntimeError, OSError)


def record_invalid_event(sink: EventSink, exc: BaseException) -> None:
    """Log a programming error at ERROR and count it on the sink.

    The sink's ``note_invalid_event`` hook is optional so third-party sinks
    that only implement the :class:`EventSink` contract still work.
    """

    logger.error("invalid telemetry event: %s", exc, exc_info=exc)
    note = getattr(sink, "note_invalid_event", None)
    if callable(note):
        note()


async def safe_emit(sink: EventSink, event: Event) -> bool:
    """Emit ``event`` under the fail-open policy.

    Returns ``True`` when the sink accepted the event and ``False`` when an
    operational sink failure was swallowed. Programming errors are recorded
    and re-raised.
    """

    try:
        await sink.emit(event)
    except asyncio.CancelledError:
        raise
    except SINK_ERRORS:
        # The sink already counted the drop and logged the warning.
        return False
    except BaseException as exc:  # noqa: BLE001 - re-raised after accounting
        record_invalid_event(sink, exc)
        raise
    return True


__all__ = ["SINK_ERRORS", "record_invalid_event", "safe_emit"]

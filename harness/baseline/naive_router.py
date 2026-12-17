"""Minimal string-forwarding bus for the No-AHP baseline (R-22).

No schemas, no ACKs, no field validation — agents exchange plain strings
(the "game of telephone"). The only safety mechanism is a hop cap. Every
hop still emits comparable telemetry through the same sink API:
``handoff.sent`` / ``handoff.received`` protocol events whose
``valid_schema`` flag means "the forwarded text contains all required
critical facts" (baseline definition, R-22 §5).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from telemetry.interfaces import EventSink
from telemetry.models import ProtocolEvent
from telemetry.safe_emit import safe_emit

TextHandler = Callable[[str], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class NaiveHandoff:
    from_agent: str
    to_agent: str
    text: str
    valid_schema: bool
    hop_count: int


class NaiveRouter:
    """Direct string dispatch with telemetry and a safety hop cap."""

    def __init__(
        self,
        *,
        event_sink: EventSink | None = None,
        run_id: str = "run",
        hop_cap: int = 10,
    ) -> None:
        self._sink = event_sink
        self.run_id = run_id
        self.hop_cap = hop_cap
        self._handlers: dict[str, TextHandler] = {}
        self.handoffs: list[NaiveHandoff] = []

    def register(self, name: str, handler: TextHandler) -> None:
        self._handlers[name] = handler

    async def send(
        self,
        text: str,
        *,
        to_agent: str,
        from_agent: str,
        conversation_id: str,
        hop_count: int = 0,
        validity: Callable[[str], bool] | None = None,
    ) -> str:
        """Forward ``text`` to ``to_agent`` and return its reply text."""

        if hop_count > self.hop_cap:
            raise RuntimeError(f"hop cap {self.hop_cap} exceeded")
        handler = self._handlers[to_agent]
        valid = bool(validity(text)) if validity is not None else False
        record = NaiveHandoff(from_agent, to_agent, text, valid, hop_count)
        self.handoffs.append(record)
        if self._sink is not None:
            await safe_emit(
                self._sink,
                ProtocolEvent(
                    event_type="handoff.sent",
                    run_id=self.run_id,
                    workflow_id=conversation_id,
                    message_type="TEXT",
                    from_agent=from_agent,
                    to_agent=to_agent,
                    hop_count=hop_count,
                ),
            )
            await safe_emit(
                self._sink,
                ProtocolEvent(
                    event_type="handoff.received",
                    run_id=self.run_id,
                    workflow_id=conversation_id,
                    message_type="TEXT",
                    from_agent=from_agent,
                    to_agent=to_agent,
                    hop_count=hop_count,
                    valid_schema=valid,
                ),
            )
        return await handler(text)


__all__ = ["NaiveHandoff", "NaiveRouter", "TextHandler"]

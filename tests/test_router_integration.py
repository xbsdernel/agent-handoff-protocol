"""Router integration scenarios (R-20 §B)."""

from __future__ import annotations

from typing import Any

import pytest
from conftest import RecordingSink

from ahp.fault_injection import FaultConfig, FaultInjectionRouter
from ahp.models import (
    DoneMessage,
    DoneStatus,
    HandoffMessage,
    NeedInfoMessage,
)
from ahp.router import AckTimeoutError, InProcessRouter, RouterConfig
from ahp.state_machine import WorkflowState


def _handoff(conversation_id: str, to_agent: str, **overrides: Any) -> HandoffMessage:
    payload: dict[str, Any] = {
        "conversation_id": conversation_id,
        "from_agent": "user",
        "to_agent": to_agent,
        "goal": "g",
        "summary": "s",
    }
    payload.update(overrides)
    return HandoffMessage.model_validate(payload)


def _done(conversation_id: str, from_agent: str) -> DoneMessage:
    return DoneMessage(
        conversation_id=conversation_id,
        from_agent=from_agent,
        to_agent="user",
        final_result={"ok": True},
        summary="done",
        status=DoneStatus.RESOLVED,
    )


class _DropFirstRouter(InProcessRouter):
    """Transport that drops the first ``drop_times`` deliveries."""

    def __init__(self, *args: Any, drop_times: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._drop_times = drop_times
        self._deliveries = 0

    async def _deliver(self, message: Any, *, attempt: int = 1) -> None:
        self._deliveries += 1
        if self._deliveries <= self._drop_times:
            return
        await super()._deliver(message, attempt=attempt)


async def _worker(message: HandoffMessage) -> DoneMessage:
    return _done(message.conversation_id, "worker")


async def test_ack_timeout_then_retry_succeeds() -> None:
    router = _DropFirstRouter(
        RouterConfig(ack_timeout_s=0.2, max_retries=2),
        drop_times=1,
        run_id="int-test",
    )
    router.register_agent("worker", _worker)
    try:
        result = await router.run_workflow(_handoff("c-retry", "worker"), timeout_s=5.0)
    finally:
        await router.stop()
    assert result.status is DoneStatus.RESOLVED


async def test_retries_exhausted_escalates() -> None:
    router = _DropFirstRouter(
        RouterConfig(ack_timeout_s=0.1, max_retries=1),
        drop_times=99,
        run_id="int-test",
    )
    router.register_agent("worker", _worker)
    try:
        with pytest.raises(AckTimeoutError):
            await router.run_workflow(_handoff("c-drop", "worker"), timeout_s=5.0)
        machine = router.state_for("c-drop")
        assert machine.state is WorkflowState.ESCALATED
        assert machine.is_terminal
    finally:
        await router.stop()


async def test_duplicate_delivery_suppressed() -> None:
    router = FaultInjectionRouter(
        RouterConfig(ack_timeout_s=2.0, max_retries=1),
        faults=FaultConfig(duplicate_rate=1.0, seed=3),
        run_id="int-test",
    )
    calls = {"n": 0}

    async def counting_worker(message: HandoffMessage) -> DoneMessage:
        calls["n"] += 1
        return _done(message.conversation_id, "worker")

    router.register_agent("worker", counting_worker)
    try:
        result = await router.run_workflow(_handoff("c-dup", "worker"), timeout_s=5.0)
    finally:
        await router.stop()
    assert result.status is DoneStatus.RESOLVED
    assert calls["n"] == 1


async def test_need_info_round_trip() -> None:
    sink = RecordingSink()
    router = InProcessRouter(
        RouterConfig(ack_timeout_s=2.0, max_retries=1), event_sink=sink, run_id="int-test"
    )
    worker_calls = {"n": 0}

    async def worker(message: HandoffMessage) -> Any:
        worker_calls["n"] += 1
        if worker_calls["n"] == 1:
            return NeedInfoMessage(
                conversation_id=message.conversation_id,
                from_agent="worker",
                to_agent="customer",
                missing_fields=["account_id"],
                query="Which account?",
            )
        return _done(message.conversation_id, "worker")

    async def customer(message: NeedInfoMessage) -> HandoffMessage:
        return HandoffMessage(
            conversation_id=message.conversation_id,
            from_agent="customer",
            to_agent="worker",
            goal="g",
            summary="account-123",
            facts={"account_id": "account-123"},
        )

    router.register_agent("worker", worker)
    router.register_agent("customer", customer)
    try:
        result = await router.run_workflow(_handoff("c-need", "worker"), timeout_s=5.0)
    finally:
        await router.stop()

    assert result.status is DoneStatus.RESOLVED
    assert worker_calls["n"] == 2
    states = [str(e.state) for e in sink.events if getattr(e, "state", None)]
    assert any("BLOCKED_NEED_INFO" in s for s in states)

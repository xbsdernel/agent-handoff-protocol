"""Property-based fuzzing for the AHP protocol surface (R-20).

Profiles: ``HYPOTHESIS_PROFILE=dev`` (default, fast) or ``ci`` (CI job:
>=1,000 parser/state-machine examples, >=500 router examples).
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from ahp.fault_injection import FaultConfig, FaultInjectionRouter
from ahp.models import (
    DoneMessage,
    HandoffMessage,
    parse_ahp_message,
)
from ahp.router import (
    AckTimeoutError,
    AgentError,
    HopLimitExceeded,
    RouterConfig,
)
from ahp.state_machine import (
    ALLOWED_TRANSITIONS,
    InvalidStateTransition,
    WorkflowState,
    WorkflowStateMachine,
)

PROFILE = os.environ.get("HYPOTHESIS_PROFILE", "dev")
settings.register_profile(
    "dev",
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.register_profile(
    "ci",
    max_examples=1000,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.load_profile(PROFILE if PROFILE in {"dev", "ci"} else "dev")
ROUTER_EXAMPLES = 500 if PROFILE == "ci" else 60

_scalar = st.one_of(
    st.text(max_size=20),
    st.integers(min_value=-(10**6), max_value=10**6),
    st.floats(allow_nan=False, allow_infinity=False),
    st.booleans(),
    st.none(),
)
_value = st.recursive(
    _scalar,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(st.text(max_size=10), children, max_size=4),
    ),
    max_leaves=12,
)
_arbitrary_dicts = st.dictionaries(st.text(max_size=15), _value, max_size=8)

_agents = st.sampled_from(["a", "b", "user", "worker"])
_valid_handoffs = st.builds(
    HandoffMessage,
    conversation_id=st.text(
        alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=1, max_size=12
    ),
    from_agent=_agents,
    to_agent=_agents,
    goal=st.text(min_size=1, max_size=20),
    summary=st.text(min_size=1, max_size=20),
    facts=st.dictionaries(
        st.text(alphabet="abcdefghij", min_size=1, max_size=6),
        st.one_of(st.text(max_size=10), st.integers(-100, 100), st.booleans()),
        max_size=4,
    ),
    hop_count=st.integers(min_value=0, max_value=5),
)


def _assert_parse_outcome(data: Any) -> None:
    """parse_ahp_message must succeed or raise ValidationError — nothing else."""

    try:
        message = parse_ahp_message(data)
    except ValidationError:
        return
    assert message is not None


@given(data=_arbitrary_dicts)
def test_parser_arbitrary_dicts(data: dict[str, Any]) -> None:
    _assert_parse_outcome(data)
    _assert_parse_outcome(json.dumps(data, allow_nan=False))


@given(data=st.text(max_size=300))
def test_parser_arbitrary_text(data: str) -> None:
    _assert_parse_outcome(data)


@given(data=st.binary(max_size=300))
def test_parser_arbitrary_bytes(data: bytes) -> None:
    _assert_parse_outcome(data)


@given(message=_valid_handoffs)
def test_parser_roundtrip(message: HandoffMessage) -> None:
    dumped = message.model_dump(mode="json")
    assert parse_ahp_message(dumped) == message
    assert parse_ahp_message(message.model_dump_json()) == message


@given(message=_valid_handoffs, data=st.data())
def test_parser_mutated_valid_messages(data: Any, message: HandoffMessage) -> None:
    mutation = data.draw(
        st.sampled_from(
            [
                "delete_goal",
                "negative_hop",
                "unknown_type",
                "extra_field",
                "empty_summary",
                "bad_hop_type",
            ]
        ),
        label="mutation",
    )
    payload = message.model_dump(mode="json")
    if mutation == "delete_goal":
        payload.pop("goal", None)
    elif mutation == "negative_hop":
        payload["hop_count"] = -1
    elif mutation == "unknown_type":
        payload["type"] = "TELEPORT"
    elif mutation == "extra_field":
        payload["surprise"] = 1
    elif mutation == "empty_summary":
        payload["summary"] = ""
    else:
        payload["hop_count"] = "many"
    _assert_parse_outcome(payload)


# ---------------------------------------------------------------------------
# State machine properties + full transition table (R-20 §D)
# ---------------------------------------------------------------------------


@given(
    targets=st.lists(st.sampled_from(list(WorkflowState)), max_size=16),
    hops=st.lists(st.integers(min_value=0, max_value=10), max_size=16),
)
def test_state_machine_sequences(targets: list[WorkflowState], hops: list[int]) -> None:
    machine = WorkflowStateMachine(workflow_id="fuzz")
    previous_hop = 0
    for target, hop in zip(targets, hops, strict=False):
        before = machine.state
        was_allowed = machine.can_transition(target)
        try:
            machine.transition(target, hop_count=hop)
        except InvalidStateTransition:
            assert not was_allowed and target is not before
            assert machine.state is before
        else:
            assert was_allowed or target is before
            assert machine.state is target
        assert machine.hop_count >= previous_hop
        previous_hop = machine.hop_count


@pytest.mark.parametrize("from_state", list(WorkflowState))
@pytest.mark.parametrize("to_state", list(WorkflowState))
def test_state_transition_table(from_state: WorkflowState, to_state: WorkflowState) -> None:
    """Every (from, to) pair behaves per ALLOWED_TRANSITIONS (100% table)."""

    machine = WorkflowStateMachine(workflow_id="tbl", state=from_state)
    allowed = to_state in ALLOWED_TRANSITIONS[from_state]
    assert machine.can_transition(to_state) is allowed
    if to_state is from_state:
        # Self-transition is a documented no-op (hop counter update only).
        assert machine.transition(to_state) is from_state
    elif allowed:
        assert machine.transition(to_state) is to_state
        assert machine.history[-1].from_state is from_state
    else:
        with pytest.raises(InvalidStateTransition):
            machine.transition(to_state)


def test_terminal_states_are_absorbing() -> None:
    for terminal in (WorkflowState.COMPLETED, WorkflowState.ESCALATED, WorkflowState.FAILED):
        machine = WorkflowStateMachine(workflow_id="tbl", state=terminal)
        assert machine.is_terminal
        for target in WorkflowState:
            if target is terminal:
                continue
            with pytest.raises(InvalidStateTransition):
                machine.transition(target)


# ---------------------------------------------------------------------------
# Router property: never hangs, hop limit respected, terminal or documented
# ---------------------------------------------------------------------------


async def _run_router_case(
    *,
    drop: float,
    corrupt: float,
    duplicate: float,
    seed: int,
    max_hops: int,
    pingpong_limit: int,
) -> tuple[str, int]:
    router = FaultInjectionRouter(
        RouterConfig(
            max_hops=max_hops,
            ack_timeout_s=0.02,
            max_retries=0,
            max_concurrent_handlers_per_agent=4,
        ),
        faults=FaultConfig(
            drop_rate=drop,
            corruption_rate=corrupt,
            duplicate_rate=duplicate,
            seed=seed,
        ),
        run_id="fuzz",
    )
    seen_hops: list[int] = []

    def _peer(name: str) -> str:
        return "b" if name == "a" else "a"

    def _make_handler(name: str) -> Any:
        async def handler(message: HandoffMessage) -> Any:
            seen_hops.append(message.hop_count)
            n = int(message.facts.get("n", 0))
            if n >= pingpong_limit:
                return DoneMessage(
                    conversation_id=message.conversation_id,
                    from_agent=name,
                    to_agent="user",
                    final_result={"n": n},
                    summary="done",
                )
            return HandoffMessage(
                conversation_id=message.conversation_id,
                from_agent=name,
                to_agent=_peer(name),
                goal="pingpong",
                summary="next",
                facts={"n": n + 1},
            )

        return handler

    router.register_agent("a", _make_handler("a"))
    router.register_agent("b", _make_handler("b"))
    initial = HandoffMessage(
        conversation_id="fuzz-conv",
        from_agent="user",
        to_agent="a",
        goal="pingpong",
        summary="start",
        facts={"n": 0},
    )
    outcome = "done"
    try:

        async def _drive() -> None:
            try:
                await router.run_workflow(initial, timeout_s=0.5)
            except (AckTimeoutError, AgentError, HopLimitExceeded, TimeoutError) as exc:
                outcome_holder.append(type(exc).__name__)

        outcome_holder: list[str] = []
        try:
            await asyncio.wait_for(_drive(), timeout=6.0)
        except TimeoutError:
            raise AssertionError("router workflow hung beyond hard timeout") from None
        outcome = outcome_holder[0] if outcome_holder else "done"
    finally:
        await router.stop()
    return outcome, max(seen_hops, default=0)


@given(
    drop=st.floats(min_value=0.0, max_value=0.25),
    corrupt=st.floats(min_value=0.0, max_value=0.15),
    duplicate=st.floats(min_value=0.0, max_value=0.5),
    seed=st.integers(min_value=0, max_value=10**6),
    max_hops=st.integers(min_value=1, max_value=6),
    pingpong_limit=st.integers(min_value=0, max_value=5),
)
@settings(max_examples=ROUTER_EXAMPLES, deadline=None)
def test_router_property_never_hangs(
    drop: float,
    corrupt: float,
    duplicate: float,
    seed: int,
    max_hops: int,
    pingpong_limit: int,
) -> None:
    outcome, max_seen_hop = asyncio.run(
        _run_router_case(
            drop=drop,
            corrupt=corrupt,
            duplicate=duplicate,
            seed=seed,
            max_hops=max_hops,
            pingpong_limit=pingpong_limit,
        )
    )
    assert outcome in {
        "done",
        "AckTimeoutError",
        "AgentError",
        "HopLimitExceeded",
        "TimeoutError",
    }
    assert max_seen_hop <= max_hops

"""Tests for the workload driver (Issue #20, R-15, R-16)."""

from __future__ import annotations

import asyncio
import random
import statistics
from typing import Any

import pytest
from scipy import stats

from bench.workload_driver import (
    poisson_arrival_offsets,
    run_closed_loop,
    run_open_loop,
)

# ---------------------------------------------------------------------------
# Helper stub workflow
# ---------------------------------------------------------------------------


async def _stub_workflow(task_id: int) -> dict:
    """Simple stub that always returns quickly."""

    await asyncio.sleep(0.001)
    return {"status": "OK", "task_id": task_id}


# ---------------------------------------------------------------------------
# Closed-loop tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_closed_loop_basic() -> None:
    """Closed-loop maintains concurrency limit (peak in-flight asserted)."""
    state = {"in_flight": 0, "peak": 0}

    async def instrumented(task_id: int) -> dict:
        state["in_flight"] += 1
        state["peak"] = max(state["peak"], state["in_flight"])
        try:
            await asyncio.sleep(0.01)
            return {"status": "OK", "task_id": task_id}
        finally:
            state["in_flight"] -= 1

    tasks = list(range(20))
    results = await run_closed_loop(instrumented, tasks, concurrency=3)
    assert len(results) == 20
    assert all(r["status"] == "OK" for r in results)
    assert state["peak"] == 3


@pytest.mark.asyncio
async def test_closed_loop_max_tasks() -> None:
    """Closed-loop stops after max_tasks completions (R-17 semantics).

    Exactly ``max_tasks`` entries complete; in-flight tasks at that moment
    are cancelled and marked CANCELLED; the rest remain None.
    """
    tasks = list(range(50))
    results = await run_closed_loop(_stub_workflow, tasks, concurrency=3, max_tasks=10)
    ok = [r for r in results if isinstance(r, dict) and r.get("status") == "OK"]
    cancelled = [r for r in results if isinstance(r, dict) and r.get("status") == "CANCELLED"]
    assert len(ok) == 10
    assert len(cancelled) <= 2  # at most concurrency-1 others were in flight
    assert all(r is None or isinstance(r, dict) for r in results)


@pytest.mark.asyncio
async def test_closed_loop_timeout_guard() -> None:
    """A hung workflow is aborted at per_workflow_timeout_s; batch continues."""

    async def _hung(task_id: int) -> dict:
        if task_id == 2:
            await asyncio.sleep(1000)
        return {"status": "OK", "task_id": task_id}

    results = await run_closed_loop(
        _hung, list(range(5)), concurrency=2, per_workflow_timeout_s=0.2
    )
    assert results[2] == {"status": "TIMEOUT_ABORT", "task_id": 2}
    assert [r["status"] for r in results if r["task_id"] != 2] == ["OK"] * 4


@pytest.mark.asyncio
async def test_non_contiguous_task_ids() -> None:
    """Results align by position for arbitrary task ids (R-17 reproduction)."""

    async def wf(i: int) -> int:
        return i * 10

    assert await run_closed_loop(wf, [100, 101, 102], 2) == [1000, 1010, 1020]


@pytest.mark.asyncio
async def test_on_result_hook() -> None:
    """on_result receives one call per finished task, right index/payload."""

    seen: list[tuple[int, Any]] = []

    async def hook(idx: int, result: Any) -> None:
        seen.append((idx, result))

    results = await run_closed_loop(_stub_workflow, [10, 20, 30], concurrency=2, on_result=hook)
    assert [r["task_id"] for r in results] == [10, 20, 30]
    assert sorted(seen) == [(i, results[i]) for i in range(3)]


@pytest.mark.asyncio
async def test_max_tasks_cancels_inflight() -> None:
    """max_tasks cancels in-flight workflows instead of waiting for them."""

    async def slow(task_id: int) -> dict:
        await asyncio.sleep(5)
        return {"status": "OK", "task_id": task_id}

    async def fast(task_id: int) -> dict:
        return {"status": "OK", "task_id": task_id}

    def pick(task_id: int) -> Any:
        return fast(task_id) if task_id == 0 else slow(task_id)

    results = await run_closed_loop(
        pick, list(range(10)), concurrency=3, max_tasks=1, per_workflow_timeout_s=30
    )
    assert results[0]["status"] == "OK"
    cancelled = [r for r in results if isinstance(r, dict) and r.get("status") == "CANCELLED"]
    assert 1 <= len(cancelled) <= 2
    assert results[9] is None


@pytest.mark.asyncio
async def test_external_cancel_cleans_up() -> None:
    """External cancellation cancels workers/in-flight and leaks nothing."""

    before = asyncio.all_tasks()

    async def slow(task_id: int) -> dict:
        await asyncio.sleep(100)
        return {"status": "OK"}

    task = asyncio.create_task(run_closed_loop(slow, list(range(6)), concurrency=2))
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert asyncio.all_tasks() == before


@pytest.mark.asyncio
async def test_no_unretrieved_exceptions(caplog: Any) -> None:
    """Failing workflows surface as ERROR entries, never as leaked task errors."""

    loop_errors: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))
    try:

        async def boom(task_id: int) -> dict:
            raise RuntimeError(f"boom {task_id}")

        results = await run_closed_loop(boom, [100, 101], concurrency=2)
        await asyncio.sleep(0.1)
    finally:
        loop.set_exception_handler(previous)

    assert [r["status"] for r in results] == ["ERROR", "ERROR"]
    assert loop_errors == []


# ---------------------------------------------------------------------------
# R-15: cumulative Poisson arrival process
# ---------------------------------------------------------------------------


def test_poisson_offsets_cumulative_and_deterministic() -> None:
    """Offsets are cumulative, deterministic per seed, and converge to 1/lam."""

    lam = 20.0
    a = poisson_arrival_offsets(200, lam, seed=1)
    b = poisson_arrival_offsets(200, lam, seed=1)
    c = poisson_arrival_offsets(200, lam, seed=2)

    assert a == b
    assert a != c
    assert len(a) == 200
    # Cumulative arrival times are non-decreasing.
    assert all(x <= y for x, y in zip(a, a[1:], strict=False))
    assert all(offset > 0 for offset in a)

    gaps = [a[0], *(a[i] - a[i - 1] for i in range(1, len(a)))]
    assert statistics.mean(gaps) == pytest.approx(1 / lam, rel=0.2)

    # Edge cases.
    assert poisson_arrival_offsets(0, lam, seed=1) == []
    with pytest.raises(ValueError):
        poisson_arrival_offsets(-1, lam)
    with pytest.raises(ValueError):
        poisson_arrival_offsets(1, 0.0)


def test_poisson_offsets_ks_exponential() -> None:
    """Inter-arrival gaps pass a KS test against Exp(lam) for a fixed seed."""

    lam = 20.0
    offsets = poisson_arrival_offsets(2000, lam, seed=7)
    gaps = [offsets[0], *(offsets[i] - offsets[i - 1] for i in range(1, len(offsets)))]

    result = stats.kstest(gaps, "expon", args=(0.0, 1.0 / lam))
    assert result.pvalue > 0.01


@pytest.mark.asyncio
async def test_open_loop_actual_dispatch_rate() -> None:
    """Real dispatch times track n/lambda and 1/lambda for a high rate."""

    lam = 200.0
    n = 200
    loop = asyncio.get_running_loop()
    dispatched_at: list[float] = []

    async def workflow(task_id: int) -> int:
        return task_id

    def on_dispatch(index: int, offset: float) -> None:
        dispatched_at.append(loop.time())

    results = await run_open_loop(
        workflow,
        list(range(n)),
        lam,
        seed=1,
        on_dispatch=on_dispatch,
    )

    assert results == list(range(n))
    assert len(dispatched_at) == n

    span = dispatched_at[-1] - dispatched_at[0]
    assert span == pytest.approx(n / lam, rel=0.15)

    gaps = [dispatched_at[i] - dispatched_at[i - 1] for i in range(1, len(dispatched_at))]
    assert statistics.mean(gaps) == pytest.approx(1 / lam, rel=0.20)


@pytest.mark.asyncio
async def test_open_loop_same_seed_same_schedule() -> None:
    """Identical seeds produce identical dispatch order and offsets."""

    schedules: list[list[tuple[int, float]]] = []
    for _ in range(2):
        seen: list[tuple[int, float]] = []

        async def workflow(task_id: int) -> int:
            return task_id

        await run_open_loop(
            workflow,
            list(range(50)),
            200.0,
            seed=7,
            on_dispatch=lambda index, offset, seen=seen: seen.append((index, offset)),
        )
        schedules.append(seen)

    assert schedules[0] == schedules[1]
    assert [index for index, _ in schedules[0]] == list(range(50))


@pytest.mark.asyncio
async def test_open_loop_zero_uniform_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    """A uniform sample of exactly 0.0 must not raise ``log(0)``."""

    monkeypatch.setattr(random.Random, "random", lambda self: 0.0)

    offsets = poisson_arrival_offsets(5, 10.0, seed=1)
    assert offsets == [0.0, 0.0, 0.0, 0.0, 0.0]

    results = await run_open_loop(_stub_workflow, list(range(5)), 10.0, seed=1)
    assert all(result["status"] == "OK" for result in results)


# ---------------------------------------------------------------------------
# R-16: max_tasks and max_time_s semantics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("max_tasks", "expected"),
    [
        (1, 1),
        (5, 5),
        (10, 10),
        (13, 10),
    ],
)
async def test_open_loop_max_tasks_exact(max_tasks: int, expected: int) -> None:
    """``max_tasks=N`` dispatches exactly ``min(N, len(tasks))`` tasks."""

    tasks = list(range(10))
    results = await run_open_loop(
        _stub_workflow,
        tasks,
        arrival_rate_lambda=200.0,
        seed=1,
        max_tasks=max_tasks,
    )

    dispatched = [result for result in results if result is not None]
    assert len(dispatched) == expected
    assert all(result["status"] == "OK" for result in dispatched)


@pytest.mark.asyncio
async def test_open_loop_max_time_returns_partial_results() -> None:
    """Completed work is preserved and in-flight work is marked ABORTED."""

    async def workflow(task_id: int) -> dict:
        if task_id == 0:
            return {"status": "OK", "task_id": 0}
        await asyncio.sleep(10.0)
        return {"status": "OK", "task_id": task_id}

    results = await run_open_loop(
        workflow,
        [0, 1],
        arrival_rate_lambda=1000.0,
        seed=1,
        max_time_s=0.2,
    )

    assert results[0] == {"status": "OK", "task_id": 0}
    assert results[1] == {"status": "ABORTED", "task_id": 1}


@pytest.mark.asyncio
async def test_open_loop_max_time_cancels_inflight_no_leaks() -> None:
    """The deadline cancels in-flight workers and leaves nothing pending."""

    started: list[int] = []

    async def workflow(task_id: int) -> int:
        started.append(task_id)
        await asyncio.sleep(10.0)
        return task_id

    before = asyncio.all_tasks()
    results = await run_open_loop(
        workflow,
        list(range(5)),
        arrival_rate_lambda=1000.0,
        seed=1,
        max_time_s=0.1,
    )
    leaked = asyncio.all_tasks() - before

    assert not leaked
    assert len(started) == 5
    assert all(result["status"] == "ABORTED" for result in results)


@pytest.mark.asyncio
async def test_open_loop_external_cancel() -> None:
    """Cancelling the runner cancels workers and re-raises ``CancelledError``."""

    cancelled = asyncio.Event()

    async def workflow(task_id: int) -> int:
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return task_id

    before = asyncio.all_tasks()
    runner = asyncio.create_task(
        run_open_loop(workflow, list(range(5)), arrival_rate_lambda=1000.0, seed=1)
    )
    await asyncio.sleep(0.05)
    runner.cancel()

    with pytest.raises(asyncio.CancelledError):
        await runner

    assert cancelled.is_set()
    assert not (asyncio.all_tasks() - before)


@pytest.mark.asyncio
async def test_open_loop_both_limits() -> None:
    """``max_tasks`` and ``max_time_s`` compose; whichever binds first wins."""

    # max_tasks binds: only two tasks are ever dispatched.
    async def fast(task_id: int) -> dict:
        return {"status": "OK", "task_id": task_id}

    capped = await run_open_loop(
        fast,
        list(range(10)),
        arrival_rate_lambda=1000.0,
        seed=1,
        max_tasks=2,
        max_time_s=5.0,
    )
    assert [result for result in capped if result is not None] == [
        {"status": "OK", "task_id": 0},
        {"status": "OK", "task_id": 1},
    ]
    assert all(result is None for result in capped[2:])

    # max_time_s binds: two tasks are dispatched, both are aborted at the deadline.
    async def slow(task_id: int) -> int:
        await asyncio.sleep(10.0)
        return task_id

    timed = await run_open_loop(
        slow,
        list(range(10)),
        arrival_rate_lambda=1000.0,
        seed=1,
        max_tasks=2,
        max_time_s=0.1,
    )
    assert timed[0] == {"status": "ABORTED", "task_id": 0}
    assert timed[1] == {"status": "ABORTED", "task_id": 1}
    assert all(result is None for result in timed[2:])


# ---------------------------------------------------------------------------
# Open-loop tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_open_loop_basic() -> None:
    """Open-loop dispatches tasks with exponential inter-arrival."""
    tasks = list(range(20))
    results = await run_open_loop(_stub_workflow, tasks, arrival_rate_lambda=200.0, seed=42)
    assert len(results) == 20
    assert all(r["status"] == "OK" for r in results)


@pytest.mark.asyncio
async def test_open_loop_different_seed() -> None:
    """Different seeds produce different arrival schedules (and dispatches)."""
    tasks = list(range(10))
    schedule_a = poisson_arrival_offsets(len(tasks), 200.0, seed=1)
    schedule_b = poisson_arrival_offsets(len(tasks), 200.0, seed=123)
    assert schedule_a != schedule_b

    dispatched_a: list[float] = []
    dispatched_b: list[float] = []
    results_a = await run_open_loop(
        _stub_workflow,
        tasks,
        arrival_rate_lambda=200.0,
        seed=1,
        on_dispatch=lambda _idx, off: dispatched_a.append(off),
    )
    results_b = await run_open_loop(
        _stub_workflow,
        tasks,
        arrival_rate_lambda=200.0,
        seed=123,
        on_dispatch=lambda _idx, off: dispatched_b.append(off),
    )
    assert [r["status"] for r in results_a] == ["OK"] * 10
    assert [r["status"] for r in results_b] == ["OK"] * 10
    # Realised dispatch offsets match each seed's schedule and differ.
    assert dispatched_a == schedule_a
    assert dispatched_b == schedule_b
    assert dispatched_a != dispatched_b


# ---------------------------------------------------------------------------
# Integration: both modes produce valid results
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_both_modes_produce_results() -> None:
    """Both closed-loop and open-loop return the correct number of results."""
    tasks = list(range(10))
    closed = await run_closed_loop(_stub_workflow, tasks, concurrency=3)
    open_ = await run_open_loop(_stub_workflow, tasks, arrival_rate_lambda=200.0, seed=42)
    assert len(closed) == 10
    assert len(open_) == 10
    assert all(r["status"] == "OK" for r in closed)
    assert all(r["status"] == "OK" for r in open_)

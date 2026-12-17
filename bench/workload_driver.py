"""Workload driver for closed-loop and open-loop execution (Issue #20).

Supports two execution modes:
- Closed-loop: maintains constant concurrency of N simultaneous
  in-flight workflows.
- Open-loop: dispatches tasks according to a Poisson process with
  rate lambda (exponential inter-arrival times).

Each workflow has an independent timeout guard; exceeding it cancels
the task and logs a ``TIMEOUT_ABORT`` event without killing the entire run.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Closed-loop runner
# ---------------------------------------------------------------------------


async def run_closed_loop(
    workflow_fn: Callable[[int], Awaitable[Any]],
    tasks: list[int],
    concurrency: int,
    max_tasks: int | None = None,
) -> list[Any]:
    """Run *tasks* with at most ``concurrency`` in-flight at any time.

    Parameters
    ----------
    workflow_fn:
        async function ``workflow_fn(task_id)`` that returns a result.
    tasks:
        ordered list of task identifiers (usually ``[0, 1, ..., n-1]``).
    concurrency:
        maximum number of workflows that may run simultaneously.
    max_tasks:
        if provided, stop after this many tasks have completed and cancel
        the remaining in-flight workflows.

    Returns
    -------
    results:
        list of results ordered by ``tasks`` order.  Uncompleted entries
        remain ``None``.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be >= 1")

    results: list[Any] = [None] * len(tasks)

    # Determine how many tasks we'll actually dispatch
    dispatch_limit = len(tasks)
    if max_tasks is not None:
        dispatch_limit = min(len(tasks), max_tasks)

    completed = 0
    # Queue of (index, task_id) still to be dispatched
    remaining: list[tuple[int, int]] = list(enumerate(tasks[:dispatch_limit]))
    # Track in-flight by index
    in_flight: set[int] = set()
    # Signal workers to stop when max_tasks reached
    stop_event = asyncio.Event()

    async def _worker(idx: int, task_id: int) -> None:
        nonlocal completed
        try:
            async with asyncio.Semaphore(concurrency):
                # Execute workflow
                result = await asyncio.wait_for(workflow_fn(task_id), timeout=60.0)
                results[task_id] = result
        except TimeoutError:
            results[task_id] = {"status": "TIMEOUT_ABORT", "task_id": task_id}
        except Exception as exc:  # noqa: BLE001 - workflow errors are non-fatal
            results[task_id] = {"status": "ERROR", "task_id": task_id, "error": str(exc)}
        finally:
            in_flight.discard(idx)
            completed += 1
            # Signal stop if we've reached max_tasks
            if max_tasks is not None and completed >= max_tasks:
                stop_event.set()
            # Launch next task from queue if any
            await _launch_next()

    async def _launch_next() -> None:
        nonlocal remaining, in_flight
        if not remaining:
            return
        # If max_tasks already reached, don't launch more
        if max_tasks is not None and completed >= max_tasks:
            return
        idx, task_id = remaining.pop(0)
        asyncio.create_task(_worker(idx, task_id))
        in_flight.add(idx)

    # Launch initial batch of tasks up to concurrency
    for _ in range(concurrency):
        await _launch_next()

    # Wait for all dispatched tasks to complete
    while in_flight or remaining:
        if max_tasks is not None and completed >= max_tasks and not remaining:
            # All in-flight workers will exit via their finally blocks;
            # give them a moment then break.
            if in_flight:
                await asyncio.sleep(0.1)
            break
        await asyncio.sleep(0.05)

    # Any tasks beyond dispatch_limit remain None (already initialized)
    return results


# ---------------------------------------------------------------------------
# Open-loop runner (cumulative Poisson arrival process)
# ---------------------------------------------------------------------------


def poisson_arrival_offsets(
    n: int,
    lam: float,
    seed: int | None = None,
) -> list[float]:
    """Return cumulative Poisson arrival offsets for ``n`` events at rate ``lam``.

    The gap between successive arrivals is ``Exp(lam)``, i.e.
    ``-ln(1 - U) / lam`` with ``U ~ Uniform(0, 1)``; arrival *times* are the
    running sum of those gaps. ``1 - U`` lies in ``(0, 1]``, so ``log(0)`` can
    never be evaluated even when the RNG returns exactly ``0.0``.

    The result is a pure function of ``(n, lam, seed)``: identical seeds produce
    identical schedules independent of workflow execution or engine timing.
    Offsets are non-decreasing and the first offset is the first arrival time
    (not zero).
    """

    if n < 0:
        raise ValueError("n must be >= 0")
    if lam <= 0:
        raise ValueError("lam must be > 0")

    rng = random.Random(seed)
    offsets: list[float] = []
    total = 0.0
    for _ in range(n):
        uniform = 1.0 - rng.random()
        total += -math.log(uniform) / lam
        offsets.append(total)
    return offsets


async def run_open_loop(
    workflow_fn: Callable[[int], Awaitable[Any]],
    tasks: list[int],
    arrival_rate_lambda: float,
    seed: int | None = None,
    max_tasks: int | None = None,
    max_time_s: float | None = None,
    *,
    on_dispatch: Callable[[int, float], None] | None = None,
) -> list[Any]:
    """Dispatch tasks according to a cumulative Poisson process.

    Task ``k`` is dispatched at ``start + t_k``, where ``t_k`` is the running
    sum of independent ``Exp(arrival_rate_lambda)`` gaps produced by
    :func:`poisson_arrival_offsets`. Scheduling is absolute, so a slow dispatch
    does not compound drift, and a single scheduler coroutine dispatches tasks
    (no idle worker per task).

    Parameters
    ----------
    workflow_fn:
        async function ``workflow_fn(task_id)`` that returns a result.
    tasks:
        ordered list of task identifiers.
    arrival_rate_lambda:
        Poisson rate λ (events per second).
    seed:
        optional random seed for a reproducible arrival schedule.
    max_tasks:
        if provided, dispatch at most ``min(max_tasks, len(tasks))`` tasks.
    max_time_s:
        if provided, no task is dispatched at or after this many seconds from
        the start. In-flight tasks are cancelled at the deadline, marked
        ``{"status": "ABORTED", "task_id": ...}`` and awaited; the call returns
        normally with partial results.
    on_dispatch:
        optional callback ``on_dispatch(index, offset_s)`` invoked when a task
        is dispatched, useful for recording the realised schedule.

    Returns
    -------
    results:
        list aligned with ``tasks``: completed tasks hold their result,
        cancelled/in-flight tasks hold an ``ABORTED`` marker, and tasks that
        were never dispatched remain ``None``.
    """

    if arrival_rate_lambda <= 0:
        raise ValueError("arrival_rate_lambda must be > 0")
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be >= 1")
    if max_time_s is not None and max_time_s <= 0:
        raise ValueError("max_time_s must be > 0")

    results: list[Any] = [None] * len(tasks)
    if not tasks:
        return results

    dispatch_count = len(tasks)
    if max_tasks is not None:
        dispatch_count = min(len(tasks), max_tasks)
    offsets = poisson_arrival_offsets(dispatch_count, arrival_rate_lambda, seed)

    loop = asyncio.get_running_loop()
    start_time = loop.time()
    deadline = None if max_time_s is None else start_time + max_time_s

    workers: dict[int, asyncio.Task[None]] = {}

    async def _worker(index: int, task_id: int) -> None:
        try:
            result = await asyncio.wait_for(workflow_fn(task_id), timeout=60.0)
            results[index] = result
        except TimeoutError:
            results[index] = {"status": "TIMEOUT_ABORT", "task_id": task_id}
        except asyncio.CancelledError:
            results[index] = {"status": "ABORTED", "task_id": task_id}
            raise
        except Exception as exc:  # noqa: BLE001 - workflow errors are non-fatal
            results[index] = {
                "status": "ERROR",
                "task_id": task_id,
                "error": str(exc),
            }

    try:
        for index in range(dispatch_count):
            target = start_time + offsets[index]
            if deadline is not None and target >= deadline:
                break
            delay = target - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            if deadline is not None and loop.time() >= deadline:
                break
            if on_dispatch is not None:
                on_dispatch(index, offsets[index])
            workers[index] = asyncio.create_task(_worker(index, tasks[index]))

        if deadline is None:
            if workers:
                await asyncio.gather(*workers.values(), return_exceptions=True)
        else:
            remaining = deadline - loop.time()
            pending: set[asyncio.Task[None]] = set()
            if workers:
                if remaining > 0:
                    _, pending = await asyncio.wait(workers.values(), timeout=remaining)
                else:
                    pending = set(workers.values())
            if pending:
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                # A task cancelled before its coroutine started never runs the
                # ``except CancelledError`` body; mark it aborted explicitly.
                for index, task in workers.items():
                    if task in pending and task.cancelled() and results[index] is None:
                        results[index] = {
                            "status": "ABORTED",
                            "task_id": tasks[index],
                        }
    except asyncio.CancelledError:
        for task in workers.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*workers.values(), return_exceptions=True)
        raise

    return results

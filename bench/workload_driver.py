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


async def _notify_result(
    on_result: Callable[[int, Any], Any] | None, idx: int, result: Any
) -> None:
    """Invoke the optional result hook (sync or async), logging hook errors."""

    if on_result is None:
        return
    try:
        outcome = on_result(idx, result)
        if asyncio.iscoroutine(outcome) or isinstance(outcome, asyncio.Future):
            await outcome
    except Exception:  # noqa: BLE001 - a broken hook must not break the batch
        logger.warning("on_result hook failed for index %d", idx, exc_info=True)


async def run_closed_loop(
    workflow_fn: Callable[[int], Awaitable[Any]],
    tasks: list[int],
    concurrency: int,
    max_tasks: int | None = None,
    *,
    per_workflow_timeout_s: float = 60.0,
    on_result: Callable[[int, Any], Any] | None = None,
) -> list[Any]:
    """Run *tasks* with at most ``concurrency`` workflows in flight.

    A pool of ``concurrency`` tracked worker tasks consumes an index queue,
    so peak in-flight never exceeds ``concurrency`` and every spawned task
    is awaited/cancelled with the pool. Results are aligned with the input
    ``tasks`` order for any task ids (position-indexed, R-17).

    Each workflow runs under ``per_workflow_timeout_s``; on timeout it is
    cancelled and its entry becomes
    ``{"status": "TIMEOUT_ABORT", "task_id": ...}`` while the batch
    continues. Other exceptions become ``{"status": "ERROR", ...}``.

    ``max_tasks`` semantics: once that many tasks have *completed*, no new
    task is launched, in-flight workflows are cancelled and marked
    ``{"status": "CANCELLED", ...}``, and tasks never launched remain
    ``None``.

    ``on_result(idx, result)`` (sync or async) is called once per
    finished/aborted task with its positional index. Without a hook,
    timeouts/errors are logged at WARNING. External cancellation cancels
    all workers and in-flight workflows, then re-raises.
    """

    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be >= 1")
    if per_workflow_timeout_s <= 0:
        raise ValueError("per_workflow_timeout_s must be > 0")

    results: list[Any] = [None] * len(tasks)
    if not tasks:
        return results

    queue: asyncio.Queue[tuple[int, int]] = asyncio.Queue()
    for idx, task_id in enumerate(tasks):
        queue.put_nowait((idx, task_id))

    stop_event = asyncio.Event()
    in_flight: dict[int, asyncio.Task[Any]] = {}
    completed = 0

    async def _worker() -> None:
        nonlocal completed
        while not stop_event.is_set():
            try:
                idx, task_id = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            if max_tasks is not None and completed >= max_tasks:
                return
            inner = asyncio.ensure_future(workflow_fn(task_id))
            in_flight[idx] = inner
            result: Any
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(inner), timeout=per_workflow_timeout_s
                )
            except TimeoutError:
                inner.cancel()
                await asyncio.gather(inner, return_exceptions=True)
                result = {"status": "TIMEOUT_ABORT", "task_id": task_id}
                logger.warning(
                    "workflow task %d timed out after %ss", task_id, per_workflow_timeout_s
                )
            except asyncio.CancelledError:
                if not inner.done():
                    inner.cancel()
                await asyncio.gather(inner, return_exceptions=True)
                in_flight.pop(idx, None)
                queue.task_done()
                current = asyncio.current_task()
                if current is not None and current.cancelling() > 0:
                    raise
                result = {"status": "CANCELLED", "task_id": task_id}
                results[idx] = result
                await _notify_result(on_result, idx, result)
                continue
            except Exception as exc:  # noqa: BLE001 - workflow errors are non-fatal
                result = {"status": "ERROR", "task_id": task_id, "error": str(exc)}
                logger.warning("workflow task %d failed: %s", task_id, exc)

            in_flight.pop(idx, None)
            queue.task_done()
            # Budget check is synchronous with the increment, so simultaneous
            # completions cannot overshoot max_tasks: late finishers are
            # reported CANCELLED rather than counted.
            if max_tasks is not None and completed >= max_tasks:
                result = {"status": "CANCELLED", "task_id": task_id}
            else:
                completed += 1
            results[idx] = result
            if max_tasks is not None and completed >= max_tasks and not stop_event.is_set():
                stop_event.set()
                for other in in_flight.values():
                    other.cancel()
            await _notify_result(on_result, idx, result)

    worker_count = min(concurrency, len(tasks))
    workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
    try:
        await asyncio.gather(*workers)
    except asyncio.CancelledError:
        for task in in_flight.values():
            task.cancel()
        await asyncio.gather(*workers, *in_flight.values(), return_exceptions=True)
        raise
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
    per_workflow_timeout_s: float = 60.0,
    on_result: Callable[[int, Any], Any] | None = None,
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
    per_workflow_timeout_s:
        per-task timeout (default 60.0); on expiry the entry becomes
        ``{"status": "TIMEOUT_ABORT", ...}`` and the batch continues.
    on_result:
        optional callback ``on_result(index, result)`` (sync or async) called
        once per finished/aborted task with its positional index.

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
    if per_workflow_timeout_s <= 0:
        raise ValueError("per_workflow_timeout_s must be > 0")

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
            result = await asyncio.wait_for(workflow_fn(task_id), timeout=per_workflow_timeout_s)
            results[index] = result
        except TimeoutError:
            results[index] = {"status": "TIMEOUT_ABORT", "task_id": task_id}
            logger.warning("workflow task %d timed out after %ss", task_id, per_workflow_timeout_s)
        except asyncio.CancelledError:
            results[index] = {"status": "ABORTED", "task_id": task_id}
            await _notify_result(on_result, index, results[index])
            raise
        except Exception as exc:  # noqa: BLE001 - workflow errors are non-fatal
            results[index] = {
                "status": "ERROR",
                "task_id": task_id,
                "error": str(exc),
            }
            logger.warning("workflow task %d failed: %s", task_id, exc)
        await _notify_result(on_result, index, results[index])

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

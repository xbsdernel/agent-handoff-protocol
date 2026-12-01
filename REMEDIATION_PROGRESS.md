# Audit Remediation Progress

**Branch:** `remediation/audit-backlog` (base `main` @ `3a651f8`)
**Scope this pass:** P0 only — R-01, R-03, R-05. Everything else deferred by user decision.
**Status:** P0 fixes implemented and tested. Branch `remediation/audit-backlog` pushed; PR [#57](https://github.com/xbsdernel/agent-handoff-protocol/pull/57) opened (OPEN, not merged at the time of this commit). R-05 follow-up fix: `d5ce145`. No issues closed; no P1 work started.

## Progress

| Issue | Priority | Status | Tests | Notes |
|---|---|---|---|---|
| R-01 | P0 | **Done** | `tests/test_import_smoke.py` — 36 passed | `pyarrow` runtime, `hypothesis` dev, `pynvml` optional `gpu` extra; `pytest`/`pytest-asyncio` moved to dev; `uv.lock` regenerated. Commit `43f1ac6`. |
| R-03 | P0 | **Done** | `tests/test_telemetry_sink.py` — 16 passed, 20/20 repeat runs | Writer failure no longer waits for a consumed `_STOP`; queue drained on failure; `aclose()`/`flush()`/`emit()` deterministic. Commits `44cf86b`, `0be2a06`. |
| R-05 | P0 | **Done** | `tests/test_llm_client.py` — 29 passed | `CancelledError` recorded as `success=False` and re-raised; timeout, task-cancel, mid-stream error, telemetry-failure, and cancellation-during-successful-emit paths covered. Commits `3b45acf`, `d5ce145`. |
| R-02 | P2 | Deferred | — | `mypy` selected as the type checker; lint/format/CI work not started (out of P0 scope). |
| R-04 | P1 | Deferred (effectively covered) | `tests/test_telemetry_sink.py` | The placeholder test was implemented in `3a651f8` and rewritten deterministically under R-03; R-04 not separately closed. |
| R-06, R-07, R-08, R-09, R-11–R-22, R-24–R-27 | P1/P2/P3 | Deferred | — | Outside the agreed P0 scope. |
| R-10 | P2 | **Paused (unverified)** | — | Requires real engines/Docker/GPU. Must not be closed by assumption; document verified-vs-unverified if resumed. |
| R-23 | P2 | **Paused (unverified)** | — | Requires Docker/Grafana. Same rule as R-10. |

## Commits

| Commit | Issue | Summary |
|---|---|---|
| `43f1ac6` | R-01 | `fix(deps): declare runtime/dev deps and add clean-install smoke test (R-01)` |
| `44cf86b` | R-03 | `fix(telemetry): prevent sink deadlock when the writer fails during close (R-03)` |
| `3b45acf` | R-05 | `fix(engine): record cancelled and timed-out LLM calls as failures (R-05)` |
| `0be2a06` | R-03 | `test(telemetry): cover R-03 close, async-with, serialization and drain scenarios (R-03)` |
| `d5ce145` | R-05 | `fix(engine): propagate cancellation during telemetry emit of successful calls (R-05)` |

## Verification evidence (actual output)

| Check | Result |
|---|---|
| `uv lock --check` | `uv` not installed in this environment; lock verified structurally — 47 packages, only `pyarrow`, `hypothesis`, `pynvml`, `nvidia-ml-py`, `sortedcontainers` added, no version changes or removals |
| R-01 acceptance: `uv run --frozen python -c "import telemetry.duckdb_pipeline, telemetry.gpu_sampler, telemetry.engine_scraper, bench.scorer, bench.workload_driver"` | `ok` |
| R-01 regression: hide `pyarrow` via a `sys.meta_path` blocker, run smoke test | `FAILED tests/test_import_smoke.py::test_every_module_imports[telemetry.duckdb_pipeline]` (module named in the failure ID) |
| `pytest -q` after cleaning `runs/` | **488 passed in 36.19s** (0 skipped) |
| `pytest tests/test_llm_client.py -q` | **29 passed** |
| R-05 regression: new cancellation-during-emit test | Fails on the pre-fix code (`DID NOT RAISE CancelledError`); passes after the fix |
| `pytest tests/test_telemetry_sink.py -q` × 20 | 20/20 runs passed, 0 failures |
| Sink throughput, 20,000 events (baseline `43f1ac6` vs fixed) | baseline 328,988–338,034 events/s; fixed 322,704–338,910 events/s — no meaningful regression (audit reference ≈122k/s) |
| `ruff check` on every touched `.py` file | All checks passed |
| `ruff format --check` on every touched `.py` file | 6 files already formatted |
| Repo-wide `ruff check .` | 28 errors at PR head (main baseline 30; 21 locally with the two excluded cleanups) |
| Repo-wide `ruff format --check .` | 8 files at PR head (main baseline 9) |

## Acceptance criteria

### R-01
- [x] Clean locked install imports `telemetry.duckdb_pipeline`, `telemetry.gpu_sampler`, `telemetry.engine_scraper`, `bench.scorer`, `bench.workload_driver`.
- [x] `pyarrow` (runtime), `hypothesis` (dev), `pynvml` (optional `gpu` extra) in `pyproject.toml` and `uv.lock`.
- [x] `pytest`/`pytest-asyncio` are not runtime dependencies.
- [x] `tests/test_import_smoke.py` parametrizes every discovered shipped module, so an `ImportError` names the module.
- [x] `uv lock --check` passes (verified during implementation; `uv` was unavailable in the later review environment, where the lock was re-verified structurally).

### R-03
- [x] Scenarios A (emit then close), B (failure before close) and C (`async with`) complete within 1 s with `sink.error` set.
- [x] `flush()` after failure raises `RuntimeError("telemetry writer failed")` with the original exception as `__cause__`.
- [x] `emit()` after failure raises `RuntimeError`.
- [x] `queue.join()` never hangs after failure (all tests use `asyncio.wait_for(..., 2.0)` guards).
- [x] File handle is closed after `aclose()` in all scenarios (`sink._handle is None`).
- [x] Success-path behavior and pre-existing sink tests unchanged.
- [x] 20 repeat runs without flakiness.

### R-05
- [x] The issue's reproduction prints `1 False CancelledError` (one event, failure, descriptive error).
- [x] `task.cancel()` of a pending `chat()` emits one failure event and propagates `CancelledError`.
- [x] A mid-stream error records `success=False` with the exception text.
- [x] A successful call records `success=True`, `error=None`.
- [x] A sink failure during `finally` does not mask the original exception or cancellation.
- [x] A cancellation delivered while emitting telemetry for an already-successful call propagates as `CancelledError` (regression test `test_cancellation_during_successful_emit_propagates`).

## Limitations / caveats

1. **Suite is not idempotent.** `tests/test_run_context.py` uses fixed `runs/` names (`sink-test`, `load-events-test`, `aclose-test`); a second `pytest -q` without deleting `runs/` fails those 3 tests with `FileExistsError`. This is the R-19 test-isolation defect and was left untouched (outside P0). Verified: first run 488 passed, immediate second run 3 failed / 485 passed.
2. **Repo-wide lint baseline deferred.** At `main`, `ruff check .` reports 30 errors and `ruff format --check .` 9 unformatted files; this PR reduces that to 28 errors / 8 files at PR head because the touched files are clean (R-02 owns the rest). With the two excluded working-tree cleanups applied locally the counts are 21 / 8. Only files touched by R-01/R-03/R-05 are guaranteed clean.
3. **Optional GPU extra.** A plain `uv sync` installs no `pynvml`; `uv sync --extra gpu` installs `pynvml 13.0.1` + `nvidia-ml-py`. `telemetry/gpu_sampler.py` already degrades gracefully when it is absent.
4. **Unverified environment items.** R-10 (metric names, endpoint paths/ports, pinned image tags) and R-23 (Grafana/Prometheus assets) were not started and are not claimed as verified.
5. **Unrelated working-tree edits.** `tests/test_run_context.py` and `tests/test_telemetry_models.py` carry pre-existing import-ordering/unused-import cleanups. They were not authored for this pass, were not committed, and were left untouched.
6. **GitHub status.** Branch `remediation/audit-backlog` is pushed and PR [#57](https://github.com/xbsdernel/agent-handoff-protocol/pull/57) is open (not merged at the time of this commit). No issues were closed; no P1 work was started. The two excluded working-tree cleanups remain uncommitted.

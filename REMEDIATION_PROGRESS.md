# Audit Remediation Progress

**Base:** `main` @ `b0d5eee` (P0 via [#57](https://github.com/xbsdernel/agent-handoff-protocol/pull/57) @ `d8ba852`; P1 Wave 1 via [#58](https://github.com/xbsdernel/agent-handoff-protocol/pull/58) @ `6bd9bd6`; P1 Wave 2 via [#60](https://github.com/xbsdernel/agent-handoff-protocol/pull/60) @ `69ab771`; P1 Wave 3 via [#62](https://github.com/xbsdernel/agent-handoff-protocol/pull/62) @ `b0d5eee`).
**Scope:** P0 complete. P1 in progress. R-10 and R-23 remain paused pending real engines / Docker / GPU / image tags.

## Progress (P1)

| Issue | Priority | Status | Branch | PR | Tests | Merge commit |
|---|---|---|---|---|---|---|
| R-15 | P1 | **Done (closed)** | `p1/wave-1-bench-driver` | [#58](https://github.com/xbsdernel/agent-handoff-protocol/pull/58) | `tests/test_workload_driver.py` — 19 passed; stats/rate 20/20 | `6bd9bd6` |
| R-16 | P1 | **Done (closed)** | `p1/wave-1-bench-driver` | [#58](https://github.com/xbsdernel/agent-handoff-protocol/pull/58) | `tests/test_workload_driver.py` — max_tasks/max_time tests | `6bd9bd6` |
| R-04 | P1 | **Done (closed #29)** | — | — | `tests/test_telemetry_sink.py` | pre-existing (`3a651f8`) |
| R-12 | P1 | **Done (closed)** | `p1/wave-2-duckdb-pipeline` | [#60](https://github.com/xbsdernel/agent-handoff-protocol/pull/60) | `tests/test_duckdb_pipeline.py` — 9 passed; 100k in 0.509 s | `69ab771` |
| R-06 | P1 | **Done (closed)** | `p1/wave-3-workflow-isolation` | [#62](https://github.com/xbsdernel/agent-handoff-protocol/pull/62) | targeted 183 passed; full suite 518 | `b0d5eee` |
| R-08 | P1 | Blocked on R-07 (P2) | — | — | — | — |
| R-09 | P1 | Blocked on R-07, R-08 | — | — | — | — |
| R-11 | P1 | Blocked on R-07, R-08 | — | — | — | — |
| R-13 | P1 | Blocked on R-08 (R-12 done) | — | — | — | — |
| R-14 | P1 | Blocked on R-08 | — | — | — | — |
| R-19 | P1 | Blocked on R-02, R-17 (P2) | — | — | — | — |
| R-20 | P1 | Blocked on R-02 (P2) | — | — | — | — |
| R-21 | P1 | Blocked on R-08…R-17 | — | — | — | — |
| R-22 | P1 | Blocked on R-08, R-14 | — | — | — | — |
| R-24 | P1 | Blocked on R-13, R-14, R-21, R-22 | — | — | — | — |
| R-10 | P2 | **Paused (unverified)** | — | — | — | — |
| R-23 | P2 | **Paused (unverified)** | — | — | — | — |

**P2 prerequisites that gate P1 work:** R-07 (#39, telemetry failure policy → R-08/R-09/R-11), R-17 (#44, closed-loop hardening → R-19/R-21), R-02 (#32, mypy + CI → R-19/R-20). Any inclusion of these will be labelled explicitly, not folded silently into a P1 PR.

## Completed P0

| Issue | Priority | Status | PR | Tests | Merge commit |
|---|---|---|---|---|---|
| R-01 | P0 | Done | [#57](https://github.com/xbsdernel/agent-handoff-protocol/pull/57) | `tests/test_import_smoke.py` — 36 passed | `d8ba852` |
| R-03 | P0 | Done | [#57](https://github.com/xbsdernel/agent-handoff-protocol/pull/57) | `tests/test_telemetry_sink.py` — 16 passed, 20/20 runs | `d8ba852` |
| R-05 | P0 | Done | [#57](https://github.com/xbsdernel/agent-handoff-protocol/pull/57) | `tests/test_llm_client.py` — 29 passed | `d8ba852` |

> P0 issues #31 (R-01), #33 (R-03) and #34 (R-05) were merged via #57 but remain **OPEN** on GitHub (they were not closed during the P0 pass). R-04 (#29) is closed.

## P1 Wave 1 evidence (R-15, R-16)

| Check | Result |
|---|---|
| `pytest tests/test_workload_driver.py -q` | **19 passed** (~3.6 s) |
| Full suite (clean `runs/`) | **501 passed** (was 488; +13 tests) |
| Statistical + rate tests × 20 | **20/20 runs clean**, 0 flakes |
| R-15 reproduction (λ=20, n=200, seed=1) | last arrival **9.312 s** (exp. 10, −6.9%); arrivals <0.1 s = **1** (was 172); mean gap **0.0467 s** (exp. 0.05, −6.6%) |
| R-16 reproduction | `max_tasks=5` ran **5** (was 4); `max_time_s=0.5` returned partial list (no `TimeoutError`) |
| `ruff check` / `ruff format --check` touched files | clean |
| GitHub Actions | 0 workflows / 0 runs — no CI configured; local verification is the evidence |

## P1 Wave 2 evidence (R-12)

| Check | Result |
|---|---|
| `pytest tests/test_duckdb_pipeline.py -q` | **9 passed** (~2.9 s) |
| Full suite (clean `runs/`) | **510 passed** (was 501; +9 tests) |
| R-12 reproduction | **40 rows**, 0 rejected, table count 40, correct types |
| 100k events conversion | **0.509 s** (< 2 s AC; test asserts < 4 s) |
| Garbage lines | 3 among 30 valid → **30 rows**, `rejected_lines=3` |
| Mixed numeric `0` / `0.5` | `ttft_ms` → **DOUBLE**, values `[0.0, 0.5]` |
| Import with `pyarrow` blocked | `duckdb_pipeline imported without pyarrow; columns: 29` |
| `ruff check` / `ruff format --check` touched files | clean |

## P1 Wave 3 evidence (R-06)

| Check | Result |
|---|---|
| Targeted workflow + client tests | **183 passed** in 13.11 s |
| Full suite (clean `runs/`) | **518 passed** in 24.38 s (was 510; +8 tests) |
| R-06 reproduction | 2 independent joins: `['A:topic-a','A:topic-b']` and `['B:topic-a','B:topic-b']`; **0 pending** |
| Concurrent vs sequential | 4 tickets / 4 reports / 4 tasks identical `final_result` + `matches_ground_truth` |
| 20-run stress | 20 concurrent runs match sequential baseline (bounded 30 s) |
| Dropped branch | only the affected run times out; the other completes |
| Shared-client attribution | distinct `workflow_id` + `agent_name` per run; per-call override honoured |
| `ruff check` / `ruff format --check` touched files | clean |

## Limitations / caveats

1. **Suite is not idempotent (R-19).** `tests/test_run_context.py` uses fixed `runs/` names; a second `pytest -q` without deleting them fails 3 tests with `FileExistsError`. Still out of scope for the completed waves; evidence preserved.
2. **Repo-wide lint baseline deferred (R-02).** Only touched files are guaranteed Ruff-clean; repo-wide `ruff check .` still reports the pre-existing backlog that R-02 owns.
3. **Closed-loop hardening deferred (R-17).** Result indexing / concurrency control / configurable timeout in `run_closed_loop` are intentionally unchanged in the completed waves.
4. **Optional GPU extra.** Plain `uv sync` installs no `pynvml`; use `uv sync --extra gpu`.
5. **Unverified environment items.** R-10 and R-23 remain paused and are not claimed verified.
6. **Unrelated working-tree edits.** `tests/test_run_context.py` and `tests/test_telemetry_models.py` carry pre-existing cleanups and are not committed or included in any remediation PR.
7. **`pyarrow` now unused by the pipeline (R-12).** `telemetry/duckdb_pipeline.py` no longer imports it (verified with a blocked import), but it stays declared from R-01 until a lock-regenerating change removes it.

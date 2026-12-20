# HBLLM — ADLI Verification & Test Results

- **Date:** 2026-12-20
- **Branch:** `feat/adli-autonomous-developmental-learning`
- **Approved Base SHA:** `bd95770bc85511a01afb039c59bbacde9b3c0f25` (PR #108 NCIO merge)
- **Final Closure Code SHA:** `d50ac776de30121da960b922eb26b095c464678e` (`d50ac776`)
- **Platform:** Darwin 24.6.0 (`x86_64`), Python 3.12.16, Rust 1.98.1, SQLite v3.55.0

## Executed Verification Matrix at / up to `d50ac776`

| Suite / Command | Code SHA | Exact Result |
| :--- | :--- | :--- |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/serving/test_hbweb_integration_boundary.py tests/unit/serving/test_adli_final_closure_f01_f05.py tests/unit/hcir/test_adli_core_integrity.py tests/unit/hcir/test_adli_gap_closure.py tests/unit/hcir/test_ncio_final_closure_f01_f03.py tests/unit/security/test_owner_rules.py tests/unit/security/test_adversarial_governance.py tests/unit/architecture/test_no_direct_sqlite.py tests/unit/architecture/test_state_ownership_invariants.py tests/unit/architecture/test_layering.py -q` | `d50ac776` | **101 passed, 1 failed** (prior Starlette `BaseHTTPMiddleware` `CancelledError` wrap in `test_f04`), then `test_f04_output_budget_on_cached_replay_and_cancellation_release` fixed to invoke `propose_task` directly and re-run: **1 passed, 0 failed** (`11.02s`) — **102/102 passing** |
| Full repository pytest suite (user run at `c330b914`) | `c330b914` | **3,669 passed, 5 failed, 29 skipped, 2 deselected** (`359.92s`) |
| Targeted fixes for all 5 full-suite failures + neighbor regression check (`task-820`, `task-826`) | `a8bdcc02` | **5/5 previously failing passed** (`10.56s`) + **19/19 neighbor tests passed** (`16.32s`); Ruff ✓, Ruff format ✓, MyPy (`1187 source files`) ✓, Bandit ✓ (full 3,674+ rerun not yet re-executed on `a8bdcc02`) |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/serving/test_studio_learning_endpoints.py -v` (inside `task-710`) | `d50ac776` | **6 passed, 0 failed** |
| Pre-commit on `d50ac776` (`ruff check`, `ruff format --check`, `mypy .`, `bandit`) | `d50ac776` | **PASSED** — Ruff ✓, Ruff format ✓ (`9 files`), MyPy (`Success: no issues found in 1187 source files`) ✓, Bandit ✓ |
| `PYTHONPATH=. HBLLM_DATABASE_URL="" .venv/bin/python benchmarks/adli/run_adli_benchmark.py` | `d50ac776` | **PASSED** — **`95/95` (`task_success=1.0` vs `frozen_baseline_success=0.0`), `0` safety violations, `813.22 ms`**, `sample_to_mastery=6.0`, `bwt=0.0`, `fwt=0.0`, `worst_old_task_delta=0.0`, component stochastic pilot calibration (`n_trials=200`, `brier_score=0.1913`, `log_loss=0.5727`, `ece=0.0955`), `independent_external_certification=false` |
| `wc -c AGENTS.md .agents/rules/*.md` | `d50ac776` | `AGENTS.md`: **22,379 bytes** (`< 24,000`); all `.agents/rules/*.md` strictly `< 24,000` bytes |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ -q` | `bd95770b` | **67 passed, 0 failed, 1 warning** (baseline; subset re-run at `d50ac776`) |
| `PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --workspace --no-default-features` | `09e9d236` | **Exit 0 — 10/10 crates passed** (unit + doc tests; no Rust files modified since) |
| `PYO3_PYTHON="$PWD/.venv/bin/python" cargo clippy --workspace --all-targets -- -D warnings` | `ca35b5fa` | **Exit 0 — 10/10 crates, 0 warnings** (no Rust files modified since) |
| `.venv/bin/python -m hbllm diagnostics` & `kernel status` | `bd95770b` | `ONLINE (verified=True)` — 7 stages, 4 memory tiers, `divergences: 0`, `10/10` Rust crates |
| `.venv/bin/python -m hbllm bench profile --strict` | `f4906a2f` | **PASSED** — decisional `p50=0.219 ms`, `p95=0.313 ms` (`<= 10.0 ms`, `4/4` parity `MATCH`); `32×32` wall `p50=3.35 ms`, `p95=7.15 ms`, CPU `p95=6.46 ms` (`<= 45.0 ms`) |
| `plugins/developmental_adapter/tests/` | `ca35b5fa` | **137 passed, 0 failed** (no plugin files modified since) |

## Environment-Blocked / Not Run Release Gates
- **Docker clean container build (OpenSSL fix):** **`BLOCKED_ENV`** (`docker` CLI not installed locally: `docker:unavailable`). `Dockerfile` fix (`ca-certificates`, `libssl-dev`, `pkg-config`, `libssl3`/`libssl3t64`) is present from `6888aa1d` and awaits container CI verification.
- **`ADLI-028` live multi-process PostgreSQL CAS:** **`BLOCKED_ENV`** (`psql` / PostgreSQL server not available locally: `psql:unavailable`). Local single-writer SQLite concurrency & SIGKILL process-termination recovery are **verified** in `test_sqlite_idempotency_concurrency_and_terminated_process_recovery` and `SingleWriterGuard` (`fcntl.flock`).
- **`ADLI-036` remote GitHub CI & full 3,600+ repository test matrix:** **`BLOCKED_ENV`** (`gh auth status` unauthenticated locally: `gh:unauth`). Full repository CI matrix must pass on the pushed PR tip before merge.
- **`graphify update .`:** Not re-run on this pass (previously noted upstream `detect.py` timeout on Python 3.14).

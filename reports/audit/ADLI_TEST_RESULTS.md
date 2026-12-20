# HBLLM — ADLI Verification & Test Results

- **Date:** 2026-12-20
- **Branch:** `feat/adli-autonomous-developmental-learning`
- **Base SHA:** `bd95770bc85511a01afb039c59bbacde9b3c0f25` (PR #108 NCIO merge)
- **Code SHA:** `09e9d236c0cab806dfd334cb42e563ff06bec330` (`09e9d236`)
- **Platform:** Darwin 24.6.0 (`x86_64`), Python 3.12.16, Rust 1.98.1, SQLite v3.55.0

## Executed Verification Matrix

| Suite / Command | Exact Result |
| :--- | :--- |
| `.venv/bin/python -m hbllm diagnostics` | `ONLINE` — Constitutional Verifier attached, 4 tiers active, Native substrate available (`divergences: 0`), `10/10` Rust crates compiled |
| `.venv/bin/python -m hbllm kernel status` | `ONLINE (verified=True)` — 7 stages, 4 memory tiers, `divergences: 0` |
| Baseline `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ -q` | **67 passed, 0 failed, 1 warning** (`347.05s`) |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_phase_m4_wake_sleep_library_learning.py tests/unit/hcir/test_ncio_closure_cycle.py tests/unit/hcir/test_autonomous_curiosity.py tests/unit/hcir/test_feedback_assimilator.py -q` (run in `task-207`) | **38 passed, 0 failed** (pre-fix core regression check alongside new suite) |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_ncio_final_closure_f01_f03.py -q` (run in `task-251`) | **Passed** (all NCIO F01–F05 preserved; 18/19 total before `test_adli_038` constructor fix) |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/serving/test_studio_learning_endpoints.py -q` (run in `task-234`) | **Passed** (17/18 total before `test_adli_038` constructor fix) |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest plugins/developmental_adapter/tests/test_self_directed_learner.py -q` (`task-243`) | **4 passed, 0 failed** (`11.88s`) |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest plugins/developmental_adapter/tests/test_cross_transfer.py -q` (`task-300`) | **2 passed, 0 failed** (`14.02s`) — asserts honest `sample_efficiency_ratio == 1.0` & empty substrate `0.0` |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest plugins/developmental_adapter/tests/test_blank_brain_isolation.py plugins/developmental_adapter/tests/test_continual_development.py -q` (`task-170`) | **Passed** |
| `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_adli_core_integrity.py tests/unit/architecture/test_no_direct_sqlite.py tests/unit/architecture/test_state_ownership_invariants.py tests/unit/architecture/test_structural_debt_ratchet.py tests/unit/architecture/test_layering.py tests/unit/architecture/test_loc_budget.py -q` (`task-272`) | **32 passed, 0 failed, 1 warning** (`734.43s`) |
| `PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --workspace --no-default-features` (`task-257`) | **Exit 0 — 10/10 crates passed** (unit + doc tests) |
| `.venv/bin/python -m hbllm bench profile --strict` | **PASSED** — decisional `p50=0.161 ms`, `p95=0.210 ms` (`<= 10.0 ms`, `4/4` parity `MATCH`); `32×32` wall `p50=3.73 ms`, `p95=9.88 ms`, `max=12.29 ms` (`<= 45.0 ms`); CPU `p50=3.58 ms`, `p95=9.22 ms`, `max=10.62 ms` |
| `wc -c AGENTS.md .agents/rules/*.md` | `AGENTS.md`: **22,379 bytes** (`< 24,000`); all `.agents/rules/*.md` strictly under 24,000 bytes |
| `.venv/bin/ruff check` + `ruff format --check` + `mypy .` + `bandit` (via pre-commit on `09e9d236`) | **PASSED** — Ruff ✓, Ruff format ✓ (`18 files`), MyPy (`Success: no issues found in 1180 source files`) ✓, Bandit ✓ |

## Not Yet Run / Deferred
- Full repository suite (`tests/unit/` ~3,600+ tests) and full `plugins/` suite (`359+` tests).
- `cargo clippy --workspace --all-targets -- -D warnings` and `mypy`.
- Live PostgreSQL + Redis multi-process distributed CAS tests (`NOT_VERIFIED`).
- Frozen 10-family ADLI benchmark harness (`benchmarks/adli/` — not yet created).
- `graphify update .` (previously noted upstream `detect.py` timeout on Python 3.14; not run on this pass).
- Remote CI on pushed branch tip (`gh` unauthenticated locally).

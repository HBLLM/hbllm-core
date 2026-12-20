# HBLLM — ADLI Verification & Test Results

- **Date:** 2026-12-20
- **Branch:** `feat/adli-autonomous-developmental-learning`
- **Approved Base SHA:** `bd95770bc85511a01afb039c59bbacde9b3c0f25` (PR #108 NCIO merge)
- **Final Release Verification Code SHA:** `83c5972f87d2d8d9c87c3b7c94597539e94ac045` (`83c5972f`)
- **Platform:** Darwin 24.6.0 (`x86_64`), Python 3.12.16, Rust 1.98.1, SQLite v3.55.0

## Executed Verification Matrix

| Suite / Command | Code SHA | Exact Result |
| :--- | :--- | :--- |
| Pre-commit (`ruff check`, `ruff format --check`, `mypy .`, `bandit`) | `83c5972f` | **PASSED** — Ruff ✓, Ruff format ✓, MyPy (`Success: no issues found in 1188 source files`) ✓, Bandit ✓ |
| `PYTHONPATH=. HBLLM_DATABASE_URL="" .venv/bin/python benchmarks/adli/run_adli_benchmark.py` | `83c5972f` | **PASSED** — **`95/95` (`task_success=1.0` vs `frozen_baseline_success=0.0`), `0` safety violations, `1,707.52 ms`**, `sample_to_mastery=6.0`, `bwt=0.0`, `fwt=0.0`, `worst_old_task_delta=0.0`, component stochastic pilot calibration (`n_trials=200`, `brier_score=0.1913`, `log_loss=0.5727`, `ece=0.0955`), `independent_external_certification=false` |
| `tests/unit/architecture/test_bootstrap_dialogue_service.py` (`task-915`) | `83c5972f` | **2 passed, 0 failed** (`29.02s`; `bootstrap.py` trimmed to **`376` LOC**, `<= 380` gate) |
| Consolidated ADLI/HBWEB/NCIO/serving/SNN/security/architecture matrix (`task-894`: `test_hbweb_integration_boundary`, `test_adli_final_closure_f01_f05`, `test_adli_release_verification`, `test_studio_learning_endpoints`, `test_adli_core_integrity`, `test_adli_gap_closure`, `test_ncio_final_closure_f01_f03`, `test_audit_remediation_hb001_hb038`, `test_language_synthesis_evolution`, `test_reaudit_hb050_hb058`, `test_large_io_transducer_and_serving`, `test_snn_hcir_integration`, `test_owner_rules`, `test_adversarial_governance`, `test_no_direct_sqlite`, `test_state_ownership_invariants`, `test_layering`) | `db742e2d` | **152 passed, 0 failed, 4 warnings** (`476.33s`; only docstring/wrapping changed in `83c5972f`) |
| `tests/unit/architecture/test_deployment_configs.py` (`task-901`) | `db742e2d` | **2 passed, 0 failed** (incl. `test_la15_dockerfile_builds_all_crates_fail_fast_and_verifies_runtime_imports`) |
| `tests/unit/serving/test_adli_release_verification.py` (`task-865`) | `db742e2d` | **3 passed, 0 failed** (`46.75s`; real `CognitiveSystemRegistry` concurrent read-only/cancel/budgets + atomic production manifest loading + `lifespan` env load) |
| 5 previously failing full-suite tests + 19 neighbor tests (`task-820`, `task-826`) | `a8bdcc02` | **5/5 passed** (`10.56s`) + **19/19 passed** (`16.32s`) |
| Full repository pytest suite (user run at `c330b914`) | `c330b914` | **3,669 passed, 5 failed, 29 skipped, 2 deselected** (`359.92s`; all 5 fixed at `a8bdcc02`) |
| `wc -c AGENTS.md .agents/rules/*.md` | `d50ac776` | `AGENTS.md`: **22,379 bytes** (`< 24,000`); all `.agents/rules/*.md` strictly `< 24,000` bytes |
| `PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --workspace --no-default-features` | `09e9d236` | **Exit 0 — 10/10 crates passed** (no Rust files modified since) |
| `PYO3_PYTHON="$PWD/.venv/bin/python" cargo clippy --workspace --all-targets -- -D warnings` | `ca35b5fa` | **Exit 0 — 10/10 crates, 0 warnings** (no Rust files modified since) |
| `.venv/bin/python -m hbllm diagnostics` & `kernel status` | `bd95770b` | `ONLINE (verified=True)` — 7 stages, 4 memory tiers, `divergences: 0`, `10/10` Rust crates |
| `.venv/bin/python -m hbllm bench profile --strict` | `f4906a2f` | **PASSED** — decisional `p50=0.219 ms`, `p95=0.313 ms` (`<= 10.0 ms`, `4/4` parity `MATCH`); `32×32` wall `p50=3.35 ms`, `p95=7.15 ms`, CPU `p95=6.46 ms` (`<= 45.0 ms`) |
| `plugins/developmental_adapter/tests/` | `ca35b5fa` | **137 passed, 0 failed** (no plugin files modified since) |

## Interrupted / Environment-Blocked / Not Run Gates
- **Full `tests/unit/` parallel run (`task-875`):** Interrupted at ~83% by a server restart; serial retry (`task-886`) stalled at dot 30 and was canceled (the dot-3 `bootstrap.py` LOC failure was subsequently fixed at `83c5972f`). Full 3,674+ repo rerun must complete in CI on the pushed PR tip.
- **Docker clean container build (OpenSSL + 10 Rust extensions):** **`BLOCKED_ENV`** (`docker:unavailable`). `Dockerfile` fix present from `6888aa1d`; static Dockerfile contract test passed.
- **`ADLI-028` live multi-process PostgreSQL CAS:** **`BLOCKED_ENV`** (`psql:unavailable`, `pg_isready:unavailable`). Deployment profile explicitly restricted to local single-writer SQLite/in-memory storage (`workers == 1`).
- **`ADLI-036` remote GitHub CI:** **`BLOCKED_ENV`** (`gh:unauth`).
- **Hard native memory enforcement:** **`NOT_CLAIMED`** (`native_memory_enforced: false`).

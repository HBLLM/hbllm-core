# HBLLM — IIEC Test & Verification Results (`e8a13d50`)

- **Implementation SHA:** `e8a13d50` (`git_dirty=false`)
- **Date:** 2026-12-21

## Automated Regression Suite (`163/163` passed)
- 16 modules/dirs: `test_state_ownership_invariants.py`, `test_bootstrap_dialogue_service.py`, `test_r11_r16_ephemeral_architecture.py`, `tests/unit/benchmarks/iiec/`, `tests/integration/benchmarks/iiec/`, `tests/unit/reasoning/`, `test_adli_final_closure_f01_f05.py`, `test_adli_release_verification.py`, `test_hbweb_integration_boundary.py`, `test_adli_core_integrity.py`, `test_adli_gap_closure.py`, `test_ncio_final_closure_f01_f03.py`, `test_ncio_closure_cycle.py`, `test_licc_p0_repro.py`, `test_licc_package_a_gates.py`, `test_licc_package_a_residuals.py`.
- Initial run: `159 passed, 4 failed` (single regex grouping typo `(?:a|an\s+)?` → `(?:(?:a|an)\s+)?` in `_STRUCTURED_IS_A_CONCL_RE`).
- Re-run after fix (`test_r11_r16_ephemeral_architecture.py`, `test_iiec_isolation_and_native.py`): **`16 passed, 0 failed in 8.04s`**.

## Pre-Commit Static Checks (`e8a13d50`)
- **Ruff lint / format (`0.15.11`):** `All checks passed!`, `5 files already formatted`.
- **MyPy:** `Success: no issues found in 1209 source files`.
- **Bandit:** passed.

## IIEC Suites at `e8a13d50`
- `legacy19_e8a13d50`: `76` assigned, `56` strict success (up from `52`), `0` violations (`verified: true`); native `frozen`/`adaptive` **`16/17`** (`dev_f11_01` honest abstention).
- `dev127_e8a13d50`: `508` assigned, `374` strict success, `6` violations (all `rag` `F04`), native `frozen`/`adaptive` **`125/125`** (`0` violations) (`verify_iiec_release.py`: `verified: true, errors: [], leak_findings: []`).
- `r11_r16_e8a13d50`: `68` assigned, `51` strict success, `3` violations (all `rag`), native `frozen`/`adaptive` **`17/17`** (`0` violations) (`verified: true`).

## Environment-Blocked Checks
- Docker clean OpenSSL build: **`BLOCKED_ENV` (`docker not found`)**.
- Live PostgreSQL CAS (`ADLI-028`): **`BLOCKED_ENV` (`psql not found`, `pg_isready not found`)**.
- Remote GitHub CI status: **`BLOCKED_ENV` (`gh` unauthenticated)**.

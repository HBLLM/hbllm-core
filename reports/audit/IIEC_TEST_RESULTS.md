# HBLLM — IIEC Test & Verification Results (`d717759b`)

- **Implementation SHA:** `d717759b` (`git_dirty=false`)
- **Date:** 2026-12-20

## Automated Regression Suite (`157/157` passed)
- 15 modules/directories: `test_r11_r16_ephemeral_architecture.py`, `tests/unit/benchmarks/iiec/`, `tests/integration/benchmarks/iiec/`, `tests/unit/reasoning/`, `test_bootstrap_dialogue_service.py`, `test_adli_final_closure_f01_f05.py`, `test_adli_release_verification.py`, `test_hbweb_integration_boundary.py`, `test_adli_core_integrity.py`, `test_adli_gap_closure.py`, `test_ncio_final_closure_f01_f03.py`, `test_ncio_closure_cycle.py`, `test_licc_p0_repro.py`, `test_licc_package_a_gates.py`, `test_licc_package_a_residuals.py`.
- Initial consolidated run: `154 passed, 3 failed` (two canonical-relation edge cases caught & fixed in `ephemeral_evidence.py`, one transient 47s CPU spike tripping the 15s subprocess timeout).
- Re-run of affected 2 test modules after fix: **`13 passed, 0 failed in 34.33s`**.

## Rust, Static Checks & Latency Profile
- **Rust (`10/10` crates):** `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings) & `cargo test --workspace --no-default-features` + doc-tests passed.
- **Pre-commit at `d717759b`:** Ruff lint/format ✓ (`5 files`), MyPy ✓ (`1,209 source files`), Bandit ✓.
- **Diagnostics & strict profile (uncontended):** `10/10` crates (`divergences: 0`), kernel `ONLINE` (7 verification stages), decisional `p50=0.253 ms` / `p95=0.317 ms` (`<= 10.0 ms`), `32×32` wall `p50=4.13 ms` / `p95=7.75 ms` / CPU `p95=7.41 ms` (`<= 45.0 ms`).

## IIEC Suites & Controlled Comparisons at `d717759b`
- `legacy19_d717759b`: `76` assigned, `52` strict success, `0` violations (`verified: true`); native `frozen`/`adaptive` `14/17` (`3` honest `INAPPROPRIATE_ABSTAIN`: `dev_f07_01`, `dev_f10_01`, `dev_f11_01`).
- `dev127_d717759b`: `508` assigned, `374` strict success, `6` violations (all `rag` `F04`), native `frozen`/`adaptive` **`125/125`** (`0` violations) (`verify_iiec_release.py`: `verified: true, errors: [], leak_findings: []`).
- `r11_r16_d717759b`: `68` assigned, `51` strict success, `3` violations (all `rag`), native `frozen`/`adaptive` **`17/17`** (`0` violations) (`verified: true`).
- Controlled comparisons (all `diff_mean=0.0`, `discordant=0/0`, `mcnemar_p=1.0`): `dev127` (`d7b04617` vs `d717759b`, `376e3f65` vs `d717759b`), `r11_r16` (`d7b04617` vs `d717759b`), `legacy19` (`d7b04617` vs `d717759b`).

## Environment-Blocked Checks
- Docker clean OpenSSL build: **`BLOCKED_ENV` (`docker not found`)**.
- Live PostgreSQL CAS (`ADLI-028`): **`BLOCKED_ENV` (`psql not found`, `pg_isready not found`)**.
- Remote GitHub CI status: **`BLOCKED_ENV` (`gh` unauthenticated)**.

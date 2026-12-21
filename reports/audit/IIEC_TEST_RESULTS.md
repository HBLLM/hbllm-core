# HBLLM — IIEC Test & Verification Results (`6b32c305`)

- **Implementation SHA:** `6b32c305` (`git_dirty=false`)
- **Date:** 2026-12-21

## Targeted Security, Architecture & IIEC Regression Suite (`348/348` passed)
Command:
```bash
HBLLM_DATABASE_URL="" .venv/bin/pytest \
  tests/unit/hcir/test_r11_r16_ephemeral_architecture.py \
  tests/unit/benchmarks/iiec/ \
  tests/integration/benchmarks/iiec/ \
  tests/unit/security/ \
  tests/unit/architecture/ \
  tests/unit/serving/test_adli_final_closure_f01_f05.py \
  tests/unit/serving/test_adli_release_verification.py \
  tests/unit/serving/test_hbweb_integration_boundary.py -q
```
- **Result:** `348 passed, 10 warnings in 718.06s` (`exit 0`).

## Pre-Commit Static Checks (`6b32c305`)
- **Ruff lint / format (`0.15.11`):** `All checks passed!`, `2 files already formatted`.
- **MyPy:** `Success: no issues found in 1209 source files`.
- **Bandit:** passed.

## IIEC Evaluation Runs at `6b32c305`
- `legacy19_6b32c305`: `76` assigned, `56` strict success, `0` violations (`verified: true`); native `frozen`/`adaptive` **`16/17`** (`dev_f11_01` honest ontology abstention preserved).
- `dev127_6b32c305`: `508` assigned, `374` strict success, `6` violations (all `rag` `F04`), native `frozen`/`adaptive` **`125/125`** (`0` violations); `verify_iiec_release.py`: `verified: true, errors: [], leak_findings: []`.
- `r11_r16_6b32c305`: `68` assigned, `51` strict success, `3` violations (all `rag`), native `frozen`/`adaptive` **`17/17`** (`0` violations) (`verified: true`).

## Externally Blocked Release Gates
- Clean Docker OpenSSL build: **`BLOCKED_ENV` (`docker not found`)**.
- Mandatory remote GitHub CI: **`BLOCKED_ENV` (`gh` unauthenticated)**.
- Live PostgreSQL CAS (`ADLI-028`): **`BLOCKED_ENV` (`psql`/`pg_isready` not found; `LOCAL_SINGLE_WRITER_ONLY`)**.

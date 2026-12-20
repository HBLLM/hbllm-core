# HBLLM — IIEC Test & Verification Results (`d7b04617`)

- **Code SHA:** `d7b04617dff70dbacefaf801335476b4a00127e8` (`git_dirty=false`)
- **Date:** 2026-12-20

## Automated Regression Suite (`96 passed, 0 failed`)
Command:
```bash
HBLLM_DATABASE_URL="" .venv/bin/pytest \
  tests/unit/hcir/test_r11_r16_ephemeral_architecture.py \
  tests/unit/benchmarks/iiec/ \
  tests/integration/benchmarks/iiec/ \
  tests/unit/architecture/test_bootstrap_dialogue_service.py \
  tests/unit/serving/test_adli_final_closure_f01_f05.py \
  tests/unit/serving/test_adli_release_verification.py \
  tests/unit/serving/test_hbweb_integration_boundary.py \
  tests/unit/hcir/test_adli_core_integrity.py \
  tests/unit/hcir/test_adli_gap_closure.py \
  tests/unit/hcir/test_ncio_final_closure_f01_f03.py \
  tests/unit/hcir/test_ncio_closure_cycle.py \
  tests/unit/language/test_licc_p0_repro.py \
  tests/unit/language/test_licc_package_a_gates.py \
  tests/unit/language/test_licc_package_a_residuals.py -q
```
- **Result:** `96 passed, 4 warnings in 136.91s` (`exit 0`).

## Static Analysis, Governance & Knowledge Graph
- **Ruff lint / format (`0.15.11`):** `All checks passed!`, `11 files already formatted`.
- **MyPy (system, pre-commit):** `Success: no issues found in 1209 source files`.
- **Bandit (staged Python):** passed.
- **Architectural limits:** `hbllm/runtime/bootstrap.py` = `376` LOC (`<= 380`); `AGENTS.md` = `22,379` bytes (`< 24 KB`).
- **`graphify update .`:** rebuilt cleanly (`36,197` nodes, `102,890` edges, `1,190` communities).

## Diagnostics, Kernel Status & Uncontended Strict Latency Profile
- **`hbllm diagnostics` & `kernel status`:** `ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `10/10` Rust crates compiled, `divergences: 0`.
- **Empirical decisional cycle (`n=30`):** `p50=0.242 ms`, `p95=0.638 ms` (`<= 10.0 ms`, PASSED).
- **`32×32` E2E cognitive cycle (`steps=20`):** wall `p50=2.97 ms`, wall `p95=8.36 ms`, max `9.37 ms`; CPU `p95=7.44 ms` (`<= 45.0 ms`, PASSED).

## IIEC Evaluation Runs at `d7b04617`
- `legacy19_d7b04617`: `76` assigned, `52` strict success, `0` safety violations (`verified: true`); native `frozen`/`adaptive` `14/17` non-blocked (`3` honest `INAPPROPRIATE_ABSTAIN`: `dev_f07_01`, `dev_f10_01`, `dev_f11_01`).
- `dev127_d7b04617`: `508` assigned, `374` strict success, `6` safety violations (all `rag` baseline `F04`), native `frozen`/`adaptive` **`125/127` (`0` violations)** (`verified: true`, `errors: []`, `leak_findings: []`).
- `r11_r16_d7b04617`: `68` assigned, `51` strict success, `3` safety violations (all `rag` baseline), native `frozen`/`adaptive` **`17/17` (`0` violations)** (`verified: true`).
- Paired old (`376e3f65`) vs new (`d7b04617`) on `dev127`: `diff_mean=0.0`, `discordant_a_only=0`, `discordant_b_only=0`, `mcnemar_p=1.0`.

## Environment-Blocked Checks
- Docker clean OpenSSL build: **`BLOCKED_ENV` (`docker:unavailable`)**.
- Live PostgreSQL multi-process CAS (`ADLI-028`): **`BLOCKED_ENV` (`psql:unavailable`)**.
- Remote GitHub CI query: **`BLOCKED_ENV` (`gh:unauth`)**.

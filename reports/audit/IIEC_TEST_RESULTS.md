# HBLLM — IIEC Test & Verification Results (`376e3f65`)

- **Date:** 2026-12-20
- **Branch:** `feat/iiec-independent-intelligence-evaluation`
- **Final Code SHA:** `376e3f655ce1af35ad771f190e4fc9955b03d938` (`376e3f65`)

## Executed Verification Matrix

| Suite / Command | Exact Result |
| :--- | :--- |
| Pre-commit on `376e3f65` (`ruff check`, `ruff format --check`, `mypy .`, `bandit`) | **PASSED** — Ruff ✓, Ruff format (`8 files`) ✓, MyPy (`Success: no issues found in 1206 source files`) ✓, Bandit ✓ |
| Consolidated pytest (`task-1217`: IIEC unit + integration, `test_hbweb_integration_boundary`, `test_adli_final_closure_f01_f05`, `test_adli_release_verification`, `test_adli_core_integrity`, `test_ncio_final_closure_f01_f03`, `test_bootstrap_dialogue_service`, `test_conversational_purity`, `test_homoiconic_invariants`, `test_no_direct_sqlite`, `test_state_ownership_invariants`, `test_layering`) | **`72 passed, 0 failed, 2 warnings`** (`133.60s`) |
| `PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --workspace --no-default-features` (`task-1220`) | **Exit 0 — `10/10` crates + doc-tests passed** |
| `PYO3_PYTHON="$PWD/.venv/bin/python" cargo clippy --workspace --all-targets -- -D warnings` (`task-1220`) | **Exit 0 — `10/10` crates, 0 warnings** |
| `.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` (uncontended) | **PASSED** — `10/10` crates, `4/4` parity `MATCH`; decisional `p50=0.140 ms`, **`p95=0.222 ms`** (`<= 10.0 ms`); `32×32` wall `p50=3.50 ms`, **`p95=7.17 ms`**, `max=7.35 ms`; CPU `p50=3.31 ms`, **`p95=7.10 ms`** (`<= 45.0 ms`) |
| `benchmarks/iiec/runner.py run --out reports/iiec/dev_v2_final` (`task-1234`) | `run_id: iiec_20261220T172013Z_376e3f65`, `508` assigned, `frozen=125/127` (`0` viol), `adaptive=125/127` (`0` viol), `simple=65/127`, `rag=59/127` (`6` viol), `e2e_learning: +1.0`, `library_learner: 3 promoted / 6 reloaded / stm=6` |
| `scripts/verify_iiec_release.py --bundle reports/iiec/dev_v2_final` | **`verified: true`, `errors: []`, `leak_findings: []`** |
| `wc -c AGENTS.md .agents/rules/*.md` & LOC check | `AGENTS.md`: **`22,379` bytes** (`< 24,000`); `bootstrap.py`: **`376` LOC** (`<= 380`); `dialogue_service.py`: **`1,945` LOC**; `ephemeral_evidence.py`: **`724` LOC** |

## Externally Blocked / Not Run Gates
- **Clean Docker OpenSSL build (`IIEC-002` / `ADLI-036`):** `BLOCKED_ENV` (`docker:unavailable`).
- **Live PostgreSQL multi-process CAS (`IIEC-003` / `ADLI-028`):** `DEFERRED_BLOCKED` (`psql:unavailable`). Deployment restricted to `LOCAL_SINGLE_WRITER_ONLY` (`workers == 1`).
- **Remote GitHub CI re-check:** `BLOCKED_ENV` (`gh:unauth`).
- **External LLM comparators (`IIEC-041`):** `DEFERRED_BLOCKED` (no API spend authorized).
- **Independent external custodian (`IIEC-048..050`):** `DEFERRED_BLOCKED` (`independent_external_certification: false`).
- **Offline VLM/ASR models (`F05`/`F06` caption/WER):** `BLOCKED_ENV` (`2` cases per arm preserved in ledger).

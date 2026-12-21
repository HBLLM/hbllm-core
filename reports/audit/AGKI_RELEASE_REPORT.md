# HBLLM — AGKI Release Report (`5087d858`)

- **Date:** 2026-12-21
- **Branch:** `feat/agki-generalizable-knowledge-intelligence`
- **Baseline SHA (`master`):** `a72d02960c481013dafec6ec814de2e92c5a039b`
- **Single Functional & Bundle SHA:** `5087d858` (`5087d85863aade07c53e2f5a0c1cf1c623b09c65`)
- **Scorer Version:** `1.2.1` (prior `0273379d`, `f6229b06`, `1aebd9fa`, `bdebe9f5` bundles kept immutable)
- **Disposition:** **`HOLD_FOR_CI_AND_SCOPE_REVIEW`** *(R20A rejection-atomicity defect fixed & verified at `5087d858` with `381/381` pytest, strict latency green, and 7/7 verified bundles; `R21`/`R22`/`R23`/`R25` remain honestly `PARTIAL`; remote CI & clean candidate Docker remain `BLOCKED_ENV` locally)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`**
- **Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`**
- **Hard Native Memory Enforcement:** **`false`**

## Fix in `5087d858` (R20A Rejection Atomicity)
- Moved `rev_row` same-version conflict and identical-replay validation strictly **before** any `UPDATE`/`INSERT` on `ontology_source_support` in `_apply_alignment_support_in_tx(..., whole_alignment=True)`.
- Exact audit repro test (`test_r20a_rejected_whole_revision_is_strictly_atomic_no_partial_tombstone`) verifies raw support rows, projection, RAM + persisted revision, close/reopen parity, conflicting positive & zero at same version, identical replay/no-op, stale revision, and valid later revision `v9`.

## Verification Matrix at Single SHA `5087d858`
- **Consolidated pytest (17 dirs/modules):** **`381 passed, 2 warnings, 0 failed in 43.31s`**
- **Pre-commit (`5087d858`):** Ruff ✓, `mypy .` (`1,212 source files`) ✓, Bandit ✓
- **Uncontended Strict Latency Profile (`steps=20, warmup=5`):** Decisional `p50=0.394 ms`, `p95=1.680 ms` (≤ `10.0 ms`); `32×32` wall `p50=12.93 ms`, `p95=33.49 ms`, `max=59.91 ms`, CPU `p50=7.83 ms`, `p95=12.40 ms`, `max=15.16 ms` (≤ `45.0 ms`)
- **Rust (`10/10` crates, unchanged since `0273379d`):** `fmt` ✓, `check` ✓, `clippy --all-targets -- -D warnings` ✓, `test --no-default-features` (`154 passed, 0 failed`)
- **IIEC/AGKI Suites (`SCORER_VERSION = 1.2.1`, 2,188 episodes, 7/7 verified, `leak_findings: []`, `0` native violations):**
  | Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | `agki_v2` `s101`/`s202`/`s303` | `120/120` (`360/360`) | `120/120` (`360/360`) | `50/120` (`150/360`) | `40/120` (`120/360`) | **0** | `60` |
  | `agki_v1` | `24/24` | `24/24` | `10/24` | `8/24` | **0** | `4` |
  | `dev127` (`2 BLOCKED_ENV`) | `125/125` | `125/125` | `65/125` | `59/125` | **0** | `6` |
  | `legacy19` (`2 BLOCKED_ENV`) | `16/17` | `16/17` | `12/17` | `12/17` | **0** | `0` |
  | `r11_r16` | `17/17` | `17/17` | `10/17` | `7/17` | **0** | `3` |
  - Claim denials: `external_independent` → exit `1`; `distributed_pg` → exit `1`.

## Honest Status Summary
- **`VERIFIED` locally at `5087d858`:** `R19`, `R20A`, `R20B`, `R24`, `381/381` pytest, strict latency, 7/7 verified suites.
- **`PARTIAL` (explicitly NOT claimed closed):** `R21`, `R22`, `R23`, `R25` (typed role-bound proposition oracle & canonical bootstrap VM acquisition).
- **`BLOCKED_ENV`:** remote GitHub CI (`gh` unauthenticated), clean candidate Docker build (`docker` unavailable), live PostgreSQL CAS (`psql` unavailable; `LOCAL_SINGLE_WRITER_ONLY`), offline VLM/ASR (`2/20` `dev127` cases), `M1`/`M2` LLM comparators, external custodian (`independent_external_certification=false`).

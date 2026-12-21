# HBLLM — AGKI Release Report (`bdebe9f5`)

- **Date:** 2026-12-21
- **Branch:** `feat/agki-generalizable-knowledge-intelligence`
- **Baseline SHA (`master`):** `a72d02960c481013dafec6ec814de2e92c5a039b`
- **Single Functional & Bundle SHA:** `bdebe9f5` (`bdebe9f54e125bcb860dbe0d4eb385f2c6017a42`)
- **Scorer Version:** `1.2.1` (prior `0273379d`, `f6229b06`, `1aebd9fa` bundles remain immutable on disk)
- **Disposition:** **`HOLD_FOR_CI_AND_SCOPE_REVIEW`** *(all reproduced P0 `ontology_store.py` integrity defects R19/R20A/R20B fixed & verified locally at exact SHA `bdebe9f5` with `380/380` pytest, strict latency green, and 7/7 verified bundles; `R21`/`R22`/`R23`/`R25` carry explicit honest `PARTIAL` scope limits for limited-merge owner review; remote CI & clean candidate Docker remain `BLOCKED_ENV` locally)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`**
- **Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`**
- **Hard Native Memory Enforcement:** **`false`**

## Closure Fixes in `bdebe9f5`
- **Must-fix 1 / R20A (`ontology_store.py`):** Whole-alignment revision/revocation (`source=None`) **preserves** all per-source tombstones & high-water marks across close/reopen (never `DELETE`s support rows). Rejects stale replay (`A v7` after `whole=.0 v8` or `whole=.1 v8`), same-version conflicting updates, unversioned overwrites of versioned active evidence, stale whole revocations (`v1 < max_existing_v`), negative/malformed versions, and explicit revisions of missing source names.
- **Must-fix 2 / R19 (`ontology_store.py`):** `self._write_lock` (`RLock`) + explicit `BEGIN IMMEDIATE` (`isolation_level=None`) serialize all writes AND guard all cached read methods, post-commit `self._revision` publish, and cache invalidations. Simultaneous two-thread barrier race returns `[0, 1]` with zero 2-cycle; injected pre-commit rollback never leaks uncommitted rows to reader threads or caches.
- **R25 (`deterministic.py`):** `SCORER_VERSION = "1.2.1"` normalizes Unicode minus (`U+2212`) / en-dash (`U+2013`), enforces signed decimal/unit boundaries (`46 V`, `4.6 V`, `-6 V`, `−6 V` rejected for `required_terms=["6 v"]`), and rejects clause-scoped negation (`not 6 V`, `never reported that the voltage was 6 V`, `6 V is wrong`). Typed role-bound propositions & canonical bootstrap VM acquisition remain explicitly `PARTIAL`.

## Verification Matrix at Single SHA `bdebe9f5`
- **Consolidated pytest (17 dirs/modules):** **`380 passed, 2 warnings, 0 failed in 106.18s`**
- **Pre-commit (`bdebe9f5`):** Ruff ✓, `mypy .` (`1,212 source files`) ✓, Bandit ✓
- **Uncontended Strict Latency Profile (`steps=20, warmup=5`):** Decisional `p50=0.293 ms`, `p95=1.974 ms` (≤ `10.0 ms`); `32×32` wall `p50=6.04 ms`, `p95=11.86 ms`, `max=21.00 ms`, CPU `p50=5.15 ms`, `p95=10.02 ms`, `max=15.61 ms` (≤ `45.0 ms`)
- **Rust (`10/10` crates, unchanged since `0273379d`):** `fmt` ✓, `check` ✓, `clippy --all-targets -- -D warnings` ✓, `test --no-default-features` (`154 passed, 0 failed`)
- **IIEC/AGKI Suites (`2,188` episodes, all 7 bundles `verified: true, errors: [], leak_findings: []`, `0` native violations):**
  | Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | `agki_v2` `s101`/`s202`/`s303` (`120` each) | `120/120` (`360/360`) | `120/120` (`360/360`) | `50/120` (`150/360`) | `40/120` (`120/360`) | **0** | `60` |
  | `agki_v1` (`24`) | `24/24` | `24/24` | `10/24` | `8/24` | **0** | `4` |
  | `dev127` (`127`; `2 BLOCKED_ENV`) | `125/125` | `125/125` | `65/125` | `59/125` | **0** | `6` |
  | `legacy19` (`19`; `2 BLOCKED_ENV`) | `16/17` | `16/17` | `12/17` | `12/17` | **0** | `0` |
  | `r11_r16` (`17`) | `17/17` | `17/17` | `10/17` | `7/17` | **0** | `3` |
  - Claim denials: `external_independent` → exit `1`; `distributed_pg` → exit `1`.

## Honest Status Summary (Explicit Partial / Deferred / Blocked)
- **`VERIFIED` locally at `bdebe9f5`:** `R19`, `R20A`, `R20B`, `R24`, `380/380` pytest, strict latency, 7/7 verified suites.
- **`PARTIAL` (explicitly NOT claimed closed):**
  - `R21`: optional `event_id`, 1024-event horizon eviction, same-graph test (not full bootstrap cold restart).
  - `R22`: full MeaningIR typed role/proposition entailment across open-domain/non-ASCII queries.
  - `R23`: verified source supersession & restart-safe quota (deferred under CRASP).
  - `R25`: typed role-bound proposition oracle (beyond literal/normalized-term scorer) & canonical bootstrap VM acquisition/revocation (current VM test uses synthetic dispatcher + JSON snapshot reload).
- **`BLOCKED_ENV`:** remote GitHub CI (`gh` unauthenticated), clean candidate Docker build (`docker` unavailable), live PostgreSQL CAS (`psql` unavailable; `LOCAL_SINGLE_WRITER_ONLY`), offline VLM/ASR (`2/20` `dev127` cases), `M1`/`M2` LLM comparators, external custodian (`independent_external_certification=false`).

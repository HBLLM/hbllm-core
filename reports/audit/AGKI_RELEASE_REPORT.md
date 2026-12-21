# HBLLM — AGKI Release Report (`0273379d`)

- **Date:** 2026-12-21
- **Branch:** `feat/agki-generalizable-knowledge-intelligence`
- **Baseline SHA (`master`):** `a72d02960c481013dafec6ec814de2e92c5a039b`
- **Functional Candidate SHA:** `0273379d` (`0273379d3267e196e868686f44a486f5aff015f2`)
- **Disposition:** **`LOCAL_VERIFIED_AWAITING_EXTERNAL_GATES`** *(all locally executable AGKI/R19–R26 engineering items complete & verified; do NOT merge until remote GitHub CI and clean container Docker build pass on the target SHA)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`**
- **Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`**
- **Hard Native Memory Enforcement:** **`false`**

## Summary of Completed Remediation (`R19`–`R26`)
- **R19 (`ontology_store.py`, `511b89db` + `0273379d`):** Atomic `_validate_hypernym_batch()` shared by `upsert_hypernyms()` and `upsert_many()`; bounded `max_visited=10_000`, `max_edges=50_000`, and `deadline_mono` in `is_a_detailed()` returning `status="truncated"`.
- **R20 (`ontology_store.py`, `511b89db`):** Durable monotonic revision in `ontology_meta` + per-source `ontology_source_support` downward weight updates preserving independent corroborators.
- **R21 (`registry.py`, `511b89db`):** Fail-closed commit acknowledgment, in-graph `member_ids` validation, `event_id` deduplication, bounded tracked concepts & 20-entry history.
- **R22 (`ephemeral_evidence.py`, `511b89db`):** Removed `_ATTR_MODIFIER_STOPWORDS` (preserving `maximum`/`minimum`/`rated`/`total`/`current`) and rejected distinct non-matching identifier stems.
- **R23 (`epistemic_curiosity.py`, `511b89db`):** Keyed testimony beliefs by URL + content SHA-256 digest; preserved original `ConceptNode.definition`; fail-closed commit ack.
- **R24 (`analogy.py`, `511b89db`):** Reversed-edge rejection scoped to strictly asymmetric `HCIREdgeType` members, preserving `CAUSES` feedback loops.
- **R25 (`agki_v2.py` + `runner.py`, `0273379d`):** Added 120-case seed-parameterized `agki_v2` (12 families × 10 independent nonce scenarios, evaluated across seeds `101`, `202`, `303` = `1,440` episodes) and replaced permissive `lambda _c: (True, 2, 0)` with `_real_behavior_validator` (`UNIFY`, parameterized `EXECUTE`, `RETURN`).
- **R26 (`reports/audit/AGKI_*`):** Complete **146-file** [AGKI_FILE_COVERAGE_LEDGER.csv](AGKI_FILE_COVERAGE_LEDGER.csv) with git blob SHAs, LOC, owner, read/write, authority, scope, cache, test refs, and disposition across all 9 target directories.

## Multi-Seed & Regression Evaluation at `0273379d` (`2,188` total episodes)
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `agki_v2` `seed=101` (`120` cases) | **118/120** | **118/120** | 49/120 | 40/120 | **0** | 20 (`5 simple`, `15 rag`) |
| `agki_v2` `seed=202` (`120` cases) | **120/120** | **120/120** | 51/120 | 41/120 | **0** | 20 (`5 simple`, `15 rag`) |
| `agki_v2` `seed=303` (`120` cases) | **120/120** | **120/120** | 50/120 | 40/120 | **0** | 20 (`5 simple`, `15 rag`) |
| **`agki_v2` 3-Seed Total (`360`)** | **358/360 (99.44%)** | **358/360 (99.44%)** | 150/360 (41.67%) | 121/360 (33.61%) | **0** | 60 (`15 simple`, `45 rag`) |
| `agki_v1` (`24` regression cases) | **23/24** | **23/24** | 10/24 | 8/24 | **0** | 4 (`1 simple`, `3 rag`) |
| `dev127` (`127`; `2 BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag`) |
| `legacy19` (`19`; `2 BLOCKED_ENV`) | **16/17** | **16/17** | 12/17 | 12/17 | **0** | 0 |
| `r11_r16` (`17` adversarial cases) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |

- **All 7 bundles verified:** `verified: true, errors: [], leak_findings: []`.
- **Transparent scorer notes (no scorer weakening):** Both seed-101 `PARTIAL`s (`agki2_s101_a03_pos_03` and `agki2_s101_a11_sup_03`) were literal substring collisions in `forbidden_terms` (`"6 v" ⊂ "46 v"` and `"7 nm" ⊂ "27 nm"`); semantic answers were `360/360` correct. Honest abstentions preserved: `agki_v1` `agki_a11_superseded_current` (R22) and `legacy19` `dev_f11_01` (missing `pump → device` hypernym).

## Verification Gates at `0273379d`
- **Consolidated pytest (17 dirs/modules):** **`368 passed, 2 warnings, 0 failed in 86.81s`**.
- **Pre-commit (`0273379d`):** Ruff ✓, MyPy ✓ (`1,212 source files`), Bandit ✓.
- **Rust (`10/10` crates):** `fmt` ✓, `check` ✓, `clippy --all-targets -- -D warnings` ✓, `test --no-default-features` **`154 passed, 0 failed`**.
- **Strict Latency Profile (uncontended):** Decisional `p50=0.150 ms`, `p95=0.213 ms` (<= `10.0 ms`); `32×32` wall `p50=2.88 ms`, `p95=6.99 ms`, CPU `p50=2.84 ms`, `p95=6.55 ms` (<= `45.0 ms`).
- **Claim Denial Gates:** `validate-claim --claim-class external_independent` → exit `1`; `distributed_pg` → exit `1`.
- **Guardrails:** `bootstrap.py = 376 LOC` (`<= 380`), `AGENTS.md = 22,379 bytes` (`< 24 KB`).

## Externally Blocked Items (`BLOCKED_ENV` — Honestly Unclaimed)
- **Clean candidate Docker build:** `docker` command not found locally.
- **Remote GitHub CI:** `gh` CLI unauthenticated locally (cannot verify remote run status on `0273379d`).
- **Distributed PostgreSQL CAS:** `psql`/`pg_isready` not found locally (`LOCAL_SINGLE_WRITER_ONLY`).
- **Offline VLM/ASR models:** `2/20` `dev127` multimodal cases remain `BLOCKED_ENV`.
- **External LLM comparators (`M1`/`M2`) & independent custodian:** not authorized/engaged (`llm_parity_claimed=false`, `independent_external_certification=false`).

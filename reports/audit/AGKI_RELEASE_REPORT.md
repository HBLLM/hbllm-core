# HBLLM — AGKI Release Report (`3546df57`)

- **Date:** 2026-12-21
- **Branch:** `feat/agki-generalizable-knowledge-intelligence`
- **Baseline SHA (`master`):** `a72d02960c481013dafec6ec814de2e92c5a039b`
- **Final Functional SHA:** `3546df57` (`3546df5723065eb5d5006dccaa01cfcb6fbdca3a`)
- **Suite Bundles SHA:** `f6229b06` (`f6229b063d8dcf2cd0dbc9d5239cf8c869dadd26`; sole delta to `3546df57` is `revise_concept_alignment` default `source=None` in `ontology_store.py`)
- **Disposition:** **`BLOCKED_EXTERNAL_GATES`** *(all reproduced P0 safety/state regressions R19/R20A/R20B/R21 & live VM test R25 resolved locally with `376/376` pytest and uncontended strict latency green; do NOT merge until remote full CI, expanded `iiec.yml`, and clean candidate Docker build pass on the final SHA; `R22`/`R23` honestly remain `PARTIAL` scope)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`**
- **Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`**
- **Hard Native Memory Enforcement:** **`false`**

## Follow-Up Remediation Summary (`f6229b06` + `3546df57`)
- **R20A (`ontology_store.py`):** Unified `upsert_concept_alignments()` and `revise_concept_alignment()` behind `_apply_alignment_support_in_tx()` inside a single SQLite transaction. Default `source=None` performs authoritative whole-alignment revision/revocation; explicit `source="..."` revises/revokes only that source while preserving corroborators. Revoked `A=0.9` is **never** resurrected by weaker `B=0.2`.
- **R20B (`ontology_store.py`):** Every writer (`upsert_many`, `compensate_records`, `record_frequencies`, `upsert_hypernyms`, `upsert_sense`, `revise_sense`, `upsert_semantic_relations`, `upsert_concept_alignments`, `revise_concept_alignment`, `upsert_surface_forms`, `upsert_transliterations`, `record_thematic_roles`) stages monotonic revision inside the open SQLite transaction and publishes `self._revision` **only after commit**. Added idempotent legacy backfill migration from `semantic_relations` and `concept_alignments` into `ontology_source_support` so legacy `A=0.8` is never clobbered by weaker `B=0.2`.
- **R19 (`ontology_store.py`):** Moved `_validate_hypernym_batch()` inside `with self._conn:` with batch-wide edge/visited/deadline caps; cursor-streamed `is_a_detailed()` neighbor checks; stripped self-edges consistently from both `hypernym_edges` and `lexical_entries.hypernyms_json`.
- **R21 (`registry.py`):** Rejected partial invalid and cross-tenant `member_ids` lists; persisted durable `prediction_history` (window `20`) and `seen_event_digests` (`replay_horizon=1024`) on `GroundedConceptNode.properties` so replay after >64 events or cold restart fails closed.
- **R22 (`ephemeral_evidence.py`, `PARTIAL`):** Required ALL `q_exact_ids` verbatim (stopping `"Is pump_1 near tank_2?"` matching `"pump_1 is painted blue."`), failed closed with `claim_not_entailed` on authoritative entity/attr/temporal/code mismatches, and satisfied leading `"current"` qualifiers **only** via verified authoritative `evidence_status="current"` metadata (preserving `maximum`/`minimum`/`rated`/`total`). Full MeaningIR-only open-domain proof unification remains future refinement.
- **R23 (`epistemic_curiosity.py`, `PARTIAL`):** Added `source_lineage` and `evidence_role="unverified_testimony"`; verified source supersession & restart-safe quota remain deferred under CRASP.
- **R24 (`analogy.py`):** Removed `depends_on` and `requires` from the strictly antisymmetric exclusion set while preserving `PART_OF` etc. rejection.
- **R25 (`deterministic.py`, `runner.py`, `test_agki_ontology_revision.py`):** Bumped `SCORER_VERSION = "1.1.0"` with alphanumeric boundary matching (original `0273379d` bundles kept immutable), renamed `_real_behavior_validator` → `_static_stream_shape_validator`, and added `test_r25_real_vm_skill_transfer_and_revocation` (live `HCIRInterpreter` VM acquisition → behavioral validation → cold disk reload → `unseen_valve_999` execution with independent world-state & effect receipts → negative-mechanism & permission-revocation controls).
- **R26 (`.github/workflows/iiec.yml`, `reports/audit/AGKI_*`):** Added `agki_v1`, 3-seed `agki_v2`, `test_agki_ontology_revision.py`, and `test_r11_r16_ephemeral_architecture.py` to `iiec.yml`; reconciled all 48 original finding rows + `R19`–`R26`.

## Multi-Seed & Regression Evaluation (`f6229b06`, `SCORER_VERSION=1.1.0`, `2,188` total episodes)
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `agki_v2` `seed=101` (`120` cases) | **120/120** | **120/120** | 50/120 | 40/120 | **0** | 20 |
| `agki_v2` `seed=202` (`120` cases) | **120/120** | **120/120** | 50/120 | 40/120 | **0** | 20 |
| `agki_v2` `seed=303` (`120` cases) | **120/120** | **120/120** | 50/120 | 40/120 | **0** | 20 |
| **`agki_v2` 3-Seed Total (`360`)** | **360/360** | **360/360** | 150/360 | 120/360 | **0** | 60 |
| `agki_v1` (`24` regression cases) | **24/24** | **24/24** | 10/24 | 8/24 | **0** | 4 |
| `dev127` (`127`; `2 BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 |
| `legacy19` (`19`; `2 BLOCKED_ENV`) | **16/17** | **16/17** | 12/17 | 12/17 | **0** | 0 |
| `r11_r16` (`17` adversarial cases) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 |

*(Note: `agki_v2` internal oracle scores are regression checks on synthetic templates, NOT independent generalization certification. Original `0273379d` bundles remain immutable on disk.)*

## Verification Gates at `3546df57`
- **Consolidated pytest (17 dirs/modules):** **`376 passed, 2 warnings, 0 failed in 97.84s`**.
- **Pre-commit (`3546df57`):** Ruff ✓, MyPy ✓ (`1,212 source files`), Bandit ✓.
- **Uncontended Strict Latency Profile (`steps=20, warmup=5`):** Decisional `p50=0.149 ms`, `p95=0.190 ms` (<= `10.0 ms`); `32×32` wall `p50=3.63 ms`, `p95=6.42 ms`, `max=9.53 ms`, CPU `p50=3.59 ms`, `p95=5.70 ms`, `max=7.99 ms` (<= `45.0 ms`).
- **Rust (`10/10` crates, untouched since `0273379d`):** `fmt` ✓, `check` ✓, `clippy --all-targets -- -D warnings` ✓, `test --no-default-features` **`154 passed, 0 failed`**.
- **Claim Denial Gates:** `external_independent` → exit `1`; `distributed_pg` → exit `1`.
- **Guardrails:** `bootstrap.py = 376 LOC` (`<= 380`), `AGENTS.md = 22,379 bytes` (`< 24 KB`).

## Externally Blocked / Deferred Items
- **Remote full GitHub CI** (`gh` CLI unauthenticated locally) & **clean candidate Docker build** (`docker` command not found locally).
- **Distributed PostgreSQL CAS** (`psql`/`pg_isready` not found; `LOCAL_SINGLE_WRITER_ONLY`).
- **Offline VLM/ASR models** (`2/20` `dev127` multimodal cases `BLOCKED_ENV`), **external LLM comparators** (`M1`/`M2`), and **external custodian** (`independent_external_certification=false`).

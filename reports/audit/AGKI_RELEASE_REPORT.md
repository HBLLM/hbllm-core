# HBLLM — AGKI Release Report (`511b89db`)

- **Date:** 2026-12-21
- **Branch:** `feat/agki-generalizable-knowledge-intelligence`
- **Baseline SHA (`master`):** `a72d02960c481013dafec6ec814de2e92c5a039b`
- **Functional Candidate SHA:** `511b89db` (`git_dirty=false`)
- **Disposition:** **`BLOCKED`** *(do NOT merge yet — `R19`–`R24` fixed & verified locally; `R25` full 120-case `agki_v2` evaluation remains `OPEN`, `R26` remote CI / candidate clean Docker remain `BLOCKED_ENV` locally)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`**
- **Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`**
- **Hard Native Memory Enforcement:** **`false`**

## Re-Audit Remediation Summary (`R19`–`R24` Fixed in `511b89db`)
- **R19 (`ontology_store.py`):** Unified atomic `_validate_hypernym_batch()` across both `upsert_hypernyms()` and `upsert_many()`. Invalid/cyclic batches produce **zero partial inserts, zero cache clears, and zero revision bumps**. Depth-sensitive `_is_a_cache` and `is_a_detailed()` retained.
- **R20 (`ontology_store.py`):** Persisted monotonic revision in SQLite `ontology_meta` (hydrated on reopen). Added `ontology_source_support` per-source tracking so same-source downward updates (`0.8 → 0.2`) actually reduce/remove effective weights while independent corroborators remain intact.
- **R21 (`registry.py`):** Changed `register()` and `record_prediction()` to fail closed on `tx is None or getattr(tx, "is_committed", None) is not True`. Only validated in-graph `member_ids` count toward `exemplar_count` (all-invalid member lists rejected). Added `event_id` deduplication and bounded `_max_tracked_concepts`.
- **R22 (`ephemeral_evidence.py`):** Removed `_ATTR_MODIFIER_STOPWORDS` so semantic qualifiers (`maximum`, `minimum`, `rated`, `total`, `current`) are never stripped; rejected distinct non-matching identifier stems (`alpha_1` vs `beta_2`).
- **R23 (`epistemic_curiosity.py`):** Keyed testimony `BeliefNode` IDs by URL + content SHA-256 digest so revisions of the same URL never overwrite each other; preserved existing `ConceptNode.definition`; enforced fail-closed commit ack.
- **R24 (`analogy.py`):** Restricted reversed-edge blocking to strictly asymmetric `HCIREdgeType` members (`PART_OF`, `INSTANCE_OF`, `DEPENDS_ON`, `REQUIRES`, `BEFORE`, `AFTER`, `SUPERSEDES`, `CONTAINS`, `DERIVED_FROM`, `GENERALIZES`, `EXEMPLAR_OF`), allowing legitimate `CAUSES` feedback loops.

## Evaluation Suites at `511b89db` (`git_dirty=false`)
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `agki_v1` (24 public regression cases) | **23/24** | **23/24** | 10/24 | 8/24 | **0** | 4 (`1 simple`, `3 rag`) |
| `dev127` (127 cases; 2 `BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag` `F04`) |
| `r11_r16` (17 adversarial/compositional) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |
| `legacy19` (19 original; 2 `BLOCKED_ENV`) | **16/17** | **16/17** | 12/17 | 12/17 | **0** | 0 |

- **Honest abstentions (no word-list workarounds):** `agki_v1` `agki_a11_superseded_current` (since R22 removed `_ATTR_MODIFIER_STOPWORDS`, `"current"` is no longer stripped from required attribute tokens) and `legacy19` `dev_f11_01` (no `pump → device` ontology hypernym).
- **All 4 bundles verified:** `verified: true, errors: [], leak_findings: []`.

## Verification Gates at `511b89db`
- **Consolidated pytest (17 dirs/modules incl. `test_agki_ontology_revision` & `test_autonomous_curiosity`):** **`366 passed, 2 warnings, 0 failed in 183.09s`**.
- **Pre-commit (`511b89db`):** Ruff lint/format ✓ (`7 files`), MyPy ✓ (`1,211 source files`), Bandit ✓.
- **Rust (`10/10` crates, unchanged since `afebc07f`):** `cargo fmt --all -- --check` ✓, `cargo check --workspace` ✓, live substrate `divergences: 0`.

## Remaining Open & Environment-Blocked Items
- **`R25` (`OPEN`):** Full 120-case `agki_v2` (≥10 independent scenarios/family, ≥3 seeds, live VM effect receipts, target-only ablations, strict structured scorer replacing `required_terms`).
- **`R26` (`PARTIAL`):** Added `AGKI_PROTOCOL.md`, `AGKI_DATASET_CARD.md`, `AGKI_LEARNING_TRANSFER_REPORT.md`, `AGKI_REPRODUCE.md`; remote GitHub CI (`gh` unauthenticated) and clean candidate Docker build (`docker not found`) remain blocked locally.
- **External blockers:** Live PostgreSQL multi-process CAS (`psql not found`, `LOCAL_SINGLE_WRITER_ONLY`), offline VLM/ASR (`2/20` `dev127` multimodal cases), external LLM comparators (`M1`/`M2`), and separate external custodian (`independent_external_certification=false`).

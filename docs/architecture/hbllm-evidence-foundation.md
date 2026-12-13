---
title: "HBLLM Evidence — Foundation Blueprint & Benchmark Specification"
description: "Technical specification for the HBLLM Evidence Foundation Milestone: multi-project tenant/collection schema, cross-document HCIR graph edges, domain-independent quantitative/temporal 4-way conflict model, first-class Evidence API contract, and reproducible HCIR-vs-RAG benchmark specification."
---

# HBLLM Evidence — Foundation Blueprint & Benchmark Specification

> **Positioning:** *Every answer connected to its evidence.*
> **Strategic Role:** `HBLLM Evidence` is the first commercial application built on the shared `HBLLM / HCIR` core (`ADR 005`–`010`), establishing verifiable multi-document knowledge infrastructure before releasing the public `HBLLM Cognitive SDK` and `HBLLM Edge`.

---

## 1. Architectural Decisions Locked

1. **Multi-Tenant vs. Multi-Project Hierarchy (`tenant_id → project_id → collection_id → doc_id + revision_id`):**
   - `tenant_id` remains the hard storage, graph, and `CognitiveSystemRegistry` isolation key.
   - Within a tenant, documents belong to a `project_id` and `collection_id` with explicit revision lineage (`revision_id`, `doc_lineage_id`).
   - Project-level authorization MUST fail closed across retrieval, span reconstruction, and graph traversal via an `authorized_project_ids` (or `project_ids`) JWT claim in `JWTAuthMiddleware` (`hbllm/serving/auth.py`), mirroring how `authorized_scene_ids` already scopes multimodal room access.
2. **Domain-Independent Core vs. Industry Plugins (Invariant #7):**
   - `hbllm/hcir/**` and `core/rust/` implement only universal cognition: multi-document collections, revision lineage, normalized quantities/units/intervals, temporal validity windows, cross-document graph traversal, and evidence bundles.
   - Industry-specific schemas, clause parsers, CSI MasterFormat mappings, RFI/change-order workflows, and customer report templates belong strictly in `plugins/hbllm_evidence_aec/` (Engineering & Construction) and `plugins/hbllm_evidence_sw/` (Software Engineering Pilot #0) — never in core.
3. **Verifiable Core + Optional Private Prose:**
   - Pure-HCIR (`0 LLM tokens`) independently executes indexing, retrieval, multi-hop graph traversal, 4-way conflict classification, and byte-level provenance verification.
   - An optional `BoundedLLMTransducerProvider` (`<= 16,384`-token window, ADR 008 Phase P4) may format an already-verified `EvidenceBundle` into natural-language executive prose, but MUST NEVER control retrieval, suppress conflicts, or override HCIR findings.
4. **Evidence as a First-Class API (Foundation of the Future Cognitive SDK):**
   - The service never returns bare generated prose. Every query returns hydrated verbatim quotes, document/revision metadata, exact page/section/byte provenance, cross-document reasoning paths, classified conflict pairs, human-review escalation status (`ADR 010` `/v1/interventions`), and a replayable `execution_id`.

---

## 2. Multi-Document Collection Schema (Authoritative Document Registry)

All extensions to `hbllm/hcir/stores/span_store.py` (`SQLiteSpanStore`, `InMemorySpanStore`) and `hbllm/hcir/stores/postgres_span_store.py` (`PostgresSpanStore`) preserve default single-document behavior (`project_id="default"`, `collection_id="default"`, `revision_id="rev-1"`) while avoiding duplicated governance state on `VerbatimSpan` / `hcir_spans`.

### `DocumentManifest` & `hcir_documents` (Authoritative Registry)

| Field / Column | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `project_id` | `TEXT NOT NULL` | `"default"` | Project authorization and scoping key inside `tenant_id`. |
| `collection_id` | `TEXT NOT NULL` | `"default"` | Logical multi-document collection (e.g., `"proj-alpha-specs"`). |
| `revision_id` | `TEXT NOT NULL` | `"rev-1"` | Immutable revision identifier for this document snapshot. |
| `doc_lineage_id` | `TEXT NOT NULL` | `""` | Shared lineage key tying revisions of the same logical document together. |
| `effective_from` | `TEXT NULL` | `None` | ISO-8601 date/timestamp when this document/revision takes effect. |
| `effective_until` | `TEXT NULL` | `None` | Optional ISO-8601 end of validity window. |
| `approval_status` | `TEXT NOT NULL` | `"draft"` | `"draft" \| "approved" \| "superseded" \| "archived" \| "rejected"` (`is_immutable` once approved/superseded/archived). |
| `supersedes_doc_id` | `TEXT NULL` | `None` | Predecessor `doc_id` completely replaced by this revision. |
| `amends_doc_id` | `TEXT NULL` | `None` | Predecessor `doc_id` selectively amended by this revision. |
| `amended_clauses_json` | `TEXT NOT NULL` | `"[]"` | Specific clause/section identifiers amended (empty = full). |
| `ingested_at` | `REAL / DOUBLE` | `created_at` | Unix timestamp when the revision bytes were ingested. |
| `approved_at` | `TEXT NULL` | `None` | Distinct ISO-8601 timestamp when governance approval was granted. |
| `doc_metadata_json` | `TEXT NOT NULL` | `"{}"` | Opaque plugin-defined metadata (doc type, author, discipline). |

> **No Duplicated Authority on `VerbatimSpan`:** `hcir_spans` remains a pure lossless byte/hash store (`span_id`, `doc_id`, `ordinal`, `byte_start..context_byte_end`, `content_hash`, `section_path_json`, `symbols_json`). Project, collection, revision, temporal, and approval filtering resolve authoritatively against `hcir_documents` (`ISpanStore.list_documents`, `list_collection_spans`, `get_revision_lineage`, `update_document_governance`).

### Indexing & Navigation Extensions
- **`HybridSpanIndex` & Rust `NativeHybridSpanIndex` (`hbllm/hcir/stores/hybrid_span_index.py`, `rust/semantic_search/src/hybrid_index.rs`):** `query(...)` enforces `doc_ids`, `project_id`, `collection_id`, `authorized_project_ids`, `as_of_date`, and `include_superseded` (failing closed with `ValueError` if scope filters are supplied without `span_store`, and `PermissionError` on unauthorized `project_id`).
- **`HierarchicalCorpusIndex` (`hbllm/hcir/memory/hierarchical_index.py`):** `build_collection_from_span_store(...)` constructs per-document maps plus cross-document `PART_OF`, `SUPERSEDES`, `AMENDS`, `REFERENCES`, and `DEPENDS_ON` links scoped by `(tenant_id, project_id, collection_id)`.

---

## 3. Cross-Document Graph Relationships

`hbllm/hcir/nodes.py` (`HCIREdgeType`) already includes `defines`, `references`, `depends_on`, `requires`, `derived_from`, `contradicts`, `supports`, `refines`, `applies_to`, `before`, `after`, `during`, `valid_until`, and `expires`.

Add two domain-independent document-lineage edge types to `HCIREdgeType`:

- `SUPERSEDES = "supersedes"` — Document/revision B completely replaces predecessor A's scope or value for overlapping validity windows.
- `AMENDS = "amends"` — Document/revision B selectively modifies specific clauses/attributes of A while leaving unmodified clauses of A in force.

### Cross-Document Linking & Traversal (`rust/knowledge_graph/src/lib.rs` & `ContextNavigatorOperator`)
- `NativeCrossSpanGraph` (Rust) and `PythonCrossSpanGraph` track edge ownership (`edge_docs`) and enforce `allowed_docs` boundaries across `neighbors`, `bfs_shortest_path`, and `extract_subgraph` so cross-document graph traversal never crosses tenant, project, or collection boundaries.
- `ContextNavigatorOperator.navigate_collection(...)` (`hbllm/hcir/reasoning/operators/context_navigator.py`) supports `LOCAL`, `MULTI_HOP`, `GRAPH_REASONING`, `GLOBAL_ENUMERATION`, and `GLOBAL_AUDIT` across authorized project collections with `as_of_date` temporal filtering and 4-way conflict payloads.

---

## 4. Domain-Independent Quantitative, Temporal & 4-Way Conflict Model

### `QuantitativeClaim` Contract (`hbllm/hcir/reasoning/quantitative_conflicts.py`)
Extracted deterministically (zero LLM) from declarative spans into a universal structured claim:

```text
QuantitativeClaim(
    claim_id, doc_id, revision_id, doc_lineage_id, span_id,
    section_path, clause_ref, subject_tokens, scope_qualifiers,
    operator,               # eq | gte | lte | gt | lt | range | tolerance
    value_low, value_high, unit,
    canonical_low, canonical_high, canonical_unit,
    polarity, raw_text, sentence_index,
    effective_from, effective_until, approval_status
)
```

### Universal Unit Normalization ALU (`rust/knowledge_graph/src/quantity_alu.rs` + Python Parity)
Deterministic SI/IEC normalization exported on `hbllm_knowledge_graph` (`dimensions_compatible`, `normalize_quantity`, `intervals_compatible`) with exact Python fallback and explicit 3-tier tolerance separation:
- **Exact Dimensional Math (Default):** `intervals_compatible(..., rel_tol=1e-6, abs_tol=0.0)` keeps distinct numbers (`100.0 mm` vs `100.5 mm`) separated; `dimensions_compatible(unit_a, unit_b)` checks physical dimension compatibility without conflating unrelated units.
- **Physical Measurement Uncertainty (`tolerance` Intervals):** Assertions expressing explicit ± bounds (`100.0 ± 1.0 mm` → `[0.0990, 0.1010] m`) remain compatible when intervals overlap.
- **Domain Acceptance Policy (`AcceptanceTolerancePolicy`):** Explicit per-unit `rel_tol` / `abs_tol` policy passed by plugins or callers at analysis time, never hardcoded in the Rust/Python ALU.
- **Supported Dimensions:** Length (`mm..ft` → `m`), Pressure (`Pa..bar` → `Pa`), Mass (`mg..oz` → `kg`), Duration (`ms..days` → `s`), Data Size/Throughput (`B..TB`, `req/s`), Temperature (`C`, `K`, `F` → `K`), Thermal/Dimensionless (`R-value`, `%`).

### 5-Way Epistemic Conflict Taxonomy
Given two claims `C1` (from `Doc A`) and `C2` (from `Doc B`) sharing the same normalized `(subject, attribute)` whose value intervals are incompatible (or whose lexical polarity opposes via `contradiction_utils.py`):

1. **`GENUINE_CONTRADICTION`**
   - Overlapping `scope_qualifiers`, overlapping temporal validity `[effective_from, effective_until]`, incompatible canonical intervals (e.g., `10 MB` vs `4096 KB`; `>= 365 days` vs `90 days`; `120 mm` vs `0.10 m`), and **no** `SUPERSEDES`/`AMENDS` lineage between `Doc A` and `Doc B`.
   - **Action:** Flag for human review (`requires_human_review = True`).
2. **`LEGITIMATE_SUPERSESSION`**
   - Incompatible values on the same `(subject, attribute, scope)`, where `Doc B` has a `SUPERSEDES` or `AMENDS` edge to `Doc A` (or `Doc B` is a strictly later `active` revision in the same `doc_lineage_id`).
   - **Action:** Not an error — record as expected revision lineage (`requires_human_review = False`).
3. **`STALE_REFERENCE_CONFLICT`**
   - An `active` downstream `Doc C` (`REFERENCES` or `DEPENDS_ON` `Doc A`) still asserts or enforces `Doc A`'s superseded value even though approved `Doc B` `SUPERSEDES`/`AMENDS` `Doc A`.
   - **Action:** Flag as high-priority actionable conflict for human review (`requires_human_review = True`).
4. **`SCOPED_DIFFERENCE`**
   - Different values for the same `(subject, attribute)` whose `scope_qualifiers` are disjoint (e.g., `production` vs `staging`; `interior slab-on-grade` vs `exterior foundation footings`) OR whose temporal validity windows are disjoint.
   - **Action:** Not a contradiction — preserve both scoped facts cleanly (`requires_human_review = False`).
5. **`INDETERMINATE`**
   - Incompatible claims where scope alignment cannot be resolved mechanically (e.g., one assertion carries explicit `scope_qualifiers` while the other is unscoped).
   - **Action:** Escalate to human review (`requires_human_review = True`) rather than guessing either `GENUINE_CONTRADICTION` or `SCOPED_DIFFERENCE`.

### Persistent Incremental `hcir_claims` Store (`hbllm/hcir/stores/claim_store.py`)
`IClaimStore` (`InMemoryClaimStore`, `SQLiteClaimStore`, `PostgresClaimStore`) persists extracted, unit-normalized `IndexedClaimRecord` entries keyed by `(tenant_id, doc_id)` alongside `hcir_claim_doc_state` (`doc_content_hash`), without duplicating mutable governance fields from `hcir_documents`:
- **`ingest_text` / `ingest_stream` Invalidation:** Re-ingesting a document invalidates stale cached rows via `claim_store.delete_document_claims(tenant_id, doc_id)`.
- **Incremental Indexing (`index_collection_claims`):** Skips unchanged documents whose `manifest.content_hash` already matches `hcir_claim_doc_state` and re-indexes only new/revised documents.
- **Unit-Bucketed Audit (`CollectionConflictAnalyzer`):** Hydrates cached claims from `claim_store` against authoritative `DocumentManifest` records, cutting redundant per-query NLP extraction during `GLOBAL_AUDIT`.

### Clause-Level Verbatim Localization, Precision Pruning & Abstention (`evidence_bundle.py`, `context_navigator.py`)
- **Localization:** `localize_span_excerpt(...)` locates exact verbatim line windows (`localized_excerpt`, UTF-8 byte offsets `localized_byte_start..localized_byte_end`, and `clause_ref`) inside each `EvidenceItem`.
- **Query-Mode Retrieval Policies:** `ContextNavigatorOperator.navigate_collection(...)` applies mode-specific precision controls: non-linear focus-term coverage (`0.50 * frac^2`), `score_margin_ratio` pruning (`0.72`), shortest-path seed-doc scoping in `MULTI_HOP`, multi-term focus filtering in `GLOBAL_ENUMERATION`, and conflict-focused pruning in `GLOBAL_AUDIT`.
- **Explicit Abstention:** When `LOCAL` or `MULTI_HOP` candidates fall below `min_relevance_score` or lack focus alignment, `EvidenceBundle` sets `abstained=True`, `items=()`, `confidence=0.0`, and `abstention_reason`.

---

## 5. First-Class Evidence API Contract (`/v1/evidence/*` & Future SDK)

Built on top of `LargeIOService` (`hbllm/serving/large_io_service.py`) and `InterventionService` (`hbllm/hcir/kernel/interventions.py`), sharing `JWTAuthMiddleware` and `CognitiveSystemRegistry`:

| Method & Path | Purpose | Key Request / Response Contract |
| :--- | :--- | :--- |
| `POST /v1/evidence/collections` | Create/register project collection | `{project_id, collection_id, name, metadata}` |
| `GET /v1/evidence/collections` | List authorized tenant/project collections | Optional `?project_id=...`; filtered by JWT `project_ids` claim |
| `POST /v1/evidence/collections/{collection_id}/documents` | JSON or base64 ingest with revision immutability | `{doc_id, content \| content_base64, filename, revision_id, doc_lineage_id, approval_status, supersedes_doc_id, amends_doc_id}` (`409` on immutable overwrite) |
| `POST /v1/evidence/collections/{collection_id}/documents/upload` | Multipart structure-preserving upload (`.md/.txt/.html/.csv/.tsv/.docx/.xlsx/.epub/.pdf`) | Extracts tables/headings/PDF `page_boundaries` via `hbllm/serving/document_extractors.py` & indexes `hcir_claims` |
| `GET /v1/evidence/collections/{collection_id}/documents` | List authoritative document manifests | `?project_id=...&as_of_date=...&include_superseded=...` |
| `POST /v1/evidence/collections/{collection_id}/query` | Multi-doc retrieval, reasoning, conflict audit & optional prose | `{project_id, query, mode, as_of_date, include_superseded, tolerance_policy, use_transducer, top_k}` → `EvidenceResponse` |
| `GET /v1/evidence/collections/{collection_id}/conflicts` | List all detected conflicts across collection by class | Filter by `conflict_class`, `doc_id`, `requires_human_review`, `as_of_date` |
| `POST /v1/evidence/conflicts/{conflict_id}/escalate` | Escalate a conflict into ADR 010 HITL `/v1/interventions` | Creates review ticket requiring `ADMIN`/`MEMBER` sign-off (`403` for `guest`) |
| `GET /v1/evidence/executions/{execution_id}` | Deterministic audit & execution replay record | Returns query params, hydrated items, graph hops, span hashes, and timing |

### `EvidenceResponse` Payload Contract
- `execution_id`, `tenant_id`, `project_id`, `collection_id`, `as_of_date`, `mode`, `abstained`, `abstention_reason`, `confidence`, `provider_used`
- `answer` (deterministic structured summary; or `[ABSTAINED] ...` when below `min_relevance_score`; optional bounded-LLM prose when `use_transducer=True`)
- `evidence: list[HydratedEvidenceItem]` (`span_id`, `doc_id`, `revision_id`, `doc_lineage_id`, `approval_status`, `effective_from`, `page_number`, `clause_ref`, `section_path`, `byte_start`, `byte_end`, `localized_byte_start`, `localized_byte_end`, `content_hash`, `excerpt`, `localized_excerpt`, `full_span_excerpt`, `score`, `reasons`)
- `reasoning_paths: list[ReasoningPath]` (ordered `EdgeTriple` chains across documents)
- `conflicts: list[ClassifiedConflict]` (`conflict_id`, `conflict_class`, `doc_a`, `doc_b`, `span_a`, `span_b`, `claim_a_text`, `claim_b_text`, `canonical_unit`, `value_a_canonical`, `value_b_canonical`, `lineage_explanation`, `reasoning_path`, `requires_human_review`, `project_id`, `collection_id`, `execution_id`)
- `metrics: ExecutionMetrics` (`latency_ms`, `partitions_scanned`, `total_partitions`, `coverage_score`, `completeness_satisfied`, `budget_exhausted`, `llm_tokens_used`)

---

## 6. Benchmark Specification & Foundation Acceptance Criteria

Implemented in `benchmarks/evidence/` comparing systems on identical multi-document collections:
1. **`sw_arch_pilot_v1` (Pilot #0 — Software Architecture Repository):** 8 interconnected docs (`ADR-001`, `ADR-004`, `SVC-GATEWAY`, `INFRA-LB`, `SVC-AUTH`, `SEC-COMPLIANCE`, `OPS-BACKUP`, `RUNBOOK-ENV`), 10 questions spanning single-hop quotes, 3-hop dependency chains, unit-converted conflicts (`10 MB` vs `4096 KB`), retention contradictions (`>= 365 days` vs `90 days`), legitimate supersession (`ADR-001` → `ADR-004`), stale reference (`SVC-GATEWAY` citing `ADR-001`), scoped differences (`production` vs `staging`), global enumeration, and temporal `as_of_date`.
2. **`aec_project_pilot_v1` (Vertical #1 — Engineering & Construction Pack):** 8 interconnected docs (`SPEC-033000-RevA`, `CR-014-Approved`, `DWG-S102-Schedule`, `SPEC-072100`, `MEP-401-LoadCalc`, `RFI-088-Approved`, `QA-INSPECTION-PLAN`, `CONTRACT-GC-01`), 10 questions including *"Which project specifications or schedules conflict with the latest approved change request CR-014?"*, legitimate supersession (`35 MPa` → `40 MPa`), scoped difference (`30 MPa` interior slab vs `40 MPa` exterior footing), unit-converted conflict (`120 mm` vs `0.10 m`), stale references (`DWG-S102-Schedule`, `QA-INSPECTION-PLAN`), multi-hop chain, global enumeration, and temporal `as_of_date`.

### Evaluation Metrics & Foundation Milestone Acceptance Gates

| Metric | Definition | Target Gate (Post-Milestone) |
| :--- | :--- | :--- |
| **Answer Term Recall** | Fraction of expected answer facts present without asserting forbidden stale/false facts | `>= 0.90` |
| **Evidence Recall** | Fraction of ground-truth `ExpectedEvidenceAnchor` substrings retrieved from exact `doc_id` | `>= 0.90` |
| **Citation Precision** | Fraction of returned excerpts verified verbatim in source document & relevant to query | `>= 0.95` |
| **Conflict F1** | Precision/Recall of `(doc_a, doc_b, conflict_class)` on genuine + stale-reference conflicts | `>= 0.85` |
| **Non-Contradiction False Positives** | Count of `legitimate_supersession` or `scoped_difference` misflagged as contradictions | `0` |
| **LLM Tokens (Pure-HCIR Core)** | External LLM tokens consumed during retrieval, traversal, and conflict detection | `0` |

### Published Methodology & Limitations
- The conventional RAG baseline (`ConventionalChunkedRAGBaseline`) uses fixed overlapping character chunks (`600` chars, `100` overlap) with L2-normalized TF-IDF cosine top-`k` retrieval and heuristic chunk conflict checks (with an optional `embed_fn` hook for external dense embeddings).
- Current limitations tracked openly in benchmark reports: curated English technical Markdown datasets (`8` docs each) do not yet measure noisy scanned OCR tables or dense semantic paraphrases without shared terminology — those belong to Stage 2 ingestion & dense-hybrid benchmarks.

---

## 7. Commercial Evidence Workspace & Vertical Starter Packs (Phase 3C)

- **Customer-Facing Evidence Explorer (`hbllm/serving/routes/evidence_ui.py`):** Self-contained 3-pane web workspace served at `GET /evidence` with strict CSP + `X-Content-Type-Options: nosniff` headers. Connects exclusively over JWT-authenticated `/v1/evidence/*` and `/v1/interventions/*` endpoints for document uploads (`.pdf`, `.docx`, `.xlsx`, `.csv`, `.md`, `.txt`), `As-Of Date` revision filtering, localized verbatim citation inspection, `Audit Replay` JSON inspection, conflict triage, and human sign-off resolution.
- **Engineering & Construction Pack (`plugins/hbllm_evidence_aec/`):** CSI MasterFormat classification, strict vs. field construction tolerance policies (`aec_tolerance_policy`), contractual order-of-precedence recommendation (`recommend_governing_document`), Markdown AEC audit reports, and 8-document pilot loader (`load_aec_pilot_into_service`).
- **Software Architecture & Compliance Pack (`plugins/hbllm_evidence_sw/`):** Artifact classification (`SEC-*`, `ADR-*`, `SVC-*`, `INFRA-*`, `RUNBOOK-*`, `OPS-*`), strict vs. SLO tolerances (`sw_tolerance_policy`), governance precedence (`recommend_governing_policy`), Markdown drift/compliance audit reports, and 8-document pilot loader (`load_sw_pilot_into_service`).

---

## 8. Pilot-Grade Hardening, Rust Batch Audit & Messy Multi-Format Benchmark v2 (Phase 4A)

- **Rust Batch Pairwise Claim Audit (`rust/knowledge_graph/src/quantity_alu.rs`):** Implements a GIL-free inverted-index pairwise claim comparator `find_incompatible_claim_pairs(operators, lows, highs, token_sets, rel_tol, abs_tol, min_shared_tokens)` exported via PyO3 on `hbllm_knowledge_graph` with exact Python reference fallback (`_py_find_incompatible_claim_pairs`) in `hbllm/hcir/reasoning/quantitative_conflicts.py`. `CollectionConflictAnalyzer.analyze_collection` buckets indexed claims by `canonical_unit` and delegates topic-token intersection + tolerance-aware interval incompatibility filtering to Rust.
- **Bounded `GLOBAL_AUDIT` Hydration (`hbllm/hcir/reasoning/operators/context_navigator.py`):** Deduplicates scored evidence spans per `(doc_id, span_id)` in `best_by_span`, caps structured `ContradictionLink` records at `256`, and bounds `store.get_span` hydration to top `max(max_items * 3, 48)` spans after score-margin pruning.
- **Durable 3-Backend `IEvidenceAuditStore` (`hbllm/hcir/stores/evidence_audit_store.py`):** Persists `hcir_evidence_collections`, `hcir_evidence_executions`, and `hcir_evidence_conflicts` across `InMemoryEvidenceAuditStore`, `SQLiteEvidenceAuditStore`, and `PostgresEvidenceAuditStore` with strict `tenant_id` / `project_id` isolation. `LargeIOService` binds cleanly to the configured backend, survives full process restarts with `rehydrate_on_boot=True`, and preserves HITL `intervention_id` links created via `POST /v1/evidence/conflicts/{conflict_id}/escalate` even when the same conflict is re-observed on later audits.
- **Messy Multi-Format Enterprise Benchmark v2 (`benchmarks/evidence/messy_suite.py`, `runner.py --messy`):** Evaluates 30 hermetic enterprise documents spanning real OOXML `.docx` (`6`), multi-sheet `.xlsx` (`5`), `.csv` (`5`), multi-page FlateDecode `.pdf` (`4`), and noisy `.md` (`10`) through `extract_bytes_document` and `LargeIOService(use_transducer=False)` across 12 queries (multi-page PDF `page_number` & `clause_ref` localization, `as_of_date` historical supersession, cross-format `GENUINE_CONTRADICTION`, `LEGITIMATE_SUPERSESSION`, `STALE_REFERENCE_CONFLICT`, `INDETERMINATE` scope asymmetry, and 4 off-topic fail-closed abstention checks).




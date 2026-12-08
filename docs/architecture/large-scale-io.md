---
title: "Large-Scale Out-of-Core Cognitive I/O"
description: "Architecture of HBLLM's P0–P4 Large-Scale Input & Output pipeline: lossless SQLiteSpanStore, Rust span_ops, HybridSpanIndex, HierarchicalCorpusIndex, ContextNavigatorOperator, OutputCompiler DAG, bounded <=16k transducers, symbolic math corpus discovery, and out-of-core SFT/DPO training."
---

# Large-Scale Out-of-Core Cognitive I/O (`P0`–`P4`)

HBLLM treats **total information volume** and **neural working memory** as orthogonal concerns ([ADR 008](../adr/0008-large-scale-out-of-core-io-and-verified-cognition.md)). Millions of input tokens ingest losslessly into tenant-partitioned out-of-core storage, organize into hierarchical HCIR graphs, are queried via bounded map-reduce sweeps, and compile into 50k–500k+ token outputs through verified dependency DAGs — with **0 LLM tokens** required in the core runtime.

---

## End-to-End Cognitive I/O Pipeline

```mermaid
flowchart TB
    IN["Large Input Stream (1M+ Tokens)<br/>Codebases, Specs, Books, Math Corpora, JSONL"] --> RUSTCHUNK

    subgraph P0["Phase P0: Lossless Out-of-Core Substrate"]
        RUSTCHUNK["native_chunk_and_extract + HBZ1 Compression<br/>(rust/semantic_search/span_ops.rs | Python fallback)"]
        STORE["SQLiteSpanStore / InMemorySpanStore<br/>(hcir_spans, hcir_documents, pooled + batch reads)"]
        HINDEX["HybridSpanIndex (NativeHybridSpanIndex)<br/>Exact + Symbol + BM25 + TF-IDF Sparse + Optional DenseVectorIndex"]
        RUSTCHUNK --> STORE & HINDEX
    end

    subgraph P1["Phase P1: Persistent Cognitive Structure"]
        HIER["HierarchicalCorpusIndex<br/>L0 Span → L1 Section → L2 GlobalCorpusMap"]
        GRAPH["NativeCrossSpanGraph (rust/knowledge_graph)<br/>DEFINES · REFERENCES · DEPENDS_ON · CONTRADICTS"]
        HIER <--> GRAPH
    end

    subgraph P2["Phase P2: Out-of-Core Navigation & Evidence"]
        NAV["ContextNavigatorOperator<br/>LOCAL · MULTI_HOP · GLOBAL_ENUM · GLOBAL_AGG · GLOBAL_AUDIT · GRAPH"]
        BUNDLE["EvidenceBundle<br/>(Provenance-Verified, Bounded <= 8k Tokens)"]
        NAV -->|"Rayon Parallel Filter + Batch Reads"| BUNDLE
    end

    subgraph P3["Phase P3: Verified Large Output Compiler"]
        DAG["OutputCompiler (Concurrent Wave DAG)<br/>Bounded SynthesisContext (<= 8k Tokens)"]
        VER["ContractRegistry + ContradictionOperator<br/>+ Tier-2 Sandboxed CompilerUnitVerifier"]
        REPAIR["Targeted Local Unit Repair + Stream Serialization (500k+)"]
        DAG --> VER -->|"Fail: Local Patch"| REPAIR --> DAG
    end

    subgraph P4["Phase P4 & Downstream Extensions (Optional <= 16k Neural Window)"]
        TRANS["BoundedLLMTransducerProvider + OpenAICompatibleDenseVectorIndex (plugins/)"]
        SERVE["LargeIOService (/v1/large-io/* + /v1/chat/completions auto-route)"]
        MATH["MathematicalCorpusEngine<br/>Zero-Hardcoded Symbolic Ops, Induction & Falsification"]
        TRAIN["OutOfCoreTrainingCorpus + ReadingCurriculumIngestor.ingest_span_store<br/>+ Verified SFT / DPO Preference Pair Export"]
    end

    P0 --> P1 --> P2 --> P3
    P2 & P3 <--> P4
```

---

## 1. Phase P0 — Lossless Span Store & Rust Kernels

**Modules:** `hbllm.hcir.stores.span_store`, `hbllm.hcir.stores.hybrid_span_index`, `rust/semantic_search/src/span_ops.rs`

- **Lossless Disjoint Tiling & Authoritative Document Registry:** `ingest_text` / `ingest_stream` partition byte streams into contiguous canonical slices (`[byte_start, byte_end)`) aligned on Markdown headings, function/class headers, paragraphs, and valid UTF-8 codepoint boundaries, storing optional overlap separately in `[context_byte_start, context_byte_end)`. `hcir_documents` (`DocumentManifest`) serves as the authoritative multi-project collection and immutable revision registry (`project_id`, `collection_id`, `revision_id`, `doc_lineage_id`, `effective_from`, `effective_until`, `approval_status`, `supersedes_doc_id`, `amends_doc_id`, `amended_clauses`, `ingested_at`, `approved_at`) with idempotent SQLite/PostgreSQL schema migrations and `RevisionImmutabilityError` enforcement.
- **Transparent `HBZ1` Compression, Pooling & PostgreSQL Parity:** `SQLiteSpanStore` reuses a thread-locked connection cleanly (with `weakref.finalize` cleanup) and `PostgresSpanStore` activates automatically when `HBLLM_DATABASE_URL` points to PostgreSQL. Both compress payloads `>= 256` bytes with `HBZ1`-prefixed zlib frames when space is saved while passing legacy or corrupted raw bytes straight through so BLAKE3 tamper detection (`reconstruct_bytes(..., verify_hashes=True)`) remains exact.
- **Batched Multi-Span I/O:** `read_spans_bytes_batch` and `read_spans_text_batch` execute chunked `IN (...)` queries (`450` IDs/batch) for fast reconstruction, global sweeps, and training replay.
- **Four-Channel Incremental & Disk-Backed Hybrid Search:** `NativeHybridSpanIndex` fuses exact substring offsets, case-preserving symbol postings, BM25 lexical scores, and TF-IDF cosine via Reciprocal Rank Fusion (`RRF`), with `doc_ids` / project / collection / temporal `as_of_date` filtering, SQLite disk-backed postings in `HybridSpanIndex` for bounded-RAM multi-million-span ingestion, and optional `DenseVectorIndex` support (`encode_span` / `encode_query`).

---

## 2. Phase P1 & P2 — Hierarchy, Cross-Span Graph & Map-Reduce Navigation

**Modules:** `hbllm.hcir.memory.hierarchical_index`, `hbllm.hcir.reasoning.evidence_bundle`, `hbllm.hcir.reasoning.operators.context_navigator`, `hbllm.hcir.reasoning.quantitative_conflicts`

1. **`HierarchicalCorpusIndex`** aggregates spans into L1 `SectionNode`s (exported symbols, entities, claims) and an L2 `GlobalCorpusMap` directory, and builds multi-document project collection graphs (`build_collection_from_span_store`) linking `PART_OF`, `SUPERSEDES`, `AMENDS`, `REFERENCES`, and `DEPENDS_ON` across documents.
2. **`NativeCrossSpanGraph`** links symbols, documents, and claims with `DEFINES`, `REFERENCES`, `DEPENDS_ON`, `DERIVED_FROM`, `SUPERSEDES`, `AMENDS`, and `CONTRADICTS` edges while enforcing `allowed_docs` project/collection boundaries in Rust and Python.
3. **`ContextNavigatorOperator`** executes budget-governed retrieval (`navigate` for single-doc and `navigate_collection` for multi-doc project collections) and deterministic partition map-reduce in six modes (`LOCAL`, `MULTI_HOP`, `GLOBAL_ENUMERATION`, `GLOBAL_AGGREGATION`, `GLOBAL_AUDIT`, `GRAPH_REASONING`). `CollectionConflictAnalyzer` combines Rust `quantity_alu` unit normalization/interval checks (`hbllm_knowledge_graph`) with revision lineage and universal scopes to separate `GENUINE_CONTRADICTION`, `LEGITIMATE_SUPERSESSION`, `STALE_REFERENCE_CONFLICT`, and `SCOPED_DIFFERENCE`.

---

## 3. Phase P3 — Verified Large Artifact DAG Compiler

**Modules:** `hbllm.hcir.planning.contract_registry`, `hbllm.hcir.planning.output_compiler`

- **`ContractRegistry`** enforces eight typed contract kinds (`FORMAT`, `SYMBOL`, `TYPE`, `API`, `TERMINOLOGY`, `DEPENDENCY`, `INVARIANT`, `CLAIM`) across unit boundaries.
- **`OutputCompiler`** computes acyclic topological waves (`compute_waves`), synthesizes independent units concurrently (`ThreadPoolExecutor`) from a `<= 8k`-token `SynthesisContext`, runs `ContractRegistry.validate_unit`, audits candidate claims against prior verified units using **`ContradictionOperator`** over immutable `FrozenGraphView` snapshots, invokes custom `UnitVerifier`s (e.g. `CompilerUnitVerifier`), and runs targeted local repair **only on failing units** cleanly preserving verified siblings.
- Verified outputs flush directly to `ISpanStore` (`keep_in_memory=False`), support checkpoint/resume (`resume_from`), commit `GoalNode` / `ConceptNode` / `PART_OF` / `DEPENDS_ON` / `CONTRADICTS` provenance transactionally, and stream incrementally via `stream_serialize` / `serialize_files`.

---

## 4. Phase P4, Symbolic Math Discovery & Out-of-Core Training

- **Serving & Optional Plugins (`hbllm.serving.large_io_service`, `plugins/llm_scaffold/`, `plugins/compiler-verification/`):**
  - `build_cognitive_system()` provisions each tenant's `SQLiteSpanStore` (`spans.db`), `HybridSpanIndex`, and `HierarchicalCorpusIndex` on `KernelServices`; `CognitiveSystemRegistry` binds per-tenant `LargeIOService.from_cognitive_system(system)` instances serving `/v1/large-io/ingest`, `/query`, `/compile`, and `/discover-math` alongside automatic oversized routing in `/v1/chat` and `/v1/chat/completions`.
  - Optional `BoundedLLMTransducerProvider` enforces a hard `<= 16,384`-token prompt ceiling (`attach_bounded_transducer_from_env`); optional `OpenAICompatibleDenseVectorIndex` supplies LRU-cached embeddings (`attach_dense_vector_index_from_env`); `CompilerUnitVerifier` runs Tier-2 `run_sandboxed_command` syntax/test checks.
- **Symbolic Math Discovery from `1M+` Corpora (`hbllm.hcir.reasoning.mathematical_corpus_bridge`):**
  - `MathematicalCorpusEngine` scans distant empirical examples, axioms, and conjectures across ingested spans using `ContextNavigatorOperator` and feeds them into `MathematicalDiscoveryOperator` / `MathematicalTheoryEngine` (fixed-point dependency Peano rule synthesis with zero hardcoded domain math functions, equational + structural induction proving, counterexample falsification, tenant-scoped `SkillNode` / `LearnedRuleNode` / `BeliefNode` + `DERIVED_FROM` commits, and verified report compilation).
- **Out-of-Core Training & Verified Dataset Export (`hbllm.training.out_of_core_training`, `hbllm.hcir.language.reading_curriculum`):**
  - `OutOfCoreTrainingCorpus` streams JSONL corpora into `SQLiteSpanStore` with bounded per-batch reads and hard-span replay via `TrainingMemory.get_hard_span_refs()` (`plugins/hbllm_hf_trainer`).
  - `ReadingCurriculumIngestor.ingest_span_store(...)` performs resumable hash-checkpointed Track T4 reading + `ContradictionOperator` audits directly over `ISpanStore`.
  - `compile_verified_training_datasets(...)`, `export_sft_examples(...)`, and `export_dpo_preference_pairs(...)` capture failed `OutputCompiler` repair attempts into verified instruction and preference JSONL datasets.


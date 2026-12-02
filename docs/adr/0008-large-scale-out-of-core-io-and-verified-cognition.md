# ADR 0008: Large-Scale Out-of-Core Cognitive I/O, Bounded Transduction & Verified Artifact Compilation

- **Status:** Implemented (`P0`–`P4` + Rust Span Kernels + Math/Training Extensions Verified)
- **Date:** 2026-12-02
- **Extends:** [ADR 004](0004-pure-hcir-cognitive-os.md), [ADR 005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), [ADR 007](0007-canonical-hcir-textual-representation.md)

---

## Context

Conventional neural assistants couple **total task volume** to **model context length**, forcing 1M-token inputs into expensive KV caches and relying on single-pass autoregressive streams to produce 50k–500k+ token outputs. Under HBLLM's core invariants, total information volume and neural working memory are separate concerns:

- **Input/Output Volume:** Bounded by persistent storage and deterministic computation (`1M+` input tokens, `500k+` output tokens).
- **Working Memory Set:** Bounded by the active HCIR retrieval frontier, verification contracts, and optional bounded neural transducer windows (`<= 16,384` tokens).
- **Zero Core LLM Dependency:** `hbllm/hcir/**` remains 100% LLM-free across ingestion, indexing, graph traversal, reasoning, mathematical discovery, artifact compilation, and verification.

---

## Decision

Implement a five-phase out-of-core Cognitive I/O pipeline natively inside HCIR and `hbllm.serving`, accelerated by Rust PyO3 kernels with pure-Python fallback parity:

1. **Phase P0 — Lossless Out-of-Core Input Substrate (`hbllm.hcir.stores.span_store`, `hybrid_span_index`, `rust/semantic_search/src/span_ops.rs`):**
   - Persist raw text/bytes in isolated SQLite (`hcir_spans`, `hcir_documents`) partitioned by `tenant_id` using UTF-8 and structurally aligned `VerbatimSpan` slices (~1k–2k tokens each, configurable overlap) with transparent `HBZ1` zlib compression, pooled connections, and chunked batch reads (`read_spans_bytes_batch`, `read_spans_text_batch`).
   - Guarantee bit-exact reconstruction (`reconstruct_bytes()` == original bytes) verified by BLAKE3/SHA-256 hashes.
   - Index spans incrementally in `NativeHybridSpanIndex` (`rust/semantic_search`) across four mandatory deterministic signals (exact substring, identifier/symbol postings, BM25 lexical, TF-IDF sparse cosine) fused via Reciprocal Rank Fusion (RRF), plus an optional `DenseVectorIndex` plugin hook.
   - Accelerate UTF-8 chunking, `HBZ1` compression, and Rayon parallel span scans in `rust/semantic_search/src/span_ops.rs` (`native_chunk_and_extract`, `compress_span_blob`, `native_filter_matching_indices`, `native_scan_terms_lines`).

2. **Phase P1 — Hierarchical Representation & Cross-Span Graph (`hbllm.hcir.memory.hierarchical_index`, `rust/knowledge_graph`):**
   - Build persistent three-level hierarchy: Level 0 (`VerbatimSpan`), Level 1 (`SectionNode` structural/symbol/claim summaries), and Level 2 (`GlobalCorpusMap`).
   - Connect distant definitions, references, dependencies, and contradictions with typed `DEFINES`, `REFERENCES`, `DEPENDS_ON`, `DERIVED_FROM`, and `CONTRADICTS` edges in `NativeCrossSpanGraph`.

3. **Phase P2 — Budgeted Map-Reduce Navigation & `EvidenceBundle` (`hbllm.hcir.reasoning.operators.context_navigator`, `evidence_bundle.py`):**
   - Implement `ContextNavigatorOperator` (registered in `create_default_operator_registry()`) supporting six modes (`LOCAL`, `MULTI_HOP`, `GLOBAL_ENUMERATION`, `GLOBAL_AGGREGATION`, `GLOBAL_AUDIT`, `GRAPH_REASONING`) backed by Rayon partition sweeps and immutable, deduplicated, provenance-preserving `EvidenceBundle`s.

4. **Phase P3 — Verified Large Output Compiler (`hbllm.hcir.planning.output_compiler`, `contract_registry.py`):**
   - Represent multi-file code, Markdown, JSON, HTML, and text outputs as topological DAGs (`ArtifactBlueprint` / `ArtifactUnitSpec`) compiled across concurrent waves (`ThreadPoolExecutor`) within `<= 8k`-token per-unit `SynthesisContext`s.
   - Validate every unit against `ContractRegistry` (8 typed contract kinds), cross-unit `ContradictionOperator` belief audits (on immutable `FrozenGraphView`s), and pluggable `UnitVerifier`s (such as `CompilerUnitVerifier`), applying localized repair only to failing units and streaming verified output out-of-core (`stream_serialize`, `serialize_files`).

5. **Phase P4 & Downstream Extensions — Bounded Transducer, Symbolic Math & Out-of-Core Training:**
   - Isolate optional LLM calls behind `BoundedLLMTransducerProvider` (`plugins/llm_scaffold/transducer_provider.py`, strictly `<= 16,384` tokens) and optional dense embeddings behind `OpenAICompatibleDenseVectorIndex` (`plugins/llm_scaffold/dense_vector_plugin.py`).
   - Orchestrate persistent SQLite rehydration and `/v1/large-io/*` routes + `/v1/chat/completions` auto-routing via `LargeIOService`.
   - Extend the out-of-core pipeline to zero-hardcoded symbolic operator synthesis & theorem proving (`MathematicalCorpusEngine` in `hbllm.hcir.reasoning.mathematical_corpus_bridge`) and to neural/curriculum training (`OutOfCoreTrainingCorpus`, `ReadingCurriculumIngestor.ingest_span_store`, and verified SFT/DPO repair-trace dataset export via `compile_verified_training_datasets`).

---

## Consequences

- **Positive:**
  - `1M+`-token inputs ingest with `~2.2–2.6 MB` peak Python `tracemalloc` overhead; `500k+`-token multi-unit outputs stream cleanly with checkpoint/resume and `0` LLM tokens in core.
  - Rayon + batched SQLite reduced `1M`-token `global_enumeration_1m` from `6,880 ms` to `144 ms` and `large_output_500k_plus` from `12,742 ms` to `773 ms` on CPU.
  - All `no_llm` and `bounded_llm` workflows run deterministically with strict tenant scoping and pure-Python fallback parity.
- **Trade-offs & Guardrails:**
  - Maintaining Rust/Python behavioral parity (`use_native=True` vs. `False`) is mandatory and gated in `tests/unit/hcir/test_span_store_and_hybrid_index.py`.
  - Optional neural plugins live strictly under `plugins/`, never imported by `hbllm/` (`tests/unit/architecture/test_layering.py`).


# Memory API Reference

HBLLM's canonical memory substrate is **HCIR-native** (`TieredWorkspace`, `HCIRMemoryBackend`, `SQLiteEventStore`, `SQLiteSpanStore`, `LexicalOntologyStore`), storing episodic, semantic, procedural, value, and belief memories as typed, tenant-isolated graph nodes backed by `TransactionManager`.

---

## Pure-HCIR Memory Substrate (Canonical)

```mermaid
graph TB
    subgraph "HCIR Memory API"
        HMB["HCIRMemoryBackend<br/>(hbllm.hcir.adapters.hcir_memory_backend)"]
        ONT["LexicalOntologyStore<br/>(hbllm.hcir.stores.ontology_store)"]
        ES["SQLiteEventStore<br/>(hbllm.hcir.stores.sqlite_event_store)"]
    end

    subgraph "4-Tier Workspace (hbllm.hcir.workspace_tiers)"
        W["Working Tier (TaskFrame)"]
        B["Brain Tier (Session)"]
        P["Persistent Tier (Lifelong)"]
        M["Meta Tier (Telemetry / Competence)"]
    end

    HMB --> W --> B --> P --> M
    P <--> ES
```

### `HCIRMemoryBackend`

**Module:** `hbllm.hcir.adapters.hcir_memory_backend.HCIRMemoryBackend`

```python
from hbllm.hcir.adapters.hcir_memory_backend import HCIRMemoryBackend
from hbllm.hcir.workspace_tiers import TieredWorkspace

tiered = TieredWorkspace()
backend = HCIRMemoryBackend(tiered_workspace=tiered)

ep_id = await backend.store_episode(
    summary="Verified backup checksum",
    outcome="All shards valid",
    reward=0.95,
    tenant_id="tenant-alpha",
)
matches = await backend.search_across_memory_types(
    query="backup", tenant_id="tenant-alpha", limit=10
)
```

### `SQLiteEventStore`, `SQLiteSpanStore`, `HybridSpanIndex`, & `LexicalOntologyStore`

- **`SQLiteEventStore`** (`hbllm.hcir.stores.sqlite_event_store`): Hash-chained event log with `append()`, `get_events()`, `compact()`, `verify_chain_integrity()`, and `max_events` bounded compaction.
- **`SQLiteSpanStore` / `InMemorySpanStore`** (`hbllm.hcir.stores.span_store`): Multi-tenant out-of-core verbatim span store (`ingest_text()`, `ingest_stream()`, `reconstruct_bytes()`, `read_spans_bytes_batch()`, `read_spans_text_batch()`, `list_all_documents()`) featuring pooled SQLite connections, `HBZ1` zlib compression, and Rust `hbllm_semantic_search` chunking/scan parity (`has_native_span_ops()`).
- **`HybridSpanIndex` & `HierarchicalCorpusIndex`** (`hbllm.hcir.stores.hybrid_span_index`, `hbllm.hcir.memory.hierarchical_index`): Incremental 4-signal RRF search (exact, symbol, BM25, sparse TF-IDF, optional `DenseVectorIndex`) paired with L0–L2 structural corpus maps and `NativeCrossSpanGraph` (`DEFINES`, `REFERENCES`, `DEPENDS_ON`, `CONTRADICTS`).
- **`LexicalOntologyStore`** (`hbllm.hcir.stores.ontology_store`): SQLite lexical/taxonomic store supporting `lookup()`, `has_word()`, `is_a()`, `get_hypernyms()`, `fuzzy_lookup()`, and `stats()`.

---

## Driver Entity Knowledge Graph (`hbllm.drivers.knowledge_graph`)

For driver and codebase indexing outside the Pure-HCIR cognitive loop (`CognitiveBlackbox`), lightweight entity-relation graph utilities live in `hbllm.drivers.knowledge_graph`:

```python
from hbllm.drivers.knowledge_graph import Entity, KnowledgeGraph, Relation

kg = KnowledgeGraph()
```

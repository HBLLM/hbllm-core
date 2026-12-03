---
title: "Memory Systems — HCIR-Native Cognitive Memory"
description: "Deep-dive into HBLLM's HCIR-native memory architecture: typed graph nodes, tiered workspace, cross-memory search, and the 5-phase migration from legacy stores."
---

# Memory Systems

HBLLM implements a **unified HCIR-native memory architecture** where all memory types are stored as typed graph nodes in a tiered workspace. This replaces the previous system of independent SQLite and vector stores with a single graph-based backend.

> **Architectural Invariant:** Nodes emit intent. HCIR owns state.

## Architecture Overview

```mermaid
graph TB
    subgraph "Memory Types (Graph Nodes)"
        EP["📖 EpisodeNode<br/>(event timelines)"]
        CN["📚 ConceptNode<br/>(facts & patterns)"]
        SK["🔧 SkillNode<br/>(learned procedures)"]
        VN["❤️ ValueNode<br/>(preferences)"]
        BN["🔗 BeliefNode<br/>(knowledge graph)"]
    end

    subgraph "HCIR Workspace (Tiered)"
        WORKING["📋 Working Tier<br/>(task frames, transient)"]
        BRAIN["🧠 Brain Tier<br/>(session-scoped)"]
        PERSISTENT["💾 Persistent Tier<br/>(forever, all memory)"]
        META["📊 Meta Tier<br/>(self-model stats)"]
    end

    subgraph "Query Engine"
        GQ["GraphQuery<br/>(type, tenant, text, limit)"]
        XS["Cross-Memory Search<br/>(single query, all types)"]
    end

    EP --> PERSISTENT
    CN --> PERSISTENT
    SK --> PERSISTENT
    VN --> PERSISTENT
    BN --> PERSISTENT
    WORKING --> BRAIN --> PERSISTENT
    PERSISTENT --> META
    GQ --> PERSISTENT
    XS --> GQ
```

## Memory Node Types

All memory is stored as typed HCIR graph nodes in the persistent workspace tier. Each node carries `Scope` (tenant isolation) and `Provenance` (creation metadata).

| Node Type      | Class              | Replaces                    | Key Fields                                                                                                                                 |
| -------------- | ------------------ | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `EPISODE`      | `EpisodeNode`      | `EpisodicMemory` (SQLite)   | `summary`, `outcome`, `reward`                                                                                                             |
| `CONCEPT`      | `ConceptNode`      | `SemanticMemory` (vectors)  | `label`, `definition`, `domain`                                                                                                            |
| `SKILL`        | `SkillNode`        | `ProceduralMemory` (SQLite) | `skill_name`, `parameters`, `precondition_pattern`, `postcondition_pattern`, `bytecode_stream` (`ISA v2`), `alpha_success`, `beta_failure` |
| `CONSTRUCTION` | `ConstructionNode` | Hardcoded regex/verb tables | `language`, `syntactic_template`, `slot_constraints`, `compiled_hcir_template`                                                             |
| `VALUE`        | `ValueNode`        | `ValueMemory` (SQLite)      | `dimension`, `weight`                                                                                                                      |
| `BELIEF`       | `BeliefNode`       | `KnowledgeGraph` (JSON)     | `claim`, `belief_type`, `evidence_sources`                                                                                                 |

### Storage Example

```python
from hbllm.hcir.adapters.hcir_memory_backend import HCIRMemoryBackend

backend = HCIRMemoryBackend(tiered_workspace)

# Store an episode
episode_id = await backend.store_episode(
    summary="User asked about quantum computing",
    outcome="Provided overview of qubits and superposition",
    reward=0.85,
    tenant_id="user-01",
    session_id="sess_42",
)

# Store a concept
concept_id = await backend.store_concept(
    label="Quantum Computing",
    definition="Computing using quantum-mechanical phenomena",
    domain="physics",
    tenant_id="user-01",
)

# Store a skill
skill_id = await backend.store_skill(
    skill_name="web_search",
    description="Search the web for information",
    success_rate=0.92,
    tenant_id="user-01",
)
```

---

## Tiered Workspace

Memory is organized into four tiers with different lifetimes and scopes:

| Tier           | Lifetime         | Purpose                 | Contents                              |
| -------------- | ---------------- | ----------------------- | ------------------------------------- |
| **Working**    | Task duration    | Active reasoning frames | Task-specific nodes, scratchpad       |
| **Brain**      | Session duration | Session context         | Promoted working nodes, session state |
| **Persistent** | Forever          | Long-term memory        | All memory types, knowledge graph     |
| **Meta**       | Forever          | Self-model              | Performance stats, capability metrics |

### Promotion Flow

Nodes flow upward through tiers based on salience and consolidation:

```
Working (transient) → Brain (session) → Persistent (permanent) → Meta (self-reflection)
```

The `TieredWorkspace` provides `promote()`, `promote_batch()`, `demote()`, `archive_brain()`, `enforce_node_budgets()`, `compact_event_stores()`, and `run_memory_hygiene_cycle()`. Combined with `SQLiteEventStore` bounded compaction, `ExecutiveRuntime` + `LibraryLearner` Wake–Sleep anti-unification, and `SecurityLevel.SYSTEM` / `"core_prior"` protection in `apply_exponential_decay()`, `prune_interfering_memories()`, and `consolidate_node_budget()`, active memory stays bounded and tenant-scoped without evicting innate core priors or proven lifelong beliefs.

---

## Cross-Memory Search

One of the primary advantages of HCIR-native memory is **unified cross-memory search**. A single `GraphQuery` can search across all memory types simultaneously:

```python
# Search across all memory types
results = await backend.search_across_memory_types(
    query="weather",
    tenant_id="user-01",
    limit=20,
)

# Returns results from episodes, concepts, skills, beliefs, values
for result in results:
    print(f"{result['memory_type']}: {result['content']}")
```

This replaces the previous approach of querying each memory subsystem independently and merging results.

---

## Pure-HCIR Memory & World Stores

In the consolidated Pure-HCIR architecture, memory spans four specialized stores wired through `build_cognitive_system()`:

| Store / Component                       | Module                                                                  | Role                                                                                       |
| --------------------------------------- | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `TieredWorkspace` & `HCIRMemoryBackend` | `hbllm.hcir.workspace_tiers`, `hbllm.hcir.adapters.hcir_memory_backend` | **Active** — 4-tier graph storage, typed memory nodes, batch promotion, hygiene            |
| `SQLiteEventStore`                      | `hbllm.hcir.stores.sqlite_event_store`                                  | **Active** — Persistent hash-chained event journal with `compact()` hysteresis             |
| `LexicalOntologyStore`                  | `hbllm.hcir.stores.ontology_store`                                      | **Active** — SQLite lexical/taxonomic store (`lookup`, `is_a`, `fuzzy_lookup`)             |
| `TransitionKnowledgeBase`               | `hbllm.hcir.world.causal.transition_kb`                                 | **Active** — HCIR `BeliefNode` & `LearnedRuleNode` backing for empirical world transitions |
| `PrefrontalWorkingMemory`               | `hbllm.hcir.world.working_memory.memory`                                | **Active** — Episode-transient working state, inhibitions, and `procedural_library`        |

---

## Multi-Tenant Isolation

All HCIR nodes carry a `Scope` with `tenant_id`. Queries filter by tenant automatically:

```python
# Tenant A's data is isolated from Tenant B
alice_episodes = await backend.recall_episodes(query="secret", tenant_id="alice")
bob_episodes = await backend.recall_episodes(query="secret", tenant_id="bob")
# alice_episodes and bob_episodes are completely separate
```

---

## Memory Consolidation (`ExecutiveRuntime`)

During idle periods, `ExecutiveRuntime.run_offline_consolidation()` (`hbllm.hcir.kernel.executive_runtime`) runs consolidation:

1. **Replay** — High-salience episodic memories are replayed from the working tier
2. **Promote** — Salient nodes are promoted from working → brain → persistent
3. **Prune** — Low-value entries are removed to prevent unbounded growth
4. **Strengthen** — Frequently accessed patterns are linked via `HCIREdge`

---

## Memory Topology (Scopes)

| Scope         | Tier       | Sync Level    | Description                            |
| ------------- | ---------- | ------------- | -------------------------------------- |
| **WORKING**   | Working    | Local-only    | Per-task ephemeral state, never synced |
| **EPISODIC**  | Persistent | Swarm-wide    | User interaction history               |
| **SEMANTIC**  | Persistent | Global/Tenant | Shared domain knowledge                |
| **SENSITIVE** | Persistent | Local-only    | PII, credentials (encrypted)           |

Access is enforced via Constitutional Governance (`ConstitutionalVerifier`) at the transaction level.

---

## Out-of-Core Span Storage & Hierarchical Indexing (`P0`–`P1`)

For corpora larger than practical neural context windows (`1M+` tokens), large text/code streams bypass `CognitiveGraph` node bloat via `SQLiteSpanStore` (`hbllm.hcir.stores.span_store`) and `HierarchicalCorpusIndex` (`hbllm.hcir.memory.hierarchical_index`):

- **Lossless Disjoint Spans (`VerbatimSpan`):** UTF-8 & structurally aligned ~1k–2k token spans stored in dedicated `hcir_spans` / `hcir_documents` tables partitioned by `tenant_id`, with transparent `HBZ1` zlib compression, pooled SQLite connections, batch reads (`read_spans_bytes_batch`), Rust/Python parity (`native_chunk_and_extract`), and bit-exact `reconstruct_bytes()`.
- **Three-Level Hierarchy & Hybrid Index:** Lightweight `EvidenceNode` handles anchor L0 spans into L1 `SectionNode`s and L2 `GlobalCorpusMap` directories, searchable in sub-millisecond time via `NativeHybridSpanIndex` (`exact`, `symbol`, `BM25`, `TF-IDF`, plus optional `DenseVectorIndex`) and `NativeCrossSpanGraph`.
- **Out-of-Core Training & Replay:** `OutOfCoreTrainingCorpus` (`hbllm.training.out_of_core_training`) and `TrainingMemory.get_hard_span_refs()` reuse `SQLiteSpanStore` so `run_cognitive_pretrain` streams corpora from disk rather than buffering `raw_texts_cache` in Python RAM. See [Large-Scale Out-of-Core I/O](large-scale-io.md).

---

## Migration History (Completed & Legacy Package Removed)

The transition from legacy SQLite stores (`hbllm/memory/`) to Pure-HCIR (`TieredWorkspace` + `HCIRMemoryBackend`) is complete and the legacy `hbllm/memory/` package has been removed:

| Phase | Mode               | Description                                              |
| ----- | ------------------ | -------------------------------------------------------- |
| 1     | READ_THROUGH       | Legacy authoritative, HCIR warmed from legacy recalls    |
| 2     | DUAL_WRITE         | Both written, legacy authoritative for reads             |
| 3     | SHADOW_READ        | Both read in parallel, divergence tracked                |
| 4     | HCIR_PRIMARY       | HCIR authoritative, legacy for rollback                  |
| **5** | **LEGACY_REMOVED** | **Pure-HCIR exclusive; `hbllm/memory/` & proxy removed** |

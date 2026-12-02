# Memory API Reference

HBLLM's canonical memory substrate is **HCIR-native** (`TieredWorkspace`, `HCIRMemoryBackend`, `SQLiteEventStore`, `LexicalOntologyStore`), storing episodic, semantic, procedural, value, and belief memories as typed, tenant-isolated graph nodes backed by `TransactionManager`.

*(Legacy SQLite/vector stores under `hbllm.memory` remain documented in the final section for backward compatibility.)*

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

## Legacy Bus Memory Subsystem (`hbllm.memory`)

> [!NOTE]
> The interfaces below belong to the legacy MessageBus `MemoryNode` (`hbllm.memory`). New Pure-HCIR subsystems should use `TieredWorkspace` and `HCIRMemoryBackend` above.

```mermaid
graph TB
    subgraph "MemoryNode (Bus Interface)"
        MN["MemoryNode<br/>memory.* / system.* / knowledge.query"]
    end
    subgraph "Memory Tiers"
        EM["EpisodicMemory<br/>(What happened)"]
        SM["SemanticMemory<br/>(What I know)"]
        PM["ProceduralMemory<br/>(How to do things)"]
        VM["ValueMemory<br/>(What I prefer)"]
        KG["KnowledgeGraph<br/>(Entity relations)"]
    end
    subgraph "v3: Event-Sourced Infrastructure"
        REPO["MemoryRepository (ABC)"]
        PROJ["MemoryProjection"]
        MES["MemoryEventStore"]
        MC["MemCube (state)"]
        BG["BeliefGraph"]
        GM["GoalMemory"]
        EP["EvidencePacket"]
    end
    subgraph "Learning Pipeline"
        CE["ConceptExtractor<br/>(Pattern mining)"]
        PL["PredictiveLoader<br/>(Markov prefetch)"]
    end
    MN --> REPO
    REPO --> EM
    REPO --> SM
    REPO --> PM
    REPO --> VM
    REPO --> PROJ
    PROJ --> MES
    MES --> |"fold()"| MC
    BG --> |"construct"| EP
    MN --> KG
    EM --> CE
    CE --> SM
    PL --> MES
```

---

## MemoryNode

::: hbllm.memory.memory_node

The bus-connected interface to all memory tiers. Subscribes to memory-related
messages and dispatches to the appropriate tier.

### Bus Topics

| Topic | Direction | Purpose |
|---|---|---|
| `memory.store` | Subscribes | Store a new episodic context entry (conversation turn) |
| `memory.retrieve_recent` | Subscribes | Retrieve recent conversation history by session ID |
| `memory.search` | Subscribes | Semantic vector search across episodic & semantic memory |
| `memory.skill.store` | Subscribes | Persist a new composite skill sequence |
| `memory.skill.find` | Subscribes | Search matching composite skills by prompt similarity |
| `memory.reward.record` | Subscribes | Record feedback/reward preference signals (RLHF) |
| `memory.reward.query` | Subscribes | Query preference weights for a given tenant and topic |
| `system.salience` | Subscribes | Evaluate conversation salience scores and trigger reflection |
| `system.improve` | Subscribes | Perform sleep consolidation / compaction to distill concepts |
| `system.reflection` | Subscribes | Force reflective self-evaluation on episodic logs |
| `knowledge.query` | Subscribes | Query entities, relations, or shortest-paths in Knowledge Graph |
| `memory.browse` | Subscribes | Chronological/paged navigation through episodic database records |
| `memory.forget` | Subscribes | Hard delete of episodic records (e.g. for privacy / GDPR) |
| `memory.stats` | Subscribes | Retrieve counts, sizes, and vector database operational statistics |

### Initialization

The MemoryNode initializes all memory tiers from a single data directory:

```python
from hbllm.memory.memory_node import MemoryNode

memory = MemoryNode(
    node_id="memory",
    data_dir="~/.hbllm/data",  # All SQLite DBs stored here
)
```

---

## EpisodicMemory

::: hbllm.memory.episodic.EpisodicMemory

**What happened** — persists conversation turns across sessions using SQLite.
This is the system's short-to-medium term recall.

```python
from hbllm.memory.episodic import EpisodicMemory

episodic = EpisodicMemory(db_path="working_memory.db")
await episodic.init_db()

# Store a conversation turn
await episodic.store_turn(
    session_id="sess-123",
    role="user",
    content="What is Python?",
    tenant_id="default",
)

# Retrieve recent history
turns = await episodic.retrieve_recent(session_id="sess-123", limit=10)
```

### Key Features

- Per-session conversation history
- Multi-tenant isolation via `tenant_id`
- Automatic pruning of old sessions
- Survives system restarts

---

## SemanticMemory

::: hbllm.memory.semantic.SemanticMemory

**What I know** — vector-based knowledge store for long-term facts that fall
outside the episodic window.

```python
from hbllm.memory.semantic import SemanticMemory

semantic = SemanticMemory()

# Store knowledge
semantic.store("Python is a programming language", {"topic": "coding"})
semantic.store("The weather is sunny today", {"topic": "weather"})

# Semantic search (cosine similarity)
results = semantic.search("programming")
# [{"content": "Python is a programming language", "score": 0.87, ...}]
```

### Embedding Backends

| Backend | When Used | Performance |
|---|---|---|
| **Sentence-Transformers** | `sentence-transformers` installed | Best quality (dense vectors) |
| **TF-IDF** | Fallback (no dependencies) | Good enough for small corpora |
| **Qdrant** | `qdrant-client` installed + `use_qdrant=True` | Production-grade HNSW ANN |

---

## ProceduralMemory

::: hbllm.memory.procedural.ProceduralMemory

**How to do things** — stores reusable skills and multi-step tool sequences.
Unlike episodic (what happened) and semantic (facts), procedural memory stores
executable knowledge.

```python
from hbllm.memory.procedural import ProceduralMemory

procedural = ProceduralMemory(db_path="procedural_memory.db")
await procedural.init_db()

# Store a skill
await procedural.store_skill(
    name="Deploy to Production",
    trigger="deploy the application",
    steps=[
        "Run test suite with pytest",
        "Build Docker image",
        "Push to registry",
        "Update Kubernetes deployment",
    ],
    tools_used=["shell_exec", "python_exec"],
    tenant_id="default",
)

# Find matching skills
skills = await procedural.find_skill("deploy the app to production")
```

### Key Features

- Per-tenant skill isolation
- Trigger-based matching (fuzzy)
- Tracks invocation count and success rate
- Skills can be graduated, orphaned, or forked by plugins

---

## ValueMemory

::: hbllm.memory.value_memory.ValueMemory

**What I prefer** — tracks per-tenant preference signals (positive/negative
feedback) keyed by topic and action. Feeds into the RLHF loop.

```python
from hbllm.memory.value_memory import ValueMemory

values = ValueMemory(db_path="value_memory.db")
await values.init_db()

# Record positive feedback
await values.record_reward(
    tenant_id="user-123",
    topic="code_style",
    action="use_type_hints",
    reward=1.0,
)

# Record negative feedback
await values.record_reward(
    tenant_id="user-123",
    topic="code_style",
    action="use_global_vars",
    reward=-1.0,
)

# Query preferences (exponential decay for recency)
prefs = await values.get_preference("user-123", "code_style")
# {"use_type_hints": 0.92, "use_global_vars": -0.85}
```

### Exponential Decay

Older signals carry less weight, so the system adapts to changing preferences
over time. The decay rate ensures recent feedback has the strongest influence.

---

## KnowledgeGraph

::: hbllm.memory.knowledge_graph.KnowledgeGraph

Entity-relation graph for structured knowledge. Stores entities and labeled
relationships, providing neighbor lookups, shortest-path queries, and
subgraph extraction.

```python
from hbllm.memory.knowledge_graph import KnowledgeGraph

kg = KnowledgeGraph()

# Add entities and relations
kg.add_entity("Python", entity_type="language")
kg.add_entity("Django", entity_type="framework")
kg.add_relation("Django", "written_in", "Python")

# Query neighbors
neighbors = kg.get_neighbors("Python")
# [{"entity": "Django", "relation": "written_in", "direction": "incoming"}]

# Shortest path
path = kg.shortest_path("Django", "Python")
# ["Django", "written_in", "Python"]
```

### Key Features

- Entity types and metadata
- Bidirectional relation traversal
- Shortest-path queries (BFS)
- Subgraph extraction for context building
- JSON persistence (`knowledge_graph.json`)

---

## ConceptExtractor

::: hbllm.memory.concept_extractor.ConceptExtractor

Mines patterns from episodic memory to form abstract knowledge. This is the
learning pipeline that turns conversations into reusable concepts.

### Pipeline

```mermaid
graph LR
    EM["Episodic Memory<br/>(raw conversations)"] --> Scan["1. Pattern Scan<br/>(recurring topics)"]
    Scan --> Cluster["2. Clustering<br/>(group related)"]
    Cluster --> Extract["3. Rule Extraction<br/>(generalize)"]
    Extract --> SM["Semantic Memory<br/>(stored concepts)"]
```

### Example

```
Input:  20 questions about "Laravel queue"
Output: Concept "Laravel Queue Management"
        Rule: "Queue workers require supervisor for production reliability"
```

```python
from hbllm.memory.concept_extractor import ConceptExtractor

extractor = ConceptExtractor()

# Extract concepts from episodic memory
concepts = extractor.extract(episodic_entries)
for concept in concepts:
    print(f"{concept.label}: {concept.description}")
    print(f"  Rules: {concept.rules}")
    print(f"  Confidence: {concept.confidence}")
```

---

## MemCube & Event Sourcing

**Module:** `hbllm.memory.memcube.MemCube`

`MemCube` is an append-only event-sourced memory projection structure. It tracks all mutations as discrete events and reconstructs state on demand via deterministic `fold()` functions.

```python
from hbllm.memory.memcube import MemCube, MemoryEvent

cube = MemCube(cube_id="cube-user-01")

# Append memory event
cube.append_event(
    MemoryEvent(
        event_type="concept_created",
        payload={"concept_id": "c-1", "label": "Rust SIMD"},
    )
)

# Project current state
state = cube.fold()
print(f"Current active concepts in MemCube: {len(state.concepts)}")
```

---

## BeliefGraph

**Module:** `hbllm.memory.belief_graph.BeliefGraph`

Maintains probabilistic, confidence-weighted propositions with bidirectional evidence edges and contradiction tracking.

```python
from hbllm.memory.belief_graph import BeliefGraph

graph = BeliefGraph()

# Add belief with initial Bayesian confidence
graph.add_belief(
    belief_id="belief-1",
    statement="Server latency is caused by NVMe queue depth saturation",
    confidence=0.85,
)

# Link supporting evidence
graph.add_evidence(
    belief_id="belief-1",
    evidence_id="ev-metrics-101",
    weight=0.9,
    is_supporting=True,
)
```

---

## GoalMemory

**Module:** `hbllm.memory.goal_memory.GoalMemory`

Hierarchical goal agenda manager supporting sub-goal decomposition, status transitions (`PENDING` $\to$ `ACTIVE` $\to$ `COMPLETED` / `BLOCKED`), and priority scheduling.

```python
from hbllm.memory.goal_memory import Goal, GoalMemory, GoalStatus

goals = GoalMemory(db_path="data/goal_memory.db")
await goals.init_db()

# Create high-level goal with sub-goals
goal_id = await goals.create_goal(
    title="Optimize API response latency",
    priority=1,
    subgoals=["Enable SIMD matmul", "Profile tokenization", "Warm up KV cache"],
)
```

---

## Spatial & Temporal Memory

**Modules:** `hbllm.memory.spatial_memory`, `hbllm.memory.temporal_patterns`

- **`SpatialMemory`**: Stores 2D/3D spatial coordinates, indoor topology, and embodied entity anchors for robotics and edge IoT nodes.
- **`TemporalPatterns`**: Analyzes periodic interaction rhythms (hourly, daily, weekly) to predict upcoming user requests.

---

## Memory Tier Comparison

| Tier | What It Stores | Backend | Retention |
|---|---|---|---|
| **Episodic** | Conversation turns | SQLite | Session-based, pruned |
| **Semantic** | Facts & knowledge | Vectors (ST/TF-IDF/Qdrant) | Permanent |
| **Procedural** | Skills & sequences | SQLite | Permanent |
| **Value** | Preferences & rewards | SQLite | Decayed over time |
| **Knowledge Graph** | Entity relations | In-memory + JSON | Permanent |
| **Belief Graph** | Probabilistic beliefs | Graph structure | Bayesian updated |
| **Goal Memory** | Hierarchical agendas | SQLite | Lifecycle managed |
| **MemCube** | Immutable event logs | Event store | Append-only |

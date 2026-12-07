---
title: "Rust Kernels — SIMD-Accelerated Native Extensions"
description: "API reference for all 10 HBLLM Rust-accelerated native crates — compute kernels, tokenizer, data tools, semantic search, knowledge graph, perception, concept extraction, HCIR graph substrate, simulation engine, and structure matcher."
---

# Rust Kernels & SIMD Extensions

HBLLM includes **10 native Rust crates** that provide SIMD-accelerated performance for CPU inference, data processing, tokenization, vector search, graph algorithms, perception, concept extraction, persistent HCIR graph operations, parallel counterfactual simulation, and analogical structure mapping. These extensions are optional — pure Python fallbacks exist across all components, but the native Rust extensions provide 5× to 100× throughput gains on CPU deployments (workstations, Apple Silicon, edge servers).

**Location:** `rust/`

---

## 10 Native Crates Index

Discovered at runtime by `NativeAccelerationRegistry` (`hbllm.native.registry`) and routed via `AdaptiveDispatcher` (`WorkloadProfile`):

| Crate | Directory | Python Module | Purpose | Speedup vs Python |
|---|---|---|---|---|
| **`compute_kernel`** | `rust/compute_kernel/` | `hbllm_compute` | INT4/INT8 quantized MatMul, dynamically dispatched SIMD GEMV | 10–30× |
| **`tokenizer`** | `rust/tokenizer/` | `hbllm_tokenizer_rs` | BPE tokenizer training and ultra-fast text encoding | 15–40× |
| **`data_tools`** | `rust/data_tools/` | `hbllm_data_tools_rs` | MinHash LSH deduplication, fast UTF-8 cleaning | 10–25× |
| **`semantic_search`**| `rust/semantic_search/` | `hbllm_semantic_search` | `NativeHybridSpanIndex` (exact, symbol, BM25, TF-IDF RRF), `span_ops` UTF-8 chunking + `HBZ1` zlib compression + Rayon regex/term scans, SIMD cosine & TF-IDF | 20–50× |
| **`knowledge_graph`**| `rust/knowledge_graph/` | `hbllm_knowledge_graph` | High-speed graph traversal, neighbor queries, shortest paths | 15–35× |
| **`concept_extract`**| `rust/concept_extract/` | `hbllm_concept_extract` | Fast episodic text pattern clustering & rule mining | 8–15× |
| **`perception`** | `rust/perception/` | `hbllm_perception_rs` | Audio/visual preprocessing and vector projection | 12–25× |
| **`hcir_graph`** | `rust/hcir_graph/` | `hbllm_hcir_graph` | Persistent chunked structural-sharing HCIR GraphState with BLAKE3 canonical hashing | 40–100× |
| **`simulation_engine`** | `rust/simulation_engine/` | `hbllm_simulation_engine` | Resident state multi-branch counterfactual simulation & DAG transition cache | 25–80× |
| **`structure_matcher`** | `rust/structure_matcher/` | `hbllm_structure_matcher` | Analogical & graded (`godel`/`product`/`lukasiewicz`) constraint satisfaction returning `(structure_valid, binding_valid, semantic_degree)` | 30–60× |

---

## 1. Compute Kernel (`hbllm_compute`)

The compute kernel provides SIMD-optimized matrix operations for quantized autoregressive decoding on CPU:

### Instruction Set Support

| Architecture | Instruction Set | Status |
|---|---|---|
| **x86_64** | AVX-512 / AVX2 / FMA | ✅ Auto-detected at boot |
| **ARM64** | NEON / ASIMD (Apple Silicon) | ✅ Auto-detected at boot |
| **Fallback** | Portable Scalar | ✅ Universal compatibility |

### Operations

- **`UniversalEngine`:** Resident cognitive math & rollout dispatcher.
- **SNN SIMD ALUs:** `snn_step_lif_simd`, `snn_patch_forward_simd`, `snn_continuous_encode_simd`, `snn_eligibility_step_simd`, and `snn_sparse_wta_topk` (accelerating `SNNPerceptualFeatureExtractor`, `SpikingEligibilityTracker`, and `SpikingAssociativeIndex`).
- **Hazard, Path & Causal ALUs:** `forecast_hazard_density_simd`, `causal_attribution_simd`, `fast_astar_search`, `bitboard_simulate_rollout`, `kuramoto_phase_step_simd`, and `grid_cell_path_integrate_simd`.

---

## 2. Tokenizer (`hbllm_tokenizer_rs`)

High-performance Byte-Pair Encoding (BPE) engine:

```python
from hbllm_tokenizer_rs import Trainer, Vocab

# Train a custom tokenizer directly from text files
trainer = Trainer(vocab_size=32768, min_frequency=2)
vocab = trainer.train_from_files(["./data/corpus.txt"])
vocab.save("vocab.json")

# Fast encoding & decoding
vocab = Vocab.load("vocab.json")
token_ids = vocab.encode("HBLLM native tokenization")
decoded_text = vocab.decode(token_ids)
```

---

## 3. Data Tools (`hbllm_data_tools_rs`)

Provides industrial data curation algorithms:

- **`Deduplicator(num_perm, threshold, shingle_size)`**: MinHash Locality-Sensitive Hashing (LSH) for near-duplicate document removal.
- **`fast_clean_batch(docs)`**: Multi-threaded Unicode normalization, zero-width space removal, and control character stripping.

```python
from hbllm_data_tools_rs import Deduplicator, fast_clean_batch

cleaned_docs = fast_clean_batch(["Doc 1\x00 dirty", "Doc 2 clean"])
dedup = Deduplicator(num_perm=128, threshold=0.8)
unique_docs = dedup.deduplicate(cleaned_docs)
```

---

## 4. Semantic Search & Span Store Kernels (`hbllm_semantic_search`)

Incremental hybrid span indexing and out-of-core span/text acceleration (`rust/semantic_search/src/lib.rs`, `hybrid_index.rs`, `span_ops.rs`):

```python
import numpy as np
from hbllm_semantic_search import (
    NativeHybridSpanIndex,
    TfIdfEncoder,
    batch_cosine_similarity,
    compress_span_blob,
    decompress_span_blob,
    native_chunk_and_extract,
    native_filter_matching_indices,
    native_scan_terms_lines,
)

# 1. Multi-signal incremental span index (Exact + Symbol + BM25 + TF-IDF Sparse + Optional Dense)
idx = NativeHybridSpanIndex()
idx.upsert_span("tenant_a", "s0", "doc_1", 0, "def verify_token(): pass", ["verify_token"], [])
hits = idx.query("tenant_a", "verify_token", 5, None, None)

# 2. Lossless UTF-8 chunking, BLAKE3 hashes, HBZ1 zlib compression, & Rayon regex scan
chunks = native_chunk_and_extract(b"# Title\ndef verify_token(): pass\n", 6144, 2048, 512)
compressed = compress_span_blob(b"A" * 512)
assert decompress_span_blob(compressed) == b"A" * 512
matched = native_filter_matching_indices(["alpha row", "beta row"], r"beta")  # [1]

# 3. Batch SIMD cosine similarity over numpy arrays
scores = batch_cosine_similarity(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.0, 1.0]]))
```

---

## 5. Knowledge Graph (`hbllm_knowledge_graph`)

Native graph structures executing BFS shortest paths and multi-hop neighbor lookups:

```python
from hbllm_knowledge_graph import NativeGraph

graph = NativeGraph()
graph.add_edge("Python", "Rust", relation="interops_with", weight=1.0)
graph.add_edge("Rust", "SIMD", relation="utilizes", weight=1.0)

path = graph.shortest_path("Python", "SIMD")
# ["Python", "Rust", "SIMD"]
```

---

## 6. Concept Extractor (`hbllm_concept_extract`)

Fast recurring n-gram and association graph clustering from raw episodic conversation turns.

---

## 7. Perception RS (`hbllm_perception_rs`)

Pure-Rust, zero-`unsafe`, GIL-free Layer-0 multimodal perception, speech, and synthesis kernels (`rust/perception/src/`), exposed both via PyO3 (`hbllm_perception_rs`) and a Python-free C/UniFFI-ready facade (`hbllm_perception_rs::ffi::NativePerceptionCore`):

- **Vision & Natural Patch-SNN ALUs (`primitives.rs`, `visual_features.rs`):** Shape primitive extraction & RGBA residuals (`extract_visual_primitives`, `compute_image_residual`), natural textured region proposals (`extract_natural_visual_regions`), 64-D L2-normalized appearance descriptors (`extract_visual_descriptor`), and multi-scale rotation-, scale-, and occlusion-invariant patch + LIF-SNN descriptors (`extract_multiscale_patch_descriptors`, `match_multiscale_patch_bags`).
- **Audio, Cochlear Speech & Formant Synthesis (`audio_primitives.rs`, `speech_features.rs`, `speech_synth.rs`, `streaming_vad.rs`):** STFT spectral primitive pursuit & residual alignment (`extract_audio_primitives`, `synthesize_audio_primitives`, `compute_audio_residual`, `compute_segmented_audio_residuals`, `compute_audio_temporal_alignment`), noise-suppressing 10 ms CMVN MFCC+Δ + articulatory framing (`extract_speech_frames`), Sakoe-Chiba DTW & subsequence DTW (`dtw_speech_distance`, `subsequence_dtw_best_match`), 3-formant/glottal articulatory speech synthesis supporting `en`/`si`/`ta` (`synthesize_articulatory_speech`, `synthesize_text_speech`), and incremental `StreamingSpeechVad`.
- **Sensory & Motion/Video ALUs (`sensory_primitives.rs`, `motion_primitives.rs`):** 1D waveform regime extraction/synthesis (`RAMP`, `STEP`, `OSCILLATION`, `IMPULSE`, `NOISY_BAND`, `CONSTANT`), 2D spatial field & 3D point-cluster extraction/residuals (`extract_sensory_signals`, `extract_sensory_field`, `extract_point_clusters`), and piecewise kinematic trajectory segmentation/synthesis (`extract_motion_segments`, `synthesize_motion_track`, `compute_trajectory_residual`).

---

## 8. HCIR Graph Substrate (`hbllm_hcir_graph`)

Persistent, chunked structural-sharing graph state representation for HCIR. Provides $O(1)$ snapshots, sub-millisecond clone times, chunk-level copy-on-write isolation, and deterministic BLAKE3 canonical state hashing:

```python
from hbllm_hcir_graph import NativeGraph

graph = NativeGraph()
graph.add_node("node_1", "Entity", "ACTIVE", {"name": "ObjectA"}, 1000.0)
graph.add_node("node_2", "Entity", "ACTIVE", {"name": "ObjectB"}, 1000.0)
graph.add_edge("e1", "SUPPORTS", ["node_1"], ["node_2"], 1.0, {}, 1000.0)

# O(1) immutable snapshot with chunked structural sharing
snapshot = graph.snapshot()

# Canonical BLAKE3 hash across nodes and hyperedges
hash_val = graph.canonical_hash()
```

Exported Layer-0 spatial & graph ALUs: `blake3_hash`, `topological_connected_components`, `fast_collision_cone_sweep`, and `fast_geodesic_astar`.

---

## 9. Simulation Engine (`hbllm_simulation_engine`)

Resident native cognitive runtime managing parallel multi-branch counterfactual simulation rollouts, stochastic shortest-path value iteration, topological cut-set/Betti analysis, and Space-Time graph search (`NativeCognitiveRuntime`, `NativeAdversarialSearcher`, `NativeTransitionGraph`):

- **SSP, Rollout & Graph Search ALUs:** `solve_stochastic_shortest_path` (with start-state Bellman backup), `evaluate_parallel_rollouts`, `evaluate_support_stability`, `search_turn_based_grid`, `search_frontier_bfs`, `search_geodesic_reach`, and `search_multi_step_rules`.
- **Topological Bottleneck & Homology ALUs:** `analyze_weighted_cut_set`, `compute_weighted_min_cut`, and `compute_betti_invariants`.

```python
from hbllm_simulation_engine import NativeCognitiveRuntime

runtime = NativeCognitiveRuntime()
# Run parallel branches across native CPU cores
results = runtime.evaluate_rollout_branches(
    branches=[
        {
            "branch_id": 1,
            "actions": [
                {
                    "operator": "move",
                    "subject": "block_a",
                    "target": "table",
                    "parameters": {"x": 1.0, "y": 2.0},
                }
            ],
            "initial_risk": 0.0,
            "initial_cost": 0.0,
            "max_steps": 5,
        }
    ]
)
```

---

## 10. Structure Matcher (`hbllm_structure_matcher`)

Analogical and graded constraint-satisfaction graph isomorphism engine (`min_degree`, `degree`, `profile_id` across `godel`, `product`, and `lukasiewicz`). Enforces crisp `structure_valid` and `binding_valid` while computing continuous `semantic_degree` rankings between pattern schemas and target graphs:

```python
from hbllm_structure_matcher import match_structures

match_result = match_structures(
    pattern_edges=[{"rel_type": "REVOLVES_AROUND", "source_var": "planet", "target_var": "sun"}],
    target_nodes=["electron", "nucleus"],
    target_edges=[{"rel_type": "REVOLVES_AROUND", "source": "electron", "target": "nucleus"}],
)
# Returns mapping: {"planet": "electron", "sun": "nucleus"} with systematicity score
```

---

## Native Acceleration Registry (`hbllm.native.registry`)

Inspect live crate availability and dispatch based on workload size:

```python
from hbllm.native.registry import WorkloadProfile, native

print(native.status_summary())
use_rust = native.should_execute_native(
    "hcir_graph",
    WorkloadProfile(state_node_count=5000),
)
```

## Building All Crates

Build all 10 Rust extensions using `maturin`:

```bash
cd HBLLM/core

# Install maturin build tool
pip install maturin

# Build and install all crates in release mode
for crate in rust/*/; do
  if [ -f "$crate/Cargo.toml" ]; then
    echo "Building $crate..."
    maturin develop --manifest-path "$crate/Cargo.toml" --release
  fi
done
```

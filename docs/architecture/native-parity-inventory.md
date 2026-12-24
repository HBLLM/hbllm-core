# Function-Level Native Rust Parity Inventory (V4 M0–M5 Foundations)

> **Deployment distinction:** The Cargo workspace now contains **15 pure-Rust crates** (all compile & pass **224/224** tests under `--no-default-features` with zero `pyo3`/`numpy`/`Python`) and **10 Python extension wheel crates** (`cdylib` via PyO3 when default features are enabled). The 5 pure-Rust core crates (`hcir_kernel`, `hcir_codec`, `hcir_vm`, `hcir_cognition`, `hcir_node`) carry `#![forbid(unsafe_code)]` (except `hcir_codec` which also has zero `unsafe`) and zero Python dependency.
>
> **Honest M6 Status (Python Removal NOT Complete):** `699` `.py` files remain in `hbllm/` (`427` `hcir`, `70` `serving`, `47` `network`, `34` `perception`, `22` `runtime`, `16` `security`, `16` `benchmarks`, `15` `drivers`, `12` `actions`, `7` `cli`, `6` `persistence`, `5` `utils`, `5` `hbpkg`, `4` `plugin`, `3` `training`, `3` `observability`, `3` `config`, `2` `native`, `2` root) and `313` `.py` files remain in `plugins/`. M2–M5 now have verified standalone pure-Rust core crates and CLIs (`hcir-codec`, `hbllm-node`), while full HTTP/MCP/WebRTC/plugin/legacy-test parity and Python deletion (M6) remain follow-on waves.

## Summary Across All 15 Workspace Crates

| Crate | Pure-Rust Modules | Python Binding Layer | Status | Remaining Python-Gated Computation |
| :--- | :--- | :--- | :--- | :--- |
| `hcir_graph` | `chunk`, `fold_events`, `graph`, `hash`, `algorithms` | `python.rs` | ✅ **FULL** | None |
| `hcir_kernel` *(M1/R0)* | `authority`, `contracts`, `ontology`, `publication`, `runtime`, `store`, `bin/hcir-fixture-runner` | *(none — pure Rust)* | ✅ **FULL** | None |
| `hcir_codec` *(M2/R1)* | `ast`, `value`, `bytecode`, `seed`, `text`, `package`, `bin/hcir-codec` | *(none — pure Rust)* | ✅ **FOUNDATION** *(7/7)* | Full `sexpr.py` typed-node schema & YAML seed/manifest parity |
| `hcir_vm` *(M3/R2)* | `registers`, `vm` (12 opcodes), `turn` (`TurnEngine`) | *(none — pure Rust)* | ✅ **FOUNDATION** *(3/3)* | Full `interpreter.py` unification/pattern engine, event bus & async stream |
| `hcir_cognition` *(M4/R3)* | `fuzzy`, `planning`, `learning`, `integrated` (`IntegratedRuntime`) | *(none — pure Rust)* | ✅ **FOUNDATION** *(4/4)* | Full cortical/world/grounding/language/vision/audio/SNN parity |
| `hcir_node` *(M5/R4)* | `config`, `bin/hbllm-node` (`status`, `health`, `diagnostics`, `validate-seed`, `validate-package`, `turn`) | *(none — pure Rust)* | ✅ **FOUNDATION** *(1/1)* | HTTP/MCP/SSE/WS server, networking, plugins, Docker/Helm |
| `data_tools` | `clean`, `dedup` | `python.rs` | ✅ **FULL** | None |
| `tokenizer` | `trainer`, `vocab` | `python.rs` | ✅ **FULL** | None |
| `structure_matcher` | `matcher` | `mod python` | ✅ **FULL** | None |
| `concept_extract` | `constructions`, `propositions`, `lib.rs` fns | `mod python` | ✅ **FULL** | None |
| `knowledge_graph` | `quantity_alu`, `NativeCrossSpanGraph`, `lib.rs` fns | `mod python` | ✅ **FULL** | None |
| `simulation_engine` | `adversarial_search`, `counterfactual_search`, `entity_set_search`, `geometry`, `graph_search`, `rollout` | `python.rs` | ✅ **FULL** | None |
| `semantic_search` | `hybrid_index`, `snapshot_io`, `span_ops`, `cosine_similarity_batch`, `content_hash`, `TfIdfEncoderCore` | `PyNativeHybridSpanIndex`, `TfIdfEncoder`, `native_*` | ✅ **FULL** | None |
| `compute_kernel` | `engine` (`UniversalEngineCore`), `kernels` (all 11 standalone SNN/spatial/causal/planning kernels) | `python.rs` (thin conversion/validation/exception shims only) | ✅ **FULL** | None |
| `perception` | `audio_primitives`, `change_detector`, `ffi`, `motion_primitives`, `preprocessing`, `primitives`, `sensory_primitives`, `speech_features`, `speech_synth`, `streaming_vad`, `visual_features` | `python.rs` | ✅ **FULL** *(ONNX wrapper stays in `python.rs` until M4)* | None for pure-Rust primitives |

## Priority Crate Function Parity (`compute_kernel` & `semantic_search`)

### `hbllm_semantic_search`
| Python Export | Pure-Rust API (`--no-default-features`) | Native Unit Test |
| :--- | :--- | :--- |
| `NativeHybridSpanIndex` | `NativeHybridSpanIndex` | `hybrid_index::tests::*` |
| `TfIdfEncoder` | `TfIdfEncoderCore` | `tests::test_tfidf_and_span_scan_pure_rust` |
| `batch_cosine_similarity` | `cosine_similarity_batch` | `tests::test_cosine_*` |
| `content_hash` | `content_hash` | `tests::test_content_hash_*` |
| `compress_span_blob` | `compress_blob_raw` | `span_ops::tests::test_compression_roundtrip_and_passthrough` |
| `decompress_span_blob` | `decompress_blob_raw` | `span_ops::tests::test_compression_roundtrip_and_passthrough` |
| `native_chunk_and_extract` | `chunk_bytes_core` | `span_ops::tests::test_chunk_reconstructs_exact_utf8_and_hashes` |
| `native_filter_matching_indices` | `filter_matching_indices_core` | `tests::test_tfidf_and_span_scan_pure_rust` |
| `native_scan_terms_lines` | `scan_terms_lines_core` | `tests::test_tfidf_and_span_scan_pure_rust` |

### `hbllm_compute`
| Python Export | Pure-Rust API (`--no-default-features`) | Native Unit Test |
| :--- | :--- | :--- |
| `snn_step_lif_simd` | `kernels::snn_step_lif_core` | `kernels::tests::lif_step_fires_and_sets_refractory` |
| `forecast_hazard_density_simd` | `kernels::forecast_hazard_density_core` | `kernels::tests::hazard_density_is_normalized_and_bounded` |
| `causal_attribution_simd` | `kernels::causal_attribution_core` | `kernels::tests::causal_attribution_validates_lengths` |
| `fast_astar_search` | `kernels::fast_astar_search_core` | `kernels::tests::astar_and_rollout_find_valid_path` |
| `bitboard_simulate_rollout` | `kernels::bitboard_simulate_rollout_core` | `kernels::tests::astar_and_rollout_find_valid_path` |
| `kuramoto_phase_step_simd` | `kernels::kuramoto_phase_step_core` | `kernels::tests::kuramoto_and_grid_cell_preserve_bounds` |
| `grid_cell_path_integrate_simd` | `kernels::grid_cell_path_integrate_core` | `kernels::tests::kuramoto_and_grid_cell_preserve_bounds` |
| `snn_patch_forward_simd` | `kernels::snn_patch_forward_core` | `kernels::tests::snn_patch_and_continuous_encoders_work_without_python` |
| `snn_continuous_encode_simd` | `kernels::snn_continuous_encode_core` | `kernels::tests::snn_patch_and_continuous_encoders_work_without_python` |
| `snn_eligibility_step_simd` | `kernels::snn_eligibility_step_core` | `kernels::tests::snn_eligibility_and_wta_work_without_python` |
| `snn_sparse_wta_topk` | `kernels::snn_sparse_wta_topk_core` | `kernels::tests::snn_eligibility_and_wta_work_without_python` |
| `UniversalEngine` | `engine::UniversalEngineCore` (`dequantize_4bit`, `gemv_4bit`) | `engine::tests::dequantize_and_gemv_match_scalar_reference`, `engine::tests::validates_group_size_and_shape_mismatches` |

## Migrated Python Search Caller Audit (`M1-19-09`)

| Python Entry Point | File | Backend Policy | Fallback Behavior |
| :--- | :--- | :--- | :--- |
| `NativeAccelerationRegistry.require_native` | `hbllm/native/registry.py` | Strict native required | Raises `RuntimeError` (zero fallback) |
| `HybridSpanIndex(..., require_native=True)` | `hbllm/hcir/stores/hybrid_span_index.py` | Strict native required | Raises `RuntimeError` (zero fallback) |
| `HybridSpanIndex.from_sqlite_to_native(..., require_native=True)` | `hbllm/hcir/stores/hybrid_span_index.py` | Strict native required | Raises `RuntimeError` (zero fallback) |
| `HybridSpanIndex(..., use_native=True)` (default) | `hbllm/hcir/stores/hybrid_span_index.py` | Native primary | Transitional `PythonHybridSpanIndex` for unmigrated callers |
| `LargeIOService.__init__` | `hbllm/serving/large_io_service.py` | Native primary | Transitional (M5 cutover) |
| `create_services` (`disk_idx_path`) | `hbllm/hcir/kernel/services.py` | SQLite disk index | Transitional (M5 cutover) |
| `OutOfCoreTrainer.__init__` | `hbllm/training/out_of_core_training.py` | Native primary | Transitional (M5 cutover) |
| `compute_geodesic_path_result(..., use_native=True)` | `hbllm/hcir/algorithms/geodesic.py` | Native primary | Transitional Python A* (M5 cutover) |

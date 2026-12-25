# Function-Level Native Rust Parity Inventory (V4 M0–M5 Status)

> **Deployment distinction:** The Cargo workspace contains **15 pure-Rust crates** (all compile with zero `pyo3`/`numpy`/`Python` under `--no-default-features`; **279/279** default tests passing as of Wave 5) and **10 Python extension wheel crates** (`cdylib` via PyO3 selected dynamically via `cargo metadata` in `.github/workflows/ci.yml` and verified by `test_deployment_configs.py::test_la15`). The 5 non-wheel pure-Rust crates are `hcir_kernel`, `hcir_codec`, `hcir_vm`, `hcir_cognition`, and `hcir_node`.
>
> **Honest M6 Status (NOT_IMPLEMENTED / NOT STARTED):** `699` `.py` files remain in `hbllm/` and `313` `.py` files remain in `plugins/`. Python reference implementations remain intact. Do not treat foundation crates as completed milestones.

## Summary Across All 15 Workspace Crates (Wave 1 Classifications)

| Crate | Maturity Class | Pure-Rust Modules | Python Binding Layer | Evidence / Remaining Gaps |
| :--- | :--- | :--- | :--- | :--- |
| `hcir_graph` | `PRODUCTION_VERIFIED` *(local)* | `chunk`, `fold_events`, `graph`, `hash`, `algorithms` | `python.rs` | Parity tested; zero PyO3 under `--no-default-features` |
| `hcir_kernel` *(M1/R0)* | **`WAVE 1+2 COMPLETE / CONTRACT FROZEN`** *(local; [`m1-contract.md`](m1-contract.md))* | `authority`, `contracts` (`G25`/`G26` wired), `delegation`, `ontology`, `publication`, `receipt`, `runtime`, `store`, `tiers`, `bin/hcir-fixture-runner`, `bin/hbllm-migration-check` | *(none — pure Rust)* | **80/80** default + **4/4** `compile_fail` doctests, **117/117** failpoints (`G12`–`G26`, `STATE-001`–`006`); remaining M3–M5 waves track VM/7-stage/ABI/effects, 9 cognitive streams, and server/network/drivers/plugins |
| `hcir_codec` *(M2/R1)* | **`WAVE 2 COMPLETE`** *(local; `G01`)* | `ast`, `value`, `bytecode`, `uscr` (9 canonical types + `EvidenceDerivation`), `hcir_ir` (typed `HcirDocument` bijection & multiline formatter), `seed`, `text` (`LexicalIndex` homonym preservation), `package` (quarantine/remap/dry-run/commit/undo/export), `bin/hcir-codec` (`inspect`, `quarantine-check`) | *(none — pure Rust)* | **14/14** (`m2_codec_acceptance` **9/9** + `wave2_m2_full_acceptance` **5/5**); `#![forbid(unsafe_code)]`; arbitrary-precision Python ints outside `i64` & YAML seed emission remain outside offline M2 codec scope |
| `hcir_vm` *(M3/R2)* | **`WAVE 3 COMPLETE`** *(local; `G04`/`G06`/`G27`/`G28`/`A04`/`A08`/`A11`)* | `abi` (16 statuses, `CapabilityCompiler`, `ProviderRegistry`, `ScopedBudgetEnforcer`), `verification` (7-stage ordered pipeline), `effects` (`DeviceDispatchOwner`, `ActionValidationGateway`, `EffectOperationLedger`), `executive` (`EventBus`, `Scheduler`, `ExecutiveRuntime`, `ResponsePlan`, `StreamSession`), `registers`, `vm` (12 opcodes, `UNIFY` props, fuzzy `BRANCH` alpha-cut), `turn` | *(none — pure Rust)* | **11/11** (`m3_vm_turn_acceptance` **6/6** + `wave3_m3_full_acceptance` **5/5**); `#![forbid(unsafe_code)]` |
| `hcir_cognition` *(M4/R3)* | **`WAVE 4 COMPLETE`** *(local; `G05`/`G07`/`G08`/`G29`/`G30`/`A07`/`A09`/`A10`)* | `planning` (subgoals, counterfactual eval, `OutputCompiler`), `world` (causal `do(a)`, analogy, contradictions, `Rational`/`Interval`/`Quantity`, `SnnCognitiveBridge`, `G30`), `modalities` (`ObservationEnvelope`, Vision, Audio echo suppression, `SensorFusionEngine` `G07`), `language` (`DialogueState`, `EvidenceRetriever`, `AnswerPlanner`), `learning` (`LearningFeedbackGate` `G05`, `DurableReceiptInbox` `A10`, `anti_unify_tokens`, `PromotionGovernor` `G29`/`A09`), `experiments` (all 6 Section 7 runners), `fuzzy`, `integrated` | *(none — pure Rust)* | **12/12** (`wave4_m4_full_acceptance` **4/4** + prior **8/8**); `#![forbid(unsafe_code)]` |
| `hcir_node` *(M5/R4)* | **`WAVE 5 COMPLETE`** *(local; `G02`/`G03`/`G09`/`G10`/`A05`/`A06`/`A12`)* | `auth` (`AuthService`, OIDC, triple-key sessions), `large_io` (`AtomicDocumentStore` `G03`), `network` (`FederationNode`, Lamport clock, WebRTC signaling), `plugins` (`PluginHost`, `DriverHost`, adapter dispositions), `migration` (`DataMigrationEngine` `G09`), `server` (HTTP/1.1, SSE revocation, WS frame codec, MCP, OpenAI-compat, Studio, Admin), `config`, `bin/hbllm-node` | *(none — pure Rust)* | **6/6** default (`wave5_m5_full_acceptance` **4/4** + prior **2/2**) + **1/1** failpoints (`SIGABRT` recovery); Python-free deployment templates in `deploy/rust-standalone/`; `#![forbid(unsafe_code)]` |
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
| Python Export                    | Pure-Rust API (`--no-default-features`) | Native Unit Test                                                 |
| :------------------------------- | :-------------------------------------- | :--------------------------------------------------------------- |
| `NativeHybridSpanIndex`          | `NativeHybridSpanIndex`                 | `hybrid_index::tests::*`                                         |
| `TfIdfEncoder`                   | `TfIdfEncoderCore`                      | `tests::test_tfidf_and_span_scan_pure_rust`                      |
| `batch_cosine_similarity`        | `cosine_similarity_batch`               | `tests::test_cosine_*`                                           |
| `content_hash`                   | `content_hash`                          | `tests::test_content_hash_*`                                     |
| `compress_span_blob`             | `compress_blob_raw`                     | `span_ops::tests::test_compression_roundtrip_and_passthrough`    |
| `decompress_span_blob`           | `decompress_blob_raw`                   | `span_ops::tests::test_compression_roundtrip_and_passthrough`    |
| `native_chunk_and_extract`       | `chunk_bytes_core`                      | `span_ops::tests::test_chunk_reconstructs_exact_utf8_and_hashes` |
| `native_filter_matching_indices` | `filter_matching_indices_core`          | `tests::test_tfidf_and_span_scan_pure_rust`                      |
| `native_scan_terms_lines`        | `scan_terms_lines_core`                 | `tests::test_tfidf_and_span_scan_pure_rust`                      |

### `hbllm_compute`
| Python Export                   | Pure-Rust API (`--no-default-features`)                        | Native Unit Test                                                                                                        |
| :------------------------------ | :------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------- |
| `snn_step_lif_simd`             | `kernels::snn_step_lif_core`                                   | `kernels::tests::lif_step_fires_and_sets_refractory`                                                                    |
| `forecast_hazard_density_simd`  | `kernels::forecast_hazard_density_core`                        | `kernels::tests::hazard_density_is_normalized_and_bounded`                                                              |
| `causal_attribution_simd`       | `kernels::causal_attribution_core`                             | `kernels::tests::causal_attribution_validates_lengths`                                                                  |
| `fast_astar_search`             | `kernels::fast_astar_search_core`                              | `kernels::tests::astar_and_rollout_find_valid_path`                                                                     |
| `bitboard_simulate_rollout`     | `kernels::bitboard_simulate_rollout_core`                      | `kernels::tests::astar_and_rollout_find_valid_path`                                                                     |
| `kuramoto_phase_step_simd`      | `kernels::kuramoto_phase_step_core`                            | `kernels::tests::kuramoto_and_grid_cell_preserve_bounds`                                                                |
| `grid_cell_path_integrate_simd` | `kernels::grid_cell_path_integrate_core`                       | `kernels::tests::kuramoto_and_grid_cell_preserve_bounds`                                                                |
| `snn_patch_forward_simd`        | `kernels::snn_patch_forward_core`                              | `kernels::tests::snn_patch_and_continuous_encoders_work_without_python`                                                 |
| `snn_continuous_encode_simd`    | `kernels::snn_continuous_encode_core`                          | `kernels::tests::snn_patch_and_continuous_encoders_work_without_python`                                                 |
| `snn_eligibility_step_simd`     | `kernels::snn_eligibility_step_core`                           | `kernels::tests::snn_eligibility_and_wta_work_without_python`                                                           |
| `snn_sparse_wta_topk`           | `kernels::snn_sparse_wta_topk_core`                            | `kernels::tests::snn_eligibility_and_wta_work_without_python`                                                           |
| `UniversalEngine`               | `engine::UniversalEngineCore` (`dequantize_4bit`, `gemv_4bit`) | `engine::tests::dequantize_and_gemv_match_scalar_reference`, `engine::tests::validates_group_size_and_shape_mismatches` |

## Migrated Python Search Caller Audit (`M1-19-09`)

| Python Entry Point                                                | File                                     | Backend Policy         | Fallback Behavior                                           |
| :---------------------------------------------------------------- | :--------------------------------------- | :--------------------- | :---------------------------------------------------------- |
| `NativeAccelerationRegistry.require_native`                       | `hbllm/native/registry.py`               | Strict native required | Raises `RuntimeError` (zero fallback)                       |
| `HybridSpanIndex(..., require_native=True)`                       | `hbllm/hcir/stores/hybrid_span_index.py` | Strict native required | Raises `RuntimeError` (zero fallback)                       |
| `HybridSpanIndex.from_sqlite_to_native(..., require_native=True)` | `hbllm/hcir/stores/hybrid_span_index.py` | Strict native required | Raises `RuntimeError` (zero fallback)                       |
| `HybridSpanIndex(..., use_native=True)` (default)                 | `hbllm/hcir/stores/hybrid_span_index.py` | Native primary         | Transitional `PythonHybridSpanIndex` for unmigrated callers |
| `LargeIOService.__init__`                                         | `hbllm/serving/large_io_service.py`      | Native primary         | Transitional (M5 cutover)                                   |
| `create_services` (`disk_idx_path`)                               | `hbllm/hcir/kernel/services.py`          | SQLite disk index      | Transitional (M5 cutover)                                   |
| `OutOfCoreTrainer.__init__`                                       | `hbllm/training/out_of_core_training.py` | Native primary         | Transitional (M5 cutover)                                   |
| `compute_geodesic_path_result(..., use_native=True)`              | `hbllm/hcir/algorithms/geodesic.py`      | Native primary         | Transitional Python A* (M5 cutover)                         |

# Function-Level Native Rust Parity Inventory (V4 M0–M5 Status)

> **Deployment distinction (updated 2026-12-27):** The Cargo workspace contains **15 pure-Rust crates** (zero `pyo3`/`numpy`/`Python` under `--no-default-features`) and **10 Python extension wheel crates** (`cdylib` via PyO3 selected dynamically via `cargo metadata` in `.github/workflows/ci.yml` and verified by `test_deployment_configs.py::test_la15`). The 5 non-wheel pure-Rust crates are `hcir_kernel`, `hcir_codec`, `hcir_vm`, `hcir_cognition`, and `hcir_node`.
>
> **Honest M6 Status (NOT_IMPLEMENTED / NOT STARTED):** `699` `.py` files remain in `hbllm/`, `313` `.py` files remain in `plugins/`, `188` `.rs` files exist in `rust/`, and `0/103` retirement decisions are owner-signed (`entrypoint_closure_211.tsv`: `103` `OWNER_REVIEW_REQUIRED`). Python reference baseline stays pinned at `88842481e8c49f068f66d53cd32ee47e95a947ca` (isolated parity oracle). Note: `reports/migration-current/summary.json` is historical at `a8bc2696`; live table counts from `reports/migration-current/*.tsv` are `inventory_2028` (`699` runtime open, `313` plugin open, `535` oracle, `321` retained, `106` unclassified, `54` Rust source), `test_port_3600` (`1,738` + `1,617` open, `245` active arch gate), and `finding_register_current_99` (`46` verified, `52` deep-audit open, `1` `BLOCKED_ENV`).

## Section 9 Pinned Python Behavior Matrix (`88842481e8c49f068f66d53cd32ee47e95a947ca`)

| Python Module (at `88842481`) | LOC / Classes / Defs | Rust Owner & Route | Disposition | Evidence / Remaining Gap |
| :--- | :--- | :--- | :--- | :--- |
| `hcir/grounding/active_multimodal_learner.py` | 752 / 3 / 11 | `hcir_cognition::multimodal_cycle` + `/v1/multimodal/observe` | `INTENTIONAL_REPLACEMENT` (`PARTIAL`) | Delayed naming, fusion, replay (`s3`, `s8`) pass; baseline lacks event-level replay API |
| `hcir/grounding/live_multimodal_stream.py` | 958 / 6 / 36 | `hcir_cognition::video_motion` + `video_decoder` | `PARTIAL` | Bounded `MAX_RETAINED_STREAM_SEQ=4096`, `decode_video_vfr_native`, 10× stream (`s8`, `v01`–`v30`) pass; live mic/cam hardware unverified |
| `hcir/grounding/multimodal_dialogue.py` | 983 / 2 / 15 | `hcir_cognition::language` + `hcir_node::hcir_handlers` (`/v1/chat/completions`) | `PARTIAL` | Explicit referent carryover, topic shifts, ambiguity preserve/clear, negation/conflict/correction downgrading, and 4-step resolution (`en`/`si`/`ta`, `m4_discourse_and_strips_ssp` `3/3`); full Pack 05 conversational text parity runner open |
| `hcir/world/digital_twin.py` | 206 / 3 / 10 | `hcir_node::capability_port` (`world.sync_twin`) | `EQUIVALENT_CORE` | Monotonic version, stale/conflict reject, true no-op replay (`p0_1`, `w05`) |
| `hcir/world/prediction_error.py` | 81 / 2 / 2 | `hcir_vm` (`world.evaluate_error`) + `video_pattern` | `EQUIVALENT_CORE` | Structured prefix forecast error (`s8`, `v22`) |
| `hcir/world/verification_gate.py` | 510 / 6 / 21 | `hcir_vm::effects::DeviceDispatchOwner` | `EQUIVALENT_CORE` | Trusted observation ownership, independent reconciliation, persisted policy-derived reward (`s4`, `p0_3_4_5`, `v24`, `v25`) |
| `hcir/world/motor_calibration.py` | 697 / 5 / 39 | `hcir_vm::effects` | `UNSUPPORTED_PROFILE` | Physical actuator calibration & hardware stop handling `BLOCKED` |
| `hcir/planning/universal.py` | 2566 / 1 / 46 | `hcir_cognition::planning` + `hcir_node::capability_port` (`planning.generate_candidates`) | `PARTIAL` | Additive Dijkstra default preserved (`planner_and_world_predict` `1/1`), plus opt-in `planner_mode: "strips"` (delete-before-add + independent forward sim) and `"ssp"` (pure-Rust `run_stochastic_shortest_path` + `DirichletRiskPosterior`); closed-loop 40-episode Pack 04 runner parity open |
| `hcir/capabilities/planning_capabilities.py` | 377 / 1 / 6 | `hcir_node::capability_port` (`planning.*`) | `PARTIAL` | Proposal-only additive planning verified (`s6`, `w05`); full Python solver parity open |
| `network/multi_agent/coordinator.py` | 352 / 1 / 16 | `hcir_node::state_persist` + `capability_port` (`agents.*`) | `EQUIVALENT_CORE` | CSPRNG owner-clock leases, monotonic incarnation across remove/re-register, zero-gen reject, boundary expiry (`s4`, `p0_3_4_5`, `w03`) |
| `drivers/motor_authorization.py` | 185 / 0 / 3 | `hcir_vm::effects` + `hcir_node::auth` | `EQUIVALENT_CORE` | Stable `operation_id`, lost-ack non-resend, live grant check (`s4`, `p0_3_4_5`, `w04`) |
| `serving/chat.py` | 176 / 0 / 2 | `hcir_node::hcir_handlers` (`/v1/chat/completions`) | `PARTIAL` | Frozen replay + referent tracking (`s7`, `p1_1_2`); full Python chat option matrix open |
| `serving/streaming.py` | 258 / 1 / 10 | `hcir_node::server` (`POST /v1/turn/stream`) | `EQUIVALENT_WIRE` / `BUFFERED_ALIAS` | Wire-flushed incremental SSE proven via TCP barrier (`s7`); catalog alias `/v1/chat/stream` explicitly marked `buffered_alias` |
| `serving/routers/audio_router.py` | 612 / 0 / 13 | `hcir_perception_rs` + `hcir_node::server` | `PARTIAL` | WAV speech ingest/synth & presence verified (`w04`); live streaming audio I/O hardware unverified |
| `serving/studio/plugins.py` | 289 / 1 / 12 | `hcir_node::plugins::PluginHost` | `EQUIVALENT_CORE` | Transactional staging, serialized file lock, `Write`/`Sync`/`Rename`/`PostRenameDirSync` fault tests + `reconcile_from_disk` (`s4`, `p0_3_4_5`, `w06_w09`) |

## Additional Unresolved / Blocked Profiles (Section 9)

- **Documents (`doc_extract.rs`):** Plain text/MD/CSV/TSV/HTML, uncompressed + `/FlateDecode` PDF, and bounded pure-Rust ZIP `.docx`/`.xlsx`/`.epub` extractors implemented & security-tested (reusing locked `flate2 1.1.9`, bomb/CRC32/traversal/encrypted rejections; `m5_doc_extract_and_planning` `2/2`, `profile_memory_collections_sqlite` `2/2`). Encrypted PDFs/ZIPs and non-deflate/OCR image-only PDFs return explicit HTTP `501` (`UnavailableProvider`).
- **External transport:** Loopback WebRTC signaling and offline web fixtures pass (`w03`, `w06_w09`); two-peer live WebRTC and authorized live HTTP web fetch remain `OPEN`/`UNAVAILABLE`.
- **Deployment:** Zero `libpython` dynamic links verified on `hbllm-node`; standalone Python-free container image runtime check remains `PENDING_EXTERNAL_IMAGE`.
- **Devices:** Simulated & fault-injected transports verified; physical hardware actuator transport remains `BLOCKED` (no approved hardware environment).
- **Legacy removal (`M6`):** `0/103` owner-signed retirement approvals (`OWNER_REVIEW_REQUIRED`); no Python modules removed.
- **Recorded multimodal dataset:** Synthetic & FFmpeg-decoded VFR MP4 tests pass (`s8`, `v21`); independently recorded real-world multimodal dataset remains `BLOCKED`.
- **Dependency audit:** `Pillow` CVE-2026-137940 (`vision` optional extra) external blocker.

## Summary Across All 15 Workspace Crates (Wave 1 Classifications)

| Crate | Maturity Class | Pure-Rust Modules | Python Binding Layer | Evidence / Remaining Gaps |
| :--- | :--- | :--- | :--- | :--- |
| `hcir_graph` | `PRODUCTION_VERIFIED` *(local)* | `chunk`, `fold_events`, `graph`, `hash`, `algorithms` | `python.rs` | Parity tested; zero PyO3 under `--no-default-features` |
| `hcir_kernel` *(M1/R0)* | **`WAVE 1 COMPLETE / CONTRACT FROZEN`** *(local; [`m1-contract.md`](m1-contract.md))* | `authority`, `contracts`, `delegation`, `ontology`, `publication`, `receipt`, `runtime` (incl. `TxOutcome::ReturnWithoutCommit`), `store`, `tiers`, `bin/hcir-fixture-runner`, `bin/hbllm-migration-check` | *(none — pure Rust)* | **130** failpoints + full default suite (`G12`–`G24`, `STATE-001`–`006`); full-release strict ledger rows remain open |
| `hcir_codec` *(M2/R1)* | `CONTRACT_TESTED` / `INTEGRATION_VERIFIED` | `ast`, `value`, `bytecode`, `seed`, `text`, `package`, `bin/hcir-codec` | *(none — pure Rust)* | `18/18` (`codec_acceptance` `9/9`, `codec_roundtrip_and_limits` `9/9`); arbitrary-precision `BigInt` (raw-JSON BLAKE3 matching Python) and all 28 Python `_MULTILINE_HEADS` implemented; native YAML adapter & full Python typed-node byte-level golden suite remain `PARTIAL` |
| `hcir_vm` *(M3/R2)* | `CONTRACT_TESTED` / `INTEGRATION_VERIFIED` | `registers`, `vm`, `turn`, `capabilities`, `capability_context`, `capability_handlers`, `effects`, `executive` | *(none — pure Rust)* | **18/18** `hbllm_hcir_vm` (incl. structured `world.evaluate_error`, proposal-only OLS `math.discover`, `ScopedCapabilityPort`, `EffectLifecycleState`, `ExecutiveRuntime`); live external providers remain unavailable |
| `hcir_cognition` *(M4/R3)* | `PARTIAL` (`INTEGRATION_VERIFIED` core) | `fuzzy`, `planning`, `learning`, `integrated`, `multimodal_cycle`, `video_motion` (bounded `MAX_RETAINED_STREAM_SEQ`), `video_pattern` (`evaluate_prefix_forecast`), `video_decoder` | *(none — pure Rust)* | Synthetic `eval-multimodal` & real FFmpeg `v21` MP4 pass; real-world recorded multimodal dataset `BLOCKED`; VFR source PTS preservation & deeper multilingual discourse `PARTIAL` |
| `hcir_node` *(M5/R4)* | `INTEGRATION_VERIFIED` *(limited single-node profile)* | `auth`, `capability_port`, `doc_extract`, `hcir_handlers`, `large_io`, `mcp_handler`, `migration`, `network`, `plugins`, `server`, `sqlite_reader`, `state_persist`, `w02_handlers`, `w04_presence`, `bin/hbllm-node` | *(none — pure Rust)* | Zero `libpython` links; `19/19` failpoint suites, `m5_doc_extract_and_planning` `2/2`, `planner_and_world_predict` `1/1`, `profile_memory_collections_sqlite` `2/2`, `replay_and_sleep_consolidation` `3/3`, `cognition_propose_and_outcome` `3/3`; FlateDecode PDF + bounded DOCX/XLSX/EPUB + `planner_mode: "strips"|"ssp"` implemented; external WebRTC/live HTTP fetch, hosted CI `docker-native-smoke` image, hardware transport, and `0/103` unsigned retirements remain open/blocked |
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

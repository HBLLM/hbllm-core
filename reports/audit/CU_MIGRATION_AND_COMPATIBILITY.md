# HBLLM Cognitive Module Unification — Migration & Compatibility Guide

This document summarizes every strictness, contract, and security change introduced on branch `feat/cognitive-contract-unification` (base `a9839785` → code SHA `77d44cef`) across Packages **C1–C9**.

## 1. Authority, Tenancy & Principal Scoping (C1, C8, C9)

- **Studio workspaces (`CU-001` / `MM-001`):** `resolve_studio_workspace(tenant_id)` now fails closed with HTTP `401` when unauthenticated and only attaches to `brain.hcir_services` when `brain.tenant_id == tenant_id`. Test fixtures mocking a brain MUST set `brain.tenant_id`.
- **Session turns & capability execution (`CU-004` / `CU-013`):**
  - `CognitiveSystemRegistry` keys session turns by `(tenant_id, principal_id, session_id)` instead of `(tenant_id, session_id)`.
  - `GET /v1/memory/{session_id}` now forwards `principal=extract_principal_context(request)` (fixed in `77d44cef`) to match `POST /v1/chat`, `POST /v1/chat/stream`, and `WS /v1/chat/ws`.
  - `execute_capability(...)`, `large_io_router.py`, and `mcp_server.py` forward authenticated `PrincipalContext` and `read_only` mode flags.
- **Studio Knowledge Graph (`CU-027`):** Backend/bus errors raise `HTTPException` instead of silently returning `[]` / `{"entity_count": 0}`.
- **Proactive Events, Event Bus & Multi-Agent Coordinator (`CU-018` / `CU-023` / `CU-024`):** Audience/principal isolation enforced on `ProactiveEvent`, `KernelEventBus` wildcard/prefix subscriptions, and `MultiAgentCoordinator` result resolution (rejects forged peer/sender results and missing transports).

## 2. ABI, Pure Effect Allowlist & Calibration Contracts (C2–C4)

- **No optimistic ABI defaults (`CU-009`):** `CapabilityCall` generates unique `context_id` values; `CapabilityResult` defaults to `CapabilityStatus.UNKNOWN` and unique `receipt_id`. `normalize_capability_status` maps `OK`/`COMPLETED` aliases to `SUCCESS`.
- **Pure math allowlist (`CU-006` / `CU-029`):** Speculative/replay allowlist uses `PURE_MATH_CAPABILITIES` (excludes mutating `math.discover`). `math_capabilities` enforces `_MAX_MATH_EXPR_LEN = 4096`, `exact=True` `Fraction` arithmetic, `UNSUPPORTED` for complex outputs, and additive dimensional unit checks.
- **Fail-closed planning & world capabilities (`CU-007` / `CU-008`):**
  - `planning_capabilities` no longer invents default candidates, selects the first candidate on exception, or returns `SUCCESS` without real planner/decomposer backends.
  - `world_capabilities` returns `UNAVAILABLE` when `WorldKernel` is absent and denies `world.sync_twin` in `read_only=True`.
- **Strict calibration & temporal types (`CU-020` / `CU-021` / `CU-028`):** `EpistemicCalibrator` rejects non-`bool` outcomes (e.g., `"false"`). `EvidenceRecord` and `TemporalSpan` validate finite timestamps and explicit `ClockDomain`. `AttentionManager` enforces bounded conflict-reserved selection and `read_only=True`.
- **Fenced scheduler (`CU-019` / C9):** `ScheduledTask` carries `tenant_id`, `principal_id`, `generation`, `deadline_mono`, and `TaskState.EXPIRED`/`REJECTED`. `cancel_recurring` fences queued ticks. `_close_coro` catches `(RuntimeError, GeneratorExit)` with debug logging (keeping the broad silent `except` ratchet at `<= 17`).

## 3. Chat, Large I/O, Proofs, Artifacts & Document Hardening (C5)

- **Multimodal dual-input rejection (`CU-002` / `MM-002` / `MM-003` / `MM-009` / `MM-025`):** Sending both `text` and `wav_b64` returns HTTP `400`. `MultimodalDialogueRuntime.process_text` removes hardcoded `0.92`/`0.94` confidence and skips mutations in `read_only=True`.
- **Chat/SSE/WS terminal parity (`CU-003` / `MM-021`):** Terminal turn statuses (`pending_intervention`, `budget_exceeded`, `cancelled`, `denied`, `refused`, `conflicted`, `unsupported`, `persistence_failed`) never fall back to brain re-execution.
- **Large I/O & safe document extractors (`CU-005` / `CU-026`):** `doc_id` uses full SHA-256 content hashes (not `text[:2048]` or basename). `read_only=True` uses ephemeral `InMemorySpanStore`. ZIP/XML extraction enforces size/count/ratio limits, traversal rejection, DTD/entity rejection, and XLSX `<f>` formula provenance.
- **Response plans & HTML escaping (`CU-012` / `CU-016` / `CU-025`):** `ResponsePlan.proof_ids` preserves proofs; unverified/hypothetical/conflicted conclusions force `grounded=False`. `apply_response_style` preserves critical safety/negation/status sentences. `OutputCompiler` escapes HTML elements/attributes and neutralizes `--` inside comment padding.

## 4. Cross-Modal, Perception, Consolidation, Emotion & IIEC (C6–C8)

- **Cross-modal clock domains (`CU-011` / `MM-005`):** `CrossModalBindingEngine` rejects uncalibrated mixed clock domains (`media_relative` vs `epoch_utc`) by default. Pass `clock_offsets_s={(dom_a, dom_b): offset_s}` for calibrated alignment, or `allow_uncalibrated_scene_fallback=True` for explicitly labeled heuristic co-occurrence capped at `score <= 0.35`.
- **Read-only `ObservationEnvelope` (`CU-010`):** `DialogueService.process_dialogue(envelope, read_only=True)` no longer raises `PermissionError`; text envelopes evaluate via the Pure-HCIR read-only path, and non-text envelopes return `turn_status="refused"` + `memory_commit_status="read_only_skipped"` using `LanguageErrorType.UNSUPPORTED_CONSTRUCTION`.
- **Local-first audio (`MM-004` / `MM-030` / `MM-031` / `MM-034`):** `AudioPipelineConfig.allow_cloud_fallback` defaults to `False`. Cloud NVIDIA TTS/ASR is only invoked when explicitly selected or opted in. `AudioInputNode` scopes `_stream_buffers` by `f"{tenant_id}:{session_id}"` and honors `read_only`/`dispatch_dialogue`.
- **VisionNode hardening (`MM-013` / `MM-026` / `MM-028` / `MM-029`):** `allow_mock_provider` defaults to `False` (callers/tests needing Rust mock mode must pass `allow_mock_provider=True`). Media paths reject `..` traversal and paths outside `allowed_media_roots`; OCR is bounded by `ocr_timeout_s` and `max_media_bytes`. Cache keys include `(tenant_id, principal_id, entity_id, session_id)`.
- **Per-session turn manager, scoped RealityEventBus & AudioMemory (`MM-033` / `MM-041` / `MM-048`):** `ConversationTurnManager` isolates turn state per `(tenant_id, session_id)`. `RealityEventBus` adds `principal_id` and subscriber scope filters. `AudioMemory` scopes by `(tenant_id, principal_id)`, validates `model_id::space_id` + vector dimensions, and bounds observations (`max_observations=10_000`).
- **Default-domain curriculum grant (`MM-012`):** `knowledge_bridge._is_readable_concept` / `_is_readable_belief` require explicit `properties["visibility"] == "public"` or `public_grant is True` when reading `default`-tenant `t4_reading_curriculum` nodes cross-tenant.
- **Offline consolidation guards (`CU-017`):** `ExecutiveRuntime.run_offline_consolidation(read_only=...)` skips mutations when `read_only=True`, rejects trajectories with missing/bool/NaN/non-positive `terminal_reward` or `verified=False`, and journals `batches_committed`, `batches_total`, `committed_tx_ids`, and `partial_writes_occurred`.
- **Studio emotion endpoint (`CU-022`):** `/api/emotion/state` scopes by `tenant_id`, `principal_id`, and `agent_name`, stops scanning global plugin nodes across tenants, and returns `valence=None, arousal=None, emotion_label="unavailable", measured=False, status="not_loaded"` when unloaded.
- **IIEC native adapter (`CU-014`):** Preserves explicit valid `confidence_kind` values from `turn`/`epistemic_state` matching `CandidateOutput`'s Literal set instead of forcing `"heuristic"`.

## 5. Legacy Tests Updated for Strict Contracts

- `tests/unit/hcir/test_cycle2_hb001_hb017.py` (C2): probe registered under pure `math.symmetry_score` instead of mutating `math.discover`.
- `tests/unit/hcir/test_hcir_world_capabilities_and_kernel.py`, `test_hcir_capabilities_interconnection.py`, `test_text_math_and_agent_capabilities.py` (C3–C4): updated assertions that previously expected removed synthetic fallbacks.
- `tests/unit/perception/test_vision_node.py` (C6): passed explicit `allow_mock_provider=True` in the two mock-mode unit tests.
- `tests/integration/grounding/test_multimodal_book_knowledge_grounding.py` (C6): granted explicit `visibility="public"` on shared curriculum fixture (`MM-012`) and added `self.tenant_id = tenant` on `_DummyBrain` (`CU-001`).


## 6. Re-Audit Closure & Follow-Up Compatibility Notes (`3c393214` → `fbc810ad`)

- **Studio owner-thread helpers (`CU-R02`):** `resolve_studio_workspace(tenant_id)` no longer creates separate `studio_workspaces` / `studio_services_map` silos. Prefer `run_studio_on_tenant(...)` and `commit_studio_request_operations_async(...)` for async request paths. `ensure_studio_hubs_attached(bus)` preserves existing tenant bus attachments unless `force=True`.
- **OpenAI history & post-start failures (`CU-R04`):** `CognitiveSystemRegistry.process_dialogue(...)` accepts `ephemeral_evidence` and forwards attributed history from `/v1/chat/completions`. `LargeIOService.process_large_turn(...)` accepts `attributed_history`. Post-start exceptions return typed `turn_status="error"` instead of silently falling back to a second brain.
- **Cancel-after-dispatch & kernel sideband (`CU-R07`):** `_deep_sanitize_params` strips `_kernel_*` keys. Non-read-only capabilities cancelled after dispatch return `status="cancelled_after_dispatch"`, `reconciliation_required=True`, and `dispatched_result`. Proposal-only `planning.generate_candidates`, `planning.validate`, and `planning.expand` are permitted in read-only mode.
- **Event bus cross-tenant principal isolation (`CU-R11`):** Tenant-scoped private events require matching BOTH `tenant_id` AND `principal_id` (or explicit admin grant); tenant-less principal subscribers and `get_history(principal_id=...)` never return tenant-scoped private events.
- **Multimodal WS & speech read-only (`CU-R03` / `CU-R06` / `MM-030`):** `audio_router` WS requires JWT `exp` + `user_id`/`sub`, filters outbound messages by `principal_id`, preserves terminal frames on queue overflow, and returns honest `{"type": "config_ack", "status": "dispatched", "verified": False}`. `MultimodalStreamHub` adds `producer_id`, `max_sessions=256`, optional `cleanup_empty=False` default, and aligns missing-claim `principal_id` fallback with `JWTAuthMiddleware` (`"default"`). `AudioInputNode._transcribe_file` falls back to local Moonshine if configured NVIDIA REST fails.
- **Observation admission & hash separation (`CU-R05` / `MM-023`):** `DialogueService.process_dialogue(ObservationEnvelope, read_only=True)` returns `read_only_admitted` for capture-only observations, `read_only_evaluated` only when a query is present alongside genuine sensory data, `unavailable` for bare queries, `invalid` for bool/NaN values or hash conflation, and `denied` for scope/owner mismatch. `ObservationEnvelope` preserves the deterministic legacy `provenance_hash` seed while keeping `payload_hash` distinct (`.create()` no longer copies one hash into both).
- **Consolidation intent journal & scheduler states (`CU-R08` / `CU-R09`):** `ExecutiveRuntime.run_offline_consolidation()` emits `offline_consolidation_intent` before batch `0`, requires explicit boolean `verified is True and outcome_verified is True`, and calls `reconcile_partial_consolidation(...)` on mid-batch failure. `ServingTaskScheduler` adds `UNKNOWN`, `UNAVAILABLE`, `PARTIAL`, `PENDING_INTERVENTION`, `CONFLICTED`, `UNSUPPORTED` and never defaults unrecognized status dicts to `COMPLETED`.
- **Empirical calibration provenance (`CU-R10`):** `PlattProfile` requires `fitted=True`, `fit_sample_size >= 30`, `fit_dataset`, `fit_artifact_digest`, and `eval_ece` to emit `calibrated_posterior` (otherwise `heuristic_profile`). Out-of-range raw scores (`< 0` or `> 1`) return `unmeasured` with neutral `LR=1.0`.
- **Output scaffold separation & bounds (`CU-R12` / `CU-025` / `MM-018` / `MM-027` / `MM-046`):**
  - `DeterministicArtifactSynthesizer` defaults to `enable_token_padding=False` and `max_target_chars=131_072`; Python output includes `# ARTIFACT_STATUS: SCAFFOLD (not substantively verified executable)`. Explicit scale tests must pass `enable_token_padding=True`.
  - `CompiledArtifactResult` adds `substantive_verified_count` and `scaffold_count`; external `UnitVerifier` hooks must declare `verifies_semantics = True` to stamp `substantive_verified = True`.
  - `VisionNode` defaults to `allow_hash_embedding_fallback=False` (returns `[]` and `embedding_kind="unavailable"` when no real encoder exists). Fixed Python 3.12 `asyncio.get_running_loop()` in worker threads.
  - `SensoryToSymbolicDeRenderer.de_render` enforces `max_channels=64` and `max_samples_per_channel=65_536`.
- **Tenant-scoped reading curriculum & curiosity (`MM-012`):** `commit_propositions` and `ReadingCurriculumIngestor.ingest_book` accept `tenant_id` (defaulting to `workspace.tenant_id`), preserving strict cross-tenant isolation on `default`-scoped nodes. `EpistemicCuriosityController` inherits `tiered_workspace.tenant_id` when `tenant_id="default"`.

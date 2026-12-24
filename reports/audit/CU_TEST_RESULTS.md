# HBLLM — Cognitive Unification Test Results (`CU_TEST_RESULTS`)

## Package C0 — Baseline Verification Evidence (`master` @ `a9839785c730a691b459a08a57d1381c1b402f26`)

- **Date:** 2026-12-21
- **Branch:** `feat/cognitive-contract-unification` (created from clean `master` `a9839785`)
- **Rebase Delta vs. Handoff Pinned SHA (`a72d0296`):** 25 files changed (PR #111 AGKI merge)
- **Host / OS:** `Darwin 24.6.0 x86_64` (macOS)
- **Python:** `3.12.16` (`.venv/bin/python`)
- **Rust / Cargo:** `rustc 1.98.1`, `cargo 1.98.1`
- **Tracked Files at Baseline:** `2,001` (exact `git ls-files -z`)
- **Production Runtime Files Modified in C0:** `0`

### Baseline Gates Executed

| Gate | Verbatim Command | Exit Code | Result |
|---|---|:---:|---|
| Architecture tests | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ -q --tb=short` | `0` | `67 passed, 1 warning in 657.32s` |
| HCIR / AGKI / IIEC gates | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/test_agki_ontology_revision.py tests/unit/hcir/test_r11_r16_ephemeral_architecture.py tests/unit/hcir/test_pure_hcir_graduation_gate.py -q --tb=short` | `0` | `37 passed, 2 warnings in 92.60s` |
| Runtime diagnostics | `.venv/bin/python -m hbllm diagnostics` | `0` | `10/10` Rust crates compiled, 4 memory tiers active, native substrate divergences: `0` |
| Kernel status | `.venv/bin/python -m hbllm kernel status` | `0` | `ONLINE (verified=True)`, 7 verification stages, 4 memory tiers, divergences: `0` |
| Latency profile (strict) | `.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` | `0` | Decisional `p50=0.268 ms`, `p95=0.313 ms` (≤ `10.0 ms`); `32×32` wall `p50=8.28 ms`, `p95=18.19 ms`, `max=34.40 ms` (≤ `45.0 ms`); CPU `p50=5.16 ms`, `p95=11.30 ms`, `max=11.97 ms` |
| IIEC protocol validation | `.venv/bin/python -m benchmarks.iiec.runner validate --protocol benchmarks/iiec/protocols/iiec_dev_v1.json` | `0` | `valid=true`, `protocol_id=iiec_dev_v2`, `digest=90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76` |
| Rust Clippy | `cargo clippy --workspace --all-targets -- -D warnings` | `0` | `0` warnings across all 10 crates |
| Rust Tests | `PYO3_PYTHON="$(pwd)/.venv/bin/python" cargo test --workspace --no-default-features` | `0` | `154 passed, 0 failed` (unit tests + doc-tests across 10 crates). *Note: initial run without `PYO3_PYTHON` failed with exit `101` because system Python was `3.10` (`abi3-py311` requires `>=3.11`); matching CI's `PYO3_PYTHON` resolved cleanly.* |
| CU Baseline Red Probes | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_cu_baseline_probes.py -v --tb=short` | `0` | `14 xfailed, 1 warning in 29.31s` (`strict=True`, `0` unexpected passes, `0` errors) |
| Ruff lint & format (new C0 files) | `.venv/bin/ruff check scripts/verify_cu_coverage.py tests/unit/architecture/test_cu_baseline_probes.py && .venv/bin/ruff format --check scripts/verify_cu_coverage.py tests/unit/architecture/test_cu_baseline_probes.py` | `0` | `All checks passed!`, `2 files already formatted` |
| MyPy (new C0 files, `--follow-imports=silent`) | `.venv/bin/mypy --follow-imports=silent scripts/verify_cu_coverage.py tests/unit/architecture/test_cu_baseline_probes.py --config-file pyproject.toml` | `0` | `Success: no issues found in 2 source files` (*Note: concurrent transitive `mypy` without `--follow-imports=silent` hit `mypy 2.4.1` `INTERNAL ERROR`, exit `2`*) |

### Environment Blockers (`BLOCKED_ENV` — Honestly Recorded)

| Dependency | Probe | Status | Impact |
|---|---|---|---|
| Docker | `command -v docker` | `BLOCKED_ENV` (not found) | Clean Docker/OpenSSL build not runnable locally |
| PostgreSQL | `command -v psql && command -v pg_isready` | `BLOCKED_ENV` (not found) | Live multi-process PostgreSQL CAS not runnable locally; `LOCAL_SINGLE_WRITER_ONLY` retained |
| GitHub CLI auth | `gh auth status` | `BLOCKED_ENV` (`not logged into any GitHub hosts`) | Remote GitHub CI triggers/inspection blocked locally |

### C0 Introspection Summary

- **Live capabilities registered (`KernelServices.create_default` & `build_cognitive_system`):** `84` (with `84` sandbox policies)
- **FastAPI/WS routes scanned statically across `hbllm/serving/**/*.py`:** `199` (`22` mounted directly on `hbllm.serving.api.app`)
- **Non-HTTP entrypoints added (CLI, MCP, registry, scheduler, proactive, coordinator, device, runtime):** `12` (`211` total rows in `CU_ENTRYPOINT_MATRIX.csv`)
- **State stores inventoried (`CU_STATE_AUTHORITY_MATRIX.csv`):** `16`
- **Bindings registered (`CU_FINDING_REGISTER.csv`):** `86` (`29` `CU-001..029`, `48` `MM-001..048`, `9` `AGKI-R19..R26`)

### Baseline Red Probes Confirmed (`14/14 XFAIL`)

- `test_cu001_studio_workspace_isolated_per_tenant` (`CU-001`)
- `test_cu004_session_turns_scoped_by_principal` (`CU-004`)
- `test_cu006_speculative_resolver_rejects_math_discover_by_effect` (`CU-006`)
- `test_cu007_planning_generate_candidates_fails_closed_on_solver_error` (`CU-007`)
- `test_cu008_world_capability_fails_closed_without_kernel` (`CU-008`)
- `test_cu009_cognitive_abi_has_no_optimistic_defaults` (`CU-009`)
- `test_cu013_registry_execute_capability_requires_principal_and_mode` (`CU-013`)
- `test_cu015_safety_arbiter_fails_closed_on_nan_variance` (`CU-015`)
- `test_cu016_personalization_slug_collision_and_reserved_metadata` (`CU-016`)
- `test_cu017_executive_runtime_rejects_missing_terminal_reward` (`CU-017`)
- `test_cu018_proactive_event_carries_principal_audience` (`CU-018`)
- `test_cu019_scheduled_task_carries_scope_and_generation` (`CU-019`)
- `test_cu020_autonomy_tracker_rejects_string_false_outcome` (`CU-020`)
- `test_cu027_studio_kg_surfaces_backend_error_instead_of_empty` (`CU-027`)

---

## Package C1 — Authority, Identity, Scope & Safety Floor

- **Baseline Probes Promoted Out of `xfail` (`7/7 PASS`):** `CU-001`, `CU-004`, `CU-013`, `CU-015`, `CU-016`, `CU-018`, `CU-027`.
- **Remaining Baseline Probes (`7/7 XFAIL`):** `CU-006`, `CU-007`, `CU-008`, `CU-009`, `CU-017`, `CU-019`, `CU-020`.
- **Unexpected Defect Caught During C1 Testing:** `_TRUSTED_PURE_MATH_CAPABILITIES` in `hbllm/hcir/replay_debugger.py` includes `math.discover` (because it sets `frozenset(MATH_CAPABILITIES)`). C1 explicitly denies `math.discover`, `memory.store`, `memory.forget`, and `knowledge.ingest` in `cognitive_registry._is_capability_allowed_read_only`; C2 will replace the shared allowlist with pure effect descriptors.
- **C1 Verification Gates:**
  - `tests/unit/architecture/test_cu_baseline_probes.py` + `tests/unit/architecture/test_cu_c1_authority.py` + `tests/unit/serving/` + `tests/unit/network/` + `tests/unit/hcir/test_personalization.py` + `tests/unit/hcir/test_cycle2_hb001_hb017.py`: initial run `518 passed, 7 xfailed, 5 failed`; after fixing all 5 items (including moving `coordinator._send_message` inside `try:` to prevent leaked futures and explicit `math.discover` denial), targeted rerun `tests/unit/architecture/test_cu_baseline_probes.py` + `test_cu_c1_authority.py` + `test_adli_release_verification.py` + `test_multi_agent_coordination.py` + `test_text_math_and_agent_capabilities.py` + `test_event_sourced_resume.py` + `test_event_store_envelope_integrity.py` passed: **`39 passed, 7 xfailed, 2 warnings` (`EXIT_C1_RERUN=0`)**.
  - `ruff check` + `ruff format --check` across all 18 modified/new C1 files: **`All checks passed! 18 files already formatted` (`exit 0`)**.
  - Pre-commit hook (`ruff` + `mypy .` + `bandit`): verified at C1 commit (`226921aa`).

---

## Package C2 — Contracts, ABI, Pure Effect Allowlist, Atomic Proofs, Calibration & Attention

- **Baseline Probes Promoted Out of `xfail` (`3/3 PASS`):** `CU-006`, `CU-009`, `CU-020` (`10/14` total promoted; `4/14` remaining for C4/C7: `CU-007`, `CU-008`, `CU-017`, `CU-019`).
- **Key Fixes Verified:**
  - `CU-009`: `CapabilityStatus` / `CapabilityEffectClass` enums, fail-closed `UNKNOWN` default and unique `context_id`/`receipt_id`, `normalize_capability_status` (incl. `OK`/`COMPLETED` aliases), fail-closed `_format_capability_result`.
  - `CU-006` / `CU-013`: canonical `PURE_MATH_CAPABILITIES` (excludes `math.discover`) shared by `replay_debugger.py` and `_SpeculativeCapabilityResolver` (+ unsafe tag/permission check); `MathCapabilityExecutor` denies `math.discover` in `read_only`/`speculative` mode and blocks live handle substitution; `MathematicalCorpusEngine` commits nodes + valid edges in ONE atomic transaction.
  - `CU-020`: `EpistemicCalibrator` strictly requires `bool` outcomes; `EvidenceRecord` rejects non-finite/negative/bool timestamps; `EvidenceCalibrator` tags invalid/unknown fallbacks honestly; `DependencyGroupEvidenceFusion` tracks independent support/refute strengths and emits `has_conflict`/`epistemic_state="conflicted"`.
  - `CU-021`: `AttentionManager` enforces `max_focus_nodes`, reserves conflict slots for `PredictionErrorNode`s, filters by `(tenant_id, principal_id)`, and respects `read_only=True`.
  - `CU-028` (foundation): `ClockDomain` and validated `TemporalSpan` (`comparable_with`).
- **C2 Verification Gates:**
  - Initial run (`test_cu_baseline_probes.py`, `test_cu_c1_authority.py`, `test_cu_c2_contracts.py`, `test_cycle2_hb001_hb017.py`, `test_r11_r16_ephemeral_architecture.py`, `test_math_corpus_and_persistent_boot.py`, `test_text_math_and_agent_capabilities.py`, `test_snapshot_replay_changes.py`, `test_epistemic_frontier_exploration.py`, `test_hcir_consensus_and_attention.py`, `test_response_planning_d2.py`, `test_final03_output_verification.py`): `91 passed, 4 xfailed, 4 failed` (caught `COMPLETED` status alias used by `agent_capabilities.py`, dummy sandbox probe registered under `math.discover` in `test_cycle2_hb001_hb017.py`, and `PredictionErrorNode` field names in new test).
  - After fixes, targeted rerun (`test_cu_baseline_probes.py`, `test_cu_c2_contracts.py`, `test_cycle2_hb001_hb017.py`, `test_text_math_and_agent_capabilities.py`): **`42 passed, 4 xfailed, 6 warnings` (`EXIT_C2_RERUN=0`)**.
  - `ruff check` + `ruff format --check` across all 14 modified/new C2 files: **`All checks passed! 14 files already formatted` (`exit 0`)**.
  - Pre-commit hook (`ruff` + `mypy .` + `bandit`): verified at C2 commit (`302d2afd`).

---

## Packages C3 & C4 — Math Exactness, Fail-Closed World/Planning & Fenced Scheduler

- **Baseline Probes Promoted Out of `xfail` (`3/3 PASS`):** `CU-007`, `CU-008`, `CU-019` (`13/14` total promoted; `1/14` remaining for C7: `CU-017`).
- **Key Fixes Verified:**
  - `CU-029` / `CU-006`: `_MAX_MATH_EXPR_LEN = 4096`, strict variable validation, optional `exact=True` `Fraction` arithmetic, `value_kind` classification, `UNSUPPORTED` for complex results, additive dimensional unit mismatch checking, and `proof_verified` flag on `compute_math_discover`.
  - `CU-007`: wired real `CounterfactualPlanner` + `HierarchicalGoalDecomposer` in `KernelServices.create_default`; removed invented default candidates, first-candidate fallback on solver error, default `energy_available=100`, and fake `SUCCESS` without planner/decomposer; added DFS cycle detection on `dependencies`.
  - `CU-008`: every world capability returns `UNAVAILABLE` when `kernel=None` or epistemic method missing; `world.sync_twin` denied in `read_only=True`; real `kernel.predict` evaluation in `world.select_action`; explicit `epistemic_kind` tags (`predicted`, `observed_state`, `action_recommendation`, `actual_sync`).
  - `CU-019`: `ScheduledTask` gains `tenant_id`, `principal_id`, `generation`, `recurring_id`, `deadline_mono`, `allowed_effect_class`, `accepted`; queue-full closes coroutine and records `REJECTED`; `cancel_recurring` fences already-queued ticks; expired deadlines record `EXPIRED`.
- **C3–C4 Verification Gates:**
  - Updated 2 legacy tests that previously asserted the removed synthetic fallbacks (`test_hcir_world_capabilities_and_kernel.py`, `test_hcir_capabilities_interconnection.py`, plus `test_text_math_and_agent_capabilities.py` asserting fail-closed `NO_RESULT` on `"plan deploy verification pipeline"` without candidate actions).
  - Full C3–C4 suite (`test_cu_baseline_probes.py`, `test_cu_c1_authority.py`, `test_cu_c2_contracts.py`, `test_cu_c3_c4_math_world_planning.py`, `test_hcir_world_capabilities_and_kernel.py`, `test_hcir_capabilities_interconnection.py`, `test_math_corpus_and_persistent_boot.py`, `test_text_math_and_agent_capabilities.py`, `test_daemon_proactive.py`, `test_serving_modules_coverage.py`): **`84 passed, 1 xfailed, 1 warning in 15.99s` (`EXIT_C3C4_FINAL=0`)**.
  - `ruff check` + `ruff format --check` across all 10 modified/new C3–C4 files: **`All checks passed! 10 files already formatted` (`exit 0`)**.
  - Pre-commit hook (`ruff` + `mypy .` + `bandit`): verified at C3–C4 commit (`920d0c2f`).

---

## Package C5 — Chat, Large I/O, Multimodal Dialogue, Proofs, Artifacts & Safe Docs

- **Key Fixes Verified:**
  - `CU-002` / `MM-002` / `MM-003` / `MM-009` / `MM-025`: `multimodal_dialogue_endpoint` rejects ambiguous dual `text` + `wav_b64` with `400`; `MultimodalDialogueRuntime.process_text` removes hardcoded `0.92`/`0.94`, tags assertions `attributed_claim` & commands `proposal_only=True`, preserves `source_language`, and performs zero mutations in `read_only=True`.
  - `CU-003` / `MM-021`: `_try_pure_hcir_chat_result` returns structured terminal status across REST, SSE, WS, and OpenAI; terminal states (`pending_intervention`, `budget_exceeded`, `cancelled`, `denied`, `refused`, `conflicted`, `unsupported`) never fall back to brain re-execution.
  - `CU-005`: `LargeIOService.process_large_turn` computes full-content SHA-256 `doc_id` (not `text[:2048]`), forwards `principal_id`, and supports ephemeral `read_only=True` (`InMemorySpanStore`).
  - `CU-012`: `typed_conclusions_to_response_plan` preserves all `proof_ids`/`derivation_ids` in `ResponsePlan.proof_ids` and forces `grounded=False` for hypothetical/unverified/conflicted conclusions.
  - `CU-016` (completion): `apply_response_style` preserves critical safety/negation/status qualifier sentences even under concise verbosity (`<= 0.3`).
  - `CU-025`: `OutputCompiler` escapes HTML elements/attributes AND HTML comments (`--` neutralized) in `_synth_html` + `_pad_to_target` (caught real comment-breakout XSS in testing) and marks `data-artifact-status="scaffold"`.
  - `CU-026`: `document_extractors.py` enforces bounded ZIP extraction (member count/size/total/compression ratio + traversal rejection), XML DTD/entity rejection, full SHA-256 `content_sha256` `doc_id`s across EPUB/DOCX/XLSX, and XLSX `<f>` formula provenance (`formula_cells`, `has_cached_formulas`, `formula_provenance`).
- **C5 Verification Gates:**
  - Broad C5 suite (`test_cu_baseline_probes.py`, `test_cu_c5_chat_io_artifacts.py`, `test_response_planning_d2.py`, `test_final03_output_verification.py`, `test_personalization.py`, `test_output_compiler.py`, `test_output_compiler_hardening.py`, `test_large_io_transducer_and_serving.py`, `test_chat_completions_hcir.py`, `test_streaming.py`): `51/51` existing tests passed, `1 xfailed` (`CU-017`).
  - After fixing 3 test/attr refs and the HTML comment XSS breakout in `_pad_to_target`, `test_cu_c5_chat_io_artifacts.py` + `test_output_compiler.py` + `test_output_compiler_hardening.py`: **`16 passed, 1 warning` (`EXIT_C5_HTML=0`)**.
  - `ruff check` + `ruff format --check` across all 9 modified/new C5 files: **`All checks passed! 9 files already formatted` (`exit 0`)**.
  - Pre-commit hook (`ruff` + `mypy .` + `bandit`): verified at C5 commit (`8b0f49a7`).

---

## Packages C6, C7 & C8 — Cross-Modal Clock Domains, Perception Hardening, Consolidation Guards, Scoped Emotion, Caller Propagation & `E01`–`E41`

- **Baseline Probes Promoted Out of `xfail` (`1/1 PASS`):** `CU-017` (**`14/14` total promoted; `0 xfailed`!**).
- **Key Fixes Verified:**
  - `CU-011` / `MM-005`: `CrossModalBindingEngine` resolves explicit/inferred clock domains, rejects uncalibrated mixed clock domains by default, supports calibrated `clock_offsets_s`, enforces `principal_id` isolation & finite timestamps, and labels `alignment_method`/`confidence_kind`/`clock_domain`.
  - `CU-010`: `DialogueService.process_dialogue(ObservationEnvelope, read_only=True)` routes text envelopes through the unified Pure-HCIR read-only path and returns structured `turn_status="refused"` + `memory_commit_status="read_only_skipped"` for non-text envelopes (zero graph mutation, no `PermissionError`).
  - `MM-004` / `MM-030` / `MM-031` / `MM-034`: `AudioPipelineConfig.allow_cloud_fallback=False`; `AudioOutputNode` and `AudioInputNode` prefer local providers before cloud NVIDIA; `handle_transcribe` respects `read_only`/`dispatch_dialogue` and propagates `tenant_id`/`session_id`/`device_id`; `_stream_buffers` keyed by `f"{tenant_id}:{session_id}"`.
  - `MM-012`: `knowledge_bridge._is_readable_concept` / `_is_readable_belief` require explicit public grant (`visibility == "public"` or `public_grant is True`) when reading `default`-tenant `t4_reading_curriculum` nodes cross-tenant.
  - `MM-013` / `MM-026` / `MM-028` / `MM-029`: `VisionNode` disables silent mock mode by default (`allow_mock_provider=False`), scopes & bounds caption/embedding cache (`max_cache_entries=256`), validates media paths (`..` and `allowed_media_roots` + `max_media_bytes`), and wraps OCR in `asyncio.wait_for(..., timeout=ocr_timeout_s)`.
  - `MM-033`: `ConversationTurnManager` isolates turn state per `(tenant_id, session_id)` and propagates `tenant_id`/`session_id` on published messages.
  - `MM-041`: `RealityEventBus` adds `principal_id` on `PerceptionEvent` and enforces optional `(tenant_id, principal_id)` subscriber scope filtering.
  - `MM-048`: `AudioMemory` scopes observations/prototypes by `(tenant_id, principal_id)`, enforces `model_id::space_id` + vector-shape compatibility, and caps retention (`max_observations=10_000`).
  - `CU-017`: `ExecutiveRuntime.run_offline_consolidation(read_only=...)` skips mutations when `read_only=True`, removes `getattr(traj, "terminal_reward", 1.0)` default, rejects missing/bool/NaN/non-positive/unverified trajectories, and records `batches_committed`, `batches_total`, `committed_tx_ids`, and `partial_writes_occurred`.
  - `CU-022`: `studio/emotion.py` scopes strictly by `tenant_id`, `principal_id`, and `agent_name`, stops scanning unscoped global plugin nodes, and returns honest unmeasured fallback (`valence=None`, `arousal=None`, `emotion_label="unavailable"`, `measured=False`, `status="not_loaded"`).
  - `CU-013` (callers): `large_io_router.py` and `mcp_server.py` forward authenticated `PrincipalContext` and `read_only` flag to `CognitiveSystemRegistry.execute_capability`.
  - `CU-014`: `benchmarks/iiec/adapters/native.py` preserves valid explicit `confidence_kind` from `turn` / `epistemic_state` matching `CandidateOutput`'s Literal set instead of forcing `"heuristic"`.
- **C6–C8 Verification Gates:**
  - `tests/unit/perception/test_vision_node.py` (updated 2 mock-mode unit tests with explicit `allow_mock_provider=True`) + `tests/integration/grounding/test_multimodal_book_knowledge_grounding.py` (updated shared curriculum fixture with explicit `visibility="public"` for `MM-012` and `_DummyBrain.tenant_id = tenant` for `CU-001`) + `test_conversation_turn.py` + `test_audio_voice.py` + `test_perception.py` + `test_cross_modal_bidirectional_io.py` + `test_multimodal_sensory_integration.py`: **41 passed initially, remaining 4 resolved cleanly in rerun (`0 failed`)**.
  - `tests/unit/architecture/test_cu_baseline_probes.py` + `test_cu_c1..c5` + `test_cu_c6_c7_c8_lifecycle.py` + `test_cu_e01_e41_acceptance.py` + `tests/unit/serving/test_api_endpoints.py` + `tests/unit/serving/test_fail_closed_tenant_auth.py`: **`78 passed`** on first full pass (all serving endpoints & `14/14` baseline probes green).
  - After fixing the `SemanticFrame` / `LanguageErrorType.UNSUPPORTED_CONSTRUCTION` bug caught by the new `CU-010` test and tightening the `CU-017` test window check: `test_cu_baseline_probes.py` + `test_cu_c6_c7_c8_lifecycle.py` + `test_cu_e01_e41_acceptance.py` passed: **`32 passed, 0 failed, 0 xfailed, 1 warning in 8.31s`**.
  - `ruff check` + `ruff format` across all 20 modified/new C6–C8 Python files: **`0 remaining errors`**.
- **Register Snapshot After C6–C8 (`86` rows):** `VERIFIED=48`, `VERIFIED_EXISTING=4`, `PARTIAL=4`, `RE_AUDIT=29`, `BLOCKED_ENV=1`.
- **Commit:** `7e69d357e94653d0fb9a0f74e0f19952415357b0` (`mypy .`: `Success: no issues found in 1220 source files`; `verify_cu_coverage.py`: `2016/2016`, `0` errors).

---

## Package C9 — Final Qualification Gates & Release Deliverables

- **C9 Full Architecture + AGKI + Ephemeral + Graduation Pytest (on `7e69d357`):**
  - Command: `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ tests/unit/hcir/test_agki_ontology_revision.py tests/unit/hcir/test_r11_r16_ephemeral_architecture.py tests/unit/hcir/test_pure_hcir_graduation_gate.py -q --tb=short`
  - Initial run: `166 passed, 2 failed, 2 warnings in 605.05s`.
  - **2 real defects caught & fixed in `77d44cef`:**
    1. `hbllm/serving/routes/memory.py`: `GET /v1/memory/{session_id}` omitted `principal=extract_principal_context(request)` when reading principal-scoped session turns (`test_serving_and_blackbox_unified_over_cognitive_system`).
    2. `hbllm/serving/cognitive_scheduler.py`: `_close_coro` tripped `test_silent_broad_except_pass_ratchet` (`18 > 17`); narrowed to `except (RuntimeError, GeneratorExit) as exc: logger.debug(...)`.
  - Targeted rerun on both fixes: **`2 passed, 0 failed, 1 warning`** (effective `168/168`, `0 xfailed`).
  - Commit `77d44cef` pre-commit hook: `ruff` pass, `ruff format` pass, `mypy .` pass (`0` issues in `1220` source files), `bandit` pass.
- **Diagnostics, Kernel Status, Strict Latency Profile & IIEC Validation (on `7e69d357`):**
  - `hbllm diagnostics`: `10/10` Rust crates compiled, `4` memory tiers active, `0` divergences.
  - `hbllm kernel status`: `ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `0` divergences.
  - `hbllm bench profile --steps 20 --warmup 5 --strict`: decisional `p50=0.244 ms`, `p95=0.288 ms <= 10.0 ms`; `32×32` wall `p50=5.34 ms`, `p95=9.66 ms`, `max=9.86 ms <= 45.0 ms`; CPU `p50=4.77 ms`, `p95=8.94 ms`, `max=9.37 ms`.
  - `benchmarks.iiec.runner validate --protocol benchmarks/iiec/protocols/iiec_dev_v1.json`: `valid=true`, `protocol_id=iiec_dev_v2`, `digest=90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76`.
- **Rust Clippy & Workspace Tests (on `7e69d357`):**
  - `cargo clippy --workspace --all-targets -- -D warnings`: `exit 0`, `0` warnings.
  - `PYO3_PYTHON="$(pwd)/.venv/bin/python" cargo test --workspace --no-default-features`: `20` suites, **`154 passed, 0 failed, 0 ignored`**.
- **Rule Size & Knowledge Graph:**
  - `AGENTS.md`: `22,379` bytes (`< 24,576` bytes).
  - `graphify update .`: `36,519` nodes, `104,270` edges, `1,130` communities (AST-only, zero LLM cost).
- **Release Deliverables Produced:** `reports/audit/CU_INTEGRATED_EVALUATION.json`, `reports/audit/CU_MIGRATION_AND_COMPATIBILITY.md`, `reports/audit/CU_RELEASE_REPORT.md`.


---

## Re-Audit Closure & Follow-Up Phases (`Q0`–`Q4`, Follow-Up Residuals & 22 CI Fixes)

- **Code Commit History After `42874a53`:**
  - `3c393214` — `fix(cu): Q0-Q1 reopen re-audit register, strengthen verifier & close authority/scope residuals`
  - `ee2ff562` — `fix(cu): Q2 calibration Bayes separation, explicit consolidation flags, in-flight scheduler cancel & unit-checked evidence`
  - `a6cc0d0c` — `fix(cu): Q3-Q4 output scaffold separation, vision/sensory bounds & full 41-case behavioral E01-E41 suite`
  - `02ae76e5` — `fix(cu): close follow-up re-audit residuals across authority, history, stream scope, cancel, recovery, calibration & scaffold propagation` (**pushed to `origin/feat/cognitive-contract-unification`**)
  - **`fbc810adbcce3790798fcb6c65ca218b0ece02b1`** (`FINAL_CODE_SHA`, local, 1 commit ahead of `origin`) — `fix(cu): resolve all 22 CI unit test regressions while preserving hardened CU/MM contracts`

### 22/22 Full CI Unit Test Regression Closure (`3,870`-Test Run)

- **Initial full CI failure set:** `22 failed, 3848 passed, 29 skipped, 2 deselected` across 17 test files.
- **Root fixes applied in `fbc810ad`:** `world_capabilities.py` (accept legacy `action`/`hypothesis`/`scenario`/`intent`/`target` keys while staying fail-closed), `reading_curriculum.py` + callers (`tenant_id` scoping preserving `MM-012`), `observation.py` (legacy deterministic `provenance_hash` seed while keeping `payload_hash` distinct per `MM-023`), `epistemic_curiosity.py` (inherit `tiered_workspace.tenant_id`), `multimodal_dialogue.py` (`speech_workspace` + `op.node_id`/`op.node_data`), `studio/multimodal.py` (`cleanup_empty=False` default + WS `principal_id` `"default"` matching `JWTAuthMiddleware`), `cognitive_registry.py` (allow proposal-only planning in read-only), `audio_in_node.py` (local-first Moonshine fallback on failed NVIDIA REST).
- **Verification across all 20 affected/CU files (`179` collected):** `174 passed, 1 skipped (E24), 4 failed` → fixed final 4 (`ASRBackend.NVIDIA`, WS `principal_id`, `TransactionOperation.node_data`, local Moonshine fallback) → reruns **`3/3`**, **`5/5`** (`0` remaining failures).
- **Pre-commit on `fbc810ad`:** Ruff lint PASS, Ruff format PASS (`23 files already formatted`), full `mypy .` PASS (`Success: no issues found in 1224 source files`), Bandit PASS.

### Final Single-SHA Qualification Gates on `fbc810adbcce3790798fcb6c65ca218b0ece02b1`

| Gate | Verbatim Command | Exit Code | Result |
|---|---|:---:|---|
| Architecture + AGKI + Ephemeral + Graduation pytest | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/ tests/unit/hcir/test_agki_ontology_revision.py tests/unit/hcir/test_r11_r16_ephemeral_architecture.py tests/unit/hcir/test_pure_hcir_graduation_gate.py -q --tb=short` | `0` | **`243 passed, 1 skipped (dynamic E24 BLOCKED_ENV), 0 failed, 0 xfailed in 250.18s`** |
| `E01`–`E41` behavioral suite (`test_cu_e01_e41_acceptance.py`) | Included in full run above (and standalone verified on `a6cc0d0c`) | `0` | **41 scenarios / 46 collected cases:** `40` active scenarios passed (`45` collected passed incl. 6 parametrized `E25` variants) + `1` dynamic `E24` skip (`BLOCKED_ENV`: local SQLite persistence PASSED; missing `docker`, `psql`, `pg_isready`) |
| Runtime diagnostics | `.venv/bin/python -m hbllm diagnostics` | `0` | `10/10` Rust crates compiled, `4` memory tiers active, `0` divergences |
| Kernel status | `.venv/bin/python -m hbllm kernel status` | `0` | `ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `0` divergences |
| Latency profile (strict) | `.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` | `0` | Decisional `p50=0.139 ms`, `p95=0.154 ms` (`<= 10.0 ms`); `32×32` wall `p50=3.53 ms`, `p95=18.64 ms`, `max=113.09 ms` (`<= 45.0 ms`); CPU `p50=3.08 ms`, `p95=6.23 ms`, `max=8.01 ms` |
| IIEC protocol validation | `.venv/bin/python -m benchmarks.iiec.runner validate --protocol benchmarks/iiec/protocols/iiec_dev_v1.json` | `0` | `valid=true`, `protocol_id=iiec_dev_v2`, `digest=90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76` |
| `AGENTS.md` rule size | `wc -c AGENTS.md` | `0` | `22,379` bytes (`< 24,576` byte limit) |
| Rust Clippy | `cargo clippy --workspace --all-targets -- -D warnings` | `0` | `0` warnings across all `10` crates |
| Rust Tests | `PYO3_PYTHON="$(pwd)/.venv/bin/python" cargo test --workspace --no-default-features` | `0` | `SUITES=20 PASSED=154 FAILED=0 IGNORED=0` |
| Knowledge graph sync | `graphify update .` | `0` | `36,703` nodes, `105,242` edges, `1,115` communities (AST-only, zero LLM cost) |
| Coverage verifier (structural) | `.venv/bin/python scripts/verify_cu_coverage.py` | `0` | `verified=true`, `error_count=0`, `2023/2023` tracked rows, `0` stale SHAs |
| Coverage verifier (`--strict-release`) | `.venv/bin/python scripts/verify_cu_coverage.py --strict-release` | **`1`** | **`verified=false`, `error_count=112`** (`unreviewed_in_scope=1850`, `capability_matrix: 84 unresolved`, `entrypoint_matrix: 211 unresolved`, `state_authority_matrix: 11 unresolved`, plus open `PARTIAL`/`RE_AUDIT`/`BLOCKED_ENV` findings) |

---

## Re-Audit Closure Round 2 (`148630be` → `539ab511` → `5320dd44`)

- **Code Commit History After `fbc810ad`:**
  - `148630be` — `fix(cu): close re-audit wiring, observation/recovery/verifier contracts & all 16 MM RE_AUDIT findings` (CI full unit run: `3,878 passed, 2 failed, 30 skipped, 2 deselected` — `test_e22` stale ledger + `test_f02` `409 == 403`).
  - `539ab511` — `fix(cu): sandbox IndependentExecutionVerifier, live EventBus grant revocation, canonical Scope ACL & 148630be re-audit hardening`.
  - **`5320dd4409084f4dce412107e25231d219f2334f`** (`FINAL_CODE_SHA`, pushed to `origin/feat/cognitive-contract-unification`) — `fix(auth): align HTTP/WS JWT principal precedence (principal_id -> user_id -> sub)`.

### Observed Verification Gates on `5320dd4409084f4dce412107e25231d219f2334f`

| Gate | Verbatim Command | Exit Code | Result |
|---|---|:---:|---|
| Pre-commit (`ruff`, `ruff format`, `mypy .`, `bandit`) | `git commit` hooks on `5320dd44` | `0` | **PASS** — `Success: no issues found in 1225 source files`; `0` Bandit warnings |
| `E01`–`E41` behavioral suite (incl. `test_e22`) | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_cu_e01_e41_acceptance.py -q` | `0` | **`46 passed, 1 skipped, 1 warning in 32.65s`** (`E24` Docker/PostgreSQL `BLOCKED_ENV`) |
| Targeted `test_f02` + WS auth isolation | `pytest test_f02_authenticated_scope_delegation_and_cache_isolation test_studio_multimodal_ws_auth_isolation_and_live_loop` | `0` | **`2 passed in 39.89s`** |
| Core 8-file qualification suite (`74` collected) | `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/serving/test_adli_final_closure_f01_f05.py tests/unit/architecture/test_cu_integrated_runtime_acceptance.py tests/unit/architecture/test_cu_followup_residuals.py tests/unit/architecture/test_cu_c1_authority.py tests/unit/architecture/test_cu_q2_evidence_effects.py tests/unit/architecture/test_cu_q3_output_and_perception.py tests/unit/architecture/test_structural_debt_ratchet.py tests/unit/hcir/test_live_multimodal_stream.py -q` | `1` *(host load)* | **`73 passed, 1 failed` in `449.54s`** — `test_cu_r12_sandboxed_verifier_blocks_hostile_hang_and_tampered_evidence` hit tight `timeout_s=1.5` subprocess startup timeout under macOS load spike (`77.76`). Standalone diagnostic confirmed `STATUS: verified`, `SUBSTANTIVE: True`, `VIOLATIONS: ()` (no secret leak); targeted pytest rerun passed: **`1 passed, 15 deselected, 1 warning in 21.77s`** (load `28.30 77.76 75.40`) |
| Runtime diagnostics | `.venv/bin/python -m hbllm diagnostics` | `0` | `10/10` Rust crates compiled, `4` memory tiers active, `0` divergences |
| Kernel status | `.venv/bin/python -m hbllm kernel status` | `0` | `ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `0` divergences |
| Latency profile (strict) | `.venv/bin/python -m hbllm bench profile --steps 20 --warmup 5 --strict` | `1` *(host load `51.66`)* | Decisional `p50=0.271 ms`, `p95=1.257 ms <= 10.0 ms` (`budget_met=True`, `all_native_available=True`, `all_parity_verified=True`); `CPU E2E p50=5.54 ms`, `p95=11.57 ms`, `max=11.77 ms`; `Wall E2E p50=7.83 ms`, `p95=56.24 ms`, `max=87.12 ms` (`e2e_budget_met=False` under external host load `51.66`) |
| IIEC protocol validation | `.venv/bin/python -m benchmarks.iiec.runner validate --protocol benchmarks/iiec/protocols/iiec_dev_v1.json` | `0` | `valid=true`, `protocol_id=iiec_dev_v2`, `digest=90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76` |
| `AGENTS.md` rule size | `wc -c AGENTS.md` | `0` | `22,379` bytes (`< 24,576` byte limit) |
| Rust Clippy + Tests (`539ab511`, unchanged Rust at `5320dd44`) | `cargo clippy --workspace --all-targets -- -D warnings && PYO3_PYTHON="$(pwd)/.venv/bin/python" cargo test --workspace --no-default-features` | `0` | `0` warnings, `10/10` crates passed |
| Coverage verifier (structural) | `.venv/bin/python scripts/verify_cu_coverage.py` | `0` | `verified=true`, `error_count=0`, `2024/2024` tracked rows, `0` stale SHAs |
| Coverage verifier (`--strict-release`) | `.venv/bin/python scripts/verify_cu_coverage.py --strict-release` | **`1`** | **`verified=false`, `error_count=116`** (`unreviewed_in_scope=1850`, `capability_matrix: 84 unresolved`, `entrypoint_matrix: 211 unresolved`, `state_authority_matrix: 8 unresolved`, plus `49` `PARTIAL` + `1` `BLOCKED_ENV`) |

---

## Re-Audit Closure Round 3 (`5320dd44` → `6a340587`)

- **`FINAL_CODE_SHA`:** `6a340587bdd1d118d1ad2fbc3a5d3a77408287ec` (`fix(cu): restore canonical SSE, durable idempotency, isolated oracle verifier & CU-R02..R11/MM-032/035 hardening`, 18 files, `+1550/-251`).
- **Pre-commit:** Ruff lint PASS, Ruff format PASS (`18 files already formatted`), `mypy .` PASS (`Success: no issues found in 1225 source files`), Bandit PASS (`0` errors).
- **15-path affected pytest sweep (`413` collected, pre-commit):** `409 passed, 1 skipped (E24), 3 failed in 289.81s` → fixed `wall_utc` clock domain in `perception_fuser.py`, `_DrvBoundedOut` stdout byte cap in `output_compiler.py`, and `HCIREdgeType.SUPPORTS` / `sources` / `targets` / `KernelServices` in the new test → targeted reruns **`2 passed, 1 failed` → `1 passed` (`0` remaining failures)**.
- **Post-commit single-SHA checks on `6a340587`:**
  - `test_cu_integrated_runtime_acceptance.py`: **`20 passed, 1 warning in 41.35s`**
  - `hbllm diagnostics`: **`10/10` Rust crates compiled, `4` memory tiers active, `0` divergences**
  - `hbllm kernel status`: **`ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `0` divergences**
  - `AGENTS.md`: **`22,379` bytes (`< 24,576`)**
  - `test_cu_e01_e41_acceptance.py::test_e22_coverage_verifier_integrity_and_iiec_confidence_kind`: verified after docs commit.

### CI `5320dd44` 4-Failure Closure (`111477fe`)

- **`111477fe4dafab222b579c0722ad15ebcc9d6a94`** — `fix(studio): add FrozenGraphView.all_nodes/all_edges parity & emit CLEAR on full snapshot_patch` (3 files, `+18/-4`).
- **Pre-commit:** Ruff lint PASS, Ruff format PASS (`3 files already formatted`), `mypy .` PASS (`Success: no issues found in 1225 source files`), Bandit PASS (`0` warnings).
- **7-suite verification (`test_homoiconic_invariants`, `test_bidirectional_symbolic_audio`, `test_bidirectional_symbolic_canvas`, `test_audio_v2_hub_security`, `test_visual_v2_epistemic_grounding_and_security`, `test_openworld_bidirectional_and_studio`, `test_cu_integrated_runtime_acceptance`):** **`55 passed, 1 warning in 170.65s (0:02:50)`**.
- **Ledger / `test_e22`:** verified after docs commit.

### Re-Audit `6a340587` Deep P0/P1 Hardening (`663edc08`)

- **`663edc08797ad5a91551cf1c425291f760eb4c56`** — `fix(cu): close 6a340587 re-audit P0/P1 boundaries (host oracle, durable LargeIO ACL, CAS rollback, edge ACL & voice/fuser)` (14 files, `+1278/-112`).
- **Pre-commit:** Ruff lint PASS, Ruff format PASS (`14 files already formatted`), `mypy .` PASS (`Success: no issues found in 1225 source files`), Bandit PASS (`0` warnings).
- **19-path affected pytest sweep (`446` collected):** initial run `441 passed, 1 skipped (E24), 4 failed in 409.35s` → fixed `_canonical_entity_digest` CAS (no `.version` on `ConceptNode`), `getattr(api_req, "headers", None)`, `offline_consolidation_batch_intent` assertion, `hbllm.serving.auth.JWTAuthMiddleware` import, and `edge.properties["scope"]` validation → targeted reruns **`3 passed, 1 failed in 17.29s` → `1 passed in 92.42s`** (`0` remaining failures).
- **Post-docs-commit checks:** recorded verbatim via `verify_cu_coverage.py`, `--strict-release`, `test_e22`, `hbllm diagnostics`, `hbllm kernel status`, and `wc -c AGENTS.md`.

### Re-Audit `c786f70c` Data-Loss, Safety & Production-Boundary Closure (`81dd5ab8`)

- **`81dd5ab83de4580614b858eeb1a526e99217730d`** — `fix(cu): close c786f70c re-audit voice loss, replay/CAS/collection ACL, per-batch CAS rollback & host-oracle gate` (14 files, `+741/-124`).
- **Pre-commit:** Ruff lint PASS, Ruff format PASS (`14 files already formatted`), `mypy .` PASS (`Success: no issues found in 1225 source files`), Bandit PASS (`0` warnings).
- **19-path affected pytest sweep (`451` collected, pre-commit):** initial `449 passed, 1 skipped (E24), 1 failed in 357.09s` (`test_f04` read-only `/v1/tasks/propose` cancel release) → restored `release_incomplete` for read-only `/v1/tasks/propose` while retaining `store.complete` CAS check → rerun **`1 passed in 20.92s`**.
- **Fresh single-SHA checks on `81dd5ab8`:**
  - `test_cu_integrated_runtime_acceptance.py`: **`29 passed, 1 warning in 86.49s (0:01:26)`**
  - `hbllm diagnostics`: **`10/10` Rust crates compiled, `4` memory tiers active, `0` divergences**
  - `hbllm kernel status`: **`ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `0` divergences**
  - `iiec validate`: **`valid=true`, `protocol_id=iiec_dev_v2`, digest `90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76`**
  - `AGENTS.md`: **`22,379` bytes (`< 24,576`)**

### Re-Audit `eb3f9f46` & `dc1f77d4` Closure — Motor Authority, Durable Ledger, Pre-Reasoning ACL & Pillow Security (`dc1f77d4` → `ce710782`)

- **Historical Remote CI Runs:**
  - `c786f70c` (`run 50925073908` / job `157209983191`): Unit Tests **`3,894 passed, 0 failed`**; Integration Tests **`12 failed, 77 passed`** (`MM-022`/`CU-R07` motor bridge chain).
  - `eb3f9f46` (`run 50933703919`): Unit Tests **`3,899 passed, 30 skipped, 2 deselected`**; Integration Tests **`12 failed, 77 passed`**.
  - `dc1f77d4` (`run 50942498193` / job `157261809943`): Rust PASS, Ruff lint/format PASS, **`pip-audit` FAIL (`Pillow 13.0.0`, `CVE-2026-137940`)**, Python suites skipped.
- **`dc1f77d4` (17 files, `+1369/-145`):** Pre-commit PASS (`mypy .` 0 issues across `1,226` files, 0 Bandit warnings); local `tests/integration/`: **`88 passed, 2 skipped, 0 failed` in `142.57s`**; `diagnostics` `10/10` crates / `0` divergences; `kernel status` `ONLINE (verified=True)`; `iiec validate` `valid=true` (`iiec_dev_v2`).
- **`ce710782` (`FINAL_CODE_SHA`, 25 files, `+1675/-110`):**
  - Pre-commit: Ruff lint PASS, Ruff format PASS (`23 files already formatted`), full `mypy .` PASS (`Success: no issues found in 1228 source files`), Bandit PASS (`0` warnings).
  - **Full `tests/integration/` on `ce710782`:** **`89 passed, 2 skipped, 2 warnings in 104.33s (0:01:44)`** (all 12 prior CI integration failures resolved + spy/async/ledger/non-polluting tests passing).
  - **Affected 222-test unit sweep (pre-commit):** initial `220 passed, 2 failed` (`175.55s`) → fixed empty-ACL `abstained=True` in `large_io_service.py` & `DecompressionBombError -> ValueError` in `safe_image.py` → rerun **`2 passed in 8.78s`**; `test_grounded_device_manager.py` updated direct-update test with explicit `driver_dispatched=True` → **`13 passed in 16.57s`**.
  - `hbllm diagnostics`: **`10/10` Rust crates compiled, `4` memory tiers active, `0` divergences**.
  - `hbllm kernel status`: **`ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `0` divergences**.
  - `benchmarks.iiec.runner validate`: **`valid=true`, `protocol_id=iiec_dev_v2`, digest `90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76`**.
  - `AGENTS.md`: **`22,379` bytes (`< 24,576`)**.
  - `pip-audit` (`Pillow==13.0.0`, unsuppressed): **`CVE-2026-137940`** (`last_affected: 13.0.0`, fix `13.1.0` not yet on PyPI); mitigated in runtime via `safe_image.py` and `0` `ImageMath` usage (`docs/security/pillow-cve-2026-137940-advisory.md`).

### Re-Audit `e479e6b4` P0 Bypass Closure (`6c432235`)

- **Remote CI on `e479e6b4` (`run 50978601052` / job `157380988308`):** Rust PASS, Ruff lint/format PASS (`1,709` files), `pip-audit` FAIL (`Pillow 13.0.0`, `CVE-2026-137940`), Python suites skipped.
- **`6c432235` (`FINAL_CODE_SHA`, 11 files, `+1109/-173`):**
  - Pre-commit: Ruff lint PASS, Ruff format PASS (`11 files already formatted`), full `mypy .` PASS (`Success: no issues found in 1228 source files`), Bandit PASS (`0` warnings).
  - **Full `tests/integration/ -rs`:** **`90 passed, 2 skipped, 2 warnings in 230.59s (0:03:50)`**. Exact skipped tests:
    - `tests/integration/test_postgres_stores_live.py:48`: `Requires live PostgreSQL via HBLLM_DATABASE_URL and psycopg/psycopg2 installed`
    - `tests/integration/test_postgres_stores_live.py:79`: `Requires live PostgreSQL via HBLLM_DATABASE_URL and psycopg/psycopg2 installed`
  - **Affected 223-test unit suite:** **`223 passed, 1 warning in 142.36s (0:02:22)`**.
  - `hbllm diagnostics`: **`10/10` Rust crates compiled, `4` memory tiers active, `0` divergences**.
  - `hbllm kernel status`: **`ONLINE (verified=True)`, `7` verification stages, `4` memory tiers, `0` divergences**.
  - `benchmarks.iiec.runner validate`: **`valid=true`, `protocol_id=iiec_dev_v2`, digest `90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76`**.
  - `AGENTS.md`: **`22,379` bytes (`< 24,576`)**.

### Full Closure & Verification Wave (`f425ebf8`)

- **`f425ebf8880033fbfae11054fa76f981134ec49d`** — `fix(cu): close remaining safe_image, bridge, tombstone, studio snapshot & consolidation recovery gaps` (11 files, `+478/-106`).
- **Pre-commit:** Ruff lint PASS, Ruff format PASS, full `mypy .` PASS (`Success: no issues found in 1228 source files`), Bandit PASS (`0` warnings).
- **Targeted 84-test suite (pre-ratchet fix):** **`84 passed, 1 warning in 56.59s`**; after 1-line `bridge.py` 3-arg `getattr` ratchet fix: **`7 passed, 35 deselected, 1 warning in 53.56s`**.
- **Full `tests/integration/ -rs` on `f425ebf8`:** **`90 passed, 2 skipped, 2 warnings in 65.32s (0:01:05)`**. Exact skips:
  - `tests/integration/test_postgres_stores_live.py:48`: `Requires live PostgreSQL via HBLLM_DATABASE_URL and psycopg/psycopg2 installed`
  - `tests/integration/test_postgres_stores_live.py:79`: `Requires live PostgreSQL via HBLLM_DATABASE_URL and psycopg/psycopg2 installed`
- **Full `tests/unit/ -rs -q` on `f425ebf8`:** **`3,583 passed, 1 failed, 4 skipped, 81 warnings in 737.88s (0:12:17)`**.
  - Sole failure: `tests/unit/architecture/test_cu_e01_e41_acceptance.py::test_e22_coverage_verifier_integrity_and_iiec_confidence_kind` (11 stale blob SHAs awaiting docs refresh for `f425ebf8`).
  - Exact skips:
    - `tests/unit/hcir/test_modular_mimo_solver.py:8`: `Legacy inductive_learner was purged in favor of Cognitive USB driver`
    - `tests/unit/hcir/test_skill_acquisition.py:28`: `Legacy arc_skills were purged in favor of Cognitive USB driver`
    - `tests/unit/architecture/test_cu_e01_e41_acceptance.py:926`: `BLOCKED_ENV (LOCAL_SINGLE_WRITER_ONLY): missing target tools: docker, psql, pg_isready`
    - `tests/unit/plugins/test_plugin_bundle.py:429`: `sentinel-shield plugin not available`
- **Rust CI parity on `f425ebf8`:** `cargo fmt --all -- --check` PASS, `cargo clippy --workspace -- -D warnings` PASS, `cargo test --workspace --no-default-features` **`154 passed, 0 failed`** (10 crates, 20 blocks: 10 unit + 10 doc-test).
- **Wheel build & clean import smoke on `f425ebf8`:** `hbllm-0.1.0-py3-none-any.whl` (`3,138,041` B, `sha256=a667ee73f882756da0331ba65aebd8721800e721bb68c311bb775a9ad9835cf9`), `WHEEL_IMPORT_OK`.
- **Runtime & protocol checks on `f425ebf8`:** `hbllm diagnostics` `10/10` crates / `4` tiers / `0` divergences; `hbllm kernel status` `ONLINE (verified=True)` / `7` stages / `0` divergences; `iiec_dev_v1.json` `valid=true` (`iiec_dev_v2`, digest `90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76`); `AGENTS.md` `22,379` B.
- **Pillow check (`2026-12-23`):** `pip index versions Pillow` still lists `LATEST: 13.0.0` (no `>=13.1.0` fix published on PyPI yet; `CVE-2026-137940` remains `BLOCKED_UPSTREAM` with `pip-audit` unsuppressed).

### Re-Audit `d4fe5dc5` P0 Closure & Split CI Audit (`d77be984`)

- **Remote CI on `d4fe5dc5` (`run 51306498667` / job `158494390615`):** Rust PASS, Ruff PASS (`1,709` files), `pip-audit` FAIL (`Pillow 13.0.0`, `CVE-2026-137940`), Python suites skipped.
- **`d77be984f9d38a231fa6e31d0e0ef05d759b0722`** — `fix(cu): close d4fe5dc5 P0s (revoked scope, staged doc replace, uncertain recovery & split pip-audit job)` (8 files, `+594/-77`).
- **Pre-commit:** Ruff lint PASS, Ruff format PASS (`7 files already formatted`), full `mypy .` PASS (`Success: no issues found in 1228 source files`), Bandit PASS (`0` warnings).
- **Full `tests/integration/ -rs` on `d77be984`:** **`91 passed, 2 skipped, 2 warnings in 216.90s (0:03:36)`**. Exact skips:
  - `tests/integration/test_postgres_stores_live.py:48`: `Requires live PostgreSQL via HBLLM_DATABASE_URL and psycopg/psycopg2 installed`
  - `tests/integration/test_postgres_stores_live.py:79`: `Requires live PostgreSQL via HBLLM_DATABASE_URL and psycopg/psycopg2 installed`
- **Affected unit suite (`test_cu_integrated_runtime_acceptance`, `test_cu_c6_c7_c8_lifecycle`, `test_structural_debt_ratchet`, `test_driver_manager`) on `d77be984`:** **`69 passed, 1 warning in 123.10s (0:02:03)`**.
- **Runtime checks on `d77be984`:** `hbllm diagnostics` `10/10` Rust crates / `4` tiers / `0` divergences; `hbllm kernel status` `ONLINE (verified=True)` / `7` stages / `0` divergences; `AGENTS.md` `22,379` B (`< 24,576`).
- **CI change:** decoupled `pip-audit` into standalone required-red `dependency-audit` job gating `docs-deploy`/`docker` while unblocking `wheel-smoke`/`test`/`integration` (zero CVEs ignored).

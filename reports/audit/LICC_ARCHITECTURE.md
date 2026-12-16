# HBLLM — Language Intelligence & Cognitive Communication (LICC) Architecture

- **Branch & Verification Revision:** `fix/licc-language-intelligence` (code baseline `9d347b6b`, merged `master` `adf38d34`, residual closure verified at `91245b5f`; **not merged into `master`**)
- **Invariants:** 100% LLM-free native runtime (`hbllm/hcir/**`), single canonical `TransactionManager` & signed `KernelTransactionEnvelope` strict-mode compatibility via `commit_authenticated_operations`, strict tenant/principal/session isolation, Meaning != Truth, Meaning != Permission.

---

## 1. Work Package A Contracts (P0 Correctness, Identity & Authority)

### 1.1 Typed Truth State & Epistemic Decision (`core/epistemic_policy.py`)
- **`TruthState(StrEnum)`:** `TRUE`, `FALSE`, `UNKNOWN`, `CONFLICTED` (strictly distinct from `is_known`).
- **`CognitiveEpistemicState` validation (`validate()`):** rejects non-finite (`NaN`, `±Inf`), out-of-`[0.0, 1.0]`, and `bool` metrics; rejects negative `support_count` / `contradiction_count`; enforces coherence between `truth_state` and `is_known`. `resolved_truth_state()` computes polarity safely even after incremental attribute updates.
- **`EpistemicRealizationDecision` & `EpistemicRealizationPolicy.decide(state, is_verification)`:** mandatory gate executed at entry of **both** `EnglishRealizer.realize` and `UniversalLanguageRealizer.realize` before any predicate-specific branch (`CONTRADICTED` -> `INSUFFICIENT_EVIDENCE` (including `support_count == 0` unless contradicted) -> calibrated `TRUE`/`FALSE`/`UNCERTAIN`). Eliminates all identity/cause/requires/definition/verbatim bypasses and the `or epistemic_state.is_known` polarity flip.

### 1.2 Open-World 4-Valued Evidence Gateway (`core/gateway.py`)
- Physical property, spatial, taxonomic (`is_a`), causal (`causes`/`enables`), dependency (`requires`), `has_property`, and SVO verifications share 4-valued evidence aggregation via `_resolve_four_valued_verification` and `_verify_conceptual_relation`:
  - Positive evidence only -> `TruthState.TRUE`
  - Explicit negative / refuting / incompatible observed value only -> `TruthState.FALSE`
  - Both supporting and refuting evidence (including competing speakers preserved by `_has_foreign_positive_evidence`) -> `TruthState.CONFLICTED`
  - Total absence of evidence -> `TruthState.UNKNOWN` (open-world abstention; never fabricates high-confidence negatives from absence).
- Cross-tier assertion commits execute persistent tier (`_persistent_commit`) BEFORE working tier (`_commit_working_tier` via `commit_language_operations`), leaving zero working-tier leaks on persistent rejection.

### 1.3 `TurnContext` & Single-Authority Commits (`core/turn_context.py`, `core/reference.py`, `core/dialogue_state.py`, `command_dispatcher.py`, `api.py`, `mcp_server.py`)
- **`TurnContext`** carries `(tenant_id, speaker_id, session_id, language, principal, authority_registry)` with `effective_principal_id()`, `validate_principal_tenant()`, and 4-tuple `scope_key() -> (tenant_id, speaker_id, session_id, principal_id)` across `CognitiveSystemRegistry`, `DialogueService`, `MultilingualLanguageRuntime`, `GroundingResolver`, `HCIRGateway`, `ReferenceResolver`, `DialogueStateManager`, `CommandDispatcher`, `ExpositoryProseProcessor`, `_try_pure_hcir_chat_result` (`api.py`), and `_tool_hbllm_chat` (`mcp_server.py`).
- **`ReferenceResolver`** partitions history and turn counters by `(tenant_id, speaker_id, session_id, principal_id)` and exposes `snapshot_scope()` / `restore_scope()` for side-effect-free preflight analysis.
- **`commit_language_operations()`** validates principal tenant alignment and routes language writes (`HCIRGateway`, `DialogueStateManager`, `CommandDispatcher._commit_receipt`) through `commit_authenticated_operations()` whenever `TransactionManager` enables `_require_context` / `_require_envelope` (or an authenticated principal + `CommitAuthorityRegistry` is present), and `_check_commit(..., strict=...)` fails closed on strict policy rejections across both working and persistent tiers.

### 1.4 Pure Grounding & Preflight Turn Lifecycle (`core/grounding.py`, `core/pragmatic_dialogue.py`, `runtime.py`, `dialogue_service.py`)
- **`GroundingResolver.ground_frame(frame, turn_context=..., commit_staged=False)`** performs zero graph writes and zero discourse mutations, staging proposed nodes and mentions onto `grounded.staged_entity_nodes` and `grounded.pending_mentions`.
- **`PragmaticDialogueEngine.match_and_plan_turn()` & `commit_planned_turn()`:** pure social/pragmatic turn planning separated from durable `EpisodeNode` persistence (`handle_turn(..., commit=False)`).
- **`analyze_turn()` -> `authorize_plan()` -> `execute_plan()` + `DialogueService._preflight_segments()`:** detects quoted/conditional instructions (`_conditional_or_quoted_command` -> `_non_executing_refusal` with `turn_status="aborted"`), runs pure full-turn preflight over multi-clause turns (tracking intra-turn staged assertion concepts against scoped snapshots without live execution, prose ingestion, or episode writes), and aborts before any side effect on unresolved command anaphors or unauthorized clauses (`overall_success` requires `all(t.is_success for t in sub_turns)`).

### 1.5 Validated Commands & Safe Capability Bridge (`core/bridge.py`, `core/gateway.py`)
- **`LanguageCapabilityBridge.compile_intent()` & `execute_language_command()`** produce typed `CapabilityDispatchIntent` (`is_executable`, `is_read_only`, `rejection_reason`) and `BridgeExecutionResult`:
  - Rejects `FrameType.ERROR`, `ASSERTION`, `SOCIAL`, failed `GroundedSemanticFrame`, unmapped/invented verbs (`"unmapped_action"`), negated polarity, and reported/quoted/conditional evidentiality fail-closed with zero resolver calls.
  - Routes `FrameType.QUERY` and read-only diagnostic verbs to `environment_query` (`is_read_only=True`) before perimeter/actuator matching.
  - Preserves exact token-set perimeter/actuator matching (`_PERIMETER_VERBS`, `_ACTUATOR_VERBS`) and protects reserved parameters (`action`, `target`, `grounded_entity_ids`, `intent`, `polarity`) against caller `context` overwrites.
- **`HCIRGateway.process_command()`** validates frame type/polarity/ambiguity and commits typed `GoalNode` properties (`action`, `target`, `destination`, `polarity`, `evidentiality`, `principal_id`, `tenant_id`, `grounded_entities`).

### 1.6 Untrusted-Default Ingestion, Store Reconciliation, Tombstoned Forget & Independent Semantic Evaluation (`reading_curriculum.py`, `ontology_bootstrap.py`, `discourse.py`, `memory_capabilities.py`, `hcir_memory_backend.py`, `semantic_eval.py`, `language_heldout_eval.py`)
- **`ExpositoryProseProcessor.ingest_prose()`** defaults omitted or unrecognized `origin` to `IngestionOrigin.DIALOGUE_PROSE`, regardless of `source_label`. `IngestionWritePolicy.for_origin()` restricts `USER_ASSERTION`, `DIALOGUE_PROSE`, and `EXTERNAL_WEB` (`allow_system_grant_fallback=False`, `allow_ontology_store_write=False`, `allow_active_skills=False`). Topics register only when `nodes_committed > 0`.
- **Graph-first reconciliation (`StoreReconciliationCounts` & `repair_pending_store_records()`):** records `store_failed`, `store_error`, and `pending_repair_records` on post-graph `ontology_store` failures for idempotent replay.
- **`MemoryCapabilityExecutor._exec_memory_forget()` & `HCIRMemoryBackend.search_across_memory_types()`:** restrict forget to user-owned `{BeliefNode, EpisodeNode, EvidenceNode}`, enforce `owner_principal_id` checks, preserve shared `ConceptNode`/`SkillNode` entries, write `NodeLifecycle.FORGOTTEN` tombstones instead of deleting nodes, filter forgotten/archived nodes out of recall/search, and return explicit `ok` / `status` (`"forgotten"`, `"forbidden"`, `"not_found"`, `"commit_failed"`).
- **`SemanticRubricEvaluator` (`semantic_eval.py`) & `run_language_heldout_eval()` (`language_heldout_eval.py`):** add script fidelity (`en`/`si`/`ta`), taxonomic claim entailment/contradiction verification, uncalibrated unknown-confidence rejection, and post-action `verify_state_assertions` (tombstones, active entities, zero-write refusal guarantees) across [language_heldout.yaml](../../benchmarks/suites/language_heldout.yaml), [language_multilingual_heldout.yaml](../../benchmarks/suites/language_multilingual_heldout.yaml), and disjoint [language_licc_dev_v1.yaml](../../benchmarks/suites/language_licc_dev_v1.yaml).

---

## 2. Staged Roadmap Beyond Work Package A (Future Packages B–F)

- **Work Package B (`LICC-011`–`LICC-017`):** Versioned compositional `MeaningIR`, full token-span parser with bounded ambiguity and partial parse reporting, typed referent ranking, revision-keyed vocabulary/profile invalidation.
- **Work Package C (`LICC-018`–`LICC-023`):** Persistent versioned discourse/task lifecycle, stable sense IDs & revision on correction (`grounded_lexicon.py`), independent-evidence scoring (`LICC-020` / `HB-073`), construction generalization & lifecycle gates.
- **Work Package D (`LICC-023`–`LICC-025`):** Typed `ResponsePlan`, content planning, multi-paragraph grammatical realization + verifier, support-calibrated hybrid retrieval.
- **Work Package E (`LICC-015`–`LICC-017`, `LICC-026`–`LICC-027`, `LICC-031`):** Document-structure MeaningIR extraction, sense-level bilingual ontology IDs, native Sinhala/Tamil grammar & corpus security bounds.
- **Work Package F (`LICC-030`–`LICC-032`):** Execution/memory budgets across Rust & Python (`concept_extract`), differential parity, 500/2,000-case independent benchmark & blind human rubric.

# HBLLM — Language Intelligence & Cognitive Communication (LICC) Architecture

- **Baseline Revision:** `9d347b6b22402e35ae8c19f4bd97f9a76a767b1e` (branch `fix/licc-language-intelligence`)
- **Invariants:** 100% LLM-free native runtime (`hbllm/hcir/**`), single canonical `TransactionManager` & signed `KernelTransactionEnvelope` strict-mode compatibility, strict tenant/session isolation, Meaning != Truth, Meaning != Permission.

---

## 1. Work Package A Contracts (P0 Correctness, Identity & Authority)

### 1.1 Typed Truth State & Epistemic Decision (`core/epistemic_policy.py`)
- **`TruthState(StrEnum)`:** `TRUE`, `FALSE`, `UNKNOWN`, `CONFLICTED` (strictly distinct from `is_known`).
- **`CognitiveEpistemicState` validation (`validate()`):** rejects non-finite (`NaN`, `±Inf`), out-of-`[0.0, 1.0]`, and `bool` metrics; rejects negative `support_count` / `contradiction_count`; enforces coherence between `truth_state` and `is_known`. `resolved_truth_state()` computes polarity safely even after incremental attribute updates.
- **`EpistemicRealizationDecision` & `policy.decide(state, is_verification)`:** mandatory gate executed at entry of **both** `EnglishRealizer.realize` and `UniversalLanguageRealizer.realize` before any predicate-specific branch (`CONTRADICTED` -> `INSUFFICIENT_EVIDENCE` (including `support_count == 0` unless contradicted) -> calibrated `TRUE`/`FALSE`/`UNCERTAIN`). Eliminates all identity/cause/requires/definition/verbatim bypasses and the `or epistemic_state.is_known` polarity flip.

### 1.2 Open-World 4-Valued Evidence Gateway (`core/gateway.py`)
- Physical property, spatial, taxonomic (`is_a`), causal (`causes`/`enables`), dependency (`requires`), `has_property`, and SVO verifications share 4-valued evidence aggregation:
  - Positive evidence only -> `TruthState.TRUE`
  - Explicit negative / refuting / incompatible observed value only -> `TruthState.FALSE`
  - Both supporting and refuting evidence -> `TruthState.CONFLICTED` (`CONTRADICTED`)
  - Total absence of evidence -> `TruthState.UNKNOWN` (open-world abstention; never fabricates high-confidence negatives from absence).

### 1.3 `LanguageTurnContext` & Single-Authority Commits (`core/turn_context.py`, `core/reference.py`, `core/dialogue_state.py`)
- **`LanguageTurnContext`** propagates `(tenant_id, speaker_id, session_id, principal_id, principal, language, input_origin, epistemic_modality, commit_context, authority_registry, strict_commits)` across `CognitiveSystemRegistry`, `CognitiveSystem`, `DialogueService`, `MultilingualLanguageRuntime`, `GroundingResolver`, `HCIRGateway`, `ReferenceResolver`, `DialogueStateManager`, and `ExpositoryProseProcessor`.
- **`ReferenceResolver`** partitions history and turn counters by `(tenant_id, speaker_id, session_id)` under an `RLock` with bounded LRU eviction and snapshot/post-commit mention application.
- **`commit_language_operations()`** routes through `commit_authenticated_operations()` whenever `workspace.transaction_manager` requires signed envelopes (preserving `KernelServices.create_strict` and quarantine) and inspects `tx.is_committed` fail-closed on persistent/strict commits.

### 1.4 Pure Grounding & Atomic Assertion Staging (`core/grounding.py`, `core/gateway.py`)
- **`GroundingResolver.ground_frame_pure(frame, turn_context)`** performs zero graph writes and zero discourse mutations, returning `GroundingResult` (`proposed_entities`, `proposed_operations`, `proposed_mentions`, `resolved_frame`). Any later role failure (`AMBIGUOUS_REFERENCE` / `GROUNDING_FAILED`) discards all proposals.
- **`HCIRGateway.stage_assertion()` & `commit_assertion_plan()`** separate subject vs. object properties, gate property updates and positive spatial edges on `polarity is True`, compute calibrated `EvidenceNode` confidence, and commit working-tier + persistent-tier batches atomically after persistent verification.

### 1.5 Separated Turn Lifecycle & Safe Capability Bridge (`runtime.py`, `dialogue_service.py`, `core/bridge.py`)
- **`analyze_turn()` -> `authorize_plan()` -> `execute_plan()`:** no live graph mutation or premature `GoalNode` commits before full-turn interpretation and governance authorization; unresolved command anaphors fail closed (`GROUNDING_FAILED`); `ingest_prose` cannot mask failed assertions into `is_success=True`.
- **`LanguageCapabilityBridge`** rejects negated, ungrounded, error, or assertion frames; resolves capabilities via exact normalized token sets (never substring collisions like `"arm" in "fire_alarm"`); and makes compiled intent fields (`action`, `target`, `grounded_entity_ids`, `intent`) immutable against caller `context` overwrites.

### 1.6 Ingestion Policy, Multi-Store Reconciliation & Structured Held-Out Evaluation (`reading_curriculum.py`, `ontology_bootstrap.py`, `language_heldout_eval.py`, `memory_capabilities.py`)
- **`IngestionOrigin` + `IngestionWritePolicy`** enforce ADR 009 modality gating: untrusted/dialogue prose cannot escalate `system_grant`, write to `LexicalOntologyStore`, or commit `ACTIVE` executable `SkillNode`s.
- **Graph-first, Store-second reconciliation (`StoreReconciliationCounts`):** records exact `proposed`, `validated`, `committed`, `failed`, `skipped` counts across both `ReadingCurriculum` and `OntologyBootstrapper`, writing `ontology_store` only after graph batch commits succeed.
- **`_exec_memory_forget`** transitions matching memory nodes to `NodeLifecycle.FORGOTTEN` transactionally so subsequent recall excludes forgotten items.
- **`run_language_heldout_eval` / `_evaluate_case_response`** isolates cases by default (grouping multi-turn cases via explicit `session_group`), passes `language`, seeds via `commit_operations`, calls `system.close()`, and enforces negation/polarity, ordered terms, required substrings, script/language, structural contradiction, and post-action `verify_state` checks.

---

## 2. Staged Roadmap Beyond Work Package A (Future Packages B–F)

- **Work Package B (`LICC-011`–`LICC-017`):** Versioned compositional `MeaningIR`, full token-span parser with bounded ambiguity and partial parse reporting, typed referent ranking, revision-keyed vocabulary/profile invalidation.
- **Work Package C (`LICC-018`–`LICC-023`):** Persistent versioned discourse/task lifecycle, stable sense IDs & revision on correction (`grounded_lexicon.py`), independent-evidence scoring (`LICC-020` / `HB-073`), construction generalization & lifecycle gates.
- **Work Package D (`LICC-023`–`LICC-025`):** Typed `ResponsePlan`, content planning, multi-paragraph grammatical realization + verifier, support-calibrated hybrid retrieval.
- **Work Package E (`LICC-015`–`LICC-017`, `LICC-026`–`LICC-027`, `LICC-031`):** Document-structure MeaningIR extraction, sense-level bilingual ontology IDs, native Sinhala/Tamil grammar & corpus security bounds.
- **Work Package F (`LICC-030`–`LICC-032`):** Execution/memory budgets across Rust & Python (`concept_extract`), differential parity, 500/2,000-case independent benchmark & blind human rubric.


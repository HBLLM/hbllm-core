# ADR 0020: Versioned Dialogue State, Durable Lexical Revision & Verified Pragmatic Learning

- **Status:** Accepted (Work Package C — LICC)
- **Date:** 2026-12-16
- **Deciders:** HBLLM Language Intelligence & Cognitive Architecture Team
- **Related:** ADR 0005, ADR 0009, ADR 0010, ADR 0019; Audit Items `LICC-018`–`LICC-023`, `HB-073`

## Context

Work Packages A and B established compositional `MeaningIR` parsing, execution-trust preflight guards, and persistent compensation. However, long-horizon multi-turn dialogue, lexical learning, and pragmatic realization (`LICC-018`–`LICC-023`) still exhibit structural gaps:

1. **Bounded Flat Dialogue History (`LICC-018`):** `DialogueStateManager` stores only short capped lists (`_MAX_TOPICS=8`, `_MAX_ACTS=8`, `_MAX_CONSTRUCTIONS=6`, `_MAX_SLOTS=16`), ranks speaker episodes by bare token-substring overlap + turn index, omits explicit task/constraint/preference/clarification/correction/retraction lifecycles, skips turn recording on non-social turns (`ASSERTION`, `QUERY`, `COMMAND`, errors), conflates response delivery with durable memory commit status, and lacks compare-and-swap (CAS) / lock serialization under concurrent updates.
2. **In-Memory Lexical Senses Without Revision (`LICC-019`):** `GroundedLexicon` holds committed senses in transient dictionaries without durable persistence to `CognitiveGraph` / `TieredWorkspace`, generates fresh random IDs on commit, ignores `correct_mistake()` on already-committed senses in both `ground_token()` and `realize_target()`, and omits lifecycle status checks during realization.
3. **Unscoped & Overcounted Learning Evidence (`LICC-020`, preserving `HB-073`):** `LexicalEvidence` allocates fresh UUIDs per observation/entity without binding to `(tenant_id, speaker/source, scene_or_doc_id, target_sense, evidence_type, canonical_payload)`, allowing replayed or correlated scenes to inflate confidence linearly. `apply_evidence_to_candidate()` must also verify target alignment (`target_id` / `target_value`), reject nonfinite weights, distinguish independent sources from correlated repeats (effective sample size), and scope `ContrastiveLearner` relations by language.
4. **Compositional Grammar Quarantine (`LICC-021`):** `ground_compositional_phrase()` retains only a single overwritten `head`/`action`/`relation` slot and learned constructions lack typed `MeaningIR` role bindings, syntactic constraints, quarantine staging, compositional evaluation before promotion, separate comprehension/generation calibration, and non-interference guarantees.
5. **Pragmatic & Generation Trust/Lifecycle Gates (`LICC-022`, `LICC-023`):** `PragmaticDialogueEngine` and `LearnedDiscourseRealizer` lack explicit `NodeLifecycle.ACTIVE`/`VALIDATED` filtering, second-best ambiguity margins, template/tool-permission separation, semantic reversal/negation preservation guards, and idempotent verification-bound feedback.

## Decision

### 1. Versioned Dialogue & Task Lifecycle (`LICC-018`)

- Upgrade `DialogueContextSnapshot` in `hbllm/hcir/language/core/dialogue_state.py` to track monotonically versioned state (`context_version: int`), immutable `DialogueTurnEvent` records, `active_constraints`, `user_preferences` (explicit override/conflict resolution), `pending_clarifications`, `discourse_relations`, `task_state` / `commitments`, and explicit `corrections` / `retractions`.
- Separate ephemeral session state (`session_only` vs `persist_long_term=False` opt-in long-term memory promotion) with strict `(tenant_id, principal_id, speaker_id, session_id)` isolation and ACL enforcement.
- Record every unified turn outcome (`completed`, `failed`, `partial`, `aborted`) and surface honest `memory_commit_status` (`committed` | `deferred` | `failed` | `skipped`) independent of `response_text` success.
- Protect read-modify-write transitions with monotonic `expected_version` compare-and-swap (CAS) plus per-context serialization lock (`DialogueVersionConflictError` or serialized retry when explicit).
- Replace keyword-only episode recall with structured semantic + provenance + ACL relevance scoring over topics, entity IDs, predicates, task commitments, and explicit retractions.

### 2. Durable Scoped Lexical Revision & Independent Evidence (`LICC-019`, `LICC-020`, `HB-073`)

- Key committed `LexicalSense` entries deterministically by canonical scoped sense key `(tenant_id, language, token_norm, target_type, target_id)` and persist/hydrate them atomically as `ConceptNode` records tagged `"grounded_lexical_sense"` in `CognitiveGraph` / `TieredWorkspace` (`commit_operations` when writable workspace/grant is present, preserving deterministic restart across fresh `GroundedLexicon` / `LexiconAcquisitionLoop` initialization).
- Enforce explicit lifecycle transitions (`HYPOTHESIS` -> `TENTATIVE` -> `GROUNDED` -> `DEPRECATED` / `CONTRADICTED` / `REJECTED`) retaining immutable version history (`revision`, `supersedes_sense_id`) while invalidating reverse lookup caches on every commit or correction.
- Make `LexiconAcquisitionLoop.correct_mistake()` atomically update both candidate hypotheses and any matching active `LexicalSense` (downgrading comprehension/generation confidence and status to `DEPRECATED`/`CONTRADICTED`, preserving unrelated polysemous senses, and promoting or inviting clarification for alternatives).
- Derive deterministic stable content-addressed evidence IDs bound to `(tenant_id, speaker_id, scene_id, target_key, evidence_type, canonical_payload)` when callers omit an explicit ID, and compute effective independent source weight (`1 / sqrt(n_same_source)` or diminishing correlated gain per `(speaker_id, scene_signature)`) so repeated scenes/copies saturate instead of mimicking independent confirmation.
- Preserve all `HB-073` guarantees: atomic cross-token correction validation, target-specific candidate updates, prototype equality checks, nonfinite weight rejection, and `language`-scoped contrast relations.

### 3. Quarantined Compositional Constructions & Pragmatic/Generation Gates (`LICC-021`, `LICC-022`, `LICC-023`)

- Support structured typed compositional phrase parsing (`CompositionalPhrasePlan` + `MeaningIR` role bindings, multi-clause/NP-VP-PP preservation rather than single-slot overwrite) and quarantined `ConstructionHypothesis` staging with compositional held-out split verification before promotion to active `ConstructionNode`s.
- Filter conversational and synthesis `ConstructionNode`s / `SkillNode`s strictly on `(tenant_id, language, NodeLifecycle in {ACTIVE, VALIDATED})`, non-quarantined/non-revoked status, and minimum second-best margin thresholds (`ambiguity_margin`).
- Prevent broad wildcard templates (`{slot_0}`, untrusted templates) from shadowing executable commands or well-formed semantic queries, forbid template promotion into tool/capability execution permissions, prevent silent negation/role-reversal in `LearnedDiscourseRealizer.realize_relation()`, and support idempotent event-bound `record_feedback(..., event_id=..., outcome_verified=...)` while preserving backward-compatible test signatures.

## Consequences

- **Positive:** Multi-turn conversations maintain durable structured task/constraint/clarification state across all turn types without losing factual history or conflating response generation with memory commits; lexical corrections immediately update both comprehension and generation and survive restarts; poisoned or replayed scenes cannot falsely ground unverified meanings or hijack commands/realizations.
- **Compatibility:** Existing APIs (`DialogueStateManager`, `GroundedLexicon`, `LexiconAcquisitionLoop`, `PragmaticDialogueEngine`, `LearnedDiscourseRealizer`) preserve positional and keyword signatures used in existing tests while adding explicit opt-in metadata, versioned snapshots, and strict validation.

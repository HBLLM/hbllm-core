# ADR 010: Human-in-the-Loop Interventions & Closed-Loop Feedback

- **Status:** Implemented (`H0`–`H3`)
- **Date:** 2026-12-05
- **Deciders:** HBLLM Architecture Team
- **Supersedes / Extends:** Extends [ADR 005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md) and [ADR 009](0009-epistemic-usage-normative-governance-and-principal-authority.md)

---

## 1. Context & Problem Statement

ADR 009 introduced `AuthorityDecision.CONFIRM_WITH_HIGHER_ROLE` and `DelegationGrant`, while `safety_corrigibility.py` introduced `ValueUncertaintyArbiter` and `ActionDeferralRequest`. Meanwhile, `/v1/feedback` and `ConfirmationGate` operated as disconnected endpoints:

1. **Non-Resumable Governance Escalations:** `CommandDispatcher` returned a terminal failure on `CONFIRM_WITH_HIGHER_ROLE` rather than creating a persisted, resumable intervention ticket backed by `TieredWorkspace` and `KernelEventBus`.
2. **Ephemeral Confirmations:** `ConfirmationGate` relied on an in-memory `asyncio.Event` map lost across process restarts and disconnected from `PrincipalContext`.
3. **Open-Loop Feedback:** `/v1/feedback` and MCP `hbllm_feedback` stored passive `EvidenceNode`s (or published unconsumed `system.feedback` messages) without updating `SkillNode` Beta posteriors, `LearnedRuleNode` confidence, `ValueNode` / `ConstraintNode` preferences, or `LibraryLearner` consolidation priorities.

---

## 2. Decision — Transactional HITL Interventions + Pure-HCIR `FeedbackAssimilator`

### 2.1 Unified Transactional `InterventionService` (`hbllm/hcir/kernel/interventions.py`)
All human-in-the-loop pauses converge on one domain-agnostic kernel service:
- **Intervention Kinds:** `AUTHORITY_ESCALATION`, `SAFETY_DEFERRAL`, `GROUNDING_CLARIFICATION`, `TAINT_PROMOTION`, and `CONFIRMATION`.
- **State Ownership:** Every intervention and minted `DelegationGrant` is persisted as an `EventNode` through `commit_operations(...)` + `ConstitutionalVerifier`, scoped by `tenant_id`.
- **Event-Driven Suspend & Resume:** Creation publishes `hitl.intervention.requested`; resolution publishes `hitl.intervention.resolved` and `hitl.intervention.resolved.<id>` so `Opcode.WAIT`, `wait_for_resolution`, `NotificationGateway`, and `/v1/interventions/stream` wake without polling.
- **ADR 009 Authority & Monotonicity:** Resolutions require an authenticated `PrincipalContext` meeting `required_trust_tier`. Tier-0 (`UNIVERSAL_SAFETY`) and Tier-1 (`JURISDICTION_LAW`) hard constraints remain non-overridable even by `ADMIN`. Approved interventions can optionally mint a scoped, non-redelegable, TTL-bounded `DelegationGrant`.
- **Immutable Audit:** Every resolution commits an audit `EvidenceNode`.

### 2.2 Closed-Loop `FeedbackAssimilator` (`hbllm/hcir/feedback.py`)
Feedback updates the symbolic mind in `TieredWorkspace` deterministically with zero external LLM calls:
- **Signal Types:** `reward`, `correction`, `preference`, and `clarification`.
- **Posterior & Rule Updates:** `SkillNode` updates `alpha_success` / `beta_failure` / `success_rate` (archiving repeatedly failing skills with `"feedback_demoted"`); `LearnedRuleNode` updates `alpha_success` / `beta_failure` / `confidence`.
- **Corrections → Homoiconic Skills:** Verified `CORRECTION` feedback referencing an allowlisted capability compiles a surface-sanitized ISA v2 `InstructionStream` (`UNIFY → EXECUTE → RETURN`) into a `SkillNode` (`PROCEDURAL_SKILL` provenance) and records a positively-weighted trace in `LibraryLearner`.
- **Preferences & Clarifications:** Tier-3 soft `ValueNode` updates, `ADMIN`-gated Tier-2 `ConstraintNode` policies (subject to `ConstitutionalVerifier` monotonicity), and `ConceptNode` groundings.
- **Feedback Poisoning Firewall:** `UNTRUSTED` feedback is recorded strictly as non-executable `ReliabilitySource.REPORTED` telemetry; `GUEST` feedback is restricted to soft Tier-3 preferences.
- **HITL Coupling & Wake–Sleep Weighting:** `FeedbackAssimilator` subscribes to `hitl.intervention.resolved` (so human `DENY` / `APPROVE` decisions calibrate future behavior), and `LibraryLearner.consolidate()` skips traces with `human_reward < 0` while boosting positively-rated traces (`human_reward >= 0.5`).

### 2.3 Layered Pure-HCIR Personalization (`hbllm/hcir/personalization.py`)
Personalization layers directly onto Tier-3 `ValueNode`s, ADR 006 `AdaptiveMembershipNode`s, and `SecurityLevel.USER` `SkillNode`s without duplicating profile databases:
- **Deterministic Precedence Ladder:** `Device Override (SecurityLevel.DEVICE) > User Scope (SecurityLevel.USER) > Tenant Default (SecurityLevel.TENANT) > Core Defaults`, always bounded below ADR 009 Tiers `0–2`.
- **ADR 009 Privacy & Write Firewall:** Every read runs through `NormativeEvaluator.evaluate_read_access` so personal `USER`/`DEVICE` nodes never leak across principals or to `UNTRUSTED`; only `ADMIN`+ may set `TENANT` defaults.
- **Implicit Adaptation:** HITL `MODIFY` resolutions update personal `AdaptiveMembershipNode` centers/widths via EWMA; `DENY`/`APPROVE` gently calibrate `confirmation_caution`; `DialogueService` and `DiscourseComposer` adapt realization to the principal's `verbosity` while preserving provenance citations.
- **Transparent APIs:** `/v1/personalization/profile` (`GET`, `PATCH`, `DELETE`) plus Studio `/api/persona/profile` Pure-HCIR resolution.

---

## 3. Rollout (`H0`–`H3`)

| Phase | Scope | Key Modules |
| :--- | :--- | :--- |
| **`H0`** | Kernel event types & transactional `InterventionService` + `DelegationGrant` persistence | `hbllm/hcir/kernel/event_bus.py`, `hbllm/hcir/kernel/interventions.py` |
| **`H1`** | Wire `KernelServices`, `CommandDispatcher`, `DialogueService`, `ConfirmationGate`, `NotificationGateway` | `hbllm/hcir/kernel/services.py`, `command_dispatcher.py`, `dialogue_service.py`, `confirmation.py`, `notifications.py` |
| **`H2`** | Serving routes (`/v1/interventions/*`, upgraded `/v1/feedback`) & MCP `hbllm_feedback` | `hbllm/serving/routes/interventions.py`, `routes/memory.py`, `schemas.py`, `api.py`, `mcp_server.py` |
| **`H3`** | `FeedbackAssimilator`, `LibraryLearner` reward weighting, `bootstrap.py` wiring | `hbllm/hcir/feedback.py`, `hbllm/hcir/skills/library_learner.py`, `hbllm/runtime/bootstrap.py` |

---

## 4. Verification Criteria

- Zero LLM imports and zero raw graph mutations in `hbllm/hcir/**`.
- Zero broad silent `except Exception: pass` handlers in `hbllm/hcir/**`.
- Full architectural invariant suite (`tests/unit/architecture/`), strict mypy on `hbllm.hcir.kernel.*` & `hbllm.runtime.bootstrap`, HITL + feedback + API unit tests, and `mkdocs build --strict`.


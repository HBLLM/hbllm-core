# HBLLM — Cognitive Unification Architecture Refinement (`CU_ARCHITECTURE`)

- **Date:** 2026-12-21
- **Branch:** `feat/cognitive-contract-unification`
- **Baseline SHA (`master`):** `a9839785c730a691b459a08a57d1381c1b402f26` (PR #111 — AGKI merge)
- **Prior Handoff Pinned SHA:** `a72d02960c481013dafec6ec814de2e92c5a039b` (PR #110 — IIEC merge)
- **Delta Between Pinned SHA and Baseline:** 25 files changed (PR #111 AGKI merge)
- **Policy:** CRASP Active (ADR 011) — **Refinement & convergence of existing contracts only.** Zero new cognitive engines, memory databases, schedulers, policy engines, or ontology tables.

---

## 1. Architectural Constraint & Non-Negotiables

Under **ADR 005–011** and `AGENTS.md`:
- **Code = CPU/ALU & Constitutional Kernel; Graph = Symbolic Mind.**
- **Zero external LLM dependency** in `hbllm/hcir/**` and `hbllm/serving/**`.
- **Single write authority:** all state mutations flow through `TransactionManager` / signed `KernelTransactionEnvelope` + `ConstitutionalVerifier` (7 active stages verified on baseline `a9839785`).
- **Frozen read views:** pure, speculative, read-only, and proposal paths receive immutable `FrozenGraphView` / scoped ephemeral overlays and must never hold mutable live workspace or store handles.
- **Rust-first ALUs:** keep the 10-crate Rust substrate parity-aligned; no new Python-only hot paths where Rust ALUs apply.
- **Multi-tenant & principal isolation:** every graph tier, session ledger, cache, event subscription, notification audience, task queue, and capability call is scoped by authenticated `(tenant_id, principal_id)`.
- **Local single-writer qualification:** `LOCAL_SINGLE_WRITER_ONLY` remains enforced until live PostgreSQL multi-process CAS is executed in a target environment (`psql` unavailable locally).

---

## 2. Unified Logical Turn Lifecycle (Extend Existing Owners)

```text
Ingress (REST / SSE / WS / OpenAI / CLI / SDK / MCP / Studio / Voice / Device)
  │
  ▼
[1. Admission & Auth] (C1)
  - Authenticated tenant_id + PrincipalContext + explicit grant/ACL
  - Authorized session key (tenant_id, principal_id, session_id) + idempotency key
  - Parent TurnContext / deadline_mono / cancel_event / budget envelope
  │
  ▼
[2. Evidence & Modality Admission] (C2, C5, C6)
  - Text, ObservationEnvelope, document spans, tool receipts, IIEC broker data
  - Canonical SHA-256 content digest, clock domain/interval, units, provenance, ACL
  - Read-only / ephemeral requests use immutable overlay (zero durable mutation)
  │
  ▼
[3. Semantic Grounding & Goal Resolution] (C5)
  - Existing LICC MeaningIR, dialogue state, reference resolution
  - Attributed propositions vs queries vs action proposals vs clarification
  │
  ▼
[4. Executive & Unified Reasoning Runtime] (C2, C3, C4)
  - Existing ExecutiveController / ExecutiveRuntime / UnifiedReasoningRuntime
  - Immutable FrozenGraphView + scoped ephemeral overlay
  - Specialized faculties invoked via versioned typed CapabilityDescriptors:
      • Math & Symbolic ALU (exact/rational/interval/units/proof vs discovery)
      • Reasoning Operators (deduction, induction, abduction, analogy, causal)
      • World Kernel & TransitionKB (observed vs predicted vs simulated)
      • Planning (CounterfactualPlanner, HierarchicalGoalDecomposer, DAG validation)
      • Perception / Grounding (vision, audio/ASR/TTS, sensory, cross-modal alignment)
  │
  ▼
[5. Verification, Governance & Effect Boundary] (C1, C2, C4, C7)
  - Separate axes: execution status ≠ epistemic truth ≠ effect lifecycle
  - READ_ONLY / SIMULATION / PROPOSAL: zero durable mutations or external effects
  - LIVE: signed single-use KernelTransactionEnvelope, CAS preconditions,
          ConstitutionalVerifier, CorrigibilityMonitor, receipt-backed outcomes
  - LEARNING (explicit TRAINING/ADAPTIVE only): verified outcome → LibraryLearner
  │
  ▼
[6. Verified ResponsePlan & Transport Mapping] (C5, C6, C8)
  - ResponsePlan preserves typed conclusion IDs, proof IDs, units, polarity,
    modality (hypothesis vs fact vs recommendation), and pending_intervention
  - Terminal typed states never trigger lossy fallback or second execution
  - Identical semantics across REST, SSE, WS, OpenAI, CLI, SDK, MCP, Studio
```

---

## 3. Existing Contracts Extended (No Parallel Authorities)

| Existing Owner | Location | Refinement Scope (C1–C8) |
|---|---|---|
| `PrincipalContext` / Auth | `hbllm/serving/auth.py`, `hbllm/hcir/kernel/normative.py` | Propagate canonical verified principal across REST, SSE, WS, OpenAI, Studio, scheduler, proactive, and capability calls (C1). |
| `CognitiveSystemRegistry` | `hbllm/serving/cognitive_registry.py` | Principal-aware session keying, mandatory principal/mode/budget in `execute_capability`, prospective read-only enforcement (C1, C2). |
| `CapabilityCall` / `Result` / `Manifest` | `hbllm/hcir/kernel/cognitive_abi.py` | Remove optimistic defaults (`default_ctx`, `SUCCESS`, `rcpt_abi_0`); explicit status enum, effect class, receipt, version, budget, snapshot digest (C2). |
| `CapabilityResolver` / `_SpeculativeCapabilityResolver` | `hbllm/hcir/kernel/capability_resolver.py`, `hbllm/hcir/reasoning/unified_runtime.py`, `hbllm/hcir/replay_debugger.py` | Replace `math.*` prefix allowlist with kernel-owned pure effect descriptor registry aligned with `replay_debugger.py` (C2, C3). |
| `TypedConclusion` / `EvidenceRecord` | `hbllm/hcir/reasoning/operators/base.py`, `hbllm/hcir/grounding/contracts/evidence.py`, `hbllm/hcir/language/core/ephemeral_evidence.py` | Separate truth state, confidence kind, calibration provenance, units, clock basis, and source digest (C2, C3). |
| `ValueUncertaintyArbiter` / `CorrigibilityMonitor` | `hbllm/hcir/kernel/safety_corrigibility.py` | Finite-range validation (reject NaN/inf/negative/unknown hazard), non-personalizable safety floor, real stop/fence semantics (C1, C2). |
| `PersonalizationService` | `hbllm/hcir/personalization.py` | Collision-free canonical IDs (vs lossy `_slug`), reserved-property protection, safety floor, semantic-preserving formatting (C1, C5). |
| `PlanningCapabilityExecutor` | `hbllm/hcir/capabilities/planning_capabilities.py` | Bind real `CounterfactualPlanner` / `HierarchicalGoalDecomposer`; remove default candidates and first-candidate fallback on solver error (C4). |
| `WorldCapabilityExecutor` | `hbllm/hcir/capabilities/world_capabilities.py` | Bind real `WorldKernel`; remove synthetic `"nominal"`, fixed `0.85` utility, and fake `synced=True` without commit receipt (C4). |
| `DialogueService` / `ResponsePlanner` | `hbllm/runtime/dialogue_service.py`, `hbllm/hcir/language/core/response_planner.py` | Single structured turn result; preserve `proof_ids`, units, modality, uncertainty, and terminal states across transports (C5). |
| `MultimodalDialogueRuntime` | `hbllm/hcir/grounding/multimodal_dialogue.py`, `hbllm/serving/studio/multimodal.py` | Retire duplicate dialogue authority in favor of observation adapter feeding canonical turn path; explicit dual-input handling (C5, C6). |
| `LargeIOService` / document extractors | `hbllm/serving/large_io_service.py`, `hbllm/serving/document_extractors.py` | Full-content SHA-256 identity (not 2,048-char prefix), principal ACL, ephemeral read-only mode, bounded archive/XML extraction (C5, C6). |
| `ExecutiveRuntime` | `hbllm/hcir/kernel/executive_runtime.py` | Remove `terminal_reward=1.0` default; require verified outcome evidence; recoverable batch promotion journal (C7). |
| `ProactiveEvent` / `SSEChannel` | `hbllm/serving/proactive.py`, `hbllm/serving/routes/notifications.py` | Principal/group audience scoping, full tenant eviction, acked delivery state, no raw fallback leaks (C1, C8). |
| `ScheduledTask` / `ServingTaskScheduler` | `hbllm/serving/cognitive_scheduler.py` | Add `tenant_id`, `principal_id`, `generation`, parent budget, fenced cancellation of queued ticks (C4, C8). |
| `EpistemicCalibrator` | `hbllm/hcir/kernel/autonomy_tracker.py`, `hbllm/hcir/grounding/epistemics/` | Strict boolean outcome validation (reject `"false"` string), explicit conflict representation, calibration provenance (C2, C3). |
| `Studio` KG & helpers | `hbllm/serving/studio/helpers.py`, `hbllm/serving/studio/knowledge_graph.py` | Eliminate shared fallback workspace; route through `CognitiveSystemRegistry`; surface backend/auth errors instead of empty `[]`/`0` (C1, C7). |

---

## 4. Three-Axis Result Semantics

1. **Execution Status:** `success`, `partial`, `no_result`/`unknown`, `invalid`, `unsupported`, `unavailable`, `denied`/`refused`, `conflicted`, `budget_exceeded`, `cancelled`, `stale`, `failed`, `persistence_failed`, `pending_intervention`.
   *`success` means computation completed under its contract — NOT that a claim is true or an external action succeeded.*
2. **Epistemic Truth & Uncertainty:** `true`, `false`, `unknown`, `conflicted` — independent of `confidence_kind` (`calibrated_posterior`, `likelihood`, `likelihood_ratio`, `heuristic`, `fuzzy_membership`, `utility`, `reward`, `unmeasured`).
3. **Effect / Action Lifecycle:** `proposed` → `validated` → `authorized` → `dispatched` → `execution_reported` → `outcome_verified` / `failed` / `unknown`.

---

## 5. Mode & Effect Matrix

Mapping onto existing `BranchMode` and read-only/proposal flags:

| Mode | Durable Graph Write | Session Turn Write | External Effect | Learner Update | Pure ALU / Scoped Read |
|---| :---: | :---: | :---: | :---: | :---: | :---: |
| `READ_ONLY` / Frozen | Denied | Denied | Denied | Denied | Allowed (ACL + budget) |
| `SIMULATION` / Counterfactual | Private overlay only | Denied | Denied | Denied | Allowed (effect-checked) |
| `PROPOSAL` (incl. HBWEB) | Denied | Optional draft | Denied | Denied | Allowed |
| `LIVE` | Signed tx + CAS + verifier | Atomic with turn | Authorized + receipt | Explicit policy only | Allowed |
| `TRAINING` / Adaptive | Verified promotion only | Scoped | Sandboxed only | Verified outcome only | Allowed |
| `REPLAY` | Denied (reproduce only) | Denied | Denied | Denied | Recorded / pure only |

---

## 6. Reconciled Prior Cycles & AGKI PR #111 Status

At `a9839785` (PR #111 merged):
- **LICC** (`LICC_FINAL_RELEASE_REPORT.md`): retained (MeaningIR, ResponsePlan, ClaimVerifier, saga WAL/CAS).
- **NCIO** (`NCIO_RELEASE_REPORT.md`): retained (UnifiedReasoningRuntime, TypedConclusion, causal scope/CAS).
- **ADLI** (`ADLI_RELEASE_REPORT.md`): retained (LibraryLearner, executable SkillNode promotion, cold reload).
- **IIEC** (`IIEC_RELEASE_REPORT.md`): retained (independent scorer, broker, SHA-256 authoritative digest binding).
- **AGKI** (`AGKI_RELEASE_REPORT.md`, merged at `a9839785`):
  - `R19` (atomic hypernym DAG validation): `VERIFIED_EXISTING` locally at `a9839785` (`test_agki_ontology_revision.py`).
  - `R20A` (whole-alignment revision rejection atomicity): `VERIFIED_EXISTING` locally at `a9839785`.
  - `R20B` (durable ontology revision & legacy migration): `VERIFIED_EXISTING` locally at `a9839785`.
  - `R24` (antisymmetric analogy transfer guard): `VERIFIED_EXISTING` locally at `a9839785`.
  - `R21`, `R22`, `R23`, `R25`: honestly retained as `PARTIAL` and mapped into C2/C3/C5/C7/C9.
  - `R26`: mapped into C0 (inventory/ledger) and C9 (release qualification).
- **MM-001..MM-048:** All 48 multimodal findings retained in `CU_FINDING_REGISTER.csv` (none prematurely closed).

---

## 7. Package Dependency Sequence (`C0` → `C9`)

```text
C0 (Baseline, Inventory, Red Probes)
 └──► C1 (Authority, Identity, Tenant/Principal Scope, Safety Floor)
       └──► C2 (Contracts, ABI, Evidence Admission, Effect Descriptors, Budget)
             └──► C3 (Math & Logical/Causal Reasoning Convergence)
                   └──► C4 (World Model & Planning Real Binding + Execution Safety)
                         └──► C5 (Chat, Language, Large I/O & Multi-Transport Parity)
                               └──► C6 (Multimodal: Vision → Audio → Sensory; MM-001..048)
                                     └──► C7 (Memory, Consolidation & Verified Learning)
                                           └──► C8 (All Front Doors, Plugins, Scheduler, Native ABI)
                                                 └──► C9 (Qualification, IIEC Extension, CI & Release Review)
```

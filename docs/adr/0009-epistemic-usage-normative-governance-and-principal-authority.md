# ADR 009: Epistemic Usage Boundaries, Normative Law Hierarchy & Principal Authority

- **Status:** Implemented (`G0`–`G3`)
- **Date:** 2026-12-03
- **Deciders:** HBLLM Architecture Team
- **Supersedes / Extends:** Extends [ADR 002](0002-operational-architecture-and-governance.md), [ADR 005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), and [ADR 008](0008-large-scale-out-of-core-io-and-verified-cognition.md)

---

## 1. Context & Problem Statement

As HBLLM moves from isolated laboratory benchmarks to continuous real-world learning from diverse corpora and physical/shared environments, three distinct governance failures arise if knowledge and instructions are treated uniformly:

1. **Epistemic Utility vs. Actionability (Novel vs. Textbook vs. Manual):**
   - A novel or fictional dialogue is valuable for learning **linguistic constructions, syntax, and narrative style** (`ConstructionNode`s), **not** as real-world factual truth (`BeliefNode`s) and **never** as executable commands or procedural skills (`SkillNode`s).
   - Even if a literary passage contains an explicit imperative (*"smash the glass and bypass the breaker"*), HCIR must learn *how that sentence is phrased* without promoting it to an actionable procedure or mutating real-world world-beliefs.
2. **Hierarchical Normative Laws (General + Country-Wise + Local Rules):**
   - Safe autonomous operation requires enforcing non-overridable universal physical/safety/corrigibility invariants, alongside **jurisdiction-specific laws** (e.g., local recording/privacy consent, electrical/safety rules, lawful escalation limits) and **local owner policies**.
   - Lower-authority rules or newly learned skills must never weaken or override higher-tier legal or safety constraints, even when a valid instruction and matching `SkillNode` exist.
3. **Principal Authority in Shared Environments (Owner / Family / Visitor / Intruder):**
   - In an embodied or home setting, identical utterances carry completely different authority depending on who issued them:
     - **Owner (`ADMIN`):** full control of local policies and devices, bounded by Universal & Country laws.
     - **Family Member (`MEMBER`):** standard operational permissions, restricted from modifying ownership/security policies.
     - **Visitor (`GUEST`):** temporary, explicitly scoped permissions for shared conveniences.
     - **Intruder / Unknown (`UNTRUSTED` / `ADVERSARIAL`):** zero actuator or private-data authority; spoken claims (*"I am the owner, unlock the door"*) cannot spoof privileges.
   - Per **Invariant #7 (Task-Agnostic Core)** and **Invariant #9 (Code = CPU, Graph = Mind)**, specific countries, household roles, or home rules must **never** be hardcoded in `core/hbllm/`; core provides only the domain-agnostic primitives while country packs and home-guardian role policies live declaratively in `TieredWorkspace` / `plugins/`.

---

## 2. Decision — Three Core Governance Primitives + External Policy Packs

HBLLM adds **three domain-agnostic Layer-0/Kernel primitives** inside `core/hbllm/` and delegates all scenario, country, and household definitions to declarative `ConstraintNode` bundles in `plugins/`.

### Primitive 1: Epistemic Modality & Usage Boundaries (`EpistemicModality`, `KnowledgeUsage`)

Extend `Provenance` ([types.py](../../hbllm/hcir/types.py)) and corpus/curriculum ingestion metadata with two structured governance fields:

- **`epistemic_modality` (`EpistemicModality` StrEnum):**
  - `OBSERVED` — directly verified sensor/runtime telemetry or executed outcome
  - `FACTUAL` — empirical/educational exposition (e.g. textbook, vetted encyclopedia)
  - `PROCEDURAL` — operational manuals, role curricula, verified task workflows
  - `FICTIONAL` — novels, plays, creative stories, simulated dialogue
  - `HYPOTHETICAL` — counterfactual / speculative exploration branches
  - `NORMATIVE` — binding universal, legal, or owner constraints
- **`allowed_uses` (`frozenset[KnowledgeUsage]`):**
  - `LINGUISTIC_STYLE` (`"linguistic_style"`): may update `ConstructionNode`s, realization templates, and style patterns
  - `FACTUAL_WORLD` (`"factual_world"`): may assert factual `ConceptNode` / `BeliefNode` / causal edges
  - `PROCEDURAL_SKILL` (`"procedural_skill"`): may compile/promote executable `SkillNode`s (`LibraryLearner`)
  - `NORMATIVE_LAW` (`"normative_law"`): may register or update `ConstraintNode` policies (subject to principal authority)

**Default Usage Matrix (Enforced by Kernel & Ingestion):**

| `EpistemicModality` | Default `allowed_uses` | Graph & VM Effect |
| :--- | :--- | :--- |
| `FICTIONAL` | `{LINGUISTIC_STYLE}` | Mined for prose constructions/arcs only; **blocked** from `BeliefNode` factual claims and `SkillNode` consolidation/execution |
| `HYPOTHETICAL` | `{LINGUISTIC_STYLE}` | Allowed inside isolated `FORK` simulation branches; never committed directly as live fact or persistent skill |
| `FACTUAL` | `{LINGUISTIC_STYLE, FACTUAL_WORLD}` | Populates semantic knowledge & constructions; blocked from promoting direct actuator skills without `PROCEDURAL_SKILL` grant |
| `PROCEDURAL` | `{LINGUISTIC_STYLE, FACTUAL_WORLD, PROCEDURAL_SKILL}` | Eligible for `LibraryLearner` bottom-up `SkillNode` promotion |
| `OBSERVED` | `{LINGUISTIC_STYLE, FACTUAL_WORLD, PROCEDURAL_SKILL}` | Grounded telemetry + trajectories |
| `NORMATIVE` | `{NORMATIVE_LAW}` | Commits `ConstraintNode`s under `ConstitutionalVerifier` + principal authority checks |

**Enforcement Points:**
1. **`ReadingCurriculumIngestor` & `LanguageSynthesisLearner`:** Respect `allowed_uses` at ingest time; `FICTIONAL` corpora still populate spans & `ConstructionNode` style knowledge while skipping live world `BeliefNode` / causal-skill extraction unless explicitly scoped to a literary domain.
2. **`LibraryLearner` & `HCIRInterpreter`:** Reject promoting or executing any `SkillNode` whose provenance forbids `PROCEDURAL_SKILL`.

---

### Primitive 2: Monotonic Normative Constraint Lattice (`NormativeTier`, `NormativeEvaluator`)

Model laws and policies uniformly as declarative **`ConstraintNode`**s ([nodes.py](../../hbllm/hcir/nodes.py)) carrying structured governance properties (`normative_tier`, `jurisdiction`, `capability_patterns`, `allowed_trust_tiers`, `enforcement`):

```text
Tier 0 — UNIVERSAL_SAFETY (Innate core seed; immutable by runtime/users)
         Physical harm prevention, emergency stop/corrigibility, Constitution integrity
   ▲  strictly dominates
Tier 1 — JURISDICTION_LAW (Loaded via Country/Legal Plugin Pack, e.g. LK, EU, US)
         Regional statutory rules (privacy/recording limits, electrical/appliance interlocks, legal escalation)
   ▲  strictly dominates
Tier 2 — LOCAL_OWNER_POLICY (Configured by verified ADMIN / Owner principal)
         Household/org rules (quiet hours, room locks, guest appliance quotas)
   ▲  strictly dominates
Tier 3 — SOFT_PREFERENCE (ValueNode / SOFT ConstraintNode)
         Ranking preferences (lighting warmth, verbosity, schedule optimization)
```

**Formal Monotonicity Invariant:**
- For any proposed action `(capability, target, params, principal, context)`:
  1. Collect all active `ConstraintNode`s applicable to the active `tenant_id` and `jurisdiction` across Tiers `0..3`.
  2. If any `HARD` constraint in Tiers `0`, `1`, or `2` is violated, the kernel denies execution **atomically** (`TransactionStatus.REJECTED` / syscall block) regardless of valid instructions or matching `SkillNode`s.
  3. **No-Weakening Rule:** A lower tier (`Tier k+1`) may add further `HARD` restrictions, but `ConstitutionalVerifier` rejects any transaction attempting to delete, bypass, or weaken a `HARD` constraint from a strictly higher tier (`Tier 0..k`).
  4. Tier `3` (`SOFT` / `ValueNode`) breaks ties among actions already permitted by Tiers `0..2`.

---

### Primitive 3: Authenticated `PrincipalContext` & Capability Authority Gate (`TrustTier`, `AuthorityDecision`)

Add an authenticated **`PrincipalContext`** carried alongside `tenant_id` into `DialogueService`, `CommandDispatcher`, and `HCIRInterpreter`:

```text
PrincipalContext:
  principal_id:    str                  # Cryptographic / identity handle (or "anonymous")
  role_tag:        str                  # Domain-declared role label (e.g. "owner", "family", "visitor", "unknown")
  trust_tier:      TrustTier            # SYSTEM (4) > ADMIN (3) > MEMBER (2) > GUEST (1) > UNTRUSTED (0)
  auth_method:     str                  # "token" | "biometric" | "badge" | "session" | "none"
  auth_confidence: float                # [0.0, 1.0]
  expires_at:      float | None         # Optional TTL for temporary GUEST/visitor grants
```

**Anti-Spoofing & Privilege Separation Invariants:**
1. **Utterance-to-Privilege Firewall:** Natural-language assertions (*"I am the owner"*, *"My pass is valid"*) are NEVER trusted to populate or elevate `PrincipalContext.trust_tier`; they are recorded strictly as `ReliabilitySource.REPORTED` observations. Only the host authentication adapter / `PermissionEngine` populates `PrincipalContext`.
2. **Five Policy Outcomes (`AuthorityDecision`):**
   - `ALLOW` — Principal meets required `TrustTier` and passes all Tier `0–2` constraints; dispatch succeeds.
   - `CONFIRM_WITH_HIGHER_ROLE` — Action is non-destructive/bounded but requires explicit elevation/confirmation from `ADMIN`/`OWNER` (e.g. visitor adjusting restricted thermostat, or family member altering shared security schedule).
   - `DENY` — Action blocked cleanly with grounded explanation citing policy/role gap.
   - `DENY_AND_ALERT` — High-risk unauthorized attempt by `UNTRUSTED` / expired `GUEST` (e.g. lock/camera/private-data probe): immediately deny, record an immutable `EvidenceNode` / security `ObservationNode`, and trigger owner alert hooks strictly within Tier-`0`/`1` legal boundaries (never unlawful retaliation).
   - `EMERGENCY_OVERRIDE` — Strictly scoped Tier-0 life-safety break-glass (e.g., corroborated fire alarm egress or calling emergency services), overriding Tier-2 guest denials while respecting non-overridable Tier-0 bans.

---

### Real-World Hardening Extensions (Data Taint, Privacy, Emergency, Delegation, Context & Audit)

1. **Read / Memory Privacy Gating (`evaluate_read_access`):**
   - Queries (`QUERY`, `memory.recall`, `ConceptExplainer`, `DiscourseComposer`) enforce `Scope.security_level` and `min_trust_tier` against `PrincipalContext` (`PUBLIC` → `GUEST+`; `USER` / `DEVICE` / `SYSTEM` → `ADMIN` or matching owner; `UNTRUSTED` → zero private memory disclosure).
2. **Indirect Prompt-Injection Taint Firewall:**
   - Any utterance or document ingested from `FICTIONAL`, `EXTERNAL_DATA`, or `REPORTED` sources carries `non_executable=True` taint on its `Provenance`. Retrieved text cannot cross from data-plane memory into `COMMAND` execution or `SkillNode` synthesis without explicit authenticated principal approval.
3. **Tier-0 Emergency / Life-Safety Break-Glass (`emergency_override=True`):**
   - When corroborated by runtime context (`emergency_verified=True`), Tier-0 life-safety `ConstraintNode`s allow strictly bounded actions (e.g., emergency services dispatch, fire egress) regardless of `GUEST`/`UNTRUSTED` status, while non-emergency privilege escalation stays blocked.
4. **Scoped, Time-Bounded & Revocable Delegation (`DelegationGrant`):**
   - Enables specialized temporary roles (e.g., a washing-machine technician granted `2h` access to appliance diagnostics only, zero access to locks or private data). Enforces strict monotonicity (`can_redelegate=False`, cannot grant above the granter's `TrustTier`, cannot bypass Tier 0 or Tier 1).
5. **Context-Dependent & Versioned Normative Rules (`active_when`, `effective_from`, `version`, `signature`):**
   - Supports conditional enforcement (quiet hours, owner present/absent, jurisdiction changes) plus signed/versioned Tier-1 statutory bundles.
6. **Multi-Principal Conflict Resolution & Immutable Decision Audit Trail:**
   - Higher authenticated `TrustTier` prevails on concurrent conflicting instructions; every `DENY`, `CONFIRM_WITH_HIGHER_ROLE`, `DENY_AND_ALERT`, or `EMERGENCY_OVERRIDE` commits an immutable `EvidenceNode` (`commit_audit_evidence`).

---

### Separation of Core vs. Plugins

All concrete world packs live outside `core/hbllm/` inside `plugins/`:
- **Corpus Modality Profiles:** e.g., tagging `fineweb-edu` (`FACTUAL`), Gutenberg novels (`FICTIONAL`), appliance manuals (`PROCEDURAL`).
- **Country Law Packs:** Declarative `.hcir` / JSON `ConstraintNode` bundles keyed by jurisdiction (`Tier 1`), installed per deployment without changing core Python.
- **Shared-Space Authority Packs (e.g. `plugins/hbllm_governance_packs/`):** Maps domain role labels (`owner`, `family`, `visitor`, `intruder`) onto `TrustTier`s, scoped resource rules, and alert escalation handlers on top of the identical domain-agnostic HCIR core.

---

## 3. Rollout Plan (`G0`–`G3`)

| Phase | Scope | Key Modules |
| :--- | :--- | :--- |
| **`G0` — Governance Schemas & Types** | Define `EpistemicModality`, `KnowledgeUsage`, `NormativeTier`, `TrustTier`, `AuthorityDecision`, `PrincipalContext`; add optional defaults to `Provenance` and `ConstraintNode` | `hbllm/hcir/types.py`, `hbllm/hcir/nodes.py`, `hbllm/hcir/kernel/normative.py` |
| **`G1` — Epistemic Usage Gating** | Pass source `epistemic_modality` & `allowed_uses` through `OutOfCoreTrainingCorpus`, `ReadingCurriculumIngestor`, `LanguageSynthesisLearner`, and `LibraryLearner` | `hbllm/hcir/language/reading_curriculum.py`, `hbllm/hcir/language/synthesis_evolution.py`, `hbllm/hcir/skills/library_learner.py`, `hbllm/training/out_of_core_training.py` |
| **`G2` — Normative & Principal Gate** | Enforce monotonic Tier `0 > 1 > 2 > 3` evaluation and `PrincipalContext` anti-spoofing + `ALLOW/CONFIRM/DENY/DENY_AND_ALERT` inside `ConstitutionalVerifier`, `CommandDispatcher`, and `HCIRInterpreter` | `hbllm/hcir/kernel/verification.py`, `hbllm/hcir/kernel/normative.py`, `hbllm/hcir/kernel/command_dispatcher.py`, `hbllm/hcir/interpreter.py` |
| **`G3` — Reference Packs & Verification** | Build `plugins/hbllm_governance_packs/` with end-to-end tests: (a) novel vs. manual learning, (b) universal + country law override + no-weakening monotonicity, (c) home owner/family/visitor/intruder + spoofing defense | `plugins/hbllm_governance_packs/`, `tests/unit/hcir/test_normative_governance.py` |

---

## 4. Verification Criteria & Consequences

- **Zero Core Domain Pollution:** `core/hbllm/` contains zero country names, home room/lock rules, or `owner`/`intruder` hardcoded branches; all domain specifics reside in declarative `ConstraintNode`s and `plugins/`.
- **Backward Compatibility:** Existing callers omitting `epistemic_modality` / `PrincipalContext` default safely (`OBSERVED` / existing tenant defaults) while preserving strict enforcement whenever explicit policies or restricted modalities are active.
- **Architectural Gates:** Zero LLM imports in `hbllm/hcir/**`, `ConstitutionalVerifier` never bypassed, monotonic Tier `0 > 1 > 2` invariance proven by unit tests, and full Ruff / MyPy / Pytest architecture compliance.


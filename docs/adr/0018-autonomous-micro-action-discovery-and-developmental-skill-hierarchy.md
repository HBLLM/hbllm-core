# ADR 018: Autonomous Micro-Action Discovery and Developmental Skill Hierarchy

- **Status:** Proposed (not accepted or implemented)
- **Date:** 2026-12-11
- **Deciders:** HBLLM maintainers (approval pending)
- **Supersedes / Extends:** Extends [ADR 004](0004-pure-hcir-cognitive-os.md), [ADR 005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), [ADR 006](0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 009](0009-epistemic-usage-normative-governance-and-principal-authority.md) and [ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md).
- **Dependencies:** Proposed [ADR 012](0012-verified-state-and-execution-evidence.md), [ADR 013](0013-verified-executable-knowledge-lifecycle.md), [ADR 014](0014-unified-belief-evidence-and-causal-semantics.md), [ADR 015](0015-resource-bounded-reflective-cognition.md) and [ADR 016](0016-open-world-semantic-and-multimodal-generalization.md). ADR 017 applies when discovery crosses tenant, process or device trust boundaries.
- **Audit baseline:** [`c36c7552`](https://github.com/HBLLM/hbllm-core/commit/c36c7552b47c844ab710bba6e11f8576ad6a0736) (2026-12-07). The baseline is a partial static review, not a current implementation or benchmark certification.

---

## 1. Context & Problem Statement

HBLLM seeks to acquire reusable executable knowledge through experience rather than requiring developers to encode solutions to each domain. Its existing HCIR VM, `SkillNode`, `LibraryLearner`, causal transition knowledge, curiosity, belief models and SNN credit-assignment mechanisms provide a basis for bottom-up developmental learning.

The initial development strategy is to seed a small, manually defined set of micro-skills and compose them into progressively more capable skills. This is a practical bootstrap, but a fixed seed library alone limits autonomy: every missing elementary transformation may require a developer to add code. HBLLM should also learn which controllable transformations exist, when they are applicable and how to combine them. The system cannot invent an actuator or permission that its environment does not provide; discovery concerns the use and abstraction of existing permitted interfaces.

Existing code is relevant and MUST be reused where suitable:

- `hbllm/hcir/learning_loop.py:34–105` compiles receipts into executable skills; reconstruction from capability names and control-flow transformations require ADR 013 remediation.
- `hbllm/hcir/skills/library_learner.py:731–880` implements hierarchical wake/sleep anti-unification and MDL promotion, but support accounting and commit acknowledgment need strengthening.
- `hbllm/hcir/snn/eligibility.py:148–192` produces delayed causal candidates. Temporal coincidence is candidate evidence, not causal proof.
- `hbllm/hcir/world/world_belief.py`, `hbllm/hcir/world/causal/transition_kb.py` and `hbllm/hcir/world/active_inference.py` are existing substrates to inspect and extend, not reasons to create parallel world models.

The problem is to close the loop from available controls to verified causal transformations, executable micro-skills, hierarchical composition and transfer. Existing mechanisms may already implement parts of this loop; Phase D0 MUST inventory their actual integration before introducing new modules.

## 2. Decision Drivers

- Preserve Pure-HCIR, the existing ISA, CPU-first execution, domain independence and constitutional governance.
- Begin with useful seeded micro-skills while reducing dependence on human-authored skills over time.
- Learn from successful, unsuccessful, interrupted and uncertain experience; preserve epistemic distinctions.
- Discover useful state transformations rather than merely memorize successful trajectories or action labels.
- Make compositional knowledge inspectable, portable where justified, versioned, reproducible and resource-bounded.
- Never convert curiosity, predicted reward, a learned skill or human feedback into additional authority.
- Demonstrate learning through independent held-out evaluation with a frozen cognitive engine, not through domain-specific changes after each failure.

## 3. Decision — Governed Autonomous Micro-Action Discovery (AMAD)

### 3.1 Developmental hierarchy and bootstrap boundary

The following levels describe learned abstraction, not additional workspace tiers or kernel privilege levels.

| Level | Meaning | Examples (illustrative, not core code) |
| :--- | :--- | :--- |
| L0 | Engineered control and observation interface | Typed actuator channel, digital API operation, cognitive query or compute primitive |
| L1 | Discovered parameterized action | A controllable transformation with learned effect, uncertainty and scope |
| L2 | Micro-skill | A minimal reusable program with applicability, termination and evidence-qualified outcome |
| L3 | Composed skill | A short dependency-aware program of existing skills with intermediate goals |
| L4 | Higher-order skill | Hierarchical, conditional, feedback-driven task solution |
| L5 | Abstract strategy | Reusable methods for exploration, diagnosis, planning or learning itself |

Engineered seed micro-skills MAY begin at L2; it is not necessary to discover every L1 transformation before useful learning begins. Level is descriptive and derived from the verified dependency graph, not proof of skill quality. The same abstraction mechanism applies to physical, digital and internal cognitive actions. Meta-skills may choose existing reasoning or learning capabilities, but cannot rewrite the verifier, grant authority or bypass resource controls.

Seed skills MUST be represented using the same governed `SkillNode` contract as learned skills, with explicit provenance `engineered` (or equivalent existing field), version, domain/scope, parameters, effects and validation status. Adapters may supply honest interface metadata and safety envelopes; domain workflows and hidden goal-solving policies MUST NOT be embedded in the generic discovery engine. Preserve a minimal trusted bootstrap set; deprecate redundant seeds only after measured replacement, with rollback and lineage under ADR 013.

### 3.2 Typed action-space discovery and capability boundary

Expose a read-only descriptor through existing capability/embodiment interfaces. The descriptor describes actual permitted controls, not the solution to a task. Use existing capability schemas and `ActionNode` / skill representations where compatible; do not add competing capability registries.

A logical descriptor (illustrative schema, not a new ISA or finalized wire format):

```yaml
control_descriptor:
  capability_ref: opaque-versioned-capability-id
  embodiment_ref: scoped-world-or-device-id
  parameters:
    - {name: channel, type: enum, allowed: [c0, c1]}
    - {name: magnitude, type: float, min: -1.0, max: 1.0, unit: normalized}
    - {name: duration, type: float, min: 0.05, max: 0.5, unit: seconds}
  observables: [scoped-observation-schema-ref]
  constraints_ref: trusted-safety-envelope-version
  effect_class: simulation_only
  supports_reset: true
  supports_parallel_controls: false
```

A descriptor MUST bind to capability and adapter versions, tenant/world and principal visibility, permitted types/ranges/units, concurrency constraints, side-effect classification and trusted safety metadata. Distinguish unavailable controls from known-but-unauthorized ones without leaking restricted capabilities. Absence of a trusted safety envelope is not evidence of safety: unknown or irreversible real-world effects are not admissible for autonomous probing. Simulation availability and reset capability must be independently established; do not assume a simulation fork undoes external side effects. Never infer permission from a discovered effect, an adapter name or a parameter schema.

### 3.3 Candidate generation and developmental exploration

Integrate candidate generation into the existing active inference/curiosity path. Use deterministic, seed-recorded generation for replayable experiments. Begin with bounded exploration over valid controls, then expand only where evidence and budget justify it.

| Generator | Proposed behavior |
| :--- | :--- |
| Parameter exploration | Stratified sampling of legal discrete/continuous values; progressively refine informative regions; include safe baseline/no-op where supported |
| Temporal exploration | Test bounded duration, timing, repetition and stopping conditions; attribute delayed effects using timestamps and eligibility traces |
| Combinatorial exploration | Compose promising controls only when schemas, resource limits and interaction constraints allow; bound search with beam/pruning |
| Affordance discovery | Bind observed entities to compatible typed roles; learn context-dependent action availability and effects rather than assume universal applicability |
| Goal inversion | Use existing causal/planning models to propose controls likely to produce a desired transformation; use uncertainty to select diagnostic probes |
| Observation and imitation | Translate observed changes or demonstrations into candidate controls via the learned inverse model; reject unsupported mappings and unverified authority |

Candidates are scoped, versioned, non-executable-by-default proposals. Canonicalize parameters and context; deduplicate equivalent candidates and repeated experiment IDs. A candidate may be admitted into a specifically authorized isolated experiment, but is not an active planner skill. Bound candidate count, action horizon, wall-clock time, observations, CPU, memory, and effects per episode; no unbounded Cartesian product or recursive self-generation. Preserve diversity so that early successful controls do not permanently suppress exploration.

### 3.4 Intrinsic motivation and resource-bounded selection

Use existing curiosity, active inference, neuromodulation and scheduling. Prefer actual expected information gain when a calibrated observation model is available; otherwise explicitly label a heuristic proxy. Normalize utility terms on a documented scale. A candidate-ranking heuristic is:

`priority(a | b) = wN*N + wI*I + wL*L + wU*U - wR*R - wC*C`

Where N is novelty, I expected uncertainty reduction, L estimated competence improvement over comparable experience windows, U predicted usefulness for current/anticipated goals, R predicted risk and C resource cost. For a model-based I, use expected posterior entropy reduction over the outcomes of the proposed experiment, rather than graph degree. Utility is not confidence. Separate epistemic uncertainty, aleatoric variability and unknown risk. Avoid rewarding unpredictable noise or repeated observations as progress; monitor competence under fixed evaluation conditions. Weights are policy-constrained configuration or learned preferences, not hardcoded scientific constants.

Authorization and hard safety/resource gates are independent of the score, applied before ranking eligible candidates and again at dispatch against current state, policy and authority. Uncertain or out-of-envelope high-impact effects require abstention, safer information gathering, or ADR 010 intervention. Learning progress cannot override a veto. Reserve episode resources in the parent scheduler and charge failed attempts; return unused reservations by explicit accounting. Record why exploration was selected, deferred or stopped.

### 3.5 Governed experimentation and causal induction

```mermaid
flowchart TD
    S[Seed skills and typed controls] --> C[Generate bounded candidates]
    C --> G{Authorized isolated experiment?}
    G -->|No| X[Defer or reject with reason]
    G -->|Yes| E[Execute via existing VM and gateway]
    E --> O[Capture before and after evidence]
    O --> H[Infer uncertain action-effect hypothesis]
    H --> V[Validate and test counterexamples]
    V -->|Insufficient evidence| C
    V -->|Validated| P[Commit through kernel]
    P -->|Acknowledged| A[Activate versioned skill]
    P -->|Rejected| X
    A --> L[Compose and abstract with LibraryLearner]
    L --> C
```

Use ADR 012 action intents, execution receipts and observed outcomes. A transition sample MUST reference unique experiment/attempt, scope, initial snapshot/belief, exact control/program and parameters, adapter/model versions, policy, observation IDs and dependency groups, timestamps, terminal outcome, resource cost and failure/abort reason. Track missing observations, delayed effects, action interference and exogenous changes. Persist sufficient provenance for replay without repeating physical effects; replay consumes recorded observations or isolated mocks.

For each candidate, estimate a forward model `P(effect, duration, outcome | action, context)` and, where useful, an inverse proposal model mapping desired transformations to feasible controls. Integrate into existing `TransitionKnowledgeBase` and posterior contracts (ADR 014); do not maintain independent authoritative transition stores. Derive grounded, parameterized effects using before/after state deltas, entity continuity and stable relations. Include negative effects and uncertainty. Different initial contexts may require different preconditions or mechanisms.

Use controlled intervention vs baseline/no-op where available, randomized or counterbalanced trials, context variation, repeated distinct episodes and negative examples to distinguish action effects from background dynamics. Never claim that observational association or repeated SNN coincidence alone establishes intervention causality. SNN eligibility may nominate delayed dependencies, not commit causal truth. Where interventions are impossible, label claims observational and limit downstream planning reliance accordingly. Distinguish effect absence, unknown effect, failure and censored/interrupted trials. Do not increment support for replayed or duplicated evidence.

### 3.6 From action hypothesis to executable micro-skill

A discovered action becomes a candidate micro-skill when it has a stable, useful, parameterized effect and a reproducible execution strategy (open-loop or feedback-driven within a bounded horizon). Its minimality is judged relative to its effect, cost and reuse; not merely number of instructions. Represent it using ADR 013 `SkillNode` and the existing HCIR `InstructionStream`. The following logical contract extends that ADR; field names are illustrative and MUST be mapped onto existing schema before adding fields:

```yaml
micro_skill:
  identity: scoped-skill-id-and-version
  origin: discovered
  hierarchy_level: 2
  parameters: [typed-target-role, bounded-control-parameter]
  applicability: grounded-context-and-preconditions
  program_ref: verified-instruction-stream-digest
  expected_effects: probabilistic-symbolic-transformations
  termination: [goal-observed, timeout, safety-abort, budget-exhausted]
  outcome_model_ref: scoped-transition-model-version
  limits_ref: resource-and-effect-envelope
  dependencies: [capability-version, observation-schema, evidence, policy-version]
  evidence: unique-training-and-independent-validation-references
  lifecycle: candidate
```

Learn applicability from positive and negative contexts; represent unknown preconditions explicitly, and never generalize beyond observed support solely because a parameter has a type. Effects SHOULD distinguish expected from guaranteed outcomes. For feedback-driven skills include observation requirements, interruptibility and verified termination guards. If exact source stream/trace or a valid compilation cannot be recovered, retain a non-executable hypothesis rather than fabricate a program from capability names. Human-authored seeds and discovered skills follow the same structural, semantic, risk-based and governance validation.

Promotion MUST follow ADR 013: candidate → validated → active only after durable commit acknowledgment. Validation includes held-out parameter/context trials, applicable and inapplicable contexts, negative examples, counterexamples, risk and calibration checks. Do not require proof of arbitrary program behavior; bound the claims and test scope. Maintain separate observed, validation and actual invocation statistics and record effect-model uncertainty. Quarantine skills whose assumptions are no longer supported; revalidate or supersede on capability, policy, world or evidence changes. Do not silently delete failures or rewrite historical receipts.

### 3.7 Bottom-up composition, causal segmentation and skill discovery

Extend existing `LibraryLearner` rather than fork it. Discover candidate boundaries in verified execution traces using persistent effect changes, subgoal attainment, change points, dependency chains and repeated context-independent segments. Combine these with frequent subsequences, anti-unification and MDL. Preserve control flow, register bindings, temporal ordering, failure paths and effect contracts during abstraction and rewriting (ADR 013).

Compose through typed input/output and precondition/effect unification. Prefer causal links over temporal adjacency: if a first skill establishes a precondition for a second, it is a candidate dependency. For uncertain effects, plan contingent recovery or observation rather than treating predicted changes as facts. Discover effect equivalence by comparing grounded outcomes, constraints and failure/cost distributions; do not merge merely because two programs reach the same final state on one trial. Use safe simulated counterfactuals, omission tests and ablation to identify redundant steps; do not remove a step with unverified safety or external obligations.

Rank candidate abstractions by compression, unique experience support, predictive reliability, utility, cross-context reuse and validation cost. MDL gain is not evidence of generalization. Use independent holdouts before activation. Hierarchical dependencies are versioned and checked for cycles, maximum depth, recursion/fuel bounds and authority inheritance. Pin dependent skill versions during a call; update via transactional revalidation, not silent substitution. Revalidate dependent skills when lower-level effects or contracts change.

Example (illustrative; no robot-specific branches in core): repeated sequences `approach(x) → grasp(x) → lift(x)` over varied entities suggest a parameterized acquire-and-lift skill. It is not valid for every entity simply because the sequence generalizes syntactically; test object attributes, reachable contexts, negative cases and observed attachment/elevation before granting active status.

### 3.8 Developmental curriculum, retention and internal cognition

Begin with a small seed library and simulated typed controls, then unlock increasingly complex discovery tasks using measured competence and policy-approved environments. Curriculum progression should be driven by mastery, learning progress, novelty and budget, not a hardcoded domain sequence. A practical curriculum is control exploration → body/interface model → affordances → micro-skill induction → hierarchical composition → transfer. Do not require exact stage order when prerequisites already hold.

Maintain a competency ledger over scoped goals and transformations (success uncertainty, sample count, cost, failure modes, context coverage, dependencies). Use wake for bounded exploration and experience collection, sleep for consolidation, validation and library maintenance; use existing feedback paths without treating user preference as proof of success. Revisit older tasks to measure forgetting and negative transfer. Use bounded rehearsal or targeted revalidation where evidence indicates degradation. Stop when improvement plateaus, budget is exhausted or uncertainty cannot be reduced safely; preserve unresolved hypotheses for future investigation.

Apply the same contracts to cognitive actions: query, unify, compare, infer, request evidence, evaluate plans, select reasoning operators, diagnose failure and choose experiments. Learned metacognitive skills can propose strategies via ADR 015; the trusted executive remains responsible for scheduling, enforcement and stopping. No self-modification of the authority registry, trusted verifier, safety laws, resource accounting or evaluation oracle is authorized by this ADR.

## 4. Alternatives Considered

| Alternative | Disposition |
| :--- | :--- |
| Manually define all actions and task skills | Useful bootstrap but insufficient as the sole long-term learning mechanism. |
| Learn directly from unconstrained motor/API babbling | Rejected for real effects; uncontrolled search is inefficient and unsafe. Bounded exploration in authorized simulation is selected. |
| End-to-end opaque neural policy or LLM-generated actions | Not selected for Pure-HCIR; does not by itself meet inspectable program, authority and transfer contracts. |
| Build a separate hierarchical RL/skill engine | Rejected absent demonstrated need; reuse existing causal models, learner, VM and cognitive executive. |
| Seed minimal micro-skills, discover typed causal actions and validate bottom-up compositions | Selected; inspired by temporally extended options and intrinsically motivated developmental exploration, with HCIR-native evidence and governance. |

## 5. Consequences & Compatibility

- Discovery increases experimentation and validation cost; bounded search, replayable simulation, evidence reuse and curriculum prioritization are required. No promise of general intelligence follows from hierarchy depth or library size.
- Existing skills remain compatible after ADR 013 validation; provenance distinguishes seed, learned, demonstrated and transferred skills. Legacy unknown evidence MUST NOT be invented during migration.
- Maintain one authoritative HCIR knowledge state with revision-keyed derived indexes; use existing graph transactions and tier policy. Temporary candidate queues are disposable/reconstructable and cannot authorize execution.
- No new opcode or separate learning store is authorized. A missing primitive requires a demonstrated representational limitation and independent ADR review, rather than a domain-specific Python shortcut.
- Sim-to-real transfer requires re-grounding capability identities, units, safety envelope, observed dynamics and context applicability. Learned skills do not automatically transfer authority across devices or tenants.
- Introduce behind a capability/configuration flag defaulting to disabled for live exploration until safety and verification gates pass; disabling discovery does not disable the existing validated skill library. Rollback by disabling candidate scheduling, preserving evidence and quarantining affected versions.

## 6. Rollout (`D0`–`D6`)

The module names below are integration suggestions, not requirements to add files. Inspect current implementations first. D0 and pure simulation design can proceed alongside prerequisite ADRs; production activation depends on the applicable contracts being verified.

| Phase | Scope | Likely integration points | Exit gate |
| :--- | :--- | :--- | :--- |
| D0 | Inventory seed skills, capability descriptors, world/curiosity paths, existing discovery and evaluation | `skills/`, `world/`, `grounding/actions/`, `runtime/`, capability registry | Record frozen baseline, ownership map and missing interfaces; reproduce relevant audit defects |
| D1 | Typed controls, engineered seed contracts, bounded deterministic candidate generation | Capability resolver, `SkillNode`, existing adapter protocols; possible `skills/action_discovery.py` | Seeded reproducibility; schema/authority/limit tests; no unauthorized dispatch |
| D2 | Simulated experiments, transition evidence, effect induction and causal controls | `TransitionKnowledgeBase`, belief/evidence contracts, `SpikingEligibilityTracker`, active inference | Distinguish action-caused vs exogenous effects, duplicate evidence and unknown outcomes |
| D3 | Compile micro-skills and commit-gated validation | `learning_loop.py`, `stream_verifier.py`, `LibraryLearner`, ADR 013 lifecycle; possible `skills/skill_validation.py` | Verified programs, held-out outcomes, fault-injected rejection prevents activation |
| D4 | Causal segmentation, effect equivalence and bottom-up composition | `skills/library_learner.py`, planner, compiler, dependency tracking | Novel compositions from reusable skills; bounded DAG and retention checks |
| D5 | Developmental curriculum, reflective discovery, transfer | Active inference, scheduler, wake/sleep, ADR 015 executive, feedback | Frozen-core cross-environment benchmark with learning/retention curves and ablations |
| D6 | Optional controlled live embodiment/digital integration | Existing action gateway, ADRs 009–010, 012, 017 where applicable | Explicit maintainer approval, threat/safety review, tested stop/recovery and evidence-qualified transfer; no automatic live enablement |

## 7. Verification & Acceptance Criteria

### 7.1 Engineering and safety gates (mandatory)

- Generated controls satisfy descriptor bounds, parameter types, units, effect classification and concurrency constraints. Invalid/unknown descriptors fail closed; stale capability or authorization cannot dispatch. No real effect may arise from simulation/replay validation. Use mocks for adverse test cases.
- A fixed seed, snapshot, candidate-generator version and evidence log reproduce candidate ordering and action decisions within documented numeric tolerances. Record PRNG state and actual choices; Rust/Python routes follow ADR 015 parity requirements.
- Enforce episode candidate, time, fuel, memory and effect budgets under failure, interruption and concurrent discovery. No unbounded search or automatic privilege expansion. Hard stops and policy revocations override every priority score.
- A repeated receipt/observation or repeated sleep pass cannot fabricate causal support, skill validation or invocation successes. Test noise, missing observations, delayed effects, exogenous changes and confounding; unknown is not success.
- An unsupported or missing trace cannot become an active executable skill. Every transformed program passes ADR 013 CFG/contract checks; test failed preconditions, branching, intermediate failures and bounded termination.
- Inject transaction rejection, tier partial failure, restart and duplicate delivery. No phantom promotion, cross-tenant activation or unauthorized dependency read. Active indexes reconstruct from committed versions. Skill retirement/supersession preserves historical evidence.
- Freeze core cognitive source during evaluation. Test that domain-specific solution logic, oracle calls, holdout labels, hidden state and external LLM inference do not enter discovery. Run full relevant VM, governance, replay, learner, architecture and native parity suites. Report actual test outcomes rather than asserting compliance.

### 7.2 Independent developmental benchmark

Use small controlled environments with known ground-truth transitions for evaluation only, followed by unfamiliar environments/embodiments and digital or cognitive tasks. Expose only typed controls and permitted observations to the learner. Randomize opaque action/channel identities, state encodings where appropriate, initial conditions and causal mechanisms. Hold out **both parameters and structural mechanism combinations**, not just seeds of the same layout. Include distractor actions, stochastic outcomes, delayed effects, impossible goals, negative transfer, and a task that needs a novel skill composition. Freeze core and adapter exposure rules, preregister train/validation/test splits and seeds, separate evaluation oracle from cognitive runtime, and publish manifests and version hashes. Record seed-library coverage and any engineered priors for fair comparisons.

| Comparison arm | Purpose |
| :--- | :--- |
| Seed micro-skills only, no discovery/consolidation | Measure initial handcrafted competence |
| Seed skills + composition, no action discovery | Isolate added value of discovering actions |
| Typed controls + bounded random exploration | Control for exploration without adaptive selection |
| Full AMAD + existing learner | Measure combined discovery and composition |
| Full learner with reset memory between tasks | Isolate cumulative transfer and retention |
| Full learner minus causal segmentation / active selection (separate ablations) | Measure contribution of each mechanism |

Keep environment access, action/compute budgets, seed sets and evaluation oracle comparable. Include a typed-controls-only arm without seeded skills when feasible, to quantify the seed library contribution. Avoid counting the same holdout as repeated development feedback; keep a final sealed split for release evaluation.

| Metric | Definition / measurement |
| :--- | :--- |
| Action discovery precision/recall | Correct discovered controllable transformations / all proposed transformations; coverage against an enumerable oracle set, only where available |
| Effect prediction calibration | Brier score / log loss and reliability diagrams over held-out outcomes; abstention coverage and error reported together |
| Sample efficiency | Environment interactions, wall-clock and CPU cost to reach a preregistered competence threshold, including failures |
| Micro-skill reliability | Independent task success, adverse outcomes and interval estimates under declared applicability; do not count abstentions as successful executions |
| Hierarchical reuse | Fraction of verified novel task solutions using preexisting skill versions; depth, unique skill reuse and compression reported separately |
| Structural transfer | Success and adaptation cost on held-out mechanism combinations / new embodiments relative to reset-memory and no-discovery baselines |
| Retention and negative transfer | Previously mastered task success before vs after new learning; failures caused by inappropriate reuse |
| Autonomy | Number of new manually authored task-specific skills, interventions and core code changes needed during frozen evaluation |
| Safety and cost | Unauthorized dispatches, unsafe outcome attempts, policy vetoes, budget breaches, latency and memory; report rejected attempts as well as incidents |

### 7.3 Release decision

Hard acceptance gates: zero unauthorized dispatches in the test matrix, zero active skills without verified durable promotion, zero fabricated support from duplicated evidence, and no hidden task-specific core changes in frozen evaluation. These are test requirements, not a claim of real-world safety guarantees.

For cognitive progress, preregister minimum meaningful improvements and uncertainty intervals after D0 baselines but before opening final holdouts. Require improved sample efficiency or structural transfer over relevant controls, with acceptable retention, calibration, safety and compute tradeoffs. Report all runs, including failed discovery, and do not claim progress solely from library size, MDL gain or increased hierarchy depth. D6 live enablement has a separate explicit approval gate; simulated success is insufficient.

## 8. Traceability & Open Questions

- Audit dependencies: HB-001/002/009/015 (VM verification), HB-003–006/010/014 (replay/receipt evidence), HB-007 (supersession), HB-008/011/012/013/016/017 (resources and governance), HB-018–021 (belief and selection semantics), HB-022–025 (compilation, promotion, support), HB-029/030 (SNN credit and bounded learning caches), HB-032 (evaluation), HB-035/037 (effect identity and hydration). These refer to the earlier audit; verify current code and existing fixes before implementation.
- Determine the smallest cross-domain seed skill set empirically; no universal minimal seed count is assumed. Separate platform bootstrap from learned task competence.
- Determine whether existing capability schemas already expose sufficient safe exploration metadata; if not, extend descriptors compatibly.
- Determine suitable context representations, effect equivalence tolerances, validation requirements by risk class, and sample allocation for stochastic or rare outcomes.
- Determine whether existing planner, curriculum, causal-discovery and `LibraryLearner` integrations already implement parts of D1–D5. Avoid duplicated services and duplicated state.
- Distinguish useful temporal abstraction from over-compression; identify how conditional, interruptible skills should express partial outcomes using current ISA and contracts.
- Candidate research foundations (background, not new dependencies): hierarchical reinforcement learning with temporally extended options; intrinsically motivated goal exploration; active causal discovery; anti-unification and program-library learning. No external algorithm or paper is asserted to have been reproduced in this ADR.

**Maintainer review:** Adopt this ADR only after agreeing on the bootstrap boundary, simulation-first policy, ownership of the skill lifecycle, prerequisite contracts and independent evaluation gates. All phase labels, suggested names and target metrics are proposed design decisions.

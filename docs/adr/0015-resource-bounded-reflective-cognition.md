# ADR 015: Resource-Bounded Reflective Cognition

- **Status:** Proposed (not accepted or implemented)
- **Date:** 2026-12-11
- **Deciders:** HBLLM maintainers (approval pending)
- **Supersedes / Extends:** Extends [ADR 004](0004-pure-hcir-cognitive-os.md), [ADR 005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), [ADR 006](0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 008](0008-large-scale-out-of-core-io-and-verified-cognition.md), [ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md).
- **Dependencies:** [ADR 012](0012-verified-state-and-execution-evidence.md), [ADR 013](0013-verified-executable-knowledge-lifecycle.md) and [ADR 014](0014-unified-belief-evidence-and-causal-semantics.md); deployment quotas coordinated with [ADR 017](0017-concurrent-and-federated-trust-boundaries.md).
- **Audit baseline:** [`c36c7552`](https://github.com/HBLLM/hbllm-core/commit/c36c7552b47c844ab710bba6e11f8576ad6a0736) (`master`, 2026-12-07)

---

## 1. Context & Problem Statement

HBLLM already documents an executive, self-model, curiosity controller, kernel scheduling, neuromodulation, SNN reflex/association/eligibility and native ALUs. A reflective architecture must build on those mechanisms and demonstrate better reasoning decisions, not simply add a second executive or more operators.

The inspected budget method can accept negative costs (`hbllm/hcir/context.py:63–68`). The reasoning active-inference operator uses structural utility estimates that are not calibrated confidence (`hbllm/hcir/reasoning/operators/active_inference.py:124–205`). `SpikingEligibilityTracker` bounds live traces but has an accumulating coincidence map; `StochasticTransitionModel` bounds some keys but has secondary outcome/prior state (`hbllm/hcir/snn/eligibility.py:60–75`, `hbllm/hcir/planning/belief_tree.py:45–111`). The source audit has not established a system-wide metacognitive control loop, scheduling guarantee or native semantic parity. Existing implementations must be inventoried and measured before extending them.

## 2. Decision Drivers

- Allocate computation in response to task difficulty, uncertainty, expected benefit and resource availability.
- Preserve a single domain-neutral executive and Pure-HCIR state ownership.
- Enforce bounded and cancellable cognition, including native and SNN paths.
- Treat neural and native computation as proposals or signals, not independent authority.
- Establish measurable value of reflective policy over fixed-strategy baselines.

## 3. Decision — Reflective Executive and Cognitive Resource Contract

### 3.1 Unified metacognitive decision record

Extend the existing executive, Meta workspace, scheduler and operator registry rather than introducing another executive. For a goal, record the current task/context and evidence revision, candidate operators or skills, applicability and estimated outcome quality, uncertainty, estimated costs, chosen strategy and rationale, stopping condition, outcome, and feedback. Persistent meta-policy and learned strategy statistics are governed HCIR state. Temporary search and profiling data are bounded projections or execution-local state. Record sufficient context for replay under ADR 012.

Use distinct estimates for epistemic confidence, expected utility, risk, compute cost and probability of completion (ADR 014). The executive estimates the incremental value of further computation or observation relative to acting, asking for clarification, deferring or abstaining. A strategy may use a heuristic when a predictive model is missing, but the heuristic is labeled and evaluated. No operator obtains authority merely by scoring highly. Preserve ADR 009 normative constraints and ADR 010 escalation. A failed reasoning attempt can trigger a different strategy, but cannot weaken safety or reset budget to escape limits.

### 3.2 Resource economy and scheduling

Use one budget contract across executive, scheduler, VM, queries, grounding, learning and external capabilities. Resources include VM fuel/call depth, wall-clock deadline, memory/workspace growth, search/query expansions, native work, external call limits and concurrent task quotas. Validate finite nonnegative costs at every trust boundary. Distinguish estimated costs from measured charges; reserve resources before bounded work and reconcile consumption without increasing entitlement through negative or duplicated charges. Child tasks receive explicitly reserved sub-budgets, with unused capacity released only by the owning budget ledger. Quotas and policy ceilings cannot be replenished by ordinary reasoning.

| Execution profile | Purpose | Required limits |
| :--- | :--- | :--- |
| Reflex | Previously validated low-latency associations/habits | Strict bounded work, fresh context, applicable authority |
| Routine | Retrieval, skill invocation and ordinary symbolic inference | Explicit fuel, query and time limits |
| Deliberative | Multi-hypothesis search, planning, counterfactuals | Bounded expansion, preemption and checkpoint policy |
| Consolidation | Skill validation, memory revision and causal analysis | Separate quota, priority and commit-gated outputs |

Profiles are configurations of one cognitive system, not separate cognitive engines. A scheduler MUST enforce cancellation, deadline and fairness at declared safe points. A native operation must have a bounded input/work contract or run behind a terminable execution boundary. For uninterruptible code, do not promise immediate cancellation. Define how paused tasks serialize continuation, input revision, remaining budget and pending effects. On resume, revalidate dependencies, authority, preconditions and relevant changes; do not redispatch uncertain effects (ADR 012). Record durable prospective commitments where needed, using existing goal/intervention structures before adding new nodes.

### 3.3 Outcome-driven strategy learning

Use verified outcome evidence to estimate strategy reliability and cost by task/context. Track calibration, failures, abstention quality and confidence intervals. Compare strategies under matched resource budgets, guard against confounding by task difficulty, and avoid counting repeated or dependent outcomes as independent successes. Learned selection policies must be versioned, bounded and testable; activate policy changes through the existing governed learning lifecycle. Human feedback influences estimates under ADR 010 provenance and trust. Use an explicit deterministic or seeded tie-break and record the decision profile for replay. Explore safely with a limited exploration budget; never use real-world hazardous actions as unapproved strategy experiments.

### 3.4 SNN and native substrate contract

Classify SNN outputs as sensory/associative/reflex/credit signals and retain their version, calibration and evidence links. Reflex proposals and vetoes enter the same normative decision path as symbolic reasoning; a reflex cannot authorize an effect or weaken an established constraint. SNN coincidence generates causal candidates under ADR 014. Bound all auxiliary traces, learned tables and secondary caches by explicit lifetime/retention policies; distinguish exact durable learned sufficient statistics from evictable accelerators. Eviction must not silently erase authoritative knowledge. Persist required learned weights/parameters with a versioned model contract and governed writes; transient activations are replay-captured, deterministically regenerated or explicitly outside the declared comparison profile.

Use typed native/Python contracts with ABI/capability version checks, input validation, output/error semantics, canonical encoding, deterministic tie breaking and numeric tolerances where justified. Native availability alone does not prove compatibility. Fail safely or fall back to an equivalent validated path on mismatch. Record native execution profile, RNG and tolerance in receipts when relevant. No semantic differences may authorize an otherwise forbidden effect. Move domain-specific evaluators into plugins or learned priors in accordance with the existing purity policy. Measure native/SNN value before expanding code.

```mermaid
flowchart LR
    G[Goal and current belief revision] --> M[Existing executive / meta policy]
    M --> B[Budget reservation]
    B --> R[Selected reasoning profile]
    R --> V[Kernel verification and evidence]
    V --> O[Outcome and measured cost]
    O --> M
    O --> L[Governed policy update]
    L --> M
```

## 4. Alternatives Considered

| Alternative | Disposition |
| :--- | :--- |
| Fixed operator order and a single global fuel counter | Insufficient for heterogeneous tasks and resource types. |
| Independent neural executive with private persistent state | Rejected: conflicts with Pure-HCIR governance. |
| Unbounded reflective search until certainty | Rejected: unsafe and operationally infeasible. |
| Extend the existing executive, budgets and substrate contracts | Selected; evaluate benefit against fixed profiles. |

## 5. Consequences & Compatibility

Instrumentation and policy selection add overhead. Keep fast paths cheap, sample expensive diagnostics, and enforce bounded trace retention. Legacy operators may run with conservative adapters until their costs/evidence contracts are verified; do not label heuristic scores calibrated. Initial default strategy can remain existing behavior until independent tests establish improvement. Migrate SNN/native state only with explicit version/restore rules; do not invent missing historical weights. Preserve the current ISA and plugin boundary.

## 6. Rollout (`R0`–`R4`)

| Phase | Scope | Likely integration points |
| :--- | :--- | :--- |
| R0 | Inventory self-model, executive, scheduler, operators and native/SNN wiring | runtime/bootstrap, HCIR kernel, world, reasoning, SNN |
| R1 | Nonnegative accounting, reservations, quotas, cancellation and continuation | `context.py`, `workspace.py`, kernel scheduler, VM, planning |
| R2 | Decision evidence, strategy cost/reliability and stopping contract | reasoning operators, Meta workspace, existing executive/curiosity |
| R3 | Bounded SNN/native state and ABI/semantic conformance | `snn/`, `native_adapter.py`, `native/registry.py`, Rust ALUs |
| R4 | Governed learned strategy selection and independent matched-budget ablations | feedback, learning, benchmark suites |

## 7. Verification & Acceptance Criteria

- Reject negative/nonfinite charges; test nested reservations, duplicate accounting, exhausted resources, cancellation and concurrent quota/fairness. Verify no task gains budget from invalid input or strategy switching.
- Pause, restart and resume a task from a declared continuation; stale inputs, changed policy, expired authority and uncertain external effects cause revalidation or reconciliation, not silent execution.
- Test cache/state limits, long-running workload growth, SNN reset/restore and causal duplicate invariance. Measure total process RSS/native allocations, latency distributions and disk use.
- Run Python/Rust differential tests for deterministic tie breaks, canonical vectors, invalid inputs and declared floating tolerances. Compare policy decisions and safety invariants exactly where required.
- Under equal resource budgets, evaluate fixed-strategy versus adaptive selection on fresh mixed tasks. Report completion, cost, calibration, correct stopping/abstention, adverse outcomes and confidence intervals. Require demonstrated benefit without safety regression before enabling learned policy by default.
- Run architecture, VM, scheduler, SNN, native, replay and governance suites. Record actual baseline and measured results; no invented throughput or intelligence improvement claims.

## 8. Traceability & Open Questions

Primary: HB-008, HB-021, HB-030. Related: HB-010, HB-013, HB-015, HB-029, HB-031. Gaps: AG-08, AG-12, AG-04. Decide budget granularity, policy feature representation, fairness across long tasks, and native numerical profiles following the inventory. Existing self-model/neuromodulation may already cover parts of this proposal; extend and verify rather than duplicate.

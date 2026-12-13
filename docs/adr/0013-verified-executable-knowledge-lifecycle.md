# ADR 013: Verified Executable Knowledge Lifecycle

- **Status:** Proposed (not accepted or implemented)
- **Date:** 2026-12-11
- **Deciders:** HBLLM maintainers (approval pending)
- **Supersedes / Extends:** Extends [ADR 005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), [ADR 006](0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 009](0009-epistemic-usage-normative-governance-and-principal-authority.md), [ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md).
- **Dependencies:** [ADR 012](0012-verified-state-and-execution-evidence.md); coordinate evidence semantics with [ADR 014](0014-unified-belief-evidence-and-causal-semantics.md).
- **Audit baseline:** [`c36c7552`](https://github.com/HBLLM/hbllm-core/commit/c36c7552b47c844ab710bba6e11f8576ad6a0736) (`master`, 2026-12-07)

---

## 1. Context & Problem Statement

HBLLM has an existing 12-opcode VM, bounded registers/call stack, executable `SkillNode`s, anti-unification, MDL and wake/sleep consolidation. The aim is to make acquired executable knowledge valid, transferable and governed, not to add a parallel learning engine.

The static verifier uses textual prefixes rather than control-flow paths and misses parameter-only changes (`hbllm/hcir/stream_verifier.py:30–92`, `hbllm/hcir/kernel/verification.py:478–524`). Duplicate labels collapse in `CallFrame`. The receipt-to-skill compiler filters instructions and adds instructions without preserving every branch/return relationship (`hbllm/hcir/learning_loop.py:34–105`). Capability names alone do not identify a successful program. Consolidation counts support using pairwise candidates, updates local promoted skills, and ignores durable commit outcomes (`hbllm/hcir/skills/library_learner.py:731–880`). Persistent supersession checks metadata presence, not the replacement itself (`hbllm/hcir/kernel/governance/constitutional_verifier.py:278–308`).

These source observations motivate an executable knowledge contract. Reproduce defects and verify existing integration protections before modification.

## 2. Decision Drivers

- Preserve homoiconicity, existing ISA and domain-independent learning.
- Separate structural correctness, semantic correctness, empirical usefulness and permission to execute.
- Prevent compression, duplicated experience or a rejected commit from masquerading as learned knowledge.
- Keep runtime/verification work bounded and retain prior validated skills.

## 3. Decision — Verified Skill Contracts and Governed Lifecycle

### 3.1 Effective-program verification

Extend `verify_stream`/`SchemaVerifier` and the existing interpreter. A common typed analysis view of ISA v2 MUST validate the effective executable node after applying transaction changes, including parameters, signatures, stream, applicability and declared effects. A parameter-only change must revalidate its existing program. Reject duplicate labels, invalid targets, inconsistent branch specifications and invalid register/operand references. Preserve explicit register initialization distinct from a bound null value.

Construct a control-flow graph (CFG) over reachable instructions, including success/error edges and calls/returns. Forward definite-assignment dataflow intersects bound registers at joins, treats parameter slots as initial assignments and computes a fixed point for loops. Model only opcode-defined binding behavior; an arbitrary `bind` key does not prove assignment. Verify all register reads, or document and enforce a runtime guard for genuinely dynamic values. Dynamic calls and capability dispatch remain checked at runtime against target version, signature, permissions and limits. Bound stream size, CFG work, recursion, fuel and query size; avoid quadratic prefix rescans. Do not claim general program termination or arbitrary semantic equivalence.

### 3.2 Skill contract

Map the following logical contract onto existing `SkillNode` fields, canonical digests and provenance. Add fields only where equivalent representations do not exist.

```yaml
skill_contract:
  identity: scoped-skill-id-and-version
  program_digest: versioned-semantic-digest
  parameters: typed-roles-and-required-defaults
  outputs: typed-return-contract
  applicability: grounded-context-and-preconditions
  expected_effects: symbolic-and-external-effect-contract
  limits: fuel-depth-time-memory-query-cardinality
  evidence: unique-experience-and-validation-references
  dependencies: ontology-rule-skill-and-policy-versions
  lifecycle: candidate-validated-active-superseded-retired
```

A skill proposes mutations and effects through ADRs 009–010 and ADR 012. Its contract grants no additional authority. Validate applicability at call time, recheck policy and dependencies, and compare outcome with the expected goal/effect. Failure, abstention and compensation must be distinguishable. A new skill cannot weaken inherited constraints.

### 3.3 Semantics-preserving compilation

`SkillCompiler`, stream sanitization, anti-unification, library rewriting and optimizer transformations MUST produce a validated output program. Remap absolute and labeled branches when instruction layout changes; preserve early returns, parameter/return bindings, effect ordering and call semantics. Reject transformations that cannot demonstrate the required preservation. Use bounded differential execution against representative and counterexample fixtures, with isolated effects and consistent initial state; for generalized programs, verify the promised contract rather than equality on every input. Do not reconstruct executable programs from a list of capabilities. When a source stream or sufficient verified trace is missing, retain non-executable evidence/candidate metadata only.

### 3.4 Learning and promotion lifecycle

```mermaid
flowchart LR
    E[Committed experience] --> C[Candidate]
    C --> S[Static verification]
    S --> T[Isolated semantic validation]
    T --> G[Governed promotion]
    G --> A[Active skill]
    A --> M[Monitor actual outcomes]
    M --> R[Revise or supersede]
    R --> C
    S -->|invalid| Q[Quarantine]
    T -->|failed| Q
```

Use existing wake/sleep learner and feedback paths. Candidate extraction may use MDL, anti-unification and verified corrections; compression is a search criterion, not proof of goal achievement. Compute support from distinct scoped experience identities that actually match the candidate; maintain separate training, validation and actual invocation counts. Duplicate receipts, repeated consolidation passes and pair multiplicity cannot fabricate additional support or update success posteriors. Human reward is separately recorded with provenance and trust (ADR 010); it does not turn unvalidated programs into verified skills. Candidate validation uses positive, negative, counterexample and held-out parameter/context instances under declared resources. High-impact skills additionally require policy-appropriate approval and effect-free validation before activation.

Promotion commits the validated contract and its evidence via the kernel. Activation occurs only after required durable acknowledgments; failed publication must not update active local library or report promotion. Persist a revision-keyed active index and rebuild it from authoritative state. Supersession must name and validate the specific replacement, its scope, contract, policy and dependency state; explicit retirement without replacement is governed by a distinct policy if allowed. Preserve lineage and historical references. In-flight calls bind the selected skill version and recheck safety revocations at effect boundaries. Revalidate or deactivate on relevant ontology, policy, evidence or dependency changes. Never delete historical receipts to erase failure.

## 4. Alternatives Considered

| Alternative | Disposition |
| :--- | :--- |
| Expand the opcode set to handle learning edge cases | Rejected absent a demonstrated semantic need. |
| Use compression score or successful receipt as sufficient proof | Rejected: neither establishes generalization or outcome correctness. |
| Formal proof of all arbitrary skill behavior before any execution | Rejected as an impractical blanket requirement; combine static analysis, runtime guards and evidence-qualified validation. |
| Extend existing verifier and wake/sleep pipeline with governed promotion | Selected. |

## 5. Consequences & Compatibility

Validation costs additional compute and may reduce apparent promotion rates; this is desirable when it removes invalid skills. Cache verification by exact program/signature/policy version, bound candidate queues and make validation interruptible. Migrate old programs through the new verifier; mark unverified legacy skills non-active until revalidated. Preserve known-good behavior and public skill identities where possible. Do not silently reinterpret old support statistics as unique samples. No new opcode, language model or domain-specific learning engine is authorized by this ADR.

## 6. Rollout (`K0`–`K4`)

| Phase | Scope | Likely integration points |
| :--- | :--- | :--- |
| K0 | Reproduce verifier, compiler and promotion defects; inventory existing contracts | `tests/unit/hcir/test_stream_verifier.py`, skill/architecture tests |
| K1 | CFG, bounded analysis, effective-node validation, runtime guards | `stream_verifier.py`, `registers.py`, `kernel/verification.py`, interpreter |
| K2 | Contract schema and transformation validation | `bytecode.py`, `compiler.py`, `optimizer.py`, `learning_loop.py`, `skills/library_learner.py` |
| K3 | Unique experience support, validation and commit-gated activation | learner, receipt store, workspace tiers, feedback |
| K4 | Revalidation, supersession, monitoring and cross-domain evidence | constitutional verifier, skill lifecycle, independent evaluation |

## 7. Verification & Acceptance Criteria

- Reject skipped binds, one-arm binds, invalid labels/targets, duplicate labels, invalid parameter edits and out-of-contract calls. Accept valid loops, joins, nested calls and legitimate bound nulls. Enforce verifier work bounds on large RETURN-heavy streams.
- Compare original/rewritten programs on controlled fixtures, including early return, changed program counters and failed syscalls. Missing trace/source cannot produce an active executable macro.
- Inject tier commit rejection and restart; no phantom promotion or executable cache entry. Supersession without valid replacement fails according to policy.
- Replay duplicate experience and consolidation passes; unique support and invocation success counts do not increase. Failed validation cannot be promoted as successful learning.
- Evaluate held-out structural transfer, negative transfer, sample efficiency, retention of old skills and resource cost; use independent outcome oracles and compare to no-learning/ungeneralized baselines. Set numeric targets after baseline, not on disclosed holdout.
- Run verifier, skill/compiler, governance, replay and architecture suites with Pure-HCIR no-LLM enforcement. Publish actual results.

## 8. Traceability & Open Questions

Primary: HB-001, HB-002, HB-007, HB-009, HB-015, HB-022–025. Dependencies: HB-005, HB-006, HB-010, HB-014, HB-024, HB-037. Gaps: AG-02, AG-07, AG-04. Determine which lifecycle states and dependency fields are already represented by existing nodes, and how much semantic validation is required by each risk class. The proposal does not assert absence of existing lifecycle or verification features elsewhere.

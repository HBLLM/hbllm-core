# ADR 012: Verified State and Execution Evidence

- **Status:** Proposed (not accepted or implemented)
- **Date:** 2026-12-11
- **Deciders:** HBLLM maintainers (approval pending)
- **Supersedes / Extends:** Extends [ADR 004](0004-pure-hcir-cognitive-os.md), [ADR 007](0007-canonical-hcir-textual-representation.md), [ADR 008](0008-large-scale-out-of-core-io-and-verified-cognition.md), [ADR 009](0009-epistemic-usage-normative-governance-and-principal-authority.md) and [ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md).
- **Dependencies:** Existing ADRs 004–011; foundational for ADRs 013–018.
- **Audit baseline:** [`c36c7552`](https://github.com/HBLLM/hbllm-core/commit/c36c7552b47c844ab710bba6e11f8576ad6a0736) (`master`, 2026-12-07)

---

## 1. Context & Problem Statement

Pure-HCIR establishes a governed graph and event-sourced execution substrate. Nevertheless, the source review identifies paths where a commit, certificate, replay match or projection update can be reported without the evidence necessary to establish that guarantee. The issue is contract coherence, not a missing graph database or cognitive engine.

- The replay debugger discards the execution result and logs a match based on the original receipt; the default REPLAY policy rejects graph mutations (`hbllm/hcir/replay_debugger.py:85–147`, `hbllm/hcir/kernel/verification.py:667–691`).
- Receipts are mutable and their shortened checksum omits outputs, verification results and transaction order (`hbllm/hcir/receipt.py:36–143`). The interpreter can fall back from observed capabilities to the declared instruction list (`hbllm/hcir/interpreter.py:1283–1320`).
- The transaction manager has a durable batch and undo mechanism, but interruption, rollback failure and post-commit publication require additional integration tests. The envelope is annotated at the commit boundary rather than establishing authority by itself (`hbllm/hcir/kernel/transaction_manager.py:345–474`, `hbllm/hcir/kernel/transaction_manager.py:493–569`).
- Learned skills, corpus indexes and world projections may diverge from durable HCIR. Canonical Rust graph hashing uses delimiter framing that needs an unambiguous versioned encoding (`rust/hcir_graph/src/hash.rs:50–99`). External-effect identity binding needs validation (`hbllm/hcir/grounding/actions/gateway.py:98–194`).

This proposal is based on a partial static audit, not independently reproduced runtime failures. Confirm reachability and existing safeguards before implementation.

## 2. Decision Drivers

- Preserve Pure-HCIR state ownership, existing ISA v2, canonical codec and normative hierarchy.
- Make commit, replay and execution evidence precise, recoverable and independently verifiable.
- Treat real-world effects as distinct from graph mutations; never imply that graph rollback reverses reality.
- Keep CPU-first operation, bounded storage and compatible native execution.

## 3. Decision — Single Authoritative State and Verifiable Execution Evidence

### 3.1 State ownership and mutation

Classify each mutable component as authoritative governed HCIR, execution-local transient state, rebuildable projection, or external state. Inventory owner, writer, tenant/principal/world scope, revision, lifetime, recovery, and invalidation. Durable cognitive knowledge MUST be committed via the existing kernel pipeline. A cached or proposed node MUST NOT become an active belief, skill or constraint before its authoritative commit is acknowledged.

Use a committed revision or generation as the projection watermark. Readers declare the minimum required revision and either rebuild, wait within budget, or report staleness; they do not silently read obsolete safety-critical state. Retraction, supersession and schema changes invalidate dependent projections. Multi-tier publication uses one authoritative durable commit and rebuildable views where possible; otherwise specify recoverable staged publication with explicit failure states. ADR 014 owns the epistemic dependency model; ADR 017 owns cross-process coordination.

### 3.2 Commit contract

The kernel derives identity and grants from authenticated execution context, not self-declared author or metadata. The envelope is bound to the exact transaction, tenant, branch, principal, relevant policy/version and applicable grants. Preserve ADR 009 monotonicity and ADR 010 interventions. Do not broaden privileges for repair, migration or replay. Policy configuration is immutable to ordinary callers.

The transaction manager verifies the effective proposal, applies graph/event changes and establishes a single declared durable commit point. Commit acknowledgment is emitted only after that point. Pre-commit interruption restores all touched state; a rollback failure marks the workspace unhealthy and forces reconciliation from the authoritative journal before further cognition. Post-commit projection or notification failure is a recoverable publication failure, not a rejected transaction. Repeated submission of the same scoped transaction identity must be idempotent or explicitly rejected; a conflicting payload with that identity must fail.

### 3.3 Canonical receipts and digest domains

Extend existing `ExecutionReceipt`, `ReceiptStore`, `.hcir` codec and graph hashing; do not create a competing certificate subsystem. Separate semantic program identity (ignoring nonsemantic IDs), exact execution input identity (including resource-affecting fields), state digest, and receipt digest. Canonical serialization MUST be typed, length-framed or otherwise provably unambiguous, versioned, deterministic and shared by Python/Rust. Preserve order where order is meaningful; document sorting of unordered collections. Reject unsupported/nonfinite values rather than hashing arbitrary `str()` output. Use a full versioned digest such as BLAKE3 or SHA-256; use an authenticated signature/MAC separately when required by trust model.

Logical receipt fields (map to existing types before extending): tenant/principal and execution IDs; initial/final state revisions and digests; exact and semantic program digests; policy, capability implementation, schema, native/ALU profiles; ordered transaction and capability attempts/outcomes; evidence and observation references; return/output digest; actual metrics, errors and termination status; clock/RNG/external-response references as needed for replay. Seal deep immutable values, return immutable views or copies, and disallow overwrite of sealed identities. Large outputs can be content-addressed with verified retrieval. Explicitly mark any missing historical inputs. Do not include credentials or raw sensitive payloads unnecessarily. Certificate integrity is not proof of correctness or authorization.

### 3.4 Replay semantics

| Mode                       | Contract                                                                                                                                                                                     |
| :------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| State reconstruction       | Fold committed events from a known snapshot and compare canonical state.                                                                                                                     |
| Cognitive execution replay | Re-execute the recorded program from its recorded input state using captured or controlled nondeterminism; compare declared outputs, decisions, ordered transaction effects and final state. |
| Effect-outcome replay      | Use recorded/simulated external outcomes; never dispatch real effects.                                                                                                                       |

Separate read-only historical inspection from mutable disposable replay execution. Preserve default live protections; a scoped replay authority may mutate only its isolated graph. Resolver, event bus, scheduler, clock, RNG and services must be isolated or mediated. Never connect replay or simulation to live actuators or live-authoritative tier writes. Return `MATCHED`, `DIVERGED`, `PAUSED`, or `UNVERIFIABLE` with mismatch details and comparison profile; no success based solely on the expected receipt. Missing input snapshot or recorded response is unverifiable. Tolerances may be declared only for validated numeric semantics; exact state invariants remain exact.

### 3.5 External effects

Reuse `ActionValidationGateway`, capability resolver, command dispatcher and intervention service. Persist a scoped action intent before dispatch, binding principal, payload digest, target identity, expected outcome, authorization/policy version, relevant state revision, expiry, and idempotency key. Recheck policy, preconditions and expiry at dispatch. A durable lifecycle distinguishes proposed, authorized, dispatched, reported, verified, failed, cancelled and uncertain/reconciliation-required. A reported success is not independently verified success; empty expected outcomes cannot imply verification of an effect that was never checked. Bind receipts and observations to the same intent and execution identity. Uncertain outcomes are reconciled, not automatically repeated; exactly-once effect delivery is not promised for external systems without the necessary protocol.

```mermaid
flowchart LR
    P[Proposal] --> V[Kernel verification]
    V --> C[(Durable commit)]
    C --> A[Acknowledgment]
    C --> I[Rebuildable projection]
    C --> O[Durable authorized intent]
    O --> E[Live effect gateway]
    E --> R[Receipt and observed outcome]
    R --> V
    C --> H[Isolated replay]
    H --> F[Recorded or simulated responses]
```

## 4. Alternatives Considered

| Alternative                                              | Disposition                                                                              |
| :------------------------------------------------------- | :--------------------------------------------------------------------------------------- |
| Keep best-effort caches and logging-only replay          | Rejected: cannot establish durable cognitive integrity.                                  |
| Replace HCIR with a new state engine                     | Rejected: violates the existing architecture and adds migration risk.                    |
| Treat every transient VM register as durable             | Rejected: excessive overhead; preserve only replay-relevant inputs and sufficient state. |
| Extend existing transaction, codec and receipt contracts | Selected: smallest coherent change.                                                      |

## 5. Consequences & Compatibility

Stronger recovery and auditing require storage, hashing and migration work. Bound receipt retention, external content references and projection lag. Use versioned readers for legacy event/receipt digests; never silently reinterpret old hashes under a new encoding or claim a historical receipt is complete. Migrate with dual-read verification and explicit schema versions. A failed integrity check blocks affected operations rather than disabling governance. Preserve old public interfaces with adapters where safe; document any deliberately incompatible security fix.

## 6. Rollout (`V0`–`V4`)

| Phase | Scope                                                                   | Likely integration points                                                                            |
| :---- | :---------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------- |
| V0    | Baseline, state inventory, threat/failure model and regression fixtures | composition root, transaction and architecture tests                                                 |
| V1    | Commit acknowledgment, authority binding, repair and revision semantics | `kernel/transaction_manager.py`, `transaction_envelope.py`, `verification.py`, governance, snapshots |
| V2    | Canonical digests and sealed evidence                                   | `receipt.py`, `bytecode.py`, `sexpr*`, `native_adapter.py`, Rust graph hash                          |
| V3    | Historical replay and branch/service isolation                          | `replay_debugger.py`, `interpreter.py`, `workspace.py`, kernel resolver/scheduler                    |
| V4    | Durable effects and projection recovery                                 | action gateway, ADR 010 interventions, corpus/skill/world projections                                |

## 7. Verification & Acceptance Criteria

- Fault-inject before/after apply, snapshot, journal commit and publication; verify acknowledged/recovered authoritative digest, rollback and quarantine behavior.
- Test envelope/principal/tenant mismatch, forged grant, policy mutation and speculative/replay isolation. ADR 009/010 protections remain in force.
- Verify canonical vectors with delimiter-containing strings, Unicode, ordered transaction lists, numeric boundaries and exact versus semantic program identity in both languages. Any included field change changes the appropriate digest.
- Confirm receipt immutability, actual invocation recording, failure/partial results and duplicate identity policy.
- Replay a mutating historical skill from its actual input snapshot; detect output/state/transaction divergence, pause and missing-data cases. Assert zero real effect invocations in replay and simulation.
- Crash between intent, dispatch and outcome against a mock actuator; resolve duplicate, stale and uncertain outcomes without claiming rollback of reality.
- Run existing kernel, architecture, storage, native parity and integration suites; publish tested commit, environment, seeds and limits. No claim of completion until these gates pass.

## 8. Traceability & Open Questions

Primary audit items: HB-003–006, HB-010–014, HB-017, HB-031, HB-035. Cross-cutting: HB-018, HB-024, HB-026, HB-037, HB-038. Architecture gaps: AG-01, AG-03 and AG-04 (evaluation). ADR 013 owns skill semantics, ADR 014 belief validity, ADR 017 distributed trust.

Decide the exact durable event/receipt retention policy, replay numeric profiles, and multi-tier authoritative layout after inventory. This ADR specifies guarantees, not mandatory new class names or a new storage engine. Verify all risks against the target revision and existing ADRs before coding.

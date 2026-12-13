# ADR 017: Concurrent and Federated Trust Boundaries

- **Status:** Proposed (not accepted or implemented)
- **Date:** 2026-12-11
- **Deciders:** HBLLM maintainers (approval pending)
- **Supersedes / Extends:** Extends [ADR 002](0002-operational-architecture-and-governance.md), [ADR 004](0004-pure-hcir-cognitive-os.md), [ADR 007](0007-canonical-hcir-textual-representation.md), [ADR 008](0008-large-scale-out-of-core-io-and-verified-cognition.md), [ADR 009](0009-epistemic-usage-normative-governance-and-principal-authority.md), [ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md).
- **Dependencies:** [ADR 012](0012-verified-state-and-execution-evidence.md) for state/effects; coordinate knowledge import with [ADR 013](0013-verified-executable-knowledge-lifecycle.md) and [ADR 014](0014-unified-belief-evidence-and-causal-semantics.md), quotas with [ADR 015](0015-resource-bounded-reflective-cognition.md). Production threat modeling can begin in parallel.
- **Audit baseline:** [`c36c7552`](https://github.com/HBLLM/hbllm-core/commit/c36c7552b47c844ab710bba6e11f8576ad6a0736) (`master`, 2026-12-07)

---

## 1. Context & Problem Statement

HBLLM already has per-tenant runtime registry, RBAC, node signing, message-bus trust checks, SQLite/PostgreSQL stores, sandboxing and federated mechanisms. The current documented remaining work explicitly calls for real PostgreSQL integration and multi-replica readiness ([`docs/architecture/remaining-work.md`](../architecture/remaining-work.md#2-prioritized-remaining-work)). A local single-process correctness argument is not a proof of distributed consistency or hostile-plugin isolation.

The inspected sandbox relies on Python audit hooks and best-effort resource limits (`hbllm/hcir/kernel/capability_sandboxing.py:455–597`). Unmapped HTTP route permissions pass through RBAC (`hbllm/serving/middleware/rbac.py:84–142`). Message trust includes source-name exceptions; registration verification takes a supplied owner public key (`hbllm/security/trust.py:29–98`, `hbllm/security/trust_chain.py:41–56`). PostgreSQL appends use process-local hash/sequence state and a local lock (`hbllm/hcir/stores/postgres_event_store.py:193–259`). These are integration risks; whether they are reachable vulnerabilities depends on ingress, deployment, authentication and other checks. Validate the complete production composition before making security claims.

## 2. Decision Drivers

- Maintain tenant, principal, device and knowledge-usage boundaries across HTTP, WS, bus, workers, plugins, stores and federation.
- Preserve one authoritative event history per logical HCIR stream during concurrent execution, failure and retry.
- Protect against untrusted inputs and define exactly what hostile code the sandbox is expected to contain.
- Share knowledge without sharing local authority, and make revocation, migration and network partitions explicit.
- Scale only after real integration tests establish the declared guarantees.

## 3. Decision — Authenticated Boundaries and Fenced Durable Coordination

### 3.1 Principal binding and ingress

Reuse ADR 009 `PrincipalContext`, trust tiers and scoped delegation. Every protected HTTP route, websocket, bus topic, internal service and capability invocation MUST have an explicit authorization policy or documented public classification. Default deny unclassified protected operations; maintain an explicit minimal public allowlist. Automatically inventory routes/methods and registered topics in CI, including newly introduced endpoints and protocol variants. Authenticate ingress before resolving tenant/world/session; derive identity from verified context, not body fields, display names or unverified message source strings. Bind tenant/principal and purpose to reads, mutations, streaming subscriptions, caches, external effects and background jobs. Enforce permissions at service/commit boundaries as well as middleware so alternate entrypoints cannot bypass governance.

Internal service identities require an authenticated local channel or a credential scoped to the operation. A reserved name alone conveys no trust. Pin owner/root trust to locally configured or securely enrolled keys; distinguish identity labels from cryptographic proof of possession. Registration and message envelopes bind issuer, subject, intended audience, tenant, message type, payload digest, nonce/identity, schema, expiry and key version where relevant. Verify signature and revocation at the appropriate boundary; use scoped replay protection with explicit retention and duplicate policy. Support key rotation, revocation and audit without accepting caller-supplied roots as independent proof. Do not trust unsigned remote messages solely because their source resembles a registered internal component. Review transport authentication and all privileged bypasses before removing or replacing compatibility paths.

### 3.2 Persistence concurrency and recovery

Use a declared logical event-stream identity including tenant and relevant workspace/world/tier. A stream has one authoritative ordered journal and head revision/digest. For the first multi-replica design, select a fenced single-writer lease per stream backed by the database or an equivalent strongly consistent coordinator. Within each database transaction, verify writer epoch/fence and expected stream revision, append the next ordered event(s), update the durable head and applicable outbox/idempotency records, and commit before acknowledgment. An expired or stale worker cannot append even if it retains a local lock or cached head. Readers refresh to a declared revision; do not rely on process-local chain state as cross-replica authority. Alternatively, maintainers may select database-serialized multi-writer append if measured need justifies it and the same invariants are demonstrated before enabling deployment. Do not support both write modes by default.

Use stream-scoped uniqueness, transaction identities and payload digests; retries with the same identity are idempotent or rejected explicitly, and conflicting reuse fails. Coordinate event compaction, snapshots and projections with active readers/writers and stream versions. Recovery validates integrity, reconstructs committed state, fences obsolete writers and reconciles incomplete publications. Event integrity digests are not equivalent to authenticated storage; choose HMAC/signing/key custody consistent with the threat model. Do not silently repair corrupt or unverifiable history. Use live PostgreSQL integration rather than relying solely on fake connections. Keep SQLite single-writer and single-replica semantics explicit.

For external effects, use ADR 012 durable intent/outcome and reconciliation; an outbox transports authorized intent after commit, with consumer deduplication/inbox where necessary. Delivery may be at least once. Do not claim exactly-once behavior for services that cannot support it. Preserve uncertain outcomes through failover and prevent stale owners from initiating new effects.

### 3.3 Plugin and native isolation

Document threat classes: trusted in-process core/native computation; trusted but faulty plugins; untrusted data; and hostile executable plugins. Python audit hooks are defense in depth, not proof of a hostile-code sandbox. If hostile plugins are supported, use an OS-backed isolated worker with least privilege, scoped IPC, environment/credential isolation, explicit read/write/network/actuator capabilities, filesystem/process boundaries, and enforceable CPU/memory/time limits appropriate to supported platforms. Fail closed when required controls cannot be established; do not downgrade silently to in-process execution. For trusted native modules, validate ABI, inputs and bounds under ADR 015; process-isolate where fault containment is required. Validate IPC messages as data with strict schemas and bounds; never accept executable deserialization from untrusted peers. Audit permission grants, revocation and resource limit enforcement. Unsupported isolation configurations must be explicit and disabled for hostile execution.

### 3.4 Federated cognitive knowledge and conflict policy

Federation exchanges signed, scoped proposals with schema/version, content digest, provenance, issuer, evidence usage, dependencies and validity/expiry. Remote graph state, skills, constraint nodes and confidence values are not local authorized truth by default. Validate signatures, trust tier, access/usage policy, compatibility, evidence identity and local normative constraints before adoption. Preserve origin and dependency chains, deduplicate by scoped content/event identity, and import executable skills as candidates requiring ADR 013 validation. Do not import remote delegation or weaken local Tier-0/1 constraints. Accept retractions/revocations through authenticated governed updates and invalidate derived knowledge under ADR 014.

During partitions, local cognition may continue with explicitly valid local knowledge and permitted actions; remote writes are proposals, not conflicting mutations of the same authoritative stream. Define conflict resolution per data type: immutable evidence deduplication, competing belief hypotheses, versioned skill proposals and governed human resolution for incompatible goals/constraints. Avoid last-write-wins for safety policy or epistemic truth. Replicate only authorized data, enforce retention/deletion constraints and distinguish local deletion from remote revocation propagation. Preserve a record of uncertain delivery or unavailable peers without inventing consensus.

```mermaid
flowchart LR
    U[Authenticated ingress] --> P[Scoped principal / policy]
    P --> W[Fenced stream writer]
    W --> D[(Durable stream head and events)]
    D --> I[Revisioned readers and projections]
    D --> O[Durable effect outbox]
    O --> X[Authorized effect worker]
    F[Signed remote proposal] --> Q[Local evidence / skill validation]
    Q --> P
    X --> W
```

## 4. Alternatives Considered

| Alternative | Disposition |
| :--- | :--- |
| Share one local event-store object/lock across replicas | Rejected: does not provide cross-process coordination. |
| Enable unconstrained multi-writer eventual consistency for authoritative cognitive state | Rejected for governed ordered streams. |
| Fenced single writer per stream, database-validated head | Selected initial production contract; later compare serialized multi-writer if needed. |
| Trust peer registration or internal names without authenticated binding | Rejected for untrusted ingress. |
| Treat Python audit hooks as full hostile-code isolation | Rejected; use suitable confinement or restrict plugin trust class. |

## 5. Consequences & Compatibility

Fencing and database coordination add latency and failover complexity. Stream-level isolation permits different tenants/streams to operate concurrently while maintaining ordering within a stream. Require migration of stream identifiers, event head and idempotency state; verify old chain integrity before migration, version hash schemes, and avoid inventing missing authentication guarantees. Rotate keys and update legacy internal services through explicit compatibility phases; insecure paths cannot remain enabled by default in production. Existing single-node deployment remains supported. Keep production Helm defaults at one replica until real multi-process tests, failure recovery and rollback procedures pass; do not change deployment defaults solely because PostgreSQL is configured. Resolve existing Redis/bus configuration and live-store TODOs as part of deployment readiness, not a duplicate service.

## 6. Rollout (`T0`–`T4`)

| Phase | Scope | Likely integration points |
| :--- | :--- | :--- |
| T0 | Threat model, route/topic/tenant inventory, DB and deployment baseline | serving, security, network, Helm, CI |
| T1 | Principal binding, explicit authorization, trust roots and replay/revocation | `serving/middleware/rbac.py`, `security/trust.py`, `trust_chain.py`, ingress gateways |
| T2 | Stream fencing, DB transactional head, idempotency and recovery | `stores/postgres_event_store.py`, `sqlite_event_store.py`, cognitive registry, kernel transaction manager |
| T3 | Plugin threat-class enforcement, effect workers, signed federated proposals | capability sandbox/resolver, network registry/bus, kernel governance, learning/epistemics |
| T4 | Real multi-process database/deployment qualification, failure drills, rollout controls | live PostgreSQL CI, Helm, metrics, backup/restore and independent tests |

## 7. Verification & Acceptance Criteria

- Enumerate every registered HTTP method/route, websocket and bus topic; exercise a role/tenant/principal matrix and verify unauthorized reads/writes/subscriptions/effects fail. Include newly registered routes and direct service calls. No cross-tenant leakage in caches, logs or streams.
- Test identity mismatch, unsigned remote messages, wrong trust anchor, stale/revoked key, duplicate/expired envelopes and local service authentication using controlled fixtures. Preserve intended internal service behavior without permissive remote exceptions.
- Run two or more independent processes against real PostgreSQL: concurrent proposals, stale writer/fence, crash before/after commit, retry, compaction/snapshot races and failover. Assert one valid ordered stream, no false acknowledgments, idempotent retry policy and recoverable projections.
- Verify supported isolation profiles with controlled boundary/resource tests; required controls failing to install must deny hostile execution. No credentials or unauthorized resources available to isolated workers. Publish scope/limitations rather than claiming untested security guarantees.
- Verify signed proposal import, duplicate evidence, incompatible schemas, partition/reconnection, revocation/retraction, conflict preservation and skill validation. Remote proposals cannot acquire local authority or alter protected normative tiers.
- Qualify real deployment with backup/restore, migration rollback, queue backlog and failover drills, memory/latency/load metrics and operational health. Maintain single-replica configuration until all mandatory gates pass; record commands, evidence and remaining risks.

## 8. Traceability & Open Questions

Primary: HB-016, HB-033, HB-034, HB-038. Related: HB-011, HB-012, HB-013, HB-017, HB-024, HB-026, HB-031, HB-035–037. Gaps: AG-13, AG-01, AG-03, AG-04. Decide exact database schema/lease implementation, supported OS confinement profiles, authenticated bus topology, retention and federation conflict rules after the threat-model inventory. The proposed ADR does not assert a confirmed exploit or production-ready distributed system.

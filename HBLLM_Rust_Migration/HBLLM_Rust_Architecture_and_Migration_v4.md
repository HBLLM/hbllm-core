# HBLLM | Rust architecture and migration handoff V4

24 December 2026 · [Implementation baseline 88842481](https://github.com/HBLLM/hbllm-core/tree/88842481e8c49f068f66d53cd32ee47e95a947ca) · feat/cognitive-contract-unification

## Decision for the local development agent

Begin M0 and the first native slice. Preserve HCIR as the portable representation, scoped workspace handles as the authority boundary, one transaction owner, one learning lifecycle and the temporary no-fallback Python adapter. V4 governs conflicting historical notes. Keep the existing codebase and migration inventory. No new parallel graph, event bus, learning service or model-specific runtime is needed.

The [V3 to V4 comparison](https://github.com/HBLLM/hbllm-core/compare/de622cea41d5bd6ba87a05d8fe132566641b636f...88842481e8c49f068f66d53cd32ee47e95a947ca) spans 19 commits, 10 modified paths and four additional static tests. Apply branch_delta, v3_delta and v4_delta in order over the frozen inventory. Recollect the live tests. The 3,600 original and eight additional function records are historical mapping obligations. CI errors remain outside this assessment.

**Release exception.** Keep CU-005 partial and hold unification merge sign-off until the stale-index case below passes. Development work in an isolated worktree can proceed. The 24 December unification re-audit reported three reproductions against the SQLite span store and disk-backed Python search index. It found stale search results with the correct canonical document. This handoff has not independently repeated that experiment. Do not infer data loss or a tenant leak.

### First three reviewable changes

1. **M0 · Evidence.** Verify four Git trees with check.sh, read repository instructions, freeze failing and passing fixtures, enumerate tenancy boundaries and capture a sanitized ordinary turn. Add the G20 barrier test to the actual adapter suite. Preserve the failure as an expected correction case. Record the baseline SHA, backend, storage profile, timing barriers and traces.
2. **M1 · Native kernel.** Isolate hcir_graph from bindings. Open authorized local and multi-tenant workspaces, import one existing HCIR package, apply a correction, reject a stale revision, roll back a branch and reopen in a fresh process. Include a source withdrawal with an independent surviving proof. Demonstrate domain calls with no tenant argument and deny revoked handles. Repeat via the thin adapter. An unavailable extension must fail explicitly.
3. **M1 · Derived state.** Connect the same transaction to durable pending work and a generation-checked search publication. Repeat the barrier test with independent processes, crash injection and two reopens. Compare receipts and indexes with a clean rebuild. Do not expand rollout to live devices or autonomous learning until the applicable safety and recovery gates pass.

All new contracts are decided now. Implement each gate in the wave in audit/acceptance_cases.tsv. G20–G24 belong in the first native milestone. Later waves can proceed independently where they do not depend on unfinished behavior. GPU kernels, distributed coordination implementations and research-scale training remain deferred.

## G20 · Publish derived state only for the current generation

[Recovery source](https://github.com/HBLLM/hbllm-core/blob/88842481e8c49f068f66d53cd32ee47e95a947ca/hbllm/serving/large_io_service.py#L524-L617) reads a manifest before later mutations. Queue cleanup alone cannot prevent an earlier worker writing into a reused index key.

- Bind the work ticket internally to partition, object incarnation, monotonic generation, input digest, transformation version and projection kind. For multi-input results use a consistent snapshot with a dependency vector or an equivalent validated commitment. Client revision labels are insufficient. A restore must fence pre-restore workers. Never wrap or reuse counters.
- Commit the source, tombstone or correction and its pending-work record together. Acknowledge separately whether a change is durable and whether each projection is ready. Write candidates privately under immutable generation-specific keys. A stale worker may discard only its own unreferenced staging data.
- Publish through a conditional pointer change that validates current authority, live source versions and the expected job in the same atomic boundary. With separate stores, make the candidate durable before changing the authoritative pointer. Protect readers using pinned snapshots and verify visibility at use. A process-local lock cannot protect multiple hosts.
- On stale tickets report superseded. On duplicate committed tickets return the existing receipt. On uncertainty retain or repair current pending work. Consumers must exclude stale results and expose incomplete coverage explicitly. Never treat an incomplete index as evidence that a fact is absent. Close the exact ticket only after confirming publication.
- Apply to document and collection indexes, graph and claim materializations, embedding caches, derived sensory features, skill consolidation and learned projections. Track deletion and restore independently of a reused external ID. Retain required erasure markers through backup recovery.

**Barrier test.** Force cleanup failure leaving r2 containing “replacement” pending. Pause worker A after reading r2 bytes and before writing. Through independent handle B publish r3 containing “sunflower” and verify retrieval. Resume A. Twice reopen the store and index. Expect r3 canonical, zero r2 hits, one r3 hit and no pending work after convergence. Repeat with reversed order, duplicate workers, multi-span collections, replacement followed by forget, permitted recreation, a second workspace using the same local ID, and termination immediately before and after the pointer swap. Use real stores. Mocks cannot close this gate. Run legacy and native backends separately.

## G21–G24 · Portable knowledge and reproducible change

### G21 · Identity, meaning and lifecycle

Extend existing HCIR types through versioned schemas. Keep symbol identity independent of spelling, language, tenant routing, local row number and current interpretation. Keep private resource addresses and policy metadata in protected envelopes. Preserve the original scope through every resolution. A merge records equivalence with evidence. A split creates successor IDs with scoped redirects and leaves ambiguous references unresolved. Preserve old receipts against their original snapshot. Test reversal without rewriting history.

| Kind | Required distinction |
|---|---|
| Observation and measurement | Source, calibrated value, units, uncertainty, time domain and frame |
| Delta and rate | Parent readings, signed change and elapsed interval. Missing is distinct from zero |
| Association and causal hypothesis | Correlation, proposed mechanism, interventions and confounders |
| Procedure and prediction | Executable preconditions versus a forecast with horizon and likelihood |
| Counterfactual and simulation | Assumptions and isolated branch. No direct live evidence or effects |
| Instruction, goal and constraint | Requested act, desired state and limit. None grants permission |
| Uncertainty and self-knowledge | Scope of missing evidence or measured capability, conditions, validity and recheck trigger |

Represent observations, hypotheses, validation results, admitted claims, applications and reevaluations as linked revisions. Reinforcement, correction, suspension and retirement are explicit decisions. No requirement that every observation become a rule. Store confidence separately from normative permission, support and validity. A successful execution does not by itself prove the causal explanation.

### G22 · Truth maintenance

Maintain reverse edges from versioned sources and rules to proofs, results, plans and skills. Distinguish alternative proofs from required premises within one proof. Preserve independent sources and group correlated copies. On correction, mark affected descendants unavailable for current decisions at commit, then recompute only the affected dependency closure in bounded batches. Recheck at use until materialized views catch up. Cycles need an external supporting premise. A cycle alone cannot establish a claim. Retraction of positive evidence does not assert its negation.

Fixture — observe flight and infer a bird. Add independent drone evidence and retract the bird classification. Keep flight, reevaluate inferred feathers and feeding, preserve any independently verified properties and invalidate stale plans. Withdraw the last supporting source, then replay the same withdrawal twice. Require stable state and no repeated promotion. Test a contradictory independent assertion, a cyclic rule, revoked visibility and a partially processed queue across restart.

### G23 · Compatibility

Version the semantic schema, codec, storage layout and capability ABI separately. Document supported reader/writer pairs and deterministic upgrades. Preserve unknown optional extensions losslessly where supported. Refuse edits that would discard them. Quarantine unknown required semantics. Never reinterpret a reused field silently. Keep original signed bytes and issue a new derivation receipt for conversions. Test old → new → supported export, interrupted migration, unsupported downgrade and restoration with pending jobs. Reject ambiguous normalization before allocation.

### G24 · Replay

Capture input commitments, event order, snapshots, schema and policy versions, accepted grants, logical clock, scheduling decisions, random algorithm and seeds, model and provider revisions, numerical mode and external receipts. Keep secrets outside replay packages. Replay in an isolated branch without issuing effects or reviving expired authority. Separate historical explanation from permission to execute now. Where deletion prevents reproduction return an explicit unavailable reason.

Compare exact canonical outputs for declared deterministic operations. Specify tolerance, units, metric and supported platform before approximate experiments. Compare discrete decisions exactly. A tolerance that changes admission or authorization is unacceptable. Shuffle concurrent arrivals while preserving recorded commit order and prove identical state after restart. Report the first divergent event and parents.

## G25–G30 · Learning, resources and deployment

### G25 · Retention and forgetting

Classify ephemeral buffers, raw experience, durable claims, derived caches, executable skills and audit records separately. Record the owner, retention trigger, purpose, expiration action and restore policy for each. Eviction frees capacity. Forgetting removes permitted access and propagates dependency changes. Correction revises meaning. Keep those operations distinct. Block use promptly, then purge eligible bytes and projections, checking backups, learned artifacts and replicas. Quarantine models whose affected contributions cannot be removed or reliably reconstructed. Do not claim erasure before verification. Test deletion during indexing, restart and backup restoration.

### G26 · Bootstrap contract

| Profile | Allowed starting material | Evidence required |
|---|---|---|
| Developmental | Declared mechanisms, safety invariants and signal codecs only. No target dictionary, pretrained semantic detector or answer-bearing assets | Manifest and negative scan, clean store, hidden glyph, sound and action mappings |
| Educated | Explicitly imported knowledge, models and resources with version, license, scope and provenance | Separate imported competence from improvement after exposure |
| Experienced | Authorized durable checkpoint, compatible configuration and lineage of the previous two sources of knowledge | Restore receipts, retained skills, replay consistency and interference tests |

Use one engine for all three. Profiles are independent of tenancy and execution mode. Include every bundled model, YAML rule, lexicon, code constant and generated asset in the mechanism-versus-knowledge review. Mark each as mechanism, imported, observed, inferred or learned with source and version. Keep exact arithmetic, validation and governance primitives explicit. Count no preloaded skill as acquired during a trial.

Run a staged curriculum with repeated unlabeled objects, sensor changes, actions and consequences, delayed labels, context-sensitive pronunciations, word composition and transfer to unseen combinations. Randomize teaching assignments after build. Separate training and evaluation sources by object, speaker and context. Compare frozen, shuffled and transfer-disabled controls under equal budgets. Publish rehearsal costs and retention. Require predeclared held-out success before removing a programmed domain rule.

### G27–G28 · Computation and resource limits

Define a small versioned provider contract for capability discovery, cost estimation, execution, cancellation and typed receipts. Include data layout, precision, supported shapes, deterministic properties and memory ceilings. Providers return values or proposals. The kernel retains authority over learning and writes. Establish a native CPU reference and an injected test provider first. Verify unsupported operations and device loss produce explicit outcomes. Never silently rerun a failed effect or switch to Python. Require workload evidence before adding CPU parallelism, GPU, embedded accelerators or remote execution.

Reserve per-operation and aggregate quotas for memory, graph expansion, queue depth, compute, deadlines and output size. Child operations inherit the remaining limits. Enforce fair scheduling across scoped workloads. Return partial results only with completeness metadata and a stable resumption point subject to fresh authorization. Reject unbounded recursion or exhausted budgets without corrupting durable state. Compare peak memory, latency distribution, throughput, cost and result quality against the frozen baseline on the same hardware.

### G29–G30 · Learning isolation and metacognition

Keep candidate rules, skills, learned parameters and associated indexes in a private experimental branch. Evaluate using independent receipts and negative controls. Revalidate all source generations, authority and budgets before promoting through the existing transaction manager. A stale candidate must be re-evaluated. Require one promotion per accepted revision and a reversible rollback that protects unrelated later changes. Never promote synthetic success as direct observation.

Track capability availability, confidence calibration, evidence coverage, ambiguity, conflict and missing modalities separately. A low score alone cannot diagnose the cause. For each condition choose a bounded response such as abstain, clarify, observe again or request a permitted verification. Record the selected reason, cost, expected information gain and stop condition. Measure error among answers, coverage, calibration, unnecessary questions and recovery after evidence returns. Repeated self-evaluation consumes the original budget.

## V4 verification and review packet

Use section 10 for commands. Fill all 30 architecture rows plus the 11 new acceptance_cases rows. Each new result needs an executable test identifier, exact invocation, expected and actual state, build revision and backend in the referenced proof file. Reuse a proof only where the covered rows are individually identified. Carry prior decisions forward only for matched immutable rows. Keep all changed paths and affected proofs open until rechecked.

The reference crate adds two single-process publication examples. They illustrate stale work and deletion followed by recreation. They cannot validate real storage, concurrency or recovery. Package checks cover file integrity and ledger structure only. Run Cargo tests and real adapter suites in a provisioned worktree. No compiled Rust or product behavior is certified by this handoff.

---

## Workspace authority carried forward from V3

Keep HCIR and existing workspace, transaction and admission owners. Apply the following boundaries during the first native slice.

**Decision.** Resolve identity once at trusted ingress. Supply narrowly scoped objects to code that reads or changes state. Keep computation independent of deployment mode. Use one cognitive implementation for personal, embedded, single organization, multi-tenant, distributed and federated operation.

| Owner | Responsibilities |
|---|---|
| Host and identity provider | Authenticate the caller. Resolve authorized membership from server-side policy. Treat requested workspace as a selector only. Reject missing, conflicting, expired, revoked or ambiguous authority. |
| Workspace factory | Bind tenant, workspace, principal, applicable world and branch, grant revision, allowed effects and expiry. Keep constructors private. Separate organization membership from access to each workspace. An individual may belong to several workspaces. |
| Turn and session | Own request, trace, session, idempotency, budget and cancellation. Pin one immutable resource view per turn. Carry the trusted envelope across the kernel boundary. Do not send it through every pure function. |
| Scoped providers | Resolve partition and applicable ACL internally. Expose only the required operations. Separate read, proposal, mutation, promotion and device dispatch. |
| Cognitive algorithms | Take domain values and small interfaces. No tenant parameter, global current tenant, movable thread-local authority, raw connection, unrestricted workspace factory or general service locator. |
| Transaction and device owners | Check current authority, effect type and generation at commit or handoff. Produce scoped receipts internally. Keep existing verification stages and ledger rules. |

### First implementation sequence

1. **M0.** Map every entrypoint to one verified acquisition path. For each capability declare its narrow ports. For each of the 16 existing state authorities complete workspace_ports.tsv. The port names are proposals. Reuse existing interfaces where suitable. Trace all callers, including Python wrappers, background jobs, scripts and device adapters. Inventory raw tenant arguments, defaults and ambient state separately.
2. **M1.** Create private grant issuance and workspace opening in the host. Bind graph reads and ontology transactions first. The host obtains a workspace, gives the resolver only a graph view and routes accepted changes through the scoped transaction owner. Bind an evidence resolver to the same grant and snapshot. Reject references from a different authority before lookup or mutation. Never accept a caller-created grant from a deserializer.
3. **M2–M4.** Move admission, memory, language, fusion, learning, reasoning, planning, math, world state and actions to the smallest applicable interface. Restrict dependency direction with crate visibility, manifest checks and compile-fail tests. The core cannot import concrete auth, storage, transport or Python crates. No domain method takes a tenant string or replacement all-purpose context. Keep typed identity at actual trust boundaries and in protected resource metadata.
4. **M5–M6.** Move services, remote workers, plugins, tooling and restore paths through the same host. Retire the transitional Python surface after equivalence tests. Require an explicit deployment profile. Local setup may provision an isolated durable identity on first launch without user configuration. Missing cloud configuration always fails closed. Never downgrade a failing cloud request to the local profile.

### Binding acceptance gates

**G13 · Identity selection.** A local installation can restart offline and reopen its private store. Embedded mode binds a provisioned device. Single-organization mode still enforces user permissions. For cloud access test two memberships, omitted workspace with ambiguity, unauthenticated calls, falsified selectors and inactive membership. Switching workspace opens a separate handle. Old tasks never change their target.

**G14 · API shape.** The host may open a workspace once. A retrieval function receives only a read interface. Pure operations such as matching and arithmetic need no authority argument. Require compile failures for a reader trying to write, an external module constructing a grant and a plugin accessing an unrestricted store. Never expose administrative interfaces to cognitive code. The example in reference/ demonstrates only private memory and structural claim checking. Host::open assumes preauthenticated identity, and Host::set_access is test administration. Production must bind authentication to the issued capability.

**G15 · Isolation.** Scope database queries and constraints, vector and lexical search, graph adjacency, caches, embeddings, media, snapshots, learned weights, negative results, telemetry, quotas and deduplication keys before retrieval or ranking. Key by the relevant partition, visibility and versions. Do not fragment intentionally shared resources by principal unless policy requires it. Reset pooled connection state. Run identical local IDs, labels, session IDs and requests across two tenants and two principals in one tenant. Check list, count, nearest-neighbor, cache hit, suggestions, exports, restore and absence errors. Require zero unauthorized observations or mutations. Keep private learning isolated from global models.

**G16 · Revocation.** Bind durable jobs to subject, target, purpose, version, budget and lease. Reauthorize on dequeue, resume, each stream delivery, publication and final action dispatch. Interleave grant withdrawal and regrant with these operations. Old handles must stay invalid. Use transaction fencing for local writes and durable reservation plus generation checks for device handoff. Stop unsent effects. Reconcile already handed-off effects without automatic redispatch. Revoke outstanding subscriptions and prevent retries from expanding authority.

**G17 · Knowledge exchange.** Keep semantic IDs and role structure independent of private resource keys. Associate ownership, access, lineage and purpose with authorized records and package envelopes. Keep legacy signed bytes unchanged. Share only explicitly published immutable packages or approved exports. Private additions form isolated overlays. A matching name grants neither identity equivalence nor permission. Test two private homonyms, a shared concept with different evidence, a revoked import and an export with inaccessible parents. Enforce restrictions throughout derivation and retraction.

**G18 · Legacy conversion.** Inventory and back up original tenant-bearing IDs. Build a reversible scoped alias map and preserve references, tombstones and old digest verification. Quarantine ambiguous ownership. Test collisions before switching readers. Compatibility wrappers may accept a historical tenant argument solely to compare against authenticated authority. Reject mismatch. Never fall back to a Python implementation. Restore on an isolated copy and verify access as both authorized and unauthorized principals.

**G19 · Concurrent and remote execution.** Run interleaved tasks across worker threads, cancellations, remote retries and restarts. Across processes use an authenticated, audience-bound, expiring delegation with replay controls and restricted purpose. Reopen local handles after verification. Reject broader scopes, expired messages and wrong audiences. Federated transfer requires separate export and import decisions. Demonstrate that each deployment profile runs identical pure cognitive fixtures.

### Branch reconciliation and agent evidence

The [v2 to v3 comparison](https://github.com/HBLLM/hbllm-core/compare/ea504dbd85a30c303ef39306d6da57a099036f97...de622cea41d5bd6ba87a05d8fe132566641b636f) spans three commits and eight modified paths. Device dispatch now calls a common pre-send check in all three paths. Large I/O includes restoration after late failure. Keep the G03 crash and visibility tests and G04 revocation race tests. Verify complete, partial and zero-effect recovery, replay authority and the changed plugin instrumentation. The new architecture test is tracked in new_tests.tsv. No product runtime execution is claimed.

Follow section 10 using a fresh copy of audit. Supply native_owner and proof for workspace_ports, v3_delta, v4_delta, acceptance_cases and all 30 architecture rows. Bind each port proof to its STATE work ID. Include interface signatures, positive and negative tests, expected and observed effects, process restart trace and scope redaction review. Preserve existing V3 progress by merging only matching immutable rows in a fresh copy, then revalidate changed paths. The structural checker cannot certify the evidence. First review requires a local and a multi-tenant graph turn, two isolated workspaces using identical symbol IDs, denial after revocation, and the original ontology replay and rollback tests.

## Prior revision evidence and continuing requirements

## 0. Re-audit and binding corrections · 23 December 2026

Historical v2 snapshot at ea504dbd. Keep d4fe5dc5 as the original inventory. The following historical comparison and runtime line numbers describe v2 only.

This is a static follow-up. The existing plan covers the intended direction. The running product still has Python execution owners, optional native paths and mandatory bindings in the ten existing crates. No product migration, fault injection or production release is certified here. Keep all previously open obligations, including live database, model and external verification work. Refer to current CU_FINDING_REGISTER.csv for revised notes, especially CU-005, CU-R07 and CU-R08. Reproduce branch-reported outcomes independently. Keep original source locations as historical identifiers and remap changed lines before porting.

### First changes to the development backlog

| Gate | Required implementation and regression |
|---|---|
| G01 · Portable symbols | Keep a single HCIR schema. Freeze fixtures in an independent reader before removing Python. Verify Rust → independent reader → Rust and reverse on the same bytes and meanings. Change labels and local IDs independently. Preserve identity across translations, repeated role order and cardinality, unknown vs false, conflicting evidence, units and schema upgrades. Reject lossy downgrade. The reference example uses one value per role and a Boolean polarity. Never use it as the full interchange model. Reject duplicates before map construction on single-valued roles. |
| G02 · Native ownership | Derive the reachable dependency graph per supported profile. Run standalone with no Python installed. Force extension absence, native errors, deadline, cancellation and overload through the wrapper. Require explicit failures with zero legacy invocations and zero duplicate effects. An unmigrated capability stays explicitly assigned to the old release until cutover. |
| G03 · P0 document publication | hbllm/serving/large_io_service.py lines 1170–1228 stages a validation ingest, deletes the stage, changes visibility, removes previous indexes, spans and claims, then performs a second ingest with additional dependencies. Failure after removal risks partial publication. Build immutable generations under private staging. Commit one scoped compare-and-swap of visibility, owner and generation after every store is ready. Readers pin that generation. Fence concurrent forget with a durable tombstone. Test failure at each store, second ingest, pointer swap, concurrent reader and restart. Require complete old or new state, no stage visibility, no forgotten data revival. |
| G04 · P0 device dispatch | hbllm/drivers/manager.py lines 63–97 make strict scope and durable ledger opt-in. Lines 760–786 recheck before async send. Lines 994–1027 and 1107–1137 reserve then call send_output without that separate check. Route all three paths through one dispatch owner. Live profiles require durable reservations, explicit authenticated scope and restored ownership or default denial after restart. Serialize revocation and handoff using a generation fence. Pause after reservation, revoke or reassign, then resume in each path. Expect zero sends and zero rewards. If delivery is uncertain, reconcile before retry. |
| G05 · Feedback | hbllm/drivers/cognitive_blackbox.py lines 1699–1716 condition the missing-record rejection on a token and a present bridge. hbllm/hcir/world/grounding/bridge.py lines 1322–1335 can infer a single pending intent. Require explicit intent, operation, scoped device generation and verified evidence for live learning. Test absent bridge, delayed result with only one different pending intent, duplicate result and mismatched source. Permit diagnostic observation only until verified. Check reward, rule strength and promotion counters remain unchanged. |
| G06 · Recovery | hbllm/hcir/kernel/executive_runtime.py lines 938–1019 now quarantine uncertainty. Preserve that improvement. Test conflicting events, missing batch numbers, late completion, duplicate commits, interrupted reconciliation and two restarts. Verify batch coverage against the durable transaction log before terminal status. No global rollback or second promotion. |
| G07 · Sensor and output semantics | Retain absolute samples alongside derived deltas. Bind both sample IDs, time interval, units, reference frame, calibration revision and uncertainty. For 20 → 23 over 2 seconds expect +3 and +1.5 per second in compatible units. Missing samples, clock reversal and incompatible calibration produce explicit invalid or unknown results. Test the same change at different baselines. For each supported output, record intent, rendering, transmission and independently observed effect as separate events. Never count self-generated echoes as corroboration. |
| G08 · Development | Introduce unfamiliar objects, sounds and gestures before words. Test delayed names, alternate scripts, varying pronunciations, unseen compositions and label permutations. Withhold target mappings from code, fixtures accessible at inference, generated assets and initial knowledge. Compare shuffled, frozen and no-transfer controls using section 7. Training success alone cannot justify removing a rule. |
| G09 · Data | Rehearse import, incremental catch-up, cutover, crash and rollback on isolated copies. Compare identities, typed edges, historical revisions, ACLs, tombstones and actual retrieval. Preserve deletion through backup restoration. No dual writer. |
| G10 · Coverage | Recollect parametrized tests, routes, generated handlers, Cargo features, CLI tools, operational jobs, plugin manifests and dynamically reached symbols. Diff against both inventories. Maintain a separate versioned additions ledger and prove no unexplained differences. Include actual collector outputs and signed review of exclusions in G10 proof. No branch-only report suffices. |
| G11 · Final retirement | Build, test, ship, restore and exercise each supported profile without Python, including build scripts, model preprocessing, plugins, packaging, migration tooling and recovery. Document external non-code assets separately. Python test-only dependencies must also be retired. |
| G12 · Tooling | Replace transitional ledger scripts with native validation and carry the negative controls into Cargo tests. For release require machine-readable result receipts bound to the tested revision, profile, input, specific requirement and evidence digest. Run independent replay. Block unverifiable, stale or unrelated evidence. |

### Package checks

Run section 10 with all four commits available. The optional clone argument to check.sh verifies all four Git trees using three overlays. The baseline keeps 3,600 static test records. new_tests.tsv adds eight functions across the overlays. Recollect actual test IDs on the implementation revision. discovery.tsv references the eight previously unchecked source tables by filename stem and one-based data row excluding the header. Its 51,680 rows include dependency and signal matches. They are review obligations, not distinct defects. Automate grouping where one proof lists the exact covered records.

Copy audit to a fresh progress directory as in section 10. Preserve all frozen columns and multiplicities. Use only these fields.

- inventory — fill target_symbol, acceptance_test and migration. Use PORTED, RETAINED, MERGED or RETIRED. Python files cannot be RETAINED at final sign-off. Record retirement decisions and absence tests.
- test-port — fill native_test and evidence.
- Four matrices/registers plus branch_delta, v3_delta, v4_delta, acceptance_cases, workspace_ports, new_tests, discovery and architecture — fill native_owner and proof. Use a named owner or decision reference of at least three characters.
- Every acceptance_test, evidence and proof field must point to a nonempty local text file such as proof/G04.txt within the progress directory. Use simple filenames without subdirectories. Include revision, record IDs, owner, command, expected and actual result, artifact digest and reviewer. Do not edit original discovery tables. Keep proof data sanitized.

The original checker accepted spaces and a duplicated test row. The replacement checks exact immutable records, common placeholders, dispositions and proof file presence. A synthetic complete ledger passed. Duplicated, blank, missing, altered, placeholder and missing-proof controls failed as intended. Run sh migration-check.sh audit to see the intentionally open baseline. A populated ledger can still contain irrelevant evidence. The script does not evaluate content, exercise HBLLM or certify release. Review G10 and G12 separately. The clone comparison and Cargo tests require a provisioned environment and were not run here.

---

## Historical audit and continuing architecture specification


23 December 2026 · Repository HBLLM/hbllm-core · [feat/cognitive-contract-unification at d4fe5dc5](https://github.com/HBLLM/hbllm-core/tree/d4fe5dc5292df42e1a864d7ba7efe75f7a71e785)

**Baseline** `d4fe5dc5292df42e1a864d7ba7efe75f7a71e785`. The branch report identifies `f425ebf8880033fbfae11054fa76f981134ec49d` as its functional revision. Use the full branch snapshot including its reports. This is a design and repository-wide static migration audit. Implementation status remains open. CI failures are excluded from the assessment by request.

## 1. Decision and first deliverable

Preserve HCIR as the public meaning and execution contract. Rust owns execution, storage, learning and eventually the entire application. USCR names the representation work inside HCIR. UDCL names the developmental learning behavior inside existing admission, learning and consolidation owners. Neither requires a second graph, transaction engine, learner, scheduler or rule language.

Start with **one standalone Rust executable that imports a real HCIR fixture, applies a scoped ontology correction, restarts, and proves the same observation through a thin Python adapter**. Include a rejected conflicting revision and a branch rollback. This crosses the boundaries most likely to undermine the migration. Ship no live actuator or unrestricted write path in that first experiment. Extend to one verified observation-to-response turn as soon as kernel parity exists.

The final application, build, administration, evaluation, data conversion and plugin host should work without Python. Existing Python tests may exercise Rust during transition. Migrated operations have one native implementation. An unavailable extension, unsupported input, timeout or divergence produces a typed failure. A separately launched legacy test process may supply reference observations. No production dispatch may call that process.

## 2. Evidence and coverage

The GitHub recursive tree reported no truncation. All 2,028 tracked file paths are in audit/inventory.tsv. The audit retrieved and matched 2,027 text files against their Git blob IDs. Only docs/assets/social_preview.png was inventoried by metadata alone. The prior file ledger differs from the current tree on its own blob ID. The inventory uses the live tree as authority.

| Scope | Measured at the pinned revision |
|---|---:|
| Python files across repository | 1,537 |
| Python in hbllm/ | 699 files, 314,936 physical lines |
| Rust | 44 files, 27,002 physical lines, 10 workspace members |
| Python in tests/ | 442 files, 3,600 statically named test functions/methods |
| Indexed declarations | 18,391 |
| Static Python import sites / targets | 16,135 |
| Python enum assignments | 1,967 |
| SQL table declaration matches | 85 |
| Route decorator candidates | 207 |
| Large literal collection review candidates in hbllm/ | 405 |

Python was parsed with AST. Rust declarations were extracted by pattern. Indexing covers module functions/classes and their immediate methods, plus selected Rust declarations. Imports omit runtime dispatch. The route count includes decorators without router prefix resolution. SQL matches may include repeated statements or tests. Static test names do not equal collected parametrized cases. Text scanning includes comments, documentation and defensive code. The analysis provides file coverage and targeted semantic review, not exhaustive human line review, runtime coverage or defect certification. No CI analysis or candidate builds are claimed.

### How to use the companion package

- inventory.tsv contains immutable path/blob identity, branch status and initial migration routing. groups.tsv summarizes 105 path-based groups. The owner and wave are assignments for triage. Split mixed files by responsibility. Host security checks are needed at R0 even where service cutover happens at R4.
- symbols.tsv and dependencies.tsv provide source anchors and import edges. Resolve relative names, decorators, registries, dynamic loading and cross-process calls with runtime traces before removing any symbol. Generate Rust public API and feature inventories with Cargo on the development machine.
- enum-values.tsv, sql-candidates.tsv, route-decorators.tsv and literal-candidates.tsv supply independent discovery lists. Compare them with actual schemas, production router registration and plugin manifests. review-signals.tsv lists possible fallback, bridge, DB, lexical, dynamic, scope and receipt sites. Classify every match as verified use, harmless, duplicate or change required.
- entrypoint_matrix.tsv, capability_contract_matrix.tsv, state_authority_matrix.tsv and finding_register.tsv preserve the branch's own rows with proposed work IDs and acceptance tasks. They are inherited records. Each needs source reconciliation. test-port.tsv is the initial regression mapping. OPEN means no migration evidence yet. Keep original rows. Track subsequent discoveries and generated cases in separate versioned ledgers under G10.
- reference/ contains six Rust tests for pure role validation, revision handling, private memory, revocation and publication. Run cargo test --manifest-path reference/Cargo.toml. The fixture is uncompiled here and assumes a single revision domain. Its in-memory lock, ID width and grant handling are illustrative.

## 3. Findings that determine the migration

Paths below are relative to the pinned tree. Priorities give the recommended order of work. A design gap does not establish a runtime incident.

| ID | Evidence and consequence | Required change and acceptance |
|---|---|---|
| A01 | Cargo.toml and every rust/*/Cargo.toml declare cdylib + rlib, mandatory PyO3 0.25 and default extension-module. Turning off default features alone leaves PyO3 in the dependency graph. | Move binding types, exceptions, Python arrays and module registration into optional boundary packages. Exercise native dependencies and binaries in a Python-free builder. |
| A02 | hbllm/native/registry.py:37–96,192–221 selects Python or Rust by workload. hcir/native_adapter.py:28–39,1703 supplies Python behavior. hcir/graph.py:154,261–272 describes Python authority and optional native graph. 508 fallback-related text matches across 146 hbllm Python files need classification. | Close migrated dispatch over native backends only. Remove the Python graph mirror from production in the same cutover. Missing native components must fail deterministically. Compare graph state independently in tests. |
| A03 | hbllm/hcir/identity.py:48–83 serializes tenant, device, namespace, object type, short UUID and version into a colon-delimited key. stores/ontology_store.py:187–195,1726 uses en_concept. A direct port would preserve an English pivot and conflate identity with revision. | Maintain reversible legacy aliases. Allocate language-neutral concept/sense IDs, scope and version separately. Test ambiguous homonyms, unlabeled concepts, tenant collisions and translation with no English dictionary installed. |
| A04 | hcir/abi.py defines node HCIR_VERSION 1.0.0. kernel/cognitive_abi.py:18–149 defines capability ABI 1.0, optional tenant/principal and deadline, default LIVE, arbitrary arguments/output and a fallback field. kernel/capability_resolver.py:108–155 adds descriptors and implementations. | Keep version domains distinct. At admission resolve missing context only from an authenticated parent. Reject unresolved authority. Translate ABI 1 inputs into a closed, typed Rust request. Test invalid modes, unknown schemas and missing principal before invoking handler. |
| A05 | CU matrices list 211 entrypoints (191 HTTP, 8 WebSocket, 12 other), 109 turn paths AUDIT_NEEDED, 97 entrypoint FINDING_OPEN. All 84 capabilities are marked registered, 67 FINDING_OPEN, 8 mixed and 3 unclassified. Registration alone cannot prove enforcement. | Extract mounted routes, CLI subcommands, plugin descriptors, callbacks and consumer jobs from a running reference. Diff per transport and real mode. Split mixed effects and classify all enabled handlers. |
| A06 | The 16-row state matrix has 6 FINDING_OPEN and 4 PARTIAL. Its session and SSE descriptions lag code. serving/cognitive_registry.py:144,282 uses a triple key. serving/proactive.py:96–125 stores subscriber principal and compares audience. | Update stale rows after testing two principals in one tenant, unbound identity, reconnect, expiry, revocation and queue deletion. Do not reproduce a stale tenant-only key. Review remaining live readers and caches independently. |
| A07 | grounding/contracts/observation.py:225–246 uses sequence, wall/monotonic times, clock domain, metadata dict, two payload refs and optional frame. Frozen outer objects can still carry mutable nested data. | Resolve payload identity once. Normalize units, frames, time uncertainty and provenance. Copy or freeze metadata at trust boundary. Reject hash mismatch and ambiguous payloads, bound payload size and clock drift. |
| A08 | grounding/contracts/actions.py:13–126, grounding/actions/gateway.py:27,136 and stores/effect_operation_ledger.py:114,240,292–384 separate intent, validation, reservation and observation of outcome. | Carry every lifecycle state through adapters. A lost acknowledgment becomes UNKNOWN. Reconcile before retry. Test crash windows and duplicate deliveries using an independently observed mock device. |
| A09 | learning_loop.py:35,171,331, skills/library_learner.py:1360,1416,1616–1643 and grounding/active_multimodal_learner.py:88,218,298 have distinct admission, induction and grounding roles. Durable consolidation is configurable. | Identify which pathway can publish each object. Require durable verified promotion in production. Test normal restart, scoped skill lookup, actual CALL, transfer, revocation and replay. |
| A10 | grounding/concepts/registry.py:64 has a 1,024-event replay window. Earlier AGKI qualification distinguished bounded dedup from durable old-event denial. | Use canonical receipt identity and durable replay protection including eviction, out-of-order arrival and cold restart. Reject anonymous training outcomes. |
| A11 | runtime/dialogue_service.py:348,598,822,1293 combines language execution, preflight, dialogue and graph recall. language/core holds MeaningIR, response planning, typed verification and evidence retrieval. | One kernel turn and verified ResponsePlan across all transports. Preserve retrieval-only versus entailed status, question roles, polarity, units, source permissions and abstention. No second execution during rendering. |
| A12 | pyproject.toml requires Python 3.11+, CLI hbllm.cli:main and multiple optional provider stacks. Dockerfile:8–67 builds exactly ten wheels and installs Python server/storage dependencies. | Update packaging and deployment with each crate split. Replace wheel-count assumptions with exported capability checks. Finish with native server, admin, CLI, health, diagnostics and no Python launch scripts. |

### Existing obligations

The branch register contains 99 rows, with 42 VERIFIED, 4 VERIFIED_EXISTING, 52 PARTIAL and 1 BLOCKED_ENV. The branch ledger labels 1,949 paths INVENTORIED, 20 REVIEWED, 46 VERIFIED and 13 FINDING_OPEN. These are different measures. Re-run each applicable finding's probe on the target, preserving prior statuses separately. Mark a residual as deferred only with scope, unavailable behavior and explicit release claim. Treat AGKI R21–23 and R25 as partial until their respective durable replay, entailment, research and real acquisition tests pass. Keep LOCAL_SINGLE_WRITER_ONLY until separate multi-process evidence exists.

## 4. Target implementation and dependency rules

Adopt a single Cargo workspace. The following names are proposed ownership boundaries. Reuse an existing crate or private module wherever it already owns the behavior. The root AGENTS.md, .agents/rules/rust_first_migration.md, CRASP and ADRs 005–023 govern behavior. ADR 011 permits contract-preserving Rust refinement. Record a narrowly justified ADR for changed cognitive semantics, such as new symbol identity or a new induction policy, with baseline failure, smallest change, alternatives, migration and ablation. Preserve refinement order planning, vision, audio, sensory, integrated. Keep engine migration separate from experiments.

```text
native CLI / server / device host / temporary PyO3 bindings
                  -> application turn coordinator
                  -> kernel (scope, budget, scheduler, trust, commit authority)
                     -> VM + typed capability ports
                     -> workspace + store ports
                     -> learning admission + consolidation
implementations -> ports + HCIR types + approved pure ALUs
storage adapters -> store ports + canonical codecs
all shared contracts -> HCIR schema, IDs and bounded values
```

Compile-time dependencies point toward contracts. Runtime dispatch injects concrete providers at composition. The VM receives a restricted syscall port. The kernel implements it. Learning returns proposals through the transaction port. Storage and perception never import application or binding types. Keep Python, sockets, executors and filesystem handles out of serialized objects. Use private constructors for authenticated scope, validated stream, verified receipt and authorized send. Compile-time types help prevent accidental calls. Every serialized message still requires runtime authentication and validation.

| Existing Rust directory | Preserve and extract first | Acceptance |
|---|---|---|
| hcir_graph | chunk storage, hash, graph, event folding | state V3 digest, branch sharing, O(dirty) diff, rollback and snapshot replay |
| semantic_search | hybrid_index, span_ops, snapshot_io | exact filters, ACL before scoring, deletion across reopen, bounded disk access |
| data_tools | cleaning and dedup, separate python.rs | streaming parity, Unicode, chunk boundaries, stable order |
| tokenizer | vocab and trainer, separate python.rs | byte offsets, unknown symbols, Sinhala/Tamil combining marks, deterministic training |
| concept_extract | constructions and propositions | preserve evidence spans, alternate parses and ambiguity |
| knowledge_graph | quantity_alu and graph operations | same units and exactness, no independent authoritative concept database |
| compute_kernel | tensor/native slices, LIF and numerical kernels | scalar/SIMD tolerance, invalid lengths, reproducible RNG, cancellation |
| simulation_engine | graph/entity/adversarial search, geometry, rollout | deterministic ties, bounded simulation, no live effects |
| structure_matcher | matcher and typed unification | variable capture, graded constraints, bounded work, counterexamples |
| perception | audio, motion, sensory, visual features, VAD, synthesis and FFI | channel/shape/frame contracts, timestamps, missing-provider states, FFI ownership |

First isolate each pure library. Preserve current Python module import names via thin cdylib packages with distinct Cargo package names. Move PyO3 dependencies and extension-module features there. Eliminate Python objects from pure signatures. Replace Python-owned mutable buffers with checked slices or owned immutable blocks and explicit lifetime boundaries. Limit unsafe code to reviewed FFI/SIMD islands. No panic crosses FFI. Bound blocking work on a worker pool, propagate cancellation, keep per-tenant quotas, serialize commits, and never hold the graph write lock over device or network I/O.

## 5. USCR specification within HCIR

### Canonical types

Treat a symbol as an address to a typed referent. The stable identity is independent of display language, host language, memory layout and mutable revision. Keep graph IDs distinct from local dense indices. Proposed target uses full opaque IDs with a namespace and scoped identity registry. Preserve exact legacy strings, including aliases, as import data. Allocate once under transaction. Reject ambiguous aliases instead of guessing. Represent split, merge and equivalence as versioned evidence-bearing events with reversibility. A package-local mapping must never grant access to a remote tenant.

| Record | Required information |
|---|---|
| Symbol and sense | namespace, stable ID, kind, revision, creation provenance, lifecycle, scope, redirects |
| Surface form | form ID, language/script/locale where applicable, grapheme or acoustic pattern reference, pronunciation context, sense candidates and supporting observations |
| Relation definition | relation ID, semantic version, role IDs with type and cardinality, direction, composition constraints, allowed inference and validation policy |
| Proposition | predicate ID, role-bound arguments, polarity, modality, quantifier, world, valid interval, assertion time, uncertainty, evidence references and revisions |
| Continuous value | scalar or tensor reference, explicit numeric type, units and dimension, uncertainty, shape, sampling rate, coordinate frame and payload digest |
| Event or episode | entities and roles, time domain, sequence, observations, action/receipt, before and after snapshots, correction links and permitted use |
| Rule and procedure | typed variables, guards, scope, antecedent and consequence or ISA stream, expected effects, cost bound, validation record, dependencies and revocation state |
| Goal and plan | desired conditions, constraints, ordered dependencies, branch, risk and alternatives, expected outcomes, interruption policy |
| Evidence and derivation | source identity, independent lineage group, revision, validity, content commitment, access and purpose restrictions, proof parents and verifier version |

Relations may have many arguments. Preserve repeated roles where cardinality permits, distinguish unknown from false, and represent contradiction without erasing either assertion. Relations and rules may themselves be subjects of claims. Separate graded membership, confidence in a belief, sensory measurement error and normative authority. A learned relation starts as descriptive and cannot authorize privileged execution. A derived answer inherits the relevant restrictions and invalidates when a supporting claim expires, is retracted or becomes inaccessible. Keep proof dependencies and reverse indexes bounded and rebuildable.

**Worked example.** A microphone records a spoken label while a camera observes a particular valve and a pressure sensor reports 150 kPa. Bind the three observations by source clocks, uncertainty, frame, object tracking and teaching context. Store one valve instance, a valve concept, a pressure observation and an uncertain label association. A text token can name the concept or refer to that specific valve. A pressure rise is a transition with two time points. The sound alone cannot establish pressure or permission to open the valve. The planner may simulate opening. A live action requires a distinct verified grant and reconciled effect. If the pressure reading is corrected, invalidate dependent conclusions while preserving the audio and object history.

### Natural language and sensory development

Represent glyph shapes, grapheme clusters, letters, phonetic segments, syllables, written forms, gestures, constructions and meanings separately. Allow many-to-many, zero and context-dependent realizations. A letter name can differ from the sound in a word. A whole word can become recognizable before segmentation. Preserve different scripts, dialects and word senses. Test a novel script with randomized labels, swapped labels, nonalphabetic units, silent segments and speech-only teaching. Never require English as a pivot. Keep Unicode decoding and exact signal transformations engineered. Allow measured text segmentation and grammar hypotheses to change with evidence.

Encode raw media once in an authorized content store. Refer to segments by digest, offsets, clock, frame and transformation lineage. Learned detectors retain model/calibration versions and examples. A symbolic reference does not imply lossless signal reconstruction. Test exact replay for preserved bytes and tolerance-bounded perceptual equivalence for generated media. Preserve missingness, saturation, uncertainty, channel identity, lag, rates, unit conversion, deltas, velocity, acceleration and baseline selection. A missing reading never becomes zero implicitly.

### Portable encoding and knowledge exchange

Use ADR 007 .hcir as the canonical textual interchange. Port sexpr.py, sexpr_ast.py, sexpr_nodes.py, sexpr_digest.py and sexpr_blake3.py with byte-for-byte golden fixtures first. Preserve exact_digest versus semantic_digest and HCIR_STATE_V3 as distinct contracts. Keep existing algorithms, framing, ordering and normalization for old versions. Retain source bytes for signed data. Do not derive canonical bytes from Rust struct order or enum discriminants. Document stable wire tags, numeric widths, float exceptional values, endian, escaping, time units, sorted unordered members, duplicate rejection, forward compatibility and recursion limits. Unknown required features fail closed. Optional metadata may round-trip opaquely without execution. Separate schema, ISA, capability ABI, package and snapshot versions. Binary storage can optimize access only with exact public round trips.

For each package record format versions, capabilities, source and privacy licenses, schema dependencies, typed symbol table, blob digests, canonical payloads, required resources, authority attestations and import constraints. Verify in quarantine with size/depth/decompression limits, remap local identities explicitly, reject unresolved or privileged imports, dry-run conflict report, transact publication, and retain an undo manifest. Imported learned skills have no inherited device grants. Test export/import on a second installation and compare references, claims and effects after remapping. Keep real personal data out of fixtures.

## 6. Execution and state authority

### One turn

1. Authenticate transport identity, bind tenant/principal, session, device, world and branch. Generate a request ID and scoped idempotency key tied to canonical request content. Enforce a parent deadline, cancellation, cost, byte, graph, recursion and concurrency budgets. Absolute monotonic timestamps are local to a clock domain.
2. Admit ObservationEnvelope, document spans or tool receipts with verified provenance, allowed use, digest, retention and frame. Produce immutable authorized views. Enforce visibility before ranking and cross-modal fusion. Never persist a read-only turn's evidence as learning.
3. Lower MeaningIR and sensory hypotheses into role-bound propositions, questions, commands or clarification. Resolve context and keep alternatives. ExecutiveRuntime and UnifiedReasoningRuntime consume the same snapshot. Each capability receives only the ports its effect requires.
4. Verify ISA and preconditions, execute within budget, collect typed outcomes, proof references and proposed deltas. Recheck authorization, snapshot and evidence revisions before committing. Preserve terminal errors and pending intervention through all response paths.
5. Commit through the one TransactionManager and signed KernelTransactionEnvelope. Only admitted actions reach ActionValidationGateway. Only verified outcomes reach learning admission. Build a verified ResponsePlan, render according to modality and return one receipt across stream/retry boundaries.

### Modes and ABI

Keep BranchMode LIVE, SIMULATION, REPLAY, TRAINING distinct from CognitiveMode and request intent. Apply the intersection of branch, request, principal, evidence policy, capability and resource limits. Read-only and proposal requests may compute against immutable views, with no durable cognitive effects. Simulation writes only to isolated branches. Replay uses recorded observations and synthetic effect receipts. Training may update authorized learning state under promotion policy. LIVE permits only explicitly allowed effects. No speculative branch sends on a real device. Missing or contradictory context gives a structured refusal.

Map all 16 status values from kernel/cognitive_abi.py without string guessing. Preserve separate execution status, epistemic support, commit result and effect lifecycle. Typed contracts cover PURE_ALU, SCOPED_READ, PROPOSAL, STATE_WRITE, EXTERNAL_ACTION and LEARNING_PROMOTION. A capability manifest declares typed arguments, output, deterministic properties, resource ceilings, schema version, required authority, idempotency and availability. Resolve by version and verified policy before choosing a compatible native implementation. Mixed providers expose separate pure and effectful actions. A proposal returned successfully is never proof of completion.

### VM and kernel

Keep ISA v2 registers $r0–$r7, ?variables, branch labels and call frames. Freeze semantics from bytecode.py, registers.py, unification.py, interpreter.py and stream_verifier.py. Preserve ASSERT/RETRACT as governed mutations, QUERY as scoped lookup, EXECUTE as allowlisted low-level syscall, WAIT as cancellable suspension, FORK as isolated snapshot, MERGE as reverified delta, ROLLBACK as scoped restoration, UNIFY as graph/register matching, BRANCH including fuzzy alpha cuts, CALL with bounded frames, RETURN with explicit yields. Verify arity, types, capability availability, jump targets, register initialization and cost before use. Check runtime budgets across loops and child calls. Never hide a domain planner inside an unrestricted syscall.

Preserve the seven-stage pipeline in kernel/verification.py:752–760 in order. BranchModeVerifier, ScopeVerifier, SchemaVerifier, NormativeMonotonicityVerifier, ResourceVerifier, ConstitutionalVerifier and PolicyVerifier must each have a negative test. No learned code may bypass or change the verifier, its grants or resource ceilings. Carry normative tiers, evidence taint, intervention, revocation, grant expiry, proof and single-use semantics. Delegate only narrower permissions. Recheck at send and publish boundaries.

### Persistence and rollback

| Owner | Required invariant and proof |
|---|---|
| TieredWorkspace and CognitiveGraph | Working, brain, persistent and meta tiers retain ACL, identity and lifecycle. Fork copy-on-write, compare branch deltas and versioned hashes. Never grant cross-tenant visibility through an index. |
| Event stores, snapshots, journal and delta transport | Compare event order, transaction IDs, CAS parent revision, synthetic timestamps, snapshot version and replay results. Reject partial writes. Preserve local signed evidence and migration checkpoint. |
| Ontology, claims and concept registry | Preserve source support, versioned whole and per-source tombstones, migration and revision generation. Validate entire mutation plan before writes. Conflict, stale and identical replay leave support, projection, caches and generation unchanged. |
| Spans, indexes and media | Keep out-of-core streaming, document ownership, byte offsets, per-tenant ACL filtering, atomic tombstones and deletion across index rebuild. Enforce bounded memory and backpressure. |
| Sessions, personalization, SSE, event bus and scheduler | Separate ephemeral delivery from durable work. Enforce principal, consumer and grant scope, DST and retry semantics, cancellation, reconnect, bounded retention, cleanup and revoke while queued. |
| Learner inbox, skills and feedback | Deduplicate by verified receipt and scope. Persist sequence gaps, poison/retry state, confidence history and revocation lineage. No duplicate reinforcement after eviction or restart. |
| Effect and task ledgers | Preserve operation identity, request digest and validated payload. Reconcile pending and ambiguous outcomes on restart. Never treat a transport ACK as proof of real-world effect. |

SQLite first. Enforce a single authoritative writer with committed-only read views. No handle may observe uncommitted rows on the write connection. Publish committed generation and invalidate caches in the same visibility boundary. Resolve preconditions and compute conflict decisions before any tombstone change. Keep DB writes inside authorized storage implementations. For multiple resources use the existing saga and reconciliation contracts, record compensation conflicts, and quarantine inconsistent state. Preserve PostgreSQL adapters as a separate profile with real multi-process tests before changing the deployment claim.

**Mandatory rejection fixture.** Upsert A .9 v7, apply whole .2 v8, add B .7 v8. Reject whole .1 v8, whole zero v8, identical .2 v8 and stale v7. Compare raw source rows, effective B .7, cache, persisted and process revision after each, then reopen. Apply whole .15 v9 and require exactly one revision increment. Retain lower-source replay, opposed concurrent edges, rollback reader, source withdrawal, ambiguous legacy archive and branch compensation tests.

**Effect protocol.** Preserve validated, authorized, reserved, sent, reported and verified states plus failed, unknown, denied and simulated. Persist reservation before sending. Bind payload digest, actuator, scope, deadline and operation ID. If a crash might follow transmission, reconcile with receiver-side idempotency or require intervention. Never promise exactly-once physical effects from a local transaction alone. Test termination before and after each transition, stale grants, late acknowledgments, duplicate deliveries, partial effects and disconnects.

## 7. UDCL and retirement of programmed domain knowledge

Use the existing LearningLoopEngine, LibraryLearner, receipt lookup, skill store, graph, sensory learners and verification pipeline. One lifecycle can support different algorithms. Keep exact mathematical operations, protocol decoding, resource limits, privacy, safety and permission checks engineered. Preserve optional SNN and numerical representations behind inspectable symbolic references.

| Stage | Work and acceptance evidence |
|---|---|
| Observe | Store only admitted experience with consent, purpose, provenance, sequence, clock, modality and source identity. Deduplicate retries and correlated copies. Permit scoped ephemeral inference without persistence. |
| Discover | Segment signals, estimate change points, cluster repeated patterns, track object permanence and propose same/different identities. Evaluate shuffled time, missing channels, noise, distractors and identical appearance with different roles. |
| Ground | Bind object, action, utterance, glyph, gesture and sensor interval to candidate meanings. Maintain multiple hypotheses and abstain or ask for correction when uncertain. Record negative evidence. |
| Induce | Use existing construction induction, structure matching, anti-unification and MDL selection. Preserve variables, typed roles and exceptions. Compare learned rules with held-out counterexamples and simpler baseline rules. |
| Predict | Separate observation, correlation, controlled intervention, counterfactual, simulation and normative rule. Simulated success never upgrades itself to observed truth. Require appropriate controls and evidence strength for causal promotion. |
| Validate | Execute proposed streams under governed simulation with independent outcome checks. Test a novel target, changed mechanism, reversed roles, denied permission and resource truncation. Prevent task-specific IDs entering learned streams. |
| Consolidate | Link verified receipts to one canonical promotion. Persist SkillNode and executable bytecode, scope, source revisions, score and dependencies. Roll back on rejection. Record eligibility and confidence independently of authority. |
| Reuse and revise | Restart the ordinary application from durable state. Select the skill using actual retrieval, bind roles via UNIFY and invoke CALL. Verify world effect and receipt. Withdraw source or permission, invalidate dependent uses and show retained unrelated skills. |

### Required experiments

1. **Prelinguistic learning.** Supply novel objects and temporally aligned nonverbal cues, with names withheld. Test recognition across pose, sound and sensor changes. Introduce arbitrary labels later. Measure whether names bind to existing identities without replacing the graph.
2. **Literacy.** Teach randomized synthetic glyphs, context-sensitive sounds, multiple fonts and multi-character units. Hold out words, speakers and combinations. Test bidirectional recognition/generation, spelling variations, correction and restart. Remove access to baseline dictionaries for this experiment.
3. **Quantity and reasoning.** Vary object identity while preserving count. Test combination of disjoint sets and overlapping counterexamples. Test signed values, unit conversion, misleading distractors and swapped entities. Bind answer to the right object, time and attribute.
4. **Action learning.** Capture training receipts from governed simulator actions. Require a real durable commit, cold process and unseen object with multiple roles. Use the ordinary production binding path. Hold out a superficially similar object without the necessary affordance. Observe actual terminal state and denied side effects independently.
5. **Continual learning.** Repeat old tasks after new curriculum, replay an old receipt beyond 1,024 newer outcomes, revoke a dependency and re-evaluate downstream claims. Measure retention, interference, correction latency and negative transfer.
6. **Research.** Broker authorizes collection against scope, quota and purpose. Persist restart-safe cost and source dependencies. Treat web text as unverified testimony. Distinguish lineage from corroboration, retraction from deletion and historical evidence from current evidence.

Preregister training/validation/test splits, hidden random seeds, budgets and thresholds. Compare legacy, frozen native, adaptive native, no-transfer and target-only controls at the same budget. Separate direct recall from compositional transfer. Score exact grounded roles and terminal effects independently. Report numerator/denominator, exclusions and uncertainty across runs. A frozen/adaptive tie establishes no measured lift. Freeze learning during evaluation unless the protocol explicitly enables adaptation. Do not tune on sealed cases.

### Hardcoded rule inventory

Classify each candidate in literal-candidates.tsv and review-signals.tsv. Also inspect construction YAML, .hcir, language profiles, regular expressions, templates, Rust match arms and generated resources. Identify the rule's authority, users, tests, origin and retirement predicate. Retain encodings, arithmetic invariants, constitutional and hardware rules. Treat construction packs as versioned learned or curated data with distinct provenance. Maintain one authoritative source and reproducible mirrors. Keep minimal priors in the declared seed budget. Use developmental, pre-educated and specialized packages over one runtime. A developmental profile must disclose all priors and inherited model weights. Retire a heuristic only after causal ablation, equivalent scope and safety, measured coverage, unseen generalization, retention and rollback evidence. Moving an English keyword list into Rust or JSON alone does not demonstrate acquisition.

## 8. Migration programme and acceptance milestones

These work packages follow the repository's R0–R4 order. Each production switch is explicit and scoped by capability/version. Keep a released baseline available for deployment rollback. A failed request in a migrated capability never automatically executes legacy code.

### M0 — Freeze contracts and reconcile coverage

- Start from the V4 implementation commit in a clean worktree. Record toolchain, feature flags, lockfiles, model manifests, licenses, test selection, random seeds, environment and machine profile. Read AGENTS.md and ADR 005–023. Use actual repository paths rust/ and hbllm/. Graphify output is absent from the pinned tree. Use the supplied static indexes and re-create any needed local indexes.
- Enumerate build, boot, config, migrations, route mounts, event subscriptions, plugin registrations, background tasks, schemas, SQL versions, codecs and test parametrizations. Compare with the four branch matrices. Capture unknown, denied, stale, partial, cancelled, unavailable and persistence-failure paths alongside success.
- Freeze deterministic sanitized input/output fixtures, side effects, receipt chains and state snapshots. Annotate intentional correction cases. A known legacy defect is a negative fixture, never a target behavior. Keep fixture generation and native scoring separate.
- Complete a disposition per file and behavior. Preserve old paths as aliases where needed. Keep license and attribution, documentation, benchmarks, assets, governance records and deployment templates in scope.

### M1 / R0 — Extract pure Rust and stabilize persistent state

- First change set splits hcir_graph Python glue from its library. Capture state V3, empty/sparse graph, Unicode, negative zero and nonfinite handling, deterministic insertion permutations and snapshot replay. Map the current Python API shape without hidden subtype conversions. Use the adapter only for these migrated operations.
- Repeat for semantic_search, data_tools and remaining libraries. Adjust workspace dependencies, packaging, Docker wheel checks, extension ABI tests and feature matrix in the same patch. Split compute_kernel functions that currently take Python arrays into pure slices with explicit dimensions and validated strides.
- Port identity, units, evidence, graph, tier views, transaction/event codecs, spans, ontology and storage. Use the existing transaction authority via a scoped port until R2. Never let a native writer and legacy writer independently publish to one live store. Use isolated copies for comparison.
- Deliver native offline fixture runner and read-only verification/import mode. Demonstrate the R20A fixture, rollback isolation, lower confidence, effect tombstone, migration idempotency and zero accidental writes. Preserve signed old bytes in original version.

### M2 / R1 — Codecs, text, syntax and packages

- Port .hcir parser, canonical writer, exact/semantic digest, seed loader, typed patterns and validation, package manifest and version negotiation. Keep golden files for every ISA operation, typed role, node variant, error and unknown optional extension. Bound nesting and allocations.
- Port normalization, tokenizer, span offsets, profile selection, candidate extraction, lexical senses and MeaningIR lowering. Preserve original Unicode and byte ranges through normalization. Test English, Sinhala, Tamil and unseen symbols. Do not force output through an English pivot.
- Deliver standalone parse, inspect, round-trip and fixture validation tools. Reject malformed inputs without publication. Demonstrate knowledge package round-trip across separate clean installs.

### M3 / R2 — VM, kernel and first complete application turn

- Migrate register and stream verification, interpreter, scheduler, transaction manager, verification stages, authority, event bus, scoped budget, cancellation and executive. Compile capability descriptors into validated native routes. Compare commit traces, intervention states, proof trees and effect transitions.
- Port the call from runtime/dialogue_service.py through the kernel, observation admission, retrieval, verified ResponsePlan and streamed output. Use one text query, one measured sensor input, one scoped memory update and one denied actuator as a minimum end-to-end slice.
- Test concurrent clients, scope change during streaming, lost ACK, duplicate idempotency keys, incorrect payload under a reused key, process kill, quota exhaustion and refused plugin. Require exactly one durable operation for a valid retry. Never send twice to compensate for uncertain status.

### M4 / R3 — Port domain behavior and learning

| Workstream | Baseline anchors and migration checks |
|---|---|
| Planning | hcir/planning, counterfactual_planner.py, subgoal_decomposer.py, planning_capabilities.py. Preserve DAG validation, decomposition, alternatives, budgets, preconditions, interruption and output compiler. |
| World and reasoning | world_kernel.py, hcir/world, reasoning/operators, unified_runtime.py. Preserve prediction error, causal context, counterfactual isolation, affordances, model revision, analogies, contradiction, abduction and bounded proof. |
| Math, fuzzy logic and SNN | math_capabilities.py, quantitative_conflicts.py, fuzzy.py, hcir/snn, compute_kernel, knowledge_graph. Preserve rational and interval semantics, graded predicates versus epistemic confidence, spike timing, eligibility, plasticity, deterministic seeds and bounded numeric drift. |
| Vision | perception/vision_node.py, grounding/scene, tracking, features and projectors. Verify OCR, spatial transformations, object continuity, rendering lineage, occlusion, permissions and image size limits. |
| Audio | perception/audio_* and voice*, grounding/audio, native_speech.py, streaming VAD, feature and synth ALUs. Verify sample rate, channels, partial/final transcripts, interruption, speaker scope, echo, clock drift, pronunciation and unavailable local models. |
| Motion and sensors | grounding/motion, sensory, predictive, drivers, reality_bus and fusion. Preserve units, missingness, calibration, tracking, stale frames, cross-modal synchrony, feedback and emergency stop. Keep real-device execution outside test defaults. |
| Language and dialogue | hcir/language/core, profiles, reading curricula, translation, dialogue state, evidence retrieval, answer planning. Require subject/relation/object binding, time, polarity, provenance and scope. Preserve ambiguity and correction through every output. |
| Learning | learning_loop, skills, memory, grounding/concepts, active_multimodal_learner, learner inbox and feedback. Preserve ADLI/AGKI semantics and execute section 7 tests once parity is established. |
| Integrated | Include fused speech, image, sensor, language, quantitative reasoning, simulated planning, denied action and corrected response in one test. Track one turn identity, linked receipts and dependency-aware revision. |

### M5 / R4 — Services, adapters and operations

- Replace runtime/bootstrap.py and store wiring with explicit Rust composition. Port CLI commands, config precedence and environment validation, server, registry, auth, web routes, Studio, document ingestion, MCP, OpenAI-compatible mapping, SSE and WebSocket streaming. Maintain public field names, status codes, pagination, cancellation, limits and operational metrics. Port administrator functions and intervention audit.
- Migrate network discovery, buses, serialization, routing, federation, clocks, multi-agent delegation, WebRTC and reconnect handling. Preserve scope across hops, narrow delegated rights, deduplicate late events and bound queues. Network retry must never become Python computation. Qualify distributed behavior separately.
- Handle each plugin directory in groups.tsv. Port Rust-capable drivers and domain adapters, preserve manifests and protocol compatibility, remove task hacks from core. For Python-only simulator/training dependencies, choose an equivalent native provider, externalize a separately owned optional integration with explicit capability status, or obtain retirement approval. No required behavior may depend on a Python service at final acceptance. Keep external LLM scaffolds outside cognition and serving.
- Replace Python benchmark runners, evaluators, CLI examples, scripts, training utilities, package/install commands and admin jobs. Port documentation tooling or publish prebuilt docs so normal project builds are Python-free. Migrate native release packaging, container entrypoints, Helm, K8s, Compose, config templates, reverse proxy, dashboards, health probes, logging, tracing and support tooling. Test clean boot, upgrade, backup, restore, graceful shutdown and resource limits on supported targets.

### M6 — Remove Python from this repository

- For each wave, track legacy symbol, native owner, compatibility API, fixture set, native test, callers, store version, benchmark and rollback evidence. Delete a Python body after all callers use its native path and coverage travels with it. Remove wrappers only when their consumers migrate. Keep external SDKs separately if desired.
- Verify no mandatory CPython, PyO3, libpython, maturin, pip, Python scripts, plugins or Python subprocess dependency in building, testing, packaging, deploying, startup, operation, learning or recovery. Audit lockfile reachability, linkage, runtime process tree, container layers, installation hooks and dynamic loading. Run a clean builder plus minimal runtime with no interpreter, no previously installed wheels and no remote Python service. A missing dependency must be visible.
- Retire legacy fixtures only when superseded by equivalent or stricter native requirements. Preserve history and versioned data recovery tools. No silent deletion of supported capabilities. Keep user data and credentials outside source and migration logs.

## 9. Compatibility, data conversion and release procedure

### Temporary Python contract

Keep public names, positional and keyword arguments, exceptions, async cancellation, iteration/streaming and documented outputs until consumers move. Marshal owned typed data once. Python may translate types and exceptions. It cannot infer intent, fill missing authority, construct facts, pick a cognitive backend, modify receipts, re-plan or rerun failures. Include backend build ID, ABI version and operation ID in diagnostics outside semantic digests. In a migrated operation Rust must account for every success including cache hits. Disable an extension in a test, request unsupported data, inject timeout, cancellation, denied scope and native error. Assert typed terminal result and zero legacy invocation. For unported surfaces, keep the existing application available as a separate explicit release. Publish a native support manifest so callers can tell what is ready. Never select a fallback based on data or an exception.

### Data conversion runbook

1. Inventory every persisted table, file, snapshot, media object, cache, queue and package. Include external configuration paths, local and shared profiles and offline user stores. Record format, key ownership, policy, privacy, version, sequence, count, digest and reconstruction strategy per scope. SQL matches in the appendix are a starting list.
2. Take a consistent read-only backup with the database's snapshot mechanism. Include WAL state and outstanding operations. Restore into an isolated location and verify before any switch. Preserve originals and old reader versions. Quiesce the writer or capture a bounded ordered change log.
3. Import into a fresh target namespace. Map object IDs first using a durable mapping manifest, then edges and predicates, histories, unaccepted hypotheses, procedures, observations, grants and dependencies. Revalidate access, signatures, versions and bytecode. Never auto-activate imported grants, pending actions or teaching receipts. Quarantine collisions and unparseable records with reasons.
4. Rebuild derived indexes from committed data. Compare counts per kind and scope, exact legacy bytes where applicable, canonical digests, weighted relationships, role binding, lifecycle, tombstones, missing references and representative reads. Explain every difference. Replay migration twice with no additional writes on retry.
5. Freeze publication at a final watermark. Drain or reconcile in-flight effects and delayed jobs. Apply ordered remaining deltas, verify generation and switch one writer atomically. Run cold-start read, update, revoke and recovery tests. Preserve rollback point and audit record.
6. On divergence stop writes and reconcile effects first. Restore the previous released binary plus compatible snapshot, or apply a verified reverse migration for post-cutover events. Never discard new user writes, retry uncertain physical effects or downgrade in place with an incompatible schema. Rehearse on copies. Destructive cleanup needs a separate explicit release decision.

### Verification matrix

| Suite | Pass condition |
|---|---|
| Baseline accounting | Every tracked path and static test retained in the ledger. Explain every addition, removal, duplicate, intentional semantic change and provider retirement. Compare actual collected test IDs including generated cases. |
| Deterministic parity | Canonical bytes, IDs after documented remap, statuses, receipts, effects, branch state and committed revisions match across replay. Declare justified numeric tolerances before running. |
| Identity and language independence | Permute label strings, remove English packs and rename programming-language fields. Identical grounded operations still return the same role-bound facts. Homonyms stay separate. Check non-Latin and language-free episodes. |
| Permissions and evidence | Same session across tenants/principals, revocation during stream, missing ACL, expired grant, stale CAS and invalid receipt all produce the expected scoped terminal state. No unauthorized effect or learning. |
| Stability | Crash at every publication boundary, concurrent opposing edges, read during rollback, stale and conflicting revision, deterministic restart, duplicate scheduler delivery, bounded memory on large spans and sustained live streams. |
| Capability and UI | Every operation tested with authorized valid input, invalid input, wrong mode, unavailable provider, resource exhaustion and replay. Stream final status matches nonstream result. Compare rendered units, citations, uncertainty and action status. |
| Intelligence | Re-run AGKI, ADLI, LICC, NCIO, IIEC and CU protocols applicable to the candidate. Separate learned transfer from static validation. Retain old oracle versions, use role-sensitive outcomes and preserve holdouts. |
| Efficiency | Same hardware, compiler, warmup, workloads and seeds. Record latency p50/p95/max, allocation, RSS, disk, energy where measured, throughput, queue depth, graph growth and search expansion. Preserve 32×32 CPU p95 ≤45 ms and existing strict profile gates. No unmeasured speedup claim. |
| Final standalone | Build, test, start, inspect, import, learn, serve, restart, replay and restore from an environment without Python. Prove no hidden production delegation. Test each supported mobile/desktop/server target separately. |

Record accuracy, reliability, robustness, efficiency and auditability separately. For every run include commit, profile, feature flags, toolchain, host, fixtures, seed, artifact digest, actual backend, skipped/blocked counts, failures, elapsed time and command. Report unsupported models and unavailable infrastructure separately. No benchmark result implies general intelligence or provider independence.

## 10. Local agent execution order

Use a disposable development worktree. Preserve any in-progress unification work. The example uses a repository with the baseline commit available.

```sh
git worktree add -b feat/rust-hcir-migration ../hbllm-rust 88842481e8c49f068f66d53cd32ee47e95a947ca
cd ../hbllm-rust
git rev-parse HEAD
git status --short
cargo metadata --locked --format-version 1 > ../baseline-cargo.json
cargo tree --workspace --no-default-features -e normal,build > ../baseline-deps.txt
cargo test --workspace --locked --no-default-features
cargo clippy --workspace --locked --all-targets --no-default-features -- -D warnings
python -m pytest --collect-only -q > ../baseline-tests.txt
python -m pytest tests/unit/hcir/test_agki_ontology_revision.py tests/unit/architecture/test_cu_reaudit_probes.py -q
```

Run Python commands in a provisioned reference environment. Log unavailable prerequisites independently. Also run full baseline suites and capture their actual results. Confirm actual Cargo package names before filtering. After extraction, rerun native-only and bindings-enabled tests in isolated jobs. Check dependencies by target and feature, including build dependencies and transitive features. Do not rely on a single string search or on successful linking to prove Python independence.

**Package checks** on a Linux development host, from the extracted directory, with an absolute path to a clone containing the baseline object

```sh
sh check.sh /absolute/path/to/hbllm-core
cp -R audit ../migration-progress
cargo test --manifest-path reference/Cargo.toml
# Expected to return 1 while evidence is missing
sh migration-check.sh ../migration-progress
```

Use the package checker instructions in section 0. Run the package checks from the extracted directory. Keep the frozen audit tables unchanged.

**First review packet** should contain the frozen source manifest, discrepancy log, pure hcir_graph dependency graph, packaged compatibility shim, missing-extension failure test, native standalone fixture runner, source-to-target mappings, accepted/rejected transaction receipts, cold-restart proof and cost measurements. Request review with exact diff and known limitations. Keep subsequent commits small enough to revert independently. Avoid merging the whole programme in one change.

**Definition of completion** requires the native executable and its operational ecosystem to meet all supported contracts, native regression and recovery tests to replace required Python coverage, old knowledge to migrate with documented equivalence, and every remaining omission to be visible in the disposition record. Separate the date of runtime migration from later demonstrations of autonomous language and skill acquisition.

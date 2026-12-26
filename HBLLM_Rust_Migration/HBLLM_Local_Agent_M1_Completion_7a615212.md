# HBLLM local agent instructions | Complete M0 and M1, then continue V4

24 December 2026 · [Reviewed revision 7a615212](https://github.com/HBLLM/hbllm-core/tree/7a615212299a7c86965f492017c68c70b44ce092) · feat/rust-hcir-migration

## Assignment

Implement the fixes, run the regressions and update the proof packet. Continue in the existing migration branch. Keep newer commits and local work. The bundled V4 document and all 22 audit tables remain the full programme. Its worktree creation example was for a new branch. Skip that command here. The V4 historical comparison still starts at 88842481. This supplement governs current implementation order and verification.

Start at M01 below and finish every applicable item. These M01–M10 checklist IDs all belong to the M0/M1 review. They are separate from V4 waves M0–M6. Work in small reversible changes. Preserve existing public compatibility until callers move. Do not switch live stores, publish a release or merge as part of verification. Use disposable stores, simulated effects and sanitized data. Never work around red tests by weakening expectations or routing a failed migrated request to Python.

### M01 · Establish the actual baseline

Read AGENTS.md and relevant ADRs before edits. Record the branch, dirty status, toolchain and exact revision. Verify the reviewed commit is an ancestor. If it is not, reconcile the divergence without resetting anything. Identify equivalent fixes already landed. Keep existing progress files. Record deltas in an additions ledger outside the frozen tables.

```sh
git status --short --branch
git rev-parse HEAD
git merge-base --is-ancestor 7a615212299a7c86965f492017c68c70b44ce092 HEAD
git diff --stat 7a615212299a7c86965f492017c68c70b44ce092 HEAD
rustc --version --verbose
cargo --version
cargo test --locked -p hbllm_hcir_kernel --no-default-features
```

Reproduce the prior 13 kernel tests. Save individual test names and actual outputs. Add each failing regression first, record its pre-fix behavior and then implement the smallest complete change. For already fixed cases keep passing controls. Preserve evidence of unsupported environments. Review the graph, store, transaction and wrapper call paths together. Bind legacy Python comparisons to explicit isolated runs.

### M02 · P0 · Snapshot ownership, grant checks and integrity

Start in rust/hcir_kernel/src/store.rs lines 15–108 and authority.rs around export_partition and import_partition. At review, save selects the graph with an unchecked partition and defaults to an empty graph. Restore replaces a partition using an externally supplied host and handle. The snapshot includes a cloned publication ledger.

- Bind persistence to a scoped capability created by the workspace factory. Derive the resource partition and allowed operations internally. Prevent combining a handle from one host with a different host. Require explicit permission for export, restore and destructive replacement. No unchecked tenant or path arguments in cognitive methods.
- Validate grant epoch and access at acquisition and again at the actual publication boundary. Use an immutable capture of graph, scoped pending jobs, tombstones, generation and journal position from one committed revision. Save only that workspace's authorized data. Reject missing partitions instead of silently exporting empty state.
- Store versioned ownership, expected source revision, integrity commitments covering all sections and format metadata. Use trusted verification material under the existing policy. A digest supplied by the same untrusted input cannot establish provenance. Validate ownership, bounds, schema, graph references, pending tickets and integrity before changing live state. Reject stale replacement by default. A separately authorized rollback creates a new generation and fences old workers. Preserve earlier erasures. Handle legacy unbound snapshots through an explicit audited import path.
- Test same private IDs across tenants, two principals, unrelated hosts with identical IDs, revoked and regranted handles, revocation during I/O, changed destination since capture, truncated snapshot, altered ledger, missing partition and a valid fresh-process restore. A denial leaves destination bytes, graph hash, ledger and revision unchanged. Verify no unauthorized export is published.

### M03 · P0 · Scoped publication and current reads

Edit publication.rs, store.rs and hcir-fixture-runner.rs. At review, commit_document changes pending work while leaving visible intact. get and pub-status can expose that stale value. The domain-facing API should be workspace.publications() with a read or commit capability as appropriate. Restrict raw partition keys and storage paths to trusted adapters. Preserve the existing host and transaction owners.

- Use one authoritative source generation with multiple independently tracked projection kinds. Schedule all affected projection tickets with the source mutation. Do not create a new source generation merely to add a second projection to the same revision.
- Invalidate old visibility at commit. Also validate the live incarnation, generation, input digest, transform, kind, grant and dependency versions at read and publish time. Hide invalid hits before ranking or counting. Return typed pending or incomplete coverage while rebuilding. Apply the rule to direct lookups, collections, caches, claims and CLI status.
- A duplicate receipt requires the same complete ticket and result commitment. Reject mismatched output for an already accepted ticket. A superseded job may never delete, publish or acknowledge a newer job.
- Publish r1, commit r2 without publishing it and read immediately. Expect r2 pending with no visible r1. Restart and recheck. Publish search and claims in both orders, retry, vary kind and transformation, delete and recreate. Verify independent completion, no cross-workspace effects and no resurrection.

### M04 · P0 · Evidence versions and dependent conclusions

Fix SupportSnapshot::add_source in ontology.rs. Match the version domain and whole-record override semantics of the legacy R20A contract. Do not compare unrelated clocks. Retain source tombstones and applicable whole-record barriers through restart.

| Input relative to the applicable version | Result |
|---|---|
| Older update or update behind a withdrawal fence | Stale, no mutation |
| Identical replay | Idempotent success, no generation increment |
| Same version with different content | Conflict, no mutation |
| Newer valid update | One commit and one generation increment |
| Invalid weight or exhausted generation | Typed error, unchanged state |

Test each row on active and withdrawn evidence, including a previously unseen source behind a whole override, a lower confidence correction, different independent sources, rollback and reopening. Compare every relevant state field before and after rejection. Preserve supporting alternatives when only one premise is withdrawn. Remove unsupported cycles after final withdrawal. Invalidate stale descendants, plans and learned candidates before further use, then recompute within budget.

### M05 · P0 · Crash recovery and contention

Replace the create_new sentinel removed only by Drop in DurablePublicationStore::acquire_lock. Prefer the existing transactional store when possible. Otherwise use an OS-managed lock held through the read, validation and publication boundary and released on process death. Do not delete a lock solely because it is old. Coordinate all processes using the same resource, including snapshot and restore. Cover supported platforms. Explicitly reject unsupported storage guarantees.

Use unique same-directory staging, durable file synchronization, atomic replacement and directory synchronization where supported. Make ambiguous outcomes recoverable through the journal. Never use an existence check that silently treats an I/O failure as a new empty store. Validate after reopening. Ensure a workspace snapshot and separately stored projections cannot disagree without a visible recovery state.

Launch actual overlapping processes. Pause A after acquiring the lock, start B, prove B cannot enter, terminate A without unwinding and confirm B recovers automatically. Repeat around staging, flush, rename and acknowledgement. Use barriers, bounded waits and process cleanup. After two reopens require either a complete old revision or a complete new one, no lost acknowledged write, no duplicate effect and no permanent lock. Race two writers against the same expected revision. Only one may commit.

### M06 · Compatibility and data conversion

In Envelope::validate and every read/import path independently enforce supported schema, codec, storage and capability ABI combinations plus required features. Preserve unknown optional fields losslessly. Do not reconstruct an empty set of requirements when restoring a snapshot. Refuse incompatible writes and unsupported downgrade before mutation. Preserve original signed bytes.

Change exactly one version at a time and then combine individually valid but incompatible versions. Exercise unknown optional data, unknown mandatory features, duplicate IDs, invalid references, interrupted upgrades, idempotent re-import, rollback and a supported prior snapshot. Include a read-only dry run reporting all changes without any writes.

### M07 · G20 production barrier

Keep g20_multiprocess.rs as a stale-ticket regression. Its sequential Command::output calls do not prove live concurrency. Add a separate test using spawned children and explicit ready/resume messages. Exercise ordinary ingestion, recovery and querying through actual persistent search adapters. A JSON ledger or mock index alone cannot close this item.

1. Seed r1. Commit r2 with unique term replacement and inject a cleanup failure retaining r2 work. Start recovery A. Signal ready after A has read r2 bytes and before index publication. Keep A alive.
2. Through independent service B commit and publish r3 with term sunflower. Query through the real reader and confirm r3. Resume A. When using shared writer serialization, pause before the guarded section and separately test lock contention inside it.
3. Expect superseded r2 and no stale removal of r3. Reopen the actual database and index twice. On each reopen expect live r3, zero replacement hits, one sunflower hit and zero pending jobs after convergence. Check collection membership, claims and derived graph state separately.
4. Repeat with duplicate workers, reversed execution, multi-span content, another tenant with identical IDs, forget/recreate where permitted, a revoked worker and termination at publication. Use the production adapter and isolated legacy baseline separately. Report which adapters ran. A missing native adapter is implementation work.

### M08 · G21–G24 native turn and replay

Run a real portable HCIR fixture through the native executable. Preserve identity, typed roles, units, evidence, optional extensions and legacy canonical bytes. Round-trip observation, instruction and prediction without promoting either of the latter to a fact. Split and merge a concept reversibly. Reopen a corrected ontology and exercise truth maintenance against persisted evidence. Include one local and one multi-tenant turn.

Capture input commitments, versions, snapshot, logical clock, ordering decisions, seeds, provider and policy revisions and external receipts. Replay in an isolated branch with shuffled arrival order and recorded commit order. Compare canonical state, effects, decisions, receipt chain and first divergent event. Never issue a real action in replay. Verify explicit unavailability after required evidence is erased. Computing the same receipt twice does not establish replay.

### M09 · Native completeness and temporary adapter

Verify the 11-crate inventory against actual exported operations. Check the no-default-features dependency tree, including build dependencies. Test with Python unavailable in the native runtime. Keep computational functions in Rust and use the Python layer for marshaling and exception translation only. Build a clean bindings-enabled environment separately. Invoke the same HCIR fixture through both front doors. Compare results, errors, ownership, canonical hashes, pending state, receipts and effects. Use an independent expected fixture rather than two references to the same return value.

Disable the extension, force a native error, cancel and exceed a budget. Require explicit failure and zero legacy invocations or duplicate writes. Include single-operation backend identity in diagnostics. Never add compatibility logic to the native algorithm. Run at least these checks plus all new regression suites and the project's documented bindings build and smoke tests.

```sh
cargo fmt --all -- --check
cargo tree --workspace --locked --no-default-features -e normal,build
cargo clippy --workspace --locked --no-default-features --all-targets -- -D warnings
cargo test --workspace --locked --no-default-features
cargo test --locked -p hbllm_hcir_kernel --no-default-features
cargo check --workspace --locked
python -m pytest tests/unit/architecture/test_rust_abi_version.py -q
```

### M10 · Audit and delivery

Update docs/architecture/m1-proof-packet.md and native-parity-inventory.md. Correct the owner path to hbllm_hcir_kernel::store::DurablePublicationStore if unchanged. Separate native API availability from equivalent behavior. Mark each finding OPEN, IMPLEMENTED, CONTRACT_TESTED, INTEGRATION_VERIFIED, RELEASE_VERIFIED or BLOCKED with the actual tested revision and scope. The existing G25–G30 unit probes remain contract-level until their production paths run. Do not claim complete G20–G30 verification based on 11 populated records.

For each M01–M10 supply a named owner, affected symbols, test IDs, baseline and fixed SHAs, reproducible commands, backend and host, expected and actual results, relevant state before and after, log paths and artifact digests. Record skipped and blocked cases with reasons. Remove secrets and private data. Never fill a passing row for a blocked task. Keep long logs outside Git where appropriate, but make the sanitized proof packet and reproducible tests available for review.

## Package commands

Run from the repository root. Set PKG to the absolute extracted HBLLM_Rust_Migration folder outside any older package. Preserve existing progress. Resolve discrepancies by immutable row ID. Run the new checker from this package, without replacing old frozen tables or regenerating their checksums.

```sh
ROOT=$(git rev-parse --show-toplevel)
PROGRESS="$ROOT/reports/migration-progress"
sh "$PKG/check.sh" "$ROOT"
if [ ! -e "$PROGRESS" ]; then cp -R "$PKG/audit" "$PROGRESS"; fi
mkdir -p "$PROGRESS/proof"
if [ ! -e "$PROGRESS/milestone.tsv" ]; then cp "$PKG/milestone.tsv" "$PROGRESS/"; fi
sh "$PKG/migration-check.sh" "$PROGRESS" m1
```

For milestone.tsv edit only native_owner and proof. Use proof/M01.txt through proof/M10.txt with matching case. The m1 mode checks only these ten structural records. Verify the evidence independently. For the full V4 ledger run sh "$PKG/migration-check.sh" "$PROGRESS" all separately. That command can remain red during M1 because it covers later waves. An unresolved item is different from a malformed or missing baseline row. Correct structural errors immediately. Run both modes again before final retirement. Test the revised scripts on actual macOS and Linux. The package includes the BSD awk expression fix and a shasum fallback.

## Completion decision

M1 requires all ten items supported by passing, relevant evidence, all applicable V4 M0/M1 obligations covered, and no open correctness failures in the migrated paths. Return a concise report with exact commit, changes by checklist ID, test counts and exclusions, reproduction commands, residual risks and remaining waves. If a blocker is environmental, continue independent work and identify the precise missing prerequisite. Never merge automatically.

Continue the original V4 programme in dependency order. M2 covers portable codecs, retention and bootstrap. M3 covers verified execution, providers and resource budgets. M4 covers grounded learning, learning isolation and uncertainty. M5 covers operational and application migration. M6 retires Python only after native parity, data recovery and clean deployment tests. A green milestone checker alone cannot authorize removal.

# HBLLM M1 Pure-Rust Kernel Contract (`hbllm_hcir_kernel`) — Freeze Candidate

> **Status:** Frozen candidate (Session 32, layered on `b6b21afc7b0cb4dab9a27a8e5576c3ad4fc7b4d0`).
> **Scope:** Pure-Rust Layer-0 authoritative workspace kernel (`rust/hcir_kernel/`), zero PyO3, zero Python, zero `unsafe`. This document freezes the M1 foundation contract consumed by M2–M5; it does **not** claim completion of M2–M5 cognitive parity or M6 cutover.

## 1. Workspace Authority & Ownership
- Every persisted snapshot is owned by a single typed `Partition` (`tenant_id`, `workspace_id`, `principal_id`) with an injective length-framed canonical identity (`Partition::canonical_id`).
- Ownership checks execute **before** integrity, schema, graph-hash, or migration checks so foreign principals cannot probe workspace contents.
- Graph nodes track disjoint typed owners (`NodeOwner::Standalone` vs `NodeOwner::Document(id)`) and deterministic per-source `NodeContribution` entries.

## 2. Workspace-Bound Tenant Isolation
- Application and cognitive APIs operate on opaque `WorkspaceHandle` values issued exclusively by `Host::open`; repeated `tenant_id` parameters are excluded from core runtime APIs.
- All replay records, publication ledgers, tombstones, pending obligations, and snapshots remain strictly partitioned by `Partition`.

## 3. Host & Workspace Handle Authorization
- `Host::set_access` grants/revokes access with a monotonic `GrantEpoch` that never resets on regrant; revoked handles remain permanently denied.
- Administrative recovery requires explicit `Host::set_recovery_admin` (monotonic `admin_epoch`) and single-use `RecoveryCapability` values bound to host, partition, storage identity, `RecoveryOp`, and exact authoritative `operation_id`. Ordinary workspace handles cannot execute destructive administrative recovery.

## 4. Transaction Revision Semantics
- `tx_revision` is a monotonic `u64` counter captured together with graph, publication ledger, extensions, ownership, contributions, and durable replay records inside one `HostState` mutex acquisition.
- Snapshot replacement and destructive restore require an explicit expected revision/digest check (`StaleRevision` on mismatch).
- Logically unchanged persistence of an already current-format snapshot is idempotent (`R32-01`): it preserves `tx_revision`, `payload_digest`, and ancestry history without rewriting disk state or creating false peer conflicts.

## 5. Durable vs. Volatile Mutation Rules
- Durable replay records (`PartitionState::replay_records`) are written **solely** through `WorkspaceRuntime::execute_durable_turn` (and migrated from verified historical snapshots).
- In-memory turns (`CommitPort::commit_turn_atomic`) write exclusively to isolated `PartitionState::volatile_replay_records` and are **never** returned as durable truth.
- Any persistence attempt (`persist`, `save_owned`, `save_owned_locked`, `save_candidate_locked`, `set_optional_extension_and_persist`, `commit_and_publish`, `tombstone_and_publish`, `execute_durable_turn`) fails closed with `KernelError::DirtyLocalState` while unpromoted volatile turn records exist (`R30-03`).

## 6. Atomic Candidate Persistence
- Lock order is strictly `snapshot_os_lock (flock) -> partition_tx_lock -> HostState mutex`.
- Mutations are staged privately (`capture_candidate`), written and `fsync`ed to an exclusive staging file inside sibling `.hcir_meta/`, preceded by a write-ahead `RecoveryRecord v2 { phase: Prepared }`, atomically renamed into place with parent-dir sync, installed into live `HostState` only if revision still matches, marked `Completed`, and unlinked with parent-dir sync.
- Any post-rename durability, installation, or finalization failure establishes the shared partition fence before returning `KernelError::UncertainCommit`.

## 7. Snapshot Integrity & Historical Migration
- Every snapshot carries a BLAKE3 `payload_digest` over the canonical `SnapshotBody` JSON bytes and a `graph_canonical_hash`.
- Historical formats are decoded and integrity-verified under their **original** serialization contract *before* semantic migration:
  - Session 27 (`690980ad`): `optional_extensions["turn_receipt:*"]`
  - Session 28 (`1e1e133a`): 5-field `DurableReplayRecordV28` (`digest_body_v28`)
  - Session 29 (`64c12777`): persisted `legacy_turn_v0` records (upgraded *only* after ownership & integrity verification; never allowed for new modern receipts)
- Historical format upgrades physically rewrite the snapshot into the current modern format once persisted. Incomplete historical integrated records (Session 27 stored only inner `TurnResponse`) never fabricate missing cognitive outputs and never re-execute; they preserve duplicate prevention and return typed `ReceiptKindMismatch`.

## 8. Snapshot Ancestry & Continuity (`R31-02`)
- Modern snapshots record `parent_digest: Option<String>` and bounded `lineage_digests: Vec<String>` (**`LINEAGE_HISTORY_WINDOW = 256`** entries; omitted when empty for exact historical digest compatibility).
- Automatic disk refresh (`sync_disk_if_clean_locked`) requires: clean local state (zero unpersisted mutations or volatile turns), `incoming_rev > last_disk_revision`, exact presence of `last_disk_digest` inside incoming `parent_digest` / `lineage_digests`, and exact preservation of all previously known immutable `replay_records`.
- Unrelated higher-revision snapshots (even with 0 or identical replay records), equal-revision divergences, historical snapshots lacking lineage fields, or peers separated by **more than 256 intervening commits** fail closed with `KernelError::Conflict` (requiring explicit reopen or administrative restore). Lower revisions fail closed with `KernelError::StaleRevision`.

## 9. Recovery & Fencing Behavior
- Unresolved recovery metadata (`.hcir_meta/*.recovery` or legacy `.fence`) fails closed across `open_or_init`, `save_owned`, `save_candidate_locked`, and `peek_disk_lineage_locked`.
- Verified `Completed` records clear idempotently during normal startup.
- Abandoned `Prepared` records and genuinely ambiguous states require explicit fresh-process administrative recovery (`recover_abandoned_prepared_authorized` / `reconcile_fenced_to_authoritative`) with exact `operation_id`, `storage_identity`, and digest preconditions.

## 10. Replay Identity & Bounded Retention
- Replay lookup is scoped to the authoritative workspace partition and runs **before** cognitive evaluation (replay-first).
- **`MAX_REPLAY_RECORDS = 10_000`** hard ceiling per workspace partition (configurable downward via `WorkspaceRuntime::set_max_replay_records(1..=MAX_REPLAY_RECORDS)`).
- Replay retention is **bounded, never unlimited**: records are **never** silently evicted (which would permit duplicate execution). When full, existing records remain readable and replayable, while new distinct turns, oversized imports, and oversized migrations fail explicitly with `KernelError::ReplayCapacityExceeded`.

## 11. Typed Receipt Contracts (`R31-03`)
- Single authoritative `#[serde(deny_unknown_fields)]` schema in `rust/hcir_kernel/src/receipt.rs` (`RECEIPT_SCHEMA_VERSION = 1`):
  - `ReceiptActionStatus` (`none` | `denied`, reused directly by `hbllm_hcir_vm::turn`)
  - `ReceiptScriptTag`, `ReceiptToken` (`byte_start <= byte_end`), `ReceiptMeaning` (non-empty `language_tag` & `original_text_digest`, `tokens`, `slots`, `dominant_script`)
  - `VmTurnReceiptPayload` (`"vm_turn"`)
  - `IntegratedTurnReceiptPayload` (`"integrated_turn"`, finite `fuzzy_combined_grade` in `[0.0, 1.0]`, `plan_order: Vec<String>`, `plan_total_cost: u64`, `snn_spike_count: Option<usize>`)
- Every envelope binds `schema_version`, `receipt_kind`, `idempotency_key`, `owner_partition`, `payload_digest`, `response_digest` (BLAKE3), and `revision_after <= snapshot_revision`.

## 12. Cancellation Semantics
- Pre-commit cancellation hooks run before staging, after sensor staging, after memory staging, and immediately before durable commit (`CancellationBeforeCommit`, zero live mutation).
- Post-commit interruption after durable persistence returns `CancellationAfterCommit(digest)` while preserving the committed durable turn for safe replay.

## 13. Concurrent Writer Behavior
- Identical concurrent keys & payloads across threads, independent `Host`s, OS processes, and `hbllm-node` binaries both succeed with exactly one logical mutation, one revision increment, and one replay receipt.
- Identical keys with different payloads return typed `IdempotencyMismatch` (preserving the winner's state).
- Distinct keys serialize via `flock` with zero lost updates and monotonic revisions.

## 14. Process-Crash Recovery
- Verified under genuine Unix `SIGABRT` across: pre-rename crash during competing write (B fails closed, explicit admin recovery promotes candidate), post-commit crash before response (B replays automatically), post-commit competing payload mismatch, post-commit distinct key, and standalone `hbllm-node` crash recovery (`r29_10_node_crash_recovery`).

## 15. Supported Historical Compatibility
- Tested against genuine isolated-worktree fixtures: S27 (`690980ad`), S28 (`1e1e133a`), S29 (`64c12777`), S30 (`90dac35f`), and chained upgrades (`S27->S29`, `S27->S30`, `S28->S30`, `S29->S30`, mixed `legacy_turn_v0` + modern `vm_turn`).

## 16. Known Operational Limits
- Local durability verification runs on macOS APFS (`flock` + `fsync` + atomic rename); remote Linux CI verifies ext4 behavior on push.
- Lineage continuity window is bounded at **`256`** consecutive snapshot digests.
- Durable replay ceiling is **`10,000`** records per workspace partition (explicit compaction/archival policy is deferred outside M1).
- Unrelated repository dependency advisory: `Pillow` requires `>=13.1.0` for `CVE-2026-137940` (`R32-04`).

## 17. Future Schema Evolution Rules
- Any change to `SnapshotBody`, `RecoveryRecord`, or `DurableReplayRecord` must: (a) preserve backward-compatible decoding and original-digest verification for all supported prior generations, (b) add real historical fixture tests generated from the prior commit, (c) bump schema/receipt versions explicitly when breaking semantics change, and (d) update this contract and `docs/architecture/m1-proof-packet.md`.

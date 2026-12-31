# M1 — Core Architecture, Persistence & Route Approval Closure (`PHASE 2`)

- **Milestone Decision:** **`NOT_CLOSED`**
- **Reason:** Technical kernel/persistence checks pass locally on macOS APFS (`124/124` unique kernel failpoint tests, `480` unique workspace tests at `79176f58`); **however**, `103` `RETIRED_NON_CORE_410` routes still lack human owner sign-offs (`0/103` signed), `28` alias routes await owner contract verification, and hosted Linux `ext4` CI + `strict-release-gate` on the pushed HEAD remain unverified locally.

## 1. Technical Persistence & Kernel Audit Matrix

| Requirement | Rust Owner | Verification Evidence | Status |
| :--- | :--- | :--- | :--- |
| Persistent HCIR graph | `hbllm_hcir_graph`, `hbllm_hcir_kernel::store::DurableWorkspaceStore` | `cargo test --locked --workspace --no-default-features` | PASS_LOCAL (APFS) |
| Deterministic serialization | `hbllm_hcir_codec::ast`, `hbllm_hcir_kernel::snapshot` | `codec_acceptance`, `codec_roundtrip_and_limits`, `m2_yaml_and_typed_nodes_parity` | PASS_LOCAL |
| Content-addressed storage & BLAKE3 | `hbllm_hcir_kernel::store`, `hbllm_hcir_codec::value` | `blake3` digests verified across snapshot, `hcir.mind.v2` nodes, and parity oracle | PASS_LOCAL |
| Atomic writes & crash recovery | `DurableWorkspaceStore`, `ScopedWorkspacePort` | `hbllm_hcir_kernel` failpoints (`124` unique), `node_crash_recovery_failpoints` (`SIGABRT`) | PASS_LOCAL (APFS) |
| Snapshot & journal consistency | `hbllm_hcir_kernel::store`, `publication.rs` | `recovery_transaction_identity`, `collection_document_recovery_failpoints` | PASS_LOCAL (APFS) |
| Transaction isolation & concurrency | `hbllm_hcir_kernel::authority::Host`, `WorkspaceRuntime` | Cross-host/tenant/workspace/principal tests + `learning_lifecycle_and_security` | PASS_LOCAL |
| Interrupted write recovery | `store.rs` persist pause hooks (`--features failpoints`) | `124/124` kernel failpoints + `19/19` node failpoints | PASS_LOCAL (APFS) |
| Restart memory integrity | `state_persist.rs`, `mind_graph.rs` | `learning_lifecycle_and_security` (full restart + reopen + corrupt-snap fail-closed) | PASS_LOCAL |
| Corruption detection | `store.rs`, `redb_store.rs`, `language_pack.rs` | Corrupt snapshot rejected fail-closed; `test_redb_frame_tamper_rejected` | PASS_LOCAL |
| Storage compatibility | `MIND_SCHEMA_VERSION = "hcir.mind.v2"` (+ v1 read fallback) | `mind_graph.rs` legacy fallback + `schema_version` rejection on unknown versions | PASS_LOCAL |
| Performance finding (2,000 episodes) | `hbllm_hcir_kernel` full `GraphState` rewrite | Debug `single_mut_commit=7.30s` (`4.67 MB` snap vs `730 KB` ops JSON); tracked in `CLOS-015` | OPEN_PERF_DEBT |

## 2. Owner-Signed Route Approval Register

Generated in full (zero fabricated signatures): [route-approval-register.tsv](route-approval-register.tsv) (`211` rows):

- `CORE_ACTIVE_NO_RETIRE_APPROVAL_NEEDED`: **`80`** routes
- `ALIAS_CONTRACT_VERIFY_PENDING_OWNER`: **`28`** routes
- `OWNER_APPROVAL_PENDING`: **`103`** routes (`signed_by` and `signed_at` intentionally blank pending human review)

## 3. Conditions Required to Close M1

1. Human product owner reviews and signs `103` `OWNER_APPROVAL_PENDING` rows (and confirms `28` alias contracts) in `route-approval-register.tsv`.
2. Hosted Linux `ext4` CI executes `rust` (`--features failpoints`), `test` (oracle parity), and `strict-release-gate` on the exact pushed candidate SHA.
3. Optional follow-up (`CLOS-015`): incremental delta snapshots or out-of-core `ISpanStore` storage for bulk `episode_node` mirrors.

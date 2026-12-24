# V4 M0/M1 Rust Migration Proof Packet

Branch: `feat/rust-hcir-migration` · Verified baseline commit: `c08b2625`  
Original frozen audit tables remain untouched under `HBLLM_Rust_Migration/audit/`.  
Local writable progress copy with full `.tsv` ledgers and `proof/*.txt` files: `reports/migration-progress/`.

## Commit Chain
1. `1e62a80a` — Isolate all 10 original Rust workspace crates behind optional `python` feature (`A01`).
2. `a120b919` — Add pure-Rust `hbllm_hcir_kernel` crate & standalone `hcir-fixture-runner` binary (**M1, G13–G16, G20–G24**).
3. `9b180272` — Add pure-Rust APIs for `semantic_search` & `compute_kernel` kernels, **G25–G30** contracts, and `docs/architecture/native-parity-inventory.md`.
4. `d0e15712` — Extract `UniversalEngineCore` into pure-Rust `engine.rs` (**11/11 FULL** pure-Rust parity).
5. `c08b2625` — Add durable file-locked `DurablePublicationStore` & real cross-process **G20** barrier test.

## Acceptance Cases Verified (`11/11`)

| Gate | Wave | Native Owner | Test / Proof |
| :--- | :--- | :--- | :--- |
| `G20` | M1 | `hbllm_hcir_kernel::store::DurablePublicationStore` | `INTEGRATION_VERIFIED` (ledger) / `CONTRACT_TESTED` (Rust search) — `g20_multiprocess_stale_worker_cannot_overwrite_newer_generation` + `g20_stale_worker_delete_recreate_and_duplicate_receipt` |
| `G21` | M1 | `hbllm_hcir_kernel::ontology::SupportSnapshot` | `g21_r20a_mandatory_rejection_fixture` |
| `G22` | M1 | `hbllm_hcir_kernel::ontology::TruthMaintenance` | `g22_truth_maintenance_independent_proofs_and_cycle_rejection` |
| `G23` | M1 | `hbllm_hcir_kernel::ontology::Envelope` | `g23_g24_envelope_versions_and_replay_receipt` |
| `G24` | M1 | `hbllm_hcir_kernel::ontology::ReplayReceipt` | `g23_g24_envelope_versions_and_replay_receipt` |
| `G25` | M2 | `hbllm_hcir_kernel::contracts::ErasureFence` | `CONTRACT_TESTED` — `g25_erasure_fence_blocks_backup_reinstatement` |
| `G26` | M2 | `hbllm_hcir_kernel::contracts::BootstrapProfile` | `CONTRACT_TESTED` — `g26_bootstrap_profile_rejects_disallowed_origins` |
| `G27` | M3 | `hbllm_hcir_kernel::contracts::ComputeProvider` | `CONTRACT_TESTED` — `g27_provider_contract_matches_reference_and_fails_explicitly` |
| `G28` | M3 | `hbllm_hcir_kernel::contracts::ExecutionBudget` | `CONTRACT_TESTED` — `g28_execution_budget_is_bounded_and_inherited` |
| `G29` | M4 | `hbllm_hcir_kernel::contracts::validate_promotion` | `CONTRACT_TESTED` — `g29_learning_promotion_rejects_stale_unapproved_and_synthetic` |
| `G30` | M4 | `hbllm_hcir_kernel::contracts::select_metacognitive_action` | `CONTRACT_TESTED` — `g30_metacognitive_actions_stay_distinct` |

## Additional Verification
- `cargo tree --workspace --no-default-features -e normal,build | grep -i pyo3`: **0 matches** across all 11 crates.
- `cargo test -p hbllm_hcir_kernel`: **13/13 passed** (including real cross-process `hcir-fixture-runner` reopen and G20 barrier).
- `cargo test -p hbllm_compute -p hbllm_semantic_search --no-default-features`: **9/9** + **16/16 passed**.
- `cargo clippy --workspace --no-default-features --all-targets -- -D warnings`: **0 warnings**.
- `HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_rust_abi_version.py -q`: **5/5 passed**.
- Local `reports/migration-progress/acceptance_cases.tsv`: **11/11 rows** verified against frozen headers, immutable columns, and non-empty `proof/*.txt` files.

## M01–M10 Review Hardening (`7a615212` Completion Package)
- **M02 (IMPLEMENTED, CONTRACT_TESTED):** `Host::host_id` binding, `export_partition_checked`, `import_partition_checked`, missing-partition denial, owner check, CAS destination check, and BLAKE3 `payload_digest` integrity check (`m02_snapshot_enforces_host_grant_integrity_and_owner`).
- **M03 (IMPLEMENTED, CONTRACT_TESTED):** `commit_document` immediately invalidates `visible`; `get_visible` re-checks live incarnation/generation/input digest; `PublishOutcome::Conflict` rejects mismatched duplicate output (`m03_commit_invalidates_prior_visible_and_rejects_mismatched_duplicate`).
- **M04 (IMPLEMENTED, CONTRACT_TESTED):** `SupportSnapshot::add_source` enforces full R20A monotonicity including whole-record override barrier and idempotent replay (`m04_add_source_enforces_r20a_monotonicity_and_whole_barrier`).
- **M05 (IMPLEMENTED, CONTRACT_TESTED):** Replaced sentinel lockfile with OS-managed `std::fs::File::lock()` (auto-released on `SIGKILL`, zero `unsafe`) + `sync_all()` before atomic rename; corrupt JSON errors explicitly (`m05_m06_os_lock_persistence_and_all_version_validation`).
- **M06 (IMPLEMENTED, CONTRACT_TESTED):** `Envelope::validate` checks all 4 version domains independently; snapshots persist `optional_extensions` & `required_features`.
- **M07–M10:** `hcir_kernel` has 17/17 passing pure-Rust tests. Real SQLite+`HybridSpanIndex` production barrier tests remain in Python (`test_cu_integrated_runtime_acceptance.py` 47/47 passed on `master`). Multi-projection scheduling, live OS-crash `SIGKILL` barrier test against the production adapter, and full M2–M6 waves remain open.

## Note on Remaining Waves
- Original frozen ledgers (`inventory.tsv`, `test-port.tsv`, `entrypoint_matrix.tsv`, `capability_contract_matrix.tsv`, `state_authority_matrix.tsv`, `finding_register.tsv`, `architecture.tsv`, `workspace_ports.tsv`, `discovery.tsv`) remain open for **M2–M6** service/VM/language/plugin cutover and final Python retirement.
- On macOS, `HBLLM_Rust_Migration/migration-check.sh` hits a BSD `awk` empty-alternation error (`^(|OPEN|...)`); run it with GNU `gawk` on Linux or validate directly with Python.

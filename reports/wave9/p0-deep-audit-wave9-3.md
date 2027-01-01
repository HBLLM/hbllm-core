# HBLLM Wave 9.3 — Pure-Rust P0 Deep Audit (Batch 1 of 27 Open P0s)

- **Date:** 2027-01-01
- **Branch:** `feat/rust-hcir-migration`
- **Starting HEAD:** `e01763bf7ceb1b54f82fe372a4c7e0e19758b917`
- **Scope:** Pure-Rust deep audit of the first `8` of `27` P0 `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN` findings (`CU-002`, `CU-004`, `CU-005`, `CU-013`, `CU-027`, `MM-002`, `MM-003`, `MM-007`). Zero Python edits; zero new dependencies.

---

## 1. Per-Finding Audit Outcomes

| Finding | Real Code Defect / Gap | Fix & Expanded Test Evidence | Residual Limit (Why Kept Honest in `finding_register_current_99.tsv`) |
| :--- | :--- | :--- | :--- |
| **`MM-003`** | **Real bug fixed:** `AudioPipeline::emit_transcript_at` (`rust/hcir_cognition/src/modalities.rs`) compared `u.text == text` verbatim, allowing case/punctuation/whitespace variants (e.g., `"Hello, world!"` vs `"hello world"` or `"වතුර ගන්න!"` vs `"වතුර ගන්න"`) to bypass self-echo suppression and set `corroborates_evidence = true`. | Added Unicode-aware `normalize_echo_text` preserving Sinhala/Tamil combining vowel signs while stripping punctuation and collapsing whitespace; expanded `p0_mm_003` with Latin & Sinhala variants plus negative collision check (`"වතුර දෙන්න"` stays corroborated). | Live mic/speaker acoustic echo validation remains `BLOCKED_ENV` (hardware). |
| **`CU-002`** | `POST /studio/multimodal/dialogue` (and all 14 `/studio/multimodal/*` routes + WS) already return `410` (`RetiredNonCore`). `server.rs:1326` gates `memory_update`, `vision_input`, `cortical_input` on `GraphWrite`. | Expanded `p0_cu_002` to verify `memory_update` AND `vision_input` fail on read-only grants, pure read-only text turn commits zero graph nodes (`after == before`), and `POST /studio/multimodal/dialogue` returns `410`. | Full `CU-R03` dual-input audit remains open in Batch 2 (`p0_cu_r03`). |
| **`CU-004`** | `SessionKey { tenant_id, workspace_id, principal_id }` isolates preferences and live grant revocation across principals in the same workspace. | Verified in `p0_cu_004` (`27/27` pass). | Live WS/audio session-scoping audit tracked under `CU-R04` / `CU-R06`. |
| **`CU-005`** | Atomic document forget tombstone persists across reopen and blocks resurrection. | Expanded `p0_cu_005` to prove forgotten doc reads return `doc_count() == 0` after reopen while another principal's doc with the **same ID** retains `doc_count() == 1`. | Postgres distributed ACL remains `NOT_APPLICABLE` / external for standalone single-node Rust. |
| **`CU-013`** | `CapabilitySyscallRouter::execute` uses trusted authority fields, ignoring spoofed JSON keys. | Expanded `p0_cu_013` with nested spoof payload (`{"principal":"root","granted_scopes":[...],"args":{"principal":"admin","read_only":false}}`) verifying `UnsupportedMode` / `Denied` with `effects_committed == 0`. | In-flight `cancel_token` propagation into individual capability handlers (beyond VM step boundary) remains open (`CU-R07`). |
| **`CU-027`** | `/v1/audio/transcribe` surfaces `401` / `503`; consolidated KG aliases (`/api/knowledge-graph/entities`, `/api/knowledge-graph/stats`) route to `/knowledge/stats`. | Expanded `p0_cu_027` to verify `401` on unauthenticated calls and `200` on authorized calls for `/knowledge/stats`, `/api/knowledge-graph/entities`, and `/api/knowledge-graph/stats`. | Tombstoned deletion/restore lineage metadata in `/knowledge/subgraph/{entity}` remains open (`CU-R13`). |
| **`MM-002`** | Single `NodeServerState::process_dialogue` owner lowers Sinhala (`වතුර`), Tamil (`நீர்`), and Latin (`aqua`) natively with zero English pivot and durable replay. | Verified in `p0_mm_002`. | Real-world speech/vision corpora validation remains `BLOCKED_ENV`. |
| **`MM-007`** | `EventBus` already provides `revoke_subscriber` and `MessageClass` overflow handling (`Telemetry` vs `Command`/`Safety`). | Expanded `p0_mm_007` to assert `QueueFull` / `SafetyOverflow` on full non-lossy queues (no silent drop) and `revoke_subscriber` clearing queued messages + blocking further delivery (`NoSubscriber`). | Live WS producer disconnect stress test tracked alongside `M5` transport checks. |

`reports/migration-current/finding_register_current_99.tsv` remains unchanged (`52` `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN`, `46` `VERIFIED_BASELINE_PRESERVED`, `1` `BLOCKED_ENV`) because each finding above still retains a documented residual limit or paired `CU-R*` audit item.

---

## 2. Verification Results

- `rustup run stable cargo fmt --all -- --check`: **PASS**
- `rustup run stable cargo clippy --locked --no-default-features -p hbllm_hcir_cognition -p hbllm_node --all-targets -- -D warnings`: **PASS** (`0` warnings/errors)
- `rustup run stable cargo test --locked --no-default-features -p hbllm_hcir_cognition --lib`: **`8/8` PASS** (`9.83s`)
- `rustup run stable cargo test --locked --no-default-features -p hbllm_node --test finding_register_99_acceptance`: **`4/4` PASS** (`0.16s`)
- `rustup run stable cargo test --locked --no-default-features -p hbllm_node --test node_authority_and_durability_regressions`: **`27/27` PASS** (`0.73s`)
- `.githooks/pre-commit`: default-feature `cargo check --workspace` and `cargo clippy --workspace -- -D warnings` verified at commit time.

---

## 3. Next Pure-Rust Batch
Remaining `19` open P0 findings: `MM-014`, `MM-025`, `MM-036`, `MM-037`, `MM-038`, `AGKI-R21..R25`, and `CU-R01..R09`, `CU-R11` (plus `25` P1 findings).

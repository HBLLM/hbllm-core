# HBLLM Wave 9.4 — Pure-Rust P0 Deep Audit (Batch 2 of 27 Open P0s)

- **Date:** 2027-01-01
- **Branch:** `feat/rust-hcir-migration`
- **Starting HEAD:** `512e83c401a1b1f485f5bccd9ad883d448208daf`
- **Scope:** Pure-Rust deep audit of the next `9` open P0 findings (`MM-014`, `MM-025`, `MM-036`, `MM-037`, `MM-038`, `AGKI-R21`, `AGKI-R22`, `AGKI-R23`, `AGKI-R25`). Zero Python edits; zero new dependencies.

---

## 1. Real Production Bugs Found & Fixed

1. **Systemic P0 revoked/expired grant bypass in `dispatch_catalog_http_real_with_content_type` (`rust/hcir_node/src/hcir_handlers.rs:327`):**
   - Previously verified `claims.is_some()` and `require_permission(...)` without calling `state.verify_grant_live(grant, now_ms)`. Discovered by the expanded `p0_mm_037` test, where a revoked grant reached `POST /v1/audio/transcribe` and returned `400 Bad Request` instead of `401 Unauthorized`.
   - **Fixed** centrally for all non-health catalog routes (`401 Unauthorized` with `format!("{e:?}")`).
2. **`/v1/audio/synthesize` `sample_rate` truncation & unbounded text (`rust/hcir_node/src/hcir_handlers.rs:2405`):**
   - Previously cast `u64 as u32` without checking bounds (e.g., `4_294_967_296` truncated to `0`) or bounding `text.len()`.
   - **Fixed:** rejects `text.len() > 4096` and `sample_rate` outside `8000..=96000` with `400`.
3. **`/v1/audio/transcribe` swallowed storage/auth error (`rust/hcir_node/src/hcir_handlers.rs:2445`):**
   - Previously used `if let Ok(port) = open_port(state, grant)`, hiding workspace open failures behind `503 provider_unavailable`.
   - **Fixed:** returns `500 Internal Server Error` with the underlying error.

---

## 2. Per-Finding Audit Outcomes

| Finding | Expanded Test Evidence | Residual Limit (Kept Honest in `finding_register_current_99.tsv`) |
| :--- | :--- | :--- |
| **`MM-014`** | `p0_mm_014`: invalid base64 **and** valid base64 wrapping corrupt WAV bytes (`b"NOT_A_WAV"`) both return `400` with zero graph nodes committed. | Real-world audio container matrix untested (`BLOCKED_ENV`). |
| **`MM-025`** | `p0_mm_025`: equal default modality weights; read-only rejects `memory_update`; conflicting text+WAV records both observations and surfaces competing hypotheses. | Paired `CU-R03` audit remains open in Batch 3. |
| **`MM-036`** | `p0_mm_036`: `503` includes `diagnostics` without fake `text`; `/v1/audio/synthesize` rejects `u32`-overflowing `sample_rate` and oversized `text` (`400`); `open_port` error surfaces `500`. | Live external ASR provider fallback remains `BLOCKED_EXTERNAL`. |
| **`MM-037`** | `p0_mm_037`: unauthenticated **and** revoked grants fail `401` on `/v1/audio/transcribe` (fixed centrally in `dispatch_catalog_http_real_with_content_type`); `EventBus` enforces recipient tenant scoping. | Live multi-client `/v1/audio/ws` load/disconnect audit open under `M5`. |
| **`MM-038`** | `p0_mm_038`: per-principal wake-word / voice preference isolation verified. | Physical wake-word detector hardware remains `BLOCKED_ENV`. |
| **`AGKI-R21`** | `p0_agki_r21`: empty digest and anonymous source rejected; dedup holds past `1,024` entries (`1,030`) without eviction. | Full `AGKI_RELEASE_REPORT` certification remains open. |
| **`AGKI-R22`** | `p0_agki_r22`: role-bound negation detected while swapped-role claim (`pipe opens valve` vs `NOT valve opens pipe`) produces zero false contradiction. | Broader proposition oracle coverage remains open. |
| **`AGKI-R23`** | `p0_agki_r23`: retracted claim removed from active `claims` and retained in `inactive_claims` across full restart. | Broader curiosity budget lifecycle remains open. |
| **`AGKI-R25`** | `p0_agki_r25`: `PromotionGovernor` rejects `(verified=false, synthetic=true, approved=false)`, `(verified=false, synthetic=false, approved=true)`, and `(verified=true, synthetic=true, approved=true)`. | Independent certification remains open. |

`reports/migration-current/finding_register_current_99.tsv` remains unchanged (`52` `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN`, `46` `VERIFIED_BASELINE_PRESERVED`, `1` `BLOCKED_ENV`).

---

## 3. Verification Results

- `rustup run stable cargo fmt --all -- --check`: **PASS**
- `rustup run stable cargo clippy --locked --no-default-features -p hbllm_node --all-targets -- -D warnings`: **PASS** (`0` warnings/errors)
- `hbllm_node --test entrypoints_211_and_ws_acceptance`: **`2/2` PASS** (`1.17s`)
- `hbllm_node --test finding_register_99_acceptance`: **`4/4` PASS** (`0.13s`)
- `hbllm_node --test node_authority_and_durability_regressions`: **`27/27` PASS** (`0.67s`)
- `hbllm_node --test standalone_node_full_acceptance`: **`11/11` PASS** (`0.89s`)
- **Total executed in `task-3396`:** **`44/44` passed, `0` failed**
- `.githooks/pre-commit`: default-feature `cargo check --workspace` and `cargo clippy --workspace -- -D warnings` verified at commit time.

---

## 4. Next Pure-Rust Batch
Remaining **`10` open P0 findings**: `CU-R01`, `CU-R02`, `CU-R03`, `CU-R04`, `CU-R05`, `CU-R06`, `CU-R07`, `CU-R08`, `CU-R09`, `CU-R11` (plus `25` P1 findings).

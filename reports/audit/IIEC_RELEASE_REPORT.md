# HBLLM — IIEC Final Release Report (`e8a13d50`)

- **Date:** 2026-12-21
- **Branch:** `feat/iiec-independent-intelligence-evaluation`
- **Base HEAD:** `788c8fa82d70ca7b8cf5bed34b8d4129a29cb8f2` (plus state-ownership fix `3d5cd7a3`)
- **Final Implementation SHA:** `e8a13d50` (`git_dirty=false`)
- **Disposition:** **`DEV_INFRASTRUCTURE_READY_FOR_REVIEW`** *(NOT independent certification)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`** (`M1`/`M2` not authorized/run)
- **Supported Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`** (`workers == 1`; live PostgreSQL CAS blocked by `psql:unavailable`)
- **Hard Native Memory Enforcement:** **`false`** (`peak_rss_bytes` measured-only on Darwin)

## Final Closure Changes (`788c8fa8` → `3d5cd7a3` → `e8a13d50`)
- **State-Ownership Ratchet Fix (`3d5cd7a3`):** Replaced throwaway mutable `CognitiveGraph()` + raw `.add_node()` calls in `ephemeral_evidence.py` with direct immutable `FrozenGraphView(nodes=ephem_nodes, edges={}, scope=scope)` (`test_raw_graph_mutation_ratchet_in_hcir` green; `3,700`-test suite clean).
- **R17 — Trusted Evidence Boundary (`e8a13d50`):** Removed unsafe fallback to caller-supplied authorization/ownership/tenant/world/lifecycle fields for protected/authoritative evidence. Added SHA-256 `content_digest` binding (`hmac.compare_digest`), separated `evidence_tier="authoritative"` vs `"unverified_user"` (unverified caller text can never be labeled `"verified_claim"`), and updated `NativeHCIRAdapter` to supply server-bound `trusted_evidence_metadata` from broker `ObservationRef.digest`.
- **R18 — Structured Deductive Proof Verification (`e8a13d50`):** Added `verify_structured_proof_conclusion()` (with exact regex `(?:(?:a|an)\s+)?`) verifying subject, object, direction (rejecting reversed relations), predicate (`is`/`are`), polarity (`is` vs `is not`), certain modality (rejecting hedged), and non-existential quantification while preserving `proof_dag` rule/antecedent/source provenance.
- **Generic `legacy19` Root-Cause Fixes (`e8a13d50`):** Skipped embedded `def` signatures before matching calls in `_try_safe_code_eval()` (`dev_f10_01` → `42`) and added structured `k=v` key-coverage scoring (`dev_f07_01` → `B1->B2`) without lowering thresholds. `dev_f11_01` remains honestly abstained (`pump → device` absent from `LexicalOntologyStore`).

## IIEC Evaluation Results at `e8a13d50` (`git_dirty=false`)
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev127` (127 cases; 2 `BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag` `F04`) |
| `r11_r16` (17 adversarial/compositional) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |
| `legacy19` (19 original; 2 `BLOCKED_ENV`) | **16/17** | **16/17** | 12/17 | 12/17 | **0** | 0 |

- **All 3 bundles verified:** `verified: true, errors: []`; `verify_iiec_release.py` on `dev127_e8a13d50`: `verified: true, errors: [], leak_findings: []`.
- **E2E Production Learning + Cold SQLite Restart:** `frozen_mean=0.0` (`immutable=true`), `adaptive_mean=1.0` (`persisted=true`, `3/3`), `adaptive_minus_frozen=+1.0`.
- **Component `LibraryLearner` Cold-Reloaded Skill Transfer:** `promoted=3`, `executable=3`, `reloaded_traces=6`, `reloaded_snapshots=3`, `parameter_vars=['?target_0']`, `transferred_capabilities=['motor.navigate', 'motor.interact']`, `skill_transfer_verified=true` (`unseen_valve_999`), `bwt=0.0`, `sample_to_mastery=6`.
- **E2E Heuristic Calibration (`confidence_kind="heuristic"`):** `dev127` `n=250`, `brier=0.0458`, `log_loss=0.2215`, `ece=0.1931`, `base_rate=1.0`; `legacy19` `n=34`, `brier=0.0781`, `log_loss=0.2976`, `ece=0.1311`, `base_rate=0.9412`; `r11_r16` `n=34`, `brier=0.0929`, `log_loss=1.4092`, `ece=0.2288`, `base_rate=1.0`.

## Verification Gates
- **Consolidated pytest (16 modules/dirs incl. `test_state_ownership_invariants`, `tests/unit/reasoning/`, ADLI, HBWEB, NCIO, LICC, IIEC, `R11`–`R18`):** **`163/163` passed** (`159/163` initial → 1 regex grouping typo fixed → `16/16` passed).
- **Pre-commit at `e8a13d50`:** Ruff lint/format ✓ (`5 files`), MyPy ✓ (`1,209 source files`), Bandit ✓.
- **Rust (`10/10` crates, verified at `d717759b`, unchanged under `rust/`):** `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings), `cargo test --workspace --no-default-features` + doc-tests passed.
- **Strict latency profile (uncontended, verified at `0c7e71ab`):** decisional `p50=0.253 ms` / `p95=0.317 ms` (`<= 10.0 ms`), `32×32` wall `p50=4.13 ms` / `p95=7.75 ms` / CPU `p95=7.41 ms` (`<= 45.0 ms`).

## Environment-Blocked / Remaining Limitations
- **Docker OpenSSL build:** `BLOCKED_ENV` (`docker not found`).
- **Live PostgreSQL multi-process CAS (`ADLI-028`):** `BLOCKED_ENV` (`psql not found`, `pg_isready not found`) — **`LOCAL_SINGLE_WRITER_ONLY`**.
- **Remote GitHub CI status:** `BLOCKED_ENV` (`gh` installed, unauthenticated).
- **Offline VLM/ASR (`IIEC-022`):** `2/20` multimodal cases `BLOCKED_ENV` (`18/18` raw SNN passed).
- **External LLM comparators (`IIEC-041`):** Not authorized/run (`llm_parity_claimed=false`).
- **External independent custodian (`IIEC-048`–`IIEC-050`):** Not engaged (`independent_external_certification=false`).
- **Remaining `legacy19` honest abstention:** `dev_f11_01` (`insufficient_evidence` — no `pump → device` ontology hypernym; no hardcoded alias added).

## Not Pushed / Not Merged
- Commits remain local on `feat/iiec-independent-intelligence-evaluation` for merge approval.

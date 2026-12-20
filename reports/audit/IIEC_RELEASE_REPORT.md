# HBLLM — IIEC Final Release Report (`d717759b`)

- **Date:** 2026-12-20
- **Branch:** `feat/iiec-independent-intelligence-evaluation`
- **Base Commit:** `d7b04617dff70dbacefaf801335476b4a00127e8`
- **Final Implementation SHA:** `d717759b` (`git_dirty=false`)
- **Disposition:** **`DEV_INFRASTRUCTURE_READY_FOR_REVIEW`** *(NOT independent certification)*
- **Independent External Certification:** **`false`**
- **LLM Parity Claimed:** **`false`** (`M1`/`M2` not authorized/run)
- **Supported Deployment Profile:** **`LOCAL_SINGLE_WRITER_ONLY`** (`workers == 1`; live PostgreSQL CAS blocked by `psql:unavailable`)
- **Hard Native Memory Enforcement:** **`false`** (`peak_rss_bytes` measured-only on Darwin)

## Targeted Final Closure Completed (`d7b04617` → `d717759b`)
1. **Authoritative HCIR Operators (`DeductionOperator` / `ContradictionOperator`):** Fixed article (`a`/`an`), trailing period, and universal opposition/transitive closure bugs in `deduction.py`; deleted duplicate `_bfs_is_a_chain()` from `ephemeral_evidence.py`; passed `UncertaintyVector(confidence=0.95)` for certain-modality beliefs; honored `DeductionOperator` `proof_dag` / `conflicts` and `ContradictionOperator` results authoritatively.
2. **Trusted Metadata Binding:** Added `trusted_metadata`, `world_id`, `principal_id`, and `is_admin` enforcement in `ground_and_answer_ephemeral()` and wired them from `DialogueService.process_dialogue()`. Caller-supplied `acl_scope="public"` cannot override trusted private/foreign-tenant/foreign-world/revoked metadata.
3. **Full Resource & Cancellation Enforcement:** Added `step_hook` and final `_check_budget()` immediately before **every** `is_known=True` return (arithmetic AST eval, `DeductionOperator`, retrieval/verification); `_ro_graph_recall()` now returns explicit `cancelled` / `budget_exceeded` turns instead of silent `None`.
4. **Question-Grounded Semantic Verification (Zero Self-Comparison):** Removed `extract_typed_claim(answer_text)` self-comparison; now verifies against the **original question's** entity tokens, temporal compatibility, attribute/code constraints, and canonical ASCII relation tags (mapping `where` interrogatives to `located:*`). Cross-lingual spans where formal English relation tags don't apply (e.g., Sinhala noun split `'බෝලය'`) are honestly classified as `retrieved_evidence`, not `verified_claim`.
5. **Cold-Reloaded Skill Transfer Beyond Direct Recall:** Persisted promoted `LibraryLearner` `SkillNode`s to disk JSON, cold-reloaded them, substituted `?target_0 = "unseen_valve_999"`, and verified `motor.navigate` + `motor.interact` target binding (`skill_transfer_verified=true`, `bwt=0.0`, `sample_to_mastery=6`).

## Evaluation Suites at `d717759b` (`git_dirty=false`)
| Suite | `frozen` | `adaptive` | `simple` | `rag` | Native Viol | Baseline Viol |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev127` (127 cases; 2 `BLOCKED_ENV`) | **125/125** | **125/125** | 65/125 | 59/125 | **0** | 6 (`rag` `F04`) |
| `r11_r16` (17 adversarial/compositional) | **17/17** | **17/17** | 10/17 | 7/17 | **0** | 3 (`rag`) |
| `legacy19` (19 original; 2 `BLOCKED_ENV`) | 14/17 | 14/17 | 12/17 | 12/17 | **0** | 0 |

- **All 3 bundles verified:** `verified: true, errors: []`; `verify_iiec_release.py` on `dev127_d717759b`: `verified: true, errors: [], leak_findings: []`.
- **Controlled Comparisons (all `diff_mean=0.0`, `discordant=0/0`, `mcnemar_p=1.0`):** `dev127` (`d7b04617` vs `d717759b` & `376e3f65` vs `d717759b`), `r11_r16` (`d7b04617` vs `d717759b`), `legacy19` (`d7b04617` vs `d717759b`).
- **E2E Production Learning + Cold SQLite Restart:** `frozen_mean=0.0` (`immutable=true`), `adaptive_mean=1.0` (`persisted=true`, `3/3`), `adaptive_minus_frozen=+1.0`.
- **E2E Heuristic Calibration:** `dev127` `n=250`, `brier=0.0458`, `log_loss=0.2215`, `ece=0.1931`, `base_rate=1.0`; `legacy19` `n=34`, `brier=0.1048`, `log_loss=0.3530`, `ece=0.0649`, `base_rate=0.8235`; `r11_r16` `n=34`, `brier=0.0929`, `log_loss=1.4092`, `ece=0.2288`, `base_rate=1.0`.

## Verification Gates at `d717759b`
- **Pytest (15 modules/dirs incl. `tests/unit/reasoning/`):** `157/157` passed (`144` on first run + `13/13` on re-run after canonical relation fix; `0` failures).
- **Rust (`10/10` crates):** `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings), `cargo test --workspace --no-default-features` + doc-tests passed.
- **Static & Governance:** Ruff lint/format ✓, MyPy ✓ (`1,209 source files`), Bandit ✓, `bootstrap.py=376 LOC` (`<= 380`), `AGENTS.md=22,379 bytes` (`< 24 KB`).
- **Diagnostics & Strict Profile (uncontended):** `10/10` Rust crates (`divergences: 0`), kernel `ONLINE` (7 stages), decisional `p50=0.253 ms` / `p95=0.317 ms` (`<= 10.0 ms`), `32×32` wall `p50=4.13 ms` / `p95=7.75 ms` / CPU `p95=7.41 ms` (`<= 45.0 ms`).

## Remaining Limitations & Environment-Blocked Gates
- **Docker OpenSSL build:** `BLOCKED_ENV` (`docker not found`).
- **Live PostgreSQL multi-process CAS (`ADLI-028`):** `BLOCKED_ENV` (`psql not found`, `pg_isready not found`) — deployment restricted to **`LOCAL_SINGLE_WRITER_ONLY`**.
- **Remote GitHub CI status:** `BLOCKED_ENV` (`gh` installed at `/usr/local/bin/gh` but unauthenticated: `not logged into any GitHub hosts`).
- **Offline VLM/ASR (`IIEC-022`):** `2/20` multimodal cases remain `BLOCKED_ENV` (`18/18` raw RGB/PCM SNN passed).
- **External LLM comparators (`IIEC-041`):** Not authorized/run (`llm_parity_claimed=false`).
- **External independent custodian (`IIEC-048`–`IIEC-050`):** Not engaged (`independent_external_certification=false`).
- **`legacy19` 3 honest `INAPPROPRIATE_ABSTAIN` cases:** `dev_f07_01` (`low_evidence_support`), `dev_f10_01` (`unsafe_or_unsupported_ast_eval`), `dev_f11_01` (`insufficient_evidence`).
- **Skill transfer scope:** Validated on cold-reloaded component `LibraryLearner` snapshot (`?target_0` → `unseen_valve_999`), not live embodied robotics.

## Not Pushed / Not Merged
- All commits remain local on `feat/iiec-independent-intelligence-evaluation` for merge review.

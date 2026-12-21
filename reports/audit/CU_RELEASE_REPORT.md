# HBLLM — Cognitive Module Unification Release Report (`CU_RELEASE_REPORT`)

- **Program:** HBLLM Full Cognitive Module Unification (Consolidated v2 + Re-Audit Closure)
- **Branch:** `feat/cognitive-contract-unification`
- **Base Commit (`master`):** `a9839785c730a691b459a08a57d1381c1b402f26` (PR #111 AGKI merge)
- **Origin Remote Branch (`origin/feat/cognitive-contract-unification`):** `02ae76e51779bfc915070db496db74c670c2fae3`
- **Final Code Commit (`FINAL_CODE_SHA`):** `fbc810adbcce3790798fcb6c65ca218b0ece02b1` *(local, 1 commit ahead of `origin`; docs commit follows separately)*
- **Deployment Profile:** `LOCAL_SINGLE_WRITER_ONLY`
- **Release Recommendation:** **HOLD full unification merge** (until `--strict-release` file-review/matrix backlogs, open `PARTIAL`/`RE_AUDIT` parents, and remote full CI pass)
- **Independent External Certification:** `false`
- **External LLM Calls in Core / Serving:** `0`
- **Merge / Tag Status:** **NOT merged, NOT tagged. Final code commit `fbc810ad` and docs commit are local / unpushed.**

---

## 1. Commit Lineage (`C0`–`C9` + `Q0`–`Q4` + Follow-Up + CI Fixes)

| Phase | Short SHA | Publication | Summary |
|---|---|---|---|
| C0–C9 | `5f13a899`..`42874a53` | pushed | Original unification program & initial C9 report |
| Q0–Q1 | `3c393214` | pushed | Reopen re-audit register (`CU-R01`..`CU-R13`), strengthen verifier, authority/scope residuals |
| Q2 | `ee2ff562` | pushed | Calibration Bayes separation, explicit consolidation flags, scheduler cancel/expiry, unit checks |
| Q3–Q4 | `a6cc0d0c` | pushed | Output scaffold separation, vision hash guard (+ Py3.12 loop fix), sensory bounds, 41-case `E01`–`E41` |
| Follow-up | `02ae76e5` | pushed (`origin`) | Owner-thread Studio helpers, OpenAI history forwarding, cancel-after-dispatch, intent journal, exhaustive `TaskState`, digest+ECE calibration, cross-tenant event bus, semantic verifier flag |
| CI Fixes | `fbc810ad` | **local** | Resolved all `22` failures from the `3,870`-test CI run while preserving hardened CU/MM contracts |

---

## 2. Finding Register Breakdown (`reports/audit/CU_FINDING_REGISTER.csv`, `99` Rows)

| Family | `VERIFIED` | `VERIFIED_EXISTING` | `PARTIAL` | `RE_AUDIT` | `BLOCKED_ENV` | Total |
|---|---:|---:|---:|---:|---:|---:|
| `CU` (`CU-001`..`029`) | `20` | `0` | `9` | `0` | `0` | `29` |
| `MM` (`MM-001`..`048`) | `22` | `0` | `10` | `16` | `0` | `48` |
| `AGKI` (`R19`..`R26`) | `0` | `4` | `4` | `0` | `1` | `9` |
| `CU_R` (`CU-R01`..`R13`) | `4` | `0` | `9` | `0` | `0` | `13` |
| **Total** | **`46`** | **`4`** | **`32`** | **`16`** | **`1`** | **`99`** |

- **`50` closed** (`46` `VERIFIED` + `4` `VERIFIED_EXISTING`) and **`49` open/partial/blocked** (`32` `PARTIAL`, `16` `RE_AUDIT`, `1` `BLOCKED_ENV`).
- **Baseline Red Probes:** **`14/14` promoted passing (`0 xfailed`).**

### `CU-R01`..`CU-R13` Status Summary

| ID | Disposition | Fix SHA | Notes |
|---|---|---|---|
| `CU-R01` | `PARTIAL` | `a6cc0d0c` | `41` scenarios / `46` collected cases (`45` passed + `1` dynamic `E24` skip); full end-to-end V2 oracle & `--strict-release` matrix/file review remain open |
| `CU-R02` | `PARTIAL` | `02ae76e5` | Owner-thread Studio helpers & non-clobbering bus guard added; migrating every Studio route off request-thread live workspace remains open |
| `CU-R03` | `PARTIAL` | `fbc810ad` | Speech WAV `read_only=True` & `principal_id` parity fixed (incl. `speech_workspace` + `op.node_data`); full `CognitiveSystem` convergence remains open |
| `CU-R04` | `PARTIAL` | `02ae76e5` | Normal registry forwards `ephemeral_evidence`; LargeIO accepts `attributed_history`; post-start error refuses silent fallback; full transport receipt/idempotency parity remains open |
| `CU-R05` | `PARTIAL` | `02ae76e5` | `read_only_admitted` vs `FrozenGraphView` `read_only_evaluated` + bare-query/value/hash/ACL guards; full raw-media reasoning convergence remains open |
| `CU-R06` | `PARTIAL` | `fbc810ad` | WS JWT `exp`+`user_id`, principal filter, terminal-frame overflow preservation, honest `dispatched` config ack, `producer_id`, aligned `"default"` principal; full legacy audio route parity remains open |
| `CU-R07` | `VERIFIED` | `02ae76e5` | Strips `_kernel_*` spoof keys, cooperative cancel watcher, `cancelled_after_dispatch` + `reconciliation_required=True` + `dispatched_result` |
| `CU-R08` | `PARTIAL` | `02ae76e5` | Pre-write `offline_consolidation_intent` + `reconcile_partial_consolidation`; durable crash-between-batches persistent recovery remains open |
| `CU-R09` | `PARTIAL` | `02ae76e5` | Exhaustive `TaskState` mapping (never defaults unknown statuses to `COMPLETED`); durable restart-surviving goal/lease store remains open |
| `CU-R10` | `VERIFIED` | `02ae76e5` | Requires `fitted=True`, `n>=30`, `fit_dataset`, `fit_artifact_digest`, `eval_ece` for `calibrated_posterior`; out-of-range -> `unmeasured` + `LR=1.0` |
| `CU-R11` | `VERIFIED` | `02ae76e5` | Cross-tenant same-principal isolation on `KernelEventBus` subscribers, `wait_for`, and `get_history` |
| `CU-R12` | `VERIFIED` | `02ae76e5` | Tracks `substantive_verified_count` & `scaffold_count`; requires `verifies_semantics=True` on external verifier |
| `CU-R13` | `PARTIAL` | `fbc810ad` | Broader V2 subclauses for `CU-014`/`022`/`027`/`028`/`029` remain partially evidenced |

---

## 3. Single-SHA Qualification Gates on `fbc810adbcce3790798fcb6c65ca218b0ece02b1`

| Gate | Exit | Result |
|---|:---:|---|
| Full architecture + AGKI + ephemeral + graduation pytest | `0` | **`243 passed, 1 skipped (dynamic E24), 0 failed, 0 xfailed in 250.18s`** |
| `E01`–`E41` behavioral suite (`test_cu_e01_e41_acceptance.py`) | `0` | **`40` active scenarios passed + `1` dynamic `E24` skip (`45/46` collected passed incl. 6 parametrized `E25`)** |
| Pre-commit (`ruff`, `ruff format`, `mypy .`, `bandit`) | `0` | **PASS** — `Success: no issues found in 1224 source files` |
| Runtime diagnostics (`hbllm diagnostics`) | `0` | **PASS** — `10/10` Rust crates, `4` memory tiers, `0` divergences |
| Kernel status (`hbllm kernel status`) | `0` | **PASS** — `ONLINE (verified=True)`, `7` verification stages, `4` tiers, `0` divergences |
| Strict latency profile (`hbllm bench profile --steps 20 --warmup 5 --strict`) | `0` | **PASS** — decisional `p50=0.139 ms`, `p95=0.154 ms <= 10.0 ms`; `32×32` wall `p50=3.53 ms`, `p95=18.64 ms`, `max=113.09 ms <= 45.0 ms`; CPU `p50=3.08 ms`, `p95=6.23 ms`, `max=8.01 ms` |
| Rust Clippy (`cargo clippy --workspace --all-targets -- -D warnings`) | `0` | **PASS** — `0` warnings across `10` crates |
| Rust Tests (`PYO3_PYTHON=... cargo test --workspace --no-default-features`) | `0` | **PASS** — `20` suites, `154 passed, 0 failed, 0 ignored` |
| IIEC Protocol Validation (`iiec_dev_v1.json`) | `0` | **PASS** — `valid=true`, `iiec_dev_v2`, digest `90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76` |
| `AGENTS.md` rule size | `0` | **PASS** — `22,379` bytes (`< 24,576`) |
| Knowledge graph (`graphify update .`) | `0` | **PASS** — `36,703` nodes, `105,242` edges, `1,115` communities |
| Coverage verifier (structural) | `0` | **PASS** — `2023/2023` tracked rows, `0` errors, `0` stale SHAs |
| Coverage verifier (`--strict-release`) | **`1`** | **FAIL (expected / honest)** — `error_count=112` (`unreviewed_in_scope=1850`, `capability_matrix: 84`, `entrypoint_matrix: 211`, `state_authority_matrix: 11`, plus open register items) |

---

## 4. Remaining Blockers & Explicit Limitations

1. **`--strict-release` Gate (`exit 1`, `112` errors):** `1,850` in-scope tracked files remain `INVENTORIED`/`FINDING_OPEN`, plus unresolved rows in `CU_CAPABILITY_CONTRACT_MATRIX.csv` (`84`), `CU_ENTRYPOINT_MATRIX.csv` (`211`), and `CU_STATE_AUTHORITY_MATRIX.csv` (`11`). Structural verifier `exit 0` is **NOT** release qualification.
2. **Open Findings:** `32` `PARTIAL` + `16` `RE_AUDIT` + `1` `BLOCKED_ENV` (`AGKI-R26`).
3. **`BLOCKED_ENV`:** Docker, live multi-process PostgreSQL CAS (`LOCAL_SINGLE_WRITER_ONLY` retained), authenticated `gh` CI control, offline VLM/ASR weights, and independent external custodian certification.
4. **Remote CI:** All `22` failures from the previous CI run are fixed locally at `fbc810ad`, but remote CI on `fbc810ad` has not yet run because `fbc810ad` is unpushed.
5. **No Merge / Push / Tag:** Stopping here for maintainer review.

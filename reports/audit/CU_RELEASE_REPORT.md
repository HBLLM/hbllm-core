# HBLLM — Cognitive Module Unification Release Report (`CU_RELEASE_REPORT`)

- **Program:** HBLLM Full Cognitive Module Unification (Consolidated v2 + Re-Audit Closure)
- **Branch:** `feat/cognitive-contract-unification`
- **Base Commit (`master`):** `a9839785c730a691b459a08a57d1381c1b402f26` (PR #111 AGKI merge)
- **Previous Audited Commit (`148630be`):** `148630be1d1510fc230229d8dafcdc968395b78c` (CI unit run: `3,878 passed, 2 failed` — both resolved at `5320dd44`)
- **Final Code Commit (`FINAL_CODE_SHA`):** `5320dd4409084f4dce412107e25231d219f2334f`
- **Deployment Profile:** `LOCAL_SINGLE_WRITER_ONLY`
- **Release Recommendation:** **HOLD full unification merge** (until `--strict-release` file-review/matrix backlogs, open `PARTIAL` parents, and remote full CI pass)
- **Independent External Certification:** `false`
- **External LLM Calls in Core / Serving:** `0`
- **Merge / Tag Status:** **NOT merged, NOT tagged. Stopped for maintainer review.**

---

## 1. Key Remediation Commits Since `fbc810ad`

| Short SHA | Summary |
|---|---|
| `148630be` | Wired async Studio commits, canonical dialogue ACL, full request idempotency, unified observation admission, WS principal/producer scope, `CapabilityExecutionContext`, compensating consolidation, atomic scheduler + DST, calibration manifest, `EventBusAdminGrant`, 16 `MM-*` hardening fixes, new `test_cu_integrated_runtime_acceptance.py` |
| `539ab511` | **P0 `CU-R12`:** eliminated in-process `exec()` from `IndependentExecutionVerifier` (runs strictly inside `run_sandboxed_python` subprocess sandbox, no net/fs/subprocess, bounded CPU/mem/timeout) + HMAC-SHA256 attested `SemanticVerificationEvidence` (cleared per call). **P0 `CU-R11`:** live grant-token revalidation on every `EventBus.publish` dispatch + immediate pruning of bound subscriptions on `revoke_admin_grant`. Canonical `Scope.allows_principal` enforcing `Scope.user_id`/`security_level` + legacy `owner_principal_id`. Canonical dialogue precedence (never overrides denial), full request digest + atomic in-flight idempotency reservation, `payload_hash_kind` authoritative overwrite, observation admission before live bridge, trusted WS `producer_id`, read-only live speech dialogue, manifest-bound calibration parameters, atomic scheduler persistence + scalar rejection, `MM-032`/`MM-035`/`MM-043` edge hardening, unused live `ws` removed in `canvas.py` |
| `5320dd44` | **CI `test_f02` fix:** aligned HTTP & WS JWT claim precedence (`principal_id -> user_id -> sub`) in `hbllm/serving/auth.py` and `hbllm/serving/studio/multimodal.py` |

---

## 2. Finding Register Breakdown (`reports/audit/CU_FINDING_REGISTER.csv`, `99` Rows)

| Family | `VERIFIED` | `VERIFIED_EXISTING` | `PARTIAL` | `RE_AUDIT` | `BLOCKED_ENV` | Total |
|---|---:|---:|---:|---:|---:|---:|
| `CU` (`CU-001`..`029`) | `20` | `0` | `9` | `0` | `0` | `29` |
| `MM` (`MM-001`..`048`) | `22` | `0` | `26` | `0` | `0` | `48` |
| `AGKI` (`R19`..`R26`) | `0` | `4` | `4` | `0` | `1` | `9` |
| `CU_R` (`CU-R01`..`R13`) | `3` | `0` | `10` | `0` | `0` | `13` |
| **Total** | **`45`** | **`4`** | **`49`** | **`0`** | **`1`** | **`99`** |

- **`49` closed** (`45` `VERIFIED` + `4` `VERIFIED_EXISTING`), **`49` honestly `PARTIAL`** (`0` `RE_AUDIT` remaining — all 16 `MM-*` rows hardened and honestly kept `PARTIAL` where broader original subclauses remain open), and **`1` `BLOCKED_ENV`** (`AGKI-R26`).
- **Baseline Red Probes:** **`14/14` promoted passing (`0 xfailed`).**

---

## 3. Single-SHA Qualification Results on `5320dd4409084f4dce412107e25231d219f2334f`

| Gate | Exit | Observed Result |
|---|:---:|---|
| Pre-commit (`ruff`, `ruff format`, `mypy .`, `bandit`) | `0` | **PASS** — `Success: no issues found in 1225 source files`; `0` Bandit warnings |
| Runtime diagnostics (`hbllm diagnostics`) | `0` | **PASS** — `10/10` Rust crates, `4` tiers, `0` divergences |
| Kernel status (`hbllm kernel status`) | `0` | **PASS** — `ONLINE (verified=True)`, `7` verification stages, `4` tiers, `0` divergences |
| IIEC Protocol Validation (`iiec_dev_v1.json`) | `0` | **PASS** — `valid=true`, `iiec_dev_v2`, digest `90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76` |
| `AGENTS.md` rule size | `0` | **PASS** — `22,379` bytes (`< 24,576`) |
| Latency profile (`hbllm bench profile --steps 20 --warmup 5 --strict`) | `1` *(host load `51.66`)* | Decisional `p50=0.271 ms`, `p95=1.257 ms <= 10.0 ms` (`budget_met=True`, `all_native_available=True`, `all_parity_verified=True`); `CPU E2E p50=5.54 ms`, `p95=11.57 ms`, `max=11.77 ms`; `Wall E2E p50=7.83 ms`, `p95=56.24 ms`, `max=87.12 ms` (`e2e_budget_met=False` under external host load `51.66`) |
| Rust Clippy + Workspace Tests (`539ab511`, unchanged Rust at `5320dd44`) | `0` | **PASS** — `0` warnings, `10/10` crates passed (`--no-default-features`) |
| Prior `148630be` Full CI Unit Run | `1` | `3,878 passed, 2 failed` (`test_e22` stale ledger + `test_f02` JWT claim precedence) — both fixed at `5320dd44` + this docs commit |
| `E01`–`E41` acceptance suite (incl. `test_e22`) on `5320dd44` | `0` | **PASS** — `46 passed, 1 skipped, 1 warning in 32.65s` (`E24` Docker/PostgreSQL `BLOCKED_ENV`) |
| Core 8-file qualification suite on `5320dd44` (`74` collected) | `1` *(host load)* | `73 passed, 1 failed` in `449.54s` (`test_cu_r12_sandboxed_verifier_blocks_hostile_hang_and_tampered_evidence` hit `timeout_s=1.5` under host load spike `77.76`; standalone diagnostic `STATUS: verified`, `SUBSTANTIVE: True`; targeted rerun **`1 passed, 15 deselected in 21.77s`**) |
| Coverage verifier (structural) | `0` | **PASS** — `2,024/2,024` tracked rows, `0` missing, `0` extra, `0` stale SHAs |
| Coverage verifier (`--strict-release`) | **`1`** | **FAIL (expected / honest)** — `error_count=116` (`unreviewed_in_scope=1850`, `capability_matrix: 84`, `entrypoint_matrix: 211`, `state_authority_matrix: 8`, plus `49` `PARTIAL` + `1` `BLOCKED_ENV`) |

---

## 4. Remaining Blockers & Merge Decision

1. **`--strict-release` Gate (`exit 1`, `116` errors):** `1,850` in-scope tracked files remain `INVENTORIED`/`FINDING_OPEN`, plus unresolved matrix rows (`84` capabilities, `211` entrypoints, `8` state stores).
2. **Open `PARTIAL` Scope:** `49` findings honestly retained `PARTIAL` for broader multi-route/durable/cross-module/native-ABI V2 subclauses.
3. **`BLOCKED_ENV`:** Live Docker / multi-process PostgreSQL CAS (`LOCAL_SINGLE_WRITER_ONLY`), remote CI confirmation on `5320dd44`, offline VLM/ASR weights, and independent external custodian certification.
4. **No Merge / Push / Tag:** Stopping cleanly for maintainer review.

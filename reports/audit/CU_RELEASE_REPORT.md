# HBLLM — Cognitive Module Unification Release Report (`CU_RELEASE_REPORT`)

- **Program:** HBLLM Full Cognitive Module Unification (Consolidated v2 + Re-Audit Closure)
- **Branch:** `feat/cognitive-contract-unification`
- **Base Commit (`master`):** `a9839785c730a691b459a08a57d1381c1b402f26` (PR #111 AGKI merge)
- **Previous Audited Commit (`6a340587`):** `6a340587bdd1d118d1ad2fbc3a5d3a77408287ec` (re-audit flagged missing-session idempotency drift, in-memory Large-I/O ownership, single-interpreter oracle, non-CAS rollback, edge-scope filtering, bus issuance boundary, and voice/fuser residuals)
- **Final Code Commit (`FINAL_CODE_SHA`):** `663edc08797ad5a91551cf1c425291f760eb4c56`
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
| `539ab511` | Eliminated in-process `exec()` from `IndependentExecutionVerifier`, added HMAC-SHA256 `SemanticVerificationEvidence`, live `EventBus` grant-token revocation/pruning, canonical `Scope.allows_principal`, full request digest + atomic in-flight idempotency, `MM-032`/`MM-035`/`MM-043` hardening |
| `5320dd44` | Aligned HTTP & WS JWT claim precedence (`principal_id -> user_id -> sub`) in `hbllm/serving/auth.py` and `hbllm/serving/studio/multimodal.py` |
| **`6a340587`** | **P0 `CU-R04`:** restored reachable canonical OpenAI SSE `StreamingResponse` (bounded chunks, zero brain fallback on canonical hit/denial), joined durable `TaskIdempotencyStore` with `mark_unknown` post-dispatch protection, full `OpenAICompletionRequest` digest (`temperature`, `max_tokens`, `user`, `stream`, `messages`), `stream=True` replay/409/403, `LargeIOService` doc owner ACL. **P0 `CU-R12`:** bounded subprocess output streaming + `_DrvBoundedOut`, nonce-isolated candidate/oracle driver blocking `sys.exit(0)` and stdout marker forgery, authority-token-gated `issue_attested` + `test_manifest_digest`, `strict_isolation=True` default (`strict_rlimits=False` on macOS). **`CU-R02..R11` & `MM-032/035`:** principal-scoped `FrozenGraphView` in `read_studio_snapshot_on_tenant`, `learn-visual`/`learn-speech` owner routing, fail-closed `Scope.allows_principal` for `USER`/`DEVICE` default `user_id` + `device_id`/`workspace_id`, single canonical `multimodal_dialogue_endpoint` authority, `commit_unknown_speech=False` default, full node+edge compensating rollback, `require_typed_receipt` proof key check, mandatory 5-field calibration manifest binding, guarded async `EventBus` dispatch + revoke task cancellation, `VoiceStreamBridge` `turn_id` + empty `is_final=True`, `PerceptionFuser` per-`clock_domain` pruning (incl. `wall_utc`). Added 4 end-to-end regression tests |
| **`111477fe`** | **CI `5320dd44` follow-up fixes:** added `FrozenGraphView.all_nodes()` / `all_edges()` read-parity methods in `hbllm/hcir/reasoning/operators/base.py` (fixing `test_studio_canvas_ws_http_and_derender_endpoints`), and emitted `CLEAR` with `base_revision=0, target_revision=rev` in `SoundscapeSessionHub.snapshot_patch()` & `CanvasSessionHub.snapshot_patch()` (fixing `test_studio_soundscape_ws_http_derender_and_synthesize`). Verified all 4 CI failures (`test_e22`, `test_serving_and_blackbox_unified_over_cognitive_system`, soundscape, canvas) + related hub security suites (`55 passed`) |
| **`663edc08`** | **Re-audit `6a340587` P0/P1 boundary hardening (14 files, `+1278/-112`):** owner-thread `FrozenGraphView` projection/verification in `soundscape.py` + `base_revision` & typed HTTP `409`; `TaskIdempotencyStore.complete` CAS (`in_progress -> completed`); stable `idem_session_scope` & `X-Session-Id` header on `/v1/chat/completions` + durable idempotency on `/v1/chat/stream`; durable SQLite `large_io_doc_owners` table in `LargeIOService`; `_APPROVED_SUBSTANTIVE_PROFILES` gate + two-domain host-evaluated `OracleTestCase` path in `output_compiler.py`; pre-commit `offline_consolidation_batch_intent`, `offline_consolidation_batch_uncertain`, and canonical SHA-256 content-digest CAS conflict quarantine (`post_node_digests`/`post_edge_digests`) in `executive_runtime.py`; fail-closed non-default `workspace_id` in `Scope.allows_principal`; `is_edge_visible()` enforcing edge `properties` + `properties["scope"]` in `FrozenGraphView.from_graph`; device/workspace forwarding in `read_studio_snapshot_on_tenant`; optional `authority_token` issuance gate on `KernelEventBus`; `event_id`-scoped dedup + single `is_final=True` marker on `_on_stream_end` in `VoiceStreamBridge`; `received_mono` stalled-source expiry for external clock domains in `PerceptionFuser`. Added 4 end-to-end regression tests |

---

## 2. Finding Register Breakdown (`reports/audit/CU_FINDING_REGISTER.csv`, `99` Rows)

| Family | `VERIFIED` | `VERIFIED_EXISTING` | `PARTIAL` | `RE_AUDIT` | `BLOCKED_ENV` | Total |
|---|---:|---:|---:|---:|---:|---:|
| `CU` (`CU-001`..`029`) | `20` | `0` | `9` | `0` | `0` | `29` |
| `MM` (`MM-001`..`048`) | `22` | `0` | `26` | `0` | `0` | `48` |
| `AGKI` (`R19`..`R26`) | `0` | `4` | `4` | `0` | `1` | `9` |
| `CU_R` (`CU-R01`..`R13`) | `0` | `0` | `13` | `0` | `0` | `13` |
| **Total** | **`42`** | **`4`** | **`52`** | **`0`** | **`1`** | **`99`** |

- **`46` closed** (`42` `VERIFIED` + `4` `VERIFIED_EXISTING`), **`52` honestly `PARTIAL`** (`CU-R10`, `CU-R11`, `CU-R12` reopened to `PARTIAL` per `5320dd44` re-audit; `0` `RE_AUDIT` remaining), and **`1` `BLOCKED_ENV`** (`AGKI-R26`).
- **Baseline Red Probes:** **`14/14` promoted passing (`0 xfailed`).**

---

## 3. Single-SHA Qualification Results on `6a340587bdd1d118d1ad2fbc3a5d3a77408287ec`

| Gate | Exit | Observed Result |
|---|:---:|---|
| Pre-commit (`ruff`, `ruff format`, `mypy .`, `bandit`) | `0` | **PASS** — `18 files already formatted`; `Success: no issues found in 1225 source files`; `0` Bandit errors |
| Runtime diagnostics (`hbllm diagnostics`) | `0` | **PASS** — `10/10` Rust crates compiled, `4` memory tiers active, `0` divergences |
| Kernel status (`hbllm kernel status`) | `0` | **PASS** — `ONLINE (verified=True)`, `7` verification stages, `4` tiers, `0` divergences |
| `AGENTS.md` rule size | `0` | **PASS** — `22,379` bytes (`< 24,576`) |
| Integrated acceptance suite (`test_cu_integrated_runtime_acceptance.py`) | `0` | **PASS** — **`20 passed, 1 warning in 41.35s`** (`6a340587`) |
| 7 studio/hub/invariant suites on `111477fe` | `0` | **PASS** — **`55 passed, 1 warning in 170.65s`** (`test_homoiconic_invariants`, `test_bidirectional_symbolic_audio`, `test_bidirectional_symbolic_canvas`, `test_audio_v2_hub_security`, `test_visual_v2_epistemic_grounding_and_security`, `test_openworld_bidirectional_and_studio`, `test_cu_integrated_runtime_acceptance`) |
| 19-path affected pytest sweep on `663edc08` (`446` collected) | `0` *(after 4 fixes)* | Initial run `441 passed, 1 skipped (E24), 4 failed` (`409.35s`) → fixed content-digest CAS (`_canonical_entity_digest`), `getattr(api_req, "headers", None)`, `offline_consolidation_batch_intent` assertion, `hbllm.serving.auth.JWTAuthMiddleware` import, and `edge.properties["scope"]` check → reruns **`3 passed, 1 failed` → `1 passed` (`92.42s`)** |
| 15-path affected pytest sweep (`413` collected) | `0` *(after 3 fixes)* | Initial pre-commit run: `409 passed, 1 skipped (E24), 3 failed` (`wall_utc` domain, `_DrvBoundedOut`, test fixture `HCIREdge` fields); all 3 fixed and verified green individually prior to `6a340587` |
| Rust Clippy + Workspace Tests (`539ab511`, unchanged Rust at `6a340587`) | `0` | **PASS** — `0` warnings, `10/10` crates passed (`--no-default-features`) |
| Coverage verifier (structural) | `0` | **PASS** — `2,024/2,024` tracked rows, `0` missing, `0` extra, `0` stale SHAs *(verified after docs commit)* |
| Coverage verifier (`--strict-release`) | **`1`** | **FAIL (expected / honest)** — recorded verbatim after docs commit (`unreviewed_in_scope=1850`, unresolved matrix rows, `52` `PARTIAL`, `1` `BLOCKED_ENV`) |

---

## 4. Remaining Blockers & Merge Decision

1. **`--strict-release` Gate (`exit 1`, `116` errors):** `1,850` in-scope tracked files remain `INVENTORIED`/`FINDING_OPEN`, plus unresolved matrix rows (`84` capabilities, `211` entrypoints, `8` state stores).
2. **Open `PARTIAL` Scope:** `52` findings honestly retained `PARTIAL` for broader multi-route/durable/cross-module/native-ABI/isolation V2 subclauses (including `CU-R10`, `CU-R11`, `CU-R12` reopened per `5320dd44` re-audit).
3. **`BLOCKED_ENV`:** Live Docker / multi-process PostgreSQL CAS (`LOCAL_SINGLE_WRITER_ONLY`), remote CI confirmation on `663edc08`, offline VLM/ASR weights, and independent external custodian certification.
4. **No Merge / Push / Tag:** Stopping cleanly for maintainer review.

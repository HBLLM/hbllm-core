# HBLLM — Cognitive Module Unification Release Report (`CU_RELEASE_REPORT`)

- **Program:** HBLLM Full Cognitive Module Unification (Consolidated v2 + Re-Audit Closure)
- **Branch:** `feat/cognitive-contract-unification`
- **Base Commit (`master`):** `a9839785c730a691b459a08a57d1381c1b402f26` (PR #111 AGKI merge)
- **Previous Audited Commit (`dc1f77d4`):** `dc1f77d4d350645e9b0bb000ba8883103dea976b` (resolved 12 integration failures locally; remote CI `run 50942498193` passed Rust/Ruff but failed `pip-audit` on `Pillow 13.0.0` `CVE-2026-137940`, skipping Python suites; re-audit flagged ungated `dispatch_action_async`, agent self-attestation, non-durable effect ledger, post-navigation collection ACL, and ambiguous legacy `oai_chat:%` lookup)
- **Final Code Commit (`FINAL_CODE_SHA`):** `ce710782029885aca2683b37dec095da57fc3dda`
- **Deployment Profile:** `LOCAL_SINGLE_WRITER_ONLY`
- **Release Recommendation:** **HOLD full unification merge** (until PyPI ships Pillow `>=13.1.0` for `CVE-2026-137940` or maintainer signs off temporary waiver, plus `--strict-release` review/matrix backlogs, open `PARTIAL` parents, and remote full CI pass)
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
| **`81dd5ab8`** | **Re-audit `c786f70c` data-loss, safety & production-boundary fixes (14 files, `+741/-124`):** per-turn `_buffers` + fragment-level admission dedup BEFORE `_SentenceBuffer` + per-sentence chunk IDs + `_terminated_turns` duplicate-end suppression (`MM-032`); server-issued `hbllm_session_id` echoed on replay + enforced `store.complete` CAS (`409` on rejection, cache never poisoned) + distinct `route_scope` (`oai_chat` vs `chat_stream`) + full `ChatRequest` digest + no release before brain bus + Postgres fail-closed / legacy unowned doc quarantine / `ingest_collection_document` owner ACL (`CU-R04`); uncertain-batch quarantine + per-batch sequential reverse CAS rollback + `cur_n is None` conflict check (`CU-R08`); `_APPROVED_SUBSTANTIVE_ORACLES` blocking legacy `test_code=` from `substantive_verified=True` + unique `case_id`/deep-copied `OracleTestCase` manifest + strict observation count/duplicate rejection (`CU-R12`, migrated 4 legacy test sites); unconditional `owner_principal_id` & malformed-scope fail-closed on `is_edge_visible()`; structured `extract_principal_context(request)` in `canvas.py`/`soundscape.py`; mandatory kernel-bound `authority_token` on `KernelServices.create_default().event_bus` (`issue_event_bus_admin_grant()`); `received_mono` expiry across ALL clock domains (`MM-035`). Added 5 end-to-end regression tests |
| **`dc1f77d4`** | **Re-audit `eb3f9f46` motor/driver unification + 5 residuals (17 files, `+1369/-145`):** added `NoOpRenderer`, `DiscreteDeviceRenderer`, finite coordinate/bbox checks (`renderers.py`); gateway-signed single-use dispatch MAC (`gateway.py`); grounded target/pose resolution & pending-record safety in `bridge.py`; extracted `hbllm/drivers/motor_authorization.py` (`cognitive_blackbox.py` `2,546` LOC); gated `execute_cognitive_step`/`execute_mimo_step` (`manager.py`); pinned legacy `test_code=` to `legacy_single_interpreter_structural` (`CU-R12`); upgrade-safe `oai_chat:%` lookup (`CU-R04`); principal filtering in `large_io_service.py` (`CU-R04`/`CU-005`); late-fragment/concurrent-end/per-turn state in `voice_stream_bridge.py` (`MM-032`); fail-closed default `event_bus` & caller proof on `issue_event_bus_admin_grant` (`CU-R11`). Local `tests/integration/`: `88 passed, 2 skipped`. *(Remote CI `50942498193` failed `pip-audit` on `Pillow 13.0.0` `CVE-2026-137940`.)* |
| **`ce710782`** | **Re-audit `dc1f77d4` central manager authority, durable ledger, pre-reasoning ACL & Pillow guard (25 files, `+1675/-110`):** bumped `pyproject.toml` to `Pillow>=13.0.0`, added `hbllm/perception/safe_image.py` (blocks untrusted `TIFF`/mode-`I` & pixel bombs, `0` `ImageMath` usage), wired into `vision_node.py`/`scene/de_renderer.py`/`scene/ocr.py`/`motion/de_renderer.py`, documented `docs/security/pillow-cve-2026-137940-advisory.md` (no unapproved `pip-audit` suppression); added `OperationLifecycleState` + immutable `ExecutionEnvelope` (`actions.py`) & durable SQLite `EffectOperationLedger` (`effect_operation_ledger.py`); bounded `MAX_TRAJECTORY_WAYPOINTS=256`, `MAX_STEP_DISTANCE=1e4`, finite positive speed & whole-path `forbidden_regions` (`renderers.py`/`gateway.py`); separated device vs target pose & tracked `pending_execution_records` (`bridge.py`/`state.py`); enforced single manager-owned authority + `driver_generation` fencing + `UNKNOWN` quarantine across single, MIMO, AND `dispatch_action_async` (`manager.py`, `device_router.py`); fail-closed `driver_dispatched=False` & non-polluting denial feedback (`motor_authorization.py`/`cognitive_blackbox.py`); pre-reasoning `authorized_doc_ids` in `ContextNavigatorOperator` & `CollectionConflictAnalyzer`, `visibility='public'` + `forget_collection_document`, principal ACL on conflict/escalation/replay routes (`require_principal=True`), and fail-closed conflict on ambiguous multiple legacy `oai_chat:%` rows (`task_idempotency_store.py`) |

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

## 3. Single-SHA Qualification Results on `ce710782029885aca2683b37dec095da57fc3dda`

| Gate | Exit | Observed Result |
|---|:---:|---|
| Pre-commit (`ruff`, `ruff format`, `mypy .`, `bandit`) | `0` | **PASS** — `23 files already formatted`; `Success: no issues found in 1228 source files`; `0` Bandit warnings |
| Full integration suite (`tests/integration/`) | `0` | **PASS** — **`89 passed, 2 skipped, 2 warnings in 104.33s`** (all 12 prior CI `eb3f9f46` failures resolved + spy/async/ledger/non-polluting tests green) |
| Runtime diagnostics (`hbllm diagnostics`) | `0` | **PASS** — `10/10` Rust crates compiled, `4` memory tiers active, `0` divergences |
| Kernel status (`hbllm kernel status`) | `0` | **PASS** — `ONLINE (verified=True)`, `7` verification stages, `4` tiers, `0` divergences |
| IIEC validation (`iiec_dev_v1.json`) | `0` | **PASS** — `valid=true`, `protocol_id=iiec_dev_v2`, digest `90575aab53341510743d2c2dbc9c36f5af225435290165b6c0ab6052ca1bfc76` |
| `AGENTS.md` rule size | `0` | **PASS** — `22,379` bytes (`< 24,576`) |
| `pip-audit` (`Pillow==13.0.0`, no suppression) | **`1`** | **BLOCKED_UPSTREAM** — `CVE-2026-137940` (`GHSA-rr9w-vmjp-9cg9`, `last_affected: 13.0.0`, fix `13.1.0` not yet on PyPI); runtime mitigated via `safe_image.py` + `0` `ImageMath` usage |
| Historical 222-test affected unit sweep (pre-commit) | `0` *(after 2 fixes)* | Initial `220 passed, 2 failed` (`175.55s`); fixed empty-ACL `abstained=True` in `large_io_service.py` & `DecompressionBombError -> ValueError` in `safe_image.py`; rerun **`2 passed in 8.78s`** |
| Historical `test_cu_integrated_runtime_acceptance.py` (`81dd5ab8`) | `0` | **PASS** — `29 passed, 1 warning in 86.49s` |
| Historical Rust Clippy + Workspace Tests (`539ab511`, unchanged Rust at `ce710782`) | `0` | **PASS** — `0` warnings, `10/10` crates passed (`--no-default-features`) |
| Coverage verifier (structural) | `0` | **PASS** — `2,028/2,028` tracked rows, `0` missing, `0` extra, `0` stale SHAs *(verified after docs commit)* |
| Coverage verifier (`--strict-release`) | **`1`** | **FAIL (expected / honest)** — recorded verbatim after docs commit (`unreviewed_in_scope=1850`, unresolved matrix rows, `52` `PARTIAL`, `1` `BLOCKED_ENV`) |

---

## 4. Remaining Blockers & Merge Decision

1. **Upstream Dependency CVE (`CVE-2026-137940` / `Pillow 13.0.0`):** `pip-audit --strict` fails until Pillow `13.1.0` publishes on PyPI (or maintainer signs off a temporary waiver). CI `pip-audit` is intentionally NOT suppressed.
2. **`--strict-release` Gate (`exit 1`):** `1,850` in-scope tracked files remain `INVENTORIED`/`FINDING_OPEN`, plus unresolved matrix rows (`84` capabilities, `211` entrypoints, `8` state stores).
3. **Open `PARTIAL` Scope:** `52` findings honestly retained `PARTIAL` for broader multi-route/durable/cross-module/native-ABI/isolation V2 subclauses.
4. **`BLOCKED_ENV`:** Live Docker / multi-process PostgreSQL CAS (`LOCAL_SINGLE_WRITER_ONLY`), remote CI confirmation on `ce710782`, offline VLM/ASR weights, and independent external custodian certification.
5. **No Merge / Push / Tag:** Stopping cleanly for maintainer review.

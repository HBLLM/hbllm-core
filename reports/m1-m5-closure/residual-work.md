# Residual Work & Out-of-Scope Register (M1–M5 Closure)

Separates **direct M1–M5 closure defects** from **M6 Python removal**, **deep-audit / row-level test-port follow-ups**, **owner-decision product routes**, **optional capabilities**, and **external validation blockers**. No item below is hidden or deleted; all original register IDs remain linked in `reports/migration-current/`.

---

## 1. Direct M1–M5 Code / Verification / Contract Gaps

1. **Owner Review Required on `103` `RETIRED_NON_CORE_410` Routes (M5, `OWNER_REVIEW_REQUIRED`):**
   - Register: `reports/migration-current/entrypoint_closure_211.tsv` & `reports/m1-m5-closure/route-dispositions.tsv` (now includes `proposed_disposition`: `KEEP=80`, `ALIAS=28`, `RETIRE=15`, `NEEDS_OWNER_DECISION=88`).
   - Warnings added to `docs/guides/flutter-app.md` & `docs/api/serving.md`; **0/103 owner-signed approvals**.
   - Action: Product owner must sign off on each route before retiring or deleting callers.
2. **Closed-Loop Pack 04 & Pack 05 Parity Runners (M4, `PARTIAL`):**
   - Done in sprint: delete-before-add STRIPS planner, `DirichletRiskPosterior`, SSP Bellman wrapper (`planner_mode: "strips"|"ssp"` on `planning.generate_candidates`), multi-turn discourse tracking, and 4-step unknown resolution (`m4_discourse_and_strips_ssp` `3/3`, `m5_doc_extract_and_planning` `2/2`, `planner_and_world_predict` `1/1`).
   - Remaining: full closed-loop 40-episode Pack 04 Rust runner against Python `UniversalSymbolicPlanner` and full Pack 05 conversational response-text parity runner.
3. **YAML Adapter & Full Typed-Node Golden Suite (M2, `PARTIAL`):**
   - Done in sprint: arbitrary-precision `BigInt` (exact raw-JSON BLAKE3 matching Python) and all 28 Python `_MULTILINE_HEADS` (`18/18` codec tests).
   - Remaining: native YAML-to-HCIR adapter and full byte-level Python typed-node golden suite; VFR source PTS preservation in `video_decoder.rs`.
4. **External Transport Profile (M5, `OPEN`):**
   - Done in sprint: pure-Rust `/FlateDecode` PDF and bounded ZIP/DOCX/XLSX/EPUB extractors (`flate2 1.1.9`, bomb/CRC/traversal/encrypted negatives).
   - Remaining: two-peer live ICE/TURN WebRTC signaling and authorized live HTTP web fetch (currently loopback/offline-fixture verified only).
5. **Hosted Linux CI Execution & `strict-release-gate` on Final Candidate SHA (M1/M3/M5):**
   - Done in sprint: workspace `cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings` exit `0` across all 15 crates; S3 replay `VERIFIED_NATIVE_S3_EXECUTED` (`ok=true`); isolated `af965003` oracle `PASS` (`diffs=[]`, zero oracle-module diff vs `88842481`); `Dockerfile.native --locked` + `docker-native-smoke` CI job authored.
   - Remaining: push branch & run hosted Linux `ext4` CI (`rust`, `test`, `integration`, `strict-release-gate`, `dependency-audit`, `docker-native-smoke`) once GitHub auth is available (`gh auth status` reports not logged in locally).
   - Note: `oracle_replay_support` remains `UNSUPPORTED_NO_EVENT_REPLAY_API_AT_88842481` at both `88842481` and `af965003` (baseline lacks event-level replay API).

---

## 2. External Validation Blockers (`BLOCKED`)

| Item | Register / Ref | Required External Dependency | Closure Action |
| :--- | :--- | :--- | :--- |
| Licensed recorded multimodal dataset (audio/image/video) | `native-parity-inventory.md`, `modality-validation.tsv` | Approved real-world recorded dataset (with license) | Run `eval-multimodal` and `v21` harness on recorded media and log exact metrics. |
| Physical microphone / camera / sensor / actuator hardware | `motor_calibration.py`, `modality-validation.tsv` | Approved physical hardware test rig + emergency stop | Execute `DeviceDispatchOwner` + hardware calibration tests on real hardware. |
| Python-free standalone container image runtime check | `deploy/rust-standalone/Dockerfile.native` | Docker / OCI builder daemon (not installed locally) | Build & smoke-test `Dockerfile.native` in CI or a Docker-equipped host; verify zero Python inside runtime image. |
| `AGKI-R26` | `finding_register_current_99.tsv` (`BLOCKED_ENV`) | Environment prerequisite documented in `reports/audit/AGKI_RELEASE_REPORT.md` | Execute in target environment and record receipt. |
| `Pillow` CVE-2026-137940 (`vision` optional extra) | `docs/security/pillow-cve-2026-137940-advisory.md` | Upstream fixed `Pillow` release (`>=13.1.0` not yet on PyPI per `m1-proof-packet.md`) | Upgrade optional `[vision]` pin once upstream releases fix; keep lazy import + `safe_image.py` guard. |

---

## 3. Optional / Intentionally Fail-Closed Capabilities

- **`code.python_ast` (`capability_closure_84.tsv`, 1/84):** Marked `UNAVAILABLE_FAIL_CLOSED` (`FAIL_CLOSED_NO_PYTHON`) by design in `rust/hcir_vm/src/capability_handlers.rs` so the pure-Rust core never invokes Python AST execution.

---

## 4. Deep-Audit & Row-Level Test-Port Follow-Ups (Not Blocking Pure-Rust Core Function)

- **`finding_register_current_99.tsv`:** `52` rows remain `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN` (`46` `VERIFIED_BASELINE_PRESERVED`, `1` `BLOCKED_ENV`). Each requires row-level audit closure beyond the native probe.
- **`test_port_current_3600.tsv`:** `1,617` `OPEN_NEEDS_ROW_LEVEL_RUST_PORT` + `1,738` `OPEN_NEEDS_ROW_LEVEL_PORT` rows (`245` `PYTHON_ARCH_GATE_ACTIVE` become compile-time Cargo/Clippy/forbid-unsafe guarantees in Rust). The `424`-vector golden conformance bundle (`scripts/export_rust_conformance.py`, commit `ca802361`) accelerates batch porting without manually rewriting every pytest file.
- **`discovery_summary_51680.tsv`:** `51,680` discovery records (`dependencies` 16,135, `enum-values` 1,967, `groups` 105, `literal-candidates` 405, `review-signals` 14,385, `route-decorators` 207, `sql-candidates` 85, `symbols` 18,391) remain `OPEN_M6_REVIEW`.

---

## 5. M6 Work Deliberately Excluded from M1–M5

- **G11 (`reports/migration-progress/architecture.tsv`):** Remove remaining Python runtime (`699` `.py` files in `hbllm/`), Python plugins (`313` `.py` files in `plugins/`), and classify `106` `OPEN_NEEDS_CLASSIFICATION` rows in `inventory_current_2028.tsv`.
- **Legacy `CU_FILE_COVERAGE_LEDGER.csv` sync:** Pre-existing `test_e22_coverage_verifier_integrity_and_iiec_confidence_kind` failure reported 5 stale blob SHAs + 2 missing entries under `rust/hcir_node/` (`auth.rs`, `hcir_handlers.rs`, `lib.rs`, `server.rs`, `state_persist.rs`, `cognition_api.rs`, `cognition_propose_and_outcome.rs`).

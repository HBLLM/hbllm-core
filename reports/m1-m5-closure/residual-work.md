# Residual Work & Out-of-Scope Register (M1–M5 Closure)

Separates **direct M1–M5 closure defects** from **M6 Python removal**, **deep-audit / row-level test-port follow-ups**, **owner-decision product routes**, **optional capabilities**, and **external validation blockers**. No item below is hidden or deleted; all original register IDs remain linked in `reports/migration-current/`.

---

## 1. Direct M1–M5 Code / Verification / Contract Gaps

1. **`cargo clippy --locked --workspace --no-default-features --all-targets -- -D warnings` failure on `ca802361` (FAIL, fixable in 1 line):**
   - Location: `rust/hcir_vm/tests/capability_matrix_84_acceptance.rs:1010` (`&sim_dir.join("ws.snap")` → `sim_dir.join("ws.snap")`, `clippy::needless_borrows_for_generic_args`).
   - Action: Fix after current workspace test run finishes and re-run clippy cleanly.
2. **Owner Review Required on `103` `RETIRED_NON_CORE_410` Routes (M5, `OWNER_REVIEW_REQUIRED`):**
   - Register: `reports/migration-current/entrypoint_closure_211.tsv` & `reports/m1-m5-closure/route-dispositions.tsv`.
   - Finding: `0/103` owner-signed approvals; caller audit confirms **`61/103`** still have external references in repository docs/tests (including `docs/guides/flutter-app.md` and `docs/api/serving.md` for `/studio/voice/speakers*`, `/v1/notifications*`, `/studio/canvas*`, `/studio/audio*`, `/studio/sensory*`, `/studio/motion*`, `/studio/multimodal/ws`).
   - Action: Product owner must sign off on each route (keep/alias/implement natively/retire) and update `docs/guides/flutter-app.md` & `docs/api/serving.md` before retiring.
3. **Compressed Document Codecs (`rust/hcir_node/src/doc_extract.rs`, M5 `OPEN`):**
   - FlateDecode-only/encrypted PDF, `.docx`, `.xlsx`, and `.epub` currently return explicit HTTP `501` (`UnavailableProvider`).
   - Action: Either formally classify OOXML/EPUB/compressed PDF as optional external adapters or add an audited pure-Rust decoder crate.
4. **Non-Additive / Delete-Effect STRIPS & SSP Parity in Pure Rust (M4/M5 `PARTIAL`):**
   - Per `docs/architecture/native-parity-inventory.md`, Rust `capability_port::plan_capability` implements strict additive Dijkstra + forward simulation, whereas Python's `UniversalSymbolicPlanner` (`hbllm/hcir/planning/universal.py`) implements Dirichlet risk posteriors, SSP start-state Bellman backups, and delete-effect STRIPS.
   - Action: Port against Pack 04 of `build/rust_conformance_bundle/` (`40` episodes, incl. restored `language_goal_dev` `8/9/8` steps).
5. **Deeper Multilingual Discourse Pragmatics & Codec Edge Cases (M2/M4 `PARTIAL`):**
   - `hcir_codec`: arbitrary-precision integer parity, full typed-node/YAML parity, and `_MULTILINE_HEADS` layout deltas vs Python `sexpr.py`.
   - `hcir_cognition`: VFR source PTS preservation and deeper multi-turn discourse pragmatics / 4-step unknown-instruction resolution vs Python.
6. **External Transport Profile (M5 `OPEN`):**
   - Two-peer live WebRTC signaling and authorized live HTTP web fetch remain loopback/offline-fixture verified only.
7. **Historical `af965003` Oracle Comparison & Full `P0.9` Release-Gate Artifact Wiring (M1):**
   - `docs/architecture/m1-proof-packet.md` records `af965003` historical comparison and full `P0.9` strict-release-gate artifact wiring as open holds.
8. **Hosted Linux CI Execution on Final Candidate SHA:**
   - Local tests ran on macOS APFS (`x86_64-apple-darwin`, no `docker`). Hosted Linux `ext4` CI (`rust`, `test`, `integration`, `strict-release-gate`, `dependency-audit`) must pass on the exact final candidate SHA.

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

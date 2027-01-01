# HBLLM Wave 9.6 — Pure-Rust P1/P2 Deep Audit & Overflow/NaN Hardening

- **Date:** 2027-01-02
- **Branch:** `feat/rust-hcir-migration`
- **Starting HEAD:** `e9d4ba9c4ff09b172cf61ec3bdc20cfa8e8fec33`
- **Scope:** Pure-Rust deep audit of the remaining `25` non-P0 (`23` `P1`, `2` `P2`) `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN` findings in `reports/migration-current/finding_register_current_99.tsv`. Zero Python edits; zero new dependencies.

---

## 1. Real Pure-Rust Bugs Found & Fixed

1. **`MM-006` / `MM-035` / `CU-028` — `ObservationEnvelope::verify` (`rust/hcir_cognition/src/modalities.rs:33`):**
   - Previously computed `(reference_now_ms - self.timestamp_ms).abs()` in `i64` (panics in debug / wraps in release on extreme timestamps such as `i64::MIN` vs `i64::MAX`), did not reject `max_clock_drift_ms < 0`, and did not validate non-empty `observation_id`, `source_id`, or `clock_domain`.
   - **Fixed:** widened clock-drift subtraction to `i128`, rejected negative `max_clock_drift_ms`, and rejected empty identity/clock-domain fields.
2. **`CU-029` — `QuantitativeReasoner::detect_conflict` (`rust/hcir_cognition/src/world.rs:796`):**
   - Previously never validated `a.value.is_finite()` or `tolerance.is_finite() && tolerance >= 0.0`, allowing `NaN` values or `NaN` tolerance to silently return `Ok(false)` (no conflict).
   - **Fixed:** returns explicit `Err("non-finite quantity")` / `Err("invalid tolerance")`.

---

## 2. Expanded Regression Probes (`rust/hcir_node/tests/finding_register_99_acceptance.rs`)

- **`CU-R10` (`AutonomyCalibrationHistory`):** rejects `"false"`, `1`, `null` outcomes plus `NaN`, `1.5`, and `-0.1` confidences.
- **`CU-029` (`Rational` + `QuantitativeReasoner`):** verifies `Rational::new(i128::MIN, 1)` safe, `Rational::add_exact` overflow returns `Err`, and `detect_conflict` rejects `NaN` `a.value`, negative `tolerance`, and `NaN` `tolerance`.
- **`MM-006` / `MM-035` (`ObservationEnvelope::verify`):** verifies negative `max_clock_drift_ms`, empty `clock_domain`, and `i64::MIN` vs `i64::MAX` fail closed without panicking.
- **`MM-047` (`NativePerceptionCore`):** verifies `abi_stability() == "experimental"` and `!is_stable_c_abi()`.

---

## 3. Honest Residual Status Across the 25 Non-P0 Findings

All `52` findings (`27` P0 audited across Waves 9.3–9.5 + `25` P1/P2 audited here) remain `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN` in `finding_register_current_99.tsv` (zero premature promotions) because the following documented residual/external items remain open:

- **Cross-ingress / evaluation / oracle residuals:** `CU-014`, `CU-022`, `CU-028` (DST/recurrence), `CU-029` (broader symbolic/stats proof), `CU-R10` (independent trusted empirical calibration artifact authority), `CU-R12` (OS container confinement), `CU-R13`.
- **Multimodal / audio / video / ABI / hardware residuals:** `MM-006` (cross-source clock calibration), `MM-008`, `MM-009`, `MM-010`, `MM-015`, `MM-016`, `MM-017`, `MM-019`, `MM-020` (natural prosodic TTS out-of-scope), `MM-021`, `MM-022` (physical device/FFI), `MM-024`, `MM-032`, `MM-035`, `MM-042`, `MM-043`, `MM-045`, `MM-047` (stable C/UniFFI ABI pending).

---

## 4. Verification Results

- `rustup run stable cargo fmt --all -- --check`: **PASS**
- `rustup run stable cargo clippy --locked --no-default-features -p hbllm_hcir_cognition -p hbllm_node --all-targets -- -D warnings`: **PASS** (`0` warnings/errors)
- `hbllm_hcir_cognition --lib`: **`8/8` PASS** (`5.06s`)
- `hbllm_hcir_cognition --test cognitive_cycle_and_hand_eye_integration`: **`4/4` PASS** (`0.11s`)
- `hbllm_node --test finding_register_99_acceptance`: **`4/4` PASS** (`0.21s`)
- `hbllm_node --test node_authority_and_durability_regressions`: **`27/27` PASS** (`0.64s`)
- **Total executed in `task-3479`:** **`43/43` passed, `0` failed**
- `.githooks/pre-commit`: default-feature `cargo check --workspace` and `cargo clippy --workspace -- -D warnings` verified at commit time.

---

## 5. Overall Pure-Rust Audit Status (Waves 9.3–9.6)
All **`52/52` `NATIVE_PROBE_PASSING_DEEP_AUDIT_OPEN` findings** (`27` P0 + `23` P1 + `2` P2) have now undergone a targeted pure-Rust code audit with **8 real production defects/guards fixed** across `modalities.rs`, `world.rs`, `hcir_handlers.rs`, and `executive.rs` (on top of Waves 8–9.2).

**Production Readiness Decision:** **`NOT PRODUCTION-READY / M1–M5 NOT CLOSED`**. Remaining blockers are primarily external/approval/scale items:
1. Hosted CI runs (`#878`, `#879`, and latest `feat/rust-hcir-migration` pushes — local `gh` CLI unauthenticated).
2. `M5-04` standalone Docker OCI smoke test (`docker`/`podman`/`colima`/`orb` absent locally).
3. `M5-02` `103` owner-signed retired route approvals (`+28` aliases).
4. Asymmetric Ed25519 federation signing (ADR 0012 / dependency approval).
5. OS-level command sandboxing (`seccomp`/namespaces/`seatbelt`/rlimits).
6. Physical audio/vision/sensor/actuator hardware, real-world media datasets, and WAN ICE/TURN WebRTC (`501 unavailable_provider`).
7. Long-tail M6 items (`1,118` inventory rows, `3,355` test-port rows, `103` `OPEN_CALLER_AUDIT`, `83` `OPEN_PER_CAPABILITY_EDGE_AUDIT`, Phases S2–S4 of [python-ssrf-migration-plan.md](python-ssrf-migration-plan.md)).

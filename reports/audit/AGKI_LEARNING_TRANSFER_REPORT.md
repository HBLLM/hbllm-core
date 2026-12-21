# HBLLM — AGKI Learning & Transfer Report (`0273379d`)

- **Functional Candidate SHA:** `0273379d` (`0273379d3267e196e868686f44a486f5aff015f2`)
- **Honest Scope:** Distinguishes **real E2E runtime persistence**, **validated component snapshot parameterization**, and **external custodian/VM certification**.

## 1. Real E2E Production Dialogue + Cold SQLite Restart (`dev127` & `agki_v2` bundles)
- **Cohort:** `real_production_runtime_dialogue_plus_cold_disk_restart` (`cobalt_lamp`, `amber_key`, `ivory_cup`).
- **Frozen arm:** `frozen_persistent_immutable=true`, `frozen_mean=0.0` (`0/3`).
- **Adaptive arm:** `adaptive_state_persisted=true`, `adaptive_mean=1.0` (`3/3` post-restart recall).
- **Paired lift:** `adaptive_minus_frozen=+1.0`.
- **Limitation:** Evaluates factual recall across cold restart via substring check; does not certify open-ended multi-step mechanism discovery.

## 2. Component `LibraryLearner` Cohort (Real Behavior Validator + Snapshot Transfer)
- **Validator (`benchmarks/iiec/runner.py`):** Replaced permissive `lambda _c: (True, 2, 0)` with `_real_behavior_validator`, requiring `UNIFY`, parameterized `EXECUTE` bindings (`?`/`$r`, zero training ID `obj_motor_` leaks), and `RETURN`.
- **Stats:** `promoted_skill_count=3`, `executable_bytecode_skill_count=3`, `reloaded_durable_trace_count=6`, `reloaded_skill_snapshot_count=3`, `parameter_vars=['?target_0']`, `transferred_capabilities=['motor.navigate', 'motor.interact']`, `novel_transfer_target='unseen_valve_999'`, `skill_transfer_verified=true`, `bwt=0.0`, `sample_to_mastery=6`.
- **Limitation:** Runs against a disk JSON snapshot with `require_durable_commit=False`; live sandboxed VM execution with independent world-state receipts remains future external qualification work.

## 3. Empirical Calibration (`e2e_calibration`, `agki_v2_s101`)
- `n_trials=240`, `base_rate=0.9833`, `brier_score=0.0906` (vs `base_rate_brier=0.0164`), `ece=0.2016`.
- All native confidence scores remain explicitly tagged `confidence_kind="heuristic"` (NOT calibrated empirical probabilities).

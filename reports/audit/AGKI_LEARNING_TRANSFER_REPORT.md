# HBLLM — AGKI Learning & Transfer Report (`511b89db`)

- **Functional Candidate SHA:** `511b89db`
- **Honest Scope:** Distinguishes **real E2E runtime persistence**, **component snapshot parameterization**, and **unqualified full autonomous transfer** (per R25).

## 1. Real E2E Production Dialogue + Cold SQLite Restart (`dev127` bundle)
- **Cohort:** `real_production_runtime_dialogue_plus_cold_disk_restart` (`cobalt_lamp`, `amber_key`, `ivory_cup`).
- **Frozen arm:** `frozen_persistent_immutable=true`, `frozen_mean=0.0` (`0/3`).
- **Adaptive arm:** `adaptive_state_persisted=true`, `adaptive_mean=1.0` (`3/3` post-restart recall).
- **Paired lift:** `adaptive_minus_frozen=+1.0`.
- **Limitation:** Evaluates factual recall across cold restart via substring check; does not prove multi-step novel mechanism transfer.

## 2. Component `LibraryLearner` Cohort (Snapshot Transfer Probe)
- **Stats:** `promoted_skill_count=3`, `executable_bytecode_skill_count=3`, `reloaded_durable_trace_count=6`, `reloaded_skill_snapshot_count=3`, `parameter_vars=['?target_0']`, `transferred_capabilities=['motor.navigate', 'motor.interact']`, `novel_transfer_target='unseen_valve_999'`, `bwt=0.0`, `sample_to_mastery=6`.
- **Honest Limitation (R25):** Uses a permissive `behavior_validator=lambda _c: (True, 2, 0)` and `require_durable_commit=False` on a component JSON snapshot; **NOT** yet executed end-to-end inside a live sandboxed VM with independent goal-state receipts and target-only ablations.

## 3. Calibration Status
- All native confidence scores remain explicitly tagged `confidence_kind="heuristic"` (NOT calibrated empirical probabilities; `dev127` `base_rate=1.0`).

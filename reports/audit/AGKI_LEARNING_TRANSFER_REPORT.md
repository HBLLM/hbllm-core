# HBLLM — AGKI Learning & Transfer Report (`3546df57`)

- **Final Functional SHA:** `3546df57` (`3546df5723065eb5d5006dccaa01cfcb6fbdca3a`)
- **Honest Scope:** Clearly separates (1) **real local ISA v2 VM execution & cold reload**, (2) **real E2E dialogue cold SQLite restart**, and (3) **static stream-shape checks**.

## 1. Real Local ISA v2 VM Acquisition, Cold Reload & Revocation (`test_r25_real_vm_skill_transfer_and_revocation`)
- **Substrate:** Real `LibraryLearner`, `ExecutionReceiptLedger`, `TieredWorkspace`, `TransactionManager` (default verification pipeline), `KernelServices`, and `HCIRInterpreter`.
- **Behavioral Validation Gate:** Candidate skill is executed live on the VM against `probe_a` and `probe_b` (`>= 2` verified world-state transitions) **before** promotion.
- **Cold Reload & Novel Target:** Skill reloaded from disk JSON into a brand-new `HCIRWorkspaceState` + `HCIRInterpreter` and executed on unseen `unseen_valve_999` — independently observed `visited == ["unseen_valve_999"]`, `interacted == ["unseen_valve_999"]`, and effect receipt `act:unseen_valve_999`.
- **Controls:** Negative-mechanism control (`solid_wall_999` lacking `affords_interact`) fails with zero interaction; permission revocation (removing `motor.interact`) fails with zero interaction.
- **Limitation:** Does not prove open-ended cross-domain structural discovery or replace external custodian evaluation (`independent_external_certification=false`).

## 2. Real E2E Production Dialogue + Cold SQLite Restart (`dev127` & `agki_v2` bundles)
- **Frozen:** `0.0` (`0/3`); **Adaptive (post-restart):** `1.0` (`3/3`); **Delta:** `+1.0`.

## 3. Component Static Shape Validator (`benchmarks/iiec/runner.py`)
- Renamed accurately from `_real_behavior_validator` to **`_static_stream_shape_validator`** (verifies `UNIFY`, parameterized `EXECUTE` bindings without training ID leaks, and `RETURN`). It is explicitly documented as a syntactic check, NOT behavioral execution.

## 4. Empirical Calibration (`confidence_kind="heuristic"`)
- `agki_v2_s101`: `n_trials=240`, `base_rate=1.0`, heuristic scores remain explicitly tagged `confidence_kind="heuristic"` (NOT calibrated empirical probabilities).

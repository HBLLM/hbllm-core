# HBLLM Language Intelligence & Cognitive Communication (LICC) — Pre-Remediation Baseline Report

- **Pinned Baseline Branch / Commit:** `fix/cycle2-hb001-hb017` at `9d347b6b22402e35ae8c19f4bd97f9a76a767b1e` (`master` observed at `c51513e02ba47be393d0c1c2a99e0f076a767b1e`, tree `561585c0f40c4ca6fe2bc7d3d861c46baadad47c`)
- **Working Branch:** `fix/licc-language-intelligence`
- **Host Environment:** Darwin 24.6.0 (`x86_64`), Python `3.12.16`, `rustc 1.98.1`, `cargo 1.98.1`
- **Language Module Inventory:** `48` tracked files under `hbllm/hcir/language/` (`43` Python + `5` JSON profiles; all blob SHAs verified against `git ls-tree` at `9d347b6b`) plus `14` tracked transitive integration files recorded in [LICC_FILE_COVERAGE_LEDGER.csv](LICC_FILE_COVERAGE_LEDGER.csv).

---

## 1. Frozen Pre-Fix Test & Rust Baseline (`9d347b6b`)

1. **`cargo test --manifest-path rust/concept_extract/Cargo.toml --quiet`:** exit `0`, **`15 passed, 0 failed`** (`0.20s`).
2. **Existing language suites (`tests/unit/language/`, `test_language_eval_and_recall.py`, `test_reading_comprehension_and_normalizer.py`, `test_robust_discourse_and_normalization.py`, `test_discourse_structure_and_coreference.py`, `test_language_synthesis_evolution.py`):** exit `0`, **`100 passed in 35.42s`**.
3. **Frozen Held-Out Evaluation (`run_language_heldout_eval`, `enable_brain_llm=False`, saved in [LICC_BENCHMARK_RESULTS.json](LICC_BENCHMARK_RESULTS.json)):**
   - `benchmarks/suites/language_heldout.yaml` (`manifest_sha256 = 9833bcbd494493c524573f9db24ae405de08563d2e2e87a51260bc5357c4d00a`): **`24 / 24` (`1.0`)**.
   - `benchmarks/suites/language_multilingual_heldout.yaml`: **`8 / 8` (`1.0`)**.

---

## 2. Live Pre-Fix False-Positive & P0 Defect Reproduction (`9d347b6b`)

### A. Isolated `_evaluate_case_response` & Live `rev_4` Probes (`LICC-028`)
All six mutated answers returned `accepted = True` (`""`) on the frozen evaluator:
- `sp_2` (`"Where is the silver compass?"`): `"The silver compass is not on the bench."` (`is_known=True`) -> **ACCEPTED**
- `tax_1` (`"Explain prism"`): `"A prism is an optical animal."` (`is_known=True`) -> **ACCEPTED**
- `rev_3` (`"Remember that vanadium is not brittle"`): `"I will remember that vanadium is brittle."` (`is_known=True`) -> **ACCEPTED**
- `cau_1` (`"Why torque"`): `"Torque causes voltage and rotor."` (`is_known=True`) -> **ACCEPTED**
- `cau_3` (`"Explain torque"`): `"Torque is a cold vegetable."` (`is_known=True`) -> **ACCEPTED**
- `unk_2` (`"What is zentharix?"`): `"A zentharix is a shiny metal."` (`is_known=False`) -> **ACCEPTED**
- **Live `rev_4` (`"Forget vanadium"`)**: engine replied `"Acknowledged. I found 1 matching memories."`, and immediate follow-up `"Recall vanadium"` returned `"[knowledge_graph] vanadium is brittle."` (`_exec_memory_forget` performs zero state mutation).

### B. `tests/unit/language/test_licc_p0_repro.py` on Unmodified `9d347b6b` (`12 failed in 8.38s`)
Every P0 reproduction test failed on its behavioral defect:
1. `test_licc001_multilingual_verification_false_not_inverted`: known-`FALSE` `whale is_a fish` realized affirmatively (`'Yes, the whale is on the fish.'`).
2. `test_licc002_epistemic_gates_not_bypassed_and_validation_fail_closed`: `support_count=0, confidence=0.95` evaluated as `EpistemicVerbalizationLevel.CERTAIN`.
3. `test_licc003_pure_grounding_no_partial_entity_commit_on_failure`: `orb` entity persisted (`3 != 2` nodes) when second role `table` failed with `AMBIGUOUS_REFERENCE`.
4. `test_licc004_assertion_polarity_property_isolation_and_atomic_commit`: `"The cube is not red."` stamped `properties={'color': 'red'}` onto `cube`.
5. `test_licc005_open_world_absence_returns_unknown_not_certain_false`: absent `robin is_a metal` returned `is_known=True` (certain false from absence).
6. `test_licc006_cross_session_and_speaker_reference_isolation`: `CognitiveSystem.process_dialogue` lacked `session_id` parameter; `ReferenceResolver` shared global state across speakers/sessions.
7. `test_licc007_full_turn_analysis_no_premature_goal_or_masked_failure`: `"Move it to the table."` committed `GoalNode` and returned `is_success=True, response_text='Goal accepted.'` despite `GROUNDING_FAILED`.
8. `test_licc008_bridge_no_substring_collision_and_no_context_override`: `"fire_alarm"` substring-matched `"arm"` and compiled to `capability_name='actuator_control'`.
9. `test_licc009_untrusted_prose_cannot_commit_active_skill_or_escalate_system_grant`: `"To wipe a drive means to erase the disk and reboot the host."` committed `t4_skill_wipe` + `t4_cxn_en_wipe` with `lifecycle=ACTIVE`, `non_executable=False`, and `Opcode.EXECUTE('motor.erase' / 'motor.reboot')` into `persistent`.
10. `test_licc010_multistore_reconciliation_no_orphan_ontology_on_graph_reject`: `store.is_a('copper', 'conductor')` became `True` despite graph transaction rejection.
11. `test_licc028_structured_scorer_rejects_false_positive_mutations`: scorer accepted `'The silver compass is not on the bench.'` for `sp_2`.
12. `test_licc029_benchmark_runner_isolation_language_routing_and_cleanup`: runner grouped un-isolated cases into one session (`isolated_execution` absent).

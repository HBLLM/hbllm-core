# HBLLM Capability Excellence Roadmap (CRASP)

> **Policy Anchor:** [ADR 011 — Capability Refinement & Architectural Stability Policy (CRASP)](../adr/0011-capability-refinement-and-architectural-stability-policy.md)
> **Active Phase:** **Phase 1 — Planning Excellence**

This roadmap governs HBLLM development following completion of the Pure-HCIR, Homoiconic VM, Fuzzy Symbolic, Out-of-Core I/O, Normative Governance, HITL Feedback, and Bidirectional 4-Modality Grounding foundations.

---

## 1. Non-Aggregated Capability Scorecard Template

Every phase milestone must report all five dimensions separately—strong performance on one dimension never excuses failure on another:

| Dimension | Primary Metrics / Artifacts | Current Gate / Expectation |
| :--- | :--- | :--- |
| **Accuracy** | Zero-shot solve rate, cross-seed transfer, modality grounding F1 / WER / mAP | Beats locked phase baseline on `dev`, `widened_dev`, `independent`, `novelty`, and modality suites |
| **Reliability** | Multi-seed variance, deterministic replay match, `0` uncaught errors, exploration deaths | `0` swallowed exceptions; deterministic Python/Rust parity |
| **Robustness** | Long-horizon, decoy hazards, stochastic wind, occlusion, SNR noise, missing sensors | Positive lift on stress/tail sub-suites without overfitting to `dev` |
| **Efficiency** | `Decisional p95`, `32×32 CPU p95`, memory RSS, search expansions | `32×32 CPU p95 <= 45 ms`; no regression vs. baseline |
| **Auditability** | Causal/evidence lineage, `EvidenceNode` / plan-trace inspection, conflict explanations | Every decision & failure recovery traceable in HCIR graph/logs |

---

## 2. Phase 1 — Planning Excellence (Current Priority)

**Objective:** Maximize accuracy, robustness, failure recovery, and long-horizon coherence across the closed-loop `Predict → Plan → Simulate → Evaluate → Execute → Observe → Adapt` cycle with zero LLM dependency.

### Existing Substrate Under Refinement
- `hbllm/hcir/planning/`: `universal.py`, `universal_spatial.py`, `plan_composer.py`, `global_dynamics.py`, `causal_affordance.py`, `abstract_transform_planner.py`, `hierarchical.py`, `resource_scheduler.py`, `belief_tree.py`, `spatiotemporal.py`, `output_compiler.py`
- `hbllm/hcir/validation.py` (`GraphValidator`)
- `rust/simulation_engine/`: `entity_set_search.rs`, `counterfactual_search.rs`, `rollout.rs`, `graph_search.rs`

### Phase 1 Execution Sequence
1. **Stabilize Working Tree & Baseline:** Review, test, and verify current compositional micro-plan engine, `GlobalSetDynamicsModel`, `search_entity_set_dynamics` Rust ALU, and SSP slip-retry logic (`tests/unit/hcir/`, `tests/unit/architecture/`).
2. **Evaluate Across Suites (Non-Overfitting):** Run `dev`, `widened_dev`, `independent`, `novelty`, and `bench profile --strict`, inspecting per-task breakdowns—especially `long_horizon_dev`, `decoy_hazard`, `grid_nav_dev`, and `gym_frozenlake` from [remaining-work.md](remaining-work.md).
3. **Correctness & Mechanism Refinements:**
   - **Goal decomposition & long-horizon coherence:** Subgoal milestone chaining and plan invalidation/replanning when assumptions drift.
   - **Causal & counterfactual reasoning:** Exogenous vs. endogenous attribution, precondition/replenish discovery, and counterfactual outcome verification.
   - **Temporal & resource planning:** Resource replenishment tracking, dependency ordering, and `output_compiler.py` same-wave sibling contradiction + `validation.py` 2-node cycle fixes.
   - **Adaptive recovery & Prove-or-Prune:** Resolve experimental `CorticalGroundingBridge` (`enable_grounding`) and `option_discovery` via repeatable ablations (`reports/ablation/`).
4. **Lock Phase 1 Baseline:** Record all 5 scorecard dimensions in `reports/dev/LEDGER.md` and `reports/profile/` before unlocking Phase 2.

### Locked Phase 1 Baseline Scorecard (`2026-12-09`, base SHA `cc1d2fc3` + stabilized planning tree)

| Dimension | Measured Baseline (Non-Aggregated) | Priority Refinement Targets |
| :--- | :--- | :--- |
| **Accuracy** | `dev=0.9375` (`75/80`), `widened_dev=0.8917` (`107/120`), `independent=0.9250` (`37/40`), `novelty=0.8500` (`68/80`) | Lift `long_horizon_dev` (`0.45`), `decoy_hazard_dev` (`0.40`), `gym_frozenlake` (`0.70`), `grid_nav_nonzero_bg_dev` (`0.70`), `grid_nav_dev` (`0.75`) |
| **Reliability** | `0` exploration deaths across `320` zero-shot trials; cross-seed transfer `dev=1.0000`, `widened_dev=0.9912`, `independent=0.9722`, `novelty=0.9167`; `tests/unit/architecture/` `63/63`, `tests/unit/hcir/` `1344` active tests passing, Rust `simulation_engine` `15/15` | Eliminate remaining `total_deaths` (`5`/`13`/`3`/`12`) and fix `output_compiler.py` sibling contradictions + `validation.py` 2-node cycles |
| **Robustness** | `partial_obs=1.0`, `other_agents=1.0`, `perfect_maze_15x15=1.0`, `two_keys_chain=1.0`, `switch_gate=1.0`, `stochastic_wind=0.90`, `grid_nav_transposed=0.90`, `grid_nav_action_relabel=0.80` | Close stochastic slip (`gym_frozenlake=0.70`), decoy hazard (`0.40`), non-zero background (`0.70`), and long-horizon (`0.45`) tails |
| **Efficiency** | `Decisional p95=0.205 ms` (`<=10 ms`), `32×32 CPU p95=3.67 ms` (`<=45 ms`), `Wall p95=5.71 ms`; suite `p95`: `dev=7.69 ms`, `widened_dev=14.63 ms`, `independent=7.46 ms`, `novelty=26.70 ms`; `10/10` Rust crates (`0` divergences) | Keep `32×32 CPU p95 <= 45 ms` and `novelty p95` bounded while lifting long-horizon search |
| **Auditability** | Constitutional verifier attached, `0` substrate divergences, `dev`/`widened_dev`/`independent`/`novelty` JSON reports + `reports/dev/LEDGER.md` recorded | **Prove-or-Prune (`grounding_bridge`):** `KEEP` (`reports/ablation/20261209_162323_r1_widened_dev.json`: `Δsr=+0.1084`, `Δxs=+0.1666`, `Δdeaths=+13`); `option_discovery` detached from `AutonomousEpistemicEngine` (`bootstrap.py` / `executive_runtime.py` `getattr` is `None`); `OutputCompiler` resumed-unit contradiction & DPO `8192`-char truncation fixes verified (`test_output_compiler_hardening.py`). **Tail Root-Cause Audit:** `long_horizon_dev` (`11/20` zero-shot failures all hit indistinguishable singleton `hazard=12` in Chamber 2 while `cross_seed=0.9912`), `decoy_hazard_dev` (`6/10` indistinguishable singletons), `grid_nav_dev` / `nonzero_bg` (`1×1` singleton or step-1 blind action), `gym_frozenlake` (`3/10` step-2 blind opaque-action hazard) — multi-step chaining & transfer are intact (`0` exploration deaths). |

---

## 3. Phase 2 — Vision Excellence

**Objective:** Move from object/patch recognition to persistent spatial-temporal, relational, and causal visual understanding inside HCIR.

- **Substrate:** `hbllm/perception/vision_node.py`, `saccadic_attention.py`, `spatial_grid.py`, `hbllm/hcir/grounding/{scene,motion,tracking}/`, `hbllm/hcir/world/inferotemporal_segmentation.py`, `benchmarks/suites/visual/exp_v2_roundtrip.py`.
- **Refinement Targets:** Object permanence & occlusion tracking; spatial relations (support, containment, proximity/edge risk); motion & activity attribution; depth/3D layout consistency; visual affordances; temporal state deltas; calibrated visual uncertainty.

---

## 4. Phase 3 — Audio Excellence

**Objective:** Treat speech, environmental acoustics, and music as first-class HCIR evidence rather than text-only STT input.

- **Substrate:** `hbllm/perception/{audio_in_node,audio_out_node,ambient_audio_classifier,audio_perception_runtime}.py`, `hbllm/hcir/grounding/audio/`, `benchmarks/suites/acoustic/exp_{a,b,c}_*.py`.
- **Refinement Targets:** Multi-source separation & overlapping events; speaker-independent acoustic traits; temporal acoustic event ordering; audio-visual event attribution & contradiction checks; natural prosody, intonation, and consistent multilingual pronunciation (`en`/`si`/`ta`).

---

## 5. Phase 4 — Sensory Integration Excellence

**Objective:** Unify all sensory modalities into one coherent, uncertainty-aware HCIR world state.

- **Substrate:** `hbllm/perception/{perception_fuser,correlation_engine,reality_bus}.py`, `hbllm/hcir/grounding/{knowledge_bridge,live_multimodal_stream}.py`, `hbllm/hcir/grounding/sensory/`, `hbllm/hcir/world/world_belief.py`, `hbllm/hcir/capabilities/conflict_resolver.py`, `benchmarks/suites/sensory/exp_s2_roundtrip.py`.
- **Refinement Targets:** Cross-modal entity identity binding; timestamp skew alignment; complementary sensor fusion; cross-modal contradiction detection; uncertainty propagation across reasoning; graceful degradation under missing/failed sensors.

---

## 6. Phase 5 — Integrated Intelligence Validation

**Objective:** Validate planning, reasoning, vision, audio, and fused sensory state operating together in complex, noisy, multi-step environments (`benchmarks/suites/realworld/` and real robotic/desktop/mobile scenarios) under all five independent scorecard dimensions.


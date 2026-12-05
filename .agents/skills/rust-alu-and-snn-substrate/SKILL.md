---
name: rust-alu-and-snn-substrate
description: >-
  Use this skill when modifying `rust/**`, `hbllm/hcir/snn/**`,
  `hbllm/hcir/planning/**`, `TransitionKnowledgeBase`, or any Layer-0 Rust PyO3
  or neuromorphic SNN ALU.
---

# Skill: Rust PyO3 ALUs, SNN Substrate & Planning Stability

## 1. Rust PyO3 ALU Discipline (`rust/` — 10 Crates)
- **Identical Python Fallbacks:** Every Rust function under `rust/*/src/` (`hcir_graph`, `simulation_engine`, `compute_kernel`, `structure_matcher`, `semantic_search`, `knowledge_graph`, `perception`, `concept_extract`, `data_tools`, `tokenizer`) must match its pure-Python fallback cleanly (`SubstrateDivergenceError` / parity tests).
- **Immediate Rebuild After Edits:** Immediately rebuild inside the crate directory — `(cd rust/<crate> && VIRTUAL_ENV="$PWD/../../.venv" PYO3_PYTHON="$PWD/../../.venv/bin/python" maturin develop --release)` — after modifying any `.rs` file so installed `.so` wheels never drift from source. Never pass `--manifest-path` from the repo root, because `maturin` picks up the root `pyproject.toml` (`hbllm`) and clobbers the editable install.
- **ABI Registry Tests:** Update `tests/unit/architecture/test_rust_abi_version.py` whenever PyO3 exports are added, renamed, or removed.

## 2. Neuromorphic SNN Boundaries (`hbllm/hcir/snn/`)
- **Deterministic Layer-0 / System-1 ALUs Only:** Keep `SNNPerceptualFeatureExtractor`, `SpikingEligibilityTracker`, `SpikingReflexArc`, `SpikingAssociativeIndex`, `NeuromodulationEngine`, `ReasoningNetwork`, `PerceptionEnsemble`, and `AudioPerceptionEnsemble` deterministic, zero-LLM, and domain-blind.
- **Rust SIMD Acceleration (`hbllm_compute`):** Route hot vector/trace ops through `snn_step_lif_simd`, `snn_patch_forward_simd`, `snn_continuous_encode_simd`, `snn_eligibility_step_simd`, and `snn_sparse_wta_topk` (plus Python fallbacks).
- **No Dead Module Sprawl:** Do not reintroduce ungrounded SNN abstractions; verify perception parity via `hbllm bench dev --perception snn`.

## 3. Planning, SSP & Calibration Invariants (`hbllm/hcir/planning/`, `TransitionKnowledgeBase`)
- **SSP Start-State Bellman Backup:** `solve_stochastic_shortest_path` must propagate start-state value backups without corrupting slip attribution; avoid hardcoding task heuristics in Python.
- **Calibrated Policy Protection:** Never let uncalibrated probe heuristics override an already-calibrated 4-axis motion policy (`1 <= len(distinct_motion_vecs) < 4` guard), and use multi-step safe calibration escape BFS when boxed in.
- **Permanence, Surprise & Reflexes:** Preserve continuous sub-cell occlusion permanence, invalidate stale `PlanQueue` entries on surprise/world divergence, and wire `SpikingReflexArc` Go/No-Go hazard vetoes + `SpikingEligibilityTracker` delayed attribution cleanly through `TransitionKnowledgeBase`.

## Verification
```bash
PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --workspace --no-default-features
HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/architecture/test_rust_abi_version.py tests/unit/snn/ tests/unit/hcir/test_modern_planning_alus.py -q
.venv/bin/python -m hbllm bench dev --perception handcrafted --fuzzy-grounding --fuzzy-reasoning
.venv/bin/python -m hbllm bench dev --perception snn --fuzzy-grounding --fuzzy-reasoning
.venv/bin/python -m hbllm bench profile --strict
```


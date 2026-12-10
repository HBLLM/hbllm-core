# HBLLM — Remaining Work & Hugging Face Knowledge Ingestion Guide

> **Baseline:** Branch `feat/snn-planning-alu-and-benchmarks` (`e22ab96f`, `2026-12-05`, covering P0–P3 remediation, LOC decomposition, Rust SNN/planning ALUs, live SNN cognitive integration, and closed-loop SSP/probe/occlusion fixes).
> **Active Governance Policy:** [ADR 011 (CRASP)](../adr/0011-capability-refinement-and-architectural-stability-policy.md) & [Capability Excellence Roadmap](capability-excellence-roadmap.md) — **Phase 1: Planning Excellence** (architectural expansion frozen; prove-or-prune and 5-dimension scorecard active).

---

## 1. Completed Baseline (`feat/snn-planning-alu-and-benchmarks` through `e22ab96f`)

The following audit waves and architectural upgrades are implemented, verified, and committed:

- **P0 Security, Multi-Tenancy & Data Integrity (`e26845aa`):** Live HTTP routing via per-tenant `CognitiveSystemRegistry`, fixed FastAPI middleware ordering, `sys_execute()` routed through `capability_resolver.resolve_and_execute()`, JSON/msgpack `spawn` sandboxing, fail-closed `SQLiteEventStore` HMAC/chain verification, tenant scoping on `CALL`/`UNIFY`/`WAIT`/`POST /v1/feedback`, Studio/Edge topic lockdown, and aligned prod configs.
- **P1/P2/P3 Persistence, Strict Typing, Packaging & Governance (`7ff4e130..07e19d01`, `b54d59f1`, `37897257`):** `PostgresEventStore` & `PostgresSpanStore` wired via `HBLLM_DATABASE_URL`, SQLite disk-backed `HybridSpanIndex` postings, `MAX_NEW_MODULE_LINES = 2600`, strict `mypy` overrides (`983` clean files), uniform bottom-up `LibraryLearner`, `plugins/hbllm_role_trainer/`, ADR 009 (`NormativeEvaluator`, `NormativeMonotonicityVerifier`, `plugins/hbllm_governance_packs/`), `plugins/hbllm_telegram` allowlist auth, multilingual held-out (`8/8`) & English held-out (`24/24`).
- **Modular Decomposition of 4 Oversized Modules & Pooling (`93c98cef`):** Decomposed `universal.py`, `cognitive_blackbox.py`, `sexpr.py`, and `api.py` below `<= 2,600 LOC` ceilings, replaced single-worker module executor with pooled VM execution, and fixed SSE/WebSocket streaming bus leaks.
- **Legacy Sweep, Rust Crates (`13 -> 10`) & SNN Pruning (`37897257`, `66e55f9f`, `cd440139`):** Removed legacy LLM/memory stacks, duplicate `eval_harness.py` / `arc_evaluator.py`, legacy `barrier_cells` / `bg_feature` / `avatar_features` plumbing (`c6c5f877`, `ebbcc4ef`), 3 unused Rust crates (`hbllm_confidence`, `hbllm_policy_eval`, `hbllm_network_utils`), and 12 dead legacy SNN modules (`stp.py`, `wta.py`, `oscillations.py`, `dendrite.py`, `population.py`, `comprehension/`, `reasoning/association.py`, `reasoner.py`), tightening structural debt ratchets and unifying `WorldKernel`.
- **Bayesian Risk, Rust Planning & Topology ALUs (`9935f09e`, `2c3a5bc1`, `12063dc5`, `66e55f9f`):** Dirichlet-smoothed `TransitionKnowledgeBase` risk posteriors, Rust `solve_stochastic_shortest_path`, Space-Time A*, causal chaining, weighted cut-set (`analyze_weighted_cut_set`, `compute_weighted_min_cut`), Rust Betti ALU (`compute_betti_invariants`), unified mission role grounding, and `SkillNode` unification.
- **SNN Cognitive Wiring & 5 Rust SNN SIMD ALUs (`cd440139`, `071f2bd1`):** Wired `ReasoningNetwork` (`SNNReasoningOperator`), `NeuromodulationEngine` closed-loop meta-control across curiosity/consolidation/engine/planner, `PerceptionEnsemble`/`AudioPerceptionEnsemble` gating, `SNNPerceptualFeatureExtractor` (`snn_patch_forward_simd`, `snn_continuous_encode_simd`, achieving `100%` parity with `handcrafted`), `SpikingEligibilityTracker` (`snn_eligibility_step_simd`), `SpikingReflexArc` (`snn_step_lif_simd` Go/No-Go habits & hazard vetoes), and `SpikingAssociativeIndex` (`snn_sparse_wta_topk` CSR k-WTA pre-activation for `HCIRInterpreter` `Opcode.CALL`).
- **SSP Start-State Bellman, Probe & Occlusion Fixes (`20474dff`, `e22ab96f`):** Fixed SSP start-state Bellman backup, slip attribution guards, plan-queue invalidation, uncalibrated probe guards, multi-step calibration escape BFS, and continuous sub-cell occlusion permanence — lifting `e22ab96f` closed-loop performance to `dev=0.9375` (XS `1.0000`, `100%` `snn` parity), `independent=0.9250` (`external_minigrid=1.0000`), `widened_dev=0.8917` (up from `0.7750`; `stochastic_wind=0.90`, XS `0.9912`), and `novelty=0.8500` (XS `0.9167`) with **`0` exploration deaths** across all `320` handcrafted trials (`Decisional p95=0.333 ms`, `32×32 CPU p95=3.95 ms`).
- **Bidirectional 4-Modality & Open-World Native Core (`feat/bidirectional-symbolic-canvas` through `8af3ad4e` + Track R3):** Completed Vision V2 (Canvas Hub + natural visual concepts + Rust 32-D orientation-aligned multi-scale HOG/LIF-SNN patch descriptors & `match_multiscale_patch_bags`), Audio A2 (Soundscape Hub + Pure-Native CMVN MFCC/DTW speech grounding + spectral noise suppression + DTW/articulatory fusion + `en`/`si`/`ta` phonetic priors + Rust formant speech synthesis + incremental Rust `StreamingSpeechVad`), Sensory S2, Motion/Video V2 (MP4 + camera-pan phase correlation), 4-modality `MultimodalKnowledgeBridge` book verification, `ActiveMultimodalLearner` + ISA v2 skill consolidation, `LiveMultimodalStreamSession` + `WS /studio/multimodal/ws`, `NativePerceptionCore` pure-Rust FFI, and `R1` (`5/5`) + `R2` (`7/7`) + Track `R3` generalization stress (`4/4`: `R3-1=0.8125`, `R3-2=0.8750` `en`/`si`/`ta`, `R3-3=0.8750`, `R3-4=1.0000`, `10/10` Rust crates, `Decisional p95=0.316 ms`, `32×32 CPU p95=2.51 ms`).

---

## 2. Prioritized Remaining Work

### Tier 1 — High-Impact Engineering & Production Scale

1. **Live PostgreSQL & Multi-Replica Helm Readiness:**
   - Run live `psycopg` integration tests in CI against a real PostgreSQL container exercising `PostgresEventStore`, `PostgresSpanStore`, and concurrent `CognitiveSystemRegistry` workers.
   - Transition `helm/hbllm/values-production.yaml` from `replicaCount: 1` + `Recreate` to `replicaCount >= 2` + `RollingUpdate` once PostgreSQL persistence is enabled in deployment tests.
   - Either wire `HBLLM_BUS_BACKEND=redis` in `_boot_brain()` + include `redis` in the runtime image (`Dockerfile`), or remove the dead configuration option.
2. **`CorticalGroundingBridge` Prove-or-Prune Gate (`Resolved: KEEP`):**
   - Verified on `widened_dev` (`reports/ablation/20261209_162323_r1_widened_dev.json`, `n=120` zero-shot + `114` cross-seed): ablating `grounding_bridge` drops `zero_shot` by `-10.84%` (`0.8917 -> 0.7833`, `language_goals` `1.00 -> 0.35`), drops `cross_seed` by `-16.66%` (`0.9912 -> 0.8246`), and doubles deaths (`13 -> 26`, `+13`) for `1.03 ms` median cost (`Δp50 = -1.03 ms`). Keep `enable_grounding=True`.

### Tier 2 — Domain Purity, Correctness & Static Analysis

1. **Invariant #7 & #9 Purity Cleanup:**
   - Relocate domain-specific chess evaluation heuristics (`adversarial_kinematics.py` and `rust/simulation_engine/src/adversarial_search.rs`) into `plugins/chess_adapter` (or learnable priors).
   - Generalize 2D discrete occupancy-lattice (`cells` / `blocked_cells` / `(row, col)` tuple) planning abstractions in `hbllm/hcir/planning/` (`universal_spatial.py`, `affordance_map.py`, `dynamics_synergies.py`, `synergies.py`, `spatiotemporal.py`) into a generic topological/region adjacency graph model so 2D occupancy grids act strictly as one grounded spatial adapter instance alongside non-geometric/3D/symbolic graphs.
   - Complete remaining multi-hop edge cases in `compiler.py` unknown-instruction `QUERY`/`WAIT` resolution across `TieredWorkspace`.
2. **Remaining Static Analysis Ratchets (Correctness Bugs Resolved):**
   - Verified resolved in `tests/unit/hcir/test_output_compiler_hardening.py`: `output_compiler.py` same-wave sibling contradictions, resumed-unit cross-contradiction checks, aligned `8192`-char DPO `chosen`/`rejected` truncation, `GraphValidator._check_dependency_cycles` 2-node cycles with sibling edges, and `ContextNavigatorOperator` `bind_substrates()` wiring.
   - Progressively move `hbllm.serving.*`, `hbllm.hcir.world.*`, `hbllm.hcir.planning.*`, and `hbllm.hcir.language.*` into strict `[[tool.mypy.overrides]]` in `pyproject.toml`, and expand `test_structural_debt_ratchet.py` / `test_homoiconic_invariants.py`.

### Tier 3 — Algorithmic Capability & Sealed Benchmark Milestone

1. **Closed-Loop Remaining Zero-Shot Gaps & Fresh Held-Out v2 Tag:**
   - Lift remaining zero-shot tails (`widened_dev` `long_horizon_dev=0.45`, `novelty` `decoy_hazard=0.40`, `dev` `grid_nav_dev=0.75`, `independent` `gym_frozenlake=0.70`) and cut a fresh sealed `eval-*` Held-Out v2 tag to refresh `reports/heldout/LEDGER.md`.
2. **External Baselines:**
   - Add automated Stockfish Elo benchmarking for `plugins/chess_adapter` and expand mathematical theory-discovery evaluation beyond smoke tests.
3. **Generalize Cell-Centric Spatial Planning Abstractions (Post-Phase 1 CRASP Follow-up):**
   - Refactor 2D cell/grid-indexed spatial helpers in `hbllm/hcir/planning/` (coordinate probes, patch/frontier selection, and planar displacement/proximity tracking hardened during Phase 1 continuous/discrete spatial testbeds) into modality-agnostic spatial entity and topological manifold abstractions (`PerceptualEntity` relations, arbitrary-dimension metric spaces, and generalized affordance contact regions) so Desktop, Vision, Audio, and Robotics share one domain-independent planning substrate without 2D-pixel bias.

---

## 3. Learning from Hugging Face Datasets (Pure-HCIR Only)

HBLLM focuses strictly on **Pure-HCIR out-of-core symbolic cognition** (no LoRA adapters and no neural LLM weight pretraining):

- **Pure-HCIR Out-of-Core Ingestion (`OutOfCoreTrainingCorpus` + `ReadingCurriculumIngestor` + `HybridSpanIndex` + `plugins/hbllm_hf_trainer`):**
  - **How it works:** Deterministic, CPU-only, single-pass ingestion. Documents are streamed cleanly via `plugins/hbllm_hf_trainer`, chunked into `ISpanStore` (`SQLiteSpanStore` / `PostgresSpanStore`), indexed in `HybridSpanIndex` + `HierarchicalCorpusIndex`, and parsed into structured propositions (`is_a`, `causes`, `requires`, `enables`, `has_property`) committed into `TieredWorkspace` (`ConceptNode`, `BeliefNode`) and `LexicalOntologyStore`.
  - **Knowledge acquisition speed:** **Orders of magnitude faster than gradient-trained LLMs on clean factual/educational text.** Once a batch finishes ingesting on CPU, spans and extracted causal/taxonomic triples are immediately queryable and usable by symbolic reasoning and `ContextNavigatorOperator` — zero multi-epoch gradient descent required.
  - **Current practical limits:**
    - **Scale & Storage:** Easy for **10k–5M curated clean documents** via `plugins/hbllm_hf_trainer/`.
    - **Noise Sensitivity:** `ReadingCurriculumIngestor` relies on deterministic construction/regex patterns. Dirty web scrapes (boilerplate, SEO spam, ads, fragmented HTML) pollute the graph or extract low-value triples.
    - **RAM / Throughput:** `HybridSpanIndex` keeps inverted posting dictionaries in RAM, and `SQLiteSpanStore` / per-proposition transactions limit single-node ingest throughput on multi-TB crawls without batched Postgres writes + sharded/on-disk postings.

### Recommended Hugging Face Dataset Strategy

- **Start small and high-signal (Pure-HCIR):**
  - Clean encyclopedic & textbook prose: `wikimedia/wikipedia` (subset), Simple English Wikipedia, `HuggingFaceTB/cosmopedia` (textbook/wiki synthetic subset), `HuggingFaceFW/fineweb-edu` filtered to high educational score (`score >= 4`).
  - Domain & reasoning corpora: OpenStax textbooks, `allenai/sciq`, `openai/gsm8k`, `hendrycks/competition_math` (for `MathematicalCorpusEngine` / symbolic reasoning).
- **Avoid for raw symbolic ingestion:** Unfiltered CommonCrawl / RedPajama / raw web dumps unless pre-filtered for clean declarative sentences and deduplicated first.

> Repository baseline prepared for **`v0.1.0`** Pure-HCIR release with wiped local knowledge stores (`~/.hbllm/` and repo `data/` / `checkpoints/` / `*.db`).


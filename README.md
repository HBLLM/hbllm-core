<!-- SEO Keywords: Sovereign Cognitive OS, Neuro-Symbolic AI, Event-Sourced Graph Substrate, Active Inference, Symbol Grounding Engine, Pure-HCIR, Python 3.11 AI Framework, Rust Acceleration, Multi-Tenant AI, Spiking Neural Networks -->

<div align="center">
  <h1>🧠 HBLLM Core</h1>
  <h3>Pure-HCIR Event-Sourced Cognitive OS &amp; Neuro-Symbolic AI</h3>
  <p><b>A deterministic, LLM-free cognitive kernel and active-inference world model built over an event-sourced graph substrate (HCIR) — runs entirely on your own hardware.</b></p>
  <p><em>Nodes emit intent. Operators calculate. HCIR owns state. Zero cloud dependencies required in the core reasoning loop.</em></p>

  [![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
  [![Rust](https://img.shields.io/badge/Rust-10%20Crates-orange.svg)](https://www.rust-lang.org/)
  [![Tests](https://img.shields.io/badge/Tests-320%20Core%20%2B%2084%20Plugin%20Suites-brightgreen.svg)](#)
  [![Held-Out v2](https://img.shields.io/badge/Held--Out%20v2-94.2%25%20Zero--Shot%20(0%20LLM%20Tokens)-cyan.svg)](#verified-benchmarks)
  [![Large I/O](https://img.shields.io/badge/Large%20I%2FO-1M%2B%20In%20%2F%20500k%2B%20Out%20(0%20LLM)-purple.svg)](docs/architecture/large-scale-io.md)
  [![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE.md)
</div>

<br/>

> [!NOTE]
> **Quick Links:**
> - 📐 **[Architecture Overview](docs/architecture/overview.md)** — Pure-HCIR Cognitive OS, 10 invariants, Homoiconic Symbolic VM (ISA v2, 12 opcodes), and single composition root (`build_cognitive_system`)
> - 🧠 **[ADR 005](docs/adr/0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), [ADR 006](docs/adr/0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 008](docs/adr/0008-large-scale-out-of-core-io-and-verified-cognition.md), & [ADR 009](docs/adr/0009-epistemic-usage-normative-governance-and-principal-authority.md)** — Homoiconic VM (`M0`–`M6`), Fuzzy Symbolic Cognition (`F0`–`F3`), `1M+`/`500k+` Out-of-Core I/O (`P0`–`P4`), and Epistemic Usage Boundaries, Normative Law Hierarchy & Principal Authority (`G0`–`G3`)
> - 📚 **[Large-Scale Out-of-Core I/O](docs/architecture/large-scale-io.md)** — `SQLiteSpanStore` (`HBZ1` + Rust chunks), `NativeHybridSpanIndex`, `ContextNavigatorOperator`, `OutputCompiler` DAG, symbolic math corpus discovery, and out-of-core corpus ingestion
> - 🌍 **[Cortical World Model](docs/architecture/cortical-world-model.md)** — 5-stage `CorticalPipeline`, world subpackages, Dirichlet/Beta posteriors (`TransitionKnowledgeBase`), and stateless Layer-0 ALUs
> - 🗣️ **[Language & Reading](docs/architecture/language-and-reading.md)** — 100% LLM-free multilingual parser/realizer (`en`, `si`, `ta`), `ConstructionNode` grammar, `DiscourseComposer`, open-relation acquisition, and Track T4 reading
> - 🛡️ **[Security & Sandboxing](docs/security.md)** — `ConstitutionalVerifier`, `NormativeEvaluator`, two-tier capability/process sandboxing (`run_sandboxed_command`), JWT auth, and multi-tenant isolation
> - 🎥 **[Open-World Multimodal & FFI](docs/architecture/multimodal-openworld-api.md)** — Pure-Native Vision V2, Audio A2, Native Speech Recognition/Synthesis, Streaming VAD, Sensory S2, Motion M2, Live WebSocket Loop & Flutter/Rust FFI
> - 📱 **[Flutter Mobile App Guide](docs/guides/flutter-app.md)** — Complete standalone Flutter client architecture, JWT/Laravel token broker, full REST/SSE/WebSocket API reference, Dart patterns & Rust FFI
> - 🧩 **[Plugins](docs/guides/plugins.md)** — Domain adapters and governance/training extensions (`plugins/hbllm_hf_trainer/`, `plugins/hbllm_role_trainer/`, `plugins/hbllm_governance_packs/`)
> - ⚡ **[Benchmarks & Held-Out v2](docs/api/benchmarks.md)** — Frozen suites (`dev`, `novelty`, `widened_dev`, `heldout`), `eval-*` gate, and native simulators

---

## Why HBLLM Core?

Instead of relying on an autoregressive transformer as the primary brain, **HBLLM Core models cognition as formal operations over an event-sourced graph substrate (`hbllm.hcir`)**:

- **Event-Sourced State Ownership:** No cognitive subsystem mutates state directly. Proposals are submitted as `TransactionOperation`s, checked by `ConstitutionalVerifier`, and committed atomically by `TransactionManager` across a 4-tier workspace (`Working`, `Brain`, `Persistent`, `Meta`).
- **100% LLM-Free Cognitive Core:** World modeling, active inference, Pearl's *do(a)* causal induction (`TransitionKnowledgeBase`), symbol grounding (`hbllm.hcir.grounding`), **16** composable reasoning operators (`hbllm.hcir.reasoning`, including `ContextNavigatorOperator` and `MathematicalDiscoveryOperator`), `1M+`/`500k+` out-of-core Large-I/O & verified compilation (`OutputCompiler`), neuromorphic SNN dynamics (`hbllm.hcir.snn`), and multilingual dialogue (`hbllm.hcir.language`) run deterministically with **0 LLM tokens**.
- **Domain-Agnostic General Intelligence:** All core mechanisms operate on universal spatial, causal, topological, and relational primitives — never task-specific heuristics. Environment adapters live cleanly outside `hbllm/` in `plugins/`.
- **Governed Real-World Capabilities:** File inspection, AST analysis, memory recall, graph explanation (`ConceptExplainer`), autonomous curiosity (`EpistemicCuriosityController`), and web fetch execute through `CommandDispatcher` and `CapabilitySandboxManager`.
- **Native Rust Acceleration:** 10 optional Rust/PyO3 crates (with automatic pure-Python fallbacks) accelerate structural-sharing graph snapshots, BLAKE3 canonical hashing, parallel rollout/SSP/weighted cut-set/Betti planning ALUs, subgraph isomorphism, SNN SIMD ALUs, disk-backed `HybridSpanIndex`, and vector search.

```text
  Observation / Dialogue ──► build_cognitive_system() [Single Composition Root]
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        ▼                           ▼                           ▼
  Language & Reading       Cortical World Model          Composable Reasoning
  (hbllm.hcir.language)    (hbllm.hcir.world)           (hbllm.hcir.reasoning)
  en/si/ta, SymSpell,      5-Stage CorticalPipeline,    16 Formal Operators,
  Discourse & Track T4     TransitionKB, Grounding,     ContextNavigator, Math &
  Out-of-Core Ingestion    PrefrontalWorkingMemory      OutputCompiler DAG
        │                           │                           │
        └───────────────────────────┼───────────────────────────┘
                                    ▼
                 TransactionManager + ConstitutionalVerifier
                                    │
                                    ▼
         TieredWorkspace (Working | Brain | Persistent | Meta) + SQLiteEventStore
                                    │
                                    ▼
           CommandDispatcher + CapabilitySandboxManager ──► Action / Response
```

> 📖 **[Architecture →](docs/architecture/overview.md)** · **[HCIR Kernel OS →](docs/architecture/hcir-kernel-os.md)** · **[Entry Points →](docs/architecture/entry-points.md)** · **[Symbol Grounding →](docs/architecture/grounding.md)**

---

## Key Capabilities

| Subsystem | Role | Package | Docs |
|---|---|---|---|
| **HCIR Cognitive OS Kernel** | 12-opcode ISA v2 VM (`$r0..$r7`, `CallStack`, `SyscallAllowlist(strict=True)`), graded `UNIFY` / `ALPHA_CUT` `BRANCH`, `TieredWorkspace`, `TransactionManager`, `ConstitutionalVerifier`, `NormativeEvaluator` & `NormativeMonotonicityVerifier` (ADR 009 Tier `0 > 1 > 2 > 3` monotonic law hierarchy, `PrincipalContext` anti-spoofing, `DelegationGrant`, read privacy, Tier-0 emergency break-glass), `ExecutiveRuntime` | `hbllm.hcir` / `hbllm.hcir.kernel` | [HCIR Kernel OS](docs/architecture/hcir-kernel-os.md) |
| **Cortical World Model** | 5-stage active inference (`Perception → Assimilation → Simulation → Deliberation → Motor`), `TransitionKnowledgeBase` | `hbllm.hcir.world` | [Cortical World Model](docs/architecture/cortical-world-model.md) |
| **Symbol Grounding & Multimodal** | 6 default `FeatureExtractor`s, multi-prototype `ConceptLearner`, bidirectional 4-modality grounding (Vision V2, Audio A2 + pure-native speech recognition/formant synthesis/`StreamingSpeechVad`, Sensory S2, Motion V2), `MultimodalKnowledgeBridge`, `ActiveMultimodalLearner`, `LiveMultimodalStreamSession` | `hbllm.hcir.grounding` | [Grounding](docs/architecture/grounding.md) · [Multimodal API](docs/architecture/multimodal-openworld-api.md) |
| **Language & Reading** | Non-LLM multilingual runtime (`en`, `si`, `ta`), `ConstructionNode` grammar + gradable hedges/referent ranking, `DiscourseComposer`, open-relation morphological filtering, epistemic modality/taint firewall (`FICTIONAL` → prose/style only, zero world beliefs or executable skills), resumable Track T4 `ReadingCurriculumIngestor` (`ingest_span_store`) | `hbllm.hcir.language` | [Language & Reading](docs/architecture/language-and-reading.md) |
| **Composable Reasoning** | 16 immutable-snapshot operators (`Deduction`, `Abduction`, `Causal`, `Spatial` + declarative `RelationCompositionPolicy`, `MathematicalDiscovery`, `ContextNavigator`, `Analogy`, …), `MathematicalCorpusEngine`, `OutputCompiler`, `ContractRegistry` | `hbllm.hcir.reasoning` | [Execution Runtime](docs/architecture/cognitive-execution-runtime.md) |
| **Large-Scale Out-of-Core I/O** | `SQLiteSpanStore` + Rust `span_ops.rs` (`NativeHybridSpanIndex`), `HierarchicalCorpusIndex`, bounded `LargeIOService`, `OutOfCoreTrainingCorpus`, verified compilation dataset export | `hbllm.hcir.stores` / `hbllm.serving` | [Large-Scale I/O](docs/architecture/large-scale-io.md) |
| **Neuromorphic SNN** | LIF/Izhikevich neurons, R-STDP, `NeuromodulationEngine`, `SpikingEligibilityTracker`, `SpikingReflexArc`, `SpikingAssociativeIndex` (k-WTA), `ReasoningNetwork`, SNN perception gating & Rust SIMD ALUs | `hbllm.hcir.snn` | [SNN Engine](docs/architecture/snn-cognitive-engine.md) |
| **Capabilities & Curiosity** | `CommandDispatcher`, `ConceptExplainer`, `EpistemicCuriosityController`, bipolar `BeliefConflictResolver`, stateless `math.*` / `math.fuzzy.*` ALUs, sandboxed tools | `hbllm.hcir.capabilities` | [Capabilities](docs/architecture/capabilities-and-curiosity.md) |
| **Homoiconic Skills & Seed** | Parameterized `SkillNode` (`bytecode_stream`), serializable `SymbolicExpr` ASTs, uniform bottom-up hierarchical `LibraryLearner` (`Opcode.CALL` folding across planning, language, and role plugins), `RolePluginTrainer` (`plugins/hbllm_role_trainer/`), innate `.hcir` seed (`hbllm.hcir.seed`) | `hbllm.hcir.skills` | [World Model API](docs/api/world-model.md) |
| **Security & Serving** | FastAPI REST + MCP server, per-tenant `CognitiveSystemRegistry` Pure-HCIR routing, `CognitiveBlackbox` driver, fail-closed `JWTAuthMiddleware`, two-tier subprocess sandboxing (`run_sandboxed_command`) | `hbllm.serving` / `hbllm.drivers` / `hbllm.security` | [Security](docs/security.md) |
| **Native Rust Substrate** | 10 Rust crates (`hbllm_hcir_graph`, `hbllm_simulation_engine`, `hbllm_structure_matcher`, `hbllm_compute`, `hbllm_perception_rs` + `NativePerceptionCore` FFI, …) | `rust/` / `hbllm.native` | [Rust Kernels](docs/api/rust-kernels.md) |

---

## Verified Benchmarks

### Sealed Held-Out v2 (`eval-phase3-final`, 2026-11-26)

Executed under the anti-tamper `eval-*` git tag gate on `benchmarks/suites/heldout.yaml` (`n = 120` unseen trials across 5 regimes, commit `072b4cb1`, ledger in `reports/heldout/LEDGER.md`):

| Metric | Measured Result | Wilson 95% CI | Notes |
|---|---|---|---|
| **Zero-Shot Solve Rate** | **0.9417** (`113 / 120`) | `[0.8845, 0.9715]` | Generality `0.8359`, `2` exploration deaths (`1.67%`, down from `4` in `eval-phase2-r10`), **0 LLM tokens** |
| **Cross-Seed Transfer** | **0.9035** (`114` episodes) | `[0.8354, 0.9453]` | `skills_consolidated = 28,330` across distinct procedural seeds (`widened_dev`: **0.9474**, CI `[0.8899, 0.9757]`) |
| **Same-Layout Replay** | **1.0000** (`6/6` tasks `5/5`) | — | Generality `0.8979`, `mean_steps_to_stable_policy = 0.0` |

**Per-Family Breakdown (`eval-phase3-final`):**
- `symbolic`: **100.0%** zero-shot (`100.0%` cross-seed transfer)
- `grid`: **97.5%** zero-shot (`100.0%` cross-seed transfer)
- `continuous`: **95.0%** zero-shot (`100.0%` cross-seed transfer)
- `stochastic_dynamic`: **95.0%** zero-shot (`89.47%` cross-seed transfer)
- `partial_observability`: **80.0%** zero-shot (`52.63%` cross-seed transfer)

### ADR 006 Fuzzy Symbolic Cognition — 2×2 Ablation (`2026-11-26`)

Measured across crisp baseline **A**, fuzzy grounding **B** (`α = 0.65`), fuzzy reasoning **C**, and full **D** ([2×2 Ablation Report](reports/ablation/2026-11-26_adr006_fuzzy_2x2_ablation.md), **0 LLM tokens**):

| Config | `dev` ZS (`n=20`) | `dev` CS (`n=16`) | `16×16 → 32×32` Shift (`n=20`) | Soft Unify & Compose (`n=20`) | `32×32` CPU p50 / p95 |
|---|---|---|---|---|---|
| **A (Crisp / Crisp)** | `0.9500` | `1.0000` | `0/20` | `0/20` | `24.73 / 34.36 ms` |
| **B (Fuzzy / Crisp)** | `0.9500` | `1.0000` | **`20/20`** | `0/20` | `30.78 / 41.92 ms` |
| **C (Crisp / Fuzzy)** | `0.9500` | `1.0000` | `0/20` | **`20/20`** | `25.55 / 32.53 ms` |
| **D (Fuzzy / Fuzzy)** | `0.9500` | `1.0000` | **`20/20`** | **`20/20`** | `30.01 / 43.72 ms` |

### Latest Closed-Loop, Language & Latency Verification (`e22ab96f`, 2026-12-05)

All evaluations executed with `--fuzzy-grounding --fuzzy-reasoning`, **0 LLM tokens**, and **0 exploration deaths** across `320` handcrafted closed-loop trials (`287 / 320` = **`0.8969`** combined zero-shot, reports archived in [`reports/dev/`](reports/dev/LEDGER.md)):

| Suite (`mode`) | Zero-Shot Solve (95% CI) | Generality | Cross-Seed Transfer (`skills`) | Mean p50 / p95 | Highlights |
|---|---|---|---|---|---|
| **`dev` (`handcrafted`)** | **0.9375** (`75/80`, `[0.8619, 0.9730]`) | `0.7209` | **1.0000** (`76/76`, `510`) | `4.76 / 24.02 ms` | `push=1.0`, `reach=1.0`, `symbolic=1.0`, `nav=0.75` |
| **`dev` (`snn`)** | **0.9375** (`75/80`, `[0.8619, 0.9730]`) | `0.7209` | **1.0000** (`76/76`, `510`) | `6.27 / 53.02 ms` | **100% parity** with `handcrafted` (`SNNPerceptualFeatureExtractor`) |
| **`independent` (`handcrafted`)** | **0.9250** (`37/40`, `[0.8014, 0.9742]`) | `0.8083` | **0.9722** (`35/36`, `90`) | `6.26 / 99.06 ms` | `external_minigrid=1.0000` (`30/30`), `frozenlake=0.70` |
| **`widened_dev` (`handcrafted`)** | **0.8917** (`107/120`, `[0.8234, 0.9356]`) | `0.8253` | **0.9912** (`113/114`, `596`) | `6.88 / 49.37 ms` | Up from `0.7750`; `stochastic_wind=0.90`, `partial_obs=1.0` |
| **`novelty` (`handcrafted`)** | **0.8500** (`68/80`, `[0.7559, 0.9121]`) | `0.8243` | **0.9167** (`66/72`, `209`) | `3.70 / 8.38 ms` | `palette_swap=1.0`, `maze_15x15=1.0`, `two_keys=1.0` |

- **Pure-HCIR Language Held-Out:** `language_heldout.yaml` **`24/24` (`1.0000`)**; `language_multilingual_heldout.yaml` **`8/8` (`1.0000`)** (`en`, `si`, `ta`, fuzzy hedges, unknown instruction).
- **Pure-Native Multimodal Suites (`R1` / `R2` / `R3`, `0` LLM / `0` Third-Party ASR):**
  - **V2/A2/S2/M2 Core (`bench multimodal --suite all`):** Visual `IoU=0.9552` / `topo_F1=1.0000`, Audio `OOD_rej=100.0%` / `causal=100.0%` / `pred=100.0%`, Sensory `sig_err=0.0384` / `str_err=0.0000`, Motion `traj_err=0.0010` / `ev_F1=1.0000`.
  - **Real-World Stress `R1` (`bench realworld`):** **`5/5` tracks passed** (`visual=0.9667`, `audio=1.0000`, `video_mp4=1.0000`, `sensory=1.0000`, `multichapter_book=1.0000`).
  - **Open-World Native `R2` (`bench openworld`):** **`7/7` tracks passed** (`OW1` visual `1.0000`, `OW2` speech `0.9375`, `OW3` dialogue `1.0000`, `OW4` wild manifest `1.0000`, `OW5` speech synthesis `0.8000`, `OW6` curiosity+skill `1.0000`, `OW7` live streaming `1.0000`).
  - **Generalization Stress `R3` (`bench stress-r3`):** **`4/4` tracks passed** (`R3-1` multi-accent noisy speech `0.8125` [`13/16`, `phrase_recall=1.0`, `ood_rejected=True`], `R3-2` multilingual `en`/`si`/`ta` speech `0.8750` [`7/8`, `3` scripts, `ood_rejected=True`], `R3-3` viewpoint/occlusion patch+SNN vision `0.8750` [`14/16`, `ood_rejected=True`, `rust_python_patch_cos=0.999998`], `R3-4` messy multimodal video stress `1.0000`).
- **SGE & Strict Latency Profile (`reports/profile/profile_e22ab96f.json` & `8af3ad4e`):** `hbllm bench sge` **`4/4`** (`383.82 ms`); `10/10` Rust crates active (`Decisional Cycle p95=0.316 ms <= 10 ms`; `32×32` E2E `CPU p95=2.51 ms <= 45 ms`).

> For native simulator benchmarks (`crafter`, `minigrid`, `gym_sokoban`, `overcooked_ai_py`, `minihack`, `ai2thor`, `safety_gymnasium`, `alfworld`, `arc_agi`), see **[Benchmarks & Profiling](docs/api/benchmarks.md)**.

### Large-Scale Out-of-Core I/O Benchmark (`P0`–`P4`, `1M+` In / `500k+` Out)

Verified with `python -m benchmarks.large_io_1m_benchmark --tokens 1050000 --mode no_llm` (`1,066,303` ingested tokens across `704` spans, peak `tracemalloc = 2.59 MB`, `0` LLM tokens; see **[Benchmarks & Profiling](docs/api/benchmarks.md)**):

| Benchmark Task | Result (`no_llm`) | Notes |
|---|---|---|
| `multi_needle_1m` | **3/3 found** (`p50 = 10.86 ms`) | Exact + symbol + BM25 + TF-IDF RRF (`NativeHybridSpanIndex`) |
| `global_enumeration_1m` | **48/48** (`143.98 ms`) | Batched SQLite + Rust Rayon parallel scan |
| `global_aggregation_1m` | **sum = 1185.0** (`181.24 ms`) | Deterministic partition map-reduce (`alpha: 24, beta: 24`) |
| `contradiction_audit_1m` | **1** (`75.73 ms`) | `CONTRADICTS` detection across distant spans |
| `needle_chain_1m` | **5 graph paths** (`45.26 ms`) | `NativeCrossSpanGraph` multi-hop traversal |
| `repo_synthesis_50k` | **14/14 verified** (`165.90 ms`) | `52,092` est. tokens, AST + JSON valid (`1` local repair) |
| `large_output_500k_plus` | **56/56 verified** (`773.47 ms`) | `532,896` est. tokens streamed (`14` checkpoint-resumed) |

---

## Quick Start

```bash
git clone https://github.com/hbllm/hbllm-core.git
cd HBLLM/core

# Core Pure-HCIR installation (no GPU / no PyTorch required)
pip install -e .

# Optional: install FastAPI/JWT server extras or build native Rust wheels
pip install -e ".[server]"
for crate in rust/*/; do [ -f "$crate/Cargo.toml" ] && maturin develop --manifest-path "$crate/Cargo.toml" --release; done
```

### Python SDK (Single Composition Root)

```python
from hbllm.hcir.world.percept import EmbodiedObservation
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

# 1. Boot the single canonical Cognitive OS runtime
system = build_cognitive_system(
    CognitiveSystemConfig(
        world_id="quickstart",
        memory_dir=None,  # In-memory SQLite / workspace (or path for persistence)
        enable_grounding=True,
        perception_mode="handcrafted",  # "handcrafted" | "snn" | "learned"
    )
)

# 2. LLM-free multilingual dialogue & knowledge graph ingestion
system.process_dialogue("A capacitor stores energy in an electric field.")
reply = system.process_dialogue("What does a capacitor store?")
print(reply.response_text)

# 3. Deterministic 5-stage cortical step on spatial observation
obs = EmbodiedObservation(
    lattice=[[0, 0, 0], [0, 1, 0], [0, 0, 2]],
    available_actions=[1, 2, 3, 4],
    context_id="quickstart",
    episode_id="0",
)
action, meta = system.engine.step(obs)
print(f"Action: {action}, Phase: {meta.get('phase')}")
```

### CLI

```bash
hbllm diagnostics                   # Hardware, Rust SIMD, and Cognitive OS health
hbllm info                          # Cognitive OS invariants and 5-stage cortical loop
hbllm kernel status                 # Inspect verified TransactionManager, stages & native graph
hbllm mind step --obs obs.json      # Single deterministic active-inference step
hbllm bench dev                     # Run frozen dev benchmark suite
hbllm bench profile                 # Profile substrate & 32x32 5-stage E2E latency
hbllm serve --port 8000             # Start FastAPI REST + MCP Server (requires .[server])
hbllm plugin list                   # List installed plugins in plugins/
```

> 📖 **[Quickstart Guide →](docs/guides/quickstart.md)** · **[CLI Manual →](docs/guides/cli.md)** · **[Configuration →](docs/guides/configuration.md)** · **[Deployment →](docs/guides/deployment.md)**

---

## Project Stats

| Metric | Value |
|---|---|
| Core source modules (`hbllm/`) | **603** Python files (`100%` LLM-free core & serving; legacy `memory`/`model`/`modules`/`data` removed) |
| HCIR Cognitive OS (`hbllm/hcir/`) | **345** Python files (`hbllm.hcir.seed`, `hbllm.hcir.fuzzy`, `hbllm.hcir.kernel`, ...) |
| Cortical World Model (`hbllm/hcir/world/`) | **41** Python files across active cortical stages & subpackages |
| Reasoning operators (`hbllm/hcir/reasoning/`) | **16** default composable operators (`0` LLM dependencies) |
| Workspace tiers | **4** (`Working`, `Brain`, `Persistent`, `Meta`) + out-of-core `SQLiteSpanStore` / `PostgresSpanStore` |
| Test suites | **320** core test files (`tests/`) + **84** plugin test files (`plugins/`) |
| Rust crates (`rust/`) | **10** PyO3 native acceleration crates |

---

## Documentation

| Section | Contents |
|---|---|
| **[Architecture](docs/architecture/overview.md)** | [Overview](docs/architecture/overview.md), [Entry Points](docs/architecture/entry-points.md), [HCIR Kernel OS](docs/architecture/hcir-kernel-os.md), [Large-Scale Out-of-Core I/O](docs/architecture/large-scale-io.md), [Homoiconic VM Plan](docs/architecture/homoiconic-vm-migration-plan.md), [Fuzzy Cognition Plan](docs/architecture/fuzzy-cognition-migration-plan.md), [Cortical World Model](docs/architecture/cortical-world-model.md), [Symbol Grounding](docs/architecture/grounding.md), [Language & Reading](docs/architecture/language-and-reading.md), [Reasoning Runtime](docs/architecture/cognitive-execution-runtime.md), [SNN Engine](docs/architecture/snn-cognitive-engine.md), [Capabilities & Curiosity](docs/architecture/capabilities-and-curiosity.md), [Memory Systems](docs/architecture/memory-systems.md), [Graph Substrate](docs/architecture/graph-substrate.md), [Sandboxing](docs/architecture/sandboxing.md), [Innate Priors](docs/architecture/priors.md) |
| **[ADRs](docs/adr/README.md)** | [ADR 001](docs/adr/0001-hbllm-core-architecture.md), [ADR 002](docs/adr/0002-operational-architecture-and-governance.md), [ADR 003](docs/adr/0003-epistemic-runtime.md), [ADR 004 (Pure-HCIR)](docs/adr/0004-pure-hcir-cognitive-os.md), [ADR 005 (Homoiconic VM)](docs/adr/0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), [ADR 006 (Fuzzy Cognition)](docs/adr/0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 007 (Canonical .hcir)](docs/adr/0007-canonical-hcir-textual-representation.md), [ADR 008 (Large-Scale I/O)](docs/adr/0008-large-scale-out-of-core-io-and-verified-cognition.md), [ADR 009 (Governance & Authority)](docs/adr/0009-epistemic-usage-normative-governance-and-principal-authority.md) |
| **[Guides](docs/guides/quickstart.md)** | [Quickstart](docs/guides/quickstart.md), [CLI Reference](docs/guides/cli.md), [Configuration](docs/guides/configuration.md), [Deployment](docs/guides/deployment.md), [Plugin SDK](docs/guides/plugins.md), [Custom Nodes](docs/guides/custom-nodes.md), [Packages & Skills](docs/guides/hbpkg-and-skills.md), [Persistence & Backup](docs/guides/persistence-backup.md), [Robotics & IoT](docs/guides/robotics-iot.md) |
| **[API Reference](docs/api/hcir.md)** | [HCIR Kernel](docs/api/hcir.md), [World Model](docs/api/world-model.md), [Language](docs/api/language.md), [Capabilities](docs/api/capabilities.md), [Reasoning](docs/api/reasoning.md), [SNN](docs/api/snn.md), [Memory](docs/api/memory.md), [Governance](docs/api/governance.md), [Security](docs/api/security.md), [Serving](docs/api/serving.md), [Benchmarks](docs/api/benchmarks.md), [Rust Kernels](docs/api/rust-kernels.md) |

---

## Contributing & License

See **[Contributing Guide](docs/contributing.md)** and **[AGENTS.md](AGENTS.md)** for engineering invariants, architectural ratchets, and verification commands.

HBLLM Core is released under **GNU General Public License v3.0 (GPLv3)** — see [LICENSE.md](LICENSE.md).

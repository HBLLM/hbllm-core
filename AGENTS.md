# HBLLM — Project Instructions & Cognitive Architecture Guide

> **Primary Directive for AI Agents:**
> This file is the authoritative reference for working on the HBLLM codebase. Read and uphold all architectural invariants, neuro-symbolic design rules, directory conventions, and engineering standards defined herein.

> [!NOTE]
> **Active Architectural Baseline (ADRs 005–011, `M0`–`M6`, `F0`–`F3`, `P0`–`P4`, `G0`–`G3`, CRASP Phase 1):** *"Code = CPU/ALU & Constitutional Kernel; Graph = Symbolic Mind."* New subsystems/memory/reasoning architectures are **frozen** under [CRASP (ADR 011)](docs/adr/0011-capability-refinement-and-architectural-stability-policy.md); refine existing capabilities sequentially (**Planning → Vision → Audio → Sensory → Integrated**). Layer-0 executes `math.fuzzy.*` / Rust (`10` crates) / SNN ALUs without `FuzzyNode`/`scikit-fuzzy` ([Fuzzy Plan](docs/architecture/fuzzy-cognition-migration-plan.md)).
> - **Sealed Phase 3 Baseline (`eval-phase3-final`, `072b4cb1`, `n=120`, `reports/heldout/LEDGER.md`):** `zero_shot=0.9417` (`113/120`, `2` deaths), `cross_seed=0.9035` (`28,330` skills), `replay=0.8979` (`6/6` `5/5`, `0` LLM tokens).
> - **Latest Verification (`e22ab96f`, `2026-12-05`, `reports/dev/LEDGER.md` & `reports/profile/profile_e22ab96f.json`, `0` exploration deaths):** `dev=0.9375` (`75/80`, XS `1.0000`, `100%` `snn` parity), `widened_dev=0.8917` (`107/120`, XS `0.9912`), `independent=0.9250` (`37/40`, XS `0.9722`), `novelty=0.8500` (`68/80`, XS `0.9167`); language held-out `24/24` + `8/8`; `10/10` Rust crates (`Decisional p95=0.333 ms`, `32×32` `CPU p95=3.95 ms`).

---

## 1. Project Vision & Core Invariants

HBLLM is a **human-brain-inspired, event-sourced Cognitive OS and homoiconic neuro-symbolic AI architecture**. Intelligence is not a monolithic transformer nor a pile of hardcoded Python `if/else` heuristics — it is a formal register-unification VM executing **experience-learned symbolic programs** stored inside **HCIR**.

### Non-Negotiable Invariants

1. **State Ownership Invariant:**
   > *"Nodes emit intent. HCIR owns state."*
   No brain node, cortex stage, or LLM directly mutates reality or memory stores. All mutations are proposed as `TransactionOperation`s committed atomically by `TransactionManager` (or `workspace.commit_operations(...)`).

2. **Reasoning Invariant:**
   > *"Operators calculate. HCIR decides what becomes reality."*
   Reasoning operators and cortical stages receive immutable snapshots (`FrozenGraphView` / `CognitiveContext`) and return pure result structures (`CognitiveResult` / `StageResult.operations`).

3. **Zero LLM Dependency & Latency Budget in Cognitive Core:**
   > The core runtime (`hbllm.hcir` — `world`, `grounding`, `reasoning`, `language`, `snn`, `capabilities`, `kernel`) is **100% LLM-independent**.
   Constraint solving, unification, planning, and spatial transforms run deterministically with zero external LLM calls (Rust kernels `< 0.2ms` per op; target `32×32` step budget `CPU p95 <= 45ms`). Offline-trained deterministic `FeatureExtractor` encoders (`snn`, `learned`) are permitted.

4. **Constitutional Governance:**
   > Every state mutation passes through `ConstitutionalVerifier` before commit. Unverified fallback managers are forbidden in production; violations trigger atomic rollback.

5. **Multi-Tenant Memory Isolation:**
   > All episodic, semantic, procedural, construction, and value nodes are strictly partitioned by `tenant_id` across every `TieredWorkspace` tier.

6. **Target State Evolution Principle (Forward Architecture Directive):**
   > *"Never write temporary duct tape. Always upgrade toward the target architecture."*
   Never add procedural hacks, monkey-patches, or level-specific `if/else` branches. Move the codebase monotonically along [M0–M6](docs/architecture/homoiconic-vm-migration-plan.md) toward declarative HCIR programs, formal transactions, and dynamic causal posteriors.

7. **General Intelligence Invariant (Task-Agnostic Core Directive):**
   > *"The core is general intelligence, never a single-task solver."*
   `hbllm.hcir` and `hbllm.runtime` must remain strictly domain-agnostic and task-agnostic. Never add dedicated puzzle/ARC-AGI solvers, game mechanics, or benchmark shortcuts inside `core/hbllm/`. Only the Spelke/active-inference innate priors cataloged in [`docs/architecture/priors.md`](docs/architecture/priors.md) are permitted in core; everything else must be learned in-environment. Single-task adapters belong strictly in `benchmarks/` or `plugins/`.

8. **Internal Memory Governance Invariant (No Ad-Hoc Attribute Sprawl):**
   > *"Never attach ad-hoc tracking attributes or monkey-patched state to engine instances."*
   Never invent instance flags (`engine._last_*`, `_feedback_assimilated`, `view.state.<attr> = ...`). Semantic ontology lives in `HCIRSymbolicWorldTheory` (`TransitionKnowledgeBase`), transient working salience in `PrefrontalWorkingMemory`, executable skills in `SkillNode`s, and long-term concepts/constructions in `TieredWorkspace`.

9. **Homoiconic Symbolic-First Invariant ("Code = CPU, Graph = Mind"):**
   > *"Python/Rust is the CPU and hardware ALU; all concepts, grammar, causal laws, and skills live as symbolic programs in HCIR."*
   - Layer-0 code (`hbllm/hcir/` runtime, Rust crates, SNN, math ALUs) must remain ontology-blind and language-blind.
   - Never add hardcoded English/multilingual verb/keyword lists, regex rule tables, Python-only `SymbolicPredicate` subclasses for domain mechanics, high-level Python "cheat" capabilities behind `Opcode.EXECUTE`, or metadata-only `SkillNode`s lacking executable `bytecode_stream`s.
   - Express linguistic patterns as `ConstructionNode`s, causal rules as probabilistic `CausalPredicate`/`LearnedRuleNode`s, and behaviors as parameterized ISA v2 `InstructionStream`s stored in `TieredWorkspace` and composed via `UNIFY` + `CALL`.

10. **Primary Cognitive Path — Observe, Learn, Compose & Execute (Minimal Role Seeds):**
    > *"Never write functions or pre-train for every real-world scenario. Observe → Learn bottom-up → Use → Execute."*
    - **Uniform Bottom-Up Learning:** Every domain (planning, wording/language, reasoning, physical devices) feeds ISA v2 `InstructionStream` traces into the single `LibraryLearner`, folding against pre-learned `SkillNode`s (`Opcode.CALL`) so higher-level skills compose bottom-up from prior knowledge.
    - **Minimal Seed + Plugin Role Training:** Seed only the minimum knowledge needed to bootstrap learning, and deliver role-specific curricula via `plugins/` rather than core code (e.g., for a washing machine, an everyday user starts with basic button/action affordances and learns *when* to use them from experience; a technician uses a separate plugin training flow to learn fault diagnosis and repair on the exact same core).

11. **Rust-First Core Migration Directive (Toward Pure Rust `hbllm-core`):**
    > *"Implement core systems Rust-first; treat Python core modules as transitional parity shells."*
    - Build all new Layer-0 ALUs, storage/indexing engines, binary snapshots, parsers, VM/unification hot paths, and cortical compute in `core/rust/` (using pure-Rust `rlib` crates + thin `cdylib` PyO3 wrappers, GIL-free `rayon`/`tokio`, and zero unjustified `unsafe`) per [`.agents/rules/rust_first_migration.md`](.agents/rules/rust_first_migration.md).
    - Keep Python strictly at the outer ecosystem/ML boundary (HF `datasets`, PyTorch CUDA/MPS GPU encoders, FastAPI/plugins) while steadily migrating core capabilities (`R0` storage/search → `R1` parsers → `R2` VM/kernel → `R3` cortical/reasoning → `R4` standalone Rust binary & C/UniFFI for Flutter/mobile).

---

## 2. The Cortical Epistemic Loop (`hbllm.hcir.world`)

All embodied and spatial problem solving follows the 5-stage active inference cycle:

```text
  1. SENSORY PERCEPTION & COORDINATE LIFTING (PerceptionStage)
     └─► 2. ASSIMILATION & SURPRISE INDUCTION (AssimilationStage)
         └─► 3. COUNTERFACTUAL SIMULATION & SUBGOAL SCHEDULING (SimulationStage)
             └─► 4. PREFRONTAL DELIBERATION & SAFETY GATING (DeliberationStage)
                 └─► 5. MOTOR DISPATCH & TRANSACTION EXECUTION (MotorStage)
```

> [!IMPORTANT]
> **Domain-Agnostic & Faculty Roster Gate:** New cortical/grounding faculties must use universal topological/causal principles and pass R1 ablation (`Δ > 0` on `widened_dev`) + latency (`CPU p95 <= 45ms` at `32×32`) gates (`reports/ablation/`). Keep: stage owners plus `body_schema`, `habenular_ior`, `remote_causal`, `object_planner`, `prediction_budget`, `budget_governor`, `acc_conflict_monitor`, `hazard_tracker`, `subgoal_stack` (`option_discovery`, `grounding_bridge` remain `experimental`).

---

## 3. The Three-Layer Cognitive Computer (Hardware ALU vs. Symbolic Mind)

HBLLM enforces a strict boundary between fixed substrate hardware and learned homoiconic software:

| Layer | Role | Implementation Substrate | Examples |
| :--- | :--- | :--- | :--- |
| **Layer 0: Hardware & ALUs** | Tight math, sensory lifting, graph hashing, unification VM | **Rust / SNN / Python CPU** | `hcir_graph` (BLAKE3), `hbllm_structure_matcher`, `hbllm_simulation_engine`, SNN encoders, `math.fuzzy.*` / `FuzzyLogicProfile` ALUs, geodesic/Bellman/Dirichlet math, `ConstitutionalVerifier` |
| **Layer 0: ISA v2 VM** | Register-unification virtual machine & allowlisted syscalls | **HCIR VM** (`bytecode.py`, `interpreter.py`) | Registers `$r0..$r7`, `CallStack`, 12 opcodes: `ASSERT`, `RETRACT`, `QUERY`, `EXECUTE`, `WAIT`, `FORK`, `MERGE`, `ROLLBACK`, dual-mode `UNIFY`, `BRANCH` (`ALPHA_CUT`), `CALL`, `RETURN` |
| **Layer 1: Innate Seed** | Minimal Spelke & active-inference priors at genesis | **Declarative `.hcir` Seed** (`hbllm/hcir/seed/`) | Object permanence, adjacency/containment, Pearl's *do(a)*, `RelationCompositionPolicy`, curiosity/inquiry (~25–35 seed rules bounded by `priors.md`) |
| **Layer 2: Symbolic Mind** | Concepts, grammar, causal laws, skills, macro consolidation | **Homoiconic Graph Nodes** (`TieredWorkspace`) | `ConstructionNode` (with hedges/gradables), `GroundedConceptNode`, `AdaptiveMembershipNode`, `SkillNode` (`bytecode_stream`), `LearnedRuleNode` |

### Role of LLMs in the Architecture
- **Never** call LLMs inside `hbllm/hcir/**` or real-time sensory-motor/reasoning loops.
- **Optionally** use external LLMs strictly outside core (`plugins/llm_scaffold/` or offline tooling) as high-level meta-compilers or optional shadow distillation aids when native construction unification is absent.

---

## 4. Concrete Code Patterns vs. Anti-Patterns

### Pattern A: State Mutation

```python
# ❌ FORBIDDEN: Direct graph, state, or engine mutation
workspace.graph.nodes["entity_10"] = new_node
view.state._feedback_assimilated = True

# ✅ CORRECT: Transactional commit via TransactionManager or commit_operations
workspace.commit_operations(
    [
        TransactionOperation(
            op=TransactionOp.UPSERT_NODE, node_id=new_node.id, node_data=new_node.model_dump()
        )
    ],
    author="memory_adapter",
)
```

Kernel guarantees: atomic commits (in-flight rollback on failure), verified `MERGE` diffs, snapshot `ROLLBACK`, and `KernelEventBus` notifications. Raw `add_node`/`upsert_node`/`remove_node`/`add_edge`/`remove_edge` are kernel-internal.

### Pattern B: Homoiconic Parameterized Skills vs. Hardcoded Python

```python
# ❌ FORBIDDEN: Procedural Python solver or metadata-only SkillNode
def solve_puzzle(grid, actions):
    if grid[2, 3] == 5:
        return [1, 1, 3]


SkillNode(skill_name="unlock", description="opens door")  # Discards executable bytecode!

# ✅ CORRECT: Parameterized homoiconic InstructionStream stored on SkillNode
stream = InstructionStream(
    author="wake_sleep_learner",
    instructions=[
        Instruction(
            opcode=Opcode.UNIFY,
            params={"pattern": {"role": "tool", "affords": "?target"}, "bind": "$r0"},
        ),
        Instruction(
            opcode=Opcode.CALL, params={"goal_pattern": {"intent": "navigate_to", "target": "$r0"}}
        ),
        Instruction(
            opcode=Opcode.EXECUTE,
            params={"capability": "motor.interact", "params": {"target": "$r0"}},
        ),
        Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
    ],
)
```

### Pattern C: Asynchronous Coordination

```python
# ❌ FORBIDDEN: Busy-waiting polling loops
while not engine.is_settled:
    await asyncio.sleep(0.05)

# ✅ CORRECT: KernelEventBus subscription or WAIT opcode
await services.event_bus.wait_for(event_type="perception.stabilized", timeout_ms=500)
```

### Pattern D: Actuator Features vs. In-Place Action Mutations

```python
# ❌ FORBIDDEN: Polluting actuator_features with avatar steps or in-place mutations
theory.actuator_features.add(hyp.premise_feature)

# ✅ CORRECT: Only verified distal switches belong in actuator_features
if hyp.hypothesis_type == HypothesisType.REMOTE_MECHANISM:
    if not theory.is_avatar_feature(hyp.premise_feature) and not theory.is_walkable(
        hyp.premise_feature
    ):
        theory.actuator_features.add(hyp.premise_feature)
```

### Pattern E: Sandboxed Subprocess Isolation

```python
# ❌ FORBIDDEN: Executing untrusted code in-process or keeping parent pipe write-end open
proc.start()
result = await _await_child(proc, parent_conn, timeout)
child_conn.close()

# ✅ CORRECT: Close write-end immediately in parent; await via executor + PermissionEngine
proc.start()
try:
    child_conn.close()
except Exception:
    pass
result = await loop.run_in_executor(None, lambda: _await_child(proc, parent_conn, timeout))
```

### Pattern F: Learned Constructions & Unknown Instructions vs. Hardcoded Keywords

```python
# ❌ FORBIDDEN: Hardcoding English verb/rule lists in compiler.py
for act_word in ("push", "move", "grab", "pull"):
    if text_lower.startswith(act_word):
        ...

# ✅ CORRECT: Graph Construction Unification + 4-Step Unknown Resolution
# 1. Partial UNIFY binds known slots into $r0..$rk; isolates unknown span as UnknownNode.
# 2. QUERY TieredWorkspace (reading definitions / hypernyms) + Analogy (hbllm_structure_matcher).
# 3. If unresolved, FORK simulation or emit REQUEST_EVIDENCE to ground outcome.
# 4. Commit learned ConstructionNode + SkillNode transactionally so future instructions reuse it.
```

---

## 5. Agent Anti-Patterns Blacklist (Strictly Forbidden)

1. **No Single-Task Solvers or Game Hacks in Core:** Never insert task-specific heuristics or ARC-AGI solvers into `core/hbllm/`.
2. **No Direct SQLite / DB Queries:** Never call `sqlite3.connect` / `aiosqlite.connect` outside `stores/`, `persistence/`, or `security/`. Route through `HCIRMemoryBackend` / `TieredWorkspace`.
3. **No External LLM Imports in Core:** Never import `openai`, `anthropic`, `litellm`, `transformers`, or `plugins.llm_scaffold` inside `hbllm/hcir/**` (and `hbllm/serving/` runs strictly Pure-HCIR with zero external LLM providers).
4. **No Bypassing `ConstitutionalVerifier`:** Never commit unvalidated state or instantiate production `TransactionManager(..., verification_stages=[])`.
5. **No Monkey-Patching / Band-Aid Fixes:** Always upgrade toward [ADR 005](docs/adr/0005-homoiconic-symbolic-vm-and-experience-first-cognition.md) and the [Migration Plan](docs/architecture/homoiconic-vm-migration-plan.md).
6. **No Ad-Hoc Engine Attributes:** Never add `_last_*` or `_feedback_assimilated` fields on `AutonomousEpistemicEngine` or `view.state` (Rule 1.8).
7. **No Hardcoded Lexical Tables, High-Level `EXECUTE` Escapes, or Metadata-Only Skills:** Never add new Python verb/color keyword tables in `hcir/`, hide planning/reasoning logic behind `EXECUTE` syscalls, or save `SkillNode`s without executable `bytecode_stream`s (Rule 1.9).

---

## 6. Rust Substrate, Build Workflow & Pure-Rust Roadmap (`core/rust/`)

Pure-Rust acceleration spans 10 crates under `core/rust/` (including `hcir_graph`, `simulation_engine`, `structure_matcher`, `perception`, `compute_kernel`, `concept_extract`, `semantic_search`) exposed via PyO3, targeting full migration of core cognition into standalone Rust (`R0`–`R4`, `.agents/rules/rust_first_migration.md`):

```bash
cd core/rust/hcir_graph && maturin develop --release
cargo test --workspace && cargo clippy --all-targets -- -D warnings
```

- **Pure-Rust First & Crate Split:** Keep pure-Rust core logic in GIL-free `rlib` modules and PyO3 glue in thin `cdylib` shims so crates also compile cleanly into standalone binaries and C/UniFFI mobile targets (Flutter/Android/iOS).
- **Parity & Fork/Diff:** `NativeGraphAdapter` must match pure-Python semantics during transition (`SubstrateDivergenceError` on divergence); `CognitiveGraph.native_health()` reports substrate status and `graph.fork()` is copy-on-write with `O(dirty)` `workspace.diff_branch()`. See `docs/architecture/graph_substrate.md`.

---

## 7. Codebase Architecture & Key Locations

```text
HBLLM/core/
├── AGENTS.md                        # Authoritative project instructions (< 24 KB rule limit)
├── .agents/
│   ├── rules/                       # Always-on rules (general_intelligence, homoiconic_symbolic_vm, governance_and_io, rust_first_migration)
│   └── skills/                      # On-demand skills (hcir-symbolic-vm, rust-alu-and-snn-substrate, ...)
├── hbllm/
│   ├── hcir/                        # Pure-HCIR Cognitive OS (0 LLM imports)
│   │   ├── bytecode.py, interpreter.py, stdlib.py, compiler.py, fuzzy.py, nodes.py, graph.py
│   │   ├── workspace_tiers.py, learning_loop.py, seed/, kernel/, stores/, adapters/, algorithms/
│   │   ├── skills/                  # Declarative skill ASTs, induction & wake-sleep library learning
│   │   ├── world/                   # 5-stage CorticalPipeline & subpackages + TransitionKB
│   │   ├── grounding/               # Symbol Grounding Engine (features, tracking, concepts)
│   │   ├── language/                # Non-LLM Multilingual Runtime (en/si/ta, Track T4 reading)
│   │   ├── reasoning/               # UnifiedReasoningRuntime + 16 operators + MathCorpusEngine
│   │   ├── planning/                # UniversalSymbolicPlanner + OutputCompiler / ContractRegistry DAG
│   │   ├── snn/                     # LIF/Izhikevich, R-STDP, neuromodulation, eligibility, reflex, k-WTA index, perception
│   │   └── capabilities/            # Curiosity, BeliefConflictResolver, sandboxed executors
│   ├── runtime/bootstrap.py         # Single composition root (build_cognitive_system)
│   ├── drivers/                     # CognitiveBlackbox, knowledge_graph, spatial_planner, hardware drivers
│   ├── hbpkg/                       # .hbpkg packaging, SKILL.md parser & installer
│   ├── persistence/                 # persistence service, db_pool, sqlite_profiles, backup
│   ├── serving/                     # FastAPI/MCP server, CognitiveSystemRegistry, LargeIOService, WorkspaceManager
│   └── config/, network/, observability/, perception/, plugin/, security/, training/, utils/
├── rust/, plugins/, benchmarks/suites/, graphify-out/, tests/
└── docs/
    ├── adr/0005-homoiconic-symbolic-vm-and-experience-first-cognition.md
    ├── adr/0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md
    ├── adr/0008-large-scale-out-of-core-io-and-verified-cognition.md
    ├── adr/0009-epistemic-usage-normative-governance-and-principal-authority.md
    └── architecture/large-scale-io.md, homoiconic-vm-migration-plan.md, fuzzy-cognition-migration-plan.md
```

---

## 8. Knowledge Graph Navigation (`graphify`)

1. **Query `graphify-out/` before broad greps:**
   ```bash
   graphify query "<concept or question>"
   graphify explain "<path/to/file.py>::<Symbol>"
   graphify path "<SymbolA>" "<SymbolB>"
   ```
2. **Keep in sync after substantial `.py` edits:** Run `graphify update .` (AST-only, zero LLM cost).

---

## 9. Engineering Standards, Skills & Workflows

- **Rust & Python Standards:** Pure-Rust first for core (`cargo test`, `cargo clippy`, zero unjustified `unsafe`); Python 3.11+ (`from __future__ import annotations`, strict static typing, `<= 2,600` LOC cap, Ruff/MyPy clean, preserve docstrings) for outer orchestration & plugins.
- **Workspace Skills:** Activate `.agents/skills/` before editing the ISA/VM (`hcir-symbolic-vm`), Rust/SNN/planning ALUs (`rust-alu-and-snn-substrate`), compiler/language (`embodied-construction-grammar`), world/ALUs (`cortical-alu-and-world-migration`), skill induction (`wake-sleep-skill-consolidation`), or final verification (`hcir-architecture-verification`).
- **Validation Commands (from `HBLLM/core/`):**
  ```bash
  HBLLM_DATABASE_URL="" .venv/bin/pytest tests/unit/hcir/ tests/unit/architecture/ -q
  .venv/bin/python -m hbllm diagnostics && .venv/bin/python -m hbllm kernel status
  .venv/bin/python -m hbllm bench dev --fuzzy-grounding --fuzzy-reasoning && .venv/bin/python -m hbllm bench profile --strict
  ```
- **Ecosystem Context:** Multi-tenant admin web app (Laravel + Filament), cross-platform mobile (Flutter), Sentra adapters (`plugins/`).

---

## 10. Quick Decision Checklist for Agents

Before completing any task, verify:
1. [ ] **Code = CPU, Graph = Mind & Rust-First Core:** Cognition lives as HCIR programs/constructions/posteriors; new core hot paths/ALUs/stores implemented Rust-first in `core/rust/`?
2. [ ] **State Ownership & Tenancy:** All mutations go via `TransactionManager` / `commit_operations` with strict `tenant_id` scoping?
3. [ ] **Homoiconic Skills & Governance:** Learned `SkillNode`s carry executable `bytecode_stream`s; ADR 009 taint firewall & normative tiers enforced?
4. [ ] **LLM-Free & Semantic Orthogonality:** Zero LLM/`skfuzzy`/`FuzzyNode`, `FuzzyAssertion` separate from `EpistemicBelief`, only `priors.md` innate priors?
5. [ ] **Internal Memory & I/O Governance:** No ad-hoc `_last_*` / `view.state` attrs; large corpora routed via `ISpanStore` & disk-backed `HybridSpanIndex`?
6. [ ] **Observe–Learn–Execute & Verified:** Minimal seed + uniform `LibraryLearner` (or `plugins/`); `.venv/bin/pytest`, `AGENTS.md` `< 24 KB`, and `graphify update .` run?

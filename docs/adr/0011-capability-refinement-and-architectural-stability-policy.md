# ADR 011: Capability Refinement & Architectural Stability Policy (CRASP)

- **Status:** Active (`Phase 1 — Planning Excellence`)
- **Date:** 2026-12-09
- **Deciders:** HBLLM Architecture Team
- **Supersedes / Extends:** Governance policy extending [ADR 004](0004-pure-hcir-cognitive-os.md)–[ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md)

---

## 1. Context & Problem Statement

Through ADRs 004–010, HBLLM established its foundational Pure-HCIR cognitive architecture:
- Register-unification ISA v2 VM (`bytecode.py`, `interpreter.py`, `stdlib.py`) and homoiconic `TieredWorkspace` (`nodes.py`, `workspace_tiers.py`)
- 5-stage `CorticalPipeline` and `TransitionKnowledgeBase` (`hbllm/hcir/world/`)
- Deterministic planning, simulation, and Rust ALUs (`hbllm/hcir/planning/`, `core/rust/`)
- 4-modality symbol grounding & perception (`hbllm/hcir/grounding/`, `hbllm/perception/`)
- Out-of-core `ISpanStore` / `HybridSpanIndex`, evidence collections, ADR 009 normative governance, and ADR 010 HITL feedback

Further architectural expansion without consolidating the intelligence, reliability, and integration of existing subsystems increases maintenance surface and integration drag faster than real capability gains. HBLLM therefore transitions from **architectural expansion** to the **Capability Refinement Phase**.

---

## 2. Decision — HBLLM Capability Refinement & Architectural Stability Policy (CRASP)

### 2.1 Architectural & Feature Freeze Policy

| Development Activity | CRASP Policy |
| :--- | :--- |
| New cognitive subsystems | **Frozen** |
| New memory architectures | **Frozen** |
| New reasoning architectures | **Frozen** |
| Planning refinement | **Allowed (Phase 1 Priority)** |
| Vision refinement | **Allowed (Phase 2)** |
| Audio refinement | **Allowed (Phase 3)** |
| Sensory integration refinement | **Allowed (Phase 4)** |
| Performance optimization & Rust migration (parity-preserving) | **Allowed** |
| Bug fixes, reliability, security & static analysis | **Allowed** |
| Benchmark, ablation & held-out improvements | **Required** |
| Architectural changes | **Evidence-driven only** |

**Narrow Exception Rule:** An architectural change is permitted *only* when reproducible benchmark/test evidence demonstrates that a capability limitation cannot be resolved within the existing architecture, and the change must be the smallest justified modification.

**Core Zero-LLM Guarantee:** All core HCIR refinement and evaluations remain **100% LLM-independent**. External LLMs remain strictly optional outer translators for ambiguous natural language, never owners of planning or world-state transitions.

### 2.2 Rust Migration Boundary (Semantics-Preserving)

Pure-Rust migration under `.agents/rules/rust_first_migration.md` remains active **strictly as an implementation, determinism, efficiency, and portability refinement**, not as a vehicle for unapproved architectural expansion:

| Allowed | Not Automatically Allowed |
| :--- | :--- |
| Port existing Python functionality to Rust | Introduce new cognitive behavior |
| Optimize existing hot paths | Add new reasoning mechanisms |
| Improve deterministic execution | Change established semantics |
| Reduce memory consumption | Introduce new subsystem dependencies |
| Improve mobile portability (`rlib` / C / UniFFI) | Expand architectural scope |

Every Rust migration change requires Python/Rust differential tests, deterministic replay, parity benchmarks (`--mode handcrafted` / `--mode snn` / native vs. Python parity), and latency/memory measurement (`cargo test --workspace`, `cargo clippy --all-targets -- -D warnings`, `test_rust_abi_version.py`).

### 2.3 Mandatory Prove-or-Prune Gate

Every experimental subsystem, feature flag, or auxiliary faculty (including `experimental` faculties such as `CorticalGroundingBridge` and `option_discovery`) must pass a **Prove-or-Prune** review via repeatable ablation experiments (`reports/ablation/`):

1. Does it demonstrably improve an existing capability?
2. Does it improve held-out / independent-seed performance?
3. Does it introduce additional computational, latency, or maintenance costs?
4. Does removing it cause measurable regression?
5. Does it duplicate functionality already provided elsewhere?

Components that fail to demonstrate positive net value (`Δ > 0` on independent/widened evaluation within latency budgets) must be simplified, merged, or pruned rather than retained indefinitely.

### 2.4 Non-Aggregated Five-Dimension Capability Scorecard

Progress is **never** collapsed into a single composite score. Every capability phase must report and pass all five dimensions independently:

| Dimension | Definition & Measurement Focus |
| :--- | :--- |
| **1. Accuracy** | Correctness of planning, perception, grounding, and task execution across dev, widened, novelty, and independent/held-out splits. |
| **2. Reliability** | Consistency across repeated trials, independent seeds, cross-seed transfer, and zero-exception deterministic replay. |
| **3. Robustness** | Stability under unfamiliar conditions: stochastic dynamics, long horizons, decoy hazards, occlusion, noise, lighting shifts, overlapping audio, and missing modalities. |
| **4. Efficiency** | Step latency (`p50`/`p95`), memory footprint, search expansions, and compile/execution cost (`32×32 CPU p95 <= 45 ms`). |
| **5. Auditability** | End-to-end traceability of plans, beliefs, contradictions, and decisions back to HCIR evidence, rules, and causal provenance. |

**Mandatory Validation Protocol per Refinement:**
- Baseline benchmark + target benchmark
- Independent-seed and/or held-out evaluation (respecting the `eval-*` held-out anti-tamper gate)
- Unit/architecture regression tests
- Ablation test isolating the causal contribution of the change

### 2.5 Capability Maturity & Completeness Principle

> **Capability completeness is not feature completeness.**

A capability is mature only when it operates reliably across diverse environments, propagates uncertainty faithfully, recognizes its own limits, recovers cleanly from failures, and provides an auditable account of its decisions.

---

## 3. Phased Execution Sequence

Capabilities are refined sequentially so each layer rests on a verified foundation:

1. **Phase 1 — Planning Excellence (Active):**
   Stabilize and evaluate `hbllm/hcir/planning/` + `rust/simulation_engine/`; deepen goal decomposition, temporal/causal/counterfactual reasoning, resource planning, adaptive execution, failure recovery, and long-horizon coherence across the full `Predict → Plan → Simulate → Evaluate → Execute → Observe → Adapt` cycle; lift `long_horizon_dev` and `decoy_hazard` tails; fix known correctness gaps (`output_compiler.py`, `validation.py`); lock baseline before Phase 2.
2. **Phase 2 — Vision Excellence:**
   Move from recognition/roundtrip to persistent relational, 3D/spatial-temporal, affordance, permanence, motion, and uncertainty-aware visual understanding inside HCIR.
3. **Phase 3 — Audio Excellence:**
   Strengthen speech + non-speech environmental/music perception, multi-source separation, temporal acoustic reasoning, cross-modal grounding, and expressive natural speech output as first-class HCIR evidence.
4. **Phase 4 — Sensory Integration Excellence:**
   Unify vision, audio, IMU/spatial/range, and proprioceptive streams via cross-modal entity identity, temporal synchronization, contradiction detection, uncertainty propagation, and missing-modality resilience.
5. **Phase 5 — Integrated Intelligence Validation:**
   End-to-end multi-modal, long-horizon closed-loop validation combining perception, world modeling, planning, reasoning, and governed action.

See [Capability Excellence Roadmap](../architecture/capability-excellence-roadmap.md) for operational targets, scorecards, and current phase tracking.


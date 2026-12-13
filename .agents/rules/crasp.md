# Rule: Capability Refinement & Architectural Stability Policy (CRASP)

HBLLM is in its **Capability Refinement Phase** ([ADR 011](../../docs/adr/0011-capability-refinement-and-architectural-stability-policy.md)). Maximize intelligence, reliability, robustness, efficiency, and auditability of the existing architecture instead of expanding architectural breadth.

## 1. Architectural & Feature Freeze
- **Frozen by Default:** New cognitive subsystems, new memory architectures, and new reasoning architectures are **frozen**.
- **Allowed & Prioritized:** Refining Planning (Phase 1), Vision (Phase 2), Audio (Phase 3), and Sensory Integration (Phase 4); performance optimization; bug fixes; reliability/security hardening; and benchmark/ablation improvements.
- **Evidence-Driven Exception:** Architectural changes are allowed *only* when reproducible evidence proves an existing capability limitation cannot be solved within the current architecture, using the smallest justified change.

## 2. Rust Migration Boundary (Implementation Refinement Only)
- Porting existing Python hot paths/ALUs into `core/rust/` (per `rust_first_migration.md`) is **allowed** only when it preserves existing contracts and semantics (optimizing latency, determinism, memory, or mobile portability without adding new cognitive behavior or reasoning mechanisms).
- Every Rust port requires Python/Rust differential tests, deterministic replay, parity checks, and performance evidence.

## 3. Mandatory Prove-or-Prune Gate
- Experimental subsystems/flags (e.g., `CorticalGroundingBridge`, `option_discovery`) must justify their existence with repeatable ablations (`reports/ablation/`): net positive capability/held-out lift, acceptable cost, measurable regression if removed, and no duplication. Unproven components must be pruned or simplified.

## 4. Non-Aggregated Five-Dimension Scorecard & Sequence
- Never collapse evaluation into a single composite score. Independently track and verify:
  1. **Accuracy**
  2. **Reliability** (multi-seed consistency, deterministic replay, zero swallowed exceptions)
  3. **Robustness** (long-horizon, decoy hazards, noise, occlusion, missing modalities)
  4. **Efficiency** (`p50`/`p95` latency, memory, search expansions; `32×32 CPU p95 <= 45 ms`)
  5. **Auditability** (evidence/provenance traceability in HCIR)
- Refine in phase order: **Phase 1 Planning → Phase 2 Vision → Phase 3 Audio → Phase 4 Sensory Integration → Phase 5 Integrated Validation**. Do not move to the next phase until the current phase baseline is evaluated (including independent seeds / non-dev splits) and locked.
- **Capability completeness is not feature completeness.**


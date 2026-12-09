# Architecture Decision Records (ADRs)

This directory contains records of key architectural decisions made for the **HBLLM Core** system.

## Index of ADRs

| ADR ID | Title | Status | Date |
| :--- | :--- | :--- | :--- |
| [0001](0001-hbllm-core-architecture.md) | HBLLM Core Master Cognitive System Architecture | **Accepted (Historical)** | 2026-07-17 |
| [0002](0002-operational-architecture-and-governance.md) | Long-Term Operational Architecture, Tripartite Executive & Digital Twin | **Implemented** | 2026-07-17 |
| [0003](0003-epistemic-runtime.md) | Domain-Neutral Epistemic Runtime for Autonomous Discovery | **Superseded by ADR 004** | 2026-08-08 |
| [0004](0004-pure-hcir-cognitive-os.md) | Pure-HCIR Cognitive OS & LLM-Free Core Consolidation | **Implemented (Baseline for ADR 005)** | 2026-11-23 |
| [0005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md) | Homoiconic Symbolic VM & Experience-First Cognition (Phase 3 Target) | **Implemented (Baseline for ADR 006)** | 2026-11-25 |
| [0006](0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md) | Fuzzy Symbolic Cognition & Adaptive Semantics (Phase 4, F0–F3) | **Implemented (2×2 Ablation Verified)** | 2026-11-26 |
| [0007](0007-canonical-hcir-textual-representation.md) | Canonical `.hcir` Textual Representation & Lossless S-Expression Codec | **Implemented (Phases 1–7 Verified)** | 2026-11-27 |
| [0008](0008-large-scale-out-of-core-io-and-verified-cognition.md) | Large-Scale Out-of-Core Cognitive I/O, Bounded Transduction & Verified Compilation | **Implemented (`P0`–`P4` + Rust + Math/Training)** | 2026-12-02 |
| [0009](0009-epistemic-usage-normative-governance-and-principal-authority.md) | Epistemic Usage Boundaries, Normative Law Hierarchy & Principal Authority | **Implemented (`G0`–`G3`)** | 2026-12-03 |
| [0010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md) | Human-in-the-Loop Interventions & Closed-Loop Feedback | **Implemented (`H0`–`H3`)** | 2026-12-05 |
| [0011](0011-capability-refinement-and-architectural-stability-policy.md) | Capability Refinement & Architectural Stability Policy (CRASP) | **Active (`Phase 1 — Planning Excellence`)** | 2026-12-09 |

## ADR Guidelines

- All architectural decision records follow the Markdown Architectural Decision Records (MADR) format.
- ADRs document significant design choices, rationale, alternative solutions considered, and downstream consequences.
- New ADRs must be submitted via PR and reviewed by core maintainers.

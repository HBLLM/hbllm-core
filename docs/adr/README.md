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
| [0012](0012-verified-state-and-execution-evidence.md) | Verified State and Execution Evidence | **Proposed** | 2026-12-11 |
| [0013](0013-verified-executable-knowledge-lifecycle.md) | Verified Executable Knowledge Lifecycle | **Proposed** | 2026-12-11 |
| [0014](0014-unified-belief-evidence-and-causal-semantics.md) | Unified Belief, Evidence and Causal Semantics | **Proposed** | 2026-12-11 |
| [0015](0015-resource-bounded-reflective-cognition.md) | Resource-Bounded Reflective Cognition | **Proposed** | 2026-12-11 |
| [0016](0016-open-world-semantic-and-multimodal-generalization.md) | Open-World Semantic and Multimodal Generalization | **Proposed** | 2026-12-11 |
| [0017](0017-concurrent-and-federated-trust-boundaries.md) | Concurrent and Federated Trust Boundaries | **Proposed** | 2026-12-11 |
| [0018](0018-autonomous-micro-action-discovery-and-developmental-skill-hierarchy.md) | Autonomous Micro-Action Discovery and Developmental Skill Hierarchy | **Proposed** | 2026-12-11 |
| [0019](0019-meaning-ir-and-compositional-language-parsing.md) | Versioned Compositional `MeaningIR`, Span-Aware Parsing & Ranked Coreference | **Accepted (Work Package B)** | 2026-12-16 |
| [0020](0020-versioned-dialogue-state-and-verified-lexical-learning.md) | Versioned Dialogue State, Durable Lexical Revision & Verified Pragmatic Learning | **Accepted (Work Package C)** | 2026-12-16 |
| [0021](0021-response-plan-generation-and-verified-retrieval.md) | Typed `ResponsePlan`, Multi-Modal Generation & Support-Calibrated Retrieval | **Accepted (Work Package D)** | 2026-12-17 |
| [0022](0022-multilingual-translation-ontology-senses-and-reading-provenance.md) | MeaningIR Translation, Sense-First Ontology, Provenance Reading & Bounded Ingest | **Accepted (Work Package E)** | 2026-12-17 |
| [0023](0023-bounded-matching-observability-and-release-evaluation.md) | Resource-Bounded Construction Matching, Sanitized Observability & Release Evaluation | **Accepted (Work Package F)** | 2026-12-17 |

## ADR Guidelines

- All architectural decision records follow the Markdown Architectural Decision Records (MADR) format.
- ADRs document significant design choices, rationale, alternative solutions considered, and downstream consequences.
- New ADRs must be submitted via PR and reviewed by core maintainers.

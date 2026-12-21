# HBLLM — AGKI Architecture & CRASP Scope (`afebc07f`)

- **CRASP Policy (ADR 011):** **Preserved** — zero new parallel brains, stores, opcodes, planners, or LLM imports.
- **Owner Reuse Map:**
  - Taxonomy/ontology/revisions: `hbllm/hcir/stores/ontology_store.py` (`LexicalOntologyStore`)
  - Concept registry & bounded prediction stats: `hbllm/hcir/grounding/concepts/registry.py` (`GroundedConceptRegistry`)
  - Analogy edge-direction validation: `hbllm/hcir/reasoning/operators/analogy.py` (`AnalogyOperator`)
  - Testimony source separation: `hbllm/hcir/capabilities/epistemic_curiosity.py` (`EpistemicCuriosityController`)
  - Typed ephemeral proof & R11–R18 boundary: `hbllm/hcir/language/core/ephemeral_evidence.py`
  - Evaluation extension: `benchmarks/iiec/families/agki_v1.py` + `benchmarks/iiec/runner.py` (`--suite agki_v1`)
- **Phase-Gated Deferrals:** `AGKI-029`–`AGKI-031` remain `DEFERRED_CRASP` (Planning active; Vision/Audio/Sensory/Integrated follow sequentially).
- **Deployment Profile:** `LOCAL_SINGLE_WRITER_ONLY` (`hard_native_memory_enforcement=false`).

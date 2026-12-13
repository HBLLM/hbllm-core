# ADR 016: Open-World Semantic and Multimodal Generalization

- **Status:** Proposed (not accepted or implemented)
- **Date:** 2026-12-11
- **Deciders:** HBLLM maintainers (approval pending)
- **Supersedes / Extends:** Extends [ADR 004](0004-pure-hcir-cognitive-os.md), [ADR 005](0005-homoiconic-symbolic-vm-and-experience-first-cognition.md), [ADR 006](0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 008](0008-large-scale-out-of-core-io-and-verified-cognition.md), [ADR 009](0009-epistemic-usage-normative-governance-and-principal-authority.md), [ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md).
- **Dependencies:** [ADR 012](0012-verified-state-and-execution-evidence.md), [ADR 013](0013-verified-executable-knowledge-lifecycle.md), [ADR 014](0014-unified-belief-evidence-and-causal-semantics.md), [ADR 015](0015-resource-bounded-reflective-cognition.md); independent evaluation starts immediately.
- **Audit baseline:** [`c36c7552`](https://github.com/HBLLM/hbllm-core/commit/c36c7552b47c844ab710bba6e11f8576ad6a0736) (`master`, 2026-12-07)

---

## 1. Context & Problem Statement

The project already has language-neutral semantic frames, English grammar, declarative Sinhala/Tamil profiles, lexical acquisition, visual/audio/motion/sensory grounding, multimodal learning, tracking and bidirectional symbolic canvas. The challenge is generalization to new combinations, ambiguous situations and changing environments, not adding independent language or modality-specific brains.

The audited reference resolver falls back to the first discourse entity even after explicit constraints fail (`hbllm/hcir/language/core/reference.py:85–101`). Ring-buffer blocking can restart a timeout after wakeup (`hbllm/hcir/grounding/bus/ring_buffer.py:63–111`). Canvas overflow truncates queued operations while materialized state advances, creating a possible synchronization gap (`hbllm/serving/studio/canvas.py:293–349`). Language held-out evaluation accepts a substring match alongside success/known status; this does not establish semantic correctness (`hbllm/benchmarks/language_heldout_eval.py:209–234`). Full language and multimodal wiring was not audited; these are targeted findings and proposed capability contracts, not a declaration that existing subsystems are missing.

## 2. Decision Drivers

- Make the same HCIR cognition accessible through languages and modalities without an autoregressive LLM dependency.
- Preserve ambiguity, polarity, time, evidence and persistent entity identity end to end.
- Enable safe active perception, research and long-horizon problem solving through existing reasoning and learning infrastructure.
- Evaluate semantic correctness and independent transfer rather than surface similarity or memorized tasks.

## 3. Decision — Shared Compositional Semantics, Persistent Grounding and Independent Evaluation

### 3.1 Semantic interface and composition

Extend existing `SemanticFrame`, thematic roles, universal language engine, discourse resolver and grounded frames. Define a normalized meaning representation over existing HCIR predicates, entities, propositions, goals, skills and constraints. Compositional operators should support conjunction, negation, quantification, comparisons, temporal ordering, modality, nested relations, coreference and discourse commitments as required by measured failure cases. Tense, polarity, modality and evidentiality that change meaning are semantic, not disposable surface metadata. Language-specific morphology, syntax, tokenization and realization remain in profiles/adapters, while inference and goal selection remain shared HCIR mechanisms. Preserve exact lexical provenance separately from normalized meaning.

Maintain a bounded set of parse/reference hypotheses with evidence and uncertainty under ADR 014; do not silently select an incompatible referent. If constraints admit no referent, return grounding failure or clarification; if multiple materially different referents remain, retain ambiguity or request clarification (ADR 010). Resolve in a scoped session against current entity/world revision; stale references must revalidate. Grounded commands become verified goal/action proposals subject to kernel authority, not direct calls from parsing. Realization reflects actual evidence, uncertainty, source, polarity and failure state; a fluent surface response is not proof of semantic correctness.

Learn lexicon, constructions and compositional mappings through interaction, reading and verified feedback using existing acquisition mechanisms. Candidate mappings require provenance, counterexamples and validation before durable promotion. Unsupported constructions remain explicitly unsupported until learned or implemented. Do not hardcode benchmark utterances or use generated text as unquestioned ground truth.

### 3.2 Multimodal identity and time

Use the existing grounding contracts and tracking/association stack to maintain canonical scoped entity/event identities, with observation-to-entity hypotheses and persistent identity across occlusion, motion, delayed arrivals and modality changes. Each observation identifies source, modality, sensor/event timestamp, ingestion time, coordinate frame/calibration, content/evidence reference, quality and dependency group. Specify ordering/watermarks, tolerances, clock mapping, transforms and temporal validity; do not compare unsynchronized timestamps as if they share a clock. Track merge/split lineage, uncertainty and contradictory evidence; identity corrections update downstream references through governed truth maintenance (ADR 014). Keep raw media in bounded buffers or content-addressed out-of-core storage with tenant/retention policy, not an unbounded authoritative Python cache.

The canvas, soundscape and rendered outputs are versioned projections of cognitive or external state, not independent authority. Carry base/target revision, scope and branch in deltas; if an overflow, gap or conflict invalidates incremental delivery, mark resynchronization required and issue a complete versioned snapshot rather than advancing a falsely coherent client. Bound producer/consumer waits by monotonic deadlines, account for drops and preserve ordering guarantees. Distinguish observed scene, simulated scene and generated/rendered proposal; do not treat generated imagery or synthetic signals as observed facts without explicit provenance.

### 3.3 Active perception and action grounding

Select information-seeking observations using the belief/observation model of ADR 014 and the resource/stop policy of ADR 015. Prefer discriminating, safe, authorized observations; record expected versus observed information value. Ask for human clarification when physical inspection is unavailable, risky or less efficient. Action intents bind a grounded entity and expected outcome to the exact authorization and payload (ADR 012). Stale identity, changed state or expired authority triggers revalidation. Outcome verification compares predicted and observed evidence, with unresolved/uncertain outcomes explicitly represented. Learned sensory or linguistic associations cannot grant execution permissions.

### 3.4 Open-world research and prospective reasoning

Reuse autonomous epistemic experiments, curiosity, planning, goals, interventions and skill learning. An autonomous research task follows a bounded loop: identify knowledge gap; propose competing hypotheses; choose an authorized information source or experiment; predict discriminating outcomes; collect evidence; revise; validate; publish a qualified claim or skill, or abstain. Track durable intentions, dependencies, time/expiry, stopping rules and evidence provenance through existing goal and event state. Decompose long-horizon goals into verified subgoals, monitor changed preconditions, resume from committed progress and handle conflicting commitments. Human intervention is part of the same workflow, not a fallback that bypasses the kernel. No new general-purpose agent runtime is required unless a separate ADR demonstrates need.

```mermaid
flowchart LR
    I[Language and sensory observations] --> H[Shared semantic / identity hypotheses]
    H --> B[Governed belief and evidence]
    B --> P[Plan or investigate]
    P --> A[Authorized observation or action]
    A --> I
    B --> L[Validated knowledge / skills]
    B --> R[Grounded realization]
```

### 3.5 Independent evaluation architecture (cross-cutting)

Establish release evaluation from the beginning of ADR 012 and continue through ADR 017. Freeze independently authored hidden tasks, version manifests and record commit, dependencies, hardware, seeds, adapter/scaffold versions, permitted seed knowledge, resource budget and actual external/LLM invocations. Separate zero-shot, adaptation, transfer and cumulative learning. Do not tune on disclosed held-out tasks or count training examples as independent validation. Test optional LLM/plugin paths separately; a Pure-HCIR result requires zero LLM inference calls, not merely a configuration flag.

| Track | Oracle / measurements |
| :--- | :--- |
| Execution and governance | Authoritative state, effect receipts, denied-action invariants, replay |
| Language | Normalized semantic graph/frame, grounding, polarity, exact goal/effect, ambiguity/abstention |
| Multimodal | Identity continuity, temporal/spatial alignment, evidence/outcome agreement |
| Planning and research | Actual environment state, long-horizon goal completion, safe exploration, discovery validation |
| Transfer and learning | Unseen structures/contexts, retention, negative transfer, sample efficiency |
| Systems | Matched resource budgets, latency/RSS, recovery, native parity |

Use structured semantic and goal-state oracles instead of substring-only acceptance. For free text, test semantic propositions, contradictions and uncertainty; human adjudication may complement structured oracles, but do not use an external LLM judge as the sole evidence of correctness. Include wrong answers containing expected keywords, adversarial negatives, ambiguous cases, impossible goals and cross-language equivalents. Publish task counts, per-category errors, resource use, uncertainty intervals, baseline, ablations and limitations. Report independent measurements rather than promise a particular solve rate or general intelligence.

## 4. Alternatives Considered

| Alternative | Disposition |
| :--- | :--- |
| Central LLM translator/planner | Rejected for the Pure-HCIR core; changes its architecture and independence claim. |
| Separate cognitive state per modality or language | Rejected: fragments identity and inference. |
| Expand fixed grammar/benchmark templates without evidence of transfer | Rejected as a primary strategy; profiles remain useful when validated. |
| Shared semantic/identity contracts, bounded research and independent tests | Selected. |

## 5. Consequences & Compatibility

Ambiguity preservation increases search cost; bound candidates, use calibrated pruning and expose unresolved mass rather than forced certainty. Existing semantic frames and adapters remain supported; add versioned composition only where required and verify round-trips. Older unaligned observations may be marked insufficient rather than retroactively assigning time or identity. Canvas clients may need protocol-version negotiation and full snapshot recovery. Stronger semantic tests may lower reported benchmark scores initially; that reflects stricter evidence rather than an automatic regression. Do not claim full multilingual or open-world competence based on small curated suites.

## 6. Rollout (`G0`–`G4`)

| Phase | Scope | Likely integration points |
| :--- | :--- | :--- |
| G0 | Baseline semantic/grounding coverage, independent test partitions, negative fixtures | `benchmarks/`, `hbllm/benchmarks/`, language and grounding tests |
| G1 | Ambiguity-preserving discourse, normalized compositional meaning and realization | `language/core/semantic_frame.py`, `reference.py`, `universal_engine.py`, grounding, language profiles |
| G2 | Scoped cross-modal identity/time, backpressure and projection resync | grounding contracts/tracking/bus, multimodal stream, `serving/studio/canvas.py` |
| G3 | Active perception and verified outcome/research loop | active multimodal learner, world/epistemic experiment, action gateway, executive |
| G4 | Fresh cross-language, cross-modal, long-horizon and transfer evaluation | independent manifests, adapters, ablations, release gate |

## 7. Verification & Acceptance Criteria

- Reject incompatible discourse fallback; test ambiguity, constrained references, negation, temporal/nested relations and dialogue repair. Equivalent meaning in English, Sinhala and Tamil yields equivalent normalized semantics, while meaning-changing variants do not.
- Evaluate unseen combinations of known primitives and acquired constructions; score structured meaning, grounding and goal/effect rather than keyword matches. Wrong-but-keyword-matching answers fail.
- Reassociate entities across camera motion, occlusion, asynchronous observations, contradictory labels and identity changes. Verify time/frame transformations and dependency groups; corrections invalidate affected derived claims.
- Simulate buffer wakeups and overflow, delayed canvas patches, stale revisions and reconnect; bounded waits honor deadlines and resynchronization reaches authoritative materialized state. Replay/scene generation cannot cause unauthorized live effects.
- Compare information-seeking against fixed/random policies under matched resources. Evaluate novel tasks with changed rules and impossible goals; test restart/resume and human approval boundaries.
- Freeze fresh hidden suites with independent oracles, compare relevant ablations and external baselines, and record actual LLM calls. No benchmark-specific core logic. Require no regression in hard safety/state invariants; statistical targets are set after baseline measurement.

## 8. Traceability & Open Questions

Primary: HB-027, HB-028, HB-032, HB-036. Related: HB-018–021, HB-022–026, HB-029, HB-035, HB-037. Gaps: AG-04, AG-10, AG-11, AG-14. Decide the smallest compositional extension needed after auditing existing semantic/grounding code, supported clock/coordinate contracts, protocol negotiation and independent holdout ownership. No blanket absence claim is made about identity tracking, language acquisition or autonomous research.

# ADR 014: Unified Belief, Evidence and Causal Semantics

- **Status:** Proposed (not accepted or implemented)
- **Date:** 2026-12-11
- **Deciders:** HBLLM maintainers (approval pending)
- **Supersedes / Extends:** Extends [ADR 004](0004-pure-hcir-cognitive-os.md), [ADR 006](0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 008](0008-large-scale-out-of-core-io-and-verified-cognition.md), [ADR 009](0009-epistemic-usage-normative-governance-and-principal-authority.md), [ADR 010](0010-human-in-the-loop-interventions-and-closed-loop-feedback.md).
- **Dependencies:** [ADR 012](0012-verified-state-and-execution-evidence.md); coordinate skill dependency invalidation with [ADR 013](0013-verified-executable-knowledge-lifecycle.md).
- **Audit baseline:** [`c36c7552`](https://github.com/HBLLM/hbllm-core/commit/c36c7552b47c844ab710bba6e11f8576ad6a0736) (`master`, 2026-12-07)

---

## 1. Context & Problem Statement

Existing `WorldBeliefNode`, dependency-group fusion, belief revision, stochastic planning, causal theory, epistemic experiments and fuzzy semantics provide substantial foundations. The architectural gap is a consistent persistent meaning for belief, evidence and causality across these components.

The inspected belief export omits the distribution and hypothesis ingestion can replace prior state/provenance (`hbllm/hcir/world/world_belief.py:39–94`, `hbllm/hcir/world/world_belief.py:122–139`). Fusion multiplies odds directly (`hbllm/hcir/grounding/epistemics/fusion.py:48–111`); the reasoning-level active inference operator estimates information gain from graph edge counts and confidence from utility (`hbllm/hcir/reasoning/operators/active_inference.py:124–205`). SNN temporal credit can promote repeated coincidence into causal rules (`hbllm/hcir/snn/eligibility.py:148–192`). Corpus index flushes ignore commit outcomes and inspected hydration is additive (`hbllm/hcir/memory/hierarchical_index.py:894–983`, `hbllm/hcir/world/causal/theory.py:128–164`). Integration reachability and existing revision/causal safeguards require further testing.

## 2. Decision Drivers

- Preserve distinctions already introduced by fuzzy and normative ADRs; uncertainty is not a universal score.
- Retain competing explanations under partial observation and reconstruct them after restart.
- Learn and revise causal knowledge from evidence without silently equating temporal correlation with cause.
- Propagate retractions and corrections through all authoritative dependent knowledge without unnecessary deletion.

## 3. Decision — Governed Evidence, Posterior and Causal Contracts

### 3.1 Canonical evidence and belief ownership

Extend existing `EvidenceRecord`, belief nodes, epistemic revision and world theory. Each admitted evidence item has an immutable scoped identity, source/observation reference, modality, event and ingestion time, calibration/model version, dependence group, polarity, provenance, allowed usage and validity interval. Deduplicate observations and derived evidence by defined identity; different models of the same raw observation are not automatically independent. Corrections/retractions reference earlier evidence rather than rewriting its history. Derived knowledge inherits the applicable access and usage restrictions (ADR 009). User feedback follows ADR 010 authority; reported feedback is not automatically executable fact.

A belief state identifies proposition/context, tenant/world, evidence and revision; represents exclusive hypotheses with normalized probabilities and explicit unknown/other mass when needed, and nonexclusive propositions with appropriate marginal/joint semantics. Persist sufficient statistics or explicit posterior, model version and supporting/refuting evidence so the same decision distribution is reconstructed. Do not persist only the MAP value. For latent history-dependent states use bounded particles/factored projections when appropriate; particle expansions are not individually authoritative cognitive facts. Validate finite probabilities, nonnegative likelihoods and consistent units. Handle zero-likelihood contradictions as explicit unresolved states rather than silent stale values. Stable hypothesis IDs and explicit revision rules prevent last-write-wins erasure of competing hypotheses.

| Quantity | Semantics |
| :--- | :--- |
| Fuzzy membership | Degree of category compatibility; not probability. |
| Epistemic reliability | Trust/calibration of evidence and model. |
| Hypothesis probability | Uncertainty about world state under stated model. |
| Utility | Goal-conditioned preference for an outcome. |
| Risk | Probability/severity or distribution of undesirable outcomes. |

No conversion between these quantities without an explicit model and provenance.

### 3.2 Numerically stable and calibrated inference

Aggregate correlated evidence conservatively within dependence groups; combine independent groups using stable log-likelihood ratios or log-sum-exp normalization. Validate priors, likelihood ratios, weights and nonfinite inputs; document behavior at zero support and extreme odds. A detector posterior is not automatically a likelihood ratio: when the training/calibration base rate is known, derive the LR using posterior odds divided by prior odds; otherwise label the score heuristic/uncalibrated and avoid overclaiming Bayesian evidence. Fit/calibrate by model version and context using disjoint data; default heuristic profiles remain labeled as such. Track calibration quality and confidence intervals rather than just increasing nominal confidence.

Expose one revision-bound belief/evidence query contract to planners, language, grounding, metacognition and learning. Active perception ranks observations by expected reduction in uncertainty or expected decision value minus cost, subject to safety and authority. For entropy-based information gain use `H(B) - E_o[H(B | o,a)]` only for a suitable belief and observation model. When unavailable, return an explicitly labeled heuristic; never equate edge counts or utility with calibrated confidence. ADR 015 consumes these estimates for resource selection.

### 3.3 Causal evidence hierarchy and transfer

Reuse `TransitionKnowledgeBase`, causal predicates, symbolic theory and epistemic experiment APIs. Distinguish observational association, temporally predictive relationship, intervention-supported effect and independently validated transferable mechanism. A rule records context, abstract roles, mechanism version, expected effect distribution, temporal lag, positive/negative evidence, rival explanations and applicable assumptions. Temporal SNN eligibility nominates candidates; it does not alone establish causal identification. Count each eligible action/observation event pair once under a specified episode/context and retain negative/no-action samples. Update causal confidence using declared evidence rules, not repeated promotions of the same observation.

Support governed safe experiments and counterfactual simulations through existing planner and ADR 012 effect boundaries. Prefer simulation or passive evidence when live intervention is unsafe or unauthorized; report identifiability limits. Generalize via typed roles and contextual invariants, verify on unseen mechanism instances, and narrow or retract rules on contradictory evidence. Preserve hierarchical causal mechanisms rather than hardcoding environment-specific transitions.

### 3.4 Truth maintenance and memory projections

Extend existing provenance, revision and contradiction links into a uniform justification contract. A derived conclusion records its supporting alternatives, assumptions, dependencies and validity intervals. Retraction, changed source span, revoked permission or skill/ontology supersession triggers bounded dependency reevaluation. If independent valid support remains, preserve the conclusion with revised provenance and confidence. For cycles, use a defined fixed-point/invalidity policy and a bounded queue; expose pending/stale states rather than claiming fresh truth. Safety constraints remain governed by normative authority, not ordinary belief retraction.

Keep tiered workspaces as ownership/lifetime boundaries and episodic, semantic, procedural, causal, prospective and meta views as logical projections. Corpus span/index builds use committed generations, acknowledge batches, and publish consistent index watermarks only after required HCIR commits. On rejection/crash, resume or discard incomplete generations; reconcile deletions and avoid stale materialized nodes. Hydration must replace/invalidate superseded state rather than only accumulating it. Bound cache and index memory, retain required evidence/provenance and coordinate retention/deletion policies with ADR 017.

## 4. Alternatives Considered

| Alternative | Disposition |
| :--- | :--- |
| Add an independent Bayesian brain | Rejected: duplicates existing belief infrastructure and state ownership. |
| Persist only MAP beliefs | Rejected: loses information required for ambiguity, transfer and replay. |
| Treat all observations as independent or all temporal association as causal | Rejected: overstates evidence. |
| Extend existing epistemic, causal and memory contracts | Selected. |

## 5. Consequences & Compatibility

Persistent posteriors and dependency links increase storage and revision cost; use bounded incremental updates, sparse support and sufficient statistics. Legacy point beliefs must be labeled incomplete/uncalibrated where distributions cannot be reconstructed; do not invent probability mass or evidence. Version likelihood/calibration models and migrate only with provenance. Index generations can be rebuilt while authoritative reads continue under declared staleness limits. Validate causal and epistemic claims before promoting them; preserve uncertainty for downstream abstention.

## 6. Rollout (`B0`–`B4`)

| Phase | Scope | Likely integration points |
| :--- | :--- | :--- |
| B0 | Evidence/ontology inventory, probability semantics, baseline calibration and regression cases | `types.py`, `nodes.py`, world and grounding contracts |
| B1 | Persistent posterior, scoped evidence identity and log-domain fusion | `world/world_belief.py`, `grounding/epistemics/`, `grounding/contracts/evidence.py` |
| B2 | Unified belief queries, model-based information gain and causal candidate qualification | `planning/belief_tree.py`, world/active inference, causal KB, SNN eligibility |
| B3 | Justification, retraction, index generation and hydration correctness | `memory/hierarchical_index.py`, workspace tiers, world theory, revision, feedback |
| B4 | Intervention, transfer and partial-observability evaluation | existing epistemic experiment engine, planners, independent suites |

## 7. Verification & Acceptance Criteria

- Normalize and round-trip exclusive/unknown beliefs; preserve competing hypotheses and complete provenance on repeat observation and restart. Handle zero support and invalid values explicitly.
- Duplicate observations, correlated model outputs, evidence order and extreme odds cannot create unjustified certainty or numeric failure. Test calibrated likelihood semantics against known synthetic distributions and independent calibration data.
- Test contradictions, corrections, permission revocation and document replacement; affected conclusions/plans/skills revalidate while independently supported beliefs remain. Inject index commit rejection and restart; no falsely published generation.
- Compare information-seeking policies against edge-count/random/fixed baselines under equal action and compute budgets; use independent occlusion/ambiguity tasks.
- Test common cause, reversed causality, delayed effect, no-action counterexamples and domain shift; duplicate action/evidence events cannot promote causal confidence. Report causal assumptions and prediction calibration.
- Measure Brier score, log loss, calibration, partial-observability success/transfer and cost with baseline and intervals. Measure process RSS including native allocations and disk growth across corpus sizes. No fixed performance claim before measurement.

## 8. Traceability & Open Questions

Primary: HB-018–021, HB-026, HB-029, HB-037. Related: HB-024, HB-025, HB-030, HB-032. Gaps: AG-05, AG-06, AG-09, AG-04. Resolve existing belief/claim schema overlap, dependence-group identity policy and causal evidence thresholds with maintainers. Inventory existing truth-maintenance and belief revision facilities before adding any new node/service. This ADR proposes uniform semantics, not a claim that these features are entirely absent.

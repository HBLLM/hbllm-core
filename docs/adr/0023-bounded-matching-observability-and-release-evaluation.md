# ADR 0023: Resource-Bounded Construction Matching, Sanitized Observability & Release Evaluation

- **Status:** Accepted (Work Package F — `LICC-030`, `LICC-032`, `Exit Gate F`)
- **Date:** 2026-12-17
- **Branch:** `fix/licc-language-intelligence`

## Context

Work Packages A–E established epistemic safety, compositional `MeaningIR`, versioned dialogue persistence, verified retrieval, multi-modal `ResponsePlan` generation, meaning-preserving `en`/`si`/`ta` translation, provenance-preserving reading, sense-first ontology revisions, and corpus ingestion bounds. Two architectural gaps remained in Work Package F:
1. **`LICC-030` (Unbounded Native/Python Matching & Surface Processing):** Construction template matching (`rust/concept_extract/src/constructions.rs` and Python fallback in `pragmatic_dialogue.py`) used un-memoized recursive backtracking over multi-word/optional slots (`O(N^k)` blowups on adversarial templates), lacked byte/token/slot/step/template budgets, lacked duplicate-slot rejection, rescanned graphs per turn without scoped revision indexing, and left discourse segmentation / edit distance unguarded on huge inputs.
2. **`LICC-032` & Exit Gate F (Claim-Level Observability & Independent Scale Evaluation):** Turns lacked an end-to-end sanitized trace separating parse status, grounding ambiguity, evidence proof, verifier result, committed side effects, native/fallback path, external LLM call count (`0` in Pure-HCIR mode), latency, and peak RSS; and the benchmark suite lacked a frozen 2,000-case multi-category independent evaluation runner (`hbllm bench language-eval`) with paired bootstrap confidence intervals, scaling p50/p95/p99 + RSS baselines, and dual-rater blinded rubric adjudication.

## Decision

1. **Bounded Memoized Matching & Parity (`MatchBudget`):**
   - Enforce explicit `MatchBudget` limits across Rust (`hbllm_concept_extract`) and Python (`pragmatic_dialogue.py`, `discourse.py`, `normalizer.py`): byte length, token count, template parts, slot count, duplicate slot rejection, template count, and DP step cap.
   - Replace exponential recursive backtracking with memoized failed-state chart alignment (`O(P * T^2)` within `max_steps`) so failed `(part_idx, token_idx)` suffixes never re-explore.
   - Native errors or explicit budget exceedances surface explicit structured truncation/error signals rather than triggering unbounded retries; construction collections cache by scoped `(graph_id, revision, language, tenant_id)`.
2. **End-to-End Sanitized Trace (`TurnTrace`):**
   - Attach `TurnTrace` + `ClaimEvalOutcome` on `LanguageTurnResult` and `DialogueService` recording stable trace IDs, redacted inputs, candidate counts, grounding ambiguity, evidence IDs, `ResponsePlan` / verifier status, native vs Python path, `external_llm_calls=0`, latency, `peak_rss_kb`, calibration confidence, and configurable retention/purge controls.
3. **Versioned 2,000-Case Evaluation, Scaling Profiler & Blinded Rubric Protocol (`hbllm bench language-eval`):**
   - Pin a deterministic, manifest-hashed 2,000-case independent suite across all 9 §6.1 evaluation categories (`en`/`si`/`ta`, keeping `de`/`fr` honestly marked `experimental`), paired bootstrap 95% confidence intervals vs baseline, small/medium/large graph scaling p50/p95/p99 + peak RSS measurements, and dual-rater blinded adjudication (`Cohen's kappa`) with explicit qualification of automated rubric vs external human rater panel status.

## Consequences

- **100% LLM-Free & Rust-First:** Bounded chart matching runs GIL-free in Rust (`hbllm_concept_extract`) with exact Python fallback parity.
- **Honest Release Qualification:** Experimental profiles (`de`/`fr`) and external human-panel status remain explicitly flagged until independently evaluated.

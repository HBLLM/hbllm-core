# ADR 0021: Typed `ResponsePlan`, Multi-Modal Generation, and Support-Calibrated Evidence Retrieval

- **Status:** Accepted (Work Package D — `LICC-024`, `LICC-025`)
- **Date:** 2026-12-17
- **Deciders:** HBLLM Architecture & Cognitive Language Initiative
- **Supersedes / Extends:** [ADR 0006](0006-fuzzy-symbolic-cognition-and-adaptive-semantics.md), [ADR 0008](0008-large-scale-out-of-core-io-and-verified-cognition.md), [ADR 0019](0019-meaning-ir-and-compositional-language-parsing.md), [ADR 0020](0020-versioned-dialogue-state-and-verified-lexical-learning.md)

---

## 1. Context & Motivation

Prior HBLLM language generation and span retrieval exhibited five structural deficits identified in the Language Intelligence & Cognitive Communication (LICC) audit (`LICC-024`, `LICC-025`):

1. **Relevance Conflated With Factual Support:** `DialogueService._answer_from_span_store` and `DiscourseComposer._retrieve_grounded_sentences` used ASCII-only keyword regexes (`[a-zA-Z0-9_-]{2,}`), dropped Sinhala and Tamil query terms, indexed lazily with silent truncation at `2,000` spans without reporting bounded coverage, ignored freshness and contradictory/duplicate spans, and stamped `confidence=0.80, is_known=True, support_count=max(1, hit_count)` merely because retrieval hits existed.
2. **Unicode Gap in `HybridSpanIndex`:** Both Python (`_TOKEN_RE`) and Rust (`TOKEN_RE` in `rust/semantic_search/src/hybrid_index.rs`) restricted lexical tokenization to ASCII `[A-Za-z0-9_]+`, preventing native hybrid indexing of Sinhala (`\u0D80-\u0DFF`) and Tamil (`\u0B80-\u0BFF`) spans.
3. **Lack of Typed Response Planning:** `EnglishRealizer` and `DiscourseComposer` mapped frames directly to ad-hoc string templates or concatenated `[Step k]` turns without a formal `ResponsePlan` contract separating **content planning** (claims, evidence IDs, discourse order, audience, uncertainty, length budget) from **surface realization** (referring-expression continuity, morphology, formatters) and **post-generation verification**.
4. **Single-Format & Shallow Long-Form Realization:** Multi-paragraph composition only supported short `expository`/`narrative` strings without structured output formats (`bullets`, `table`, `json`, `code_explanation`, `instructions`), faithful style rewrites/transformations, or explicit boundary separation between invented creative narrative and factual claims.
5. **No Independent Generation Verifier:** Nothing checked finalized multi-sentence output against approved claims, non-local contradictions across paragraphs, duplicate sections, JSON/table/bullet schema validity, or creative-vs-grounded attribution.

---

## 2. Decisions

### 2.1 Support-Calibrated Verified Evidence Retrieval (`LICC-025`)

All span-backed evidence lookup in `hbllm/hcir/` and `hbllm/runtime/dialogue_service.py` SHALL route through **`VerifiedEvidenceRetriever`** (`hbllm/hcir/language/core/evidence_retrieval.py`) backed by Unicode-capable `HybridSpanIndex`:

1. **Rust/Python Unicode Tokenization Parity:**
   - Replace ASCII `[A-Za-z0-9_]+` tokenization in `rust/semantic_search/src/hybrid_index.rs` and `hbllm/hcir/stores/hybrid_span_index.py` with Unicode-aware word tokenization recognizing letters (`\p{L}`), combining marks/vowel signs (`\p{M}`, essential for Sinhala & Tamil scripts), digits (`\p{N}`), and underscores (`_`), preserving snake_case/CamelCase symbol extraction.
2. **Bounded Index Coverage Disclosure (`CoverageReport`):**
   - Lazy indexing and paginated retrieval MUST never fail silently at an arbitrary `2,000`-span ceiling. `CoverageReport(total_tenant_spans, indexed_spans, complete, truncated_reason)` explicitly exposes partial index coverage whenever bounds are reached.
3. **Tenant, Project/ACL, Lifecycle & Freshness Governance:**
   - Retrieval strictly filters by `tenant_id`, optional `authorized_project_ids`, `project_id`, `collection_id`, `as_of_date`, excludes `ApprovalStatus.REJECTED` and superseded documents (unless historical `as_of_date` is specified), and applies source freshness decay from document timestamps.
4. **Deduplication & Query-Specific Entailment (`SupportPolarity`):**
   - Duplicate/near-duplicate sentences and repeated span hits collapse before ranking and support counting.
   - Each candidate span is verified against the query's target entity/subject, predicate/relation, quantities/units, and negation polarity (`SUPPORTS`, `CONTRADICTS`, `IRRELEVANT`, `INSUFFICIENT`).
   - Keyword-overlapping distractors about a different entity, stale/superseded values without active support, or conflicting claims across documents are explicitly flagged (`is_contradicted=True`, `calibrated_confidence` penalized, `is_known=False` on insufficient/contradicted evidence).
   - Verbatim quotes (`[Source: doc_id (span_id)]`) are cleanly separated from synthesized answers, and retrieval relevance (`Recall@k`, `MRR`) is never equated with factual support confidence (`calibrated_confidence`).

### 2.2 Typed `ResponsePlan`, Multi-Modal Realization & Verification (`LICC-024`)

Long-form, structured, transformed, creative, clarification, and receipt outputs SHALL flow through **`ResponsePlanner`** and **`ResponseVerifier`** (`hbllm/hcir/language/core/response_planner.py`):

```text
  Approved Claims + VerifiedEvidenceBundle + GenerationRequest
        │
        ▼  ContentPlanner
  ResponsePlan (mode, format, audience, word budgets, sections, claims, uncertainty)
        │
        ▼  SurfaceRealizer (ReferringExpression + DiscourseConnectives + FormatRealizer)
  Multiple Constrained Candidates (seed, deterministic ranker)
        │
        ▼  ResponseVerifier (independent claim, contradiction, duplicate, format, creative gate)
  RealizationOutput (verified text, plan, ResponseVerificationReport, telemetry)
```

1. **Typed `ResponsePlan` Contract:**
   - `mode: OutputMode` (`grounded_answer`, `explanation`, `transformation`, `document_draft`, `creative`, `clarification`, `tool_receipt`)
   - `output_format: OutputFormat` (`prose`, `bullets`, `table`, `json`, `code_explanation`, `instructions`)
   - `required_claims: tuple[AtomicClaim, ...]`, `evidence_ids`, `proof_ids`, `sections: tuple[ResponseSection, ...]` with `DiscourseRelation`
   - `audience: TargetAudience`, `style`, `target_word_count`, `min_words`, `max_words`
   - `uncertainty_notes`, `assumptions`, `unsupported_portions`
   - `creative_mode`, `deterministic`, `seed`, `planner_version`
2. **Referring Expression & Coherent Long-Form Scaling:**
   - Multi-paragraph outputs (`100` / `500` / `1,000` words) expand via planned sections, causal/evidence elaboration, structured comparisons, and contextual transitions with anaphoric/definite referring-expression variation (`it`, `they`, `the mechanism`) rather than repetitive subject echoing or verbatim sentence loops.
3. **Structured Formats & Faithful Transformation:**
   - Supports `prose`, `bullets`, `table`, `json` (strict schema validated by `json.loads`), `code_explanation` (preserving protected backtick identifiers verbatim), `instructions` (ordered steps), and `transformation` (style/audience rewrite preserving all atomic claims without hallucination).
4. **Strict Creative vs. Factual Separation:**
   - In `creative` mode, invented narrative segments are explicitly fenced/labeled (`[Creative / Invented Narrative]`) and kept strictly separate from grounded claims (`[Grounded in: ...]` / `[Source: ...]`).
5. **Deterministic Ranker & Independent `ResponseVerifier`:**
   - Generates multiple candidate realizations constrained solely to `ResponsePlan.required_claims`, ranks deterministically using recorded `seed`, and passes final output through `ResponseVerifier` to detect and repair/reject unsupported factual assertions, non-local contradictions across paragraphs, duplicate sections, schema/format errors, or unmarked creative claims.

---

## 3. Architectural Compliance

- **Zero External LLM Dependency:** 100% deterministic neuro-symbolic Rust + Python (`hbllm/hcir/` remains LLM-free).
- **Additive Governance:** Compatible with ADR 0009 normative provenance and ADR 0019 `MeaningIR` spans.
- **No Ad-Hoc Engine State:** `ResponsePlan` and `VerifiedEvidenceBundle` are pure immutable/Pydantic data contracts passed explicitly or returned on `LanguageTurnResult` / `DiscourseComposer` results.

---

## 4. Consequences

- **Positive:** Multilingual (`en`/`si`/`ta`) retrieval parity across Rust & Python; elimination of false `0.80` confidence stamps on distractors/contradictions; deterministic long-form/JSON/table/bullet/code/instruction/creative outputs with independent verification.
- **Trade-offs / Scope:** Requires rebuilding the `hbllm_semantic_search` Rust PyO3 extension (`maturin develop --release`) for native Unicode hybrid indexing, and adds explicit `[Source: doc (span)]` + uncertainty/verification metadata in rich composition responses while preserving legacy `[Grounded in: ...]` tags for existing contracts.

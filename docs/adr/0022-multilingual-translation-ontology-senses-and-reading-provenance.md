# ADR 0022: MeaningIR-Backed Translation, Sense-First Ontology, Provenance-Preserving Reading & Bounded Corpus Ingestion

- **Status:** Accepted (Work Package E — `LICC-015`, `LICC-016`, `LICC-017`, `LICC-026`, `LICC-027`, `LICC-031`)
- **Date:** 2026-12-17
- **Deciders:** HBLLM Architecture & Cognitive Language Initiative
- **Supersedes / Extends:** [ADR 0009](0009-epistemic-usage-normative-governance-and-principal-authority.md), [ADR 0019](0019-meaning-ir-and-compositional-language-parsing.md), [ADR 0020](0020-versioned-dialogue-state-and-verified-lexical-learning.md), [ADR 0021](0021-response-plan-generation-and-verified-retrieval.md)

---

## 1. Context & Motivation

Work Package E closes six architectural gaps in multilingual representation, translation, reading comprehension, ontology identity, and corpus ingest safety (`LICC-015`–`LICC-017`, `LICC-026`, `LICC-027`, `LICC-031`):

1. **Semantic Drift & Silent Fabrication in Translation (`LICC-016`):** `UniversalLanguageRealizer.realize_frame()` defaulted unknown predicates and non-spatial clauses to `"The {theme} is on the {location}."`, silently dropping negation, commands, non-spatial predicates, quantities, and names, while `MultilingualLanguageRuntime.translate()` returned `""` on errors without diagnostics.
2. **Multilingual Coverage Overclaiming & Coercion (`LICC-015`, `LICC-017`):** Script detection lacked mixed-script/Latin-ambiguity scoring, runtime errors were hardcoded in English regardless of target language, unknown POS could coerce blindly to nouns, and multi-sense candidate lookup stopped on first local match.
3. **Reading Curriculum Provenance & Structural Losses (`LICC-026`):** Deduplicating strictly on `(subject, relation, obj)` collapsed independent observations, temporal scopes, modifiers, table structures, and quoted attributions, truncated stored sentence evidence, and hardcoded `language="en"` on taxonomic graph writes.
4. **Lemma-Conflated Ontology Identity (`LICC-027`):** `LexicalOntologyStore` keyed entries strictly by `(language, lemma, pos)`, merged thematic roles across senses, only increased alignment confidence monotonically (`MAX(confidence, ...)`), and lacked explicit sense IDs, cycle checks on hypernyms, and confidence-reducing revision.
5. **Unbounded Corpus Ingestion (`LICC-031`):** Streaming ingestors read ZIP/XML entries via unbounded `zf.read()`, lacked JSON line-length/nesting caps, swallowed decoding errors (`errors="ignore"`), and lacked explicit ZipSlip/XXE/expansion-ratio guards and rejection tallies.

---

## 2. Decisions

### 2.1 Strictly Read-Only MeaningIR Translation (`LICC-016`)
- **`MeaningTranslator` (`hbllm/hcir/language/core/translation.py`):**
  - Translates via parsed `MeaningIR` / `SemanticFrame` + `TokenizationResult` protected literals (`URL`, `path`, `code`, `identifier`, `quantity`, proper names) combined with bilingual `LexicalOntologyStore` sense alignment and `LanguageProfile` typology (`word_order`, `adposition_type`, `wh_movement`, `yes_no_strategy`).
  - Returns **`TranslationResult`** (`translated_text`, `status: TranslationStatus`, `meaning_ir_digest`, `preserved_illocution`, `preserved_polarity`, `warnings`, `unsupported_spans`, `alternatives`, `side_effects=0`).
  - Preserves polarity (negation), illocution (`ASSERTION`, `QUERY`, `COMMAND`), verification vs WH vs definitional/causal/property/spatial predicates, and numerical quantities/names. Unsupported inputs/pairs return explicit `UNSUPPORTED`/`PARTIAL` diagnostics rather than fabricating a default spatial sentence, and perform **zero** graph writes.

### 2.2 Honest Script Detection, Localized Errors & Multi-Candidate Morphology (`LICC-015`, `LICC-017`)
- **Language Detection & Localized Outcomes:** `detect_language_with_confidence(text, explicit_override=None)` reports script ratios across Latin, Sinhala (`\u0D80-\u0DFF`), and Tamil (`\u0B80-\u0BFF`), flags code-switching and Latin language ambiguity (`de`/`fr`/`en`), honors explicit overrides, and localizes runtime/error/clarification strings via `profiles/*.json`.
- **Capability Matrix & Multi-Candidate Lookup:** Unknown tokens preserve `UNKNOWN` POS until grounded; `resolve_multilingual_lexicon_lookup` returns ranked sense candidates combining trusted seeds and `LexicalOntologyStore` without silently overwriting distinct senses.

### 2.3 Sense-First Ontology Schema & Non-Destructive Revisions (`LICC-027`)
- **`lexical_senses` Table:** `LexicalOntologyStore` adds additive schema tables (`lexical_senses` keyed by `sense_id` independent of surface `(language, lemma, pos)`) preserving `synset_id`, per-sense `thematic_frames_json`, `confidence`, `status` (`active`/`deprecated`), `revision`, and `provenance`.
- **Bidirectional Revision & DAG Validation:** Supports explicit confidence decreases and deprecation (`revise_sense` / `revise_concept_alignment`) rather than irreversible `MAX` latching, and rejects cyclic hypernym insertions (`parent == child` or existing ancestor cycles).

### 2.4 Provenance-Preserving Reading & Bounded Corpus Ingestion (`LICC-026`, `LICC-031`)
- **Full Span Observations, Tables, Attribution & Temporal Scope:** `ExtractedProposition` records `language`, `temporal_scope`, `attribution`, `modality`, and `observations: tuple[ObservationProvenance, ...]` preserving full sentence text and span offsets across multiple occurrences; Markdown table cells and attributed quotes extract cleanly without promoting speculative quotes as verified direct facts; commits tag nodes with actual `prop.language`.
- **Bounded Readers & Integrity Reports (`IngestionReport`):** All streaming corpus ingestors (`kaikki`, `verbnet`, `propbank`, `conceptnet`, bilingual dicts, directory scans) enforce `max_line_bytes`, `max_json_depth`, ZIP entry count / per-entry / total expanded byte & expansion-ratio caps, ZipSlip path checks, XML `<!DOCTYPE`/`<!ENTITY` rejection, and `errors="replace"` Unicode error counting with explicit `rejected_records` & `unicode_errors` tallies.

---

## 3. Compliance & Consequences
- **100% LLM-Free & Deterministic:** Zero external LLM calls inside `hbllm/hcir/**`.
- **Backwards Compatibility:** `MultilingualLanguageRuntime.translate(text, src, tgt) -> str` remains intact, delegating to `translate_rich(...) -> TranslationResult`.
- **Scope Boundary:** Sinhala and Tamil profiles expand verified statement/query/command/negation/translation coverage; German/French profiles remain marked `experimental` outside localized errors/polarity checks until independently evaluated in Work Package F.

# ADR 0019 — Versioned Compositional `MeaningIR`, Span-Aware Parsing & Ranked Coreference

- **Status:** Accepted (Work Package B Implementation)
- **Date:** 2026-12-16
- **Related Findings:** `LICC-011`, `LICC-012`, `LICC-013`, `LICC-014`, `LICC-015`, `LICC-016`, `LICC-017`
- **Dependencies:** ADR 0004 (Pure-HCIR Core), ADR 0005 (Homoiconic Symbolic VM), ADR 0009 (Normative Governance & Authority)

---

## 1. Context & Problem Statement

Work Package A established epistemic integrity, `TurnContext` principal/tenant/session isolation, pure turn-wide preflight, atomic split-tier commits, and an independent claim/state-delta benchmark verifier. However, the legacy syntactic interface (`SemanticFrame`) imposes hard structural bottlenecks identified in `LICC-011` through `LICC-017`:

1. **Flat Single-Frame Bottleneck (`LICC-011`):** A single `SemanticFrame` has one predicate, at most one `EntityReference` per `ThematicRole`, one boolean `polarity`, and a flat `query_target`. Nested propositions, coordinated phrases, quantifiers with exceptions (*"Every red block except the cracked one is on the shelf"*), conditionals (*"If the desk is empty, move the compass, otherwise leave it"*), comparisons (*"Compare the two plans without changing either"*), and reported/quoted attributions cannot be represented losslessly.
2. **Silent Prefix Truncation (`LICC-012`):** Syntax rules can return a `SentenceNode` without verifying remaining non-punctuation tokens, silently dropping trailing conditionals (`unless`), subordinate clauses, or constraints while reporting `COMPLETE`.
3. **Single-Guess Grounding & Coreference (`LICC-013`):** Reference resolution picks the first compatible mention and fuzzy lookup conflates equal-distance targets without ranked candidate sets, ambiguity margins, or clarification gates.
4. **Coarse Cache Keys & Lexical/Multilingual Gaps (`LICC-014`, `LICC-015`, `LICC-017`):** Dynamic vocabulary caches keyed only on `(node_count, persistent_node_count)` miss same-count edits/renames; all `SkillNode`/trigger names can be promoted as command verbs; profiles lack strict capability/placeholder validation and per-language advertised capability matrices; normalization lacks lossless NFC span preservation and protected literal spans.

---

## 2. Architectural Decision

### 2.1 Versioned Immutable `MeaningIR` (`meaning_ir/v1`)

Define an immutable, deterministic, hashable `MeaningIR` AST in `hbllm/hcir/language/core/meaning_ir.py` (`schema_version = "meaning_ir/v1"`):

- **Core Typed Nodes (frozen dataclasses):**
  - `SourceSpan(start, end, text)` and `UnconsumedSpan(start, end, text, reason)`
  - `QuantitySpec(value, comparator, unit)` and `QuantifierScope(kind, variable, restriction, exception)` (`all`, `some`, `none`, `no`, `numeric`, `generic`, `definite`, `indefinite`)
  - `EntitySpec(ref_id, concept_name, ontology_id, properties, quantifier, plurality, specifier, is_generic, span)`
  - `ComparisonSpec(dimension, relation, left_ref, right_ref, constraints)`
  - `PropositionIR(prop_id, predicate, ontology_id, roles, polarity, tense, aspect, modality, scope_id, modifiers, constraints, span)`
  - `ConditionalClause(kind, condition, consequent, alternative, span)` (`if`, `unless`, `because`, `although`)
  - `QuotationAttribution(speaker_ref, reporting_verb, embedded_meaning, source_reliability, span)` (`is_executable = False`)
  - `CompoundClause(operator, operands, span)` (`AND`, `OR`, `BUT`, `SEQ`)
  - `QuestionSpec(question_kind, target_variables, query_target, subject_expr, span)` (`wh`, `yes_no`, `choice`, `compare`)
  - `InstructionConstraint(constraint_type, target_refs, description)` (e.g. `read_only`, `without_mutation`, `safety_guard`)
  - `InstructionPlanIR(action_predicate, target_specs, constraints, modality, is_negated, is_hypothetical, is_reported)`
- **Structural Invariants:**
  1. **Meaning != Truth & Meaning != Permission:** `MeaningIR` never triggers graph mutation, skill execution, or epistemic commitment.
  2. **Deterministic Canonical Serialization & Alpha Equivalence:** `to_canonical_dict()` / `to_canonical_json()` / `canonical_digest()` (BLAKE2b-256) and `alpha_equivalent(other)` ignoring bound variable naming differences (`?x0` vs `?y0`).
  3. **Lossless `SemanticFrame` Adapter:** `meaning_ir.to_semantic_frame()` succeeds **only** for flat single-clause structures representable without losing quantifiers, exceptions, conditionals, comparisons, constraints, reported speech, or compound clauses; otherwise it returns `None` (`is_lossy_for_semantic_frame == True`) so execution paths never authorize truncated semantics.

### 2.2 Span-Aware `ParseResult` & Bounded Ambiguity (`LICC-012`)

Extend `LanguageParser` compatibility with `parse_meaning(text: str) -> ParseResult`:

- `ParseStatus`: `COMPLETE`, `PARTIAL`, `AMBIGUOUS`, `UNSUPPORTED`, `INVALID`.
- `ParseResult` records `status`, `primary_meaning`, `alternatives: tuple[ParseCandidate, ...]`, `consumed_spans`, `unconsumed_spans`, `token_coverage`, `missing_constraints`, `diagnostics`, `confidence`, `derivation`, and `tokenization`.
- **No Silent Prefix Acceptance:** Any candidate parse leaving non-punctuation tokens unconsumed MUST either parse them compositionally or emit `ParseStatus.PARTIAL` / `UNSUPPORTED` with explicit `unconsumed_spans`. Execution and persistent assertion commits refuse `PARTIAL`, `AMBIGUOUS`, `UNSUPPORTED`, and `INVALID` parses.

### 2.3 Lossless NFC `TokenizationResult` (`LICC-015`)

Introduce `hbllm/hcir/language/core/tokenization.py`:

- Grapheme-cluster and combining-mark preserving tokenization (`unicodedata` NFC + offset mapping back to exact original character spans).
- Protected literal classification (URLs, file paths, identifiers, backticked code spans, numeric quantities with units) exempt from morphological/typo rewriting.
- Multi-candidate lemma/POS/sense lists (`LexicalCandidate(lemma, pos, sense_id, confidence, provenance)`) preserving ambiguity rather than collapsing early to `NOUN`.
- Explicit typo provenance (`repaired_from`) with strict prohibition against silently rewriting safety-critical command targets or proper nouns.

### 2.4 Ranked Coreference & Grounding Clarification (`LICC-013`)

Upgrade `ReferenceResolver` and `GroundingResolver` to produce `InterpretationSet` / ranked `GroundingCandidate` lists:

- Features: entity type compatibility, definiteness (`the`/`a`/`it`/`this`), plurality, semantic animacy/gender compatibility, grammatical role salience, recency, and attachment proximity.
- If top-2 candidates differ below `AMBIGUITY_MARGIN` on definite/anaphoric/command references (or equal-distance fuzzy candidates conflict in type), return `AMBIGUOUS_REFERENCE` with ranked candidate explanations instead of silently picking the first candidate.

### 2.5 Revision-Keyed Cache Lifecycle & Capability Matrix (`LICC-014`, `LICC-017`)

- `CognitiveGraph`, `TieredWorkspace`, `LexicalOntologyStore`, and `LanguageProfile` expose monotonic revision tokens incremented on every upsert, modify, removal, or reload — catching equal-count renames and replacements.
- `_sync_dynamic_vocabulary` keys caches by `(tenant_id, language, profile_version, working_revision, persistent_revision, ontology_revision)` and restricts dynamic command verb promotion strictly to verified active `CapabilitySchema` / `ConstructionNode(intent_type="command")` records.
- `LanguageProfile` enforces strict schema validation (version, enumerated typology, template placeholder verification) and exposes `LANGUAGE_CAPABILITY_MATRIX` distinguishing tested capabilities per language (`en`, `si`, `ta`, `de`, `fr`) rather than claiming universal parity.

---

## 3. Consequences

- Legacy callers using `parser.parse(text) -> SemanticFrame` continue to operate seamlessly on supported flat utterances while refusing silent loss on complex sentences when routed through `MultilingualLanguageRuntime` / `DialogueService`.
- Complex compositional constructs route through `MeaningIR` into typed `HCIRGateway` lowering and `DialogueService` preflight gating.
- Pure-HCIR core remains 100% LLM-free, tenant/principal isolated, and under single `TransactionManager` authority.

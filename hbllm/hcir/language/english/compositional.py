"""Compositional English MeaningIR Analyzer & Span Coverage Auditor (ADR 0019 / B1-B2).

Handles nested and multi-clause English structures without silent prefix truncation:
1. Conditionals & alternatives ("If P, [then] Q [, otherwise R]", "P unless Q", "P because/although Q")
2. Reported / indirect speech ("Alice told Bob that ...", "She asked if ...") — non-executing
3. Quantifier scope & exceptions ("Every red block except the cracked one is on the shelf",
   "Not all ...", "No ... is ...")
4. Comparisons & non-mutating constraints ("Compare X and Y without changing either",
   "<Action> <Target> without <SideEffect>")
5. Coordinated clauses ("P and Q", "P but Q", "P or Q")
6. Attachment-ambiguous relative / prepositional clauses ("The key beside the lamp that is on the desk")
   -> bounded ParseCandidate alternatives with ParseStatus.AMBIGUOUS
7. Unconsumed trailing token audit -> ParseStatus.PARTIAL (never silently accepts truncated prefix!)
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from hbllm.hcir.language.core.meaning_ir import (
    ComparisonRelation,
    ComparisonSpec,
    CompoundClause,
    ConditionalClause,
    ConditionalKind,
    EntitySpec,
    IllocutionaryAct,
    InstructionConstraint,
    InstructionPlanIR,
    LogicalOperator,
    MeaningIR,
    MeaningNode,
    ParseCandidate,
    ParseResult,
    ParseStatus,
    PropositionIR,
    QuantifierKind,
    QuantifierScope,
    QuantitySpec,
    QuestionSpec,
    QuotationAttribution,
)
from hbllm.hcir.language.core.semantic_frame import SemanticFrame
from hbllm.hcir.language.core.tokenization import (
    SourceSpan,
    TokenizationResult,
    UnconsumedSpan,
    tokenize_lossless,
)

_MAX_RECURSION_DEPTH = 4
_MAX_CLAUSE_CHARS = 2048

_NEGATED_QUANT_RE = re.compile(r"^\s*not\s+all\s+(.+)$", re.IGNORECASE)
_UNIVERSAL_EXCEPT_RE = re.compile(
    r"^\s*(every|all|each)\s+(.+?)\s+except\s+(.+?)\s+(is|are|was|were)\s+(not\s+)?(.+?)[.!?]*$",
    re.IGNORECASE,
)
_IF_ELSE_RE = re.compile(
    r"^\s*if\s+(.+?)\s*(?:,\s*(?:then\s+)?|\bthen\s+)(.+?)(?:\s*,?\s*(?:otherwise|else)\s+(.+?))?[.!?]*$",
    re.IGNORECASE,
)
_BINARY_CONNECTIVE_RE = re.compile(
    r"^\s*(.+?)\s+\b(unless|because|although|but)\b\s+(.+?)[.!?]*$",
    re.IGNORECASE,
)
_REPORTED_RE = re.compile(
    r"^\s*([A-Z]?[a-zA-Z0-9_-]+)\s+(told|asked|said|reported|wondered|wrote|mentioned)\s+"
    r"(?:([A-Z]?[a-zA-Z0-9_-]+)\s+)?(that|if|whether)\s+(.+?)[.!?]*$",
    re.IGNORECASE,
)
_DIRECT_QUOTE_RE = re.compile(
    r"^\s*([A-Z]?[a-zA-Z0-9_-]+)\s+(told|asked|said|reported|wondered|wrote|mentioned)\s+"
    r'(?:([A-Z]?[a-zA-Z0-9_-]+)\s+)?["\u201c](.+?)["\u201d][.!?]*$',
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(
    r"^\s*(?:please\s+)?compare\s+(.+?)\s+(?:and|with|to)\s+(.+?)(?:\s+(without\s+.+?))?[.!?]*$",
    re.IGNORECASE,
)
_REPORTED_YN_RE = re.compile(
    r"^\s*(?:did|does)\s+([A-Z]?[a-zA-Z0-9_-]+)\s+(say|tell|ask|report|mention|write)\s+"
    r"(?:(?:to\s+)?([A-Z]?[a-zA-Z0-9_-]+)\s+)?(that|if|whether)\s+(.+?)\s*\?*$",
    re.IGNORECASE,
)
_DIM_ADJ_MAP: dict[str, str] = {
    "long": "length",
    "wide": "width",
    "tall": "height",
    "high": "height",
    "heavy": "mass",
    "dense": "density",
    "hot": "temperature",
    "warm": "temperature",
    "cold": "temperature",
    "cool": "temperature",
    "fast": "speed",
    "old": "age",
}
_MEASUREMENT_OF_RE = re.compile(
    r"^\s*(?:the\s+)?(length|width|height|mass|weight|density|temperature|speed|velocity|volume|pressure|voltage|duration|age|size)\s+of\s+(.+?)\s+(?:is|was)\s+(-?\d+(?:\.\d+)?)\s*([a-zA-Z°/%^][a-zA-Z°/%^0-9-]*)[.!?]*$",
    re.IGNORECASE,
)
_MEASUREMENT_SUBJ_DIM_RE = re.compile(
    r"^\s*(.+?)\s+(?:has\s+)?(length|width|height|mass|weight|density|temperature|speed|velocity|volume|pressure|voltage|duration|age|size)(?:\s+of|\s+is|\s+was)?\s+(-?\d+(?:\.\d+)?)\s*([a-zA-Z°/%^][a-zA-Z°/%^0-9-]*)[.!?]*$",
    re.IGNORECASE,
)
_MEASUREMENT_ADJ_RE = re.compile(
    r"^\s*(.+?)\s+(?:is|are|was|were)\s+(-?\d+(?:\.\d+)?)\s*([a-zA-Z°/%^][a-zA-Z°/%^0-9-]*)\s+(long|wide|tall|high|heavy|hot|cold|warm|cool|dense|fast|old)[.!?]*$",
    re.IGNORECASE,
)
_COMPARE_YN_RE = re.compile(
    r"^\s*(?:is|are|was|were)\s+(.+?)\s+(?:(slightly|somewhat|very|much|far|marginally)\s+)?"
    r"(smaller|larger|bigger|taller|shorter|wider|narrower|longer|heavier|lighter|faster|"
    r"slower|hotter|colder|warmer|cooler|brighter|darker|older|newer|stronger|weaker|"
    r"greater|less|closer|nearer|farther|further)\s+than\s+(.+?)[.!?]*$",
    re.IGNORECASE,
)
_LESS_COMPARATIVES: frozenset[str] = frozenset(
    {
        "smaller",
        "shorter",
        "narrower",
        "lighter",
        "slower",
        "colder",
        "cooler",
        "darker",
        "newer",
        "weaker",
        "less",
        "closer",
        "nearer",
    }
)
_WITHOUT_CONSTRAINT_RE = re.compile(
    r"^\s*(.+?)\s+(without\s+.+?)[.!?]*$",
    re.IGNORECASE,
)
_REL_ATTACHMENT_RE = re.compile(
    r"^\s*((?:the|a|an)\s+[a-zA-Z0-9_-]+)\s+(beside|near|on|in|under|above)\s+"
    r"((?:the|a|an)\s+[a-zA-Z0-9_-]+)\s+(that|which)\s+(is|are|was|were)\s+(.+?)[.!?]*$",
    re.IGNORECASE,
)
_COORDINATED_CLAUSE_RE = re.compile(
    r"^\s*(.+?)\s+\b(and|or)\b\s+(.+?)[.!?]*$",
    re.IGNORECASE,
)

_NUMBER_WORDS: dict[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
}


def _mid(text: str, salt: str = "") -> str:
    h = hashlib.blake2b(f"en:{salt}:{text}".encode(), digest_size=8).hexdigest()
    return f"mir_{h}"


def _extract_np_spec(phrase: str, ref_id: str, *, span: SourceSpan | None = None) -> EntitySpec:
    clean = phrase.strip().rstrip(".!?")
    words = [w for w in re.split(r"\s+", clean) if w]
    if not words:
        return EntitySpec(ref_id=ref_id, concept_name="", raw_text=phrase, span=span)

    low_words = [w.lower() for w in words]
    spec = "definite"
    q_scope: QuantifierScope | None = None
    is_generic = False
    idx = 0

    first = low_words[0]
    if first in ("every", "all", "each"):
        q_scope = QuantifierScope(kind=QuantifierKind.UNIVERSAL, variable=ref_id)
        spec = "universal"
        is_generic = True
        idx = 1
    elif first in ("some",):
        q_scope = QuantifierScope(kind=QuantifierKind.EXISTENTIAL, variable=ref_id)
        spec = "indefinite"
        idx = 1
    elif first in ("no", "none"):
        q_scope = QuantifierScope(kind=QuantifierKind.NEGATIVE, variable=ref_id)
        spec = "negative"
        is_generic = True
        idx = 1
    elif first in ("a", "an"):
        spec = "indefinite"
        idx = 1
    elif first == "the":
        spec = "definite"
        idx = 1
    elif first in ("this", "that", "these", "those", "either", "both"):
        spec = "demonstrative"
        idx = 1
    elif first in _NUMBER_WORDS or re.match(r"^\d+(?:\.\d+)?$", first):
        val = _NUMBER_WORDS.get(first)
        if val is None:
            val = float(first)
        q_scope = QuantifierScope(
            kind=QuantifierKind.NUMERIC,
            variable=ref_id,
            quantity=QuantitySpec(value=val),
        )
        spec = "numeric"
        idx = 1

    rem = words[idx:] or words
    head = rem[-1].lower()
    plural = (
        "plural"
        if (head.endswith("s") and len(head) > 2 and not head.endswith("ss"))
        or first in ("all", "two", "three", "both")
        else "singular"
    )
    props: list[tuple[str, str]] = []
    for mod in rem[:-1]:
        m_low = mod.lower()
        if m_low in ("red", "blue", "green", "yellow", "black", "white", "orange", "purple"):
            props.append(("color", m_low))
        else:
            props.append(("modifier", m_low))

    return EntitySpec(
        ref_id=ref_id,
        concept_name=" ".join(w.lower() for w in rem),
        properties=tuple(props),
        quantifier=q_scope,
        plurality=plural,
        specifier=spec,
        is_generic=is_generic,
        raw_text=clean,
        span=span,
    )


def _extract_constraint(clause: str) -> InstructionConstraint:
    low = clause.strip().lower()
    neg_mut = any(
        w in low
        for w in (
            "without changing",
            "without modifying",
            "without altering",
            "without mutating",
            "read-only",
        )
    )
    return InstructionConstraint(
        constraint_type="without_mutation" if neg_mut else "manner",
        description=clause.strip(),
        negated_side_effect=neg_mut,
    )


def _node_polarity(node: MeaningNode) -> bool:
    if isinstance(node, PropositionIR):
        return node.polarity
    if isinstance(node, InstructionPlanIR):
        return not node.is_negated
    return True


def _node_tense(node: MeaningNode) -> str:
    if isinstance(node, PropositionIR):
        return node.tense
    if isinstance(node, QuotationAttribution):
        return node.tense
    return "present"


def _lift_quantified_entity(node: PropositionIR, raw_text: str) -> PropositionIR:
    """Apply leading universal/negative/not-all/numeric quantifier metadata onto subject entity."""
    m_not_all = _NEGATED_QUANT_RE.match(raw_text)
    new_roles: list[tuple[str, EntitySpec]] = []
    pol = node.polarity
    for rname, ent in node.roles:
        if rname in ("theme", "agent", "patient"):
            src = ent.raw_text or ent.concept_name or ""
            updated = _extract_np_spec(src, ent.ref_id, span=ent.span)
            if m_not_all and updated.quantifier is not None:
                updated = EntitySpec(
                    ref_id=updated.ref_id,
                    concept_name=updated.concept_name,
                    ontology_id=updated.ontology_id,
                    properties=updated.properties,
                    quantifier=QuantifierScope(
                        kind=updated.quantifier.kind,
                        variable=updated.quantifier.variable,
                        quantity=updated.quantifier.quantity,
                        exception_concept=updated.quantifier.exception_concept,
                        exception_properties=updated.quantifier.exception_properties,
                        is_negated_scope=True,
                    ),
                    plurality=updated.plurality,
                    specifier=updated.specifier,
                    is_generic=updated.is_generic,
                    raw_text=updated.raw_text,
                    span=updated.span,
                )
            elif (
                updated.quantifier is not None
                and updated.quantifier.kind == QuantifierKind.NEGATIVE
            ):
                pol = False
            new_roles.append((rname, updated))
        else:
            new_roles.append((rname, ent))
    return PropositionIR(
        prop_id=node.prop_id,
        predicate=node.predicate,
        ontology_id=node.ontology_id,
        roles=tuple(new_roles),
        polarity=pol,
        tense=node.tense,
        aspect=node.aspect,
        modality=node.modality,
        scope_id=node.scope_id,
        modifiers=node.modifiers,
        constraints=node.constraints,
        span=node.span,
    )


def analyze_english_meaning(
    parser: Any,
    text: str,
    *,
    depth: int = 0,
) -> ParseResult:
    """Parse raw English *text* into span-audited compositional MeaningIR & ParseResult."""
    cleaned_raw = (text or "").strip()
    tok_result: TokenizationResult = tokenize_lossless(
        cleaned_raw, language="en", lexicon=getattr(parser, "_lexicon", None)
    )
    meaningful = tok_result.meaningful_tokens

    if not cleaned_raw or not meaningful or len(cleaned_raw) > _MAX_CLAUSE_CHARS:
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.INVALID,
            diagnostics=("empty_or_over_budget_input",),
            token_coverage=0.0,
            tokenization=tok_result,
        )

    if depth >= _MAX_RECURSION_DEPTH:
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.UNSUPPORTED,
            diagnostics=("max_compositional_depth_exceeded",),
            token_coverage=0.0,
            tokenization=tok_result,
        )

    full_span = SourceSpan(0, len(cleaned_raw), cleaned_raw)

    # 1. Prepositional / Relative Attachment Ambiguity ("The key beside the lamp that is on the desk")
    m_amb = _REL_ATTACHMENT_RE.match(cleaned_raw)
    if m_amb:
        head_str, prep_str, nested_str, _rel_w, cop_w, tail_str = m_amb.groups()
        tense = "past" if cop_w.lower() in ("was", "were") else "present"
        e_head = _extract_np_spec(head_str, "?e0")
        e_nested = _extract_np_spec(nested_str, "?e1")
        p_low = PropositionIR(
            prop_id="?p0",
            predicate="located_beside"
            if prep_str.lower() in ("beside", "near")
            else f"located_{prep_str.lower()}",
            roles=(
                ("theme", e_head),
                (
                    "location",
                    EntitySpec(
                        ref_id=e_nested.ref_id,
                        concept_name=e_nested.concept_name,
                        properties=e_nested.properties,
                        specifier=e_nested.specifier,
                        modifiers=(f"{_rel_w} {cop_w} {tail_str}".strip(),),
                        raw_text=nested_str,
                    ),
                ),
            ),
            tense=tense,
            span=full_span,
        )
        p_high = PropositionIR(
            prop_id="?p0",
            predicate=p_low.predicate,
            roles=(
                (
                    "theme",
                    EntitySpec(
                        ref_id=e_head.ref_id,
                        concept_name=e_head.concept_name,
                        properties=e_head.properties,
                        specifier=e_head.specifier,
                        modifiers=(f"{_rel_w} {cop_w} {tail_str}".strip(),),
                        raw_text=head_str,
                    ),
                ),
                ("location", e_nested),
            ),
            tense=tense,
            span=full_span,
        )
        m_low = MeaningIR(
            meaning_id=_mid(cleaned_raw, "low"),
            illocutionary_act=IllocutionaryAct.ASSERT,
            raw_text=cleaned_raw,
            language="en",
            root=p_low,
            tense=tense,
            source_spans=(full_span,),
            confidence=0.52,
        )
        m_high = MeaningIR(
            meaning_id=_mid(cleaned_raw, "high"),
            illocutionary_act=IllocutionaryAct.ASSERT,
            raw_text=cleaned_raw,
            language="en",
            root=p_high,
            tense=tense,
            source_spans=(full_span,),
            confidence=0.48,
        )
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.AMBIGUOUS,
            primary_meaning=m_low,
            alternatives=(
                ParseCandidate(
                    meaning=m_low,
                    status=ParseStatus.AMBIGUOUS,
                    consumed_spans=(full_span,),
                    derivation=("np_pp_relative_low_attachment",),
                    confidence=0.52,
                ),
                ParseCandidate(
                    meaning=m_high,
                    status=ParseStatus.AMBIGUOUS,
                    consumed_spans=(full_span,),
                    derivation=("np_pp_relative_high_attachment",),
                    confidence=0.48,
                ),
            ),
            consumed_spans=(full_span,),
            token_coverage=1.0,
            diagnostics=("attachment_ambiguity:relative_clause_pp",),
            confidence=0.52,
            derivation=("attachment_ambiguity",),
            tokenization=tok_result,
        )

    # 2. Universal Quantifier with Exception ("Every red block except the cracked one is on the shelf")
    m_univ = _UNIVERSAL_EXCEPT_RE.match(cleaned_raw)
    if m_univ:
        q_word, domain_span, exc_span, cop, neg_w, pred_tail = m_univ.groups()
        tense = "past" if cop.lower() in ("was", "were") else "present"
        q_kind = QuantifierKind.UNIVERSAL
        exc_spec = _extract_np_spec(exc_span, "?exc0")
        dom_spec_base = _extract_np_spec(f"{q_word} {domain_span}", "?e0")
        dom_spec = EntitySpec(
            ref_id=dom_spec_base.ref_id,
            concept_name=dom_spec_base.concept_name,
            properties=dom_spec_base.properties,
            quantifier=QuantifierScope(
                kind=q_kind,
                variable="?e0",
                exception_concept=exc_spec.concept_name,
                exception_properties=exc_spec.properties,
            ),
            plurality=dom_spec_base.plurality,
            specifier="universal",
            is_generic=True,
            raw_text=f"{q_word} {domain_span} except {exc_span}",
        )
        pred_clean = pred_tail.strip()
        m_prep = re.match(r"^(on|in|under|above|near|beside|at)\s+(.+)$", pred_clean, re.IGNORECASE)
        if m_prep:
            prep_w, loc_str = m_prep.groups()
            prop = PropositionIR(
                prop_id="?p0",
                predicate=f"located_{prep_w.lower()}",
                roles=(
                    ("theme", dom_spec),
                    ("location", _extract_np_spec(loc_str, "?e1")),
                ),
                polarity=not bool(neg_w),
                tense=tense,
                span=full_span,
            )
        else:
            prop = PropositionIR(
                prop_id="?p0",
                predicate="has_property",
                roles=(
                    ("theme", dom_spec),
                    ("patient", _extract_np_spec(pred_clean, "?e1")),
                ),
                polarity=not bool(neg_w),
                tense=tense,
                span=full_span,
            )
        mir = MeaningIR(
            meaning_id=_mid(cleaned_raw, "univ_except"),
            illocutionary_act=IllocutionaryAct.ASSERT,
            raw_text=cleaned_raw,
            language="en",
            root=prop,
            tense=tense,
            polarity=prop.polarity,
            source_spans=(full_span,),
            confidence=0.95,
        )
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.COMPLETE,
            primary_meaning=mir,
            consumed_spans=(full_span,),
            token_coverage=1.0,
            confidence=0.95,
            derivation=("universal_except_clause",),
            tokenization=tok_result,
        )

    # 3b. Reported-speech verification question ("Did Alice say that the valve is open?")
    m_rep_yn = (
        _REPORTED_YN_RE.match(cleaned_raw)
        if cleaned_raw[:5].lower().startswith(("did ", "does "))
        else None
    )
    if m_rep_yn:
        spk_w, rverb, addr_w, comp_w, tail_clause = m_rep_yn.groups()
        inner_res = analyze_english_meaning(parser, tail_clause, depth=depth + 1)
        if inner_res.primary_meaning is not None and inner_res.status == ParseStatus.COMPLETE:
            q_attr = QuotationAttribution(
                speaker_ref=_extract_np_spec(spk_w, "?spk"),
                reporting_verb=rverb.lower(),
                embedded_meaning=inner_res.primary_meaning.root,
                addressee_ref=_extract_np_spec(addr_w, "?addr") if addr_w else None,
                tense="past" if cleaned_raw.lower().startswith("did ") else "present",
                is_question_report=comp_w.lower() in ("if", "whether"),
                span=full_span,
            )
            q_spec = QuestionSpec(
                question_kind="yes_no",
                query_target="quotation_verification",
                target_variables=("?spk",),
                body=q_attr,
                span=full_span,
            )
            mir = MeaningIR(
                meaning_id=_mid(cleaned_raw, "rep_yn"),
                illocutionary_act=IllocutionaryAct.QUERY,
                raw_text=cleaned_raw,
                language="en",
                root=q_spec,
                source_spans=(full_span,),
                confidence=round(min(0.95, inner_res.confidence), 4),
            )
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.COMPLETE,
                primary_meaning=mir,
                consumed_spans=(full_span,),
                token_coverage=1.0,
                confidence=mir.confidence,
                derivation=("quotation_yn_question",),
                tokenization=tok_result,
            )

    # 3c. Quantitative dimensional measurement ("Pipe A length is 2 m.", "Pipe A is 2 m long.")
    has_digit = any(ch.isdigit() for ch in cleaned_raw)
    m_meas_of = _MEASUREMENT_OF_RE.match(cleaned_raw) if has_digit else None
    m_meas_sd = (
        _MEASUREMENT_SUBJ_DIM_RE.match(cleaned_raw) if (has_digit and not m_meas_of) else None
    )
    m_meas_adj = (
        _MEASUREMENT_ADJ_RE.match(cleaned_raw)
        if (has_digit and not m_meas_of and not m_meas_sd)
        else None
    )
    meas_parts: tuple[str, str, float, str] | None = None
    if m_meas_of:
        dim_w, subj_s, num_s, unit_s = m_meas_of.groups()
        meas_parts = (subj_s, dim_w.lower(), float(num_s), unit_s)
    elif m_meas_sd:
        subj_s, dim_w, num_s, unit_s = m_meas_sd.groups()
        meas_parts = (subj_s, dim_w.lower(), float(num_s), unit_s)
    elif m_meas_adj:
        subj_s, num_s, unit_s, adj_w = m_meas_adj.groups()
        meas_parts = (subj_s, _DIM_ADJ_MAP.get(adj_w.lower(), adj_w.lower()), float(num_s), unit_s)
    if meas_parts is not None:
        m_subj_s, m_dim, m_val, m_unit = meas_parts
        subj_spec = _extract_np_spec(m_subj_s, "?x0")
        dim_spec = EntitySpec(
            ref_id="?dim0",
            concept_name=m_dim,
            specifier="generic",
            is_generic=True,
            properties=(("dimension", m_dim),),
        )
        val_spec = EntitySpec(
            ref_id="?q0",
            concept_name=f"{m_val:g} {m_unit}",
            specifier="numeric",
            quantifier=QuantifierScope(
                kind=QuantifierKind.NUMERIC,
                variable="?q0",
                quantity=QuantitySpec(value=m_val, comparator="exact", unit=m_unit),
            ),
            properties=(("dimension", m_dim), ("unit", m_unit), ("value", str(m_val))),
        )
        prop_meas = PropositionIR(
            prop_id="?m0",
            predicate="has_measurement",
            roles=(("theme", subj_spec), ("dimension", dim_spec), ("value", val_spec)),
            tense="past" if " was " in cleaned_raw.lower() else "present",
            span=full_span,
        )
        mir = MeaningIR(
            meaning_id=_mid(cleaned_raw, "measure"),
            illocutionary_act=IllocutionaryAct.ASSERT,
            raw_text=cleaned_raw,
            language="en",
            root=prop_meas,
            tense=prop_meas.tense,
            source_spans=(full_span,),
            confidence=0.95,
        )
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.COMPLETE,
            primary_meaning=mir,
            consumed_spans=(full_span,),
            token_coverage=1.0,
            confidence=0.95,
            derivation=("dimensional_measurement",),
            tokenization=tok_result,
        )

    # 3. Reported / Indirect & Direct Quoted Speech
    m_rep = _REPORTED_RE.match(cleaned_raw)
    comp_w = ""
    if m_rep:
        spk_w, rverb, addr_w, comp_w, tail_clause = m_rep.groups()
    else:
        m_dir = _DIRECT_QUOTE_RE.match(cleaned_raw)
        if m_dir:
            spk_w, rverb, addr_w, tail_clause = m_dir.groups()
            m_rep = m_dir
    if m_rep:
        inner_res = analyze_english_meaning(parser, tail_clause, depth=depth + 1)
        if inner_res.primary_meaning is not None and inner_res.status == ParseStatus.COMPLETE:
            tense = "present" if rverb.lower() in ("says", "tells", "asks", "reports") else "past"
            qnode = QuotationAttribution(
                speaker_ref=_extract_np_spec(spk_w, "?spk"),
                reporting_verb=rverb.lower(),
                embedded_meaning=inner_res.primary_meaning.root,
                addressee_ref=_extract_np_spec(addr_w, "?addr") if addr_w else None,
                tense=tense,
                is_question_report=comp_w.lower() in ("if", "whether")
                or rverb.lower() in ("asked", "wondered")
                or tail_clause.strip().endswith("?"),
                span=full_span,
            )
            mir = MeaningIR(
                meaning_id=_mid(cleaned_raw, "quote"),
                illocutionary_act=IllocutionaryAct.QUOTATION,
                raw_text=cleaned_raw,
                language="en",
                root=qnode,
                tense=tense,
                source_spans=(full_span,),
                confidence=round(0.95 * inner_res.confidence, 4),
            )
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.COMPLETE,
                primary_meaning=mir,
                consumed_spans=(full_span,),
                token_coverage=1.0,
                confidence=mir.confidence,
                derivation=("quotation_attribution", *inner_res.derivation),
                tokenization=tok_result,
            )
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.PARTIAL,
            diagnostics=("reported_clause_incomplete", *inner_res.diagnostics),
            unconsumed_spans=(
                UnconsumedSpan(0, len(tail_clause), tail_clause, "reported_inner_parse"),
            ),
            token_coverage=0.4,
            tokenization=tok_result,
        )

    # 4. Conditional If-Then-Else ("If the desk is empty, move the compass, otherwise leave it")
    m_if = _IF_ELSE_RE.match(cleaned_raw)
    if m_if:
        cond_str, cons_str, alt_str = m_if.groups()
        cond_res = analyze_english_meaning(parser, cond_str, depth=depth + 1)
        cons_res = analyze_english_meaning(parser, cons_str, depth=depth + 1)
        alt_res = analyze_english_meaning(parser, alt_str, depth=depth + 1) if alt_str else None
        if (
            cond_res.primary_meaning is not None
            and cond_res.status == ParseStatus.COMPLETE
            and cons_res.primary_meaning is not None
            and cons_res.status == ParseStatus.COMPLETE
            and (
                alt_res is None
                or (alt_res.primary_meaning is not None and alt_res.status == ParseStatus.COMPLETE)
            )
        ):
            # Inside conditionals, commands become non-executable hypothetical steps
            cons_node = _make_hypothetical(cons_res.primary_meaning.root)
            alt_node = (
                _make_hypothetical(alt_res.primary_meaning.root)
                if alt_res and alt_res.primary_meaning
                else None
            )
            cnode = ConditionalClause(
                kind=ConditionalKind.IF,
                condition=cond_res.primary_meaning.root,
                consequent=cons_node,
                alternative=alt_node,
                span=full_span,
            )
            mir = MeaningIR(
                meaning_id=_mid(cleaned_raw, "if"),
                illocutionary_act=IllocutionaryAct.HYPOTHETICAL,
                raw_text=cleaned_raw,
                language="en",
                root=cnode,
                source_spans=(full_span,),
                confidence=round(min(cond_res.confidence, cons_res.confidence), 4),
            )
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.COMPLETE,
                primary_meaning=mir,
                consumed_spans=(full_span,),
                token_coverage=1.0,
                confidence=mir.confidence,
                derivation=("conditional_if",),
                tokenization=tok_result,
            )

    # 5. Binary Subordinate Connectives ("P unless Q", "P because Q", "P although Q", "P but Q")
    m_bin = _BINARY_CONNECTIVE_RE.match(cleaned_raw)
    if m_bin:
        left_s, conn_w, right_s = m_bin.groups()
        l_res = analyze_english_meaning(parser, left_s, depth=depth + 1)
        r_res = analyze_english_meaning(parser, right_s, depth=depth + 1)
        if (
            l_res.primary_meaning is not None
            and l_res.status == ParseStatus.COMPLETE
            and r_res.status != ParseStatus.COMPLETE
        ):
            tail_txt = f"{conn_w} {right_s}".strip()
            off = max(0, cleaned_raw.lower().find(tail_txt.lower()))
            cov = round(off / max(1, len(cleaned_raw)), 4)
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.PARTIAL,
                primary_meaning=l_res.primary_meaning,
                consumed_spans=(SourceSpan(0, off, cleaned_raw[:off].strip()),),
                unconsumed_spans=(
                    UnconsumedSpan(
                        off, off + len(tail_txt), tail_txt, "unparsed_subordinate_clause"
                    ),
                ),
                token_coverage=cov,
                missing_constraints=(tail_txt,),
                diagnostics=(f"subordinate_clause_unparsed:{tail_txt}",),
                confidence=cov,
                derivation=("partial_subordinate_rejected",),
                tokenization=tok_result,
            )
        if (
            l_res.primary_meaning is not None
            and l_res.status == ParseStatus.COMPLETE
            and r_res.primary_meaning is not None
            and r_res.status == ParseStatus.COMPLETE
        ):
            c_low = conn_w.lower()
            if c_low == "but":
                root_bin: MeaningNode = CompoundClause(
                    operator=LogicalOperator.BUT,
                    operands=(l_res.primary_meaning.root, r_res.primary_meaning.root),
                    span=full_span,
                )
                act_bin = IllocutionaryAct.ASSERT
            else:
                kind_map = {
                    "unless": ConditionalKind.UNLESS,
                    "because": ConditionalKind.BECAUSE,
                    "although": ConditionalKind.ALTHOUGH,
                }
                root_bin = ConditionalClause(
                    kind=kind_map[c_low],
                    condition=r_res.primary_meaning.root,
                    consequent=_make_hypothetical(l_res.primary_meaning.root)
                    if c_low == "unless"
                    else l_res.primary_meaning.root,
                    span=full_span,
                )
                act_bin = (
                    IllocutionaryAct.HYPOTHETICAL
                    if c_low == "unless"
                    else l_res.primary_meaning.illocutionary_act
                )
            mir = MeaningIR(
                meaning_id=_mid(cleaned_raw, c_low),
                illocutionary_act=act_bin,
                raw_text=cleaned_raw,
                language="en",
                root=root_bin,
                source_spans=(full_span,),
                confidence=round(min(l_res.confidence, r_res.confidence), 4),
            )
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.COMPLETE,
                primary_meaning=mir,
                consumed_spans=(full_span,),
                token_coverage=1.0,
                confidence=mir.confidence,
                derivation=(f"connective_{c_low}",),
                tokenization=tok_result,
            )

    # 6. Comparative Commands & Queries ("Compare the two plans without changing either")
    m_cmp = _COMPARE_RE.match(cleaned_raw)
    if m_cmp:
        left_s, right_s, constraint_s = m_cmp.groups()
        cons_tuple = (_extract_constraint(constraint_s),) if constraint_s else ()
        left_e = _extract_np_spec(left_s, "?e0")
        right_e = _extract_np_spec(right_s, "?e1")
        cmp_node = ComparisonSpec(
            dimension="general",
            relation=ComparisonRelation.COMPARE,
            left_ref=left_e,
            right_ref=right_e,
            constraints=cons_tuple,
            span=full_span,
        )
        mir = MeaningIR(
            meaning_id=_mid(cleaned_raw, "compare"),
            illocutionary_act=IllocutionaryAct.COMPARE,
            raw_text=cleaned_raw,
            language="en",
            root=cmp_node,
            source_spans=(full_span,),
            confidence=0.94,
        )
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.COMPLETE,
            primary_meaning=mir,
            consumed_spans=(full_span,),
            token_coverage=1.0,
            confidence=0.94,
            derivation=("comparative_spec",),
            tokenization=tok_result,
        )

    m_cmp_yn = _COMPARE_YN_RE.match(cleaned_raw)
    if m_cmp_yn:
        left_s, hedge_w, comp_adj, right_s = m_cmp_yn.groups()
        left_e = _extract_np_spec(left_s, "?e0")
        right_e = _extract_np_spec(right_s, "?e1")
        comp_low = comp_adj.lower()
        rel = (
            ComparisonRelation.LESS_THAN
            if comp_low in _LESS_COMPARATIVES
            else ComparisonRelation.GREATER_THAN
        )
        hedge_cons = (InstructionConstraint("degree_hedge", hedge_w.lower()),) if hedge_w else ()
        cmp_node = ComparisonSpec(
            dimension=comp_low,
            relation=rel,
            left_ref=left_e,
            right_ref=right_e,
            constraints=hedge_cons,
            span=full_span,
        )
        q_node = QuestionSpec(
            question_kind="compare",
            query_target="verification",
            target_variables=("?e0", "?e1"),
            body=cmp_node,
            span=full_span,
        )
        mir = MeaningIR(
            meaning_id=_mid(cleaned_raw, "compare_yn"),
            illocutionary_act=IllocutionaryAct.QUERY,
            raw_text=cleaned_raw,
            language="en",
            root=q_node,
            source_spans=(full_span,),
            confidence=0.94,
        )
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.COMPLETE,
            primary_meaning=mir,
            consumed_spans=(full_span,),
            token_coverage=1.0,
            confidence=0.94,
            derivation=("comparative_yn_question",),
            tokenization=tok_result,
        )

    # 7. Action / Assertion with "without <constraint>" modifier
    m_wo = _WITHOUT_CONSTRAINT_RE.match(cleaned_raw)
    if m_wo:
        head_s, wo_s = m_wo.groups()
        head_res = analyze_english_meaning(parser, head_s, depth=depth + 1)
        if head_res.primary_meaning is not None and head_res.status == ParseStatus.COMPLETE:
            cons = _extract_constraint(wo_s)
            root_head = head_res.primary_meaning.root
            if isinstance(root_head, InstructionPlanIR):
                wrapped: MeaningNode = InstructionPlanIR(
                    action_predicate=root_head.action_predicate,
                    target_specs=root_head.target_specs,
                    destination_spec=root_head.destination_spec,
                    constraints=(*root_head.constraints, cons),
                    modality=root_head.modality,
                    is_negated=root_head.is_negated,
                    is_hypothetical=root_head.is_hypothetical,
                    is_reported=root_head.is_reported,
                    is_executable=root_head.is_executable,
                    span=full_span,
                )
            elif isinstance(root_head, PropositionIR):
                wrapped = PropositionIR(
                    prop_id=root_head.prop_id,
                    predicate=root_head.predicate,
                    ontology_id=root_head.ontology_id,
                    roles=root_head.roles,
                    polarity=root_head.polarity,
                    tense=root_head.tense,
                    aspect=root_head.aspect,
                    modality=root_head.modality,
                    scope_id=root_head.scope_id,
                    modifiers=root_head.modifiers,
                    constraints=(*root_head.constraints, cons),
                    span=full_span,
                )
            else:
                wrapped = root_head
            mir = MeaningIR(
                meaning_id=_mid(cleaned_raw, "without"),
                illocutionary_act=head_res.primary_meaning.illocutionary_act,
                raw_text=cleaned_raw,
                language="en",
                root=wrapped,
                tense=head_res.primary_meaning.tense,
                polarity=head_res.primary_meaning.polarity,
                source_spans=(full_span,),
                confidence=head_res.confidence,
            )
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.COMPLETE,
                primary_meaning=mir,
                consumed_spans=(full_span,),
                token_coverage=1.0,
                confidence=mir.confidence,
                derivation=("without_constraint", *head_res.derivation),
                tokenization=tok_result,
            )

    # 8. Clause-level coordination ("<Clause1> and/or <Clause2>") when simple parse didn't consume whole
    base_frame: SemanticFrame
    consumed_count: int | None = None
    content_len = len(meaningful)

    # Try exact single-clause legacy syntax + span audit first
    m_not_all = _NEGATED_QUANT_RE.match(cleaned_raw)
    audit_text = cleaned_raw
    if m_not_all:
        audit_text = f"all {m_not_all.group(1).strip()}"
    ast_res = parser._parse_with_span_audit(audit_text)
    base_frame, consumed_count, morph_content_len, neg_quant_lifted = ast_res
    if m_not_all:
        neg_quant_lifted = True
    if morph_content_len > 0:
        content_len = morph_content_len

    if not base_frame.is_error and consumed_count is not None and consumed_count >= content_len:
        mir = MeaningIR.from_semantic_frame(base_frame)
        if neg_quant_lifted and isinstance(mir.root, PropositionIR):
            lifted = _lift_quantified_entity(mir.root, cleaned_raw)
            mir = MeaningIR(
                meaning_id=mir.meaning_id,
                illocutionary_act=mir.illocutionary_act,
                raw_text=mir.raw_text,
                language="en",
                root=lifted,
                tense=mir.tense,
                aspect=mir.aspect,
                polarity=_node_polarity(lifted),
                source_spans=(full_span,),
                confidence=0.96,
            )
        elif not mir.is_lossy_for_semantic_frame:
            base_frame.meaning_ir = mir
            base_frame.parse_status = ParseStatus.COMPLETE.value
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.COMPLETE,
            primary_meaning=mir,
            consumed_spans=(full_span,),
            token_coverage=1.0,
            confidence=0.96,
            derivation=("syntax_complete",),
            tokenization=tok_result,
            legacy_frame=None if mir.is_lossy_for_semantic_frame else base_frame,
        )

    # Check coordinated two-clause parse before marking partial/unsupported
    m_coord = _COORDINATED_CLAUSE_RE.match(cleaned_raw)
    if m_coord:
        l_s, op_w, r_s = m_coord.groups()
        l_res = analyze_english_meaning(parser, l_s, depth=depth + 1)
        r_res = analyze_english_meaning(parser, r_s, depth=depth + 1)
        if (
            l_res.primary_meaning is not None
            and l_res.status == ParseStatus.COMPLETE
            and r_res.status != ParseStatus.COMPLETE
        ):
            tail_txt = f"{op_w} {r_s}".strip()
            off = max(0, cleaned_raw.lower().find(tail_txt.lower()))
            cov = round(off / max(1, len(cleaned_raw)), 4)
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.PARTIAL,
                primary_meaning=l_res.primary_meaning,
                consumed_spans=(SourceSpan(0, off, cleaned_raw[:off].strip()),),
                unconsumed_spans=(
                    UnconsumedSpan(
                        off, off + len(tail_txt), tail_txt, "unparsed_coordinated_clause"
                    ),
                ),
                token_coverage=cov,
                missing_constraints=(tail_txt,),
                diagnostics=(f"coordinated_clause_unparsed:{tail_txt}",),
                confidence=cov,
                derivation=("partial_coordination_rejected",),
                tokenization=tok_result,
            )
        if (
            l_res.primary_meaning is not None
            and l_res.status == ParseStatus.COMPLETE
            and r_res.primary_meaning is not None
            and r_res.status == ParseStatus.COMPLETE
        ):
            op_enum = LogicalOperator.AND if op_w.lower() == "and" else LogicalOperator.OR
            c_node = CompoundClause(
                operator=op_enum,
                operands=(l_res.primary_meaning.root, r_res.primary_meaning.root),
                span=full_span,
            )
            mir = MeaningIR(
                meaning_id=_mid(cleaned_raw, op_w.lower()),
                illocutionary_act=l_res.primary_meaning.illocutionary_act,
                raw_text=cleaned_raw,
                language="en",
                root=c_node,
                source_spans=(full_span,),
                confidence=round(min(l_res.confidence, r_res.confidence), 4),
            )
            return ParseResult(
                raw_text=text,
                language="en",
                status=ParseStatus.COMPLETE,
                primary_meaning=mir,
                consumed_spans=(full_span,),
                token_coverage=1.0,
                confidence=mir.confidence,
                derivation=(f"coordinated_{op_w.lower()}",),
                tokenization=tok_result,
            )

    # 9. Prefix truncation caught -> PARTIAL (never silently accept truncated parse!)
    if not base_frame.is_error and consumed_count is not None and 0 < consumed_count < content_len:
        tail_tokens = meaningful[consumed_count:]
        tail_start = tail_tokens[0].raw_span.start
        tail_end = tail_tokens[-1].raw_span.end
        head_span = SourceSpan(0, tail_start, cleaned_raw[:tail_start].strip())
        unconsumed = UnconsumedSpan(
            start=tail_start,
            end=tail_end,
            text=cleaned_raw[tail_start:tail_end],
            reason="unconsumed_trailing_tokens",
        )
        cov = round(consumed_count / max(1, content_len), 4)
        partial_mir = MeaningIR.from_semantic_frame(base_frame)
        return ParseResult(
            raw_text=text,
            language="en",
            status=ParseStatus.PARTIAL,
            primary_meaning=partial_mir,
            consumed_spans=(head_span,),
            unconsumed_spans=(unconsumed,),
            token_coverage=cov,
            missing_constraints=(unconsumed.text,),
            diagnostics=(f"prefix_parse_unconsumed:{unconsumed.text}",),
            confidence=cov,
            derivation=("partial_prefix_rejected",),
            tokenization=tok_result,
        )

    return ParseResult(
        raw_text=text,
        language="en",
        status=ParseStatus.UNSUPPORTED,
        diagnostics=(base_frame.error_detail or "unsupported_english_construction",),
        token_coverage=0.0,
        confidence=0.0,
        derivation=("parse_failed",),
        tokenization=tok_result,
        legacy_frame=base_frame if base_frame.is_error else None,
    )


def _make_hypothetical(node: MeaningNode) -> MeaningNode:
    if isinstance(node, InstructionPlanIR):
        return InstructionPlanIR(
            action_predicate=node.action_predicate,
            target_specs=node.target_specs,
            destination_spec=node.destination_spec,
            constraints=node.constraints,
            modality="hypothetical",
            is_negated=node.is_negated,
            is_hypothetical=True,
            is_reported=node.is_reported,
            is_executable=False,
            span=node.span,
        )
    return node

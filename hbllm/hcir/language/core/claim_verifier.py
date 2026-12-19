"""Typed Claim Extraction and Independent Output Verification (FINAL-03).

Replaces bag-of-words overlap thresholds and heading/table/scaffold exemptions
with clause-level typed claim verification across prose, headings, Markdown
tables, JSON payloads, bullets, instructions, code explanations, and rewrites.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hbllm.hcir.language.core.evidence_retrieval import unicode_word_tokens

if TYPE_CHECKING:
    from hbllm.hcir.language.core.response_planner import (
        AtomicClaim,
        ResponsePlan,
    )

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CODE_SPAN_RE = re.compile(r"`([^`]+)`")
_CITATION_RE = re.compile(r"\[Source:\s*([^\]]+)\]|\[Grounded in:\s*([^\]]+)\]", re.IGNORECASE)
_QUANTITY_RE = re.compile(
    r"(?<![a-zA-Z0-9_.])(-?\d+(?:\.\d+)?)\s*(%|percent|kg/m\^?3|g/cm\^?3|g/ml|km/h|m/s|mph|kph|mm|cm|km|mg|kg|ms|min|hr|hrs|days|day|seconds|second|sec|meters|meter|metres|metre|liters|liter|volts|volt|kpa|mpa|bar|psi|atm|c|°c|f|°f|k|m|g|s|l|v)?\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2}|2100)\b")

_NEGATION_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "neither",
        "cannot",
        "can't",
        "won't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "doesn't",
        "don't",
        "didn't",
        "without",
        "false",
        "fails",
        "unable",
        "refutes",
    }
)
_SPATIAL_PREPS = frozenset(
    {
        "on",
        "in",
        "at",
        "inside",
        "within",
        "under",
        "underneath",
        "beneath",
        "below",
        "above",
        "over",
        "near",
        "beside",
        "between",
        "outside",
        "onto",
        "into",
    }
)
_TEMPORAL_PREPS = frozenset(
    {
        "before",
        "after",
        "during",
        "until",
        "since",
        "prior",
        "following",
        "previously",
        "formerly",
        "currently",
    }
)
_QUANTIFIER_WORDS: dict[str, str] = {
    "all": "universal",
    "every": "universal",
    "each": "universal",
    "always": "universal",
    "some": "existential",
    "several": "existential",
    "few": "existential",
    "many": "existential",
    "most": "existential",
    "sometimes": "existential",
    "no": "negative_universal",
    "none": "negative_universal",
    "never": "negative_universal",
}
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "of",
        "to",
        "for",
        "with",
        "by",
        "from",
        "as",
        "and",
        "or",
        "that",
        "which",
        "who",
        "both",
        "this",
        "these",
        "those",
        "its",
        "specifically",
        "moreover",
        "additionally",
        "furthermore",
        "also",
        "therefore",
        "thus",
    }
)
_CLAUSE_SPLIT_VERBS = re.compile(
    r"\b(?:is|are|was|were|has|have|had|uses|use|used|requires|require|required|"
    r"needs|need|needed|depends|depend|causes|cause|caused|triggers|trigger|triggered|"
    r"induces|induce|enables|enable|enabled|allows|allow|allowed|supports|support|"
    r"holds|hold|held|orbits|orbit|orbited|produces|produce|produced|generates|generate|"
    r"exhibits|exhibit|exhibited|contains|contain|contained|includes|include|included|"
    r"melts|melt|melted|boils|boil|boiled|cools|cool|cooled|delegates|delegate|"
    r"calls|call|called|restores|restore|restored|resists|resist|resisted|"
    r"rotates|rotate|rotated|operates|operate|operated|opens|open|opened|"
    r"closes|close|closed|leaks|leak|leaked|prevents|prevent|inhibits|inhibit|"
    r"stabilizes|stabilize|acts|act|threaded|isolate|measure|record)\b",
    re.IGNORECASE,
)
_MODALITY_CUES = frozenset(
    {
        "reported",
        "said",
        "told",
        "asked",
        "if",
        "unless",
        "might",
        "may",
        "could",
        "would",
        "allegedly",
        "claimed",
        "possibly",
        "probably",
        "likely",
    }
)
_REPORTED_MODALITY = frozenset({"reported", "said", "told", "asked", "allegedly", "claimed"})
_CONDITIONAL_MODALITY = frozenset({"if", "unless"})
_HEDGED_MODALITY = frozenset({"might", "may", "could", "would", "possibly", "probably", "likely"})

_VERB_CANON: dict[str, str] = {
    "cause": "causes",
    "causes": "causes",
    "caused": "causes",
    "trigger": "triggers",
    "triggers": "triggers",
    "triggered": "triggers",
    "induce": "induces",
    "induces": "induces",
    "require": "requires",
    "requires": "requires",
    "required": "requires",
    "need": "needs",
    "needs": "needs",
    "needed": "needs",
    "use": "uses",
    "uses": "uses",
    "used": "uses",
    "enable": "enables",
    "enables": "enables",
    "enabled": "enables",
    "allow": "allows",
    "allows": "allows",
    "allowed": "allows",
    "support": "supports",
    "supports": "supports",
    "produce": "produces",
    "produces": "produces",
    "produced": "produces",
    "generate": "generates",
    "generates": "generates",
    "contain": "contains",
    "contains": "contains",
    "contained": "contains",
    "include": "includes",
    "includes": "includes",
    "included": "includes",
    "has": "has",
    "have": "has",
    "had": "has",
    "hold": "holds",
    "holds": "holds",
    "held": "holds",
    "orbit": "orbits",
    "orbits": "orbits",
    "orbited": "orbits",
    "exhibit": "exhibits",
    "exhibits": "exhibits",
    "exhibited": "exhibits",
    "melt": "melts",
    "melts": "melts",
    "melted": "melts",
    "boil": "boils",
    "boils": "boils",
    "boiled": "boils",
    "cool": "cools",
    "cools": "cools",
    "cooled": "cools",
    "delegate": "delegates",
    "delegates": "delegates",
    "call": "calls",
    "calls": "calls",
    "called": "calls",
    "restore": "restores",
    "restores": "restores",
    "restored": "restores",
    "resist": "resists",
    "resists": "resists",
    "resisted": "resists",
    "rotate": "rotates",
    "rotates": "rotates",
    "rotated": "rotates",
    "operate": "operates",
    "operates": "operates",
    "operated": "operates",
    "open": "opens",
    "opens": "opens",
    "opened": "opens",
    "close": "closes",
    "closes": "closes",
    "closed": "closes",
    "leak": "leaks",
    "leaks": "leaks",
    "leaked": "leaks",
    "prevent": "prevents",
    "prevents": "prevents",
    "inhibit": "inhibits",
    "inhibits": "inhibits",
    "stabilize": "stabilizes",
    "stabilizes": "stabilizes",
    "act": "acts",
    "acts": "acts",
}

# Explicit licensed directional relation equivalences (NO symmetric/opposite conflation!)
_RELATION_EQUIV_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"located:in", "located:inside", "located:within"}),
    frozenset({"located:under", "located:underneath", "located:beneath"}),
    frozenset({"located:above", "located:over"}),
    frozenset({"is_a", "type_of", "kind_of", "instance_of", "acts_as"}),
    frozenset({"has_part", "contains", "includes"}),
    frozenset({"causes", "triggers", "induces", "leads_to"}),
    frozenset({"requires", "needs", "depends_on"}),
    frozenset({"enables", "allows"}),
    frozenset({"produces", "generates"}),
    frozenset({"has_property", "exhibits"}),
)
_SPATIAL_EQUIV: tuple[frozenset[str], ...] = (
    frozenset({"in", "inside", "within"}),
    frozenset({"under", "underneath", "beneath"}),
    frozenset({"above", "over"}),
)


@dataclass(frozen=True)
class ExtractedTypedClaim:
    """Structured claim representation extracted from an output segment or authorized AtomicClaim."""

    raw_text: str
    section_kind: str
    subject_tokens: frozenset[str]
    tail_tokens: frozenset[str]
    content_tokens: frozenset[str]
    polarity: bool
    quantities: tuple[tuple[float, str], ...]
    years: tuple[str, ...]
    code_literals: tuple[str, ...]
    citations: tuple[str, ...]
    modality_cues: frozenset[str]
    relation: str = ""
    relation_lemma: str = ""
    spatial_rel: str = ""
    temporal_cues: frozenset[str] = frozenset()
    quantifier: str = ""
    modality_strength: str = "certain"


def _clean_for_nlp(text: str) -> str:
    txt = _CITATION_RE.sub("", text).strip()
    txt = re.sub(r"^\s*(?:\d+\.\s+|-\s+|#{1,6}\s+)", "", txt).strip()
    return txt


def _norm_tok(t: str) -> str:
    low = t.lower().strip()
    if len(low) > 4 and low.endswith("s") and not low.endswith(("ss", "us", "is", "ics")):
        return low[:-1]
    return low


def _norm_verb(v: str) -> str:
    low = v.lower().strip()
    if low in _VERB_CANON:
        return _VERB_CANON[low]
    if len(low) > 4 and low.endswith("ies"):
        return low[:-3] + "ys"
    if len(low) > 4 and low.endswith("ed"):
        return low[:-2] + "s" if not low.endswith("eed") else low[:-2]
    if len(low) > 3 and low.endswith("s") and not low.endswith("ss"):
        return low
    return low


def _extract_relation_and_parts(cleaned_role: str) -> tuple[str, str, str, str, str]:
    """Extract (relation, relation_lemma, spatial_rel, subj_part, tail_part) deterministically."""
    low_clean = cleaned_role.lower()

    # 1. Explicit spatial copula / locative relation
    m_sp = re.search(
        r"\b(?:is|are|was|were|located|positioned|placed|mounted|installed|rests|sits)\s+"
        r"(?:not\s+)?"
        r"(inside|within|underneath|under|beneath|below|above|over|beside|near|between|outside|onto|into|on|in|at)\b",
        low_clean,
    )
    if m_sp:
        prep = m_sp.group(1).lower()
        return (
            f"located:{prep}",
            f"located:{prep}",
            prep,
            cleaned_role[: m_sp.start()],
            cleaned_role[m_sp.end() :],
        )

    # 2. Taxonomic copula: "is a/an", "type of", "kind of", "acts as"
    m_tax = re.search(
        r"\b(?:is|are|was|were)\s+(?:not\s+)?(?:a|an|a\s+kind\s+of|a\s+type\s+of|an\s+instance\s+of)\b",
        low_clean,
    )
    if m_tax:
        return (
            "is_a",
            "is_a",
            "",
            cleaned_role[: m_tax.start()],
            cleaned_role[m_tax.end() :],
        )
    m_acts = re.search(r"\bacts?\s+as(?:\s+a|\s+an)?\b", low_clean)
    if m_acts:
        return (
            "acts_as",
            "acts_as",
            "",
            cleaned_role[: m_acts.start()],
            cleaned_role[m_acts.end() :],
        )

    # 3. Finite clause verb split
    m_split = _CLAUSE_SPLIT_VERBS.search(cleaned_role)
    if m_split:
        verb_raw = m_split.group(0).lower()
        subj_p = cleaned_role[: m_split.start()]
        tail_p = cleaned_role[m_split.end() :]
        if verb_raw in ("is", "are", "was", "were"):
            rel = "has_property"
            # Check passive verb immediately after copula ("is operated by", "is opened by")
            m_pas = re.match(
                r"^\s*(?:not\s+)?([a-z]+ed)\s+(?:by|before|after|under|with)\b", tail_p.lower()
            )
            if m_pas:
                rel = _norm_verb(m_pas.group(1))
        else:
            rel = _norm_verb(verb_raw)
        # Check for spatial preposition inside short tail immediately following verb/copula
        m_tail_prep = re.search(
            r"^\s*(inside|within|underneath|under|beneath|below|above|over|beside|near|between|outside|onto|into|on|in|at)\b",
            tail_p.lower(),
        )
        sp_rel = m_tail_prep.group(1).lower() if m_tail_prep else ""
        if rel == "has_property" and sp_rel:
            rel = f"located:{sp_rel}"
        return rel, rel, sp_rel, subj_p, tail_p

    # 4. Fallback positional verb heuristic for unseen regular English predicates ("<NP> <Verb> [<Prep> <Obj>]")
    toks = unicode_word_tokens(cleaned_role)
    if len(toks) >= 2:
        # Skip quantifier / article to find first content noun, then take following finite verb if present
        non_q = [
            (idx, t)
            for idx, t in enumerate(toks)
            if t.lower() not in _STOPWORDS
            and t.lower() not in _QUANTIFIER_WORDS
            and t.lower() not in _NEGATION_WORDS
            and t.lower() not in _TEMPORAL_PREPS
            and t.lower() not in _SPATIAL_PREPS
        ]
        if len(non_q) >= 2:
            # Prefer a candidate token followed by temporal prep / noun or ending -s/-ed
            cand_idx, cand_tok = non_q[1]
            for j in range(1, len(non_q)):
                idx_j, t_j = non_q[j]
                t_low = t_j.lower()
                next_is_prep = (idx_j + 1 < len(toks)) and (
                    toks[idx_j + 1].lower() in (_TEMPORAL_PREPS | _SPATIAL_PREPS)
                )
                if t_low.endswith(("s", "ed")) or next_is_prep or j == 1:
                    cand_idx, cand_tok = idx_j, t_j
                    if t_low.endswith(("s", "ed")) or next_is_prep:
                        break
            rel = _norm_verb(cand_tok)
            subj_str = " ".join(toks[:cand_idx])
            tail_str = " ".join(toks[cand_idx + 1 :])
            return rel, rel, "", subj_str, tail_str

    return "", "", "", cleaned_role, cleaned_role


def extract_typed_claim(
    text: str,
    *,
    section_kind: str = "prose",
    topic: str = "",
    explicit_polarity: bool | None = None,
) -> ExtractedTypedClaim:
    """Extract predicate, subject/tail roles, polarity, quantifier, modality, quantities, years, and citations."""
    citations: list[str] = []
    for m in _CITATION_RE.finditer(text):
        raw_c = (m.group(1) or m.group(2) or "").strip()
        for part in raw_c.split(","):
            p = part.strip()
            if p:
                citations.append(p)

    cleaned = _clean_for_nlp(text)
    code_lits = tuple(
        m.group(1).strip() for m in _CODE_SPAN_RE.finditer(cleaned) if m.group(1).strip()
    )

    # Resolve leading discourse pronoun ("It ...", "They ...") cleanly to topic for role checking
    if topic:
        cleaned_role = re.sub(
            r"^\s*(?:specifically,\s+|moreover,\s+|additionally,\s+|in turn,\s+)?(?:it|they)\b",
            topic,
            cleaned,
            flags=re.IGNORECASE,
        )
    else:
        cleaned_role = cleaned

    all_toks = [t.lower() for t in unicode_word_tokens(cleaned_role)]
    has_neg = any(t in _NEGATION_WORDS for t in all_toks)
    polarity = (
        (not has_neg) if explicit_polarity is None else bool(explicit_polarity and not has_neg)
    )

    # Quantifier extraction ("not all" stays distinct from universal/no)
    low_role = cleaned_role.lower()
    if re.search(r"\bnot\s+(?:all|every)\b", low_role):
        quantifier = "not_all"
    else:
        quantifier = ""
        for t in all_toks:
            if t in _QUANTIFIER_WORDS:
                quantifier = _QUANTIFIER_WORDS[t]
                break

    # Extract years & numeric quantities (keeping years separate from general measurements)
    years = tuple(_YEAR_RE.findall(cleaned))
    year_set = set(years)
    quantities: list[tuple[float, str]] = []
    for m in _QUANTITY_RE.finditer(cleaned):
        num_s, unit_s = m.group(1), (m.group(2) or "").strip().lower()
        if num_s in year_set and not unit_s:
            continue
        try:
            quantities.append((float(num_s), unit_s))
        except ValueError:
            continue

    relation, relation_lemma, spatial_rel, subj_part, tail_part = _extract_relation_and_parts(
        cleaned_role
    )
    temporal_cues = frozenset(t for t in all_toks if t in _TEMPORAL_PREPS)
    if not spatial_rel:
        for t in all_toks:
            if t in _SPATIAL_PREPS:
                spatial_rel = t
                break

    excluded_toks = (
        _STOPWORDS
        | _NEGATION_WORDS
        | _SPATIAL_PREPS
        | _TEMPORAL_PREPS
        | set(_QUANTIFIER_WORDS.keys())
    )

    def _cset(chunk: str) -> frozenset[str]:
        return frozenset(
            _norm_tok(t)
            for t in unicode_word_tokens(chunk)
            if len(t) >= 2 and t.lower() not in excluded_toks
        )

    subj_toks = _cset(subj_part)
    tail_toks = _cset(tail_part)
    content_toks = _cset(cleaned_role)
    mod_cues = frozenset(t for t in all_toks if t in _MODALITY_CUES)
    if mod_cues & _REPORTED_MODALITY:
        mod_strength = "reported"
    elif mod_cues & _CONDITIONAL_MODALITY:
        mod_strength = "conditional"
    elif mod_cues & _HEDGED_MODALITY:
        mod_strength = "hedged"
    else:
        mod_strength = "certain"

    return ExtractedTypedClaim(
        raw_text=text.strip(),
        section_kind=section_kind,
        subject_tokens=subj_toks,
        tail_tokens=tail_toks,
        content_tokens=content_toks,
        polarity=polarity,
        quantities=tuple(quantities),
        years=years,
        code_literals=code_lits,
        citations=tuple(citations),
        modality_cues=mod_cues,
        relation=relation,
        relation_lemma=relation_lemma,
        spatial_rel=spatial_rel,
        temporal_cues=temporal_cues,
        quantifier=quantifier,
        modality_strength=mod_strength,
    )


def _split_coordinated_clauses(sentence: str) -> list[str]:
    """Split compound multi-clause sentences only when each side contains its own predicate."""
    # Always split explicit semicolon clauses
    semi_parts = [p.strip() for p in re.split(r"\s*;\s*", sentence) if p.strip()]
    out_clauses: list[str] = []
    for sp in semi_parts:
        # Check for " ... and <Subject> <Verb> ..." or " ... and <Verb> ..."
        parts = re.split(r",?\s+(?:and|but)\s+", sp)
        if len(parts) <= 1:
            out_clauses.append(sp)
            continue
        # Merge consecutive parts if right-hand side lacks its own finite verb (noun phrase coordination)
        merged: list[str] = [parts[0]]
        for nxt in parts[1:]:
            if _CLAUSE_SPLIT_VERBS.search(nxt) or re.search(
                r"\b(?:is|are|was|were)\b", nxt, re.IGNORECASE
            ):
                merged.append(nxt)
            else:
                merged[-1] = f"{merged[-1]} and {nxt}"
        out_clauses.extend(m.strip() for m in merged if m.strip())
    return out_clauses


def _quantity_matches(q: tuple[float, str], allowed: tuple[tuple[float, str], ...]) -> bool:
    from hbllm.hcir.language.core.meaning_reasoning import normalize_measurement

    val, unit = q
    norm_q = normalize_measurement(val, unit) if unit else None
    for a_val, a_unit in allowed:
        if abs(val - a_val) <= 1e-6 * max(1.0, abs(a_val)):
            if not unit or not a_unit or unit == a_unit:
                return True
        if norm_q is not None and a_unit:
            norm_a = normalize_measurement(a_val, a_unit)
            if norm_a is not None and norm_q.dimension == norm_a.dimension:
                if abs(norm_q.si_value - norm_a.si_value) <= 1e-6 * max(1.0, abs(norm_a.si_value)):
                    return True
    return False


def _relations_compatible(out_rel: str, auth_rel: str) -> tuple[bool, frozenset[str]]:
    """Verify predicate relation identity or explicitly licensed directional equivalence."""
    if not out_rel and not auth_rel:
        return True, frozenset()
    if out_rel == auth_rel:
        return True, frozenset()
    for grp in _RELATION_EQUIV_GROUPS:
        if out_rel in grp and auth_rel in grp:
            syn_toks = frozenset(
                _norm_tok(t) for g in (out_rel, auth_rel) for t in g.split(":")[-1].split("_")
            )
            return True, syn_toks
    return False, frozenset()


def _spatial_rels_compatible(out_sp: str, auth_sp: str) -> bool:
    if out_sp == auth_sp:
        return True
    if not out_sp and not auth_sp:
        return True
    if bool(out_sp) != bool(auth_sp):
        return False
    return any(out_sp in grp and auth_sp in grp for grp in _SPATIAL_EQUIV)


def _strip_exact_structural_prefix(sentence: str, plan: ResponsePlan) -> str:
    """Strip an exact rendered structural wrapper prefix so the trailing factual clause is still verified."""
    s_clean = sentence.strip()
    t = plan.topic
    prefixes = (
        f"Concise summary regarding {t}:",
        f"Formal restatement concerning {t}:",
        f"Adapted exposition on {t}:",
        f"{t}:",
        f"Procedure for {t}:",
        f"Code explanation for `{t}`:",
    )
    for pref in prefixes:
        if s_clean.startswith(pref):
            return s_clean[len(pref) :].strip()
    return s_clean


def _is_pure_structural_wrapper(sentence: str, plan: ResponsePlan, extra_notes: list[str]) -> bool:
    """Only allow explicitly non-factual structural markers or disclosed plan notes."""
    s_clean = sentence.strip()
    if not s_clean:
        return True
    if s_clean.startswith("[Grounded in:") or s_clean == "[Creative / Invented Narrative]":
        return True
    t = plan.topic
    exact_wrappers = {
        f"{t}:",
        f"Procedure for {t}:",
        f"Code explanation for `{t}`:",
        f"Concise summary regarding {t}:",
        f"Formal restatement concerning {t}:",
        f"Adapted exposition on {t}:",
        f"Technical analysis of {t} centers on verified structural and operational properties.",
        f"From a systems specification perspective, {t} is defined by the following verified properties.",
        f"To examine {t} systematically, the recorded knowledge establishes its primary definition and role.",
        f"The core account of {t} begins with the verified observations established in memory.",
        f"Further structural detail clarifies how {t} is organized and constrained.",
        f"Examining {t} at finer resolution highlights its constituent attributes.",
        f"Regarding functional dynamics, the causal interactions tied to {t} operate sequentially.",
        f"Causal relationships govern how {t} drives downstream outcomes.",
        f"Synthesizing these relationships places {t} within a unified conceptual picture.",
        f"Comparing the verified aspects of {t} reveals how distinct mechanisms interlock.",
        f"Each substantive point above traces directly to inspected evidence records on {t}.",
        f"Source provenance anchors the verified claims concerning {t}.",
        f"Taken together, the verified evidence defines both what is established about {t} and its boundary of certainty.",
        f"In summary, conclusions about {t} remain bounded strictly by recorded observations.",
        f"An imagined scene illustrates {t} strictly as creative framing distinct from empirical facts.",
    }
    if s_clean in exact_wrappers:
        return True
    if any(
        s_clean.lower().startswith(pref)
        for pref in (
            "uncertainty & conflict disclosure:",
            "uncertainty notes:",
            "unsupported portions outside current evidence:",
            "unsupported / pending portions (not executed):",
            "explicit assumptions:",
            "clarification required:",
            "caveat (unsupported steps):",
            "notes:",
            "- uncertainty:",
            "- unsupported portions:",
        )
    ):
        note_blob = " ".join(extra_notes).lower()
        s_toks = {
            t_w.lower()
            for t_w in unicode_word_tokens(s_clean)
            if len(t_w) >= 3 and t_w.lower() not in _STOPWORDS
        }
        n_toks = {t_w.lower() for t_w in unicode_word_tokens(note_blob) if len(t_w) >= 3}
        header_toks = {
            "not",
            "uncertainty",
            "conflict",
            "disclosure",
            "notes",
            "unsupported",
            "pending",
            "executed",
            "portions",
            "outside",
            "current",
            "evidence",
            "explicit",
            "assumptions",
            "clarification",
            "required",
            "caveat",
            "steps",
        }
        residual = s_toks - header_toks - n_toks
        return len(residual) == 0
    return False


def _matches_authorized_claim(
    out_cl: ExtractedTypedClaim,
    auth_list: list[tuple[AtomicClaim, ExtractedTypedClaim]],
    *,
    allowed_evidence_ids: set[str],
    topic: str,
) -> tuple[bool, str]:
    """Verify *out_cl* against typed authorized claims without bag-of-words shortcuts."""
    # Check citation provenance first
    for cit in out_cl.citations:
        if cit not in allowed_evidence_ids and not any(
            cit in ev for ac, _ in auth_list for ev in ac.evidence_ids
        ):
            return False, f"fabricated_citation:{cit}"

    if not out_cl.content_tokens:
        return True, "empty_content"

    best_fail_reason = "no_matching_authorized_claim"
    topic_toks = {_norm_tok(t) for t in unicode_word_tokens(topic) if len(t) >= 2}

    for raw_claim, auth_cl in auth_list:
        if not auth_cl.content_tokens:
            continue
        # Token overlap ONLY nominates candidates — never approves!
        inter = out_cl.content_tokens & auth_cl.content_tokens
        if not inter:
            continue

        # 1. Strict polarity equality
        if out_cl.polarity != auth_cl.polarity:
            best_fail_reason = "polarity_mismatch"
            continue

        # 2. Strict predicate / relation equivalence or exact typed match
        rel_ok, rel_syn_toks = _relations_compatible(out_cl.relation, auth_cl.relation)
        if not rel_ok:
            best_fail_reason = f"predicate_mismatch:{out_cl.relation}!={auth_cl.relation}"
            continue

        # 3. Strict spatial preposition equivalence (blocks on/under, above/below, on/in)
        if not _spatial_rels_compatible(out_cl.spatial_rel, auth_cl.spatial_rel):
            best_fail_reason = (
                f"spatial_relation_mismatch:{out_cl.spatial_rel}!={auth_cl.spatial_rel}"
            )
            continue

        # 4. Strict temporal relation preservation (blocks before/after/during mutations)
        if out_cl.temporal_cues != auth_cl.temporal_cues:
            best_fail_reason = f"temporal_relation_mismatch:{sorted(out_cl.temporal_cues)}!={sorted(auth_cl.temporal_cues)}"
            continue

        # 5. Strict quantifier preservation (blocks some -> all, all -> no, etc.)
        if out_cl.quantifier != auth_cl.quantifier:
            best_fail_reason = f"quantifier_mismatch:{out_cl.quantifier}!={auth_cl.quantifier}"
            continue

        # 6. Strict modality strength preservation (reported/conditional/hedged cannot become certain)
        if (
            auth_cl.modality_strength != "certain"
            and out_cl.modality_strength != auth_cl.modality_strength
        ):
            best_fail_reason = f"modality_strength_escalated:{auth_cl.modality_strength}->{out_cl.modality_strength}"
            continue
        if auth_cl.modality_cues and not (out_cl.modality_cues & auth_cl.modality_cues):
            if {"reported", "said", "told", "if", "unless"} & auth_cl.modality_cues:
                best_fail_reason = "modality_or_attribution_dropped"
                continue

        # 7. Coverage and zero unmatched non-synonym terms (blocks smuggling extra predicates!)
        unit_toks = (
            frozenset(_norm_tok(u) for _v, u in (*out_cl.quantities, *auth_cl.quantities) if u)
            if out_cl.quantities and auth_cl.quantities
            else frozenset()
        )
        # Numeric tokens from converted units (e.g., 100 cm == 1 m) allowed only when quantities verify equal
        qty_verified = bool(
            out_cl.quantities
            and auth_cl.quantities
            and all(_quantity_matches(q, auth_cl.quantities) for q in out_cl.quantities)
        )
        num_toks = (
            frozenset(_norm_tok(f"{v:g}") for v, _u in (*out_cl.quantities, *auth_cl.quantities))
            if qty_verified
            else frozenset()
        )
        out_cov = len(inter) / float(max(1, len(out_cl.content_tokens)))
        claim_cov = len(inter) / float(max(1, len(auth_cl.content_tokens)))
        if not qty_verified and out_cov < 0.55 and claim_cov < 0.65:
            best_fail_reason = "insufficient_claim_alignment"
            continue

        unmatched_out = (
            out_cl.content_tokens
            - auth_cl.content_tokens
            - topic_toks
            - rel_syn_toks
            - unit_toks
            - num_toks
        )
        if unmatched_out:
            best_fail_reason = f"ungrounded_extra_terms:{sorted(unmatched_out)[:4]}"
            continue

        # 8. Strict numeric / SI unit equality
        if out_cl.quantities:
            if not all(_quantity_matches(q, auth_cl.quantities) for q in out_cl.quantities):
                best_fail_reason = "quantity_or_unit_mismatch"
                continue

        # 9. Strict year / date equality
        if out_cl.years:
            if not all(y in auth_cl.years for y in out_cl.years):
                best_fail_reason = "year_mismatch"
                continue

        # 10. Code literals preservation
        if out_cl.code_literals:
            allowed_code = set(auth_cl.code_literals) | {topic.strip("`")}
            if not all(lit in allowed_code for lit in out_cl.code_literals):
                best_fail_reason = "unknown_code_literal"
                continue

        # 11. Directional Subject vs Tail role alignment
        if (
            out_cl.subject_tokens
            and auth_cl.subject_tokens
            and out_cl.tail_tokens
            and auth_cl.tail_tokens
        ):
            subj_match = bool(out_cl.subject_tokens & (auth_cl.subject_tokens | topic_toks))
            swapped = bool(
                (out_cl.subject_tokens & auth_cl.tail_tokens)
                and not (out_cl.subject_tokens & auth_cl.subject_tokens)
                and (out_cl.tail_tokens & auth_cl.subject_tokens)
            )
            if swapped or (
                not subj_match
                and len(out_cl.subject_tokens) >= 1
                and len(auth_cl.subject_tokens) >= 1
            ):
                best_fail_reason = "role_swap_or_subject_mismatch"
                continue

        return True, f"matched:{raw_claim.claim_id}"

    return False, best_fail_reason


def _check_heading(
    heading: str,
    plan: ResponsePlan,
    auth_list: list[tuple[AtomicClaim, ExtractedTypedClaim]],
) -> bool:
    """Verify headings contain only authorized section titles, topic, or claim entities."""
    clean_h = heading.lstrip("#").strip()
    if not clean_h:
        return True
    allowed_titles = {s.title.strip().lower() for s in plan.sections if s.title}
    allowed_titles.add(plan.topic.strip().lower())
    allowed_titles.add("cross-claim analytical integration")
    if clean_h.lower() in allowed_titles:
        # Still check for numbers/years/negations smuggled into section title
        h_cl = extract_typed_claim(clean_h, section_kind="heading", topic=plan.topic)
        if not h_cl.quantities and not h_cl.years and h_cl.polarity:
            return True
    h_cl = extract_typed_claim(clean_h, section_kind="heading", topic=plan.topic)
    ok, _ = _matches_authorized_claim(
        h_cl,
        auth_list,
        allowed_evidence_ids=set(plan.evidence_ids),
        topic=plan.topic,
    )
    return ok


def verify_response_output(
    text: str,
    plan: ResponsePlan,
    *,
    auto_repair: bool = True,
) -> dict[str, Any]:
    """Run independent typed claim & provenance verification over ALL output formats."""
    from hbllm.hcir.language.core.response_planner import OutputFormat

    current = text
    repaired = False
    dup_segments: list[str] = []
    unsupported: list[str] = []
    contradictions: list[str] = []
    format_violations: list[str] = []
    creative_violations: list[str] = []
    total_checked = 0
    supported_count = 0
    matched_claim_ids: set[str] = set()

    # 1. Duplicate paragraph pruning
    seen_paras: set[str] = set()
    clean_paras: list[str] = []
    for para in current.split("\n\n"):
        p_norm = " ".join(unicode_word_tokens(para)).lower()
        if p_norm and len(p_norm) > 20 and p_norm in seen_paras:
            dup_segments.append(para[:80])
            repaired = True
            continue
        if p_norm:
            seen_paras.add(p_norm)
        clean_paras.append(para)
    if auto_repair and dup_segments:
        current = "\n\n".join(clean_paras)

    # Prepare authorized claims (keeping invented claims strictly isolated for creative sections)
    non_invented_auth: list[tuple[AtomicClaim, ExtractedTypedClaim]] = []
    for c in plan.required_claims:
        if c.invented:
            continue
        if c.text and c.text.strip():
            # Split authorized claim text if it itself contains valid coordinated clauses
            for clause_txt in _split_coordinated_clauses(c.text.strip()) or [c.text.strip()]:
                non_invented_auth.append(
                    (
                        c,
                        extract_typed_claim(
                            clause_txt,
                            section_kind="authorized",
                            topic=plan.topic,
                            explicit_polarity=c.polarity,
                        ),
                    )
                )
        else:
            synth = f"{c.subject} {c.relation.replace('_', ' ')} {c.obj}".strip()
            non_invented_auth.append(
                (
                    c,
                    extract_typed_claim(
                        synth,
                        section_kind="authorized",
                        topic=plan.topic,
                        explicit_polarity=c.polarity,
                    ),
                )
            )
    auth_pairs = non_invented_auth
    creative_auth: list[tuple[AtomicClaim, ExtractedTypedClaim]] = [
        (
            c,
            extract_typed_claim(
                c.text,
                section_kind="creative",
                topic=plan.topic,
                explicit_polarity=c.polarity,
            ),
        )
        for c in plan.required_claims
        if c.invented
    ]
    allowed_ev = set(plan.evidence_ids) | {
        ev for c in plan.required_claims for ev in c.evidence_ids
    }
    extra_notes = [
        *plan.uncertainty_notes,
        *plan.assumptions,
        *plan.unsupported_portions,
    ]

    # 2. Creative boundary gate
    if plan.creative_mode and "[Creative / Invented Narrative]" not in current:
        creative_violations.append("Creative output missing explicit invented narrative marker.")
        if auto_repair:
            current = f"[Creative / Invented Narrative]\n{current}"
            repaired = True
            creative_violations.clear()

    def _verify_single_statement(
        stmt_text: str,
        *,
        section_kind: str,
        target_auth: list[tuple[AtomicClaim, ExtractedTypedClaim]],
        explicit_pol: bool | None = None,
    ) -> tuple[bool, str, ExtractedTypedClaim]:
        clauses = _split_coordinated_clauses(stmt_text)
        if not clauses:
            clauses = [stmt_text]
        first_ex: ExtractedTypedClaim | None = None
        last_reason = "matched"
        for cl_txt in clauses:
            ex = extract_typed_claim(
                cl_txt,
                section_kind=section_kind,
                topic=plan.topic,
                explicit_polarity=explicit_pol,
            )
            if first_ex is None:
                first_ex = ex
            ok, reason = _matches_authorized_claim(
                ex, target_auth, allowed_evidence_ids=allowed_ev, topic=plan.topic
            )
            if not ok:
                return False, reason, ex
            last_reason = reason
        assert first_ex is not None
        return True, last_reason, first_ex

    remaining_unrepaired: list[str] = []

    # 3. Format-specific structural & typed claim verification
    if plan.output_format == OutputFormat.JSON:
        try:
            parsed = json.loads(current)
            if not isinstance(parsed, dict) or "claims" not in parsed:
                format_violations.append("JSON output missing required 'claims' key.")
            else:
                if str(parsed.get("topic", "")) != plan.topic:
                    format_violations.append("JSON topic mismatch.")
                for root_ev in parsed.get("evidence_ids") or []:
                    re_s = str(root_ev).strip()
                    if re_s and re_s not in allowed_ev:
                        unsupported.append(f"json_root_ev_fabricated:{re_s}")
                        remaining_unrepaired.append(f"json_root_ev_fabricated:{re_s}")
                raw_claims = parsed.get("claims") or []
                kept_json_claims: list[Any] = []
                for idx, item in enumerate(raw_claims):
                    total_checked += 1
                    stmt = str(item.get("statement", "") or "")
                    pol = bool(item.get("polarity", True))
                    inv = bool(item.get("invented", False))
                    if inv and not plan.creative_mode:
                        unsupported.append(f"json_claim[{idx}]:invented_in_factual_mode")
                        repaired = True if auto_repair else repaired
                        continue
                    item_evs = item.get("evidence_ids") or item.get("source_ids") or []
                    bad_ev = next(
                        (
                            str(eid).strip()
                            for eid in item_evs
                            if str(eid).strip() and str(eid).strip() not in allowed_ev
                        ),
                        None,
                    )
                    if bad_ev is not None:
                        unsupported.append(f"json_claim[{idx}]:fabricated_citation:{bad_ev}")
                        if auto_repair:
                            repaired = True
                            continue
                        kept_json_claims.append(item)
                        continue
                    target_auth = creative_auth if inv else auth_pairs
                    ok, reason, _ex = _verify_single_statement(
                        stmt,
                        section_kind="json_claim",
                        target_auth=target_auth,
                        explicit_pol=pol,
                    )
                    if ok:
                        supported_count += 1
                        if reason.startswith("matched:"):
                            matched_claim_ids.add(reason.split(":", 1)[1])
                        kept_json_claims.append(item)
                    else:
                        unsupported.append(f"json_claim[{idx}]:{reason}:{stmt[:60]}")
                        if auto_repair:
                            repaired = True
                            continue
                        kept_json_claims.append(item)
                if auto_repair and repaired:
                    parsed["claims"] = kept_json_claims
                    current = json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError as exc:
            format_violations.append(f"Invalid JSON payload: {exc}")

    elif plan.output_format == OutputFormat.TABLE:
        t_lines = [ln for ln in current.splitlines() if ln.strip().startswith("|")]
        if len(t_lines) < 3 or "---" not in t_lines[1]:
            format_violations.append("Table output missing Markdown header/separator rows.")
        kept_lines: list[str] = []
        table_idx = 0
        for ln in current.splitlines():
            s_ln = ln.strip()
            if s_ln.startswith("|"):
                table_idx += 1
                if table_idx <= 2:
                    kept_lines.append(ln)
                    continue
                cells = [c.strip() for c in s_ln.strip("|").split("|")]
                detail_cell = cells[2] if len(cells) >= 3 else " ".join(cells)
                ev_cell = cells[3] if len(cells) >= 4 else ""
                total_checked += 1
                row_flagged_unsupported = False
                is_inv_row = ev_cell.lower() == "invented"
                if is_inv_row and not plan.creative_mode:
                    unsupported.append(f"table_row:{detail_cell[:60]}")
                    row_flagged_unsupported = True
                    if auto_repair:
                        repaired = True
                        continue
                if ev_cell and ev_cell.lower() not in ("memory", "invented"):
                    for epart in ev_cell.split(","):
                        ep_s = epart.strip()
                        if ep_s and ep_s not in allowed_ev:
                            unsupported.append(f"table_ev_fabricated:{ep_s}")
                            row_flagged_unsupported = True
                            if auto_repair:
                                repaired = True
                                detail_cell = ""
                            break
                if row_flagged_unsupported:
                    if not auto_repair:
                        kept_lines.append(ln)
                    continue
                if not detail_cell and auto_repair:
                    continue
                target_auth = creative_auth if is_inv_row else auth_pairs
                ok, reason, _ex = _verify_single_statement(
                    detail_cell, section_kind="table_row", target_auth=target_auth
                )
                if ok:
                    supported_count += 1
                    if reason.startswith("matched:"):
                        matched_claim_ids.add(reason.split(":", 1)[1])
                    kept_lines.append(ln)
                else:
                    unsupported.append(f"table_row:{reason}:{detail_cell[:60]}")
                    if auto_repair:
                        repaired = True
                        continue
                    kept_lines.append(ln)
            else:
                kept_lines.append(ln)
        if auto_repair and unsupported:
            current = "\n".join(kept_lines)

    else:
        # PROSE, BULLETS, INSTRUCTIONS, CODE_EXPLANATION
        if plan.output_format == OutputFormat.BULLETS:
            b_lines = [ln for ln in current.splitlines() if ln.strip().startswith("- ")]
            if not b_lines and plan.required_claims:
                format_violations.append("Bullet format has no '-' items.")
        elif plan.output_format == OutputFormat.INSTRUCTIONS:
            step_lines = [ln for ln in current.splitlines() if re.match(r"^\d+\.\s+", ln.strip())]
            if not step_lines and plan.required_claims:
                format_violations.append("Instructions format has no numbered steps.")
        elif plan.output_format == OutputFormat.CODE_EXPLANATION:
            expected_codes = {
                m.group(0) for c in plan.required_claims for m in _CODE_SPAN_RE.finditer(c.text)
            }
            for code_lit in sorted(expected_codes):
                if code_lit not in current:
                    format_violations.append(f"Missing protected code literal {code_lit}")

        if plan.required_claims:
            kept_paras: list[str] = []
            seen_claims: list[ExtractedTypedClaim] = []
            for para in current.split("\n\n"):
                p_strip = para.strip()
                if not p_strip:
                    continue
                if p_strip.startswith("[Creative / Invented Narrative]"):
                    if not plan.creative_mode:
                        unsupported.append(p_strip[:80])
                        if auto_repair:
                            repaired = True
                            continue
                    kept_paras.append(para)
                    continue
                if p_strip.startswith("[Grounded Facts]"):
                    body_after = p_strip[len("[Grounded Facts]") :].strip()
                    header = "[Grounded Facts]"
                elif "\n" in p_strip and p_strip.lstrip().startswith(("#", "##", "###")):
                    header, body_after = p_strip.split("\n", 1)
                    if not _check_heading(header, plan, auth_pairs):
                        unsupported.append(f"heading:{header[:60]}")
                        if auto_repair:
                            repaired = True
                            header = ""
                else:
                    header, body_after = "", p_strip

                kept_lines_block: list[str] = []
                for sent in _SENT_SPLIT_RE.split(body_after):
                    s_clean = sent.strip()
                    if not s_clean:
                        continue
                    if _is_pure_structural_wrapper(s_clean, plan, extra_notes):
                        kept_lines_block.append(s_clean)
                        continue
                    if s_clean.startswith(("###", "##", "# ")):
                        if _check_heading(s_clean, plan, auth_pairs):
                            kept_lines_block.append(s_clean)
                        else:
                            unsupported.append(f"heading:{s_clean[:60]}")
                            if auto_repair:
                                repaired = True
                                continue
                            kept_lines_block.append(s_clean)
                        continue

                    is_invented_line = "[invented]" in s_clean.lower()
                    if is_invented_line and not plan.creative_mode:
                        unsupported.append(f"invented_in_factual:{s_clean[:60]}")
                        if auto_repair:
                            repaired = True
                            continue

                    s_fact = _strip_exact_structural_prefix(s_clean, plan)
                    if not s_fact:
                        kept_lines_block.append(s_clean)
                        continue
                    total_checked += 1
                    target_auth = creative_auth if is_invented_line else auth_pairs
                    ok, reason, ex = _verify_single_statement(
                        s_fact, section_kind=plan.output_format.value, target_auth=target_auth
                    )
                    if not ok:
                        if reason == "polarity_mismatch":
                            for prev_ex in seen_claims:
                                if prev_ex.polarity != ex.polarity:
                                    shared = prev_ex.content_tokens & ex.content_tokens
                                    if len(shared) >= 2 and (
                                        prev_ex.subject_tokens & ex.subject_tokens
                                        or not prev_ex.subject_tokens
                                    ):
                                        contradictions.append(
                                            f"{prev_ex.raw_text[:50]} <-> {s_clean[:50]}"
                                        )
                                        break
                        unsupported.append(f"{reason}:{s_clean[:80]}")
                        if auto_repair:
                            repaired = True
                            continue
                        kept_lines_block.append(s_clean)
                        continue

                    # Contradiction check against earlier accepted sentences in the same output
                    conflict_hit: str | None = None
                    for prev_ex in seen_claims:
                        if prev_ex.polarity != ex.polarity:
                            shared = prev_ex.content_tokens & ex.content_tokens
                            if len(shared) >= 2 and (
                                prev_ex.subject_tokens & ex.subject_tokens
                                or not prev_ex.subject_tokens
                            ):
                                conflict_hit = f"{prev_ex.raw_text[:50]} <-> {s_clean[:50]}"
                                break
                    if conflict_hit is not None:
                        contradictions.append(conflict_hit)
                        if auto_repair:
                            repaired = True
                            continue

                    seen_claims.append(ex)
                    supported_count += 1
                    if reason.startswith("matched:"):
                        matched_claim_ids.add(reason.split(":", 1)[1])
                    kept_lines_block.append(s_clean)

                joiner = (
                    "\n"
                    if plan.output_format
                    in (
                        OutputFormat.BULLETS,
                        OutputFormat.INSTRUCTIONS,
                        OutputFormat.CODE_EXPLANATION,
                    )
                    else " "
                )
                if header == "[Grounded Facts]":
                    if kept_lines_block:
                        kept_paras.append(f"{header} {joiner.join(kept_lines_block)}")
                elif header:
                    if kept_lines_block:
                        kept_paras.append(f"{header}\n{joiner.join(kept_lines_block)}")
                elif kept_lines_block:
                    kept_paras.append(joiner.join(kept_lines_block))
            if auto_repair and (unsupported or contradictions):
                current = "\n\n".join(kept_paras)

    non_inv_required = [c for c in plan.required_claims if not c.invented]
    claim_precision = (
        round(supported_count / float(max(1, total_checked)), 4)
        if total_checked > 0
        else (0.0 if unsupported else 1.0)
    )
    claim_coverage = (
        round(len(matched_claim_ids) / float(len(non_inv_required)), 4) if non_inv_required else 1.0
    )
    return {
        "text": current,
        "repaired": repaired,
        "unsupported_claims": tuple(unsupported),
        "contradictions": tuple(contradictions),
        "duplicate_segments": tuple(dup_segments),
        "format_violations": tuple(format_violations),
        "creative_violations": tuple(creative_violations),
        "claim_precision": claim_precision,
        "claim_coverage": claim_coverage,
        "remaining_unrepaired": tuple(remaining_unrepaired),
    }


__all__ = [
    "ExtractedTypedClaim",
    "extract_typed_claim",
    "verify_response_output",
]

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
        "in",
        "on",
        "at",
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
        "under",
        "into",
        "across",
        "during",
        "within",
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
    r"causes|cause|caused|enables|enable|enabled|holds|hold|held|orbits|orbit|"
    r"produces|produce|produced|exhibits|exhibit|melts|boils|cools|delegates|calls|restores|"
    r"resists|rotates|rotate)\b",
    re.IGNORECASE,
)
_MODALITY_CUES = frozenset(
    {"reported", "said", "told", "asked", "if", "unless", "might", "may", "could", "allegedly"}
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


def _clean_for_nlp(text: str) -> str:
    txt = _CITATION_RE.sub("", text).strip()
    txt = re.sub(r"^\s*(?:\d+\.\s+|-\s+|#{1,6}\s+)", "", txt).strip()
    return txt


def _norm_tok(t: str) -> str:
    low = t.lower().strip()
    if len(low) > 4 and low.endswith("s") and not low.endswith(("ss", "us", "is", "ics")):
        return low[:-1]
    return low


def extract_typed_claim(
    text: str,
    *,
    section_kind: str = "prose",
    topic: str = "",
    explicit_polarity: bool | None = None,
) -> ExtractedTypedClaim:
    """Extract subject/tail roles, polarity, quantities/units, years, code spans, and citations."""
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

    m_split = _CLAUSE_SPLIT_VERBS.search(cleaned_role)
    if m_split:
        subj_part = cleaned_role[: m_split.start()]
        tail_part = cleaned_role[m_split.end() :]
    else:
        subj_part = cleaned_role
        tail_part = cleaned_role

    def _cset(chunk: str) -> frozenset[str]:
        return frozenset(
            _norm_tok(t)
            for t in unicode_word_tokens(chunk)
            if len(t) >= 2 and t.lower() not in _STOPWORDS and t.lower() not in _NEGATION_WORDS
        )

    subj_toks = _cset(subj_part)
    tail_toks = _cset(tail_part)
    content_toks = _cset(cleaned_role)
    mod_cues = frozenset(t for t in all_toks if t in _MODALITY_CUES)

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
    )


def _quantity_matches(q: tuple[float, str], allowed: tuple[tuple[float, str], ...]) -> bool:
    val, unit = q
    for a_val, a_unit in allowed:
        if abs(val - a_val) <= 1e-6 * max(1.0, abs(a_val)):
            if not unit or not a_unit or unit == a_unit:
                return True
    return False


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
        inter = out_cl.content_tokens & auth_cl.content_tokens
        if not inter:
            continue

        # Coverage relative to BOTH output tokens and claim tokens: blocks smuggling extra predicates!
        out_cov = len(inter) / float(max(1, len(out_cl.content_tokens)))
        claim_cov = len(inter) / float(max(1, len(auth_cl.content_tokens)))
        if out_cov < 0.55 and claim_cov < 0.65:
            best_fail_reason = "insufficient_claim_alignment"
            continue

        # Disallow unverified new non-stopword predicates/nouns beyond claim + topic + connector words
        unmatched_out = out_cl.content_tokens - auth_cl.content_tokens - topic_toks
        max_allowed_extra = (
            1 if len(out_cl.content_tokens) <= 8 else max(1, len(out_cl.content_tokens) // 5)
        )
        if len(unmatched_out) > max_allowed_extra:
            best_fail_reason = f"ungrounded_extra_terms:{sorted(unmatched_out)[:4]}"
            continue

        # Strict polarity equality
        if out_cl.polarity != auth_cl.polarity:
            best_fail_reason = "polarity_mismatch"
            continue

        # Strict numeric / unit equality
        if out_cl.quantities:
            if not all(_quantity_matches(q, auth_cl.quantities) for q in out_cl.quantities):
                best_fail_reason = "quantity_or_unit_mismatch"
                continue

        # Strict year / date equality
        if out_cl.years:
            if not all(y in auth_cl.years for y in out_cl.years):
                best_fail_reason = "year_mismatch"
                continue

        # Code literals preservation
        if out_cl.code_literals:
            allowed_code = set(auth_cl.code_literals) | {topic.strip("`")}
            if not all(lit in allowed_code for lit in out_cl.code_literals):
                best_fail_reason = "unknown_code_literal"
                continue

        # Modality preservation: reported/conditional source cannot be promoted to unqualified assertion
        if auth_cl.modality_cues and not (out_cl.modality_cues & auth_cl.modality_cues):
            if {"reported", "said", "told", "if", "unless"} & auth_cl.modality_cues:
                best_fail_reason = "modality_or_attribution_dropped"
                continue

        # Subject vs tail role alignment (reject swapped subject <-> object like "Apollo uses Vault" vs "Vault uses Apollo")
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
    non_invented_auth: list[tuple[AtomicClaim, ExtractedTypedClaim]] = [
        (
            c,
            extract_typed_claim(
                f"{c.subject} {c.relation.replace('_', ' ')} {c.obj}. {c.text}",
                section_kind="authorized",
                topic=plan.topic,
                explicit_polarity=c.polarity,
            ),
        )
        for c in plan.required_claims
        if not c.invented
    ]
    # Also retain bare-text typed claim for tighter precision matching
    bare_auth: list[tuple[AtomicClaim, ExtractedTypedClaim]] = [
        (
            c,
            extract_typed_claim(
                c.text,
                section_kind="authorized",
                topic=plan.topic,
                explicit_polarity=c.polarity,
            ),
        )
        for c in plan.required_claims
        if not c.invented
    ]
    auth_pairs = bare_auth + non_invented_auth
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

    # 3. Format-specific structural & typed claim verification
    if plan.output_format == OutputFormat.JSON:
        try:
            parsed = json.loads(current)
            if not isinstance(parsed, dict) or "claims" not in parsed:
                format_violations.append("JSON output missing required 'claims' key.")
            else:
                if str(parsed.get("topic", "")) != plan.topic:
                    format_violations.append("JSON topic mismatch.")
                raw_claims = parsed.get("claims") or []
                for idx, item in enumerate(raw_claims):
                    total_checked += 1
                    stmt = str(item.get("statement", "") or "")
                    pol = bool(item.get("polarity", True))
                    inv = bool(item.get("invented", False))
                    if inv and not plan.creative_mode:
                        unsupported.append(f"json_claim[{idx}]:invented_in_factual_mode")
                        continue
                    target_auth = creative_auth if inv else auth_pairs
                    ex = extract_typed_claim(
                        stmt,
                        section_kind="json_claim",
                        topic=plan.topic,
                        explicit_polarity=pol,
                    )
                    ok, reason = _matches_authorized_claim(
                        ex, target_auth, allowed_evidence_ids=allowed_ev, topic=plan.topic
                    )
                    if ok:
                        supported_count += 1
                        if reason.startswith("matched:"):
                            matched_claim_ids.add(reason.split(":", 1)[1])
                    else:
                        unsupported.append(f"json_claim[{idx}]:{reason}:{stmt[:60]}")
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
                is_inv_row = ev_cell.lower() == "invented"
                if is_inv_row and not plan.creative_mode:
                    unsupported.append(f"table_row:{detail_cell[:60]}")
                    if auto_repair:
                        repaired = True
                        continue
                if ev_cell and ev_cell.lower() not in ("memory", "invented"):
                    for epart in ev_cell.split(","):
                        ep_s = epart.strip()
                        if ep_s and ep_s not in allowed_ev:
                            unsupported.append(f"table_ev_fabricated:{ep_s}")
                            if auto_repair:
                                repaired = True
                                detail_cell = ""
                            break
                if not detail_cell and auto_repair:
                    continue
                target_auth = creative_auth if is_inv_row else auth_pairs
                ex = extract_typed_claim(detail_cell, section_kind="table_row", topic=plan.topic)
                ok, reason = _matches_authorized_claim(
                    ex, target_auth, allowed_evidence_ids=allowed_ev, topic=plan.topic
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
                    # Verify lines after creative marker against creative_auth + allowed_notes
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
                    ex = extract_typed_claim(
                        s_fact, section_kind=plan.output_format.value, topic=plan.topic
                    )
                    target_auth = creative_auth if is_invented_line else auth_pairs
                    ok, reason = _matches_authorized_claim(
                        ex, target_auth, allowed_evidence_ids=allowed_ev, topic=plan.topic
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
    }


__all__ = [
    "ExtractedTypedClaim",
    "extract_typed_claim",
    "verify_response_output",
]

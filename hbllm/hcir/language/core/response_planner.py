"""Typed ResponsePlan, Multi-Modal Surface Realizer & Independent Verifier (LICC-024 / ADR 0021).

Separates cognitive content planning from surface realization and post-generation verification:
- Typed ``ResponsePlan`` contract with explicit claims, evidence/proof IDs, ordered sections,
  discourse relations, audience, output format, length bounds, uncertainty, and deterministic seed
- Multi-paragraph coherence & referring-expression continuity across 100 / 500 / 1,000 word budgets
- Deterministic formatters: ``prose``, ``bullets``, ``table``, ``json``, ``code_explanation``,
  and ``instructions``
- Output modes: ``grounded_answer``, ``explanation``, ``transformation``, ``document_draft``,
  ``creative`` (with strict invented-vs-factual labeling), ``clarification``, and ``tool_receipt``
- Multi-candidate constrained generation + deterministic ranker + independent ``ResponseVerifier``
  rejecting/repairing unsupported factual claims, non-local contradictions, duplicates, and format errors.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from hbllm.hcir.language.core.evidence_retrieval import unicode_word_tokens

if TYPE_CHECKING:
    from hbllm.hcir.language.core.evidence_retrieval import VerifiedEvidenceBundle

PLANNER_VERSION = "licc-d2-v1"
_CODE_SPAN_RE = re.compile(r"`[^`]+`")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PROSE_NEG_WORDS = frozenset(
    {"not", "no", "never", "cannot", "can't", "isn't", "doesn't", "without"}
)


class OutputMode(StrEnum):
    """Supported cognitive response modes."""

    GROUNDED_ANSWER = "grounded_answer"
    EXPLANATION = "explanation"
    TRANSFORMATION = "transformation"
    DOCUMENT_DRAFT = "document_draft"
    CREATIVE = "creative"
    CLARIFICATION = "clarification"
    TOOL_RECEIPT = "tool_receipt"


class OutputFormat(StrEnum):
    """Supported structured and prose realization formats."""

    PROSE = "prose"
    BULLETS = "bullets"
    TABLE = "table"
    JSON = "json"
    CODE_EXPLANATION = "code_explanation"
    INSTRUCTIONS = "instructions"


class TargetAudience(StrEnum):
    """Audience register presets guiding lexical register & framing."""

    GENERAL = "general"
    TECHNICAL = "technical"
    EXECUTIVE = "executive"
    CONCISE = "concise"


class DiscourseRelation(StrEnum):
    """Rhetorical relation assigned to each planned section."""

    INTRODUCTION = "introduction"
    ELABORATION = "elaboration"
    EVIDENCE = "evidence"
    CONTRAST = "contrast"
    CAUSATION = "causation"
    SEQUENCE = "sequence"
    SYNTHESIS = "synthesis"
    CONCLUSION = "conclusion"
    CREATIVE_SCENE = "creative_scene"
    CLARIFYING_QUESTION = "clarifying_question"
    RECEIPT_STATUS = "receipt_status"


@dataclass(frozen=True)
class AtomicClaim:
    """Single atomic proposition authorized to appear in a response."""

    claim_id: str
    subject: str
    relation: str
    obj: str
    text: str
    polarity: bool = True
    evidence_ids: tuple[str, ...] = ()
    proof_ids: tuple[str, ...] = ()
    confidence: float = 0.90
    grounded: bool = True
    invented: bool = False
    section_role: str = ""

    def normalized_key(self) -> tuple[str, str, str, bool]:
        return (
            self.subject.strip().lower(),
            self.relation.strip().lower(),
            self.obj.strip().lower(),
            bool(self.polarity),
        )


@dataclass(frozen=True)
class ResponseSection:
    """Ordered paragraph/section specification inside a ResponsePlan."""

    section_id: str
    title: str
    discourse_relation: DiscourseRelation
    claim_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()
    target_words: int = 80
    is_creative: bool = False


@dataclass(frozen=True)
class ResponsePlan:
    """Typed plan separating content selection from surface realization and verification."""

    plan_id: str
    mode: OutputMode
    output_format: OutputFormat
    language: str
    topic: str
    required_claims: tuple[AtomicClaim, ...]
    evidence_ids: tuple[str, ...]
    proof_ids: tuple[str, ...]
    sections: tuple[ResponseSection, ...]
    audience: TargetAudience = TargetAudience.GENERAL
    style: str = "expository"
    target_word_count: int = 120
    min_words: int = 10
    max_words: int = 1500
    uncertainty_notes: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    unsupported_portions: tuple[str, ...] = ()
    creative_mode: bool = False
    deterministic: bool = True
    seed: int = 42
    planner_version: str = PLANNER_VERSION


@dataclass(frozen=True)
class ResponseVerificationReport:
    """Independent post-realization verification findings and quality scores."""

    passed: bool
    repaired: bool
    unsupported_claims: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    duplicate_segments: tuple[str, ...] = ()
    format_violations: tuple[str, ...] = ()
    creative_labeling_violations: tuple[str, ...] = ()
    length_violations: tuple[str, ...] = ()
    claim_precision: float = 1.0
    constraint_satisfaction: float = 1.0
    claim_coverage: float = 1.0


@dataclass(frozen=True)
class RealizationOutput:
    """Final verified realization alongside its ResponsePlan, verification, and telemetry."""

    text: str
    plan: ResponsePlan
    verification: ResponseVerificationReport
    candidate_count: int
    selected_candidate_index: int
    selected_score: float
    seed: int
    planner_version: str = PLANNER_VERSION
    evidence_bundle: VerifiedEvidenceBundle | None = None


def _ensure_period(text: str) -> str:
    s = " ".join(text.split()).strip()
    if not s:
        return ""
    if s[-1] in ".!?":
        return s
    return f"{s}."


def _capitalize_first(text: str) -> str:
    s = text.strip()
    if not s:
        return ""
    return s[0].upper() + s[1:]


def _strip_leading_topic_pronoun(sentence: str, topic: str) -> str:
    """Replace repetitive sentence-initial subject copies with coherent anaphora."""
    clean_topic = " ".join(topic.split()).strip()
    if not clean_topic or len(clean_topic) < 2:
        return sentence
    low_s = sentence.lower()
    low_t = clean_topic.lower()
    prefixes = (f"the {low_t} ", f"{low_t} ")
    for pref in prefixes:
        if low_s.startswith(pref):
            rest = sentence[len(pref) :].lstrip()
            if rest:
                # Singular/plural pronoun choice heuristic
                is_plural = clean_topic.lower().endswith("s") and clean_topic.lower() not in (
                    "photosynthesis",
                    "analysis",
                    "hypothesis",
                    "physics",
                    "electronics",
                    "gas",
                )
                pron = "They" if is_plural else "It"
                if is_plural and rest.lower().startswith("is "):
                    rest = "are " + rest[3:]
                elif is_plural and rest.lower().startswith("causes "):
                    rest = "cause " + rest[7:]
                elif is_plural and rest.lower().startswith("enables "):
                    rest = "enable " + rest[8:]
                return f"{pron} {rest}"
    return sentence


class ContentPlanner:
    """Build a typed, deduplicated, conflict-checked ``ResponsePlan`` from claims & evidence."""

    def build_plan(
        self,
        *,
        topic: str,
        claims: Sequence[AtomicClaim],
        mode: OutputMode = OutputMode.EXPLANATION,
        output_format: OutputFormat = OutputFormat.PROSE,
        language: str = "en",
        audience: TargetAudience = TargetAudience.GENERAL,
        style: str = "expository",
        target_word_count: int = 120,
        min_words: int | None = None,
        max_words: int | None = None,
        uncertainty_notes: Sequence[str] = (),
        assumptions: Sequence[str] = (),
        unsupported_portions: Sequence[str] = (),
        proof_ids: Sequence[str] = (),
        creative_mode: bool | None = None,
        seed: int = 42,
    ) -> ResponsePlan:
        """Deduplicate claims, flag contradictions, allocate sections, and return ResponsePlan."""
        is_creative = bool(creative_mode) or mode == OutputMode.CREATIVE
        clean_topic = " ".join((topic or "topic").split()).strip()
        target_wc = max(15, int(target_word_count))
        eff_min = (
            int(min_words)
            if min_words is not None
            else (
                max(5, int(target_wc * (0.45 if is_creative else 0.70)))
                if output_format == OutputFormat.PROSE and target_wc >= 90
                else 1
            )
        )
        eff_max = (
            int(max_words)
            if max_words is not None
            else (
                max(eff_min + 20, int(target_wc * 1.45))
                if output_format == OutputFormat.PROSE
                else max(600, target_wc * 2)
            )
        )

        dedup_claims: list[AtomicClaim] = []
        seen_text: set[str] = set()
        seen_sr: dict[tuple[str, str], AtomicClaim] = {}
        conflicts: list[str] = list(uncertainty_notes)
        evidence_ids: list[str] = []

        # Order priority by foundational relation -> causation -> mechanism/sequence -> evidence
        rel_order = {
            "is_a": 0,
            "definition": 0,
            "identity": 0,
            "has_property": 1,
            "property": 1,
            "part_of": 1,
            "located_in": 1,
            "located_on": 1,
            "causes": 2,
            "enables": 2,
            "triggers": 2,
            "requires": 3,
            "step": 3,
            "comparison": 4,
            "contrast": 4,
            "span_evidence": 5,
        }

        sorted_in = sorted(
            claims,
            key=lambda c: (
                1 if c.invented else 0,
                rel_order.get(c.relation.lower(), 6),
                -c.confidence,
                c.claim_id,
            ),
        )

        for cl in sorted_in:
            norm_txt = " ".join(unicode_word_tokens(cl.text)).lower()
            if not norm_txt or norm_txt in seen_text:
                continue
            sr_key = (cl.subject.strip().lower(), cl.relation.strip().lower())
            prev = seen_sr.get(sr_key)
            if (
                prev is not None
                and not cl.invented
                and not prev.invented
                and (
                    prev.polarity != cl.polarity
                    or (
                        cl.relation.lower()
                        in ("is_a", "definition", "value", "timeout", "melting_point")
                        and prev.obj.strip().lower() != cl.obj.strip().lower()
                    )
                )
            ):
                # Record as conflict in uncertainty instead of injecting contradictory facts blindly
                conflicts.append(
                    f"Conflicting claim noted for ({cl.subject}, {cl.relation}): "
                    f"'{prev.text}' vs '{cl.text}'."
                )
                continue

            seen_text.add(norm_txt)
            seen_sr[sr_key] = cl
            dedup_claims.append(cl)
            for eid in cl.evidence_ids:
                if eid and eid not in evidence_ids:
                    evidence_ids.append(eid)

        # Partition claims across ordered ResponseSections
        grounded_claims = [c for c in dedup_claims if not c.invented]
        invented_claims = [c for c in dedup_claims if c.invented]

        sections: list[ResponseSection] = []
        if mode == OutputMode.CLARIFICATION:
            sections.append(
                ResponseSection(
                    section_id="sec_clarify",
                    title="Clarification Needed",
                    discourse_relation=DiscourseRelation.CLARIFYING_QUESTION,
                    claim_ids=tuple(c.claim_id for c in grounded_claims),
                    evidence_ids=tuple(evidence_ids),
                    target_words=target_wc,
                )
            )
        elif mode == OutputMode.TOOL_RECEIPT:
            sections.append(
                ResponseSection(
                    section_id="sec_receipt",
                    title="Execution Receipt",
                    discourse_relation=DiscourseRelation.RECEIPT_STATUS,
                    claim_ids=tuple(c.claim_id for c in grounded_claims),
                    evidence_ids=tuple(evidence_ids),
                    target_words=target_wc,
                )
            )
        elif output_format == OutputFormat.INSTRUCTIONS:
            sections.append(
                ResponseSection(
                    section_id="sec_steps",
                    title=f"Procedural Steps for {clean_topic}",
                    discourse_relation=DiscourseRelation.SEQUENCE,
                    claim_ids=tuple(c.claim_id for c in grounded_claims),
                    evidence_ids=tuple(evidence_ids),
                    target_words=target_wc,
                )
            )
        elif output_format == OutputFormat.CODE_EXPLANATION:
            mid = max(1, len(grounded_claims) // 2)
            sections.append(
                ResponseSection(
                    section_id="sec_code_overview",
                    title="Component Overview",
                    discourse_relation=DiscourseRelation.INTRODUCTION,
                    claim_ids=tuple(c.claim_id for c in grounded_claims[:mid]),
                    evidence_ids=tuple(evidence_ids),
                    target_words=max(40, target_wc // 2),
                )
            )
            sections.append(
                ResponseSection(
                    section_id="sec_code_flow",
                    title="Execution & Constraints",
                    discourse_relation=DiscourseRelation.ELABORATION,
                    claim_ids=tuple(c.claim_id for c in grounded_claims[mid:]),
                    evidence_ids=tuple(evidence_ids),
                    target_words=max(40, target_wc - max(40, target_wc // 2)),
                )
            )
        elif is_creative:
            if grounded_claims:
                sections.append(
                    ResponseSection(
                        section_id="sec_grounded_basis",
                        title="Grounded Facts",
                        discourse_relation=DiscourseRelation.EVIDENCE,
                        claim_ids=tuple(c.claim_id for c in grounded_claims),
                        evidence_ids=tuple(evidence_ids),
                        target_words=max(30, target_wc // 3),
                        is_creative=False,
                    )
                )
            sections.append(
                ResponseSection(
                    section_id="sec_creative_scene",
                    title="Creative / Invented Narrative",
                    discourse_relation=DiscourseRelation.CREATIVE_SCENE,
                    claim_ids=tuple(c.claim_id for c in invented_claims or grounded_claims),
                    evidence_ids=(),
                    target_words=max(45, (2 * target_wc) // 3),
                    is_creative=True,
                )
            )
        else:
            # Multi-section document planning scaled cleanly by word budget
            n_sections = 2 if target_wc <= 160 else (4 if target_wc <= 600 else 6)
            section_templates: list[tuple[str, DiscourseRelation]] = [
                (f"Overview of {clean_topic}", DiscourseRelation.INTRODUCTION),
                ("Core Characteristics & Structure", DiscourseRelation.ELABORATION),
                ("Causal Mechanisms & Interactions", DiscourseRelation.CAUSATION),
                ("Comparative Synthesis & Relationships", DiscourseRelation.SYNTHESIS),
                ("Supporting Evidence & Provenance", DiscourseRelation.EVIDENCE),
                ("Scope, Limitations & Concluding Notes", DiscourseRelation.CONCLUSION),
            ][:n_sections]
            per_sec_words = max(35, target_wc // len(section_templates))
            chunks: list[list[AtomicClaim]] = [[] for _ in section_templates]
            for idx, cl in enumerate(grounded_claims):
                chunks[idx % len(section_templates)].append(cl)
            # Ensure earlier key claims stay anchored without empty sections if any claims exist
            for s_idx, (s_title, d_rel) in enumerate(section_templates):
                sec_claims = chunks[s_idx] or (grounded_claims[:1] if s_idx == 0 else [])
                if not sec_claims:
                    continue
                sections.append(
                    ResponseSection(
                        section_id=f"sec_{s_idx + 1}",
                        title=s_title,
                        discourse_relation=d_rel,
                        claim_ids=tuple(c.claim_id for c in sec_claims),
                        evidence_ids=tuple(
                            dict.fromkeys(eid for c in sec_claims for eid in c.evidence_ids)
                        ),
                        target_words=per_sec_words,
                        is_creative=False,
                    )
                )

        claim_word_cap = max(5, sum(len(c.text.split()) for c in dedup_claims) // 2)
        eff_min = eff_min if min_words is not None else min(eff_min, claim_word_cap)
        return ResponsePlan(
            plan_id=f"plan_{uuid.uuid4().hex[:10]}",
            mode=mode,
            output_format=output_format,
            language=language,
            topic=clean_topic,
            required_claims=tuple(dedup_claims),
            evidence_ids=tuple(evidence_ids),
            proof_ids=tuple(str(p) for p in proof_ids if str(p).strip()),
            sections=tuple(sections),
            audience=audience,
            style=style,
            target_word_count=target_wc,
            min_words=eff_min,
            max_words=eff_max,
            uncertainty_notes=tuple(dict.fromkeys(conflicts)),
            assumptions=tuple(str(a).strip() for a in assumptions if str(a).strip()),
            unsupported_portions=tuple(
                str(u).strip() for u in unsupported_portions if str(u).strip()
            ),
            creative_mode=is_creative,
            deterministic=True,
            seed=int(seed),
            planner_version=PLANNER_VERSION,
        )


class SurfaceRealizer:
    """Realize a ``ResponsePlan`` into structured or long-form candidates constrained by plan."""

    def _audience_lead(self, plan: ResponsePlan, relation: DiscourseRelation, variant: int) -> str:
        t = plan.topic
        if relation == DiscourseRelation.INTRODUCTION:
            if plan.mode == OutputMode.TRANSFORMATION:
                if plan.style in ("concise", "brief", "executive"):
                    return f"Concise summary regarding {t}:"
                if plan.style == "formal":
                    return f"Formal restatement concerning {t}:"
                return f"Adapted exposition on {t}:"
            if plan.audience == TargetAudience.TECHNICAL:
                return (
                    f"Technical analysis of {t} centers on verified structural and operational properties."
                    if variant % 2 == 0
                    else f"From a systems specification perspective, {t} is defined by the following verified properties."
                )
            return (
                f"To examine {t} systematically, the recorded knowledge establishes its primary definition and role."
                if variant % 2 == 0
                else f"The core account of {t} begins with the verified observations established in memory."
            )
        if relation == DiscourseRelation.ELABORATION:
            return (
                f"Further structural detail clarifies how {t} is organized and constrained."
                if variant % 2 == 0
                else f"Examining {t} at finer resolution highlights its constituent attributes."
            )
        if relation == DiscourseRelation.CAUSATION:
            return (
                f"Regarding functional dynamics, the causal interactions tied to {t} operate sequentially."
                if variant % 2 == 0
                else f"Causal relationships govern how {t} drives downstream outcomes."
            )
        if relation == DiscourseRelation.SYNTHESIS:
            return (
                f"Synthesizing these relationships places {t} within a unified conceptual picture."
                if variant % 2 == 0
                else f"Comparing the verified aspects of {t} reveals how distinct mechanisms interlock."
            )
        if relation == DiscourseRelation.EVIDENCE:
            return (
                f"Each substantive point above traces directly to inspected evidence records on {t}."
                if variant % 2 == 0
                else f"Source provenance anchors the verified claims concerning {t}."
            )
        if relation == DiscourseRelation.CONCLUSION:
            return (
                f"Taken together, the verified evidence defines both what is established about {t} and its boundary of certainty."
                if variant % 2 == 0
                else f"In summary, conclusions about {t} remain bounded strictly by recorded observations."
            )
        return ""

    def _realize_claim_sentence(
        self,
        claim: AtomicClaim,
        *,
        topic: str,
        first_in_para: bool,
        style: str,
        include_citation: bool,
        variant: int,
    ) -> str:
        base = _ensure_period(_capitalize_first(claim.text))
        if not first_in_para:
            base = _strip_leading_topic_pronoun(base, topic)
        if style == "formal" and base.lower().startswith("it "):
            base = f"Specifically, {base[0].lower()}{base[1:]}"
        elif variant % 3 == 1 and not first_in_para and not claim.invented:
            if not base.startswith(("Specifically", "Moreover", "Additionally", "In turn")):
                base = f"Moreover, {base[0].lower()}{base[1:]}"
        if include_citation and claim.evidence_ids and not claim.invented:
            cit = f"[Source: {claim.evidence_ids[0]}]"
            if cit not in base and "[Source:" not in base:
                base = f"{base} {cit}"
        return base

    def realize_candidate(self, plan: ResponsePlan, *, variant: int = 0) -> str:
        """Render one deterministic candidate matching ``plan.output_format`` and ``plan.mode``."""
        claim_map = {c.claim_id: c for c in plan.required_claims}

        if plan.output_format == OutputFormat.JSON:
            payload = {
                "topic": plan.topic,
                "mode": plan.mode.value,
                "audience": plan.audience.value,
                "style": plan.style,
                "claims": [
                    {
                        "id": c.claim_id,
                        "subject": c.subject,
                        "relation": c.relation,
                        "object": c.obj,
                        "statement": _ensure_period(c.text),
                        "polarity": c.polarity,
                        "grounded": c.grounded,
                        "invented": c.invented,
                        "evidence_ids": list(c.evidence_ids),
                        "confidence": round(c.confidence, 4),
                    }
                    for c in plan.required_claims
                ],
                "sections": [
                    {
                        "id": s.section_id,
                        "title": s.title,
                        "discourse_relation": s.discourse_relation.value,
                        "claim_ids": list(s.claim_ids),
                        "is_creative": s.is_creative,
                    }
                    for s in plan.sections
                ],
                "evidence_ids": list(plan.evidence_ids),
                "proof_ids": list(plan.proof_ids),
                "uncertainty": list(plan.uncertainty_notes),
                "assumptions": list(plan.assumptions),
                "unsupported_portions": list(plan.unsupported_portions),
                "seed": plan.seed,
                "planner_version": plan.planner_version,
            }
            return json.dumps(payload, indent=2, ensure_ascii=False)

        if plan.output_format == OutputFormat.TABLE:
            lines = [
                "| Subject | Relation | Statement / Detail | Evidence |",
                "| --- | --- | --- | --- |",
            ]
            for c in plan.required_claims:
                ev = (
                    ", ".join(c.evidence_ids)
                    if c.evidence_ids
                    else ("invented" if c.invented else "memory")
                )
                s_cell = (c.subject or plan.topic).replace("|", "/")
                r_cell = (c.relation or "statement").replace("|", "/")
                t_cell = _ensure_period(c.text).replace("|", "/")
                lines.append(f"| {s_cell} | {r_cell} | {t_cell} | {ev} |")
            if plan.uncertainty_notes:
                lines.append("")
                lines.append("Uncertainty notes: " + " ".join(plan.uncertainty_notes))
            return "\n".join(lines)

        if plan.output_format == OutputFormat.BULLETS:
            bullet_lines: list[str] = []
            if plan.creative_mode:
                grounded = [cl for cl in plan.required_claims if not cl.invented]
                invented = [cl for cl in plan.required_claims if cl.invented]
                if grounded:
                    bullet_lines.append("[Grounded Facts]")
                    for cl in grounded:
                        cit = f" [Source: {', '.join(cl.evidence_ids)}]" if cl.evidence_ids else ""
                        bullet_lines.append(f"- {_ensure_period(_capitalize_first(cl.text))}{cit}")
                if invented:
                    bullet_lines.append("[Creative / Invented Narrative]")
                    for cl in invented:
                        bullet_lines.append(
                            f"- [Invented] {_ensure_period(_capitalize_first(cl.text))}"
                        )
            else:
                bullet_lines.append(f"{plan.topic}:")
                for cl in plan.required_claims:
                    cit = f" [Source: {', '.join(cl.evidence_ids)}]" if cl.evidence_ids else ""
                    bullet_lines.append(f"- {_ensure_period(_capitalize_first(cl.text))}{cit}")
            if plan.uncertainty_notes:
                bullet_lines.append(f"- Uncertainty: {' '.join(plan.uncertainty_notes)}")
            if plan.unsupported_portions:
                bullet_lines.append(
                    f"- Unsupported portions: {', '.join(plan.unsupported_portions)}"
                )
            return "\n".join(bullet_lines)

        if plan.output_format == OutputFormat.INSTRUCTIONS:
            lines = [f"Procedure for {plan.topic}:"]
            for idx, c in enumerate(plan.required_claims, 1):
                cit = f" [Source: {', '.join(c.evidence_ids)}]" if c.evidence_ids else ""
                lines.append(f"{idx}. {_ensure_period(_capitalize_first(c.text))}{cit}")
            if plan.unsupported_portions:
                lines.append(f"Caveat (unsupported steps): {', '.join(plan.unsupported_portions)}.")
            return "\n".join(lines)

        if plan.output_format == OutputFormat.CODE_EXPLANATION:
            parts: list[str] = [f"Code explanation for `{plan.topic}`:"]
            for sec in plan.sections:
                sec_lines: list[str] = [f"## {sec.title}"]
                for idx, cid in enumerate(sec.claim_ids, 1):
                    item_cl = claim_map.get(cid)
                    if item_cl is not None:
                        cit = (
                            f" [Source: {', '.join(item_cl.evidence_ids)}]"
                            if item_cl.evidence_ids
                            else ""
                        )
                        sec_lines.append(
                            f"{idx}. {_ensure_period(_capitalize_first(item_cl.text))}{cit}"
                        )
                parts.append("\n".join(sec_lines))
            if plan.uncertainty_notes:
                parts.append("Notes: " + " ".join(plan.uncertainty_notes))
            return "\n\n".join(parts)

        # Default PROSE mode (including TRANSFORMATION, CREATIVE, DOCUMENT_DRAFT, EXPLANATION)
        if plan.mode == OutputMode.CLARIFICATION:
            known_txt = " ".join(
                _ensure_period(_capitalize_first(c.text)) for c in plan.required_claims[:2]
            )
            q = (
                plan.unsupported_portions[0]
                if plan.unsupported_portions
                else f"Which specific aspect or constraint of {plan.topic} should be prioritized?"
            )
            return f"{known_txt} Clarification required: {q}".strip()

        if plan.mode == OutputMode.TOOL_RECEIPT:
            stmt = " ".join(_ensure_period(_capitalize_first(c.text)) for c in plan.required_claims)
            if plan.unsupported_portions:
                stmt = (
                    f"{stmt} Unsupported / pending portions (not executed): "
                    f"{'; '.join(plan.unsupported_portions)}."
                ).strip()
            return stmt or f"Tool receipt recorded for {plan.topic}."

        paragraphs: list[str] = []
        used_claim_sentences: set[str] = set()

        for sec in plan.sections:
            if (
                sec.is_creative
                or plan.creative_mode
                and sec.discourse_relation == DiscourseRelation.CREATIVE_SCENE
            ):
                scene_lines: list[str] = ["[Creative / Invented Narrative]"]
                for idx, cid in enumerate(sec.claim_ids):
                    scene_cl = claim_map.get(cid)
                    if scene_cl is None:
                        continue
                    s_txt = _ensure_period(_capitalize_first(scene_cl.text))
                    if idx == 0:
                        scene_lines.append(
                            f"Imagine observing {plan.topic} unfold directly: {s_txt}"
                        )
                    else:
                        scene_lines.append(_strip_leading_topic_pronoun(s_txt, plan.topic))
                if len(scene_lines) == 1:
                    scene_lines.append(
                        f"An imagined scene illustrates {plan.topic} strictly as creative framing distinct from empirical facts."
                    )
                paragraphs.append(" ".join(scene_lines))
                continue

            sec_sentences: list[str] = []
            show_heading = plan.target_word_count >= 240 or len(plan.sections) >= 4
            lead = self._audience_lead(plan, sec.discourse_relation, variant)
            if lead and (
                plan.target_word_count >= 180
                or sec.discourse_relation == DiscourseRelation.INTRODUCTION
            ):
                if (
                    plan.mode != OutputMode.CREATIVE
                    or sec.discourse_relation != DiscourseRelation.INTRODUCTION
                ):
                    sec_sentences.append(lead)

            first_in_para = not any(plan.topic.lower() in s.lower() for s in sec_sentences)
            for cid in sec.claim_ids:
                sec_cl = claim_map.get(cid)
                if sec_cl is None:
                    continue
                sent = self._realize_claim_sentence(
                    sec_cl,
                    topic=plan.topic,
                    first_in_para=first_in_para,
                    style=plan.style,
                    include_citation=plan.target_word_count >= 150,
                    variant=variant,
                )
                norm_key = " ".join(unicode_word_tokens(sent)).lower()
                if norm_key in used_claim_sentences and plan.target_word_count < 240:
                    continue
                used_claim_sentences.add(norm_key)
                sec_sentences.append(sent)
                first_in_para = False

            if sec.discourse_relation == DiscourseRelation.EVIDENCE and plan.creative_mode:
                paragraphs.append("[Grounded Facts] " + " ".join(sec_sentences))
            elif show_heading and sec.title:
                paragraphs.append(f"### {sec.title}\n" + " ".join(sec_sentences))
            elif sec_sentences:
                paragraphs.append(" ".join(sec_sentences))

        if plan.uncertainty_notes:
            paragraphs.append(
                "Uncertainty & conflict disclosure: " + " ".join(plan.uncertainty_notes)
            )
        if plan.unsupported_portions:
            paragraphs.append(
                "Unsupported portions outside current evidence: "
                + "; ".join(plan.unsupported_portions)
                + "."
            )
        if plan.assumptions:
            paragraphs.append("Explicit assumptions: " + "; ".join(plan.assumptions) + ".")

        if plan.evidence_ids:
            paragraphs.append(f"[Grounded in: {', '.join(plan.evidence_ids)}]")

        return "\n\n".join(p for p in paragraphs if p.strip())


class ResponseVerifier:
    """Independent typed post-realization verifier checking claims, conflicts, duplicates & formats."""

    def verify(
        self, text: str, plan: ResponsePlan, *, auto_repair: bool = True
    ) -> tuple[str, ResponseVerificationReport]:
        """Verify candidate text against ``ResponsePlan`` using typed claim & provenance extraction."""
        from hbllm.hcir.language.core.claim_verifier import verify_response_output

        res = verify_response_output(text, plan, auto_repair=auto_repair)
        current = str(res["text"])
        unsupported = list(res["unsupported_claims"])
        contradictions = list(res["contradictions"])
        dup_segments = list(res["duplicate_segments"])
        format_violations = list(res["format_violations"])
        creative_violations = list(res["creative_violations"])
        repaired_flag = bool(res["repaired"])
        claim_prec = float(res["claim_precision"])
        claim_cov = float(res["claim_coverage"])
        remaining_unrepaired = list(res.get("remaining_unrepaired") or ())
        if auto_repair and (repaired_flag or unsupported or contradictions):
            post_res = verify_response_output(current, plan, auto_repair=False)
            remaining_unrepaired.extend(post_res["unsupported_claims"])
            remaining_unrepaired.extend(post_res["contradictions"])
            remaining_unrepaired.extend(post_res["format_violations"])
            remaining_unrepaired = list(dict.fromkeys(remaining_unrepaired))
            claim_cov = float(post_res["claim_coverage"])
            claim_prec = float(post_res["claim_precision"])
            format_violations = list(post_res["format_violations"])
            creative_violations = list(post_res["creative_violations"])
            post_contradictions = list(post_res["contradictions"])
        else:
            post_contradictions = contradictions

        # Length bounds check: enforce max_words strictly; enforce min_words only up to claim capacity (no fake padding)
        length_violations: list[str] = []
        wc = len(current.split())
        if plan.output_format == OutputFormat.PROSE and plan.mode not in (
            OutputMode.CLARIFICATION,
            OutputMode.TOOL_RECEIPT,
        ):
            if wc < plan.min_words and plan.required_claims:
                length_violations.append(f"Word count {wc} below min_words={plan.min_words}")
            if wc > plan.max_words:
                length_violations.append(f"Word count {wc} exceeds max_words={plan.max_words}")

        checks_total = 5
        eff_unsupported = remaining_unrepaired if auto_repair else unsupported
        eff_contradictions = post_contradictions if auto_repair else contradictions
        failed_dims = sum(
            bool(x)
            for x in (
                eff_unsupported,
                eff_contradictions,
                format_violations,
                creative_violations,
                length_violations,
            )
        )
        constraint_sat = max(0.0, (checks_total - failed_dims) / float(checks_total))
        passed = not (
            format_violations
            or creative_violations
            or length_violations
            or eff_unsupported
            or eff_contradictions
            or (bool(plan.required_claims) and claim_cov <= 0.0 and claim_prec <= 0.0)
        )
        return current, ResponseVerificationReport(
            passed=passed,
            repaired=repaired_flag,
            unsupported_claims=tuple(unsupported),
            contradictions=tuple(contradictions),
            duplicate_segments=tuple(dup_segments),
            format_violations=tuple(format_violations),
            creative_labeling_violations=tuple(creative_violations),
            length_violations=tuple(length_violations),
            claim_precision=claim_prec,
            constraint_satisfaction=round(constraint_sat, 4),
            claim_coverage=claim_cov,
        )


class ResponsePlanner:
    """High-level coordinator generating, ranking, and verifying multi-candidate outputs."""

    def __init__(self) -> None:
        self.content_planner = ContentPlanner()
        self.realizer = SurfaceRealizer()
        self.verifier = ResponseVerifier()

    def _score_candidate(
        self,
        text: str,
        plan: ResponsePlan,
        report: ResponseVerificationReport,
    ) -> float:
        wc = max(1, len(text.split()))
        if plan.output_format == OutputFormat.PROSE and plan.target_word_count > 0:
            len_err = abs(wc - plan.target_word_count) / float(max(plan.target_word_count, 1))
            len_score = max(0.0, 1.0 - min(1.0, len_err))
        else:
            len_score = 1.0
        toks = [t.lower() for t in unicode_word_tokens(text)]
        diversity = len(set(toks)) / float(max(1, len(toks))) if toks else 0.0
        base = (
            0.40 * report.constraint_satisfaction
            + 0.30 * report.claim_precision
            + 0.20 * len_score
            + 0.10 * diversity
        )
        return round(base if report.passed else base * 0.5, 4)

    def generate(
        self,
        *,
        topic: str,
        claims: Sequence[AtomicClaim],
        mode: OutputMode = OutputMode.EXPLANATION,
        output_format: OutputFormat = OutputFormat.PROSE,
        language: str = "en",
        audience: TargetAudience = TargetAudience.GENERAL,
        style: str = "expository",
        target_word_count: int = 120,
        min_words: int | None = None,
        max_words: int | None = None,
        uncertainty_notes: Sequence[str] = (),
        assumptions: Sequence[str] = (),
        unsupported_portions: Sequence[str] = (),
        proof_ids: Sequence[str] = (),
        creative_mode: bool | None = None,
        seed: int = 42,
        num_candidates: int = 3,
        evidence_bundle: VerifiedEvidenceBundle | None = None,
    ) -> RealizationOutput:
        """Build ResponsePlan, realize multiple candidates, verify, and select best output."""
        plan = self.content_planner.build_plan(
            topic=topic,
            claims=claims,
            mode=mode,
            output_format=output_format,
            language=language,
            audience=audience,
            style=style,
            target_word_count=target_word_count,
            min_words=min_words,
            max_words=max_words,
            uncertainty_notes=uncertainty_notes,
            assumptions=assumptions,
            unsupported_portions=unsupported_portions,
            proof_ids=proof_ids,
            creative_mode=creative_mode,
            seed=seed,
        )

        count = max(1, int(num_candidates))
        best_idx = 0
        best_score = -1.0
        best_text = ""
        best_report: ResponseVerificationReport | None = None

        for idx in range(count):
            variant = (int(seed) + idx) % 6
            cand_raw = self.realizer.realize_candidate(plan, variant=variant)
            cand_verified, report = self.verifier.verify(cand_raw, plan, auto_repair=True)
            score = self._score_candidate(cand_verified, plan, report)
            if score > best_score:
                best_score = score
                best_idx = idx
                best_text = cand_verified
                best_report = report

        assert best_report is not None
        return RealizationOutput(
            text=best_text,
            plan=plan,
            verification=best_report,
            candidate_count=count,
            selected_candidate_index=best_idx,
            selected_score=best_score,
            seed=int(seed),
            planner_version=PLANNER_VERSION,
            evidence_bundle=evidence_bundle,
        )


def typed_conclusions_to_response_plan(
    conclusions: Sequence[Any],
    *,
    topic: str = "reasoning",
    language: str = "en",
    output_format: OutputFormat = OutputFormat.PROSE,
    mode: OutputMode = OutputMode.GROUNDED_ANSWER,
) -> ResponsePlan:
    """Compile verified ``TypedConclusion`` outputs into a grounded ``ResponsePlan``."""
    claims: list[AtomicClaim] = []
    ev_ids: list[str] = []
    proof_ids_all: list[str] = []
    uncertainty_notes: list[str] = []
    for idx, tc in enumerate(conclusions):
        ident = tc.identity
        subj = str(getattr(ident, "subject", "") or "entity").strip()
        pred = str(getattr(ident, "predicate", "") or "holds").strip()
        obj = str(getattr(ident, "object_value", "") or "").strip()
        pol = bool(getattr(ident, "polarity", True))
        tv = str(
            getattr(getattr(tc, "truth_value", ""), "value", getattr(tc, "truth_value", ""))
        ).lower()
        kind = str(getattr(getattr(tc, "kind", ""), "value", getattr(tc, "kind", ""))).lower()
        tc_ev = tuple(str(e) for e in (getattr(tc, "evidence_ids", ()) or ()) if str(e).strip())
        tc_proofs = tuple(
            dict.fromkeys(
                str(d)
                for d in (
                    *(getattr(tc, "derivation_ids", ()) or ()),
                    *(getattr(tc, "proof_ids", ()) or ()),
                )
                if str(d).strip()
            )
        )
        ev_ids.extend(tc_ev)
        proof_ids_all.extend(tc_proofs)
        is_unverified_or_conflict = tv in ("unknown", "conflicted") or kind in (
            "hypothesis",
            "analogical_proposal",
            "intervention_outcome",
            "conflict_record",
        )
        if tv == "conflicted" or kind == "conflict_record":
            text = f"Conflicting evidence on {subj} {pred} {obj}".strip() + "."
            uncertainty_notes.append(f"Conflicted proposition on {subj} {pred}")
        elif tv == "unknown" or kind in (
            "hypothesis",
            "analogical_proposal",
            "intervention_outcome",
        ):
            text = f"Hypothetical/unverified: {subj} {pred} {obj}".strip() + "."
            uncertainty_notes.append(f"Unverified {kind}: {subj} {pred}")
        elif not pol or tv == "false":
            text = f"{subj} is not {obj} ({pred})".strip() + "."
        else:
            text = f"{subj} {pred.replace('_', ' ')} {obj}".strip() + "."
        cid = f"tc_{idx}"
        claims.append(
            AtomicClaim(
                claim_id=cid,
                subject=subj,
                relation=pred,
                obj=obj,
                text=text,
                polarity=pol,
                evidence_ids=tc_ev,
                proof_ids=tc_proofs,
                confidence=float(getattr(tc, "confidence", 0.5)),
                grounded=(
                    not is_unverified_or_conflict and tv in ("true", "false") and bool(tc_ev)
                ),
                invented=False,
            )
        )
    ev_unique = tuple(dict.fromkeys(ev_ids))
    proof_unique = tuple(dict.fromkeys(proof_ids_all))
    sec = ResponseSection(
        section_id="sec_reasoning",
        title="Reasoning Summary",
        discourse_relation=DiscourseRelation.CONCLUSION,
        claim_ids=tuple(c.claim_id for c in claims),
        evidence_ids=ev_unique,
        target_words=max(20, len(claims) * 20),
    )
    return ResponsePlan(
        plan_id=f"plan_tc_{uuid.uuid4().hex[:8]}",
        mode=mode,
        output_format=output_format,
        language=language,
        topic=topic,
        required_claims=tuple(claims),
        evidence_ids=ev_unique,
        proof_ids=proof_unique,
        sections=(sec,) if claims else (),
        uncertainty_notes=tuple(dict.fromkeys(uncertainty_notes)),
    )


__all__ = [
    "AtomicClaim",
    "ContentPlanner",
    "DiscourseRelation",
    "OutputFormat",
    "OutputMode",
    "PLANNER_VERSION",
    "RealizationOutput",
    "ResponsePlan",
    "ResponsePlanner",
    "ResponseSection",
    "ResponseVerificationReport",
    "ResponseVerifier",
    "SurfaceRealizer",
    "TargetAudience",
    "typed_conclusions_to_response_plan",
]

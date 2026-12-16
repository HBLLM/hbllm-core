"""Self-Evolving Homoiconic Language Synthesis (Phase 1, zero LLMs).

Mines recurring realization templates and paragraph-level discourse arcs directly
from ingested corpora, storing them as versioned homoiconic ``ConstructionNode``s
and executable ISA v2 ``SkillNode``s inside ``TieredWorkspace.persistent``.

Learned language nodes carry Beta posterior parameters ``(alpha, beta)`` updated
transactionally via ``record_feedback(...)`` so HBLLM continuously evolves how it
synthesizes prose without hardcoded template functions.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ConstructionNode, NodeLifecycle, SkillNode
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.skills.library_learner import LibraryLearner, sanitize_stream_for_cross_seed
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import EpistemicModality, KnowledgeUsage, Provenance, Scope

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://|\b[a-z0-9-]+\.(?:com|org|net|edu|nu|io|gov)\b", re.IGNORECASE)
_BAD_SYNTAX_CHARS = ":;\"()[].,?!0123456789“”‘’'-"
_NEGATION_TOKENS = frozenset({"no", "not", "never", "neither", "nor"})
_VALID_RELATION_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_FUNCTIONAL_POS_VALUES = frozenset({"verb", "aux", "det", "prep", "adv", "conj"})
_NON_PREDICATE_POS = frozenset({"aux", "prep", "det", "conj", "pron"})


def _is_valid_open_relation(rel: str, morph: Any) -> bool:
    """Validate an open relation syntactically and morphologically (no closed whitelist)."""
    norm = rel.strip().lower()
    if not norm or norm.startswith("not_") or not _VALID_RELATION_RE.match(norm):
        return False
    if "_" in norm:
        return True
    mt = morph.analyze(norm, _allow_fuzzy=False)
    pos = str(getattr(mt.pos, "value", mt.pos))
    return pos not in _NON_PREDICATE_POS


def _build_level1_relation_skill(rel: str, *, language: str, node_scope: Scope) -> SkillNode:
    """Create a minimal Level-1 realization ``SkillNode`` so higher skills compose via CALL."""
    digest = hashlib.sha256(f"{language}:l1:{rel}".encode()).hexdigest()[:8]
    stream = InstructionStream(
        author="language_synthesis_evolution",
        description=f"Level-1 realize skill for {rel}",
        instructions=[
            Instruction(
                opcode=Opcode.UNIFY,
                cost_estimate=5,
                params={
                    "pattern": {"relation": rel, "subject": "?subj", "object": "?obj"},
                    "bind": "$r0",
                },
            ),
            Instruction(
                opcode=Opcode.CALL,
                cost_estimate=10,
                params={
                    "goal_pattern": {
                        "intent": "realize",
                        "relation": rel,
                        "subject": "?subj",
                        "object": "?obj",
                    },
                    "bind": "$r0",
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    return SkillNode(
        id=f"skill_lang_l1_{rel}",
        skill_name=f"realize_{rel}",
        description=f"Level-1 relation realization skill ({rel}, {digest})",
        parameters=[
            {"name": "subj", "role": "subject", "required": True, "default": None},
            {"name": "obj", "role": "object", "required": True, "default": None},
        ],
        bytecode_stream=stream.model_dump(),
        alpha_success=3.0,
        beta_failure=1.0,
        success_rate=0.75,
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by="language_synthesis_evolution"),
        scope=node_scope,
        properties={"hierarchy_level": 1, "relation": rel},
        tags=["language_l1_skill", rel],
    )


@dataclass(frozen=True)
class SynthesisEvolutionStats:
    """Counts of constructions and discourse skills mined and committed in one pass."""

    constructions_mined: int = 0
    constructions_committed: int = 0
    skills_evolved: int = 0
    skills_committed: int = 0


def _compile_term_pattern(term: str) -> re.Pattern[str] | None:
    tokens = [re.escape(t) for t in term.replace("_", " ").strip().split() if t]
    if not tokens:
        return None
    joined = r"[\s_-]+".join(tokens)
    return re.compile(rf"(?<![a-zA-Z0-9]){joined}(?![a-zA-Z0-9])", re.IGNORECASE)


def _is_functional_middle_token(token: str, morph: Any) -> bool:
    if not token or token[0].isupper() or token.lower() in _NEGATION_TOKENS:
        return False
    if any(ch in token for ch in _BAD_SYNTAX_CHARS):
        return False
    mt = morph.analyze(token.lower(), _allow_fuzzy=False)
    if str(getattr(mt.pos, "value", mt.pos)) in _FUNCTIONAL_POS_VALUES:
        return True
    alt_vals = {p.strip() for p in str(mt.features.get("alt_pos", "")).split(",") if p.strip()}
    return bool(alt_vals & _FUNCTIONAL_POS_VALUES)


def _abstract_sentence_template(
    sentence: str,
    subject: str,
    obj: str,
    *,
    morph: Any | None = None,
) -> str | None:
    """Anti-unify a grounded corpus clause into a clean ``{?subj}/{?obj}`` realization template."""
    clean = _WS_RE.sub(" ", sentence).strip()
    if len(clean) < 16 or len(clean) > 220 or _URL_RE.search(clean):
        return None

    pat_subj = _compile_term_pattern(subject)
    pat_obj = _compile_term_pattern(obj)
    if pat_subj is None or pat_obj is None:
        return None

    m_s = pat_subj.search(clean)
    m_o = pat_obj.search(clean)
    if m_s is None or m_o is None:
        return None

    # Enforce subject-before-object clause with concise functional connector (zero topical leakage)
    if m_s.end() > m_o.start():
        return None

    if morph is None:
        from hbllm.hcir.language.english.morphology import EnglishMorphology

        morph = EnglishMorphology()

    lead = clean[: m_s.start()].strip()
    lead_words = lead.split()
    if len(lead_words) > 1 or any(ch in lead for ch in ":;\"()[]0123456789“”‘’'-"):
        return None

    prefix = ""
    if lead:
        lead_tok = lead.rstrip(",").lower()
        if lead_tok not in {"the", "a", "an"}:
            lt = morph.analyze(lead_tok, _allow_fuzzy=False)
            if str(getattr(lt.pos, "value", lt.pos)) != "adv":
                return None
            prefix = f"{lead} "

    middle = clean[m_s.end() : m_o.start()]
    mid_words = middle.strip().split()
    if not (1 <= len(mid_words) <= 6):
        return None
    if any(ch in middle for ch in _BAD_SYNTAX_CHARS):
        return None
    if not all(_is_functional_middle_token(w, morph) for w in mid_words):
        return None

    templated = f"{prefix}{{?subj}}{middle}{{?obj}}."
    return templated


def _build_construction_bytecode(relation: str, template: str) -> InstructionStream:
    """Build a minimal ISA v2 ``InstructionStream`` unifying a relation with a template."""
    return InstructionStream(
        author="language_synthesis_evolution",
        instructions=[
            Instruction(
                opcode=Opcode.UNIFY,
                params={
                    "pattern": {"relation": relation, "subject": "?subj", "object": "?obj"},
                    "bind_all": "$r0",
                },
            ),
            Instruction(
                opcode=Opcode.RETURN,
                params={"yield": ["$r0"], "template": template},
            ),
        ],
    )


def _proposition_trace_stream(items: Sequence[tuple[int, str, str, str]]) -> InstructionStream:
    """Encode an ordered paragraph of grounded propositions as a uniform ISA v2 wake trace."""
    instructions: list[Instruction] = []
    for _s_idx, rel, subj, obj in items:
        instructions.append(
            Instruction(
                opcode=Opcode.CALL,
                cost_estimate=10,
                params={
                    "goal_pattern": {
                        "intent": "realize",
                        "relation": rel,
                        "subject": subj,
                        "object": obj,
                    },
                    "bind": "$r0",
                },
            )
        )
    instructions.append(Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}))
    return InstructionStream(
        author="language_synthesis_evolution",
        description="Grounded discourse realization trace",
        instructions=instructions,
    )


def _extract_discourse_arc_from_skill(
    skill: SkillNode,
    skill_index: Mapping[str, SkillNode],
    *,
    _seen: set[str] | None = None,
) -> list[str]:
    """Recursively extract ordered relations from a ``SkillNode`` and its ``CALL`` callees."""
    seen = set(_seen) if _seen is not None else set()
    if skill.id in seen:
        return []
    seen.add(skill.id)

    arc: list[str] = []
    if skill.bytecode_stream is not None:
        stream = InstructionStream.model_validate(skill.bytecode_stream)
        for ins in stream.instructions:
            if ins.opcode == Opcode.CALL:
                callee_id = str(ins.params.get("skill_id", "") or "")
                if callee_id and callee_id in skill_index:
                    arc.extend(
                        _extract_discourse_arc_from_skill(
                            skill_index[callee_id], skill_index, _seen=seen
                        )
                    )
                    continue
                gp = ins.params.get("goal_pattern")
                if isinstance(gp, Mapping) and gp.get("relation"):
                    rel = str(gp["relation"])
                    if not rel.startswith("?") and not rel.startswith("$"):
                        arc.append(rel)
            elif ins.opcode == Opcode.EXECUTE:
                cap = str(ins.params.get("capability", "") or "")
                if cap == "language.realize":
                    inner = ins.params.get("params")
                    if isinstance(inner, Mapping) and inner.get("relation"):
                        rel = str(inner["relation"])
                        if not rel.startswith("?") and not rel.startswith("$"):
                            arc.append(rel)

    if not arc:
        props = skill.properties or {}
        raw_arc = props.get("discourse_arc")
        if isinstance(raw_arc, list):
            arc = [str(r) for r in raw_arc if r]

    return list(dict.fromkeys(arc))


def _infer_style_for_arc(arc: Sequence[str]) -> str:
    if "causes" in arc and ("located_on" in arc or "enables" in arc):
        return "narrative"
    if "requires" in arc or "causes" in arc:
        return "expository"
    return "summary"


class LanguageSynthesisLearner:
    """Thin language emitter feeding unified bottom-up ``LibraryLearner`` + constructions."""

    def __init__(self, morph: Any | None = None) -> None:
        self._morph = morph

    def _get_morph(self) -> Any:
        if self._morph is None:
            from hbllm.hcir.language.english.morphology import EnglishMorphology

            self._morph = EnglishMorphology()
        return self._morph

    def mine_and_evolve(
        self,
        workspace: Any,
        propositions: Sequence[Any],
        *,
        language: str = "en",
        grant: Any | None = None,
        tenant_id: str | None = None,
        max_constructions: int = 48,
        max_skills: int = 12,
        epistemic_modality: EpistemicModality = EpistemicModality.FACTUAL,
        allowed_uses: Sequence[KnowledgeUsage] | None = None,
    ) -> SynthesisEvolutionStats:
        """Abstract surface constructions and feed realization traces to ``LibraryLearner``."""
        if not propositions or workspace is None:
            return SynthesisEvolutionStats()

        uses_list = list(allowed_uses) if allowed_uses is not None else []
        allow_skills = not (
            epistemic_modality
            in (
                EpistemicModality.FICTIONAL,
                EpistemicModality.EXTERNAL_DATA,
                EpistemicModality.HYPOTHETICAL,
            )
            or (
                allowed_uses is not None
                and KnowledgeUsage.PROCEDURAL_SKILL not in uses_list
                and KnowledgeUsage.FACTUAL_WORLD not in uses_list
            )
        )
        cxn_prov = Provenance(
            created_by="language_synthesis_evolution",
            epistemic_modality=epistemic_modality,
            allowed_uses=uses_list,
            non_executable=not allow_skills,
        )

        target_ws = (
            getattr(workspace, "persistent", None)
            if not hasattr(workspace, "commit_operations") and hasattr(workspace, "persistent")
            else workspace
        ) or workspace
        if not hasattr(target_ws, "commit_operations"):
            return SynthesisEvolutionStats()

        effective_grant = (
            grant
            if grant is not None
            else (
                getattr(workspace, "system_grant", None) or getattr(target_ws, "system_grant", None)
            )
        )
        tid = tenant_id or getattr(target_ws, "tenant_id", None)
        node_scope = Scope(tenant_id=str(tid)) if tid else Scope()

        morph = self._get_morph()
        tmpl_counts: Counter[tuple[str, str]] = Counter()
        para_groups: dict[tuple[str, int], list[tuple[int, str, str, str]]] = defaultdict(list)

        for prop in propositions:
            rel = str(getattr(prop, "relation", "") or "").strip()
            subj = str(getattr(prop, "subject", "") or "").strip()
            obj = str(getattr(prop, "obj", "") or "").strip()
            sent = str(getattr(prop, "sentence", "") or "").strip()
            src = str(getattr(prop, "source_file", "") or "")
            p_idx = int(getattr(prop, "paragraph_idx", 0) or 0)
            s_idx = int(getattr(prop, "sentence_idx", 0) or 0)

            rel_norm = rel.lower()
            if not _is_valid_open_relation(rel_norm, morph):
                continue
            rel = rel_norm
            if subj and obj:
                para_groups[(src, p_idx)].append((s_idx, rel, subj, obj))

            tmpl = _abstract_sentence_template(sent, subj, obj, morph=morph)
            if tmpl is not None:
                tmpl_counts[(rel, tmpl)] += 1

        # 1. Commit surface ConstructionNodes
        scored_tmpls: list[tuple[float, str, str, int]] = []
        for (rel, tmpl), support in tmpl_counts.items():
            concise_bonus = 0.25 if 30 <= len(tmpl) <= 140 else 0.0
            score = (1.0 + support) / (2.0 + support) + concise_bonus
            scored_tmpls.append((score, rel, tmpl, support))
        scored_tmpls.sort(key=lambda item: (item[0], item[3]), reverse=True)

        cxn_ops: list[TransactionOperation] = []
        constructions_mined = len(scored_tmpls)
        selected_tmpls = scored_tmpls[: max(1, int(max_constructions))]
        seen_l1_rels: set[str] = set()
        for _score, rel, tmpl, support in selected_tmpls:
            digest = hashlib.sha256(f"{language}:{rel}:{tmpl}".encode()).hexdigest()[:8]
            cid = f"cxn_synth_{rel}_{digest}"
            alpha = 1.0 + float(support)
            beta = 1.0
            cxn = ConstructionNode(
                id=cid,
                name=f"synth_{rel}_{digest}",
                construction_name=f"synth_{rel}_{digest}",
                language=language,
                intent_type="realize",
                syntactic_template=tmpl,
                trigger_tokens=[rel],
                slot_constraints={"?subj": "concept", "?obj": "concept"},
                semantic_mapping={
                    "relation": rel,
                    "support": support,
                },
                bytecode_stream=_build_construction_bytecode(rel, tmpl).model_dump(),
                alpha_success=alpha,
                beta_failure=beta,
                lifecycle=(NodeLifecycle.VALIDATED if allow_skills else NodeLifecycle.OBSERVED),
                provenance=cxn_prov,
                scope=node_scope,
            )
            cxn_ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=cxn.id,
                    node_data=cxn.model_dump(),
                )
            )
            if allow_skills and rel not in seen_l1_rels:
                seen_l1_rels.add(rel)
                l1_sk = _build_level1_relation_skill(rel, language=language, node_scope=node_scope)
                cxn_ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=l1_sk.id,
                        node_data=l1_sk.model_dump(),
                    )
                )

        constructions_committed = 0
        if cxn_ops:
            res = target_ws.commit_operations(
                cxn_ops,
                author="language_synthesis_evolution",
                grant=effective_grant,
                tenant_id=tid,
            )
            if res.is_committed:
                constructions_committed = len(selected_tmpls)
            else:
                logger.debug(
                    "LanguageSynthesisLearner construction commit rejected: %s",
                    getattr(res, "error", ""),
                )

        # 2. Emit uniform ISA v2 realization traces into the bottom-up LibraryLearner
        para_traces: list[InstructionStream] = []
        single_beats: list[tuple[int, str, str, str]] = []
        for items in para_groups.values():
            ordered = sorted(items, key=lambda row: (row[0], row[1]))
            deduped: list[tuple[int, str, str, str]] = []
            seen_keys: set[tuple[str, str, str]] = set()
            for row in ordered:
                key = (row[1], row[2].lower(), row[3].lower())
                if key not in seen_keys:
                    seen_keys.add(key)
                    deduped.append(row)
            if 2 <= len(deduped) <= max(6, int(max_skills)):
                para_traces.append(_proposition_trace_stream(deduped[:6]))
            elif deduped:
                single_beats.extend(deduped)

        if not para_traces and len(single_beats) >= 2:
            para_traces.append(_proposition_trace_stream(single_beats[:6]))

        skills_evolved = 0
        skills_committed = 0
        if para_traces and allow_skills:
            para_traces.sort(key=lambda st: len(st.instructions), reverse=True)
            bounded_traces = para_traces[: max(12, int(max_skills) * 2)]
            learner = LibraryLearner(tiered_workspace=workspace, tenant_id=tid)
            for stream in bounded_traces:
                learner.record_stream(stream, tenant_id=tid, domain="language")
            if len(bounded_traces) == 1:
                sanitized, _ = sanitize_stream_for_cross_seed(bounded_traces[0])
                learner.record_stream(sanitized, tenant_id=tid, domain="language")
            cons_res = learner.sleep_consolidation(workspace, tenant_id=tid, grant=effective_grant)
            skills_committed = len(learner.promoted_skills)
            skills_evolved = max(skills_committed, int(cons_res.get("total_skills", 0) or 0))

        return SynthesisEvolutionStats(
            constructions_mined=constructions_mined,
            constructions_committed=constructions_committed,
            skills_evolved=skills_evolved,
            skills_committed=skills_committed,
        )


_DISALLOWED_TEMPLATE_CONTENT = ("{?", "\n", "\r", "<script", "EXECUTE", "capability:")
_ACTIVE_REALIZER_LIFECYCLES = frozenset({NodeLifecycle.ACTIVE, NodeLifecycle.VALIDATED})


class LearnedDiscourseRealizer:
    """Executes verified, scoped ConstructionNodes & SkillNodes from TieredWorkspace."""

    def __init__(self, tiered_workspace: Any | None = None) -> None:
        self._tiered_workspace = tiered_workspace

    def _iter_graphs(self) -> Iterable[Any]:
        tw = self._tiered_workspace
        if tw is None:
            return
        if hasattr(tw, "persistent") and hasattr(tw, "brain") and hasattr(tw, "working_state"):
            for tier_ws in (tw.persistent, tw.brain, tw.working_state):
                g = getattr(tier_ws, "graph", None)
                if g is not None:
                    yield g
            return
        g = getattr(tw, "graph", None)
        if g is not None:
            yield g

    def _default_tenant(self) -> str | None:
        tw = self._tiered_workspace
        if tw is None:
            return None
        tid = getattr(tw, "tenant_id", None)
        return str(tid) if tid else None

    @staticmethod
    def _node_allowed_for_realization(
        node: Any,
        *,
        tenant_id: str | None,
        language: str | None = None,
    ) -> bool:
        lifecycle = getattr(node, "lifecycle", None)
        if lifecycle not in _ACTIVE_REALIZER_LIFECYCLES:
            return False
        prov = getattr(node, "provenance", None)
        if prov is not None and bool(getattr(prov, "non_executable", False)):
            return False
        node_tenant = getattr(getattr(node, "scope", None), "tenant_id", None)
        if tenant_id is not None and node_tenant is not None and node_tenant != tenant_id:
            if node_tenant != "default":
                return False
        if language is not None and isinstance(node, ConstructionNode):
            node_lang = str(getattr(node, "language", "en") or "en")
            if node_lang not in (language, "*", ""):
                return False
        if language is not None and isinstance(node, SkillNode):
            node_lang = str((getattr(node, "properties", None) or {}).get("language", ""))
            if node_lang and node_lang not in (language, "*", ""):
                return False
            for tag in getattr(node, "tags", None) or ():
                if isinstance(tag, str) and tag.startswith("lang:") and tag != f"lang:{language}":
                    return False
        return True

    @staticmethod
    def _preserves_role_order(tmpl: str, mapping: Mapping[str, Any]) -> bool:
        """Prevent silent subject/object role reversal inside active templates."""
        if "{?subj}" not in tmpl or "{?obj}" not in tmpl:
            return False
        subj_idx = tmpl.find("{?subj}")
        obj_idx = tmpl.find("{?obj}")
        if obj_idx < subj_idx and mapping.get("voice") != "passive":
            return False
        return not any(bad in tmpl for bad in _DISALLOWED_TEMPLATE_CONTENT if bad != "{?")

    def select_discourse_arc(
        self,
        style: str = "expository",
        *,
        tenant_id: str | None = None,
        language: str = "en",
    ) -> tuple[list[str], str | None]:
        """Select the highest-scoring active, tenant/language-scoped SkillNode arc."""
        best_score = -1.0
        best_arc: list[str] = []
        best_id: str | None = None
        eff_tenant = tenant_id if tenant_id is not None else self._default_tenant()

        skill_index: dict[str, SkillNode] = {}
        for graph in self._iter_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.SKILL):
                if isinstance(node, SkillNode) and node.id not in skill_index:
                    if self._node_allowed_for_realization(
                        node, tenant_id=eff_tenant, language=language
                    ):
                        skill_index[node.id] = node

        for nid, node in skill_index.items():
            if node.bytecode_stream is None:
                continue
            arc = _extract_discourse_arc_from_skill(node, skill_index)
            if not arc:
                continue
            props = node.properties or {}
            n_style = str(props.get("style", "") or _infer_style_for_arc(arc))
            style_bonus = 0.25 if n_style == style else 0.0
            level = int(props.get("hierarchy_level", 1) or 1)
            level_bonus = 0.05 * float(max(0, level - 1))
            length_bonus = 0.02 * float(min(len(arc), 6))
            alpha = float(node.alpha_success or 1.0)
            beta = float(node.beta_failure or 1.0)
            posterior = alpha / max(alpha + beta, 1e-6)
            score = (
                max(float(node.success_rate or 0.5), posterior)
                + style_bonus
                + level_bonus
                + length_bonus
            )
            if score > best_score:
                best_score = score
                best_arc = arc
                best_id = nid

        return best_arc, best_id

    def realize_relation(
        self,
        relation: str,
        subject: str,
        obj: str,
        *,
        used_ids: set[str] | None = None,
        tenant_id: str | None = None,
        language: str = "en",
        polarity: bool = True,
    ) -> tuple[str, str | None]:
        """Realize ``(subject, relation, obj)`` safely preserving polarity, role order, & scope."""
        clean_subj = subject.strip()
        clean_obj = obj.strip()
        if "{?" in clean_subj or "{?" in clean_obj or "\n" in clean_subj or "\n" in clean_obj:
            raise ValueError("Unsafe placeholder or control character in realization arguments")

        raw_rel = relation.strip()
        is_negated = (not polarity) or raw_rel.lower().startswith("not_")
        base_rel = raw_rel[4:] if raw_rel.lower().startswith("not_") else raw_rel
        eff_tenant = tenant_id if tenant_id is not None else self._default_tenant()

        # Never feed a negated proposition into an affirmative learned template (LICC-023)
        if is_negated:
            subj_cap = clean_subj[0].upper() + clean_subj[1:] if clean_subj else clean_subj
            rel_phrase = base_rel.replace("_", " ").strip()
            return f"{subj_cap} does not {rel_phrase} {clean_obj}.", None

        used = used_ids if used_ids is not None else set()
        best_score = -10.0
        best_node: Any | None = None

        for graph in self._iter_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.CONSTRUCTION):
                if str(getattr(node, "intent_type", "")) != "realize":
                    continue
                if not self._node_allowed_for_realization(
                    node, tenant_id=eff_tenant, language=language
                ):
                    continue
                triggers = getattr(node, "trigger_tokens", None) or ()
                mapping = getattr(node, "semantic_mapping", None) or {}
                if base_rel not in triggers and mapping.get("relation") != base_rel:
                    continue
                tmpl = str(getattr(node, "syntactic_template", "") or "")
                if not self._preserves_role_order(tmpl, mapping):
                    continue
                alpha = float(getattr(node, "alpha_success", 2.0) or 2.0)
                beta = float(getattr(node, "beta_failure", 1.0) or 1.0)
                nid = str(getattr(node, "id", ""))
                diversity_penalty = 0.25 if nid in used else 0.0
                score = (alpha / max(alpha + beta, 1e-6)) - diversity_penalty
                if score > best_score:
                    best_score = score
                    best_node = node

        if best_node is not None:
            tmpl = str(getattr(best_node, "syntactic_template", ""))
            nid = str(getattr(best_node, "id", ""))
            subj_fill = (
                clean_subj[0].upper() + clean_subj[1:]
                if tmpl.lstrip().startswith("{?subj}") and clean_subj
                else clean_subj
            )
            rendered = tmpl.replace("{?subj}", subj_fill).replace("{?obj}", clean_obj)
            if "{?" in rendered:
                return (
                    f"{clean_subj[0].upper() + clean_subj[1:] if clean_subj else ''} {base_rel.replace('_', ' ')} {clean_obj}.",
                    None,
                )
            if rendered and not rendered[0].isupper():
                rendered = rendered[0].upper() + rendered[1:]
            return rendered, nid

        subj_cap = clean_subj[0].upper() + clean_subj[1:] if clean_subj else clean_subj
        return f"{subj_cap} {base_rel.replace('_', ' ')} {clean_obj}.", None

    @staticmethod
    def record_feedback(
        workspace: Any,
        node_id: str,
        *,
        positive: bool,
        grant: Any | None = None,
        tenant_id: str | None = None,
        event_id: str | None = None,
        verified_outcome: bool = True,
        authenticated: bool = True,
    ) -> bool:
        """Transactionally update Beta posteriors with lifecycle, scope, & idempotency checks."""
        if workspace is None or not node_id or not authenticated or not verified_outcome:
            return False
        target_ws = (
            getattr(workspace, "persistent", None)
            if not hasattr(workspace, "commit_operations") and hasattr(workspace, "persistent")
            else workspace
        ) or workspace
        graph = getattr(target_ws, "graph", None)
        if graph is None or not hasattr(target_ws, "commit_operations"):
            return False

        node = graph.get_node(node_id)
        if node is None:
            return False
        if getattr(node, "lifecycle", None) not in _ACTIVE_REALIZER_LIFECYCLES:
            return False

        eff_tid = tenant_id or getattr(target_ws, "tenant_id", None)
        node_tid = getattr(getattr(node, "scope", None), "tenant_id", None)
        if eff_tid is not None and node_tid is not None and node_tid != eff_tid:
            return False

        updated = node.model_dump()
        if isinstance(node, ConstructionNode):
            mapping = dict(updated.get("semantic_mapping") or {})
            ev_list = [str(x) for x in (mapping.get("feedback_event_ids") or ())]
            if event_id is not None:
                if not event_id.strip():
                    return False
                if event_id in ev_list:
                    return True
                ev_list.append(event_id)
                mapping["feedback_event_ids"] = ev_list[-128:]
                updated["semantic_mapping"] = mapping
            alpha = float(updated.get("alpha_success", 2.0) or 2.0) + (1.0 if positive else 0.0)
            beta = float(updated.get("beta_failure", 1.0) or 1.0) + (0.0 if positive else 1.0)
            updated["alpha_success"] = alpha
            updated["beta_failure"] = beta
        elif isinstance(node, SkillNode):
            props = dict(updated.get("properties") or {})
            ev_list = [str(x) for x in (props.get("feedback_event_ids") or ())]
            if event_id is not None:
                if not event_id.strip():
                    return False
                if event_id in ev_list:
                    return True
                ev_list.append(event_id)
                props["feedback_event_ids"] = ev_list[-128:]
                updated["properties"] = props
            alpha = float(updated.get("alpha_success", 2.0) or 2.0) + (1.0 if positive else 0.0)
            beta = float(updated.get("beta_failure", 1.0) or 1.0) + (0.0 if positive else 1.0)
            updated["alpha_success"] = alpha
            updated["beta_failure"] = beta
            updated["success_rate"] = alpha / max(alpha + beta, 1e-6)
        else:
            return False

        effective_grant = (
            grant
            if grant is not None
            else (
                getattr(workspace, "system_grant", None) or getattr(target_ws, "system_grant", None)
            )
        )
        res = target_ws.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=node_id,
                    node_data=updated,
                )
            ],
            author="language_synthesis_feedback",
            grant=effective_grant,
            tenant_id=eff_tid,
        )
        return bool(res.is_committed)

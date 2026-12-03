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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ConstructionNode, SkillNode
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://|\b[a-z0-9-]+\.(?:com|org|net|edu|nu|io|gov)\b", re.IGNORECASE)
_BAD_SYNTAX_CHARS = ":;\"()[].,?!0123456789“”‘’'-"
_NEGATION_TOKENS = frozenset({"no", "not", "never", "neither", "nor"})
_ALLOWED_RELATIONS = frozenset(
    {"is_a", "causes", "enables", "requires", "located_on", "has_property"}
)
_FUNCTIONAL_POS_VALUES = frozenset({"verb", "aux", "det", "prep", "adv", "conj"})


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
                    "bind": "$r0",
                },
            ),
            Instruction(
                opcode=Opcode.RETURN,
                params={"yield": ["$r0"], "template": template},
            ),
        ],
    )


def _build_discourse_skill_bytecode(style: str, arc: Sequence[str]) -> InstructionStream:
    """Build a parameterized ISA v2 ``InstructionStream`` encoding a multi-beat discourse arc."""
    instructions: list[Instruction] = [
        Instruction(
            opcode=Opcode.UNIFY,
            params={"pattern": {"topic": "?topic", "style": style}, "bind": "$r0"},
        )
    ]
    for rel in arc:
        instructions.append(
            Instruction(
                opcode=Opcode.CALL,
                params={"goal_pattern": {"intent": "realize", "relation": rel, "topic": "$r0"}},
            )
        )
    instructions.append(Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}))
    return InstructionStream(
        author="language_synthesis_evolution",
        instructions=instructions,
    )


def _infer_style_for_arc(arc: Sequence[str]) -> str:
    if "causes" in arc and ("located_on" in arc or "enables" in arc):
        return "narrative"
    if "requires" in arc or "causes" in arc:
        return "expository"
    return "summary"


class LanguageSynthesisLearner:
    """Wake–sleep learner mining ``ConstructionNode``s and evolving discourse ``SkillNode``s."""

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
    ) -> SynthesisEvolutionStats:
        """Abstract surface templates and recurring discourse arcs, committing top candidates."""
        if not propositions or workspace is None:
            return SynthesisEvolutionStats()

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
        # 1. Mine abstracted realization templates per relation
        tmpl_counts: Counter[tuple[str, str]] = Counter()
        para_groups: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)

        for prop in propositions:
            rel = str(getattr(prop, "relation", "") or "").strip()
            subj = str(getattr(prop, "subject", "") or "").strip()
            obj = str(getattr(prop, "obj", "") or "").strip()
            sent = str(getattr(prop, "sentence", "") or "").strip()
            src = str(getattr(prop, "source_file", "") or "")
            p_idx = int(getattr(prop, "paragraph_idx", 0) or 0)
            s_idx = int(getattr(prop, "sentence_idx", 0) or 0)

            if not rel or rel.startswith("not_") or rel not in _ALLOWED_RELATIONS:
                continue
            para_groups[(src, p_idx)].append((s_idx, rel))

            tmpl = _abstract_sentence_template(sent, subj, obj, morph=morph)
            if tmpl is not None:
                tmpl_counts[(rel, tmpl)] += 1

        # Score and keep top realization ConstructionNodes
        scored_tmpls: list[tuple[float, str, str, int]] = []
        for (rel, tmpl), support in tmpl_counts.items():
            concise_bonus = 0.25 if 30 <= len(tmpl) <= 140 else 0.0
            score = (1.0 + support) / (2.0 + support) + concise_bonus
            scored_tmpls.append((score, rel, tmpl, support))
        scored_tmpls.sort(key=lambda item: (item[0], item[3]), reverse=True)

        ops: list[TransactionOperation] = []
        constructions_mined = len(scored_tmpls)
        selected_tmpls = scored_tmpls[: max(1, int(max_constructions))]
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
                provenance=Provenance(created_by="language_synthesis_evolution"),
                scope=node_scope,
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=cxn.id,
                    node_data=cxn.model_dump(),
                )
            )

        # 2. Mine and recombine multi-beat discourse arcs into SkillNodes
        arc_counts: Counter[tuple[str, ...]] = Counter()
        for items in para_groups.values():
            ordered = [r for _, r in sorted(items, key=lambda pair: pair[0])]
            deduped: list[str] = []
            for r in ordered:
                if r not in deduped:
                    deduped.append(r)
            if 2 <= len(deduped) <= 4:
                arc_counts[tuple(deduped)] += 1

        # Recombine top relation motifs if no explicit multi-beat paragraph was captured
        if not arc_counts and selected_tmpls:
            top_rels = list(dict.fromkeys(rel for _s, rel, _t, _sup in selected_tmpls))
            if top_rels:
                arc_counts[tuple(top_rels[:4])] += 1

        # Also evolve a narrative synthesis variant whenever causal + contextual relations coexist
        all_rels = list(dict.fromkeys(r for arc in arc_counts for r in arc))
        if len(all_rels) >= 2:
            narrative_order = [
                r for r in ("is_a", "located_on", "causes", "enables", "requires") if r in all_rels
            ]
            if len(narrative_order) >= 2 and tuple(narrative_order) not in arc_counts:
                arc_counts[tuple(narrative_order[:4])] += 1

        ranked_arcs = arc_counts.most_common(max(1, int(max_skills)))
        skills_evolved = len(ranked_arcs)
        for arc, support in ranked_arcs:
            style = _infer_style_for_arc(arc)
            digest = hashlib.sha256(f"{language}:{style}:{'->'.join(arc)}".encode()).hexdigest()[:8]
            sid = f"skill_discourse_{style}_{digest}"
            alpha = 1.0 + float(support)
            beta = 1.0
            skill = SkillNode(
                id=sid,
                name=sid,
                skill_name=sid,
                description=f"Evolved {style} discourse plan ({' -> '.join(arc)})",
                preconditions=["topic_bound"],
                postconditions=["discourse_realized"],
                success_rate=alpha / (alpha + beta),
                bytecode_stream=_build_discourse_skill_bytecode(style, arc).model_dump(),
                alpha_success=alpha,
                beta_failure=beta,
                properties={
                    "discourse_arc": list(arc),
                    "style": style,
                    "support": support,
                    "generation": 1,
                },
                provenance=Provenance(created_by="language_synthesis_evolution"),
                scope=node_scope,
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=skill.id,
                    node_data=skill.model_dump(),
                )
            )

        if not ops:
            return SynthesisEvolutionStats(
                constructions_mined=constructions_mined,
                skills_evolved=skills_evolved,
            )

        res = target_ws.commit_operations(
            ops,
            author="language_synthesis_evolution",
            grant=effective_grant,
            tenant_id=tid,
        )
        if not res.is_committed:
            logger.debug("LanguageSynthesisLearner commit rejected: %s", getattr(res, "error", ""))
            return SynthesisEvolutionStats(
                constructions_mined=constructions_mined,
                skills_evolved=skills_evolved,
            )

        return SynthesisEvolutionStats(
            constructions_mined=constructions_mined,
            constructions_committed=len(selected_tmpls),
            skills_evolved=skills_evolved,
            skills_committed=len(ranked_arcs),
        )


class LearnedDiscourseRealizer:
    """Executes learned ``ConstructionNode``s & ``SkillNode``s from ``TieredWorkspace``."""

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

    def select_discourse_arc(self, style: str = "expository") -> tuple[list[str], str | None]:
        """Select the highest-scoring evolved ``SkillNode`` discourse arc for *style*."""
        best_score = -1.0
        best_arc: list[str] = []
        best_id: str | None = None

        for graph in self._iter_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.SKILL):
                nid = str(getattr(node, "id", ""))
                if not nid.startswith("skill_discourse_"):
                    continue
                if getattr(node, "bytecode_stream", None) is None:
                    continue
                props = getattr(node, "properties", None) or {}
                arc = props.get("discourse_arc")
                if not isinstance(arc, list) or not arc:
                    continue
                n_style = str(props.get("style", ""))
                style_bonus = 0.25 if n_style == style else 0.0
                alpha = float(getattr(node, "alpha_success", 1.0) or 1.0)
                beta = float(getattr(node, "beta_failure", 1.0) or 1.0)
                posterior = alpha / max(alpha + beta, 1e-6)
                score = (
                    max(float(getattr(node, "success_rate", 0.5) or 0.5), posterior) + style_bonus
                )
                if score > best_score:
                    best_score = score
                    best_arc = [str(r) for r in arc]
                    best_id = nid

        return best_arc, best_id

    def realize_relation(
        self,
        relation: str,
        subject: str,
        obj: str,
        *,
        used_ids: set[str] | None = None,
    ) -> tuple[str, str | None]:
        """Realize ``(subject, relation, obj)`` via the best learned ``ConstructionNode``."""
        used = used_ids if used_ids is not None else set()
        best_score = -10.0
        best_node: Any | None = None

        for graph in self._iter_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.CONSTRUCTION):
                if str(getattr(node, "intent_type", "")) != "realize":
                    continue
                triggers = getattr(node, "trigger_tokens", None) or ()
                mapping = getattr(node, "semantic_mapping", None) or {}
                if relation not in triggers and mapping.get("relation") != relation:
                    continue
                tmpl = str(getattr(node, "syntactic_template", "") or "")
                if "{?subj}" not in tmpl or "{?obj}" not in tmpl:
                    continue
                alpha = float(getattr(node, "alpha_success", 2.0) or 2.0)
                beta = float(getattr(node, "beta_failure", 1.0) or 1.0)
                nid = str(getattr(node, "id", ""))
                diversity_penalty = 0.25 if nid in used else 0.0
                score = (alpha / max(alpha + beta, 1e-6)) - diversity_penalty
                if score > best_score:
                    best_score = score
                    best_node = node

        clean_subj = subject.strip()
        clean_obj = obj.strip()
        if best_node is not None:
            tmpl = str(getattr(best_node, "syntactic_template", ""))
            nid = str(getattr(best_node, "id", ""))
            subj_fill = (
                clean_subj[0].upper() + clean_subj[1:]
                if tmpl.lstrip().startswith("{?subj}") and clean_subj
                else clean_subj
            )
            rendered = tmpl.replace("{?subj}", subj_fill).replace("{?obj}", clean_obj)
            if rendered and not rendered[0].isupper():
                rendered = rendered[0].upper() + rendered[1:]
            return rendered, nid

        subj_cap = clean_subj[0].upper() + clean_subj[1:] if clean_subj else clean_subj
        return f"{subj_cap} {relation.replace('_', ' ')} {clean_obj}.", None

    @staticmethod
    def record_feedback(
        workspace: Any,
        node_id: str,
        *,
        positive: bool,
        grant: Any | None = None,
        tenant_id: str | None = None,
    ) -> bool:
        """Transactionally update Beta ``(alpha, beta)`` posteriors on a learned language node."""
        if workspace is None or not node_id:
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

        updated = node.model_dump()
        if isinstance(node, (ConstructionNode, SkillNode)):
            alpha = float(updated.get("alpha_success", 2.0) or 2.0) + (1.0 if positive else 0.0)
            beta = float(updated.get("beta_failure", 1.0) or 1.0) + (0.0 if positive else 1.0)
            updated["alpha_success"] = alpha
            updated["beta_failure"] = beta
            if isinstance(node, SkillNode):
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
        tid = tenant_id or getattr(target_ws, "tenant_id", None)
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
            tenant_id=tid,
        )
        return bool(res.is_committed)

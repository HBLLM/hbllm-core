"""Quarantined Compositional Construction Induction & Held-Out Promotion (LICC-021).

Learns typed ``MeaningIR``-bound construction hypotheses from situated examples,
counterexamples, and paraphrases; stages candidates strictly in quarantine;
evaluates held-out compositional splits and non-interference before promoting to
executable ``ConstructionNode`` / ``SkillNode`` pairs; and supports rollback.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import CognitiveGraph, ConstructionNode, NodeLifecycle, SkillNode
from hbllm.hcir.language.acquisition.lexical_hypothesis import LexicalTargetType
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel

_DET_STOPWORDS = frozenset({"the", "a", "an"})


@dataclass(frozen=True)
class TypedSlotSpec:
    """Morphosyntactic & semantic role constraint on a construction slot."""

    slot_name: str
    semantic_role: str
    expected_target_type: LexicalTargetType
    morph_pos: str = ""
    semantic_type: str = ""
    position_index: int = 0


@dataclass
class ConstructionHypothesis:
    """Quarantined typed construction schema awaiting compositional verification."""

    id: str
    template: str
    literal_anchors: tuple[str, ...]
    slots: tuple[TypedSlotSpec, ...]
    predicate: str
    illocutionary_act: str = "declare"
    language: str = "en"
    tenant_id: str = "default"
    status: str = "quarantined"  # "quarantined" | "promoted" | "rejected" | "rolled_back"
    comprehension_confidence: float = 0.0
    generation_confidence: float = 0.0
    source_trust: float = 1.0
    authenticated: bool = True
    author: str = "construction_inducer"
    positive_examples: list[tuple[list[str], dict[str, Any]]] = field(default_factory=list)
    counterexamples: list[tuple[list[str], dict[str, Any]]] = field(default_factory=list)
    paraphrases: list[str] = field(default_factory=list)
    revision: int = 1
    promoted_construction_id: str | None = None
    promoted_skill_id: str | None = None
    prior_construction_snapshot: dict[str, Any] | None = None


@dataclass(frozen=True)
class PromotionEvaluationResult:
    """Result of evaluating a quarantined construction on held-out compositional splits."""

    hypothesis_id: str
    promoted: bool
    precision: float
    recall: float
    counterexample_reject_rate: float
    interference_detected: bool
    reason: str
    construction_id: str | None = None
    skill_id: str | None = None


class CompositionalConstructionLearner:
    """Induces, quarantines, evaluates, promotes, and rolls back typed constructions."""

    def __init__(self, graph: CognitiveGraph, *, tenant_id: str = "default") -> None:
        self._graph = graph
        self._tenant_id = tenant_id or "default"
        self._hypotheses: dict[str, ConstructionHypothesis] = {}

    @property
    def hypotheses(self) -> dict[str, ConstructionHypothesis]:
        return dict(self._hypotheses)

    @staticmethod
    def _clean_tokens(tokens: Sequence[str]) -> list[str]:
        return [t.strip().lower() for t in tokens if t and t.strip()]

    def induce_from_examples(
        self,
        examples: Sequence[tuple[Sequence[str], dict[str, Any]]],
        *,
        counterexamples: Sequence[tuple[Sequence[str], dict[str, Any]]] = (),
        paraphrases: Sequence[str] = (),
        language: str = "en",
        tenant_id: str | None = None,
        source_trust: float = 1.0,
        authenticated: bool = True,
        author: str = "construction_inducer",
        workspace: Any | None = None,
        grant: Any | None = None,
    ) -> ConstructionHypothesis:
        """Induce a typed construction hypothesis into strict quarantine."""
        if len(examples) < 2:
            raise ValueError("At least 2 typed examples are required to induce a construction")

        eff_tenant = tenant_id or self._tenant_id
        clean_ex = [(self._clean_tokens(toks), dict(roles)) for toks, roles in examples]
        lengths = {len(toks) for toks, _ in clean_ex}
        if len(lengths) != 1 or next(iter(lengths)) < 2:
            raise ValueError("Aligned compositional examples must share length >= 2")

        seq_len = next(iter(lengths))
        predicates = {
            str(r.get("predicate", "")).strip() for _, r in clean_ex if r.get("predicate")
        }
        predicate = next(iter(predicates)) if len(predicates) == 1 else "compositional_rel"
        act = str(clean_ex[0][1].get("illocutionary_act", "declare"))

        tpl_parts: list[str] = []
        anchors: list[str] = []
        slots: list[TypedSlotSpec] = []

        role_names_list = []
        for pos in range(seq_len):
            col_vals = [toks[pos] for toks, _ in clean_ex]
            if len(set(col_vals)) == 1:
                tok = col_vals[0]
                tpl_parts.append(tok)
                if tok not in _DET_STOPWORDS:
                    anchors.append(tok)
            else:
                # Infer role binding matching col_vals against example role dict
                matched_role = f"slot_{len(slots)}"
                matched_type = LexicalTargetType.CONCEPT
                morph_pos = ""
                sem_type = ""
                for candidate_role, candidate_val in clean_ex[0][1].items():
                    if candidate_role in ("predicate", "illocutionary_act", "slot_types"):
                        continue
                    if str(candidate_val).strip().lower() == col_vals[0]:
                        if all(
                            str(r.get(candidate_role, "")).strip().lower() == col_vals[i]
                            for i, (_, r) in enumerate(clean_ex)
                        ):
                            matched_role = str(candidate_role)
                            slot_types_meta = clean_ex[0][1].get("slot_types") or {}
                            if (
                                isinstance(slot_types_meta, dict)
                                and matched_role in slot_types_meta
                            ):
                                meta = slot_types_meta[matched_role]
                                raw_tt = meta.get("target_type", "concept")
                                matched_type = LexicalTargetType(str(raw_tt))
                                morph_pos = str(meta.get("morph_pos", ""))
                                sem_type = str(meta.get("semantic_type", ""))
                            break
                if matched_role in role_names_list:
                    matched_role = f"{matched_role}_{len(slots)}"
                role_names_list.append(matched_role)
                tpl_parts.append(f"{{{matched_role}}}")
                slots.append(
                    TypedSlotSpec(
                        slot_name=matched_role,
                        semantic_role=matched_role,
                        expected_target_type=matched_type,
                        morph_pos=morph_pos,
                        semantic_type=sem_type,
                        position_index=pos,
                    )
                )

        if not anchors or not slots:
            raise ValueError("Cannot induce purely wildcard or slotless template")

        template = " ".join(tpl_parts)
        hid = (
            "hyp_cxn_"
            + hashlib.blake2b(
                json.dumps(
                    [eff_tenant, language, predicate, template], separators=(",", ":")
                ).encode("utf-8"),
                digest_size=8,
            ).hexdigest()
        )
        hyp = ConstructionHypothesis(
            id=hid,
            template=template,
            literal_anchors=tuple(anchors),
            slots=tuple(slots),
            predicate=predicate,
            illocutionary_act=act,
            language=language,
            tenant_id=eff_tenant,
            status="quarantined",
            source_trust=float(source_trust),
            authenticated=bool(authenticated),
            author=author,
            positive_examples=clean_ex,
            counterexamples=[(self._clean_tokens(t), dict(r)) for t, r in counterexamples],
            paraphrases=[str(p).strip() for p in paraphrases if str(p).strip()],
        )
        self._hypotheses[hid] = hyp

        # Stage quarantined node (never ACTIVE) when writable workspace is provided
        if workspace is not None and hasattr(workspace, "commit_operations"):
            q_node = ConstructionNode(
                id=hid,
                construction_name=f"quarantine_{language}_{hid[-6:]}",
                language=language,
                intent_type="quarantined_hypothesis",
                syntactic_template=template,
                trigger_tokens=list(anchors),
                slot_constraints={s.slot_name: s.expected_target_type.value for s in slots},
                semantic_mapping={
                    "predicate": predicate,
                    "illocutionary_act": act,
                    "quarantined": True,
                },
                lifecycle=NodeLifecycle.CREATED,
                provenance=Provenance(created_by=author, non_executable=True),
                scope=Scope(tenant_id=eff_tenant, security_level=SecurityLevel.USER),
                tags=["quarantined_construction", f"lang:{language}"],
            )
            try:
                workspace.commit_operations(
                    [
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=q_node.id,
                            node_data=q_node.model_dump(),
                        )
                    ],
                    author=author,
                    grant=grant,
                    tenant_id=eff_tenant,
                )
            except (PermissionError, RuntimeError, ValueError, TypeError):
                pass
        return hyp

    def match_hypothesis(
        self,
        hypothesis: ConstructionHypothesis,
        tokens: Sequence[str],
        *,
        slot_lexicon_types: dict[str, LexicalTargetType] | None = None,
        slot_morph_pos: dict[str, str] | None = None,
    ) -> dict[str, str] | None:
        """Match tokens strictly against typed anchors, length, and morphological/type bounds."""
        clean = self._clean_tokens(tokens)
        parts = hypothesis.template.split()
        if len(clean) != len(parts):
            return None
        bindings: dict[str, str] = {}
        slot_by_name = {s.slot_name: s for s in hypothesis.slots}
        for tok, part in zip(clean, parts, strict=True):
            if part.startswith("{") and part.endswith("}"):
                sname = part[1:-1]
                spec = slot_by_name[sname]
                if slot_lexicon_types is not None and tok in slot_lexicon_types:
                    if slot_lexicon_types[tok] != spec.expected_target_type:
                        return None
                if spec.morph_pos and slot_morph_pos is not None and tok in slot_morph_pos:
                    if slot_morph_pos[tok] != spec.morph_pos:
                        return None
                bindings[sname] = tok
            elif tok != part:
                return None
        return bindings

    def realize_with_hypothesis(
        self, hypothesis: ConstructionHypothesis, bindings: dict[str, Any]
    ) -> str | None:
        """Realize a proposition from a construction hypothesis checking required typed slots."""
        out_parts: list[str] = []
        for part in hypothesis.template.split():
            if part.startswith("{") and part.endswith("}"):
                sname = part[1:-1]
                val = bindings.get(sname)
                if val is None or not str(val).strip():
                    return None
                out_parts.append(str(val).strip())
            else:
                out_parts.append(part)
        return " ".join(out_parts)

    def evaluate_and_promote(
        self,
        hypothesis_id: str,
        *,
        heldout_positive: Sequence[tuple[Sequence[str], dict[str, Any]]],
        heldout_negative: Sequence[Sequence[str]] = (),
        frozen_checks: Sequence[tuple[Sequence[str], str]] = (),
        slot_lexicon_types: dict[str, LexicalTargetType] | None = None,
        slot_morph_pos: dict[str, str] | None = None,
        workspace: Any | None = None,
        grant: Any | None = None,
        min_precision: float = 0.85,
    ) -> PromotionEvaluationResult:
        """Evaluate compositional held-out split and non-interference before promotion."""
        hyp = self._hypotheses.get(hypothesis_id)
        if hyp is None:
            return PromotionEvaluationResult(
                hypothesis_id=hypothesis_id,
                promoted=False,
                precision=0.0,
                recall=0.0,
                counterexample_reject_rate=0.0,
                interference_detected=False,
                reason="unknown_hypothesis",
            )

        if not hyp.authenticated or hyp.source_trust < 0.70:
            hyp.status = "rejected"
            return PromotionEvaluationResult(
                hypothesis_id=hypothesis_id,
                promoted=False,
                precision=0.0,
                recall=0.0,
                counterexample_reject_rate=0.0,
                interference_detected=False,
                reason="unauthenticated_or_low_trust",
            )

        if not heldout_positive:
            return PromotionEvaluationResult(
                hypothesis_id=hypothesis_id,
                promoted=False,
                precision=0.0,
                recall=0.0,
                counterexample_reject_rate=0.0,
                interference_detected=False,
                reason="empty_heldout_split",
            )

        tp = 0
        gen_ok = 0
        for toks, expected in heldout_positive:
            bound = self.match_hypothesis(
                hyp,
                toks,
                slot_lexicon_types=slot_lexicon_types,
                slot_morph_pos=slot_morph_pos,
            )
            if bound is not None and all(
                bound.get(s.slot_name) == str(expected.get(s.slot_name, "")).strip().lower()
                for s in hyp.slots
                if s.slot_name in expected
            ):
                tp += 1
            realized = self.realize_with_hypothesis(hyp, expected)
            if realized is not None and realized.split() == self._clean_tokens(toks):
                gen_ok += 1

        all_neg = list(heldout_negative) + [toks for toks, _ in hyp.counterexamples]
        fp = 0
        for neg_toks in all_neg:
            if (
                self.match_hypothesis(
                    hyp,
                    neg_toks,
                    slot_lexicon_types=slot_lexicon_types,
                    slot_morph_pos=slot_morph_pos,
                )
                is not None
            ):
                fp += 1

        # Non-interference check on frozen pre-existing phrases
        interference = False
        for frozen_toks, _expected_id in frozen_checks:
            if (
                self.match_hypothesis(
                    hyp,
                    frozen_toks,
                    slot_lexicon_types=slot_lexicon_types,
                    slot_morph_pos=slot_morph_pos,
                )
                is not None
            ):
                interference = True
                break

        precision = tp / max(1, tp + fp)
        recall = tp / len(heldout_positive)
        neg_reject = 1.0 - (fp / max(1, len(all_neg))) if all_neg else 1.0
        hyp.comprehension_confidence = round(recall, 4)
        hyp.generation_confidence = round(gen_ok / len(heldout_positive), 4)

        if interference or precision < min_precision or recall < min_precision or neg_reject < 1.0:
            hyp.status = "rejected" if interference or fp > 0 else "quarantined"
            return PromotionEvaluationResult(
                hypothesis_id=hypothesis_id,
                promoted=False,
                precision=precision,
                recall=recall,
                counterexample_reject_rate=neg_reject,
                interference_detected=interference,
                reason="failed_compositional_or_interference_gate",
            )

        cxn_id = f"cxn_comp_{hyp.language}_{hyp.id[-8:]}"
        skill_id = f"skill_comp_{hyp.language}_{hyp.id[-8:]}"
        stream = InstructionStream(
            author=hyp.author,
            instructions=[
                Instruction(
                    opcode=Opcode.UNIFY,
                    cost_estimate=5,
                    params={
                        "pattern": {
                            "predicate": hyp.predicate,
                            "illocutionary_act": hyp.illocutionary_act,
                            "language": hyp.language,
                            "construction_id": cxn_id,
                        },
                        "bind": "$r0",
                    },
                ),
                Instruction(
                    opcode=Opcode.QUERY,
                    cost_estimate=5,
                    params={"node_id": cxn_id, "bind": "$r1"},
                ),
                Instruction(opcode=Opcode.RETURN, cost_estimate=1, params={"yield": ["$r1"]}),
            ],
        )

        target_graph = getattr(workspace, "graph", None) or self._graph
        prev_existing = target_graph.get_node(cxn_id) if target_graph is not None else None
        if prev_existing is not None:
            hyp.prior_construction_snapshot = prev_existing.model_dump()

        scope = Scope(tenant_id=hyp.tenant_id, security_level=SecurityLevel.USER)
        prov = Provenance(created_by=hyp.author)
        cxn_node = ConstructionNode(
            id=cxn_id,
            construction_name=f"comp_{hyp.language}_{hyp.predicate}",
            language=hyp.language,
            intent_type=hyp.illocutionary_act,
            syntactic_template=hyp.template,
            trigger_tokens=list(hyp.literal_anchors),
            slot_constraints={s.slot_name: s.expected_target_type.value for s in hyp.slots},
            semantic_mapping={
                "predicate": hyp.predicate,
                "illocutionary_act": hyp.illocutionary_act,
                "roles": [s.semantic_role for s in hyp.slots],
                "morph_constraints": {s.slot_name: s.morph_pos for s in hyp.slots if s.morph_pos},
                "comprehension_confidence": hyp.comprehension_confidence,
                "generation_confidence": hyp.generation_confidence,
                "paraphrases": list(hyp.paraphrases),
                "hypothesis_id": hyp.id,
                "skill_id": skill_id,
            },
            compiled_hcir_template=[ins.model_dump(mode="json") for ins in stream.instructions],
            bytecode_stream=stream.model_dump(mode="json"),
            alpha_success=2.0 + float(tp),
            beta_failure=1.0,
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=prov,
            scope=scope,
            tags=["compositional_construction", f"lang:{hyp.language}", hyp.predicate],
        )
        skill_node = SkillNode(
            id=skill_id,
            skill_name=f"comp_realize_{hyp.language}_{hyp.predicate}",
            description=f"Promoted compositional construction skill for {hyp.template}",
            precondition_pattern={"predicate": hyp.predicate, "language": hyp.language},
            postcondition_pattern={"construction_id": cxn_id},
            bytecode_stream=stream.model_dump(mode="json"),
            alpha_success=2.0 + float(tp),
            beta_failure=1.0,
            success_rate=min(1.0, precision),
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=prov,
            scope=scope,
            tags=["compositional_skill", f"lang:{hyp.language}"],
        )

        if workspace is not None and hasattr(workspace, "commit_operations"):
            res = workspace.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=cxn_node.id,
                        node_data=cxn_node.model_dump(),
                    ),
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=skill_node.id,
                        node_data=skill_node.model_dump(),
                    ),
                ],
                author=hyp.author,
                grant=grant,
                tenant_id=hyp.tenant_id,
            )
            if not res.is_committed:
                return PromotionEvaluationResult(
                    hypothesis_id=hypothesis_id,
                    promoted=False,
                    precision=precision,
                    recall=recall,
                    counterexample_reject_rate=neg_reject,
                    interference_detected=False,
                    reason=f"commit_rejected:{getattr(res, 'status', '')}",
                )

        hyp.status = "promoted"
        hyp.promoted_construction_id = cxn_id
        hyp.promoted_skill_id = skill_id
        return PromotionEvaluationResult(
            hypothesis_id=hypothesis_id,
            promoted=True,
            precision=precision,
            recall=recall,
            counterexample_reject_rate=neg_reject,
            interference_detected=False,
            reason="promoted",
            construction_id=cxn_id,
            skill_id=skill_id,
        )

    def rollback_hypothesis(
        self,
        hypothesis_id: str,
        *,
        workspace: Any | None = None,
        grant: Any | None = None,
    ) -> bool:
        """Roll back a promoted construction atomically and restore prior state if any."""
        hyp = self._hypotheses.get(hypothesis_id)
        if hyp is None or not hyp.promoted_construction_id:
            return False
        hyp.status = "rolled_back"
        hyp.revision += 1
        if workspace is None or not hasattr(workspace, "commit_operations"):
            return True

        ops: list[TransactionOperation] = []
        g = getattr(workspace, "graph", None)
        if g is not None:
            for nid in (hyp.promoted_construction_id, hyp.promoted_skill_id):
                if not nid:
                    continue
                node = g.get_node(nid)
                if isinstance(node, (ConstructionNode, SkillNode)):
                    archived = node.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=archived.id,
                            node_data=archived.model_dump(),
                        )
                    )
        if hyp.prior_construction_snapshot is not None:
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=hyp.promoted_construction_id,
                    node_data=dict(hyp.prior_construction_snapshot),
                )
            )
        if not ops:
            return True
        res = workspace.commit_operations(
            ops, author="construction_rollback", grant=grant, tenant_id=hyp.tenant_id
        )
        return bool(res.is_committed)

    def active_compositional_nodes(
        self, *, language: str = "en", tenant_id: str | None = None
    ) -> list[ConstructionNode]:
        """Collect active promoted compositional constructions for tenant/language."""
        eff_tenant = tenant_id or self._tenant_id
        out: list[ConstructionNode] = []
        for node in self._graph.nodes_by_type(HCIRNodeType.CONSTRUCTION):
            if not isinstance(node, ConstructionNode):
                continue
            if node.lifecycle not in (NodeLifecycle.ACTIVE, NodeLifecycle.VALIDATED):
                continue
            if "compositional_construction" not in node.tags or node.language != language:
                continue
            if getattr(getattr(node, "scope", None), "tenant_id", "default") != eff_tenant:
                continue
            out.append(node)
        return out

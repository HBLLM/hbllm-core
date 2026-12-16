"""Compositional MeaningIR Lowering into Typed HCIR Nodes & Read-Only Queries (ADR 0019)."""

from __future__ import annotations

from typing import Any


def lower_meaning_ir(
    gateway: Any,
    meaning: Any,
    *,
    turn_context: Any | None = None,
) -> tuple[str, Any, str | None]:
    """Lower a compositional MeaningIR into typed HCIR evidence/queries safely.

    Never executes commands embedded in ConditionalClause, QuotationAttribution,
    or non-executable InstructionPlanIR (Meaning != Permission).
    Returns ``(response_text, epistemic_state, committed_node_id)``.
    """
    from hbllm.hcir.graph import EvidenceNode
    from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState
    from hbllm.hcir.language.core.meaning_ir import (
        ComparisonSpec,
        CompoundClause,
        ConditionalClause,
        ConditionalKind,
        IllocutionaryAct,
        InstructionPlanIR,
        PropositionIR,
        QuantifierKind,
        QuestionSpec,
        QuotationAttribution,
    )
    from hbllm.hcir.types import Scope

    root = meaning.root
    speaker = turn_context.speaker_id if turn_context is not None else "human"
    digest = meaning.canonical_digest()
    workspace = gateway._workspace
    graph = gateway._graph

    def _commit_ev(
        claim_text: str,
        tags: list[str],
        props: dict[str, Any],
    ) -> str:
        tenant_id = getattr(workspace, "tenant_id", None) or "default"
        ev = EvidenceNode(
            claim_id=claim_text,
            methodology=f"meaning_ir:{meaning.language}:{claim_text[:80]}",
            confidence=float(meaning.confidence),
            source_uri=f"language://{meaning.language}/{speaker}/{meaning.meaning_id}",
            tags=["language_evidence", meaning.language, speaker, *tags],
            scope=Scope(tenant_id=tenant_id),
            properties={
                "meaning_digest": digest,
                "schema_version": meaning.schema_version,
                "raw_text": meaning.raw_text,
                **props,
            },
        )
        gateway._commit_node(ev, turn_context=turn_context)
        return ev.id

    if isinstance(root, ComparisonSpec) or (
        isinstance(root, QuestionSpec) and isinstance(root.body, ComparisonSpec)
    ):
        cmp_node = root if isinstance(root, ComparisonSpec) else root.body
        assert isinstance(cmp_node, ComparisonSpec)
        is_q = isinstance(root, QuestionSpec)
        l_name = (
            (cmp_node.left_ref.concept_name or cmp_node.left_ref.raw_text or "").strip().lower()
        )
        r_name = (
            (cmp_node.right_ref.concept_name or cmp_node.right_ref.raw_text or "").strip().lower()
            if cmp_node.right_ref
            else ""
        )
        matches_left = [
            getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))
            for n in graph.nodes.values()
            if l_name
            and l_name
            in str(getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))).lower()
            and (not is_q or cmp_node.dimension in str(getattr(n, "claim_id", "")).lower())
        ]
        matches_right = [
            getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))
            for n in graph.nodes.values()
            if r_name
            and r_name
            in str(getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))).lower()
            and (not is_q or cmp_node.dimension in str(getattr(n, "claim_id", "")).lower())
        ]
        has_evidence = (
            bool(matches_left and matches_right) if is_q else bool(matches_left or matches_right)
        )
        if has_evidence:
            l_desc = matches_left[0] if matches_left else f"no recorded details for {l_name}"
            r_desc = matches_right[0] if matches_right else f"no recorded details for {r_name}"
            resp = f"Read-only comparison ({l_name} vs {r_name}): {l_desc}; {r_desc}."
        elif is_q:
            resp = (
                f"I do not have enough evidence to determine whether '{l_name}' is "
                f"{cmp_node.dimension} than '{r_name}'."
            )
        else:
            resp = (
                f"I do not have sufficient stored details to compare "
                f"'{l_name or 'item_1'}' and '{r_name or 'item_2'}' (read-only)."
            )
        ep = CognitiveEpistemicState(
            target_predicate="comparison",
            target_subject=f"{l_name} vs {r_name}".strip(),
            confidence=0.88 if has_evidence else 0.15,
            uncertainty=0.12 if has_evidence else 0.85,
            support_count=len(matches_left) + len(matches_right),
            is_known=has_evidence,
            provenance="read_only_meaning_ir_compare",
        )
        return resp, ep, None

    if isinstance(root, QuotationAttribution):
        spk = (root.speaker_ref.concept_name or root.speaker_ref.raw_text or speaker).strip()
        ev_id = _commit_ev(
            meaning.raw_text.strip(),
            ["reported_speech", f"speaker:{spk}"],
            {
                "illocutionary_act": IllocutionaryAct.QUOTATION.value,
                "reported_speaker": spk,
                "reporting_verb": root.reporting_verb,
                "is_executable": False,
            },
        )
        ep = CognitiveEpistemicState(
            target_predicate=f"reported:{root.reporting_verb}",
            target_subject=spk,
            confidence=0.80,
            uncertainty=0.20,
            support_count=1,
            is_known=True,
            provenance="reported_attribution",
        )
        return f"Noted that {meaning.raw_text.strip().rstrip('.')}.", ep, ev_id

    if isinstance(root, ConditionalClause):
        is_hyp = root.kind in (ConditionalKind.IF, ConditionalKind.UNLESS)
        ev_id = _commit_ev(
            meaning.raw_text.strip(),
            ["conditional_rule" if is_hyp else f"discourse:{root.kind.value}"],
            {
                "conditional_kind": root.kind.value,
                "is_executable": False,
                "illocutionary_act": meaning.illocutionary_act.value,
            },
        )
        ep = CognitiveEpistemicState(
            target_predicate=f"conditional:{root.kind.value}",
            target_subject=meaning.raw_text.strip(),
            confidence=0.85,
            uncertainty=0.15,
            support_count=1,
            is_known=True,
            provenance="conditional_meaning_ir",
        )
        msg = (
            "Understood conditional rule (stored without executing consequent)."
            if is_hyp
            else "Understood."
        )
        return msg, ep, ev_id

    if isinstance(root, PropositionIR):
        theme = root.get_role("theme") or root.get_role("agent")
        subj_name = theme.concept_name if theme and theme.concept_name else "entity"
        q_kind = (
            theme.quantifier.kind.value if theme and theme.quantifier else QuantifierKind.NONE.value
        )
        exc = theme.quantifier.exception_concept if theme and theme.quantifier else None
        ev_id = _commit_ev(
            meaning.raw_text.strip(),
            ["quantified" if q_kind != "none" else "compositional_prop"],
            {
                "predicate": root.predicate,
                "quantifier_kind": q_kind,
                "exception_concept": exc or "",
                "polarity": root.polarity,
                "constraints": [c.description for c in root.constraints],
            },
        )
        ep = CognitiveEpistemicState(
            target_predicate=root.predicate,
            target_subject=subj_name,
            confidence=0.92,
            uncertainty=0.08,
            support_count=1,
            is_known=True,
            provenance="compositional_proposition",
        )
        return "Understood.", ep, ev_id

    if isinstance(root, CompoundClause):
        ev_id = _commit_ev(
            meaning.raw_text.strip(),
            ["compound_clause", f"op:{root.operator.value}"],
            {"operator": root.operator.value, "operand_count": len(root.operands)},
        )
        ep = CognitiveEpistemicState(
            target_predicate=f"compound:{root.operator.value}",
            target_subject="compound_proposition",
            confidence=0.90,
            uncertainty=0.10,
            support_count=max(1, len(root.operands)),
            is_known=True,
            provenance="compositional_compound",
        )
        return "Understood.", ep, ev_id

    if isinstance(root, InstructionPlanIR):
        if not root.is_executable or any(c.negated_side_effect for c in root.constraints):
            ep = CognitiveEpistemicState(
                target_predicate=root.action_predicate,
                target_subject=(
                    (root.target_specs[0].concept_name or "") if root.target_specs else ""
                ),
                confidence=0.90,
                uncertainty=0.10,
                support_count=1,
                is_known=True,
                provenance="constrained_instruction",
            )
            return (
                f"Cannot execute mutating action '{root.action_predicate}' under non-executing/read-only constraint.",
                ep,
                None,
            )

    raise ValueError(f"Unsupported compositional MeaningNode: {type(root).__name__}")

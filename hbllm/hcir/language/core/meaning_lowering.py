"""Safe compositional MeaningIR lowering into HCIR evidence and typed reasoning (FINAL-02)."""

from __future__ import annotations

from typing import Any

from hbllm.hcir.graph import EvidenceNode
from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState
from hbllm.hcir.language.core.meaning_ir import (
    ComparisonSpec,
    CompoundClause,
    ConditionalClause,
    ConditionalKind,
    InstructionPlanIR,
    LogicalOperator,
    MeaningIR,
    PropositionIR,
    QuantifierKind,
    QuestionSpec,
    QuotationAttribution,
)
from hbllm.hcir.language.core.meaning_reasoning import (
    build_meaning_ir_evidence_properties,
    evaluate_meaning_query,
)
from hbllm.hcir.types import Scope


def lower_meaning_ir(
    gateway: Any,
    meaning: MeaningIR,
    *,
    turn_context: Any | None = None,
    grounded: Any | None = None,
) -> tuple[str, Any, str | None]:
    """Lower a compositional MeaningIR into lossless HCIR evidence or typed query evaluation.

    Preserves complete canonical MeaningIR (`schema_version`, children, variables, scope,
    modality, tense, polarity, quantities/units, constraints, spans, attribution, and
    grounding bindings) on every committed EvidenceNode without lossy flattening.
    """
    tenant_id = (
        (getattr(turn_context, "tenant_id", None) if turn_context is not None else None)
        or getattr(gateway._workspace, "tenant_id", None)
        or "default"
    )
    eff_principal = (
        turn_context.effective_principal_id()
        if turn_context is not None
        and callable(getattr(turn_context, "effective_principal_id", None))
        else ""
    )
    speaker = getattr(turn_context, "speaker_id", "human") if turn_context is not None else "human"
    bindings = (
        dict(getattr(grounded, "meaning_ir_bindings", {}) or {}) if grounded is not None else {}
    )
    unresolved = (
        list(getattr(grounded, "unresolved_mentions", ()) or ()) if grounded is not None else []
    )
    grounding_status = (
        "unresolved"
        if (grounded is not None and not getattr(grounded, "grounding_success", True))
        else ("partial" if unresolved else "grounded")
    )

    def _commit_ev(claim: str, tags: list[str], props: dict[str, Any], conf: float = 0.85) -> str:
        full_props = build_meaning_ir_evidence_properties(
            meaning,
            bindings=bindings,
            grounding_status=grounding_status,
            unresolved_mentions=unresolved,
        )
        if eff_principal:
            full_props.setdefault("owner_principal_id", eff_principal)
        full_props.update(props)
        ev = EvidenceNode(
            claim_id=claim,
            methodology=f"meaning_ir:{meaning.schema_version}:{claim}",
            confidence=conf,
            source_uri=f"language://{meaning.language}/{speaker}/{meaning.meaning_id}",
            tags=["language_evidence", meaning.language, speaker, *tags],
            properties=full_props,
            scope=Scope(tenant_id=tenant_id),
        )
        gateway._commit_node(ev, turn_context=turn_context)
        return str(ev.id)

    root = meaning.root

    if isinstance(root, (ComparisonSpec, QuestionSpec)):
        res = evaluate_meaning_query(
            gateway, meaning=meaning, tenant_id=tenant_id, principal_id=eff_principal
        )
        if res is not None:
            return res[0], res[1], None
        ep_unk = CognitiveEpistemicState(
            target_predicate="meaning_ir_query",
            target_subject=meaning.raw_text.strip(),
            confidence=0.0,
            uncertainty=1.0,
            is_known=False,
            provenance="meaning_ir_insufficient_evidence",
        )
        return "I do not have enough verified evidence to answer that.", ep_unk, None

    if isinstance(root, QuotationAttribution):
        spk = root.speaker_ref.concept_name or root.speaker_ref.raw_text or "someone"
        ev_id = _commit_ev(
            meaning.raw_text.strip(),
            ["quotation_attribution", spk.lower()],
            {
                "reported_speaker": spk,
                "reporting_verb": root.reporting_verb,
                "is_executable": False,
                "embedded_truth_asserted": False,
            },
            conf=0.80,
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
                "embedded_truth_asserted": not is_hyp,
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
        subj_name = (
            (theme.concept_name or theme.raw_text)
            if theme and (theme.concept_name or theme.raw_text)
            else "entity"
        )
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
            conf=0.92,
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
        is_or = root.operator == LogicalOperator.OR
        ev_id = _commit_ev(
            meaning.raw_text.strip(),
            ["compound_clause", f"op:{root.operator.value}"],
            {
                "operator": root.operator.value,
                "operand_count": len(root.operands),
                "embedded_truth_asserted": not is_or,
            },
            conf=0.90,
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
        target_name = (
            (root.target_specs[0].concept_name or root.target_specs[0].raw_text or "")
            if root.target_specs
            else ""
        )
        if not root.is_executable or any(c.negated_side_effect for c in root.constraints):
            ep = CognitiveEpistemicState(
                target_predicate=root.action_predicate,
                target_subject=target_name,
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

        dest_name = (
            (root.destination_spec.concept_name or root.destination_spec.raw_text or "")
            if root.destination_spec is not None
            else ""
        )
        ev_id = _commit_ev(
            meaning.raw_text.strip(),
            ["instruction_plan", root.action_predicate.lower()],
            {
                "action_predicate": root.action_predicate,
                "target": target_name,
                "targets": [t.concept_name or t.raw_text or "" for t in root.target_specs],
                "destination": dest_name,
                "modality": root.modality,
                "is_executable": True,
                "constraints": [c.description for c in root.constraints],
            },
            conf=0.90,
        )
        ep = CognitiveEpistemicState(
            target_predicate=root.action_predicate,
            target_subject=target_name,
            confidence=0.90,
            uncertainty=0.10,
            support_count=1,
            is_known=True,
            provenance="instruction_plan_ir",
        )
        return (
            f"Planned executable action '{root.action_predicate}'"
            + (f" on '{target_name}'." if target_name else "."),
            ep,
            ev_id,
        )

    raise ValueError(f"Unsupported compositional MeaningNode: {type(root).__name__}")

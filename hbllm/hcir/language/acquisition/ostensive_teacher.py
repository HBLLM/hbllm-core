"""Ostensive Teacher and Error Correction Interface for A17.

Handles high-weight ostensive teaching ("This is a cup") and negative corrections
("No, that is not an apple. That is a ball"), updating candidate hypothesis sets.
"""

from __future__ import annotations

from hbllm.hcir.graph import CognitiveGraph, PhysicalEntityNode
from hbllm.hcir.language.acquisition.lexical_hypothesis import (
    EvidenceSourceType,
    LexicalEvidence,
    LexicalHypothesisSet,
    LexicalTargetType,
)
from hbllm.hcir.language.acquisition.scoring import apply_evidence_to_candidate


class OstensiveTeacher:
    """Processes explicit teacher demonstrations and corrections."""

    def __init__(self, graph: CognitiveGraph) -> None:
        self._graph = graph

    def teach_positive(
        self,
        token: str,
        hypothesis_set: LexicalHypothesisSet,
        entity_id: str,
        language: str = "en",
        speaker: str = "teacher",
        timestamp: float = 0.0,
    ) -> LexicalEvidence:
        """Process explicit ostensive teaching: 'This is a <token>'."""
        entity = self._graph.get_node(entity_id)
        if not isinstance(entity, PhysicalEntityNode) or not entity.entity_type.strip():
            raise ValueError(
                f"Unresolved or non-physical entity '{entity_id}' for ostensive teaching"
            )
        cat_name = entity.entity_type

        candidate = hypothesis_set.add_or_get_candidate(
            target_type=LexicalTargetType.CONCEPT,
            target_id=cat_name,
            timestamp=timestamp,
        )

        evidence = LexicalEvidence(
            source_type=EvidenceSourceType.OSTENSIVE_POSITIVE,
            token=token,
            language=language,
            target_type=LexicalTargetType.CONCEPT,
            target_value=cat_name,
            is_positive=True,
            context_entities=[entity_id],
            speaker=speaker,
            timestamp=timestamp,
        )
        apply_evidence_to_candidate(candidate, evidence)
        return evidence

    def teach_negative_correction(
        self,
        token: str,
        incorrect_target: str,
        hypothesis_set: LexicalHypothesisSet,
        correct_token: str | None = None,
        correct_target: str | None = None,
        language: str = "en",
        speaker: str = "teacher",
        timestamp: float = 0.0,
        *,
        correct_hypothesis_set: LexicalHypothesisSet | None = None,
    ) -> list[LexicalEvidence]:
        """Process teacher correction atomically: validate both sets before applying mutations."""
        if not token or hypothesis_set.token != token:
            raise ValueError(
                f"hypothesis_set.token '{hypothesis_set.token}' does not match token '{token}'"
            )

        target_hyp_set: LexicalHypothesisSet | None = None
        resolved_token: str = token
        if correct_target:
            resolved_token = correct_token if correct_token is not None else token
            if resolved_token != token:
                if correct_hypothesis_set is None:
                    raise ValueError(
                        f"correct_token '{resolved_token}' differs from '{token}' "
                        "without correct_hypothesis_set"
                    )
                if correct_hypothesis_set.token != resolved_token:
                    raise ValueError(
                        f"correct_hypothesis_set.token '{correct_hypothesis_set.token}' "
                        f"does not match correct_token '{resolved_token}'"
                    )
                if correct_hypothesis_set.language != language:
                    raise ValueError(
                        f"correct_hypothesis_set.language '{correct_hypothesis_set.language}' "
                        f"does not match language '{language}'"
                    )
                target_hyp_set = correct_hypothesis_set
            else:
                target_hyp_set = hypothesis_set

        evidence_list: list[LexicalEvidence] = []

        # 1. Apply negative contradiction to incorrect candidate (only after all validation succeeds)
        c_incorrect = hypothesis_set.get_candidate(LexicalTargetType.CONCEPT, incorrect_target)
        if c_incorrect is not None:
            ev_neg = LexicalEvidence(
                source_type=EvidenceSourceType.OSTENSIVE_NEGATIVE,
                token=token,
                language=language,
                target_type=LexicalTargetType.CONCEPT,
                target_value=incorrect_target,
                is_positive=False,
                speaker=speaker,
                timestamp=timestamp,
            )
            apply_evidence_to_candidate(c_incorrect, ev_neg)
            evidence_list.append(ev_neg)

        # 2. If correct target provided, strengthen the target token's own hypothesis set
        if correct_target and target_hyp_set is not None:
            c_correct = target_hyp_set.add_or_get_candidate(
                target_type=LexicalTargetType.CONCEPT,
                target_id=correct_target,
                timestamp=timestamp,
            )
            ev_pos = LexicalEvidence(
                source_type=EvidenceSourceType.OSTENSIVE_POSITIVE,
                token=resolved_token,
                language=target_hyp_set.language,
                target_type=LexicalTargetType.CONCEPT,
                target_value=correct_target,
                is_positive=True,
                speaker=speaker,
                timestamp=timestamp,
            )
            apply_evidence_to_candidate(c_correct, ev_pos)
            evidence_list.append(ev_pos)

        return evidence_list

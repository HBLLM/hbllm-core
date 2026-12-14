"""Contrastive Learner and Lexical Contrast Graph for A17.

Identifies distinguishing feature dimensions between competing concepts
and maintains the Lexical Contrast Graph (cup != bowl, apple != ball).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.language.acquisition.lexical_hypothesis import (
    EvidenceSourceType,
    LexicalEvidence,
    LexicalHypothesisSet,
    LexicalTargetType,
)
from hbllm.hcir.language.acquisition.scoring import apply_evidence_to_candidate


@dataclass
class ContrastiveRelation:
    """A directed contrast relation between two concepts or lexical items."""

    source_token: str
    target_token: str
    relation_type: str  # "DIFFERENT_FROM" | "SIMILAR_TO"
    distinguishing_features: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    confidence: float = 0.8
    timestamp: float = 0.0


class ContrastiveLearner:
    """Discovers boundaries between similar concepts and builds Lexical Contrast Graphs."""

    def __init__(self) -> None:
        self._contrast_graph: list[ContrastiveRelation] = []

    @property
    def contrast_relations(self) -> list[ContrastiveRelation]:
        return list(self._contrast_graph)

    def learn_contrast(
        self,
        token_a: str,
        token_b: str,
        proto_a: dict[str, Any],
        proto_b: dict[str, Any],
        hyp_set_a: LexicalHypothesisSet | None = None,
        hyp_set_b: LexicalHypothesisSet | None = None,
        timestamp: float = 0.0,
        *,
        target_a: str | None = None,
        target_b: str | None = None,
    ) -> ContrastiveRelation:
        """Extract the minimal distinguishing feature delta between two concepts and record contrast."""
        distinguishing: dict[str, tuple[Any, Any]] = {}

        # Scan all keys in proto_a and proto_b
        all_keys = set(proto_a.keys()) | set(proto_b.keys())
        for k in all_keys:
            val_a = proto_a.get(k)
            val_b = proto_b.get(k)
            if val_a != val_b:
                distinguishing[k] = (val_a, val_b)

        if not distinguishing:
            return ContrastiveRelation(
                source_token=token_a,
                target_token=token_b,
                relation_type="UNCERTAIN_EQUIVALENCE",
                distinguishing_features={},
                confidence=0.0,
                timestamp=timestamp,
            )

        relation = ContrastiveRelation(
            source_token=token_a,
            target_token=token_b,
            relation_type="DIFFERENT_FROM",
            distinguishing_features=distinguishing,
            confidence=0.85,
            timestamp=timestamp,
        )
        self._contrast_graph.append(relation)

        # Strengthen contrastive support only on the specific target concept candidate per token
        expected_target_a = target_a or token_a
        if hyp_set_a is not None:
            cand_a = hyp_set_a.get_candidate(LexicalTargetType.CONCEPT, expected_target_a)
            if cand_a is not None:
                ev_a = LexicalEvidence(
                    source_type=EvidenceSourceType.CONTRASTIVE,
                    token=token_a,
                    language=hyp_set_a.language,
                    target_type=LexicalTargetType.CONCEPT,
                    target_value=distinguishing,
                    is_positive=True,
                    timestamp=timestamp,
                )
                apply_evidence_to_candidate(cand_a, ev_a)

        expected_target_b = target_b or token_b
        if hyp_set_b is not None:
            cand_b = hyp_set_b.get_candidate(LexicalTargetType.CONCEPT, expected_target_b)
            if cand_b is not None:
                ev_b = LexicalEvidence(
                    source_type=EvidenceSourceType.CONTRASTIVE,
                    token=token_b,
                    language=hyp_set_b.language,
                    target_type=LexicalTargetType.CONCEPT,
                    target_value=distinguishing,
                    is_positive=True,
                    timestamp=timestamp,
                )
                apply_evidence_to_candidate(cand_b, ev_b)

        return relation

    def get_contrasts_for_token(self, token: str) -> list[ContrastiveRelation]:
        """Find all recorded contrasts for a given lexical token."""
        return [
            r for r in self._contrast_graph if r.source_token == token or r.target_token == token
        ]

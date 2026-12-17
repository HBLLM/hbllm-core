"""Contrastive Learner and Language-Scoped Lexical Contrast Graph.

Identifies distinguishing feature dimensions between competing concepts
and maintains language-scoped ContrastiveRelations (HB-073, LICC-020).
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
    """A directed, language-scoped contrast relation between two concepts or tokens."""

    source_token: str
    target_token: str
    relation_type: str  # "DIFFERENT_FROM" | "SIMILAR_TO" | "UNCERTAIN_EQUIVALENCE"
    distinguishing_features: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    confidence: float = 0.8
    timestamp: float = 0.0
    language: str = "en"


class ContrastiveLearner:
    """Discovers boundaries between concepts and maintains language-scoped contrast graphs."""

    def __init__(self) -> None:
        self._contrast_graph: list[ContrastiveRelation] = []
        self._seen_keys: set[tuple[str, str, str, str]] = set()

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
        language: str | None = None,
        speaker: str = "contrastive_learner",
    ) -> ContrastiveRelation:
        """Extract minimal distinguishing feature delta and record language-scoped contrast."""
        if (
            hyp_set_a is not None
            and hyp_set_b is not None
            and hyp_set_a.language != hyp_set_b.language
        ):
            raise ValueError(
                f"Cross-language contrast requires matching hypothesis languages: "
                f"'{hyp_set_a.language}' != '{hyp_set_b.language}'"
            )
        eff_lang = language or (
            hyp_set_a.language
            if hyp_set_a is not None
            else (hyp_set_b.language if hyp_set_b is not None else "en")
        )

        distinguishing: dict[str, tuple[Any, Any]] = {}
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
                language=eff_lang,
            )

        # Calibrated confidence from ratio of separating attributes (strictly bounded)
        delta_ratio = len(distinguishing) / max(1, len(all_keys))
        calibrated_conf = round(0.55 + 0.40 * delta_ratio, 4)

        relation = ContrastiveRelation(
            source_token=token_a,
            target_token=token_b,
            relation_type="DIFFERENT_FROM",
            distinguishing_features=distinguishing,
            confidence=calibrated_conf,
            timestamp=timestamp,
            language=eff_lang,
        )
        pair_key = (
            eff_lang,
            token_a.lower(),
            token_b.lower(),
            repr(sorted(distinguishing.items())),
        )
        if pair_key not in self._seen_keys:
            self._seen_keys.add(pair_key)
            self._contrast_graph.append(relation)

        expected_target_a = target_a or token_a
        if hyp_set_a is not None:
            cand_a = hyp_set_a.get_candidate(LexicalTargetType.CONCEPT, expected_target_a)
            if cand_a is not None:
                ev_a = LexicalEvidence(
                    source_type=EvidenceSourceType.CONTRASTIVE,
                    token=token_a,
                    language=hyp_set_a.language,
                    target_type=LexicalTargetType.CONCEPT,
                    target_id=expected_target_a,
                    target_value=distinguishing,
                    is_positive=True,
                    speaker=speaker,
                    tenant_id=hyp_set_a.tenant_id,
                    scene_id=f"contrast:{eff_lang}:{token_a}:{token_b}",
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
                    target_id=expected_target_b,
                    target_value=distinguishing,
                    is_positive=True,
                    speaker=speaker,
                    tenant_id=hyp_set_b.tenant_id,
                    scene_id=f"contrast:{eff_lang}:{token_a}:{token_b}",
                    timestamp=timestamp,
                )
                apply_evidence_to_candidate(cand_b, ev_b)

        return relation

    def get_contrasts_for_token(
        self, token: str, *, language: str | None = None
    ) -> list[ContrastiveRelation]:
        """Find recorded contrasts for a token, scoped to ``language`` when specified."""
        norm = token.strip().lower()
        return [
            r
            for r in self._contrast_graph
            if (r.source_token.lower() == norm or r.target_token.lower() == norm)
            and (language is None or r.language == language)
        ]

"""Epistemic Lexical Hypothesis Data Structures for Grounded Language Learning.

Defines the epistemic candidate types, evidence source categories with
content-addressed event IDs and source-independence tracking, competing
hypothesis sets, and versioned provenance-backed LexicalSense representations
(A17, HB-072, HB-073, LICC-019, LICC-020).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class LexicalTargetType(str, Enum):
    """Semantic target categories for lexical hypotheses."""

    CONCEPT = "concept"  # Category / Noun prototype (e.g. cylinder, cup)
    INDIVIDUAL = "individual"  # Specific physical entity instance (e.g. instance_42)
    PROPERTY = "property"  # Attribute / Adjective (e.g. color=red, size=large)
    RELATION = "relation"  # Spatial / Prepositional link (e.g. ON, INSIDE, UNDER)
    ACTION = "action"  # Agentive state transition (e.g. PUSH, LIFT, DROP)
    EVENT = "event"  # Non-agentive state transition (e.g. FALL, COLLISION, RAIN)


class LexicalCandidateStatus(str, Enum):
    """Lifecycle status of a lexical candidate or committed sense."""

    UNKNOWN = "unknown"
    HYPOTHESIS = "hypothesis"
    TENTATIVE = "tentative"
    GROUNDED = "grounded"
    CONTRADICTED = "contradicted"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"


class EvidenceSourceType(str, Enum):
    """Epistemic source types with calibrated epistemic weights."""

    OSTENSIVE_POSITIVE = "ostensive_positive"  # Weight: 1.0 (Teacher: "This is a cup")
    OSTENSIVE_NEGATIVE = "ostensive_negative"  # Weight: 1.2 (Teacher: "No, that is not an apple")
    CROSS_SITUATIONAL = "cross_situational"  # Weight: 0.4 (Incidental multi-scene co-occurrence)
    CONTRASTIVE = "contrastive"  # Weight: 0.8 (Explicit contrast cup != bowl)
    PREDICTIVE = "predictive"  # Weight: 0.9 (Forward prediction verified)
    ACTION_TRANSITION = "action_transition"  # Weight: 0.85 (Temporal delta s_t0 -> s_t1)
    SPATIAL_RELATIONAL = "spatial_relational"  # Weight: 0.75 (Topological graph alignment)
    CONTEXTUAL = "contextual"  # Weight: 0.3 (Discourse context)


SOURCE_WEIGHTS: dict[EvidenceSourceType, float] = {
    EvidenceSourceType.OSTENSIVE_POSITIVE: 1.0,
    EvidenceSourceType.OSTENSIVE_NEGATIVE: 1.2,
    EvidenceSourceType.CROSS_SITUATIONAL: 0.4,
    EvidenceSourceType.CONTRASTIVE: 0.8,
    EvidenceSourceType.PREDICTIVE: 0.9,
    EvidenceSourceType.ACTION_TRANSITION: 0.85,
    EvidenceSourceType.SPATIAL_RELATIONAL: 0.75,
    EvidenceSourceType.CONTEXTUAL: 0.3,
}


def compute_evidence_event_id(
    *,
    tenant_id: str,
    speaker: str,
    source_id: str,
    scene_id: str,
    token: str,
    language: str,
    target_type: LexicalTargetType,
    target_id: str,
    source_type: EvidenceSourceType,
    is_positive: bool,
    target_value: Any,
    context_entities: list[str],
    state_delta: dict[str, Any],
    timestamp: float,
) -> str:
    """Compute a globally unique stable content-addressed evidence event ID."""
    eff_source = source_id.strip() or speaker.strip() or "unknown_source"
    if scene_id.strip():
        eff_scene = f"explicit:{scene_id.strip()}"
    else:
        ctx_part = sorted({str(e) for e in context_entities})
        delta_part = json.dumps(state_delta or {}, sort_keys=True, default=str)
        eff_scene = f"auto:{','.join(ctx_part)}:{delta_part}:{round(float(timestamp), 6)}"

    canonical = json.dumps(
        {
            "tenant_id": tenant_id,
            "speaker": speaker,
            "source_id": eff_source,
            "scene": eff_scene,
            "token": token.strip().lower(),
            "language": language,
            "target_type": target_type.value,
            "target_id": target_id,
            "source_type": source_type.value,
            "is_positive": bool(is_positive),
            "target_value": repr(target_value),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.blake2b(canonical.encode("utf-8"), digest_size=12).hexdigest()
    return f"ev_{digest}"


def compute_sense_key(
    *,
    tenant_id: str,
    language: str,
    token: str,
    target_type: LexicalTargetType,
    target_id: str,
) -> str:
    """Canonical scoped lexical sense key preventing duplicate active IDs."""
    return json.dumps(
        [
            tenant_id or "default",
            language or "en",
            token.strip().lower(),
            target_type.value,
            target_id,
        ],
        separators=(",", ":"),
    )


def compute_sense_id(sense_key: str) -> str:
    """Deterministic HCIR node/sense ID derived from canonical scoped ``sense_key``."""
    digest = hashlib.blake2b(sense_key.encode("utf-8"), digest_size=12).hexdigest()
    return f"sense_{digest}"


@dataclass(frozen=True)
class LexicalEvidence:
    """An observation event providing provenance-bound evidence for/against hypotheses."""

    id: str = ""
    source_type: EvidenceSourceType = EvidenceSourceType.CROSS_SITUATIONAL
    token: str = ""
    language: str = "en"
    target_type: LexicalTargetType = LexicalTargetType.CONCEPT
    target_value: Any = None
    is_positive: bool = True
    context_entities: list[str] = field(default_factory=list)
    state_delta: dict[str, Any] = field(default_factory=dict)
    speaker: str = "teacher"
    timestamp: float = 0.0
    # Package C calibration & provenance extensions (LICC-020)
    target_id: str = ""
    tenant_id: str = "default"
    source_id: str = ""
    scene_id: str = ""
    correlation_group: str = ""
    source_trust: float = 1.0
    custom_weight: float | None = None
    valid_from: float | None = None
    valid_until: float | None = None

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            eff_target_id = self.target_id or (
                str(self.target_value) if isinstance(self.target_value, str) else ""
            )
            generated = compute_evidence_event_id(
                tenant_id=self.tenant_id,
                speaker=self.speaker,
                source_id=self.source_id,
                scene_id=self.scene_id,
                token=self.token,
                language=self.language,
                target_type=self.target_type,
                target_id=eff_target_id,
                source_type=self.source_type,
                is_positive=self.is_positive,
                target_value=self.target_value,
                context_entities=list(self.context_entities),
                state_delta=dict(self.state_delta),
                timestamp=self.timestamp,
            )
            object.__setattr__(self, "id", generated)

    @property
    def scene_signature(self) -> str:
        """Content hash of scene entities/delta ignoring timestamps for repeat detection."""
        ctx_part = sorted({str(e) for e in self.context_entities})
        delta_part = json.dumps(self.state_delta or {}, sort_keys=True, default=str)
        raw = f"{self.speaker}|{self.source_id or self.speaker}|{','.join(ctx_part)}|{delta_part}"
        return hashlib.blake2b(raw.encode("utf-8"), digest_size=8).hexdigest()

    @property
    def epistemic_weight(self) -> float:
        if self.custom_weight is not None:
            return float(self.custom_weight)
        return SOURCE_WEIGHTS.get(self.source_type, 0.4)


TARGET_TYPE_PRIORITY: dict[LexicalTargetType, int] = {
    LexicalTargetType.CONCEPT: 1,
    LexicalTargetType.PROPERTY: 2,
    LexicalTargetType.ACTION: 3,
    LexicalTargetType.RELATION: 4,
    LexicalTargetType.EVENT: 5,
    LexicalTargetType.INDIVIDUAL: 6,
}


@dataclass
class LexicalCandidate:
    """A single hypothesis within a competing hypothesis set."""

    target_type: LexicalTargetType
    target_id: str
    target_value: Any = None
    support_weight: float = 0.0
    contradiction_weight: float = 0.0
    predictive_score: float = 0.5
    evidence_ids: list[str] = field(default_factory=list)
    contradiction_ids: list[str] = field(default_factory=list)
    evidence_fingerprints: dict[str, tuple[Any, ...]] = field(default_factory=dict)
    first_observed: float = 0.0
    last_updated: float = 0.0
    status: LexicalCandidateStatus = LexicalCandidateStatus.HYPOTHESIS
    # Source-independence & correlated repeat tracking (LICC-020)
    independent_sources: set[str] = field(default_factory=set)
    source_support_totals: dict[str, float] = field(default_factory=dict)
    correlated_group_counts: dict[str, int] = field(default_factory=dict)
    scene_signature_counts: dict[str, int] = field(default_factory=dict)
    last_scene_sig: str = ""
    effective_positive_samples: float = 0.0

    @property
    def raw_score(self) -> float:
        """Unclamped score for precise ranking and margin calculation."""
        pred_delta = (self.predictive_score - 0.5) * 0.5
        return 0.1 + self.support_weight - (1.5 * self.contradiction_weight) + pred_delta

    @property
    def total_score(self) -> float:
        """Deterministic bounded composite score in [0.0, 1.0]."""
        return max(0.0, min(1.0, self.raw_score))

    @property
    def effective_sample_size(self) -> float:
        """Effective independent sample size accounting for correlated observations."""
        pos_eff = (
            self.effective_positive_samples
            if self.effective_positive_samples > 0.0
            else float(len(self.evidence_ids))
        )
        return pos_eff + float(len(self.contradiction_ids))

    @property
    def confidence(self) -> float:
        """Quantitative confidence metric bounded in [0.0, 1.0] using ESS."""
        pos_eff = (
            self.effective_positive_samples
            if self.effective_positive_samples > 0.0
            else float(len(self.evidence_ids))
        )
        total_eff = pos_eff + float(len(self.contradiction_ids))
        if total_eff <= 0.0:
            return 0.0
        ratio = pos_eff / total_eff
        return max(0.0, min(1.0, ratio * min(1.0, self.support_weight / 1.2)))


@dataclass
class LexicalHypothesisSet:
    """A set of competing lexical candidates for a single token in a language & tenant."""

    token: str
    language: str
    candidates: list[LexicalCandidate] = field(default_factory=list)
    tenant_id: str = "default"

    def get_candidate(
        self, target_type: LexicalTargetType, target_id: str
    ) -> LexicalCandidate | None:
        for c in self.candidates:
            if c.target_type == target_type and c.target_id == target_id:
                return c
        return None

    def add_or_get_candidate(
        self,
        target_type: LexicalTargetType,
        target_id: str,
        target_value: Any = None,
        timestamp: float = 0.0,
    ) -> LexicalCandidate:
        existing = self.get_candidate(target_type, target_id)
        if existing is not None:
            return existing
        cand = LexicalCandidate(
            target_type=target_type,
            target_id=target_id,
            target_value=target_value,
            first_observed=timestamp,
            last_updated=timestamp,
        )
        self.candidates.append(cand)
        return cand

    def ranked_candidates(self) -> list[LexicalCandidate]:
        """Deterministic ranking with strict tie-breaking order."""
        return sorted(
            self.candidates,
            key=lambda c: (
                -c.raw_score,
                -c.predictive_score,
                -c.support_weight,
                TARGET_TYPE_PRIORITY.get(c.target_type, 10),
                len(c.contradiction_ids),
                c.first_observed,
                c.target_id,
            ),
        )

    @property
    def winner(self) -> LexicalCandidate | None:
        ranked = self.ranked_candidates()
        return ranked[0] if ranked else None

    @property
    def runner_up(self) -> LexicalCandidate | None:
        ranked = self.ranked_candidates()
        return ranked[1] if len(ranked) > 1 else None

    @property
    def margin_of_victory(self) -> float:
        w = self.winner
        r = self.runner_up
        if not w:
            return 0.0
        if not r:
            return max(0.0, w.raw_score)
        return max(0.0, w.raw_score - r.raw_score)

    @property
    def is_ambiguous(self) -> bool:
        """True if top candidates are closely contested."""
        if not self.winner or not self.runner_up:
            return False
        return self.margin_of_victory < 0.20 and self.winner.total_score > 0.3


@dataclass
class LexicalSense:
    """A committed, authoritative grounded lexical entry in HCIR with revision history."""

    id: str = ""
    token: str = ""
    language: str = "en"
    target_type: LexicalTargetType = LexicalTargetType.CONCEPT
    target_id: str = ""
    target_value: Any = None
    supporting_evidence_ids: list[str] = field(default_factory=list)
    contradicting_evidence_ids: list[str] = field(default_factory=list)
    contrast_ids: list[str] = field(default_factory=list)
    predictive_score: float = 0.5
    comprehension_confidence: float = 0.0
    generation_confidence: float = 0.0
    status: LexicalCandidateStatus = LexicalCandidateStatus.TENTATIVE
    first_observed_event: float = 0.0
    last_updated_event: float = 0.0
    # Durable revision & independence provenance (LICC-019 / LICC-020)
    tenant_id: str = "default"
    sense_key: str = ""
    revision: int = 1
    version_history: list[dict[str, Any]] = field(default_factory=list)
    evidence_events: list[dict[str, Any]] = field(default_factory=list)
    independent_source_count: int = 1
    effective_sample_size: float = 1.0
    superseded_by: str | None = None

    def __post_init__(self) -> None:
        if not self.sense_key:
            self.sense_key = compute_sense_key(
                tenant_id=self.tenant_id,
                language=self.language,
                token=self.token,
                target_type=self.target_type,
                target_id=self.target_id,
            )
        if not self.id:
            self.id = compute_sense_id(self.sense_key)

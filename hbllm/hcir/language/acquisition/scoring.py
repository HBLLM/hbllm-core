"""Deterministic Bounded Scoring and Epistemic Status Resolution for A17.

Implements the explicit scoring function and deterministic tie-breaking logic
for evaluating competing lexical hypotheses.
"""

from __future__ import annotations

import math

from hbllm.hcir.language.acquisition.lexical_hypothesis import (
    LexicalCandidate,
    LexicalCandidateStatus,
    LexicalEvidence,
)


def apply_evidence_to_candidate(
    candidate: LexicalCandidate,
    evidence: LexicalEvidence,
) -> None:
    """Update candidate weights idempotently upon observing LexicalEvidence."""
    ev_id = evidence.id.strip() if isinstance(evidence.id, str) else ""
    if not ev_id:
        raise ValueError("LexicalEvidence.id must be non-empty")

    weight = evidence.epistemic_weight
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(f"Invalid epistemic_weight type: {type(weight).__name__}")
    weight_val = float(weight)
    if not math.isfinite(weight_val) or weight_val < 0.0:
        raise ValueError(f"Invalid epistemic_weight: {weight!r}")

    fingerprint = (
        bool(evidence.is_positive),
        round(weight_val, 6),
        str(evidence.source_type),
        evidence.token,
        evidence.language,
        str(evidence.target_type),
        repr(evidence.target_value),
    )

    if ev_id in candidate.evidence_fingerprints:
        if candidate.evidence_fingerprints[ev_id] != fingerprint:
            raise ValueError(f"Conflicting payload for duplicate evidence id '{ev_id}'")
        return

    if ev_id in candidate.evidence_ids:
        if not evidence.is_positive:
            raise ValueError(f"Conflicting polarity for duplicate evidence id '{ev_id}'")
        candidate.evidence_fingerprints[ev_id] = fingerprint
        return
    if ev_id in candidate.contradiction_ids:
        if evidence.is_positive:
            raise ValueError(f"Conflicting polarity for duplicate evidence id '{ev_id}'")
        candidate.evidence_fingerprints[ev_id] = fingerprint
        return

    candidate.evidence_fingerprints[ev_id] = fingerprint
    if evidence.is_positive:
        candidate.support_weight += weight_val
        candidate.evidence_ids.append(ev_id)
    else:
        candidate.contradiction_weight += weight_val
        candidate.contradiction_ids.append(ev_id)

    candidate.last_updated = evidence.timestamp
    update_candidate_status(candidate)


def update_candidate_status(candidate: LexicalCandidate) -> None:
    """Derive epistemic candidate status from evidence weights and confidence."""
    # If contradictions decisively overwhelm support
    if round(candidate.contradiction_weight, 4) >= round(candidate.support_weight + 0.79, 4):
        candidate.status = LexicalCandidateStatus.CONTRADICTED
        return

    # If contradiction count is high and support is zero/negligible
    if len(candidate.contradiction_ids) >= 2 and candidate.support_weight < 0.3:
        candidate.status = LexicalCandidateStatus.REJECTED
        return

    # Fast map / initial hypothesis: 1 weak observation
    if len(candidate.evidence_ids) == 1 and candidate.support_weight < 0.6:
        candidate.status = LexicalCandidateStatus.HYPOTHESIS
        return

    # Tentative status: moderate support or moderate confidence
    if candidate.support_weight >= 0.6 and candidate.confidence < 0.70:
        candidate.status = LexicalCandidateStatus.TENTATIVE
        return

    # Grounded status: strong support and high confidence
    if candidate.support_weight >= 1.2 and candidate.confidence >= 0.70:
        candidate.status = LexicalCandidateStatus.GROUNDED
        return

    candidate.status = LexicalCandidateStatus.TENTATIVE

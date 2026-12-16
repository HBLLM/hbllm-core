"""Deterministic Bounded Scoring, Calibration & Epistemic Status Resolution.

Implements validated evidence ingestion, Kish Effective Sample Size (ESS)
attenuation for correlated repeats vs independent sources, candidate target
verification, poisoning resistance, and lifecycle status transitions
(A17, HB-072, HB-073, LICC-020).
"""

from __future__ import annotations

import math

from hbllm.hcir.language.acquisition.lexical_hypothesis import (
    EvidenceSourceType,
    LexicalCandidate,
    LexicalCandidateStatus,
    LexicalEvidence,
)

_CORRELATION_RHO = 0.82
_SINGLE_LOW_TRUST_CAP = 0.70
_LOW_TRUST_THRESHOLD = 0.70


def _kish_marginal_increment(count_after: int, rho: float = _CORRELATION_RHO) -> float:
    """Marginal ESS contribution for k-th correlated observation under Kish formula."""
    if count_after <= 1:
        return 1.0
    prev_k = count_after - 1
    ess_prev = prev_k / (1.0 + (prev_k - 1) * rho)
    ess_curr = count_after / (1.0 + (count_after - 1) * rho)
    return max(0.0, ess_curr - ess_prev)


def apply_evidence_to_candidate(
    candidate: LexicalCandidate,
    evidence: LexicalEvidence,
) -> None:
    """Update candidate weights idempotently with target, trust, & ESS calibration."""
    ev_id = evidence.id.strip() if isinstance(evidence.id, str) else ""
    if not ev_id:
        raise ValueError("LexicalEvidence.id must be non-empty")

    # 1. Target type & explicit target_id validation (LICC-020)
    if evidence.target_type != candidate.target_type:
        raise ValueError(
            f"Evidence target_type '{evidence.target_type.value}' does not match "
            f"candidate '{candidate.target_type.value}'"
        )
    if evidence.target_id and evidence.target_id != candidate.target_id:
        raise ValueError(
            f"Evidence target_id '{evidence.target_id}' does not match "
            f"candidate '{candidate.target_id}'"
        )

    # 2. Finite weight, trust, & temporal validity validation
    raw_w = (
        evidence.custom_weight if evidence.custom_weight is not None else evidence.epistemic_weight
    )
    if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
        raise ValueError(f"Invalid epistemic_weight type: {type(raw_w).__name__}")
    weight_val = float(raw_w)
    if not math.isfinite(weight_val) or weight_val < 0.0 or weight_val > 2.0:
        raise ValueError(f"Invalid epistemic_weight: {raw_w!r}")

    trust_raw = evidence.source_trust
    if isinstance(trust_raw, bool) or not isinstance(trust_raw, (int, float)):
        raise ValueError(f"Invalid source_trust type: {type(trust_raw).__name__}")
    trust_val = float(trust_raw)
    if not math.isfinite(trust_val) or trust_val < 0.0 or trust_val > 1.0:
        raise ValueError(f"Invalid source_trust: {trust_raw!r}")

    if evidence.valid_from is not None and evidence.valid_until is not None:
        if float(evidence.valid_from) > float(evidence.valid_until):
            raise ValueError("Invalid temporal validity window: valid_from > valid_until")
    if evidence.valid_from is not None and evidence.timestamp < float(evidence.valid_from):
        raise ValueError("Evidence timestamp precedes valid_from")
    if evidence.valid_until is not None and evidence.timestamp > float(evidence.valid_until):
        raise ValueError("Evidence timestamp expired past valid_until")

    fingerprint = (
        bool(evidence.is_positive),
        round(weight_val, 6),
        round(trust_val, 6),
        str(evidence.source_type),
        evidence.token.lower(),
        evidence.language,
        str(evidence.target_type),
        evidence.target_id,
        evidence.speaker,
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
    eff_source = f"{evidence.tenant_id}:{evidence.source_id or evidence.speaker}"

    if evidence.is_positive:
        scaled_weight = weight_val * trust_val

        # Determine source/scene correlation factor
        ess_gain = 1.0
        if evidence.correlation_group:
            gkey = f"grp:{evidence.tenant_id}:{evidence.correlation_group}"
            new_cnt = candidate.correlated_group_counts.get(gkey, 0) + 1
            candidate.correlated_group_counts[gkey] = new_cnt
            ess_gain = _kish_marginal_increment(new_cnt)
        else:
            scene_sig = evidence.scene_signature
            # Back-to-back or isolated repeats of exact same scene without distinct scenes attenuate
            prior_same_sig = candidate.scene_signature_counts.get(scene_sig, 0)
            is_single_scene_repeat = (
                prior_same_sig >= 1
                and evidence.source_type == EvidenceSourceType.CROSS_SITUATIONAL
                and (
                    len(candidate.scene_signature_counts) <= 1
                    or candidate.last_scene_sig == scene_sig
                )
            )
            candidate.scene_signature_counts[scene_sig] = prior_same_sig + 1
            candidate.last_scene_sig = scene_sig
            if is_single_scene_repeat:
                ess_gain = _kish_marginal_increment(prior_same_sig + 1)

        eff_weight = scaled_weight * ess_gain

        # Low-trust / uncorroborated single-source poisoning cap
        prior_src_total = candidate.source_support_totals.get(eff_source, 0.0)
        if trust_val < _LOW_TRUST_THRESHOLD:
            allowed_headroom = max(0.0, _SINGLE_LOW_TRUST_CAP - prior_src_total)
            eff_weight = min(eff_weight, allowed_headroom)
        candidate.source_support_totals[eff_source] = prior_src_total + eff_weight
        candidate.independent_sources.add(eff_source)
        candidate.effective_positive_samples += ess_gain if eff_weight > 0.0 else 0.0
        candidate.support_weight += eff_weight
        candidate.evidence_ids.append(ev_id)
    else:
        candidate.contradiction_weight += weight_val * max(0.25, trust_val)
        candidate.contradiction_ids.append(ev_id)

    candidate.last_updated = evidence.timestamp
    update_candidate_status(candidate)


def update_candidate_status(candidate: LexicalCandidate) -> None:
    """Derive epistemic candidate status from calibrated ESS weights and confidence."""
    if round(candidate.contradiction_weight, 4) >= round(candidate.support_weight + 0.79, 4):
        candidate.status = LexicalCandidateStatus.CONTRADICTED
        return

    if len(candidate.contradiction_ids) >= 2 and candidate.support_weight < 0.3:
        candidate.status = LexicalCandidateStatus.REJECTED
        return

    if len(candidate.evidence_ids) == 1 and candidate.support_weight < 0.6:
        candidate.status = LexicalCandidateStatus.HYPOTHESIS
        return

    if candidate.support_weight >= 0.6 and candidate.confidence < 0.70:
        candidate.status = LexicalCandidateStatus.TENTATIVE
        return

    if candidate.support_weight >= 1.2 and candidate.confidence >= 0.70:
        candidate.status = LexicalCandidateStatus.GROUNDED
        return

    candidate.status = LexicalCandidateStatus.TENTATIVE

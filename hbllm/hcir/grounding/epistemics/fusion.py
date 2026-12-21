from __future__ import annotations

import math
from dataclasses import dataclass, field

from hbllm.hcir.grounding.contracts.evidence import (
    EvidenceRecord,
    resolve_and_validate_likelihood_ratio,
)


def _validated_likelihood_ratio(record: EvidenceRecord) -> float:
    """Validate finite, strictly positive, polarity-consistent likelihood ratio."""
    strength = record.evidence_strength
    if (
        isinstance(strength, bool)
        or not isinstance(strength, (int, float))
        or not math.isfinite(float(strength))
        or not (0.0 <= float(strength) <= 1.0)
    ):
        raise ValueError(f"Invalid evidence_strength on {record.evidence_id!r}: {strength!r}")

    lr_val = resolve_and_validate_likelihood_ratio(
        record.calibrated_likelihood, record.relation, record.likelihood_ratio
    )
    return max(0.001, min(1000.0, lr_val))


@dataclass(frozen=True)
class FusionResult:
    """The result of multi-source Bayesian evidence fusion across dependency groups."""

    posterior_probability: float
    effective_evidence_strength: float
    independent_group_count: int
    total_evidence_count: int
    group_summaries: dict[str, dict[str, float]] = field(default_factory=dict)
    support_strength: float = 0.0
    refute_strength: float = 0.0
    has_conflict: bool = False
    epistemic_state: str = "unknown"


class DependencyGroupEvidenceFusion:
    """Bayesian evidence fusion engine enforcing strict dependency-group isolation.

    Prevents artificial Bayesian inflation when multiple perception models evaluate
    the same raw sensory data or share underlying neural backbones. Aggregates evidence
    intra-group first, then applies Bayesian updating across independent groups.
    """

    def __init__(self, default_prior: float = 0.5) -> None:
        if not (0.0 < default_prior < 1.0):
            raise ValueError(f"default_prior must be strictly in (0.0, 1.0), got {default_prior}")
        self._default_prior = default_prior

    def fuse(
        self,
        evidence_records: list[EvidenceRecord],
        prior_probability: float | None = None,
    ) -> FusionResult:
        """Executes dependency-group clustered Bayesian updating in log-odds space."""
        prior = prior_probability if prior_probability is not None else self._default_prior
        if not math.isfinite(prior) or not (0.0 < prior < 1.0):
            raise ValueError(f"prior_probability must be finite and in (0.0, 1.0), got {prior!r}")

        if not evidence_records:
            return FusionResult(
                posterior_probability=prior,
                effective_evidence_strength=0.0,
                independent_group_count=0,
                total_evidence_count=0,
            )

        prior_clamped = max(0.001, min(0.999, prior))
        log_odds = math.log(prior_clamped / (1.0 - prior_clamped))

        # 1. Cluster by dependency group after upfront validation
        groups: dict[str, list[EvidenceRecord]] = {}
        validated_lrs: dict[int, float] = {}
        for idx, record in enumerate(evidence_records):
            validated_lrs[idx] = _validated_likelihood_ratio(record)
            groups.setdefault(record.dependency_group, []).append(record)

        lr_by_id = {id(record): validated_lrs[idx] for idx, record in enumerate(evidence_records)}
        group_summaries: dict[str, dict[str, float]] = {}
        one_minus_strength_product = 1.0
        one_minus_support_product = 1.0
        one_minus_refute_product = 1.0

        # 2. Intra-group aggregation & inter-group log-odds Bayesian updating
        for group_id, records in groups.items():
            total_weight = sum(r.evidence_strength for r in records)
            if total_weight > 0.0:
                weighted_log_lr = (
                    sum(math.log(lr_by_id[id(r)]) * r.evidence_strength for r in records)
                    / total_weight
                )
                group_lr = math.exp(weighted_log_lr)
                group_likelihood = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, weighted_log_lr))))
            else:
                group_likelihood = sum(r.calibrated_likelihood for r in records) / len(records)
                p_clamped = max(0.001, min(0.999, group_likelihood))
                weighted_log_lr = math.log(p_clamped / (1.0 - p_clamped))
                group_lr = math.exp(weighted_log_lr)

            group_strength = max(r.evidence_strength for r in records)
            one_minus_strength_product *= 1.0 - group_strength
            if weighted_log_lr > 1e-6:
                one_minus_support_product *= 1.0 - group_strength
            elif weighted_log_lr < -1e-6:
                one_minus_refute_product *= 1.0 - group_strength

            group_summaries[group_id] = {
                "records_count": float(len(records)),
                "aggregated_likelihood": group_likelihood,
                "group_strength": group_strength,
                "group_likelihood_ratio": group_lr,
            }

            # 3. Inter-group Bayesian update in log-odds space: log(LR^S) = S * log(LR)
            log_odds += group_strength * weighted_log_lr

        # Convert clamped log-odds back to posterior probability without overflow/NaN
        if not math.isfinite(log_odds):
            posterior = 0.5
        else:
            log_odds_clamped = max(-30.0, min(30.0, log_odds))
            posterior = 1.0 / (1.0 + math.exp(-log_odds_clamped))
            posterior = max(0.001, min(0.999, posterior))
        effective_strength = (
            1.0 - one_minus_strength_product if math.isfinite(one_minus_strength_product) else 0.0
        )
        support_strength = max(
            0.0,
            min(
                1.0,
                1.0 - one_minus_support_product
                if math.isfinite(one_minus_support_product)
                else 0.0,
            ),
        )
        refute_strength = max(
            0.0,
            min(
                1.0,
                1.0 - one_minus_refute_product if math.isfinite(one_minus_refute_product) else 0.0,
            ),
        )
        has_conflict = support_strength >= 0.3 and refute_strength >= 0.3
        if has_conflict:
            epistemic_state = "conflicted"
        elif posterior > 0.55:
            epistemic_state = "supported"
        elif posterior < 0.45:
            epistemic_state = "refuted"
        else:
            epistemic_state = "unknown"

        return FusionResult(
            posterior_probability=posterior,
            effective_evidence_strength=max(0.0, min(1.0, effective_strength)),
            independent_group_count=len(groups),
            total_evidence_count=len(evidence_records),
            group_summaries=group_summaries,
            support_strength=support_strength,
            refute_strength=refute_strength,
            has_conflict=has_conflict,
            epistemic_state=epistemic_state,
        )

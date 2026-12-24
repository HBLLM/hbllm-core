from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import StrEnum

from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource


class ClockDomain(StrEnum):
    """Explicit clock basis for temporal grounding and alignment (CU-011 / CU-028)."""

    WALL_UTC = "wall_utc"
    MONOTONIC = "monotonic"
    SIMULATION = "simulation"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class TemporalSpan:
    """Typed finite time interval with explicit clock domain and uncertainty."""

    start_s: float
    end_s: float
    clock_domain: ClockDomain = ClockDomain.UNKNOWN
    uncertainty_s: float = 0.0

    def __post_init__(self) -> None:
        for name, val in (
            ("start_s", self.start_s),
            ("end_s", self.end_s),
            ("uncertainty_s", self.uncertainty_s),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(f"{name} must be a finite number, got {val!r}")
        if float(self.end_s) < float(self.start_s):
            raise ValueError(f"end_s ({self.end_s}) must be >= start_s ({self.start_s})")
        if float(self.uncertainty_s) < 0.0:
            raise ValueError(f"uncertainty_s must be >= 0, got {self.uncertainty_s!r}")

    def comparable_with(self, other: TemporalSpan) -> bool:
        """Return True only when both spans share a known, identical clock domain."""
        return (
            self.clock_domain != ClockDomain.UNKNOWN
            and other.clock_domain != ClockDomain.UNKNOWN
            and self.clock_domain == other.clock_domain
        )


def resolve_and_validate_likelihood_ratio(
    calibrated_posterior: float,
    relation: EvidenceRelation,
    explicit_lr: float | None = None,
) -> float:
    """Single coherent validation & derivation rule for Bayesian likelihood ratios.

    Ensures identical directional semantics at ingestion, calibration, and fusion:
    - ``NEUTRAL``: ``lr == 1.0``
    - ``REFUTES``: ``0 < lr <= 1.0``; if derived, ``calibrated_posterior >= 0.5`` is required
      so weak refutation probabilities never silently flip into supporting odds ``> 1.0``.
    - ``SUPPORTS``: ``lr > 0``; an explicit ``lr`` cannot contradict ``calibrated_posterior >= 0.5``.
    """
    if (
        isinstance(calibrated_posterior, bool)
        or not isinstance(calibrated_posterior, (int, float))
        or not math.isfinite(float(calibrated_posterior))
        or not (0.0 <= float(calibrated_posterior) <= 1.0)
    ):
        raise ValueError(
            f"calibrated_likelihood must be in range [0.0, 1.0] (finite), got {calibrated_posterior!r}"
        )
    eff_posterior = float(calibrated_posterior)

    if explicit_lr is not None:
        if (
            isinstance(explicit_lr, bool)
            or not isinstance(explicit_lr, (int, float))
            or not math.isfinite(float(explicit_lr))
            or float(explicit_lr) <= 0.0
        ):
            raise ValueError(f"likelihood_ratio must be finite and > 0, got {explicit_lr!r}")
        lr_val = float(explicit_lr)
        if relation == EvidenceRelation.SUPPORTS and eff_posterior >= 0.5 and lr_val < 1.0:
            raise ValueError(
                f"SUPPORTS evidence with calibrated_likelihood >= 0.5 cannot have likelihood_ratio < 1.0 (got {lr_val!r})"
            )
        if relation == EvidenceRelation.REFUTES and lr_val > 1.0:
            raise ValueError(
                f"REFUTES evidence cannot have likelihood_ratio > 1.0 (got {lr_val!r})"
            )
        if relation == EvidenceRelation.NEUTRAL and not math.isclose(
            lr_val, 1.0, rel_tol=1e-6, abs_tol=1e-6
        ):
            raise ValueError(f"NEUTRAL evidence must have likelihood_ratio == 1.0 (got {lr_val!r})")
        return lr_val

    if relation == EvidenceRelation.NEUTRAL:
        return 1.0
    if relation == EvidenceRelation.REFUTES:
        if eff_posterior < 0.5:
            raise ValueError(
                f"REFUTES evidence requires calibrated_likelihood >= 0.5 (or explicit likelihood_ratio <= 1.0), got {eff_posterior!r}"
            )
        p_clamped = max(0.5, min(0.999, eff_posterior))
        return (1.0 - p_clamped) / p_clamped

    p_clamped = max(0.001, min(0.999, eff_posterior))
    return p_clamped / (1.0 - p_clamped)


@dataclass(frozen=True)
class EvidenceRecord:
    """Normalized evidence produced by a perception adapter or model.

    Separates perceptual scores, calibrated likelihoods / posteriors, and intrinsic sensor
    precision. Explicitly groups models sharing identical input data or encoder
    backbones into `dependency_group` to prevent artificial Bayesian inflation.
    Tracks explicit polarity via `EvidenceRelation` (SUPPORTS, REFUTES, NEUTRAL).
    """

    evidence_id: str
    observation_id: str
    source_channel_id: str
    modality: ModalitySource
    model_name: str
    model_version: str
    dependency_group: str
    perceptual_score: float
    calibrated_likelihood: float = 0.5
    evidence_strength: float = 1.0
    provenance_hash: str = ""
    timestamp: float = 0.0
    relation: EvidenceRelation = EvidenceRelation.SUPPORTS
    calibrated_posterior: float | None = None
    likelihood_ratio: float | None = None
    calibration_profile: str | None = None
    confidence_kind: str = "calibrated_posterior"
    clock_domain: ClockDomain = ClockDomain.UNKNOWN

    def __post_init__(self) -> None:
        if not self.evidence_id:
            raise ValueError("evidence_id must be non-empty")
        if not self.observation_id:
            raise ValueError("observation_id must be non-empty")
        if not self.dependency_group:
            raise ValueError("dependency_group must be non-empty")

        # Preserve distinct likelihood P(E|H) vs posterior P(H|E) when both are supplied (CU-R10).
        eff_posterior = (
            self.calibrated_posterior
            if self.calibrated_posterior is not None
            else self.calibrated_likelihood
        )
        eff_likelihood = (
            self.calibrated_likelihood if self.calibrated_likelihood is not None else eff_posterior
        )
        object.__setattr__(self, "calibrated_posterior", eff_posterior)
        object.__setattr__(self, "calibrated_likelihood", eff_likelihood)

        # Validate score bounds [0.0, 1.0]
        for name, val in [
            ("perceptual_score", self.perceptual_score),
            ("calibrated_likelihood", self.calibrated_likelihood),
            ("calibrated_posterior", self.calibrated_posterior),
            ("evidence_strength", self.evidence_strength),
        ]:
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or not (0.0 <= float(val) <= 1.0)
            ):
                raise ValueError(f"{name} must be in range [0.0, 1.0] (finite), got {val!r}")

        eff_lr = resolve_and_validate_likelihood_ratio(
            eff_likelihood, self.relation, self.likelihood_ratio
        )
        object.__setattr__(self, "likelihood_ratio", eff_lr)

        if (
            isinstance(self.timestamp, bool)
            or not isinstance(self.timestamp, (int, float))
            or not math.isfinite(float(self.timestamp))
            or float(self.timestamp) < 0.0
        ):
            raise ValueError(
                f"timestamp must be a finite non-negative number, got {self.timestamp!r}"
            )
        if float(self.timestamp) == 0.0:
            object.__setattr__(self, "timestamp", time.time())

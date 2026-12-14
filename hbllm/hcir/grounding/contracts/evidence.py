from __future__ import annotations

import math
import time
from dataclasses import dataclass

from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource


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

    def __post_init__(self) -> None:
        if not self.evidence_id:
            raise ValueError("evidence_id must be non-empty")
        if not self.observation_id:
            raise ValueError("observation_id must be non-empty")
        if not self.dependency_group:
            raise ValueError("dependency_group must be non-empty")

        # Synchronize calibrated_posterior and calibrated_likelihood
        eff_posterior = (
            self.calibrated_posterior
            if self.calibrated_posterior is not None
            else self.calibrated_likelihood
        )
        object.__setattr__(self, "calibrated_posterior", eff_posterior)
        object.__setattr__(self, "calibrated_likelihood", eff_posterior)

        # Validate score bounds [0.0, 1.0]
        for name, val in [
            ("perceptual_score", self.perceptual_score),
            ("calibrated_likelihood", self.calibrated_likelihood),
            ("evidence_strength", self.evidence_strength),
        ]:
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or not (0.0 <= float(val) <= 1.0)
            ):
                raise ValueError(f"{name} must be in range [0.0, 1.0] (finite), got {val!r}")

        # Validate explicit likelihood_ratio or compute from posterior/polarity
        if self.likelihood_ratio is not None:
            raw_lr = self.likelihood_ratio
            if (
                isinstance(raw_lr, bool)
                or not isinstance(raw_lr, (int, float))
                or not math.isfinite(float(raw_lr))
                or float(raw_lr) <= 0.0
            ):
                raise ValueError(f"likelihood_ratio must be finite and > 0, got {raw_lr!r}")
            lr_val = float(raw_lr)
            if (
                self.relation == EvidenceRelation.SUPPORTS
                and float(eff_posterior) >= 0.5
                and lr_val < 1.0
            ):
                raise ValueError(
                    f"SUPPORTS evidence with calibrated_likelihood >= 0.5 cannot have likelihood_ratio < 1.0 (got {lr_val!r})"
                )
            if self.relation == EvidenceRelation.REFUTES and lr_val > 1.0:
                raise ValueError(
                    f"REFUTES evidence cannot have likelihood_ratio > 1.0 (got {lr_val!r})"
                )
            if self.relation == EvidenceRelation.NEUTRAL and not math.isclose(
                lr_val, 1.0, rel_tol=1e-6, abs_tol=1e-6
            ):
                raise ValueError(
                    f"NEUTRAL evidence must have likelihood_ratio == 1.0 (got {lr_val!r})"
                )
            object.__setattr__(self, "likelihood_ratio", lr_val)
        else:
            p_clamped = max(0.001, min(0.999, eff_posterior))
            base_lr = p_clamped / (1.0 - p_clamped)
            if self.relation == EvidenceRelation.REFUTES:
                eff_lr = 1.0 / base_lr
            elif self.relation == EvidenceRelation.NEUTRAL:
                eff_lr = 1.0
            else:
                eff_lr = base_lr
            object.__setattr__(self, "likelihood_ratio", eff_lr)

        if self.timestamp <= 0.0:
            object.__setattr__(self, "timestamp", time.time())

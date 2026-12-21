from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from hbllm.hcir.grounding.contracts.evidence import (
    EvidenceRecord,
    resolve_and_validate_likelihood_ratio,
)

_ALLOWED_EVAL_SPLITS = frozenset({"heldout", "validation", "test"})
DEFAULT_MAX_CALIBRATION_ECE = 0.15


@dataclass(frozen=True)
class CalibrationFitArtifact:
    """Trusted empirical fit & held-out evaluation artifact verified by SHA-256 + manifest binding (CU-R10)."""

    artifact_id: str
    eval_split: str
    sample_size: int
    eval_ece: float
    artifact_digest: str
    max_ece: float = DEFAULT_MAX_CALIBRATION_ECE
    model_name: str = ""
    fit_dataset: str = ""
    slope: float | None = None
    intercept: float | None = None
    prior_prob: float | None = None

    def verify_bytes(self, raw_bytes: bytes) -> bool:
        """Verify SHA-256 digest AND parsed JSON manifest fields against declared parameters."""
        if not raw_bytes or self.sample_size < 30:
            return False
        if self.eval_split not in _ALLOWED_EVAL_SPLITS:
            return False
        if not (0.0 <= float(self.eval_ece) <= float(self.max_ece)):
            return False
        if hashlib.sha256(raw_bytes).hexdigest() != self.artifact_digest:
            return False
        import json as _json

        try:
            manifest = _json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return False
        if not isinstance(manifest, dict):
            return False
        if (
            not self.model_name.strip()
            or not self.fit_dataset.strip()
            or self.slope is None
            or self.intercept is None
            or self.prior_prob is None
        ):
            return False

        def _finite_non_bool(val: object) -> float | None:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return None
            fv = float(val)
            return fv if math.isfinite(fv) else None

        m_n = manifest.get("n")
        if isinstance(m_n, bool) or not isinstance(m_n, int) or m_n != int(self.sample_size):
            return False
        m_ece = _finite_non_bool(manifest.get("ece"))
        m_slope = _finite_non_bool(manifest.get("slope"))
        m_intercept = _finite_non_bool(manifest.get("intercept"))
        m_prior = _finite_non_bool(manifest.get("prior_prob"))
        if m_ece is None or m_slope is None or m_intercept is None or m_prior is None:
            return False
        if str(manifest.get("split") or "") != self.eval_split:
            return False
        if not math.isclose(m_ece, float(self.eval_ece), abs_tol=1e-9):
            return False
        if str(manifest.get("model_name") or "") != self.model_name:
            return False
        if str(manifest.get("dataset") or "") != self.fit_dataset:
            return False
        if not math.isclose(m_slope, float(self.slope), abs_tol=1e-6):
            return False
        if not math.isclose(m_intercept, float(self.intercept), abs_tol=1e-6):
            return False
        if not math.isclose(m_prior, float(self.prior_prob), abs_tol=1e-6):
            return False
        return True


@dataclass(frozen=True)
class PlattProfile:
    """Platt scaling parameters with explicit empirical fit & evaluation provenance (CU-R10).

    The Platt sigmoid outputs a neutral-prior evidence score ``P0(H|E)`` so that
    ``LR = P0 / (1 - P0)`` for ``SUPPORTS`` and ``(1 - P0) / P0`` for ``REFUTES``,
    followed by Bayes prior-odds updating using ``prior_prob``.
    """

    slope: float
    intercept: float
    fitted: bool = False
    fit_dataset: str = ""
    fit_sample_size: int = 0
    prior_prob: float = 0.5
    fit_artifact_digest: str = ""
    eval_ece: float | None = None
    eval_split: str = ""
    artifact_verified: bool = False

    def __post_init__(self) -> None:
        if not (math.isfinite(float(self.slope)) and math.isfinite(float(self.intercept))):
            raise ValueError("PlattProfile slope and intercept must be finite")
        if (
            isinstance(self.prior_prob, bool)
            or not isinstance(self.prior_prob, (int, float))
            or not math.isfinite(float(self.prior_prob))
            or not (0.0 < float(self.prior_prob) < 1.0)
        ):
            raise ValueError(f"PlattProfile prior_prob must be in (0, 1), got {self.prior_prob!r}")
        if int(self.fit_sample_size) < 0:
            raise ValueError("PlattProfile fit_sample_size must be >= 0")
        if self.eval_ece is not None:
            if (
                isinstance(self.eval_ece, bool)
                or not isinstance(self.eval_ece, (int, float))
                or not math.isfinite(float(self.eval_ece))
                or not (0.0 <= float(self.eval_ece) <= 1.0)
            ):
                raise ValueError(f"PlattProfile eval_ece must be in [0, 1], got {self.eval_ece!r}")


class EvidenceCalibrator:
    """Transforms raw detector confidence scores into neutral-prior P0(H|E), LR & Bayes posteriors P(H|E).

    Built-in profiles carry ``fitted=False`` and are labeled ``heuristic_profile``
    (never ``calibrated_posterior``). Only empirically fitted profiles backed by a
    verified ``CalibrationFitArtifact`` (bytes SHA-256 match, held-out split, ``n >= 30``,
    ``eval_ece <= max_ece``) emit ``calibrated_posterior`` (CU-R10).
    """

    def __init__(self, *, max_ece: float = DEFAULT_MAX_CALIBRATION_ECE) -> None:
        self._max_ece = float(max_ece)
        self._verified_artifacts: dict[str, CalibrationFitArtifact] = {}
        self._profiles: dict[str, PlattProfile] = {
            "default": PlattProfile(slope=4.0, intercept=-2.0, fitted=False),
            "overconfident_vision": PlattProfile(slope=3.0, intercept=-1.8, fitted=False),
            "conservative_audio": PlattProfile(slope=5.0, intercept=-2.2, fitted=False),
        }

    def register_verified_artifact(
        self, artifact: CalibrationFitArtifact, raw_bytes: bytes
    ) -> bool:
        """Verify and register an empirical evaluation artifact by SHA-256 of actual bytes."""
        if not artifact.verify_bytes(raw_bytes):
            return False
        self._verified_artifacts[artifact.artifact_digest] = artifact
        return True

    def register_profile(
        self,
        model_name: str,
        slope: float,
        intercept: float,
        *,
        fitted: bool = False,
        fit_dataset: str = "",
        fit_sample_size: int = 0,
        prior_prob: float = 0.5,
        fit_artifact_digest: str = "",
        eval_ece: float | None = None,
        eval_split: str = "",
    ) -> None:
        """Register a calibration profile with optional verified empirical fit provenance."""
        verified_art = (
            self._verified_artifacts.get(fit_artifact_digest) if fit_artifact_digest else None
        )
        is_verified = (
            fitted
            and verified_art is not None
            and bool(fit_dataset.strip())
            and fit_sample_size >= 30
            and verified_art.sample_size == fit_sample_size
            and eval_ece is not None
            and 0.0 <= float(eval_ece) <= self._max_ece
            and math.isclose(float(eval_ece), float(verified_art.eval_ece), abs_tol=1e-9)
            and verified_art.eval_split in _ALLOWED_EVAL_SPLITS
            and (not eval_split or eval_split == verified_art.eval_split)
            and bool(verified_art.model_name.strip())
            and verified_art.model_name == model_name
            and bool(verified_art.fit_dataset.strip())
            and verified_art.fit_dataset == fit_dataset
            and verified_art.slope is not None
            and math.isclose(float(slope), float(verified_art.slope), abs_tol=1e-6)
            and verified_art.intercept is not None
            and math.isclose(float(intercept), float(verified_art.intercept), abs_tol=1e-6)
            and verified_art.prior_prob is not None
            and math.isclose(float(prior_prob), float(verified_art.prior_prob), abs_tol=1e-6)
        )
        self._profiles[model_name] = PlattProfile(
            slope=slope,
            intercept=intercept,
            fitted=fitted,
            fit_dataset=fit_dataset,
            fit_sample_size=fit_sample_size,
            prior_prob=prior_prob,
            fit_artifact_digest=fit_artifact_digest,
            eval_ece=eval_ece,
            eval_split=eval_split or (verified_art.eval_split if verified_art else ""),
            artifact_verified=is_verified,
        )

    def get_profile(self, model_name: str) -> PlattProfile:
        return self._profiles.get(model_name, self._profiles["default"])

    def calibrate(self, raw_score: float, model_name: str = "default") -> float:
        """Apply Platt scaling to map a raw score [0.0, 1.0] to neutral-prior P0(H|E)."""
        if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
            return 0.5
        score_f = float(raw_score)
        if not math.isfinite(score_f):
            return 0.5
        clamped_score = max(0.0, min(1.0, score_f))
        profile = self.get_profile(model_name)

        logit = profile.slope * clamped_score + profile.intercept
        if not math.isfinite(logit):
            return 0.5
        clipped_logit = max(-15.0, min(15.0, logit))
        calibrated = 1.0 / (1.0 + math.exp(-clipped_logit))
        if not math.isfinite(calibrated):
            return 0.5

        return max(0.001, min(0.999, calibrated))

    def calibrate_record(self, record: EvidenceRecord) -> EvidenceRecord:
        """Return an EvidenceRecord separating neutral-prior score P0(H|E), LR, and Bayes posterior P(H|E)."""
        raw_score = record.perceptual_score
        profile = self.get_profile(record.model_name)
        is_valid_score = (
            not isinstance(raw_score, bool)
            and isinstance(raw_score, (int, float))
            and math.isfinite(float(raw_score))
            and 0.0 <= float(raw_score) <= 1.0
        )
        if not is_valid_score:
            # Invalid/out-of-range/unmeasured scores MUST yield neutral LR=1.0 and retain prior (CU-R10).
            profile_name = "uncalibrated_fallback"
            conf_kind = "unmeasured"
            calibrated_lik = 0.5
            calibrated_post = float(profile.prior_prob)
            lr = 1.0
        else:
            calibrated_lik = self.calibrate(raw_score, model_name=record.model_name)
            if record.model_name in self._profiles:
                profile_name = record.model_name
                if (
                    profile.artifact_verified
                    and profile.fitted
                    and profile.fit_sample_size >= 30
                    and bool(profile.fit_dataset.strip())
                    and bool(profile.fit_artifact_digest.strip())
                    and profile.eval_ece is not None
                    and 0.0 <= float(profile.eval_ece) <= self._max_ece
                ):
                    conf_kind = "calibrated_posterior"
                else:
                    conf_kind = "heuristic_profile"
            else:
                profile_name = "default"
                conf_kind = "heuristic_default"
            lr = resolve_and_validate_likelihood_ratio(calibrated_lik, record.relation)
            prior_odds = profile.prior_prob / (1.0 - profile.prior_prob)
            post_odds = lr * prior_odds
            calibrated_post = max(0.001, min(0.999, post_odds / (1.0 + post_odds)))

        return EvidenceRecord(
            evidence_id=record.evidence_id,
            observation_id=record.observation_id,
            source_channel_id=record.source_channel_id,
            modality=record.modality,
            model_name=record.model_name,
            model_version=record.model_version,
            dependency_group=record.dependency_group,
            perceptual_score=record.perceptual_score if is_valid_score else 0.5,
            calibrated_likelihood=calibrated_lik,
            calibrated_posterior=calibrated_post,
            likelihood_ratio=lr,
            evidence_strength=record.evidence_strength,
            relation=record.relation,
            calibration_profile=profile_name,
            confidence_kind=conf_kind,
            clock_domain=record.clock_domain,
            provenance_hash=record.provenance_hash,
            timestamp=record.timestamp,
        )

"""Epistemic Realization Policy for A16.

Translates rich cognitive EpistemicState into calibrated natural language verbalization
policies, selecting appropriate hedges and certainty markers.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)


class TruthState(StrEnum):
    """Resolved four-valued truth state for an epistemic query or verification."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"
    CONFLICTED = "conflicted"


class EpistemicVerbalizationLevel(StrEnum):
    """Calibrated levels of epistemic certainty for surface verbalization."""

    CERTAIN = "certain"  # Direct assertion ("The cup is on the table.")
    PROBABLE = "probable"  # Probable hedge ("The cup is probably on the table.")
    PLAUSIBLE = "plausible"  # Plausible hedge ("I think the cup may be on the table.")
    UNCERTAIN = (
        "uncertain"  # Explicit uncertainty ("I am not certain, but it might be on the table.")
    )
    CONTRADICTED = "contradicted"  # Expressing conflict ("There is conflicting evidence about whether the cup is on the table.")
    INSUFFICIENT_EVIDENCE = "unknown"  # Complete knowledge gap ("I do not have enough evidence to determine whether the cup is on the table.")


@dataclass(frozen=True)
class EpistemicRealizationDecision:
    """Unified epistemic decision combining verbalization level, truth state, and hedge."""

    level: EpistemicVerbalizationLevel
    truth_state: TruthState
    effective_confidence: float
    degree_hedge: str | None = None
    should_assert_affirmative: bool = False
    should_negate: bool = False
    should_abstain: bool = False
    is_contradicted: bool = False
    is_verification: bool = False


@dataclass
class CognitiveEpistemicState:
    """Rich multi-factor epistemic evaluation object from A11."""

    target_predicate: str
    target_subject: str
    target_object: str | None = None
    confidence: float = 0.0  # 0.0 to 1.0
    uncertainty: float = 1.0  # 0.0 to 1.0
    support_count: int = 0  # Number of supporting evidence nodes
    contradiction_count: int = 0  # Number of contradicting evidence nodes
    freshness: float = 1.0  # 0.0 to 1.0 (recency of evidence)
    source_quality: float = 1.0  # Provider reliability score
    is_known: bool = True  # False if knowledge gap / unobserved
    raw_belief_value: Any = None
    provenance: str = ""
    semantic_degree: float | None = None
    degree_hedge: str | None = None
    ignorance: float | None = None
    conflict: float | None = None
    truth_state: TruthState | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Fail closed on NaN, infinite, non-numeric, or out-of-range epistemic fields."""
        for fname in ("confidence", "uncertainty", "freshness", "source_quality"):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(
                    f"CognitiveEpistemicState.{fname} must be finite numeric, got {val!r}"
                )
            fval = float(val)
            if fval < 0.0 or fval > 1.0:
                raise ValueError(
                    f"CognitiveEpistemicState.{fname} must be in [0.0, 1.0], got {fval!r}"
                )

        for opt_name in ("semantic_degree", "ignorance", "conflict"):
            opt_val = getattr(self, opt_name)
            if opt_val is not None:
                if (
                    isinstance(opt_val, bool)
                    or not isinstance(opt_val, (int, float))
                    or not math.isfinite(opt_val)
                ):
                    raise ValueError(
                        f"CognitiveEpistemicState.{opt_name} must be finite numeric or None, got {opt_val!r}"
                    )
                fopt = float(opt_val)
                if fopt < 0.0 or fopt > 1.0:
                    raise ValueError(
                        f"CognitiveEpistemicState.{opt_name} must be in [0.0, 1.0], got {fopt!r}"
                    )

        for cname in ("support_count", "contradiction_count"):
            cval = getattr(self, cname)
            if isinstance(cval, bool) or not isinstance(cval, int) or cval < 0:
                raise ValueError(f"CognitiveEpistemicState.{cname} must be int >= 0, got {cval!r}")

        if self.truth_state is not None and not isinstance(self.truth_state, TruthState):
            self.truth_state = TruthState(self.truth_state)

    def resolved_truth_state(self) -> TruthState:
        """Resolve the four-valued truth state without allowing silent UNKNOWN->TRUE promotion."""
        self.validate()
        if self.truth_state is not None:
            return self.truth_state
        if self.contradiction_count > 0 and self.contradiction_count >= self.support_count:
            return TruthState.CONFLICTED
        if not self.is_known or self.support_count == 0:
            return TruthState.UNKNOWN
        if self.raw_belief_value is False:
            return TruthState.FALSE
        return TruthState.TRUE


class EpistemicRealizationPolicy:
    """Evaluates multi-factor EpistemicState and assigns verbalization policy.

    Usage::

        policy = EpistemicRealizationPolicy()
        level = policy.evaluate(epistemic_state)
        # -> EpistemicVerbalizationLevel.PROBABLE
    """

    def __init__(
        self,
        certain_threshold: float = 0.92,
        probable_threshold: float = 0.70,
        plausible_threshold: float = 0.40,
    ) -> None:
        for tname, tval in (
            ("certain_threshold", certain_threshold),
            ("probable_threshold", probable_threshold),
            ("plausible_threshold", plausible_threshold),
        ):
            if (
                isinstance(tval, bool)
                or not isinstance(tval, (int, float))
                or not math.isfinite(tval)
                or float(tval) < 0.0
                or float(tval) > 1.0
            ):
                raise ValueError(f"{tname} must be finite float in [0.0, 1.0], got {tval!r}")
        if not (plausible_threshold <= probable_threshold <= certain_threshold):
            raise ValueError(
                "Policy thresholds must satisfy plausible <= probable <= certain, "
                f"got ({plausible_threshold}, {probable_threshold}, {certain_threshold})"
            )
        self._certain_threshold = float(certain_threshold)
        self._probable_threshold = float(probable_threshold)
        self._plausible_threshold = float(plausible_threshold)

    def select_degree_hedge(
        self,
        semantic_degree: float | None,
        explicit_hedge: str | None = None,
    ) -> str | None:
        """Map graded fuzzy truth degree independently of Bayesian epistemic certainty."""
        if explicit_hedge:
            return str(explicit_hedge).strip().lower() or None
        if semantic_degree is None:
            return None
        if (
            isinstance(semantic_degree, bool)
            or not isinstance(semantic_degree, (int, float))
            or not math.isfinite(semantic_degree)
        ):
            raise ValueError(f"semantic_degree must be finite numeric, got {semantic_degree!r}")
        deg = float(semantic_degree)
        if deg < 0.0 or deg > 1.0:
            raise ValueError(f"semantic_degree must be in [0.0, 1.0], got {deg!r}")
        if deg >= 0.85:
            return None
        if deg >= 0.55:
            return "somewhat"
        if deg >= 0.30:
            return "slightly"
        return "barely"

    def evaluate_two_dimensional(
        self, state: CognitiveEpistemicState
    ) -> tuple[EpistemicVerbalizationLevel, str | None]:
        """Return orthogonal `(epistemic_level, degree_hedge)` pair (ADR 006 D2)."""
        return self.evaluate(state), self.select_degree_hedge(
            state.semantic_degree, state.degree_hedge
        )

    def evaluate(self, state: CognitiveEpistemicState) -> EpistemicVerbalizationLevel:
        """Determine verbalization level from multi-dimensional epistemic state."""
        state.validate()
        truth = state.resolved_truth_state()

        # 1. Contradiction detected (checked before zero-support so equal/higher contradiction wins)
        if truth == TruthState.CONFLICTED or (
            state.contradiction_count > 0 and state.contradiction_count >= state.support_count
        ):
            return EpistemicVerbalizationLevel.CONTRADICTED

        # 2. Unknown / Knowledge gap / Zero-support fails closed
        if truth == TruthState.UNKNOWN or not state.is_known or state.support_count == 0:
            return EpistemicVerbalizationLevel.INSUFFICIENT_EVIDENCE

        # 3. Freshness / Staleness decay
        effective_confidence = (
            float(state.confidence) * float(state.freshness) * float(state.source_quality)
        )

        # 4. Certainty bands
        if effective_confidence >= self._certain_threshold and state.contradiction_count == 0:
            return EpistemicVerbalizationLevel.CERTAIN
        if effective_confidence >= self._probable_threshold:
            return EpistemicVerbalizationLevel.PROBABLE
        if effective_confidence >= self._plausible_threshold:
            return EpistemicVerbalizationLevel.PLAUSIBLE
        return EpistemicVerbalizationLevel.UNCERTAIN

    def decide(
        self,
        state: CognitiveEpistemicState,
        *,
        is_verification: bool = False,
    ) -> EpistemicRealizationDecision:
        """Return a unified epistemic decision driving realizer gating and surface selection."""
        level = self.evaluate(state)
        truth = state.resolved_truth_state()
        deg_hedge = self.select_degree_hedge(state.semantic_degree, state.degree_hedge)
        effective_confidence = (
            float(state.confidence) * float(state.freshness) * float(state.source_quality)
        )
        is_contradicted = (
            level == EpistemicVerbalizationLevel.CONTRADICTED or truth == TruthState.CONFLICTED
        )
        should_abstain = (
            level
            in (
                EpistemicVerbalizationLevel.INSUFFICIENT_EVIDENCE,
                EpistemicVerbalizationLevel.UNCERTAIN,
            )
            or truth == TruthState.UNKNOWN
        )
        should_negate = (
            truth == TruthState.FALSE
            and not is_contradicted
            and level != EpistemicVerbalizationLevel.INSUFFICIENT_EVIDENCE
        )
        should_assert_affirmative = truth == TruthState.TRUE and level in (
            EpistemicVerbalizationLevel.CERTAIN,
            EpistemicVerbalizationLevel.PROBABLE,
            EpistemicVerbalizationLevel.PLAUSIBLE,
        )
        return EpistemicRealizationDecision(
            level=level,
            truth_state=truth,
            effective_confidence=effective_confidence,
            degree_hedge=deg_hedge,
            should_assert_affirmative=should_assert_affirmative,
            should_negate=should_negate,
            should_abstain=should_abstain,
            is_contradicted=is_contradicted,
            is_verification=is_verification,
        )

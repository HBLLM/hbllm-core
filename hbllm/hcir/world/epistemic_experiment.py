"""Epistemic Experiment Selection (EES) Mathematics & Action Scoring (P4).

Computes exact Shannon information gain across competing hypotheses:
    IG(a) = H(H) - E_{o ~ P(o|a)}[H(H | o, a)]
and evaluates candidate experiments under adaptive epistemic + goal utility:
    U(a) = alpha * IG(a) + beta * Progress(a) - gamma * Risk(a) - delta * Cost(a)
with explicit zero-information detection when hypotheses predict identical outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hbllm.hcir.nodes import ExperimentNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate

if TYPE_CHECKING:
    from hbllm.hcir.graph import ActionNode

_ZERO_IG_EPS = 1e-7
_DIST_EQUAL_EPS = 1e-6


@dataclass
class ExperimentPredictionSpec:
    """Action-conditioned predicted outcome distributions across active hypotheses."""

    action_id: str
    action_node: ActionNode | None = None
    predicted_outcomes_by_hypothesis: dict[str, dict[str, float]] = field(default_factory=dict)
    goal_progress: float = 0.0
    risk: float = 0.0
    cost: float = 0.0
    target_locus: tuple[int, ...] | None = None
    target_feature: int | None = None
    group_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EpistemicExperimentEvaluation:
    """Scored candidate experiment returned by Epistemic Experiment Selection."""

    action_id: str
    action_node: ActionNode | None
    information_gain: float
    prior_entropy: float
    expected_posterior_entropy: float
    goal_progress: float
    risk_penalty: float
    cost_penalty: float
    utility_score: float
    is_zero_information: bool
    dominant_predicted_outcome: str | None = None
    marginal_outcome_distribution: dict[str, float] = field(default_factory=dict)
    group_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_causal_predicate(self) -> CausalPredicate:
        """Export EES candidate score as a formal CausalPredicate."""
        return CausalPredicate(
            variable=f"ees_utility:{self.action_id}",
            operator="==",
            value=round(self.utility_score, 4),
            relation=f"ig={self.information_gain:.4f}:prog={self.goal_progress:.3f}:zero_info={self.is_zero_information}",
            target_entity=self.action_id,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction recording experiment selection telemetry."""
        node = ExperimentNode(
            id=f"ees_eval_{self.action_id}",
            properties={
                "action_id": self.action_id,
                "information_gain": round(self.information_gain, 6),
                "prior_entropy": round(self.prior_entropy, 6),
                "expected_posterior_entropy": round(self.expected_posterior_entropy, 6),
                "goal_progress": round(self.goal_progress, 6),
                "risk_penalty": round(self.risk_penalty, 6),
                "cost_penalty": round(self.cost_penalty, 6),
                "utility_score": round(self.utility_score, 6),
                "is_zero_information": self.is_zero_information,
                "dominant_predicted_outcome": self.dominant_predicted_outcome,
                "group_id": self.group_id,
            },
        )
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(mode="json"),
            )
        ]


def compute_posterior_entropy(weights: Mapping[str, float]) -> float:
    """Compute Shannon entropy H(H) = -sum P(H_i) log2 P(H_i) over positive weights."""
    active = [float(v) for v in weights.values() if float(v) > 1e-12]
    total = sum(active)
    if total <= 0.0 or len(active) <= 1:
        return 0.0
    ent = 0.0
    for val in active:
        p = val / total
        if p > 0.0:
            ent -= p * math.log2(p)
    return max(0.0, ent)


def _distributions_identical(
    dists: Sequence[dict[str, float]],
    all_outcomes: Sequence[str],
) -> bool:
    if len(dists) <= 1:
        return True
    ref = dists[0]
    for other in dists[1:]:
        for outcome in all_outcomes:
            if abs(ref.get(outcome, 0.0) - other.get(outcome, 0.0)) > _DIST_EQUAL_EPS:
                return False
    return True


def _normalize_outcome_map(dist: Mapping[str, float]) -> dict[str, float]:
    cleaned = {str(k): max(0.0, float(v)) for k, v in dist.items() if float(v) > 0.0}
    total = sum(cleaned.values())
    if total <= 0.0:
        return {"no_change": 1.0}
    return {k: v / total for k, v in cleaned.items()}


class EpistemicExperimentSelector:
    """Domain-agnostic Epistemic Experiment Selector maximizing U(a)."""

    def __init__(
        self,
        alpha: float = 0.55,
        beta: float = 0.35,
        gamma: float = 0.25,
        delta: float = 0.08,
        adaptive_weights: bool = True,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.adaptive_weights = adaptive_weights

    @staticmethod
    def compute_expected_information_gain(
        hypothesis_posteriors: Mapping[str, float],
        predicted_outcomes_by_hypothesis: Mapping[str, Mapping[str, float]],
    ) -> tuple[float, float, float, dict[str, float], bool]:
        """Compute IG(a) = H(H) - E_{o~P(o|a)}[H(H | o, a)].

        Returns ``(ig_bits, prior_entropy, expected_post_entropy, marginal_o, is_zero_info)``.
        """
        active_priors_raw = {
            hid: float(p) for hid, p in hypothesis_posteriors.items() if float(p) > 1e-9
        }
        prior_total = sum(active_priors_raw.values())
        if prior_total <= 0.0 or len(active_priors_raw) <= 1:
            single_marg = {"no_change": 1.0}
            if len(active_priors_raw) == 1:
                only_id = next(iter(active_priors_raw))
                if only_id in predicted_outcomes_by_hypothesis:
                    single_marg = _normalize_outcome_map(predicted_outcomes_by_hypothesis[only_id])
            return 0.0, 0.0, 0.0, single_marg, True

        priors = {hid: p / prior_total for hid, p in active_priors_raw.items()}
        prior_entropy = compute_posterior_entropy(priors)

        norm_dists: dict[str, dict[str, float]] = {}
        outcome_keys: list[str] = []
        seen_outcomes: set[str] = set()
        for hid in priors:
            raw_d = predicted_outcomes_by_hypothesis.get(hid)
            nd = _normalize_outcome_map(raw_d) if raw_d else {"no_change": 1.0}
            norm_dists[hid] = nd
            for ok in nd:
                if ok not in seen_outcomes:
                    seen_outcomes.add(ok)
                    outcome_keys.append(ok)

        marginal_o: dict[str, float] = {
            ok: sum(priors[hid] * norm_dists[hid].get(ok, 0.0) for hid in priors)
            for ok in outcome_keys
        }

        if _distributions_identical([norm_dists[hid] for hid in priors], outcome_keys):
            return 0.0, prior_entropy, prior_entropy, marginal_o, True

        expected_post_entropy = 0.0
        for ok in outcome_keys:
            p_o = marginal_o[ok]
            if p_o <= 1e-12:
                continue
            post_weights = {
                hid: (priors[hid] * norm_dists[hid].get(ok, 0.0)) / p_o for hid in priors
            }
            expected_post_entropy += p_o * compute_posterior_entropy(post_weights)

        ig = max(0.0, prior_entropy - expected_post_entropy)
        is_zero = ig <= _ZERO_IG_EPS
        if is_zero:
            ig = 0.0
        return ig, prior_entropy, expected_post_entropy, marginal_o, is_zero

    def _resolve_weights(
        self,
        prior_entropy: float,
        active_hypothesis_count: int,
        alpha: float | None,
        beta: float | None,
        gamma: float | None,
        delta: float | None,
    ) -> tuple[float, float, float, float]:
        if (
            not self.adaptive_weights
            or alpha is not None
            or beta is not None
            or gamma is not None
            or delta is not None
        ):
            return (
                self.alpha if alpha is None else alpha,
                self.beta if beta is None else beta,
                self.gamma if gamma is None else gamma,
                self.delta if delta is None else delta,
            )

        if prior_entropy <= _ZERO_IG_EPS or active_hypothesis_count <= 1:
            entropy_ratio = 0.0
        else:
            max_h = math.log2(max(2, active_hypothesis_count))
            entropy_ratio = min(1.0, prior_entropy / max_h)

        alpha_eff = self.alpha * (0.35 + 0.65 * entropy_ratio)
        beta_eff = self.beta * (1.0 + 0.65 * (1.0 - entropy_ratio))
        return alpha_eff, beta_eff, self.gamma, self.delta

    def score_experiments(
        self,
        hypothesis_posteriors: Mapping[str, float],
        candidates: Sequence[ExperimentPredictionSpec],
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
        delta: float | None = None,
        skip_zero_information: bool = False,
    ) -> list[EpistemicExperimentEvaluation]:
        """Rank candidate actions by U(a) = alpha*IG(a) + beta*Progress(a) - gamma*Risk(a) - delta*Cost(a)."""
        active_count = sum(1 for v in hypothesis_posteriors.values() if float(v) > 1e-9)
        evals: list[EpistemicExperimentEvaluation] = []

        for spec in candidates:
            ig, prior_h, post_h, marginal_o, is_zero = self.compute_expected_information_gain(
                hypothesis_posteriors=hypothesis_posteriors,
                predicted_outcomes_by_hypothesis=spec.predicted_outcomes_by_hypothesis,
            )
            a_w, b_w, g_w, d_w = self._resolve_weights(
                prior_h, active_count, alpha, beta, gamma, delta
            )
            utility = (
                (a_w * ig) + (b_w * spec.goal_progress) - (g_w * spec.risk) - (d_w * spec.cost)
            )
            dom_out = max(marginal_o.items(), key=lambda kv: kv[1])[0] if marginal_o else None
            evals.append(
                EpistemicExperimentEvaluation(
                    action_id=spec.action_id,
                    action_node=spec.action_node,
                    information_gain=ig,
                    prior_entropy=prior_h,
                    expected_posterior_entropy=post_h,
                    goal_progress=spec.goal_progress,
                    risk_penalty=spec.risk,
                    cost_penalty=spec.cost,
                    utility_score=utility,
                    is_zero_information=is_zero,
                    dominant_predicted_outcome=dom_out,
                    marginal_outcome_distribution=marginal_o,
                    group_id=spec.group_id,
                    metadata=dict(spec.metadata),
                )
            )

        if skip_zero_information:
            informative = [e for e in evals if not e.is_zero_information]
            if informative:
                evals = informative

        evals.sort(
            key=lambda e: (
                -round(e.utility_score, 9),
                -int(not e.is_zero_information),
                -round(e.information_gain, 9),
                -round(e.goal_progress, 9),
                e.risk_penalty,
                e.cost_penalty,
            )
        )
        return evals

    def select_experiment(
        self,
        hypothesis_posteriors: Mapping[str, float],
        candidates: Sequence[ExperimentPredictionSpec],
        **kwargs: Any,
    ) -> EpistemicExperimentEvaluation | None:
        """Return highest-utility experiment evaluation, or None if candidates are empty."""
        scored = self.score_experiments(hypothesis_posteriors, candidates, **kwargs)
        return scored[0] if scored else None

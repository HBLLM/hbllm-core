"""Minimal Domain-Blind Predictive Reality Model for WorldKernel."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.transactions import TransactionOperation
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.world_context import WorldModelScope
from hbllm.hcir.world.world_state_snapshot import WorldStateSnapshot


@dataclass
class DisagreementReport:
    """Minimal disagreement summary."""

    high_disagreement: bool = False
    max_divergence: float = 0.0
    disagreement_index: float = 0.0
    conflicting_predictors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class _SimpleDisagreementAnalyzer:
    @staticmethod
    def analyze_disagreement(
        comp_results: dict[str, Any] | None = None, *args: Any, **kwargs: Any
    ) -> DisagreementReport:
        return DisagreementReport()


@dataclass
class PredictionProvenance:
    world_id: str = "default"
    predictors_used: list[str] = field(default_factory=lambda: ["symbolic_rules"])


@dataclass
class EnsemblePrediction:
    """Domain-blind ensemble prediction output consumed by WorldKernel."""

    prediction_id: str
    predicted_state: dict[str, Any]
    confidence: float
    provenance: PredictionProvenance = field(default_factory=PredictionProvenance)
    horizon_ms: int = 60000
    uncertainty: float = 0.25
    component_predictions: dict[str, tuple[dict[str, Any], float]] = field(default_factory=dict)

    @property
    def calibrated_confidence(self) -> float:
        return self.confidence

    def to_causal_predicate(self) -> CausalPredicate:
        return CausalPredicate(
            variable=f"prediction:{self.prediction_id}",
            operator="==",
            value=self.confidence,
            relation="predicted_transition",
            target_entity=self.provenance.world_id,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        return []


class PredictiveRealityModel:
    """Lightweight domain-blind predictive state evaluator."""

    def __init__(self) -> None:
        self.disagreement_analyzer = _SimpleDisagreementAnalyzer()

    def predict(
        self,
        snapshot: WorldStateSnapshot,
        action_intent: str,
        horizon_ms: int = 60000,
        provenance: PredictionProvenance | None = None,
        scope: WorldModelScope | None = None,
        transition_kb: TransitionKnowledgeBase | None = None,
    ) -> EnsemblePrediction:
        pred_state = dict(snapshot.variables)
        pred_state["last_intent"] = action_intent
        confidence = 0.85

        if transition_kb is not None:
            rules = transition_kb.query_causal_rules(action_intent)
            if rules:
                pred_state["predicted_effects"] = [r.effect_signature for r in rules]
                confidence = max(confidence, max(float(r.confidence) for r in rules))
            belief = transition_kb.get_belief(action_intent, scope="feature")
            if (
                belief is None
                and isinstance(action_intent, str)
                and action_intent.lstrip("-").isdigit()
            ):
                belief = transition_kb.get_belief(int(action_intent), scope="feature")
            if (
                belief is None
                and isinstance(action_intent, str)
                and action_intent.lstrip("-").isdigit()
            ):
                belief = transition_kb.get_belief(int(action_intent), scope="feature")
            if belief is not None and belief.total_observations() > 0.0:
                post = belief.dirichlet_posterior()
                pred_state["traversability_posterior"] = belief.traversability_posterior()
                pred_state["lethal_prob"] = post.p_lethal
                confidence = max(0.05, min(0.99, 1.0 - post.p_lethal))

        return EnsemblePrediction(
            prediction_id=f"pred_{uuid.uuid4().hex[:8]}",
            predicted_state=pred_state,
            confidence=confidence,
            provenance=provenance or PredictionProvenance(world_id=snapshot.world_id),
            horizon_ms=horizon_ms,
            component_predictions={"symbolic_rules": (dict(pred_state), confidence)},
        )


__all__ = [
    "DisagreementReport",
    "EnsemblePrediction",
    "PredictionProvenance",
    "PredictiveRealityModel",
]

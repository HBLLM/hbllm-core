"""Minimal Domain-Blind Predictive Reality Model for WorldKernel."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.transactions import TransactionOperation
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.world_context import WorldModelScope
from hbllm.hcir.world.world_state_snapshot import WorldStateSnapshot, _to_json_native

_DISAGREEMENT_THRESHOLD = 0.35
_UNSEEN_BASELINE_CONFIDENCE = 0.15


@dataclass
class DisagreementReport:
    """Quantified ensemble divergence summary across independent predictors."""

    high_disagreement: bool = False
    max_divergence: float = 0.0
    disagreement_index: float = 0.0
    conflicting_predictors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class _SimpleDisagreementAnalyzer:
    @staticmethod
    def _pair_divergence(
        pred_a: tuple[dict[str, Any], float], pred_b: tuple[dict[str, Any], float]
    ) -> float:
        state_a, conf_a = pred_a
        state_b, conf_b = pred_b
        signals: list[float] = [min(1.0, abs(float(conf_a) - float(conf_b)))]

        eff_a = set(state_a.get("predicted_effects", ()))
        eff_b = set(state_b.get("predicted_effects", ()))
        if eff_a or eff_b:
            union = eff_a | eff_b
            signals.append(1.0 - (len(eff_a & eff_b) / max(1, len(union))))

        for key in ("traversability_posterior", "lethal_prob"):
            if key in state_a and key in state_b:
                va, vb = state_a[key], state_b[key]
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    fa, fb = float(va), float(vb)
                    if math.isfinite(fa) and math.isfinite(fb):
                        signals.append(min(1.0, abs(fa - fb)))

        skip = {
            "last_intent",
            "predicted_effects",
            "traversability_posterior",
            "lethal_prob",
            "prediction_status",
        }
        shared_keys = (set(state_a.keys()) & set(state_b.keys())) - skip
        for k in shared_keys:
            va, vb = state_a[k], state_b[k]
            if (
                isinstance(va, (int, float))
                and not isinstance(va, bool)
                and isinstance(vb, (int, float))
                and not isinstance(vb, bool)
            ):
                scale = max(1.0, abs(float(va)), abs(float(vb)))
                signals.append(min(1.0, abs(float(va) - float(vb)) / scale))
            elif va != vb:
                signals.append(1.0)

        return min(1.0, max(signals)) if signals else 0.0

    @classmethod
    def analyze_disagreement(
        cls, comp_results: dict[str, Any] | None = None, *args: Any, **kwargs: Any
    ) -> DisagreementReport:
        if not comp_results or len(comp_results) < 2:
            return DisagreementReport()

        names = sorted(comp_results.keys())
        pair_divs: list[float] = []
        conflicting: set[str] = set()
        notes: list[str] = []
        for idx, name_a in enumerate(names):
            for name_b in names[idx + 1 :]:
                div = cls._pair_divergence(comp_results[name_a], comp_results[name_b])
                pair_divs.append(div)
                if div >= _DISAGREEMENT_THRESHOLD:
                    conflicting.add(name_a)
                    conflicting.add(name_b)
                    notes.append(f"{name_a} vs {name_b} divergence={div:.3f}")

        max_div = max(pair_divs, default=0.0)
        mean_div = sum(pair_divs) / len(pair_divs) if pair_divs else 0.0
        return DisagreementReport(
            high_disagreement=max_div >= _DISAGREEMENT_THRESHOLD,
            max_divergence=max_div,
            disagreement_index=mean_div,
            conflicting_predictors=sorted(conflicting),
            notes=notes,
        )


@dataclass
class PredictionProvenance:
    world_id: str = "default"
    predictors_used: list[str] = field(default_factory=lambda: ["prior_persistence"])


@dataclass
class EnsemblePrediction:
    """Domain-blind ensemble prediction output consumed by WorldKernel."""

    prediction_id: str
    predicted_state: dict[str, Any]
    confidence: float
    provenance: PredictionProvenance = field(default_factory=PredictionProvenance)
    horizon_ms: int = 60000
    uncertainty: float = 0.85
    component_predictions: dict[str, tuple[dict[str, Any], float]] = field(default_factory=dict)
    disagreement: DisagreementReport = field(default_factory=DisagreementReport)

    @property
    def calibrated_confidence(self) -> float:
        penalty = max(0.0, min(1.0, 1.0 - 0.5 * self.disagreement.disagreement_index))
        return max(0.0, min(1.0, min(self.confidence * penalty, 1.0 - self.uncertainty)))

    def to_causal_predicate(self) -> CausalPredicate:
        return CausalPredicate(
            variable=f"prediction:{self.prediction_id}",
            operator="==",
            value=self.calibrated_confidence,
            relation="predicted_transition",
            target_entity=self.provenance.world_id,
            confidence=self.calibrated_confidence,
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
        del scope
        raw_vars = _to_json_native(snapshot.variables)
        pred_state = dict(raw_vars) if isinstance(raw_vars, dict) else {}
        pred_state["last_intent"] = action_intent
        component_predictions: dict[str, tuple[dict[str, Any], float]] = {}
        predictors_used: list[str] = []

        rule_confidences: list[float] = []
        kb_confidence: float | None = None

        if transition_kb is not None:
            rules = transition_kb.query_causal_rules(action_intent)
            if rules:
                effects = [r.effect_signature for r in rules]
                rule_state = dict(pred_state)
                rule_state["predicted_effects"] = effects
                rule_conf = max(0.0, min(1.0, max(float(r.confidence) for r in rules)))
                pred_state["predicted_effects"] = effects
                rule_confidences.append(rule_conf)
                component_predictions["symbolic_rules"] = (rule_state, rule_conf)
                predictors_used.append("symbolic_rules")

            belief = transition_kb.get_belief(action_intent, scope="feature")
            if belief is None and isinstance(action_intent, str):
                try:
                    parsed_act = int(action_intent)
                except ValueError:
                    parsed_act = None
                if parsed_act is not None:
                    belief = transition_kb.get_belief(parsed_act, scope="feature")

            if belief is not None and belief.total_observations() > 0.0:
                post = belief.dirichlet_posterior()
                trav_post = belief.traversability_posterior()
                kb_confidence = max(0.0, min(1.0, float(belief.confidence())))
                kb_state = dict(pred_state)
                kb_state["traversability_posterior"] = trav_post
                kb_state["lethal_prob"] = post.p_lethal
                pred_state["traversability_posterior"] = trav_post
                pred_state["lethal_prob"] = post.p_lethal
                component_predictions["transition_kb"] = (kb_state, kb_confidence)
                predictors_used.append("transition_kb")

        if not predictors_used:
            pred_state["prediction_status"] = "unknown_unseen"
            confidence = _UNSEEN_BASELINE_CONFIDENCE
            uncertainty = 1.0 - confidence
            predictors_used = ["prior_persistence"]
            component_predictions["symbolic_rules"] = (dict(pred_state), confidence)
        else:
            pred_state["prediction_status"] = "grounded"
            if rule_confidences and kb_confidence is not None:
                # Combined rule + empirical belief confidence weighted cleanly without safety inversion
                confidence = max(rule_confidences[0], 0.5 * (rule_confidences[0] + kb_confidence))
            elif rule_confidences:
                confidence = rule_confidences[0]
            else:
                assert kb_confidence is not None
                confidence = kb_confidence
            confidence = max(0.0, min(1.0, confidence))
            uncertainty = max(0.0, min(1.0, 1.0 - confidence))

        disagreement = self.disagreement_analyzer.analyze_disagreement(component_predictions)
        if disagreement.high_disagreement:
            uncertainty = max(uncertainty, min(1.0, 0.5 + 0.5 * disagreement.disagreement_index))

        eff_prov = provenance or PredictionProvenance(
            world_id=snapshot.world_id,
            predictors_used=predictors_used,
        )
        return EnsemblePrediction(
            prediction_id=f"pred_{uuid.uuid4().hex[:8]}",
            predicted_state=pred_state,
            confidence=confidence,
            provenance=eff_prov,
            horizon_ms=horizon_ms,
            uncertainty=uncertainty,
            component_predictions=component_predictions,
            disagreement=disagreement,
        )


__all__ = [
    "DisagreementReport",
    "EnsemblePrediction",
    "PredictionProvenance",
    "PredictiveRealityModel",
]

"""
Surprise Engine — Computes Confidence-Scaled Surprise & Attention Salience Boosting.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass

from hbllm.hcir.nodes import PredictionErrorNode, PredictiveModelNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.prediction_error import PredictionErrorTypology, WorldPredictionError

logger = logging.getLogger(__name__)


@dataclass
class SurpriseEvaluation:
    """Evaluation result of surprise computation."""

    surprise_score: float
    is_surprising: bool
    prediction_error_node: WorldPredictionError | None = None
    salience_boost: float = 0.0
    is_persistent: bool = False

    def to_causal_predicate(self) -> CausalPredicate:
        """Export surprise evaluation as a declarative causal predicate."""
        return CausalPredicate(
            variable="surprise_evaluation",
            operator="==",
            value=self.surprise_score,
            relation=f"surprising:{self.is_surprising}",
            target_entity=f"persistent:{self.is_persistent}",
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction recording surprise evaluation."""
        node = PredictionErrorNode(
            id=f"surprise_eval_{uuid.uuid4().hex[:12]}",
            properties={
                "surprise_score": self.surprise_score,
                "is_surprising": self.is_surprising,
                "salience_boost": self.salience_boost,
                "is_persistent": self.is_persistent,
                "prediction_error_id": (
                    self.prediction_error_node.prediction_id if self.prediction_error_node else None
                ),
            },
        )
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(mode="json"),
            )
        ]


class SurpriseEngine:
    """Surprise engine computing error variance scaled by confidence, salience, and persistence."""

    def __init__(
        self,
        surprise_threshold: float = 0.15,
        persistent_surprise_threshold: int = 2,
    ) -> None:
        self.surprise_threshold = surprise_threshold
        self.persistent_surprise_threshold = persistent_surprise_threshold
        self._surprise_ledger: dict[str, list[float]] = {}

    def reset_ledger(self, context_key: str | None = None) -> None:
        """Clear surprise history for a context key or entire ledger."""
        if context_key is not None:
            self._surprise_ledger.pop(context_key, None)
        else:
            self._surprise_ledger.clear()

    def ingest_external_prediction_error(
        self,
        score: float,
        source: str = "grounding",
        is_surprising: bool | None = None,
        context_signature: str = "",
    ) -> SurpriseEvaluation:
        """Ingest prediction error from external cortical streams (e.g. symbol grounding)."""
        surprising = (
            is_surprising if is_surprising is not None else (score >= self.surprise_threshold)
        )
        context_key = context_signature or source
        history = self._surprise_ledger.setdefault(context_key, [])
        history.append(score)

        is_persistent = len(history) >= self.persistent_surprise_threshold
        salience_boost = 0.35 if surprising else 0.0

        eval_result = SurpriseEvaluation(
            surprise_score=score,
            is_surprising=surprising,
            salience_boost=salience_boost,
            is_persistent=is_persistent,
        )
        if surprising:
            logger.info(
                "SurpriseEngine ingested surprise from %s: score=%.4f (persistent=%s)",
                context_key,
                score,
                is_persistent,
            )
        return eval_result

    def record_surprise(
        self,
        surprise_score: float,
        is_surprising: bool | None = None,
        source: str = "grounding",
    ) -> None:
        """Backward-compatible hook for cortical callers recording surprise."""
        self.ingest_external_prediction_error(
            score=surprise_score,
            source=source,
            is_surprising=is_surprising,
        )

    def evaluate_surprise(
        self,
        prediction_id: str,
        expected_state: dict,
        actual_state: dict,
        confidence: float = 0.90,
        attention_salience: float = 1.0,
        prediction_source: str = "physics",
        context_signature: str = "",
    ) -> SurpriseEvaluation:
        """Compute surprise score: Error * (0.5 + Confidence) * AttentionSalience."""
        # Calculate raw state variance
        keys = set(expected_state.keys()).union(actual_state.keys())
        total_diff = 0.0
        count = 0

        for k in keys:
            v_exp = expected_state.get(k)
            v_act = actual_state.get(k)
            if isinstance(v_exp, (int, float)) and isinstance(v_act, (int, float)):
                diff = abs(v_exp - v_act)
                norm = max(1.0, abs(v_exp))
                total_diff += diff / norm
                count += 1
            elif v_exp != v_act:
                # Qualitative state mismatch
                total_diff += 1.0
                count += 1

        raw_error = (total_diff / count) if count > 0 else 0.0

        # Surprise formula: Error * (0.5 + Confidence) * Salience
        surprise_score = raw_error * (0.5 + confidence) * attention_salience
        is_surprising = surprise_score >= self.surprise_threshold

        err_node = None
        salience_boost = 0.0
        is_persistent = False

        if is_surprising:
            salience_boost = 0.35
            context_key = context_signature or prediction_source
            history = self._surprise_ledger.setdefault(context_key, [])
            history.append(surprise_score)

            if len(history) >= self.persistent_surprise_threshold:
                is_persistent = True
                typology = PredictionErrorTypology.LATENT_CONFOUNDER
                logger.info(
                    "SurpriseEngine PERSISTENT SURPRISE DETECTED (count=%d, key='%s') -> LATENT_CONFOUNDER",
                    len(history),
                    context_key,
                )
            else:
                typology = (
                    PredictionErrorTypology.MODEL_ERROR
                    if confidence > 0.70
                    else PredictionErrorTypology.ENVIRONMENT_CHANGE
                )

            err_node = WorldPredictionError(
                prediction_id=prediction_id,
                prediction_source=prediction_source,
                typology=typology,
                expected_state=expected_state,
                actual_state=actual_state,
                error_variance=raw_error,
                confidence_before=confidence,
                confidence_after=max(0.1, confidence - 0.20),
                weight_delta=-0.15 if typology == PredictionErrorTypology.MODEL_ERROR else 0.0,
            )
            logger.info(
                "SurpriseEngine SURPRISE DETECTED: score=%.4f (boost=+%.2f, typology=%s)",
                surprise_score,
                salience_boost,
                typology.value,
            )

        return SurpriseEvaluation(
            surprise_score=surprise_score,
            is_surprising=is_surprising,
            prediction_error_node=err_node,
            salience_boost=salience_boost,
            is_persistent=is_persistent,
        )

    def evaluate(
        self,
        expected: dict,
        actual: dict,
        confidence: float = 0.90,
        prediction_id: str = "pred_eval",
    ) -> SurpriseEvaluation:
        """Alias for evaluate_surprise with shorthand arguments."""
        return self.evaluate_surprise(
            prediction_id=prediction_id,
            expected_state=expected,
            actual_state=actual,
            confidence=confidence,
        )

    def to_causal_predicate(self) -> CausalPredicate:
        """Export surprise engine configuration as a declarative causal predicate."""
        return CausalPredicate(
            variable="surprise_engine",
            operator="==",
            value=self.surprise_threshold,
            relation=f"persistent_thresh:{self.persistent_surprise_threshold}",
            target_entity="cortex_surprise",
        )

    def export_causal_predicates(self) -> list[CausalPredicate]:
        """Export surprise engine configuration and tracked ledger entries."""
        preds = [self.to_causal_predicate()]
        for k, history in self._surprise_ledger.items():
            if history:
                preds.append(
                    CausalPredicate(
                        variable=f"surprise_ledger:{k}",
                        operator="==",
                        value=history[-1],
                        relation=f"count:{len(history)}",
                        target_entity=k,
                    )
                )
        return preds

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction recording surprise engine ledger."""
        node = PredictiveModelNode(
            id="surprise_engine_summary",
            properties={
                "surprise_threshold": self.surprise_threshold,
                "persistent_surprise_threshold": self.persistent_surprise_threshold,
                "ledger_entries_count": len(self._surprise_ledger),
            },
        )
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(mode="json"),
            )
        ]

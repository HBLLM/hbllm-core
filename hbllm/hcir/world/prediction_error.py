"""Prediction Error Node & Typology."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.nodes import PredictionErrorNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate


class PredictionErrorTypology(StrEnum):
    MODEL_ERROR = "model_error"
    ENVIRONMENT_CHANGE = "environment_change"
    LATENT_CONFOUNDER = "latent_confounder"
    SENSOR_NOISE = "sensor_noise"


@dataclass
class WorldPredictionError:
    """Structured record of an unexpected prediction-vs-observation variance."""

    prediction_id: str
    error_id: str = field(default_factory=lambda: f"err_{uuid.uuid4().hex[:8]}")
    prediction_source: str = "symbolic"
    typology: PredictionErrorTypology = PredictionErrorTypology.MODEL_ERROR
    expected_state: dict[str, Any] = field(default_factory=dict)
    actual_state: dict[str, Any] = field(default_factory=dict)
    error_variance: float = 0.0
    confidence_before: float = 0.5
    confidence_after: float = 0.5
    weight_delta: float = 0.0
    recorded_at: float = field(default_factory=time.time)

    def to_causal_predicate(self) -> CausalPredicate:
        return CausalPredicate(
            variable=f"prediction_error:{self.error_id}",
            operator="==",
            value=self.error_variance,
            relation=self.typology.value,
            target_entity=self.prediction_source,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        if isinstance(self.error_variance, bool) or not math.isfinite(float(self.error_variance)):
            raise ValueError(f"Non-finite error_variance: {self.error_variance!r}")
        if isinstance(self.weight_delta, bool) or not math.isfinite(float(self.weight_delta)):
            raise ValueError(f"Non-finite weight_delta: {self.weight_delta!r}")
        node = PredictionErrorNode(
            id=f"error_{self.error_id}",
            prediction_id=self.prediction_id,
            predicted_value=dict(self.expected_state),
            observed_value=dict(self.actual_state),
            delta=float(self.weight_delta),
            error_magnitude=float(self.error_variance),
            suspected_cause=self.typology.value,
            properties={
                "error_id": self.error_id,
                "prediction_id": self.prediction_id,
                "prediction_source": self.prediction_source,
                "typology": self.typology.value,
                "error_variance": float(self.error_variance),
                "expected_state": dict(self.expected_state),
                "actual_state": dict(self.actual_state),
            },
        )
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(mode="json"),
            )
        ]


__all__ = ["PredictionErrorTypology", "WorldPredictionError"]

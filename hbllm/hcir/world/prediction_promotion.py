"""Prediction Lifecycle State Machine & Simulation Promotion."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.verification_gate import RiskLevel, VerificationGate


class PredictionState(StrEnum):
    CREATED = "created"
    EXECUTED = "executed"
    OBSERVED = "observed"
    VERIFIED = "verified"
    ERROR_DETECTED = "error_detected"
    LEARNED = "learned"
    ARCHIVED = "archived"


@dataclass
class PredictionLifecycle:
    prediction_id: str
    state: PredictionState = PredictionState.CREATED

    def transition_to(self, new_state: PredictionState) -> None:
        self.state = new_state

    def to_causal_predicate(self) -> CausalPredicate:
        return CausalPredicate(
            variable=f"lifecycle:{self.prediction_id}",
            operator="==",
            value=self.state.value,
            target_entity=self.prediction_id,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        return [
            TransactionOperation(
                op=TransactionOp.MODIFY_NODE,
                node_id=f"pred_{self.prediction_id}",
                changes={"lifecycle_state": self.state.value},
            )
        ]


@dataclass
class PromotedSkillReceipt:
    promotion_id: str
    prediction_id: str
    action_intent: str
    confirmed_outcome: str
    confidence: float
    promoted_at: float = field(default_factory=time.time)

    def to_causal_predicate(self) -> CausalPredicate:
        return CausalPredicate(
            variable=f"promoted_skill:{self.promotion_id}",
            operator="==",
            value=self.confirmed_outcome,
            relation=self.action_intent,
            target_entity=self.prediction_id,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=f"promoted_skill_{self.promotion_id}",
                node_data={
                    "id": f"promoted_skill_{self.promotion_id}",
                    "node_type": "skill",
                    "skill_name": self.action_intent,
                    "description": f"Promoted prediction {self.prediction_id}: {self.confirmed_outcome}",
                    "confidence": float(self.confidence),
                },
            )
        ]


class PredictionPromotion:
    """Promotes verified symbolic predictions into skill receipts."""

    def __init__(self, verification_gate: VerificationGate | None = None) -> None:
        self.verification_gate = verification_gate or VerificationGate()

    def evaluate_and_promote(
        self,
        prediction_id: str,
        action_intent: str,
        observed_outcome: str,
        confidence: float = 0.85,
        risk: RiskLevel = RiskLevel.LOW,
        **_: Any,
    ) -> PromotedSkillReceipt | None:
        if confidence < 0.5 or risk == RiskLevel.CRITICAL:
            return None
        return PromotedSkillReceipt(
            promotion_id=f"prom_{prediction_id}",
            prediction_id=prediction_id,
            action_intent=action_intent,
            confirmed_outcome=observed_outcome,
            confidence=confidence,
        )


__all__ = ["PredictionLifecycle", "PredictionPromotion", "PredictionState", "PromotedSkillReceipt"]

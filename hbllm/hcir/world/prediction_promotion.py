"""Prediction Lifecycle State Machine & Simulation Promotion."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.verification_gate import RiskLevel, VerificationGate
from hbllm.hcir.world.world_context import WorldModelScope


@dataclass(frozen=True)
class ObservedPredictionEvidence:
    """Authoritative observation record tying a prediction trial to an observed outcome."""

    observation_id: str
    prediction_id: str
    observed_outcome: str
    trial_id: str = ""
    scope_key: str = ""
    confidence: float | None = None


class PredictionState(StrEnum):
    CREATED = "created"
    EXECUTED = "executed"
    OBSERVED = "observed"
    VERIFIED = "verified"
    ERROR_DETECTED = "error_detected"
    LEARNED = "learned"
    ARCHIVED = "archived"


_ALLOWED_PREDICTION_TRANSITIONS: dict[PredictionState, frozenset[PredictionState]] = {
    PredictionState.CREATED: frozenset({PredictionState.EXECUTED, PredictionState.ARCHIVED}),
    PredictionState.EXECUTED: frozenset(
        {PredictionState.OBSERVED, PredictionState.ERROR_DETECTED, PredictionState.ARCHIVED}
    ),
    PredictionState.OBSERVED: frozenset(
        {PredictionState.VERIFIED, PredictionState.ERROR_DETECTED, PredictionState.ARCHIVED}
    ),
    PredictionState.VERIFIED: frozenset({PredictionState.LEARNED, PredictionState.ARCHIVED}),
    PredictionState.ERROR_DETECTED: frozenset({PredictionState.ARCHIVED}),
    PredictionState.LEARNED: frozenset({PredictionState.ARCHIVED}),
    PredictionState.ARCHIVED: frozenset(),
}


@dataclass
class PredictionLifecycle:
    prediction_id: str
    state: PredictionState = PredictionState.CREATED
    evidence_ids: list[str] = field(default_factory=list)

    def transition_to(
        self,
        new_state: PredictionState,
        *,
        evidence_id: str | None = None,
    ) -> None:
        if not isinstance(new_state, PredictionState):
            raise ValueError(f"Invalid prediction state: {new_state!r}")
        allowed = _ALLOWED_PREDICTION_TRANSITIONS.get(self.state, frozenset())
        if new_state not in allowed:
            raise ValueError(
                f"Disallowed prediction lifecycle transition: {self.state.value} -> {new_state.value}"
            )
        if new_state in {
            PredictionState.OBSERVED,
            PredictionState.VERIFIED,
            PredictionState.LEARNED,
        }:
            cleaned_ev = evidence_id.strip() if isinstance(evidence_id, str) else ""
            if not cleaned_ev and not self.evidence_ids:
                raise ValueError(f"Transition to '{new_state.value}' requires bound evidence_id")
            if cleaned_ev and cleaned_ev not in self.evidence_ids:
                self.evidence_ids.append(cleaned_ev)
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
                changes={
                    "verified": self.state in {PredictionState.VERIFIED, PredictionState.LEARNED},
                    "lifecycle": (
                        NodeLifecycle.ACTIVE.value
                        if self.state in {PredictionState.VERIFIED, PredictionState.LEARNED}
                        else NodeLifecycle.OBSERVED.value
                    ),
                    "properties": {
                        "lifecycle_state": self.state.value,
                        "evidence_ids": list(self.evidence_ids),
                    },
                },
            )
        ]


@dataclass
class PromotedSkillReceipt:
    promotion_id: str
    prediction_id: str
    action_intent: str
    confirmed_outcome: str
    confidence: float
    evidence_ids: tuple[str, ...] = ()
    scope_key: str = ""
    verification_status: str = "approved"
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
        tenant = self.scope_key.split(":", 1)[0] if self.scope_key else "default"
        executable_stream = InstructionStream(
            author="prediction_promotion",
            description=(
                f"Verified causal prediction skill for '{self.action_intent}' "
                f"expecting '{self.confirmed_outcome}'"
            ),
            instructions=[
                Instruction(
                    opcode=Opcode.UNIFY,
                    params={
                        "pattern": {
                            "intent": self.action_intent,
                            "expected_outcome": self.confirmed_outcome,
                        },
                        "bind": "$r0",
                    },
                ),
                Instruction(
                    opcode=Opcode.BRANCH,
                    params={
                        "condition": "if_empty",
                        "register": "$r0",
                        "target_label": "skip_exec",
                    },
                ),
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={
                        "capability": "motor.interact",
                        "params": {
                            "intent": self.action_intent,
                            "context": "$r0",
                        },
                    },
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
                Instruction(
                    opcode=Opcode.RETURN,
                    label="skip_exec",
                    params={"yield": []},
                ),
            ],
        )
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
                    "success_rate": float(self.confidence),
                    "lifecycle": NodeLifecycle.OBSERVED.value,
                    "scope": {"tenant_id": tenant},
                    "bytecode_stream": executable_stream.model_dump(),
                    "properties": {
                        "prediction_id": self.prediction_id,
                        "confirmed_outcome": self.confirmed_outcome,
                        "evidence_ids": list(self.evidence_ids),
                        "scope_key": self.scope_key,
                        "verification_status": self.verification_status,
                    },
                },
            )
        ]


class PredictionPromotion:
    """Promotes verified symbolic predictions into candidate skill receipts."""

    def __init__(
        self,
        verification_gate: VerificationGate | None = None,
        *,
        observation_registry: Mapping[str, ObservedPredictionEvidence] | None = None,
        observation_resolver: Callable[[str], ObservedPredictionEvidence | None] | None = None,
        require_authoritative_observations: bool = True,
        require_scope: bool = True,
    ) -> None:
        self.verification_gate = verification_gate or VerificationGate()
        self.require_authoritative_observations = require_authoritative_observations
        self.require_scope = require_scope
        self._observation_resolver = observation_resolver
        self._observation_registry: dict[str, ObservedPredictionEvidence] = {}
        if observation_registry:
            for item in observation_registry.values():
                self.register_observation(item)

    @property
    def observation_registry(self) -> Mapping[str, ObservedPredictionEvidence]:
        """Read-only view of registered authoritative observations."""
        return MappingProxyType(self._observation_registry)

    def _resolve_authoritative_observation(
        self, observation_id: str
    ) -> ObservedPredictionEvidence | None:
        rec = self._observation_registry.get(observation_id)
        if rec is None and self._observation_resolver is not None:
            rec = self._observation_resolver(observation_id)
        return rec

    def register_observation(self, evidence: ObservedPredictionEvidence) -> None:
        """Register an immutable authoritative observation record for promotion verification."""
        if not evidence.observation_id.strip():
            raise ValueError("ObservedPredictionEvidence.observation_id must be non-empty")
        if not evidence.prediction_id.strip():
            raise ValueError("ObservedPredictionEvidence.prediction_id must be non-empty")
        if not evidence.observed_outcome.strip():
            raise ValueError("ObservedPredictionEvidence.observed_outcome must be non-empty")
        if self.require_scope and not evidence.scope_key.strip():
            raise ValueError("ObservedPredictionEvidence.scope_key must be non-empty")
        if evidence.confidence is not None:
            if (
                isinstance(evidence.confidence, bool)
                or not isinstance(evidence.confidence, (int, float))
                or not math.isfinite(float(evidence.confidence))
                or not (0.0 <= float(evidence.confidence) <= 1.0)
            ):
                raise ValueError(
                    f"ObservedPredictionEvidence.confidence out of [0, 1]: {evidence.confidence!r}"
                )
        existing = self._observation_registry.get(evidence.observation_id)
        if existing is not None:
            if existing == evidence:
                return
            raise ValueError(f"Immutable observation_id conflict for {evidence.observation_id!r}")
        self._observation_registry[evidence.observation_id] = evidence

    def evaluate_and_promote(
        self,
        prediction_id: str,
        action_intent: str,
        observed_outcome: str,
        confidence: float = 0.85,
        risk: RiskLevel | str = RiskLevel.LOW,
        *,
        confirmations: int | None = None,
        evidence_ids: Sequence[str] = (),
        predicted_outcome: str | None = None,
        scope: WorldModelScope | None = None,
        lifecycle: PredictionLifecycle | None = None,
        observations: Sequence[ObservedPredictionEvidence] | None = None,
        commit_fn: Callable[[list[TransactionOperation]], bool] | None = None,
    ) -> PromotedSkillReceipt | None:
        if (
            not isinstance(prediction_id, str)
            or not prediction_id.strip()
            or not isinstance(action_intent, str)
            or not action_intent.strip()
            or not isinstance(observed_outcome, str)
            or not observed_outcome.strip()
            or not isinstance(predicted_outcome, str)
            or not predicted_outcome.strip()
        ):
            return None

        if predicted_outcome != observed_outcome:
            return None

        if self.require_scope and scope is None:
            return None

        expected_scope = scope.to_key() if scope is not None else None
        authoritative_mode = bool(self.require_authoritative_observations)
        candidate_by_id: dict[str, ObservedPredictionEvidence] = (
            {} if authoritative_mode else dict(self._observation_registry)
        )
        if observations is not None:
            for item in observations:
                existing = self._resolve_authoritative_observation(item.observation_id)
                if authoritative_mode:
                    if existing is None or existing != item:
                        return None
                else:
                    prior_candidate = existing or candidate_by_id.get(item.observation_id)
                    if prior_candidate is not None and prior_candidate != item:
                        return None
                    candidate_by_id[item.observation_id] = item
            if not evidence_ids:
                evidence_ids = [item.observation_id for item in observations]

        unique_evidence = tuple(
            dict.fromkeys(e.strip() for e in evidence_ids if isinstance(e, str) and e.strip())
        )
        if not unique_evidence:
            return None

        obs_confidences: list[float] = []
        independent_trials: set[str] = set()
        for eid in unique_evidence:
            obs_rec = (
                self._resolve_authoritative_observation(eid)
                if authoritative_mode
                else (candidate_by_id.get(eid) or self._resolve_authoritative_observation(eid))
            )
            if obs_rec is None:
                return None
            if obs_rec.prediction_id != prediction_id:
                return None
            if obs_rec.observed_outcome != observed_outcome:
                return None
            if expected_scope is not None and obs_rec.scope_key != expected_scope:
                return None
            if obs_rec.confidence is not None:
                if (
                    isinstance(obs_rec.confidence, bool)
                    or not isinstance(obs_rec.confidence, (int, float))
                    or not math.isfinite(float(obs_rec.confidence))
                    or not (0.0 <= float(obs_rec.confidence) <= 1.0)
                ):
                    return None
                obs_confidences.append(float(obs_rec.confidence))
            trial_key = obs_rec.trial_id.strip() if obs_rec.trial_id else obs_rec.observation_id
            independent_trials.add(trial_key)
        max_confirmations = len(independent_trials)

        if max_confirmations <= 0:
            return None

        if obs_confidences:
            mean_obs_conf = sum(obs_confidences) / len(obs_confidences)
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
                or float(confidence) > mean_obs_conf + 1e-9
            ):
                return None

        eff_confirmations = max_confirmations if confirmations is None else confirmations
        if (
            isinstance(eff_confirmations, bool)
            or not isinstance(eff_confirmations, int)
            or eff_confirmations <= 0
            or eff_confirmations > max_confirmations
        ):
            return None

        ver = self.verification_gate.evaluate_verification(
            confirmations=eff_confirmations,
            confidence=confidence,
            risk_level=risk,
        )
        if not ver.is_approved:
            return None

        lifecycle_op: TransactionOperation | None = None
        if lifecycle is not None and authoritative_mode:
            if lifecycle.prediction_id != prediction_id:
                return None
            if lifecycle.state not in (PredictionState.OBSERVED, PredictionState.VERIFIED):
                return None
            if lifecycle.state == PredictionState.OBSERVED:
                staged_evs = list(dict.fromkeys([*lifecycle.evidence_ids, *unique_evidence]))
                lifecycle_op = TransactionOperation(
                    op=TransactionOp.MODIFY_NODE,
                    node_id=f"pred_{lifecycle.prediction_id}",
                    changes={
                        "verified": True,
                        "prediction_correct": True,
                        "observed_outcome": observed_outcome,
                        "lifecycle": NodeLifecycle.ACTIVE.value,
                        "properties": {
                            "lifecycle_state": PredictionState.VERIFIED.value,
                            "evidence_ids": staged_evs,
                            "scope_key": expected_scope or "",
                        },
                    },
                )

        receipt = PromotedSkillReceipt(
            promotion_id=f"prom_{prediction_id}",
            prediction_id=prediction_id,
            action_intent=action_intent,
            confirmed_outcome=observed_outcome,
            confidence=ver.confidence,
            evidence_ids=unique_evidence,
            scope_key=expected_scope or "",
            verification_status=str(ver.status) if authoritative_mode else "candidate_unverified",
        )
        if commit_fn is not None:
            atomic_ops = receipt.to_transaction_operations()
            if lifecycle_op is not None:
                atomic_ops.append(lifecycle_op)
            if not commit_fn(atomic_ops):
                return None

        if (
            lifecycle is not None
            and authoritative_mode
            and lifecycle.state == PredictionState.OBSERVED
        ):
            lifecycle.transition_to(PredictionState.VERIFIED, evidence_id=unique_evidence[0])

        return receipt


__all__ = [
    "ObservedPredictionEvidence",
    "PredictionLifecycle",
    "PredictionPromotion",
    "PredictionState",
    "PromotedSkillReceipt",
]

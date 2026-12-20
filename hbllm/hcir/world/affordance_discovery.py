"""Functional Affordance Discovery Engine for HCIR World Kernel.

Enables an agent to discover functional action affordances across perceptual categories
through active sensorimotor experimentation, strict falsification, and schema induction.
"""

from __future__ import annotations

import logging
import math
import random
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from hbllm.hcir.nodes import HypothesisNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import (
    BeliefTransitionEvent,
    BeliefTransitionType,
    CausalPredicate,
)

if TYPE_CHECKING:
    from hbllm.hcir.world.causal import ActionAffordance

logger = logging.getLogger(__name__)


@dataclass
class AffordanceHypothesis:
    """Hypothesis for object-action functional affordance."""

    hypothesis_id: str = field(default_factory=lambda: f"aff_{uuid.uuid4().hex[:6]}")
    action: Any = "ROLL"
    entity_shape: str = "ball"
    affordance_label: str = "ROLLABLE"
    confidence: float = 0.5
    interventions_tested: int = 0
    falsified: bool = False
    confirmed: bool = False
    supporting_episodes: list[str] = field(default_factory=list)
    counterexamples: list[str] = field(default_factory=list)

    def describe(self) -> str:
        act_val = self.action.value if isinstance(self.action, Enum) else str(self.action)
        return f"AFFORDS({self.entity_shape}, {act_val}) => {self.affordance_label}"

    def to_causal_predicate(self) -> CausalPredicate:
        """Export affordance hypothesis as a declarative causal predicate."""
        act_val = self.action.value if isinstance(self.action, Enum) else str(self.action)
        return CausalPredicate(
            variable=f"affordance:{self.entity_shape}",
            operator="==",
            value=self.affordance_label,
            relation=act_val,
            target_entity=self.entity_shape,
        )

    def to_affordance(self) -> ActionAffordance:
        """Synthesize action affordance corresponding to confirmed/evaluated hypothesis."""
        from hbllm.hcir.world.causal import ActionAffordance

        return ActionAffordance(
            action_id=self.action,
            name=self.affordance_label,
            confidence=self.confidence,
            metadata={
                "hypothesis_id": self.hypothesis_id,
                "entity_shape": self.entity_shape,
                "interventions_tested": self.interventions_tested,
                "confirmed": self.confirmed,
            },
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction recording affordance hypothesis."""
        act_val = self.action.value if isinstance(self.action, Enum) else str(self.action)
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=f"aff_hyp_{self.hypothesis_id}",
                node_data=HypothesisNode(
                    id=f"aff_hyp_{self.hypothesis_id}",
                    properties={
                        "hypothesis_id": self.hypothesis_id,
                        "action": act_val,
                        "entity_shape": self.entity_shape,
                        "affordance_label": self.affordance_label,
                        "confidence": self.confidence,
                        "confirmed": self.confirmed,
                        "falsified": self.falsified,
                    },
                ).model_dump(mode="json"),
            )
        ]


class BaseAffordanceDiscoveryEngine:
    """Domain-agnostic functional affordance discovery engine."""

    def __init__(self) -> None:
        self.hypotheses: list[AffordanceHypothesis] = []
        self.confirmed_affordances: dict[
            str, list[str]
        ] = {}  # category -> list of affordance labels
        self.belief_history: list[BeliefTransitionEvent] = []
        self.interventions_count: int = 0

    def generate_hypotheses(
        self,
        categories: Sequence[str],
        action_affordance_pairs: Sequence[tuple[Any, str]],
    ) -> list[AffordanceHypothesis]:
        """Formulate candidate affordance hypotheses across observed categories and actions."""
        existing_pairs = {(h.entity_shape, h.action) for h in self.hypotheses}
        for cat in sorted(list(set(categories))):
            for action, label in action_affordance_pairs:
                if (cat, action) in existing_pairs:
                    continue
                hyp = AffordanceHypothesis(
                    action=action,
                    entity_shape=cat,
                    affordance_label=label,
                    confidence=0.5,
                )
                self.hypotheses.append(hyp)
                existing_pairs.add((cat, action))
                self._record_belief_event(
                    event_type=BeliefTransitionType.HYPOTHESIS_CREATED,
                    hyp=hyp,
                    prior_conf=0.0,
                    post_conf=0.5,
                )

        return self.hypotheses

    def update_affordance_from_evidence(
        self,
        hypothesis: AffordanceHypothesis,
        success: bool,
        target_id: str,
        step_index: int | None = None,
        target_store: dict[str, list[str]] | None = None,
    ) -> BeliefTransitionEvent:
        """Update belief posterior for an affordance hypothesis on interventional outcome."""
        hypothesis.interventions_tested += 1
        prior_conf = hypothesis.confidence
        step = self.interventions_count if step_index is None else step_index

        if success:
            hypothesis.confirmed = True
            hypothesis.confidence = 1.0
            hypothesis.supporting_episodes.append(target_id)
            # Register in self.confirmed_affordances (prevent duplicates)
            aff_list = self.confirmed_affordances.setdefault(hypothesis.entity_shape, [])
            is_new = hypothesis.affordance_label not in aff_list
            if is_new:
                aff_list.append(hypothesis.affordance_label)
            # Register in external target_store if provided
            if target_store is not None:
                sub_list = target_store.setdefault(hypothesis.entity_shape, [])
                if hypothesis.affordance_label not in sub_list:
                    sub_list.append(hypothesis.affordance_label)
            event = self._record_belief_event(
                event_type=BeliefTransitionType.HYPOTHESIS_CONFIRMED,
                hyp=hypothesis,
                prior_conf=prior_conf,
                post_conf=1.0,
                step_index=step,
            )
            if is_new:
                logger.info(
                    "Affordance confirmed: AFFORDS(%s, %s) => %s",
                    hypothesis.entity_shape,
                    hypothesis.action,
                    hypothesis.affordance_label,
                )
        else:
            hypothesis.falsified = True
            hypothesis.confidence = 0.0
            hypothesis.counterexamples.append(target_id)
            event = self._record_belief_event(
                event_type=BeliefTransitionType.HYPOTHESIS_FALSIFIED,
                hyp=hypothesis,
                prior_conf=prior_conf,
                post_conf=0.0,
                step_index=step,
            )
            logger.info(
                "Affordance falsified: AFFORDS(%s, %s) =/=> %s (counterexample: %s)",
                hypothesis.entity_shape,
                hypothesis.action,
                hypothesis.affordance_label,
                target_id,
            )

        return event

    @staticmethod
    def test_novel_entity_transfer(
        held_out_entities: Sequence[dict[str, Any]],
        confirmed_affordances: dict[str, list[str]],
    ) -> tuple[float, list[dict[str, Any]]]:
        """Test acquired affordance transfer on held-out unseen shapes/objects."""
        if not confirmed_affordances:
            return 0.0, []

        correct = 0
        total = 0
        eval_records: list[dict[str, Any]] = []

        for entity in held_out_entities:
            shape = entity.get("shape", "")
            base_shape = entity.get("base_shape", shape)
            expected_affordances = set(entity.get("ground_truth_affordances", []))

            # Retrieve predicted affordances based on acquired shape schema
            predicted_affordances = set(confirmed_affordances.get(base_shape, []))

            # Check precision & recall match
            is_match = predicted_affordances == expected_affordances
            if is_match:
                correct += 1
            total += 1

            eval_records.append(
                {
                    "entity_id": entity.get("id"),
                    "shape": shape,
                    "predicted_affordances": sorted(list(predicted_affordances)),
                    "expected_affordances": sorted(list(expected_affordances)),
                    "correct": is_match,
                }
            )

        accuracy = correct / total if total > 0 else 0.0
        return accuracy, eval_records

    def evaluate_novel_entity_transfer(
        self,
        held_out_entities: list[dict[str, Any]],
    ) -> tuple[float, list[dict[str, Any]]]:
        """Evaluate novel entity transfer using engine's confirmed affordances."""
        return self.test_novel_entity_transfer(held_out_entities, self.confirmed_affordances)

    def _record_belief_event(
        self,
        event_type: BeliefTransitionType,
        hyp: AffordanceHypothesis,
        prior_conf: float,
        post_conf: float,
        step_index: int | None = None,
    ) -> BeliefTransitionEvent:
        step = self.interventions_count if step_index is None else step_index
        event = BeliefTransitionEvent(
            event_type=event_type,
            step_index=step,
            hypothesis_id=hyp.hypothesis_id,
            variable=hyp.entity_shape,
            condition=hyp.describe(),
            prior_confidence=prior_conf,
            posterior_confidence=post_conf,
            is_falsified=hyp.falsified,
        )
        self.belief_history.append(event)
        return event

    def export_causal_predicates(self) -> list[CausalPredicate]:
        """Export all affordance hypotheses as declarative causal predicates."""
        return [h.to_causal_predicate() for h in self.hypotheses]

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transactions persisting affordance discovery hypotheses."""
        ops: list[TransactionOperation] = []
        for h in self.hypotheses:
            ops.extend(h.to_transaction_operations())
        return ops


@dataclass(frozen=True)
class ControlParameterSpec:
    """Typed parameter constraint for a discoverable action interface (ADLI-024 / ADR 018)."""

    name: str
    param_type: str  # "float" | "int" | "enum" | "bool"
    unit: str = ""
    min_value: float | None = None
    max_value: float | None = None
    allowed_values: tuple[Any, ...] = ()

    def validate_value(self, value: Any) -> bool:
        """Return True iff *value* satisfies type, bounds, finiteness, and enum constraints."""
        if self.param_type == "bool":
            return isinstance(value, bool)
        if self.param_type == "enum":
            return value in self.allowed_values
        if isinstance(value, bool):
            return False
        if self.param_type == "int":
            if not isinstance(value, int):
                return False
            if self.min_value is not None and value < self.min_value:
                return False
            if self.max_value is not None and value > self.max_value:
                return False
            return True
        if self.param_type == "float":
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                return False
            fval = float(value)
            if self.min_value is not None and fval < self.min_value:
                return False
            if self.max_value is not None and fval > self.max_value:
                return False
            return True
        return False


@dataclass(frozen=True)
class ControlDescriptor:
    """Read-only typed capability descriptor for safe bounded exploration (ADLI-024 / ADR 018)."""

    capability_ref: str
    version: str = "1.0"
    parameters: tuple[ControlParameterSpec, ...] = ()
    observables: tuple[str, ...] = ()
    effect_class: str = "unknown"  # "simulation_only" | "read_only" | "external_effect" | "unknown"
    supports_reset: bool = False
    supports_parallel_controls: bool = False
    safety_envelope_ref: str = ""
    tenant_id: str = ""
    principal_id: str = ""
    world_id: str = ""

    def is_autonomous_probe_allowed(self) -> bool:
        """Fail-closed gate: only simulation_only/read_only with trusted safety envelope allowed."""
        return (
            bool(self.capability_ref.strip())
            and bool(self.safety_envelope_ref.strip())
            and self.effect_class in ("simulation_only", "read_only")
        )

    def validate_params(self, params: dict[str, Any]) -> bool:
        """Verify all declared parameters are present and satisfy typed constraints."""
        if not isinstance(params, dict):
            return False
        spec_map = {p.name: p for p in self.parameters}
        for key in params:
            if key not in spec_map:
                return False
        for name, spec in spec_map.items():
            if name not in params or not spec.validate_value(params[name]):
                return False
        return True

    def sample_legal_parameters(
        self,
        *,
        seed: int = 0,
        max_samples: int = 8,
    ) -> list[dict[str, Any]]:
        """Generate deterministic, bounded, legal parameter samples for isolated probing."""
        if not self.is_autonomous_probe_allowed() or max_samples <= 0:
            return []
        rng = random.Random(seed)
        samples: list[dict[str, Any]] = []
        seen: set[tuple[tuple[str, Any], ...]] = set()
        max_attempts = max(1, int(max_samples) * 5)
        for _ in range(max_attempts):
            if len(samples) >= max_samples:
                break
            candidate: dict[str, Any] = {}
            for spec in self.parameters:
                if spec.param_type == "bool":
                    candidate[spec.name] = rng.choice((False, True))
                elif spec.param_type == "enum" and spec.allowed_values:
                    candidate[spec.name] = rng.choice(spec.allowed_values)
                elif spec.param_type == "int":
                    lo = int(spec.min_value) if spec.min_value is not None else 0
                    hi = int(spec.max_value) if spec.max_value is not None else 10
                    candidate[spec.name] = rng.randint(min(lo, hi), max(lo, hi))
                elif spec.param_type == "float":
                    lo_f = float(spec.min_value) if spec.min_value is not None else 0.0
                    hi_f = float(spec.max_value) if spec.max_value is not None else 1.0
                    candidate[spec.name] = round(rng.uniform(min(lo_f, hi_f), max(lo_f, hi_f)), 4)
            key = tuple(sorted(candidate.items()))
            if key not in seen and self.validate_params(candidate):
                seen.add(key)
                samples.append(candidate)
        return samples

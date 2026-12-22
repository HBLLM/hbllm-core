"""Cortical Grounding State & Retention Management."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.grounding.concepts.concept_learner import ConceptAssignment
from hbllm.hcir.grounding.contracts.actions import ActionExecutionRecord, SymbolicActionIntent
from hbllm.hcir.grounding.contracts.dialogue import GoalProposal
from hbllm.hcir.grounding.features.feature_extractor import PerceptualFeatureVector
from hbllm.hcir.grounding.predictive.assimilator import GroundingSurpriseAlert
from hbllm.hcir.grounding.predictive.predictor import PredictedEntityState
from hbllm.hcir.world.percept import RetentionPolicy


def _gen_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


@dataclass
class CorticalGroundingState:
    """Working state maintained by the CorticalGroundingBridge across cognitive cycles."""

    FIELD_RETENTION = {
        "active_predictions": RetentionPolicy.EPISODE_LOCAL,
        "last_surprise_alerts": RetentionPolicy.EPISODE_LOCAL,
        "pending_epistemic_goals": RetentionPolicy.EPISODE_LOCAL,
        "grounded_mission_text": RetentionPolicy.EPISODE_LOCAL,
        "last_entity_states": RetentionPolicy.EPISODE_LOCAL,
    }

    step_counter: int = 0
    active_predictions: dict[str, PredictedEntityState] = field(default_factory=dict)
    last_dispatched_intent: SymbolicActionIntent | None = None
    last_execution_record: ActionExecutionRecord | None = None
    pending_intents: dict[str, SymbolicActionIntent] = field(default_factory=dict)
    pending_execution_records: dict[str, ActionExecutionRecord] = field(default_factory=dict)
    last_surprise_alerts: list[GroundingSurpriseAlert] = field(default_factory=list)
    pending_epistemic_goals: list[GoalProposal] = field(default_factory=list)
    last_feature_vectors: list[PerceptualFeatureVector] = field(default_factory=list)
    last_concept_assignments: list[ConceptAssignment] = field(default_factory=list)
    last_feature_concept_ids: dict[int, str] = field(default_factory=dict)
    last_role_priors: dict[int, dict[str, float]] = field(default_factory=dict)
    dialogue_role_priors: dict[int, dict[str, float]] = field(default_factory=dict)
    grounded_mission_text: str | None = None
    last_scene_sig: tuple[Any, ...] | None = None
    episode_feature_memory: dict[int, PerceptualFeatureVector] = field(default_factory=dict)
    cached_entity_features: dict[str, PerceptualFeatureVector] = field(default_factory=dict)
    cached_entity_concepts: dict[str, ConceptAssignment] = field(default_factory=dict)
    cached_entity_priors: dict[str, dict[str, float]] = field(default_factory=dict)
    adapted_role_pairs: set[tuple[int, str]] = field(default_factory=set)
    promoted_concept_ids: set[str] = field(default_factory=set)
    cached_entity_multi_concepts: dict[str, Any] = field(default_factory=dict)
    last_fuzzy_relations: list[dict[str, Any]] = field(default_factory=list)
    committed_fuzzy_assertions: dict[str, tuple[float, int]] = field(default_factory=dict)
    verified_outcomes_count: int = 0
    rejected_actions_count: int = 0
    last_entity_states: dict[str, dict[str, Any]] = field(default_factory=dict)

"""Mutable cognitive agent state models owned by CognitiveBlackbox."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from hbllm.drivers.base import DriverAction
from hbllm.drivers.spatial_planner import ObjectAffordanceRule, SequencePlanStep
from hbllm.hcir.skills.base import BaseHierarchicalSkill
from hbllm.hcir.subgoal_decomposer import HCIRSkill
from hbllm.hcir.world.motor_calibration import ActionDynamicsModel, StateMutationModel


class AgentPhase(StrEnum):
    """Lifecycle phases of the cognitive agent."""

    EPISTEMIC_LEARNING = "epistemic_learning"  # Exploring to learn world rules
    EXPLOITATION = "exploitation"  # Executing learned plan
    SOFT_RESTART_PENDING = "soft_restart_pending"  # Waiting to restart with accumulated knowledge
    COMPLETED = "completed"


@dataclass
class CarryingState:
    """State of the agent's carried payload."""

    holding: bool = False
    offset: tuple[float, float] = (0.0, 0.0)
    entity_id: str | None = None


class AgentState:
    """All mutable cognitive agent state, owned by the blackbox (not plugins).

    Domain-agnostic perceptual state, empirical action models, and exploration frontiers:
    - learned_obstacle_features: Set of perceptual features recognized as impassable.
    - learned_target_features: Set of perceptual features recognized as goals or items.
    - learned_traversable_features: Set of perceptual features recognized as open pathways.
    - avatar_feature: Perceptual feature identifying the controllable agent entity.
    - action_models: Empirical dynamics models f(action) -> (delta_r, delta_c, confidence).
    - step_size: Inferred lattice stride or movement quantization.
    - explored_entity_positions: Historical coordinates of explored entities and waypoints.
    - explored_entity_ids: IDs of evaluated entities.
    """

    def __init__(
        self,
        phase: AgentPhase = AgentPhase.EPISTEMIC_LEARNING,
        carrying: CarryingState | None = None,
        delivered_positions: set[tuple[int, int]] | None = None,
        learned_obstacle_features: set[Any] | None = None,
        learned_target_features: set[Any] | None = None,
        learned_traversable_features: set[Any] | None = None,
        current_plan: list[SequencePlanStep] | None = None,
        step_count: int = 0,
        total_reward: float = 0.0,
        action_models: dict[int, Any] | None = None,
        avatar_feature: Any | None = None,
        step_size: int = 1,
        explored_entity_positions: set[tuple[int, int]] | None = None,
        explored_entity_ids: set[str] | None = None,
        last_action_id: int | None = None,
        last_action_blocked: bool = False,
        domain_instructions: dict[str, Any] | None = None,
        state_mutations: list[StateMutationModel] | None = None,
        active_condition: str | None = None,
        quiescent_click_targets: set[tuple[int, int]] | None = None,
        effective_features: set[Any] | None = None,
        completed_control_targets: set[tuple[int, int]] | None = None,
        click_target_usage: dict[tuple[int, int], int] | None = None,
        entity_usage: dict[str, int] | None = None,
        last_click_target: tuple[int, int, Any, str] | None = None,
        last_action_parameters: dict[str, Any] | None = None,
        conditionally_locked_goals: set[tuple[int, int]] | None = None,
        consecutive_blocked_moves: int = 0,
        controllable_switch_usage: int = 0,
        consecutive_movement_steps: int = 0,
        learned_skills: dict[str, HCIRSkill] | None = None,
        active_skill_queue: list[DriverAction] | None = None,
        active_skill_name: str | None = None,
        active_skill_hypothesis_id: str | None = None,
        active_skill_step: int = 0,
        skill_quiescence_count: int = 0,
        failed_skill_hypotheses: set[str] | None = None,
        epistemic_probe_count: int = 0,
        last_level_observed: int = 0,
        current_level: int = 0,
        failed_trajectories: list[list[int]] | None = None,
        recent_action_history: list[int] | None = None,
        recent_action_data_history: list[dict[str, Any] | None] | None = None,
        milestone_start_pos: tuple[int, int] | None = None,
        last_attempt_won: bool = False,
        learned_target_signatures: set[str] | None = None,
        learned_obstacle_signatures: set[str] | None = None,
        learned_cargo_signatures: set[str] | None = None,
        learned_affordance_rules: dict[str, ObjectAffordanceRule] | None = None,
        skill_registry: list[BaseHierarchicalSkill] | None = None,
        **kwargs: Any,
    ) -> None:
        self.phase = phase
        self.carrying = carrying if carrying is not None else CarryingState()
        self.delivered_positions = set(delivered_positions or [])
        self.learned_obstacle_features = set(learned_obstacle_features or [])
        self.learned_target_features = set(learned_target_features or [])
        self.learned_traversable_features = set(learned_traversable_features or [])
        self.current_plan = list(current_plan or [])
        self.step_count = step_count
        self.total_reward = total_reward
        self.action_models = dict(action_models or {})
        self.avatar_feature = avatar_feature
        self.step_size = max(1, step_size)
        self.explored_entity_positions = set(explored_entity_positions or [])
        self.explored_entity_ids = set(explored_entity_ids or [])
        self.last_action_id = last_action_id
        self.last_action_blocked = last_action_blocked
        self.domain_instructions = dict(domain_instructions or {})
        self.state_mutations: list[StateMutationModel] = list(state_mutations or [])
        self.active_condition = active_condition
        self.quiescent_click_targets: set[tuple[int, int]] = set(quiescent_click_targets or [])
        self.effective_features: set[Any] = set(effective_features or [])
        self.completed_control_targets: set[tuple[int, int]] = set(completed_control_targets or [])
        self.click_target_usage: dict[tuple[int, int], int] = dict(click_target_usage or {})
        self.entity_usage: dict[str, int] = dict(entity_usage or {})
        self.last_click_target = last_click_target
        self.last_action_parameters = last_action_parameters
        self.conditionally_locked_goals: set[tuple[int, int]] = set(
            conditionally_locked_goals or []
        )
        self.consecutive_blocked_moves = consecutive_blocked_moves
        self.controllable_switch_usage = controllable_switch_usage
        self.consecutive_movement_steps = consecutive_movement_steps
        self.learned_skills: dict[str, HCIRSkill] = dict(learned_skills or {})
        self.active_skill_queue: list[DriverAction] = list(active_skill_queue or [])
        self.active_skill_name: str | None = active_skill_name
        self.active_skill_hypothesis_id: str | None = active_skill_hypothesis_id
        self.active_skill_step: int = active_skill_step
        self.skill_quiescence_count: int = skill_quiescence_count
        self.failed_skill_hypotheses: set[str] = set(failed_skill_hypotheses or [])
        self.epistemic_probe_count: int = epistemic_probe_count

        # Solver stagnation detection — tracks when an active skill stops making progress
        self.solver_stagnation_counter: int = 0
        self.solver_last_grid_hash: int = 0
        self.solver_switch_count: int = 0
        self.solver_max_stagnation: int = 8  # steps without grid change before abandoning skill
        self.last_level_observed: int = last_level_observed
        self.current_level: int = current_level
        self.failed_trajectories: list[list[int]] = list(failed_trajectories or [])
        self.recent_action_history: list[int] = list(recent_action_history or [])
        self.recent_action_data_history: list[dict[str, Any] | None] = list(
            recent_action_data_history or []
        )
        self.milestone_start_pos = milestone_start_pos
        self.last_attempt_won = last_attempt_won
        self.learned_target_signatures: set[str] = set(learned_target_signatures or [])
        self.learned_obstacle_signatures: set[str] = set(learned_obstacle_signatures or [])
        self.learned_cargo_signatures: set[str] = set(learned_cargo_signatures or [])
        self.learned_affordance_rules: dict[str, ObjectAffordanceRule] = dict(
            learned_affordance_rules or {}
        )
        self.skill_registry: list[BaseHierarchicalSkill] = list(skill_registry or [])

    def get_active_condition(self) -> str:
        """Derive the active environmental/motor condition string."""
        if self.active_condition:
            return self.active_condition
        if self.carrying and self.carrying.holding:
            return "carrying"
        return "default"

    def to_dict(self) -> dict[str, Any]:
        """Serialize AgentState to a JSON-compatible dictionary."""
        models_dict = {}
        for a, m in self.action_models.items():
            if hasattr(m, "to_dict"):
                models_dict[str(a)] = m.to_dict()
            else:
                models_dict[str(a)] = {
                    "action_id": getattr(m, "action_id", int(a)),
                    "delta_r": getattr(m, "delta_r", 0),
                    "delta_c": getattr(m, "delta_c", 0),
                    "confidence": getattr(m, "confidence", 0.5),
                    "probes_tested": getattr(m, "probes_tested", 1),
                }
        return {
            "phase": self.phase.value if hasattr(self.phase, "value") else str(self.phase),
            "step_count": self.step_count,
            "total_reward": self.total_reward,
            "avatar_feature": self.avatar_feature,
            "step_size": self.step_size,
            "learned_obstacle_features": list(self.learned_obstacle_features),
            "learned_target_features": list(self.learned_target_features),
            "learned_traversable_features": list(self.learned_traversable_features),
            "explored_entity_positions": [list(p) for p in self.explored_entity_positions],
            "explored_entity_ids": list(self.explored_entity_ids),
            "delivered_positions": [list(p) for p in self.delivered_positions],
            "action_models": models_dict,
            "last_action_id": self.last_action_id,
            "last_action_blocked": self.last_action_blocked,
            "domain_instructions": dict(self.domain_instructions),
            "state_mutations": [m.to_dict() for m in self.state_mutations],
            "active_condition": self.active_condition,
            "quiescent_click_targets": [list(p) for p in self.quiescent_click_targets],
            "effective_features": list(self.effective_features),
            "completed_control_targets": [list(p) for p in self.completed_control_targets],
            "click_target_usage": {
                f"{r}_{c}": count for (r, c), count in self.click_target_usage.items()
            },
            "entity_usage": dict(self.entity_usage),
            "last_action_parameters": self.last_action_parameters,
            "conditionally_locked_goals": [list(p) for p in self.conditionally_locked_goals],
            "consecutive_blocked_moves": self.consecutive_blocked_moves,
            "controllable_switch_usage": self.controllable_switch_usage,
            "consecutive_movement_steps": self.consecutive_movement_steps,
            "failed_trajectories": [list(t) for t in self.failed_trajectories],
            "learned_target_signatures": list(self.learned_target_signatures),
            "learned_obstacle_signatures": list(self.learned_obstacle_signatures),
            "learned_cargo_signatures": list(self.learned_cargo_signatures),
            "learned_affordance_rules": {
                k: v.to_dict() if hasattr(v, "to_dict") else asdict(v)
                for k, v in self.learned_affordance_rules.items()
            },
            "learned_skills": {
                k: v.to_dict() if hasattr(v, "to_dict") else asdict(v)
                for k, v in self.learned_skills.items()
            },
            "failed_skill_hypotheses": list(self.failed_skill_hypotheses),
            "epistemic_probe_count": self.epistemic_probe_count,
            "last_level_observed": self.last_level_observed,
            "current_level": self.current_level,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentState:
        """Hydrate AgentState from a serialized dictionary."""
        action_models = {}
        for a_str, md in data.get("action_models", {}).items():
            try:
                a_id = int(a_str)
                action_models[a_id] = ActionDynamicsModel.from_dict(md)
            except Exception:
                continue

        mutations = [
            StateMutationModel.from_dict(mut_data)
            for mut_data in data.get("state_mutations", [])
            if isinstance(mut_data, dict)
        ]

        skills: dict[str, HCIRSkill] = {}
        for sk_id, sk_data in data.get("learned_skills", {}).items():
            if isinstance(sk_data, dict):
                skills[sk_id] = (
                    HCIRSkill.from_dict(sk_data)
                    if hasattr(HCIRSkill, "from_dict")
                    else HCIRSkill(**sk_data)
                )

        aff_rules: dict[str, ObjectAffordanceRule] = {}
        for r_k, r_v in data.get("learned_affordance_rules", {}).items():
            if isinstance(r_v, dict):
                aff_rules[r_k] = ObjectAffordanceRule.from_dict(r_v)

        phase_val = data.get("phase", AgentPhase.EPISTEMIC_LEARNING)
        try:
            phase = AgentPhase(phase_val)
        except Exception:
            phase = AgentPhase.EPISTEMIC_LEARNING

        click_usage: dict[tuple[int, int], int] = {}
        for k, v in data.get("click_target_usage", {}).items():
            try:
                parts = k.split("_")
                click_usage[(int(parts[0]), int(parts[1]))] = int(v)
            except Exception:
                continue

        return cls(
            phase=phase,
            step_count=data.get("step_count", 0),
            total_reward=float(data.get("total_reward", 0.0)),
            avatar_feature=data.get("avatar_feature"),
            step_size=int(data.get("step_size", 1)),
            learned_obstacle_features=set(data.get("learned_obstacle_features", [])),
            learned_target_features=set(data.get("learned_target_features", [])),
            learned_traversable_features=set(data.get("learned_traversable_features", [])),
            explored_entity_positions={tuple(p) for p in data.get("explored_entity_positions", [])},
            explored_entity_ids=set(data.get("explored_entity_ids", [])),
            delivered_positions={tuple(p) for p in data.get("delivered_positions", [])},
            action_models=action_models,
            last_action_id=data.get("last_action_id"),
            last_action_blocked=bool(data.get("last_action_blocked", False)),
            domain_instructions=data.get("domain_instructions", {}),
            state_mutations=mutations,
            active_condition=data.get("active_condition"),
            quiescent_click_targets={tuple(p) for p in data.get("quiescent_click_targets", [])},
            effective_features=set(data.get("effective_features", [])),
            completed_control_targets={tuple(p) for p in data.get("completed_control_targets", [])},
            click_target_usage=click_usage,
            entity_usage=dict(data.get("entity_usage", {})),
            last_action_parameters=data.get("last_action_parameters"),
            conditionally_locked_goals={
                tuple(p) for p in data.get("conditionally_locked_goals", []) if len(p) >= 2
            },
            consecutive_blocked_moves=int(data.get("consecutive_blocked_moves", 0)),
            controllable_switch_usage=int(data.get("controllable_switch_usage", 0)),
            consecutive_movement_steps=int(data.get("consecutive_movement_steps", 0)),
            learned_skills=skills,
            learned_target_signatures=set(data.get("learned_target_signatures", [])),
            learned_obstacle_signatures=set(data.get("learned_obstacle_signatures", [])),
            learned_cargo_signatures=set(data.get("learned_cargo_signatures", [])),
            learned_affordance_rules=aff_rules,
            failed_trajectories=[
                list(t) for t in data.get("failed_trajectories", []) if isinstance(t, list)
            ],
            failed_skill_hypotheses=set(data.get("failed_skill_hypotheses", [])),
            epistemic_probe_count=int(data.get("epistemic_probe_count", 0)),
            last_level_observed=int(data.get("last_level_observed", 0)),
            current_level=int(data.get("current_level", 0)),
        )

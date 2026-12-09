"""Domain-Blind Universal Symbolic Planner & Bottom-Up Skill Synthesis.

Operates strictly over abstract symbolic states (``facts: dict[str, Any]``),
available action schemas (``ActionSchema``), goal specifications (``GoalSpec``),
and empirical outcome signals. Contains zero assumptions about grids, pixels,
backgrounds, walkable paths, barriers, or spatial coordinates.
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from hbllm.hcir.graph import (
    BeliefNode,
    ConstraintNode,
    SkillNode,
)
from hbllm.hcir.planning.abstract_transform_planner import AbstractTransformPlanner
from hbllm.hcir.planning.adversarial_kinematics import (
    AdversarialSearchPlanner,
    TurnBasedKinematicModel,
)
from hbllm.hcir.planning.affordance_map import CoreSpatialAffordanceMap
from hbllm.hcir.planning.belief_tree import BeliefTreePlanner
from hbllm.hcir.planning.causal_affordance import CausalAffordanceModel
from hbllm.hcir.planning.causal_chaining import detect_and_record_causal_unlocks
from hbllm.hcir.planning.control_synergies import (
    assimilate_continuous_controller,
    build_exploration_candidates,
)
from hbllm.hcir.planning.dynamics_synergies import (
    assimilate_metric_displacement,
    attribute_terminal_collision,
    calibrate_grid_displacement,
    classify_unparameterized_non_motion,
    compute_non_ego_signature,
    discover_coupled_entity_features,
    invalidate_unlocked_obstacles,
    resolve_tracker_ego_point,
    update_entity_probe_state,
)
from hbllm.hcir.planning.general_mpc import GeneralMPCPlanner
from hbllm.hcir.planning.global_dynamics import (
    GlobalSetDynamicsModel,
    extract_goal_target_positions,
)
from hbllm.hcir.planning.hierarchical import HierarchicalPlannerCoordinator
from hbllm.hcir.planning.plan_composer import (
    CompositionalPlanEngine,
    extract_planning_predicates,
    is_proven_inert_candidate,
    score_param_exploration_adjustments,
)
from hbllm.hcir.planning.resource_scheduler import TemporalResourceScheduler
from hbllm.hcir.planning.spatiotemporal import (
    ContinuousControlSynthesizer,
    DynamicEntityTracker,
    SE2KinematicModel,
)
from hbllm.hcir.planning.stabilization_ilqr import (
    IterativeLQRPlanner,
)
from hbllm.hcir.planning.synergies import (
    detect_oscillating_partial_step,
    extract_entity_footprint,
    plan_frontier_bfs,
    plan_multi_step_rules,
    rank_safe_fallback,
)
from hbllm.hcir.planning.tamp_rrt import BilevelTAMPPlanner
from hbllm.hcir.planning.universal_spatial import UniversalSpatialPlanMixin
from hbllm.hcir.planning.universal_types import (
    _MAX_EXPERIENCE_RECORDS,
    _MAX_RULES,
    _MAX_TRANSITIONS,
    ActionSchema,
    ExperienceRecord,
    GoalSpec,
    PlannedExecution,
    PlannedStep,
    SymbolicObservation,
    SymbolicTransitionRule,
    TransitionEdge,
    _is_wildcard_pattern,
    canonical_param_key,
    canonical_state_signature,
    compile_symbolic_plan_to_stream,
    compute_fact_diff,
    execute_instruction_stream_sync,
)
from hbllm.hcir.planning.universal_workspace import UniversalWorkspaceMixin
from hbllm.hcir.snn.reflex import SpikingReflexArc
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome

__all__ = [
    "ActionSchema",
    "ExperienceRecord",
    "GoalSpec",
    "PlannedExecution",
    "PlannedStep",
    "SymbolicObservation",
    "SymbolicTransitionRule",
    "TransitionEdge",
    "UniversalSymbolicPlanner",
    "canonical_param_key",
    "canonical_state_signature",
    "compile_symbolic_plan_to_stream",
    "compute_fact_diff",
    "execute_instruction_stream_sync",
]


class UniversalSymbolicPlanner(UniversalWorkspaceMixin, UniversalSpatialPlanMixin):
    """Task- and agent-agnostic bottom-up skill learner & multi-step symbolic planner."""

    def __init__(self, *, transition_kb: TransitionKnowledgeBase | None = None) -> None:
        self.transition_kb = (
            transition_kb if transition_kb is not None else TransitionKnowledgeBase()
        )
        self.action_schemas: dict[str | int, ActionSchema] = {}
        self.rules: dict[str, SymbolicTransitionRule] = {}
        self.consolidated_skills: dict[str, SkillNode] = {}
        self.goals: dict[str, GoalSpec] = {}
        self.seeded_memories: dict[str, str] = {}
        self.memory_beliefs: dict[str, BeliefNode] = {}
        self.memory_constraints: dict[str, ConstraintNode] = {}
        self.experience_ledger: dict[tuple[bytes, str | int, str], ExperienceRecord] = {}
        self.transition_graph: dict[bytes, dict[tuple[str | int, str], TransitionEdge]] = {}
        self._param_registry: dict[str, dict[str, Any] | None] = {"": None}
        self.episode_trajectory: list[
            tuple[bytes, str | int, str, bytes, int, float, dict[str, Any]]
        ] = []
        self.failed_prefixes: set[tuple[bytes, tuple[tuple[str | int, str], ...]]] = set()
        self.active_skill_id: str | None = None
        self.active_plan_queue: deque[PlannedStep] = deque()
        self.subgoal_stack: list[GoalSpec] = []
        self._best_goal_dist: float = float("inf")
        self._prev_goal_dist: float = float("inf")
        self._action_progress_bias: dict[tuple[str | int, str], float] = {}
        self._state_visit_counts: dict[bytes, int] = {}
        self._steps_without_progress: int = 0
        self.conflict_level: float = 0.0
        self.replan_count: int = 0
        self._pending_expected_effects: dict[str, Any] = {}
        # Empirically calibrated domain-blind kinematics, affordances & constraints
        self._motion_vectors: dict[tuple[str | int, str], tuple[int, int]] = {}
        self._motion_histograms: dict[tuple[str | int, str], dict[tuple[int, int], int]] = {}
        self._cross_seed_soft_fatal: bool = False
        self._nondeterministic_transitions: int = 0
        self._metric_vectors: dict[tuple[str | int, str], tuple[float, float]] = {}
        self._non_motion_actions: set[tuple[str | int, str]] = set()
        self._zero_motion_trials: dict[tuple[str | int, str], int] = {}
        self._coupled_features: set[int] = set()
        self._fatal_features: set[int] = set()
        self._current_episode_fatal_features: set[int] = set()
        self._terminal_success_features: set[int] = set()
        self._fatal_shapes: set[tuple[int, int]] = set()
        self._terminal_success_shapes: set[tuple[int, int]] = set()
        self._fatal_positions: set[tuple[int, int]] = set()
        self._probed_entity_actions: dict[
            tuple[tuple[int, int], int], set[tuple[str | int, str]]
        ] = {}
        self._probed_feature_actions: dict[int, set[tuple[str | int, str]]] = {}
        self._entity_probe_done: set[tuple[tuple[int, int], int]] = set()
        self._step_blocked_targets: set[tuple[tuple[int, int], int]] = set()
        self._dir_blocked_targets: set[tuple[tuple[int, int], int, tuple[int, int]]] = set()
        self._coupled_unsolvable: set[tuple[int, int, int, int, tuple[int, int]]] = set()
        self._separated_features: set[int] = set()
        self._newly_unlocked_features: set[int] = set()
        self._last_sep_count: int | None = None
        self._last_non_ego_sig: tuple[Any, ...] | None = None
        self._metric_step_blocked: dict[tuple[float, float], set[tuple[str | int, str]]] = {}
        self._synced_op_versions: dict[tuple[int, str], str] = {}
        self._entity_tracker = DynamicEntityTracker()
        self._se2_model = SE2KinematicModel()
        self._continuous_ctrl = ContinuousControlSynthesizer()
        self._general_mpc = GeneralMPCPlanner()
        self._ilqr_planner = IterativeLQRPlanner()
        self._belief_tree = BeliefTreePlanner()
        self._tamp_planner = BilevelTAMPPlanner()
        self._scheduler = TemporalResourceScheduler()
        self._hierarchical = HierarchicalPlannerCoordinator()
        self._actuator_bounds: dict[str | int, dict[str, tuple[float, float]]] = {}
        self._inert_param_vecs: dict[str | int, deque[dict[str, float]]] = {}
        # Domain-blind attribute-class affordance generalization: (action_id, attr_sig) -> [attempts, mutations, goal_delta_sum]
        self._lifted_class_stats: dict[tuple[str | int, bytes], list[float]] = {}
        self._turn_kinematics = TurnBasedKinematicModel()
        self._adversarial_search = AdversarialSearchPlanner(self._turn_kinematics)
        self._turn_blocked_moves: dict[bytes, set[tuple[int, int, int, int]]] = {}
        self._turn_history_hashes: set[bytes] = set()
        self._affordance_map = CoreSpatialAffordanceMap()
        self._recent_causal_trigger: tuple[int, int] | None = None
        self._causal_step_counter: int = 0
        self._recalibration_probes: int = 0
        self._transform_planner = AbstractTransformPlanner()
        self._causal_affordance = CausalAffordanceModel()
        self._global_dynamics = GlobalSetDynamicsModel()
        self._plan_composer = CompositionalPlanEngine()
        self.reflex_arc = SpikingReflexArc()

    def set_multi_agent_blackboard(self, blackboard: Any | None) -> None:
        """Attach a shared multi-agent blackboard so peer engines coordinate intents."""
        self._hierarchical.set_multi_agent_blackboard(blackboard)

    def _empirical_slip_rate(self) -> float:
        """Return empirical stochastic displacement divergence rate across calibrated actions."""
        total = 0
        modes = 0
        for hist in self._motion_histograms.values():
            if not hist:
                continue
            total += sum(hist.values())
            modes += max(hist.values())
        if total < 4:
            return 0.0
        return max(0.0, 1.0 - (modes / total))

    def feature_lethal_prob(self, feat: int) -> float:
        """Return Bayesian Dirichlet posterior lethality probability P(lethal | obs) for `feat`."""
        if feat in self._current_episode_fatal_features:
            belief = self.transition_kb.get_belief(feat, scope="feature")
            return max(0.85, belief.dirichlet_posterior().p_lethal if belief is not None else 0.85)
        belief = self.transition_kb.get_belief(feat, scope="feature")
        if belief is None:
            return 0.95 if feat in self._fatal_features else (0.05 / 1.1)
        return belief.dirichlet_posterior().p_lethal

    def feature_goal_prob(self, feat: int) -> float:
        """Return Bayesian Dirichlet posterior terminal-goal probability for `feat`."""
        belief = self.transition_kb.get_belief(feat, scope="feature")
        if belief is None:
            return 0.95 if feat in self._terminal_success_features else 0.0
        return belief.dirichlet_posterior().p_goal

    def feature_expected_risk(self, feat: int) -> float:
        """Return calibrated expected terminal penalty for SSP risk-weighted graph planning."""
        p_lethal = self.feature_lethal_prob(feat)
        if p_lethal < 0.25 and feat not in self._fatal_features:
            return 0.0
        return 5000.0 * max(p_lethal, 0.5 if feat in self._fatal_features else 0.0)

    def current_context_hard_fatal_features(self) -> set[int]:
        """Return features verified lethal within the current context epoch or episode."""
        hard = set(self._current_episode_fatal_features)
        cur_epoch = self.transition_kb._context_epoch
        for ff in self._fatal_features:
            belief = self.transition_kb.get_belief(ff, scope="feature")
            if belief is None:
                continue
            ep = belief.outcome_epochs.get(
                TransitionOutcome.TERMINAL_FAIL.value, belief.verified_epoch
            )
            if ep == cur_epoch and belief.dirichlet_posterior().p_lethal >= 0.45:
                hard.add(int(ff))
        return hard

    def _sync_role_views_from_kb(self) -> None:
        """Synchronize compatibility role sets from Dirichlet posteriors in `TransitionKnowledgeBase`."""
        for feat_key, belief in self.transition_kb._feature_beliefs.items():
            if not isinstance(feat_key, int) or isinstance(feat_key, bool):
                continue
            post = belief.dirichlet_posterior()
            if feat_key in self._current_episode_fatal_features or (
                post.p_lethal >= 0.45
                and post.p_lethal > post.p_goal
                and not belief.resists_single_fatal_override()
            ):
                self._fatal_features.add(feat_key)
                self._terminal_success_features.discard(feat_key)
            elif post.p_goal >= 0.45 and post.p_goal > post.p_lethal:
                self._terminal_success_features.add(feat_key)
                self._fatal_features.discard(feat_key)
            elif belief.resists_single_fatal_override():
                self._fatal_features.discard(feat_key)

    def apply_mission_priors(self, goal_features: set[int], hazard_features: set[int]) -> None:
        """Record grounded linguistic mission priors as strong Dirichlet beliefs in `TransitionKB`."""
        self.transition_kb.begin_context_epoch()
        self._current_episode_fatal_features.clear()
        if goal_features:
            self._terminal_success_features.clear()
        for gf in goal_features:
            self.transition_kb.retract_outcome(gf, TransitionOutcome.TERMINAL_FAIL, scope="feature")
            self.transition_kb.record_outcome(
                gf,
                TransitionOutcome.TERMINAL_WIN,
                scope="feature",
                weight=3.0,
                evidence="mission_prior",
            )
            self._terminal_success_features.add(int(gf))
            self._fatal_features.discard(int(gf))
        self._fatal_features.clear()
        for hf in hazard_features - goal_features:
            self.transition_kb.retract_outcome(hf, TransitionOutcome.TERMINAL_WIN, scope="feature")
            self.transition_kb.record_outcome(
                hf,
                TransitionOutcome.TERMINAL_FAIL,
                scope="feature",
                weight=3.0,
                evidence="mission_prior",
            )
            self._fatal_features.add(int(hf))
            self._current_episode_fatal_features.add(int(hf))
        self._sync_role_views_from_kb()
        self._cross_seed_soft_fatal = False
        self.active_plan_queue.clear()

    def _record_kb_outcomes(
        self,
        *,
        p_entities: Sequence[Mapping[str, Any]],
        p_er: int,
        p_ec: int,
        c_er: Any,
        c_ec: Any,
        b_key: tuple[str | int, str],
        moved_grid: bool,
        is_failure: bool,
        is_success: bool,
        before_fatal: set[int],
        before_goal: set[int],
    ) -> None:
        """Record Dirichlet transition outcomes into `TransitionKnowledgeBase`."""
        newly_fatal = self._fatal_features - before_fatal
        newly_goal = self._terminal_success_features - before_goal
        if is_failure:
            for ff in newly_fatal:
                self._current_episode_fatal_features.add(int(ff))
                self.transition_kb.retract_outcome(
                    int(ff), TransitionOutcome.TERMINAL_WIN, scope="feature"
                )
                self.transition_kb.record_outcome(
                    int(ff), TransitionOutcome.TERMINAL_FAIL, scope="feature", weight=1.5
                )
        elif is_success:
            for gf in newly_goal:
                self._current_episode_fatal_features.discard(int(gf))
                self.transition_kb.retract_outcome(
                    int(gf), TransitionOutcome.TERMINAL_FAIL, scope="feature"
                )
                self.transition_kb.record_outcome(
                    int(gf), TransitionOutcome.TERMINAL_WIN, scope="feature", weight=1.5
                )
        elif moved_grid and isinstance(c_er, int) and isinstance(c_ec, int):
            dst = (int(c_er), int(c_ec))
            for ent in p_entities:
                cells = {
                    (int(pt[0]), int(pt[1]))
                    for pt in (ent.get("cells") or (ent.get("pos", ()),))
                    if isinstance(pt, (list, tuple)) and len(pt) == 2
                }
                if dst in cells:
                    ef = int(ent.get("feat", -1))
                    if ef >= 0:
                        self.transition_kb.record_outcome(
                            ef, TransitionOutcome.TRAVERSED, scope="feature", weight=1.0
                        )
        elif (not moved_grid) and b_key in self._motion_vectors:
            vr, vc = self._motion_vectors[b_key]
            stepped = (p_er + vr, p_ec + vc)
            for ent in p_entities:
                cells = {
                    (int(pt[0]), int(pt[1]))
                    for pt in (ent.get("cells") or (ent.get("pos", ()),))
                    if isinstance(pt, (list, tuple)) and len(pt) == 2
                }
                if stepped in cells:
                    ef = int(ent.get("feat", -1))
                    if ef >= 0:
                        self.transition_kb.record_outcome(
                            ef, TransitionOutcome.BLOCKED, scope="feature", weight=0.5
                        )
        self._sync_role_views_from_kb()

    def observe_raw_lattice(
        self,
        raw_lattice: Any,
        *,
        ego_pos: tuple[int, int] | None = None,
        prev_ego_pos: tuple[int, int] | None = None,
        intended_vec: tuple[int, int] | None = None,
        moved: bool = False,
    ) -> None:
        """Feed raw discrete observations into `CoreSpatialAffordanceMap` for affordance learning."""
        self._affordance_map.observe_lattice(
            raw_lattice,
            ego_pos=ego_pos,
            prev_ego_pos=prev_ego_pos,
            intended_vec=intended_vec,
            moved=moved,
            transition_kb=self.transition_kb,
        )

    def _assimilate_empirical_dynamics(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        action_id: str | int,
        pkey: str,
        changed_count: int,
        is_failure: bool,
        is_success: bool,
        params: Mapping[str, Any] | None = None,
        prev_metadata: Mapping[str, Any] | None = None,
        curr_metadata: Mapping[str, Any] | None = None,
        curr_lattice: Any | None = None,
        noop_attempts: int = 1,
    ) -> None:
        """Induce domain-blind motion vectors, SE(2)/continuous dynamics, and fatal/goal priors."""
        b_key = (action_id, pkey)
        prev_pg = (
            prev_metadata.get("perceptual_graph") if isinstance(prev_metadata, Mapping) else None
        )
        curr_pg = (
            curr_metadata.get("perceptual_graph") if isinstance(curr_metadata, Mapping) else None
        )
        p_er, p_ec = prev_facts.get("ego_r"), prev_facts.get("ego_c")
        c_er, c_ec = curr_facts.get("ego_r"), curr_facts.get("ego_c")
        prev_facts_adj: Mapping[str, Any] = prev_facts
        skip_grid_cal = False
        if isinstance(prev_pg, Mapping) and isinstance(curr_pg, Mapping):
            p_mf = prev_pg.get("mover_feat")
            c_mf = curr_pg.get("mover_feat")
            if p_mf is not None and c_mf is not None and int(p_mf) != int(c_mf):
                found_prev_pos: tuple[int, int] | None = None
                for ent in prev_pg.get("entities") or ():
                    if int(ent.get("feat", -1)) == int(c_mf) and int(ent.get("count", 0)) == 1:
                        pos = ent.get("pos")
                        if isinstance(pos, (list, tuple)) and len(pos) == 2:
                            found_prev_pos = (int(pos[0]), int(pos[1]))
                            break
                if found_prev_pos is not None:
                    p_er, p_ec = found_prev_pos
                    prev_facts_adj = {**prev_facts, "ego_r": p_er, "ego_c": p_ec}
                else:
                    skip_grid_cal = True

        if skip_grid_cal:
            moved_grid, dr_obs, dc_obs = False, 0, 0
        else:
            moved_grid, dr_obs, dc_obs = calibrate_grid_displacement(
                prev_facts=prev_facts_adj,
                curr_facts=curr_facts,
                b_key=b_key,
                pkey=pkey,
                is_failure=is_failure,
                is_success=is_success,
                motion_vectors=self._motion_vectors,
                non_motion_actions=self._non_motion_actions,
                motion_histograms=self._motion_histograms,
            )
        if is_failure:
            self._cross_seed_soft_fatal = False

        se2_moved = False
        cont_moved = False
        if not is_failure and not is_success:
            se2_moved = self._se2_model.assimilate(
                prev_facts=prev_facts_adj, curr_facts=curr_facts, action_id=action_id, pkey=pkey
            )
            if se2_moved:
                self._non_motion_actions.discard(b_key)
            cont_moved = assimilate_continuous_controller(
                prev_facts=prev_facts_adj,
                curr_facts=curr_facts,
                action_id=action_id,
                params=params,
                actuator_bounds=self._actuator_bounds,
                ilqr_planner=self._ilqr_planner,
                general_mpc=self._general_mpc,
                continuous_ctrl=self._continuous_ctrl,
            )
            if cont_moved:
                self._non_motion_actions.discard(b_key)

        moved_metric = assimilate_metric_displacement(
            prev_facts=prev_facts_adj,
            curr_facts=curr_facts,
            b_key=b_key,
            changed_count=changed_count,
            is_failure=is_failure,
            is_success=is_success,
            saw_rotation=self._se2_model.saw_rotation,
            metric_vectors=self._metric_vectors,
            metric_step_blocked=self._metric_step_blocked,
            non_motion_actions=self._non_motion_actions,
        )
        prev_ego_locked = (
            False if isinstance(prev_pg, Mapping) and prev_pg.get("ego_locked") is False else True
        )
        if (
            not prev_ego_locked
            and isinstance(curr_pg, Mapping)
            and curr_pg.get("ego_locked") is True
        ):
            self._zero_motion_trials.clear()
        classify_unparameterized_non_motion(
            prev_facts=prev_facts_adj,
            action_id=action_id,
            b_key=b_key,
            pkey=pkey,
            changed_count=changed_count,
            is_failure=is_failure,
            is_success=is_success,
            moved_any=(moved_grid or moved_metric or se2_moved or cont_moved),
            motion_vectors=self._motion_vectors,
            actuator_bounds=self._actuator_bounds,
            zero_motion_trials=self._zero_motion_trials,
            non_motion_actions=self._non_motion_actions,
            ego_locked=prev_ego_locked,
        )
        if moved_grid:
            discover_coupled_entity_features(
                prev_facts=prev_facts_adj,
                curr_facts=curr_facts,
                dr_obs=dr_obs,
                dc_obs=dc_obs,
                coupled_features=self._coupled_features,
            )
        non_ego_mutated = False
        if isinstance(curr_pg, Mapping):
            curr_non_ego = compute_non_ego_signature(curr_pg)
            if self._last_non_ego_sig is not None and curr_non_ego != self._last_non_ego_sig:
                non_ego_mutated = True
            self._last_non_ego_sig = curr_non_ego

        if isinstance(prev_pg, Mapping) and isinstance(p_er, int) and isinstance(p_ec, int):
            p_entities = prev_pg.get("entities") or ()
            update_entity_probe_state(
                p_entities=p_entities,
                p_er=p_er,
                p_ec=p_ec,
                b_key=b_key,
                moved_grid=moved_grid,
                non_ego_mutated=non_ego_mutated,
                motion_vectors=self._motion_vectors,
                dir_blocked_targets=self._dir_blocked_targets,
                step_blocked_targets=self._step_blocked_targets,
                probed_entity_actions=self._probed_entity_actions,
                probed_feature_actions=self._probed_feature_actions,
                entity_probe_done=self._entity_probe_done,
                separated_features=self._separated_features,
                dr_obs=dr_obs,
                dc_obs=dc_obs,
                slip_rate=self._empirical_slip_rate(),
                noop_attempts=noop_attempts,
                non_motion_actions=self._non_motion_actions,
            )
            before_fatal = set(self._fatal_features)
            before_goal = set(self._terminal_success_features)
            attribute_terminal_collision(
                p_entities=p_entities,
                curr_pg=curr_pg if isinstance(curr_pg, Mapping) else None,
                p_er=p_er,
                p_ec=p_ec,
                c_er=c_er,
                c_ec=c_ec,
                b_key=b_key,
                is_failure=is_failure,
                is_success=is_success,
                motion_vectors=self._motion_vectors,
                fatal_features=self._fatal_features,
                fatal_positions=self._fatal_positions,
                fatal_shapes=self._fatal_shapes,
                terminal_success_features=self._terminal_success_features,
                terminal_success_shapes=self._terminal_success_shapes,
            )
            self._record_kb_outcomes(
                p_entities=p_entities,
                p_er=p_er,
                p_ec=p_ec,
                c_er=c_er,
                c_ec=c_ec,
                b_key=b_key,
                moved_grid=moved_grid,
                is_failure=is_failure,
                is_success=is_success,
                before_fatal=before_fatal,
                before_goal=before_goal,
            )

        has_dynamic_entity = False
        if isinstance(curr_pg, Mapping) and not is_failure and not is_success:
            ego_pt = resolve_tracker_ego_point(
                curr_pg, curr_facts.get("agent_x"), curr_facts.get("agent_y")
            )
            self._entity_tracker.observe(
                curr_pg,
                ego_pos=ego_pt,
                fatal_features=self._fatal_features,
                fatal_shapes=self._fatal_shapes,
                goal_features=self._terminal_success_features,
                goal_shapes=self._terminal_success_shapes,
            )
            has_dynamic_entity = any(
                abs(tr.vel[0]) > 0.15 or abs(tr.vel[1]) > 0.15
                for tr in self._entity_tracker.tracks.values()
            )

        causal_unlocked = False
        if isinstance(prev_pg, Mapping) and isinstance(curr_pg, Mapping):
            self._causal_step_counter += 1
            if not is_failure and not is_success:
                self._recent_causal_trigger, causal_unlocked = detect_and_record_causal_unlocks(
                    p_entities=prev_pg.get("entities") or (),
                    c_entities=curr_pg.get("entities") or (),
                    c_er=c_er,
                    c_ec=c_ec,
                    moved_grid=moved_grid,
                    step_idx=self._causal_step_counter,
                    recent_trigger=self._recent_causal_trigger,
                    step_blocked_targets=self._step_blocked_targets,
                    transition_kb=self.transition_kb,
                )

        if curr_lattice is not None:
            ego_c_tup = (
                (int(c_er), int(c_ec)) if isinstance(c_er, int) and isinstance(c_ec, int) else None
            )
            ego_p_tup = (
                (int(p_er), int(p_ec)) if isinstance(p_er, int) and isinstance(p_ec, int) else None
            )
            self.observe_raw_lattice(
                curr_lattice,
                ego_pos=ego_c_tup,
                prev_ego_pos=ego_p_tup,
                intended_vec=self._motion_vectors.get(b_key),
                moved=moved_grid,
            )

        def _reset_unlock_conflict() -> None:
            self.conflict_level = 0.0
            self._steps_without_progress = 0

        self._last_sep_count = invalidate_unlocked_obstacles(
            curr_facts=curr_facts,
            last_sep_count=self._last_sep_count,
            non_ego_mutated=(non_ego_mutated or causal_unlocked),
            moved_grid=moved_grid,
            has_dynamic_entity=has_dynamic_entity,
            step_blocked_targets=self._step_blocked_targets,
            dir_blocked_targets=self._dir_blocked_targets,
            probed_entity_actions=self._probed_entity_actions,
            entity_probe_done=self._entity_probe_done,
            on_unlock_fn=_reset_unlock_conflict,
        )
        if isinstance(curr_pg, Mapping) and not is_failure and not is_success:
            curr_reach_feats = {
                int(e["feat"])
                for e in (curr_pg.get("entities") or ())
                if e.get("reachable") and isinstance(e.get("feat"), int)
            }
            just_unlocked = curr_reach_feats & self._separated_features
            if just_unlocked:
                self._newly_unlocked_features = set(just_unlocked)
                self._separated_features.difference_update(just_unlocked)
            else:
                self._newly_unlocked_features.intersection_update(curr_reach_feats)

    def record_transition(
        self,
        *,
        prev_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        curr_facts: Mapping[str, Any],
        prev_sig: bytes | None = None,
        curr_sig: bytes | None = None,
        goals: Sequence[GoalSpec] = (),
        goal_distance: float | None = None,
        is_failure: bool = False,
        is_success: bool = False,
        prev_metadata: Mapping[str, Any] | None = None,
        curr_metadata: Mapping[str, Any] | None = None,
        curr_lattice: Any | None = None,
        workspace: Any | None = None,
    ) -> ExperienceRecord:
        """Record an empirical transition outcome and run bottom-up rule + skill induction."""
        p_sig = prev_sig if prev_sig is not None else canonical_state_signature(prev_facts)
        c_sig = curr_sig if curr_sig is not None else canonical_state_signature(curr_facts)
        if (
            isinstance(prev_metadata, Mapping)
            and prev_metadata.get("turn_based_grid")
            and "turn_grid" in prev_metadata
            and isinstance(curr_metadata, Mapping)
            and "turn_grid" in curr_metadata
            and isinstance(params, Mapping)
        ):
            import numpy as _np

            p_g = _np.asarray(prev_metadata["turn_grid"], dtype=_np.int16)
            c_g = _np.asarray(curr_metadata["turn_grid"], dtype=_np.int16)
            mid_raw = curr_metadata.get("mid_lattice")
            m_g = _np.asarray(mid_raw, dtype=_np.int16) if mid_raw is not None else None
            if m_g is not None:
                self._turn_history_hashes.add(bytes(int(x) + 8 for x in m_g.ravel().tolist()))
            rej = bool(curr_metadata.get("actuation_rejected")) or _np.array_equal(p_g, c_g)
            if rej and all(k in params for k in ("fr", "fc", "tr", "tc")):
                self._turn_blocked_moves.setdefault(p_sig, set()).add(
                    (int(params["fr"]), int(params["fc"]), int(params["tr"]), int(params["tc"]))
                )
            term_out = "win" if is_success else ("loss" if is_failure else None)
            self._turn_kinematics.observe_trial(
                prev_grid=p_g,
                action_params=params,
                curr_grid=c_g,
                rejected=rej,
                mid_grid=m_g,
                terminal_outcome=term_out,
            )

        pkey = canonical_param_key(params)
        if pkey not in self._param_registry and len(self._param_registry) < _MAX_EXPERIENCE_RECORDS:
            self._param_registry[pkey] = dict(params) if params else None

        exp_key = (p_sig, action_id, pkey)
        rec = self.experience_ledger.get(exp_key)
        if rec is None:
            if len(self.experience_ledger) >= _MAX_EXPERIENCE_RECORDS:
                self.experience_ledger.pop(next(iter(self.experience_ledger)), None)
            rec = ExperienceRecord()
            self.experience_ledger[exp_key] = rec

        prev_unlocked = frozenset(self._newly_unlocked_features)
        prev_mode_tx = self._causal_affordance._mode_transformed_this_ep
        rep_needed_before, _, _ = self._causal_affordance.should_seek_replenish(prev_facts)
        self._causal_affordance.observe_fact_drift(
            prev_facts=prev_facts,
            action_id=action_id,
            param_key=pkey,
            curr_facts=curr_facts,
            actuation_rejected=bool(
                isinstance(curr_metadata, Mapping) and curr_metadata.get("actuation_rejected")
            ),
            prev_metadata=prev_metadata,
            curr_metadata=curr_metadata,
        )
        deltas, changed_count = compute_fact_diff(prev_facts, curr_facts)
        if (
            isinstance(curr_metadata, Mapping)
            and curr_metadata.get("actuation_rejected")
            and not is_failure
            and not is_success
        ):
            deltas = {}
            changed_count = 0
        else:
            eff_deltas = self._causal_affordance.effective_controllable_deltas(deltas)
            if not is_failure and not is_success and not eff_deltas:
                deltas = {}
                changed_count = 0
            else:
                deltas = eff_deltas
                changed_count = len(eff_deltas)
        rec.attempts += 1
        if is_success:
            rec.success_count += 1
        if is_failure:
            rec.fatal_count += 1
        if changed_count > 0:
            rec.mutation_count += 1
        elif not is_success:
            rec.noop_count += 1
            if pkey and isinstance(params, Mapping):
                num_p = {
                    str(k): float(v)
                    for k, v in params.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if num_p:
                    q = self._inert_param_vecs.get(action_id)
                    if q is None:
                        q = deque(maxlen=32)
                        self._inert_param_vecs[action_id] = q
                    q.append(num_p)

        if len(self.transition_graph) >= _MAX_TRANSITIONS and p_sig not in self.transition_graph:
            self.transition_graph.pop(next(iter(self.transition_graph)), None)
        prev_edge = self.transition_graph.get(p_sig, {}).get((action_id, pkey))
        if prev_edge is not None and prev_edge.next_sig != c_sig:
            self._nondeterministic_transitions += 1
        self.transition_graph.setdefault(p_sig, {})[(action_id, pkey)] = TransitionEdge(
            next_sig=c_sig,
            changed_count=changed_count,
            is_failure=bool(is_failure),
            is_success=bool(is_success),
        )

        # Evaluate goal progress (caller distance or GoalSpec evaluation)
        g_dist = float("inf")
        if goal_distance is not None:
            g_dist = float(goal_distance)
        else:
            active_goals = list(goals) or (
                [self.subgoal_stack[-1]] if self.subgoal_stack else list(self.goals.values())
            )
            if active_goals:
                g_dist = active_goals[0].evaluate_distance(curr_facts)
        goal_improved = False
        if g_dist < self._best_goal_dist - 1e-6:
            goal_improved = self._best_goal_dist < float("inf")
            self._best_goal_dist = g_dist

        # Update domain-blind scalar progress bias per (action_id, param_key)
        b_key = (action_id, pkey)
        self._assimilate_empirical_dynamics(
            prev_facts=prev_facts,
            curr_facts=curr_facts,
            action_id=action_id,
            pkey=pkey,
            changed_count=changed_count,
            is_failure=is_failure,
            is_success=is_success,
            params=params,
            prev_metadata=prev_metadata,
            curr_metadata=curr_metadata,
            curr_lattice=curr_lattice,
            noop_attempts=max(1, rec.noop_count),
        )
        if is_failure:
            self._action_progress_bias[b_key] = -10.0
        elif changed_count == 0 and not is_success:
            if b_key not in self._motion_vectors and b_key not in self._metric_vectors:
                old_b = self._action_progress_bias.get(b_key, 0.0)
                self._action_progress_bias[b_key] = min(old_b, -0.25)
        elif g_dist < float("inf") and self._prev_goal_dist < float("inf"):
            delta = self._prev_goal_dist - g_dist
            old_b = self._action_progress_bias.get(b_key)
            self._action_progress_bias[b_key] = (
                delta if old_b is None else (0.5 * old_b + 0.5 * delta)
            )
        if not self._actuator_bounds:
            step_rew = (
                max(-1.0, min(2.0, self._prev_goal_dist - g_dist))
                if (g_dist < float("inf") and self._prev_goal_dist < float("inf"))
                else 0.0
            )
            self._belief_tree.model.record(
                prev_sig=p_sig,
                action_id=action_id,
                pkey=pkey,
                curr_sig=c_sig,
                curr_facts=curr_facts,
                step_reward=step_rew,
                is_success=is_success,
                is_failure=is_failure,
            )
        attr_sig = self._extract_binding_attr_sig(action_id, params, prev_metadata)
        if attr_sig is not None:
            st = self._lifted_class_stats.setdefault((action_id, attr_sig), [0.0, 0.0, 0.0])
            st[0] += 1.0
            if changed_count > 0 or is_success:
                st[1] += 1.0
            if g_dist < float("inf") and self._prev_goal_dist < float("inf"):
                st[2] += max(-1.0, min(2.0, self._prev_goal_dist - g_dist))
        if pkey and isinstance(prev_metadata, Mapping):
            b_attrs_p = prev_metadata.get("binding_attributes")
            if isinstance(b_attrs_p, Mapping):
                raw_ap = b_attrs_p.get(f"{action_id}:{pkey}") or b_attrs_p.get(pkey)
                if isinstance(raw_ap, Mapping) and raw_ap.get("control_group"):
                    self._causal_affordance.observe_control_group(
                        action_id,
                        str(raw_ap["control_group"]),
                        mutated=(changed_count > 0 or is_success),
                    )
        if not pkey:
            self._causal_affordance.observe_context_outcome(
                action_id, prev_facts, mutated=(changed_count > 0 or is_success)
            )
        if is_success and not goals and not self.goals:
            self._causal_affordance.observe_terminal_success(
                prev_facts=prev_facts,
                curr_facts=curr_facts,
                prev_metadata=prev_metadata,
                curr_metadata=curr_metadata,
            )
        p_sv = prev_facts.get("state_vars")
        c_sv = curr_facts.get("state_vars")
        if isinstance(p_sv, Mapping) and isinstance(c_sv, Mapping):
            c_grp, v_anc = self._transform_planner.relational_inducer.extract_action_meta(
                action_id, params, prev_metadata, canonical_param_key
            )
            self._transform_planner.observe_var_transition(
                p_sv,
                action_id,
                pkey,
                c_sv,
                control_group=c_grp,
                var_anchor=v_anc,
            )
        if not pkey and isinstance(prev_metadata, Mapping) and isinstance(curr_metadata, Mapping):
            p_pg = prev_metadata.get("perceptual_graph")
            c_pg = curr_metadata.get("perceptual_graph")
            if isinstance(p_pg, Mapping) and isinstance(c_pg, Mapping) and p_pg.get("ego") is None:
                self._global_dynamics.observe_transition(p_pg, action_id, c_pg)
        prev_step_gdist = float(self._prev_goal_dist)
        if g_dist < float("inf"):
            self._prev_goal_dist = g_dist
        self._transform_planner.record_transition(
            prev_sig=p_sig,
            action_id=action_id,
            param_key=pkey,
            curr_sig=c_sig,
            prev_gdist=prev_step_gdist,
            curr_gdist=g_dist,
        )

        # Note preconditions from prior snapshot (before this step changed them)
        prev_snapshot = {k: v for k, v in prev_facts.items() if isinstance(v, (bool, int, str))}
        self.episode_trajectory.append(
            (p_sig, action_id, pkey, c_sig, changed_count, g_dist, prev_snapshot)
        )
        if len(self.episode_trajectory) > 256:
            del self.episode_trajectory[: len(self.episode_trajectory) - 256]

        self._update_rule_contradictions_and_divergence(
            prev_facts=prev_facts,
            action_id=action_id,
            params=params,
            curr_facts=curr_facts,
            is_failure=is_failure,
        )
        # Induce L1 rule + L2 prerequisite + L2+ trajectory macro
        if changed_count > 0 and not is_failure:
            self._induce_leaf_rule(prev_facts, action_id, params, deltas, workspace=workspace)
        self._record_skill_feedback(
            curr_sig=c_sig,
            changed_count=changed_count,
            is_failure=is_failure,
            is_success=is_success,
            goal_improved=goal_improved,
        )
        self._update_conflict_state(
            c_sig=c_sig,
            is_failure=is_failure,
            is_success=is_success,
            goal_improved=goal_improved,
        )
        self._pop_satisfied_subgoals(curr_facts)
        self._record_failed_prefixes(c_sig, is_failure=is_failure, workspace=workspace)
        self._discover_prerequisite_skill(
            action_id=action_id,
            params=params,
            param_key=pkey,
            changed_count=changed_count,
            is_success=is_success,
            curr_facts_snapshot=prev_snapshot,
            workspace=workspace,
        )
        self._consolidate_trajectory_skill(
            is_success=is_success,
            goal_improved=goal_improved,
            workspace=workspace,
        )
        just_unlocked_now = bool(self._newly_unlocked_features - prev_unlocked)
        self._plan_composer.record_outcome(
            progressed=bool(is_success or goal_improved or just_unlocked_now),
            is_success=is_success,
            is_failure=is_failure,
            was_noop=bool(c_sig == p_sig and not is_success and not is_failure),
        )
        if not is_failure:
            self._plan_composer.check_and_record_milestones(
                unlocked_features=just_unlocked_now,
                rep_targets_before=rep_needed_before,
                depleting_keys=[k for k, s in self._causal_affordance._drift_sign.items() if s < 0],
                prev_facts=prev_facts,
                curr_facts=curr_facts,
                prev_mode_tx=prev_mode_tx,
                curr_mode_tx=self._causal_affordance._mode_transformed_this_ep,
                workspace=workspace,
            )
        if is_success:
            self._plan_composer.consolidate_composite_plans(workspace=workspace)
        goal_sig = "|".join(sorted(g.goal_id for g in goals)) if goals else ""
        self.reflex_arc.observe_outcome(
            p_sig,
            action_id,
            params=params,
            goal_sig=goal_sig,
            is_success=is_success,
            is_failure=is_failure,
            is_surprising=(c_sig == p_sig and not is_success),
        )
        return rec

    def _update_rule_contradictions_and_divergence(
        self,
        *,
        prev_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        curr_facts: Mapping[str, Any],
        is_failure: bool,
    ) -> None:
        """Detect mismatches between predicted effects and actual outcomes; replan on diverge."""
        p_dict = dict(params) if params else {}
        for rule in list(self.rules.values()):
            if rule.action_id != action_id or rule.param_pattern != p_dict:
                continue
            if not rule.matches(prev_facts):
                continue
            matched_effects = all(
                curr_facts.get(k, "__MISSING__") == ev for k, ev in rule.effects.items()
            )
            if not matched_effects:
                rule.contradictions += 1

        diverged = bool(is_failure and self.active_plan_queue)
        if self._pending_expected_effects:
            for k, exp_v in self._pending_expected_effects.items():
                if curr_facts.get(k, "__MISSING__") != exp_v:
                    diverged = True
                    break
        self._pending_expected_effects.clear()
        if diverged and self.active_plan_queue:
            self.active_plan_queue.clear()
            self.replan_count += 1
            if self.active_skill_id and (sk := self.consolidated_skills.get(self.active_skill_id)):
                new_beta = sk.beta_failure + 1.0
                total = max(1e-6, sk.alpha_success + new_beta)
                self.consolidated_skills[sk.id] = sk.model_copy(
                    update={
                        "beta_failure": new_beta,
                        "success_rate": max(0.0, min(1.0, sk.alpha_success / total)),
                    }
                )
            self.active_skill_id = None

    def _update_conflict_state(
        self,
        *,
        c_sig: bytes,
        is_failure: bool,
        is_success: bool,
        goal_improved: bool,
    ) -> None:
        """Track domain-blind stagnation and failures to suppress misleading greedy biases."""
        visits = self._state_visit_counts.get(c_sig, 0) + 1
        if (
            len(self._state_visit_counts) >= _MAX_TRANSITIONS
            and c_sig not in self._state_visit_counts
        ):
            self._state_visit_counts.pop(next(iter(self._state_visit_counts)), None)
        self._state_visit_counts[c_sig] = visits

        if is_success or goal_improved:
            self._steps_without_progress = 0
            self.conflict_level = 0.0
        elif is_failure or visits >= 3:
            self._steps_without_progress += 1
            delta = 0.25 if is_failure else 0.20
            self.conflict_level = min(1.0, self.conflict_level + delta)

    def _pop_satisfied_subgoals(self, curr_facts: Mapping[str, Any]) -> None:
        while self.subgoal_stack and self.subgoal_stack[-1].is_satisfied(curr_facts):
            self.subgoal_stack.pop()

    def generalize_rules(self, workspace: Any | None = None) -> int:
        """Abstract differing constant preconditions into `?var` patterns across matching rules."""
        grouped: dict[tuple[Any, tuple[tuple[str, Any], ...]], list[SymbolicTransitionRule]] = {}
        for r in self.rules.values():
            if any(_is_wildcard_pattern(v) for v in r.preconditions.values()):
                continue
            eff_sig = tuple(sorted((k, repr(v)) for k, v in r.effects.items()))
            grouped.setdefault((r.action_id, eff_sig), []).append(r)

        promoted = 0
        for (aid, eff_sig), bucket in grouped.items():
            if len(bucket) < 2:
                continue
            shared_keys = set(bucket[0].preconditions.keys())
            for r in bucket[1:]:
                shared_keys &= set(r.preconditions.keys())
            if not shared_keys:
                continue
            abstract_pre: dict[str, Any] = {}
            has_wildcard = False
            var_idx = 0
            for k in sorted(shared_keys):
                vals = {repr(r.preconditions[k]) for r in bucket}
                if len(vals) == 1:
                    abstract_pre[k] = bucket[0].preconditions[k]
                else:
                    abstract_pre[k] = f"?{k}_{var_idx}"
                    var_idx += 1
                    has_wildcard = True
            if not has_wildcard:
                continue
            digest = hashlib.blake2b(
                f"gen:{aid}:{sorted(abstract_pre.keys())}:{eff_sig}".encode(), digest_size=6
            ).hexdigest()
            rid = f"gen_{digest}"
            if rid not in self.rules and len(self.rules) < _MAX_RULES:
                gen_rule = SymbolicTransitionRule(
                    rule_id=rid,
                    action_id=aid,
                    param_pattern=dict(bucket[0].param_pattern),
                    preconditions=abstract_pre,
                    effects=dict(bucket[0].effects),
                    occurrences=sum(r.occurrences for r in bucket),
                    contradictions=sum(r.contradictions for r in bucket),
                )
                self.rules[rid] = gen_rule
                promoted += 1
                if workspace is not None:
                    self.sync_to_workspace(workspace, rule=gen_rule)
        return promoted

    def is_dead_end(
        self,
        state_sig: bytes,
        action_id: str | int,
        params: Mapping[str, Any] | None = None,
    ) -> bool:
        pkey = canonical_param_key(params)
        rec = self.experience_ledger.get((state_sig, action_id, pkey))
        if rec is None:
            return False
        if rec.success_count > 0:
            return False
        if rec.fatal_count > 0:
            return True
        if self._empirical_slip_rate() > 0.03 and (action_id, pkey) in self._motion_vectors:
            return rec.noop_count >= 3 and rec.mutation_count == 0
        return rec.is_proven_dead_end

    def is_prefix_failed(
        self,
        state_sig: bytes,
        action_id: str | int,
        params: Mapping[str, Any] | None = None,
        next_step: tuple[str | int, Mapping[str, Any] | None] | None = None,
    ) -> bool:
        if self.is_dead_end(state_sig, action_id, params):
            return True
        pkey = canonical_param_key(params)
        tok = (action_id, pkey)
        if (state_sig, (tok,)) in self.failed_prefixes:
            return True
        if next_step is not None:
            nxt_tok = (next_step[0], canonical_param_key(next_step[1]))
            if (state_sig, (tok, nxt_tok)) in self.failed_prefixes:
                return True
        edges = self.transition_graph.get(state_sig)
        if edges and tok in edges:
            edge = edges[tok]
            if edge.is_failure and edge.changed_count == 0:
                return True
            nxt_edges = self.transition_graph.get(edge.next_sig, {})
            if len(nxt_edges) >= 2 and all(e.is_failure for e in nxt_edges.values()):
                return True
        return False

    def _plan_from_skills(
        self,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        if not self.consolidated_skills:
            return None
        state_sig = observation.resolved_signature()
        ranked = sorted(
            self.consolidated_skills.values(),
            key=lambda s: (
                s.alpha_success / max(1.0, s.alpha_success + s.beta_failure),
                s.invocation_count,
            ),
            reverse=True,
        )
        has_pg = (
            isinstance(observation.metadata, Mapping) and "perceptual_graph" in observation.metadata
        )
        for skill in ranked:
            if skill.alpha_success <= skill.beta_failure:
                continue
            if has_pg and "win_macro" not in (skill.tags or ()):
                continue
            seq = (skill.properties or {}).get("sequence")
            if not isinstance(seq, list) or not seq:
                continue
            step0 = seq[0]
            if not isinstance(step0, dict) or "action_id" not in step0:
                continue
            aid0 = step0["action_id"]
            if aid0 not in avail_set:
                continue
            pre0 = step0.get("preconditions")
            if isinstance(pre0, dict) and pre0:
                # Match scalar preconditions present in observation.facts
                mismatch = any(
                    k in observation.facts and observation.facts[k] != v for k, v in pre0.items()
                )
                if mismatch:
                    continue
            prm0 = step0.get("params")
            nxt_pair = None
            if len(seq) >= 2 and isinstance(seq[1], dict) and "action_id" in seq[1]:
                nxt_pair = (seq[1]["action_id"], seq[1].get("params"))
            if self.is_prefix_failed(
                state_sig, aid0, prm0, next_step=nxt_pair
            ) or self._is_fatal_step(observation, aid0, prm0):
                continue
            steps = [
                PlannedStep(
                    action_id=s["action_id"],
                    params=dict(s["params"]) if isinstance(s.get("params"), dict) else None,
                    rule_id=str(skill.id),
                )
                for s in seq
                if isinstance(s, dict) and s.get("action_id") in avail_set
            ]
            if not steps:
                continue
            goal_label = str((skill.properties or {}).get("goal_id") or skill.skill_name)
            stream = compile_symbolic_plan_to_stream(steps, goal_id=goal_label)
            if execute_in_vm:
                vm_out = execute_instruction_stream_sync(
                    stream, workspace=workspace, services=services
                )
                if vm_out is not None and "action_id" in vm_out:
                    steps[0].action_id = vm_out["action_id"]
            self.active_skill_id = skill.id
            self.active_plan_queue = deque(steps[1:])
            return PlannedExecution(
                steps=steps,
                goal_id=goal_label,
                instruction_stream=stream,
                branch="consolidated_skill",
                source_skill_id=skill.id,
                confidence=float(skill.success_rate),
            )
        return None

    def _is_oscillating_partial_step(
        self,
        start_sig: bytes,
        first_step: PlannedStep,
        *,
        reaches_top_goal: bool,
    ) -> bool:
        """Reject non-terminal heuristic/subgoal steps that ping-pong over recently visited states."""
        return detect_oscillating_partial_step(
            transition_graph=self.transition_graph,
            episode_trajectory=self.episode_trajectory,
            state_visit_counts=self._state_visit_counts,
            start_sig=start_sig,
            action_id=first_step.action_id,
            param_key=canonical_param_key(first_step.params),
            reaches_top_goal=reaches_top_goal,
        )

    def _plan_multi_step_rules(
        self,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        override_goals: Sequence[GoalSpec] | None = None,
        max_depth: int = 16,
        max_expansions: int = 1024,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
        use_native: bool = True,
    ) -> PlannedExecution | None:
        goals = (
            list(override_goals)
            if override_goals is not None
            else (list(observation.goals) or list(self.goals.values()))
        )
        if not goals or not self.rules:
            return None
        primary = goals[0]
        d0 = primary.evaluate_distance(observation.facts)
        if d0 <= 1e-9:
            return None

        start_sig = observation.resolved_signature()
        active_rules = [
            r for r in self.rules.values() if r.action_id in avail_set and r.confidence >= 0.45
        ]
        if not active_rules:
            return None

        def _rule_step(r: SymbolicTransitionRule) -> PlannedStep:
            return PlannedStep(
                action_id=r.action_id,
                params=dict(r.param_pattern) if r.param_pattern else None,
                rule_id=r.rule_id,
                expected_effects=dict(r.effects),
            )

        res = plan_multi_step_rules(
            facts=observation.facts,
            active_rules=active_rules,
            goal=primary,
            has_override_goals=override_goals is not None,
            prefix_failed_fn=lambda r: self.is_prefix_failed(
                start_sig, r.action_id, r.param_pattern
            ),
            oscillating_first_step_fn=lambda r, reaches: self._is_oscillating_partial_step(
                start_sig, _rule_step(r), reaches_top_goal=reaches
            ),
            state_signature_fn=canonical_state_signature,
            max_depth=max_depth,
            max_expansions=max_expansions,
            use_native=use_native,
        )
        if not res:
            return None
        chosen_rules, best_dist = res
        best_path = [_rule_step(r) for r in chosen_rules]
        if self._is_oscillating_partial_step(
            start_sig,
            best_path[0],
            reaches_top_goal=bool(best_dist <= 1e-9 and override_goals is None),
        ):
            return None
        stream = compile_symbolic_plan_to_stream(best_path, goal_id=primary.goal_id)
        if execute_in_vm:
            execute_instruction_stream_sync(stream, workspace=workspace, services=services)
        self.active_plan_queue = deque(best_path[1:])
        return PlannedExecution(
            steps=best_path,
            goal_id=primary.goal_id,
            instruction_stream=stream,
            branch="multi_step_symbolic_plan",
            confidence=max(0.5, 1.0 - (best_dist / max(1.0, d0))),
        )

    def _plan_with_subgoal_stack(
        self,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        """Backward-chain unmet rule preconditions onto `subgoal_stack` and plan subgoals."""
        self._pop_satisfied_subgoals(observation.facts)
        if self.subgoal_stack:
            sub_exec = self._plan_multi_step_rules(
                observation,
                avail_set,
                override_goals=[self.subgoal_stack[-1]],
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if sub_exec is not None:
                return sub_exec
            if (
                len(self.episode_trajectory) >= 4
                and len({t[0] for t in self.episode_trajectory[-4:]}) <= 2
            ):
                self.subgoal_stack.pop()

        goals = list(observation.goals) or list(self.goals.values())
        if not goals or not self.rules:
            return None
        primary = goals[0]
        unmet_goal = {
            k: v for k, v in primary.target_facts.items() if observation.facts.get(k) != v
        }
        if not unmet_goal:
            return None

        start_sig = observation.resolved_signature()
        active_ids = {s.goal_id for s in self.subgoal_stack}
        for rule in sorted(self.rules.values(), key=lambda r: -r.confidence):
            if rule.action_id not in avail_set or rule.confidence < 0.45:
                continue
            if not any(rule.effects.get(k) == v for k, v in unmet_goal.items()):
                continue
            unmet_pre = {
                pk: pv
                for pk, pv in rule.preconditions.items()
                if not _is_wildcard_pattern(pv) and observation.facts.get(pk) != pv
            }
            if not unmet_pre:
                continue
            sg_id = f"subgoal_{rule.rule_id}"
            if sg_id not in active_ids and len(self.subgoal_stack) < 6:
                self.subgoal_stack.append(
                    GoalSpec(
                        goal_id=sg_id,
                        target_facts=unmet_pre,
                        description=f"Satisfy preconditions for {rule.action_id}",
                    )
                )
            sub_exec = self._plan_multi_step_rules(
                observation,
                avail_set,
                override_goals=[self.subgoal_stack[-1]],
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if sub_exec is not None:
                first_step = sub_exec.steps[0]
                if not self.is_prefix_failed(start_sig, first_step.action_id, first_step.params):
                    return sub_exec
            if sg_id not in active_ids:
                break
        return None

    @staticmethod
    def _facts_match_pattern(facts: Mapping[str, Any], pattern: Mapping[str, Any]) -> bool:
        for k, v in pattern.items():
            if _is_wildcard_pattern(v):
                if k not in facts or facts[k] is None:
                    return False
            elif facts.get(k) != v:
                return False
        return True

    def _is_memory_blocked(self, facts: Mapping[str, Any], action_id: str | int) -> bool:
        """Return True if a persisted or seeded HARD `ConstraintNode` blocks this action."""
        for node in self.memory_constraints.values():
            if str(getattr(node, "enforcement", "HARD")).upper() != "HARD":
                continue
            props = node.properties or {}
            if "action_id" not in props or props["action_id"] != action_id:
                continue
            pre = props.get("preconditions")
            if not isinstance(pre, Mapping) or self._facts_match_pattern(facts, pre):
                return True
        return False

    def _score_memory_prior(
        self,
        observation: SymbolicObservation,
        action_id: str | int,
        params: Mapping[str, Any] | None,
    ) -> float:
        """Score seeded/persisted `BeliefNode` and SOFT `ConstraintNode` priors domain-blindly."""
        score = 0.0
        facts = observation.facts
        aid_str = str(action_id).lower()
        for cn in self.memory_constraints.values():
            if str(getattr(cn, "enforcement", "HARD")).upper() == "HARD":
                continue
            props = cn.properties or {}
            if props.get("action_id") == action_id:
                pre = props.get("preconditions")
                if not isinstance(pre, Mapping) or self._facts_match_pattern(facts, pre):
                    score += float(props.get("bias", -0.5))

        for bn in self.memory_beliefs.values():
            conf = float(
                bn.epistemic_confidence
                if bn.epistemic_confidence is not None
                else bn.uncertainty.confidence
            )
            props = bn.properties or {}
            if "action_id" in props:
                if props["action_id"] != action_id:
                    continue
                if isinstance(prm_req := props.get("params"), Mapping) and (params or {}) != dict(
                    prm_req
                ):
                    continue
                pre = props.get("preconditions")
                if isinstance(pre, Mapping) and not self._facts_match_pattern(facts, pre):
                    continue
                if "bias" in props:
                    score += float(props["bias"]) * conf
                elif str(bn.belief_type).lower() in ("constraint", "warning", "negative"):
                    score -= 0.6 * conf
                else:
                    score += 0.35 * conf
            elif bn.claim and aid_str and aid_str in bn.claim.lower().split():
                if str(bn.belief_type).lower() in ("constraint", "warning", "negative"):
                    score -= 0.4 * conf
                elif str(bn.belief_type).lower() in ("strategic", "preference", "procedural"):
                    score += 0.25 * conf
        return score

    @staticmethod
    def _extract_binding_attr_sig(
        action_id: str | int,
        params: Mapping[str, Any] | None,
        metadata: Mapping[str, Any] | None,
    ) -> bytes | None:
        """Extract canonical structural attribute signature for a parameterized binding."""
        if not params or not isinstance(metadata, Mapping):
            return None
        b_attrs = metadata.get("binding_attributes")
        if not isinstance(b_attrs, Mapping):
            return None
        pkey = canonical_param_key(params)
        raw = b_attrs.get(f"{action_id}:{pkey}") or b_attrs.get(pkey)
        if isinstance(raw, Mapping) and raw:
            filtered = {k: v for k, v in raw.items() if k != "affordance_prior"}
            if filtered:
                return canonical_state_signature(filtered)
        return None

    def _score_candidate_exploration(
        self,
        observation: SymbolicObservation,
        action_id: str | int,
        params: Mapping[str, Any] | None,
        *,
        _precomp: Mapping[str, Any] | None = None,
        neuromod_explore: float = 1.0,
    ) -> float:
        """Compute EES Information Gain + memory prior + conflict-modulated progress + novelty."""
        if _precomp is not None:
            ee_selector = _precomp["ee_selector"]
            adj_feats = _precomp["adj_feats"]
            multi_actions = _precomp["multi_actions"]
            rules_by_aid_pkey = _precomp["rules_by_aid_pkey"]
            bkey_stats = _precomp["bkey_stats"]
            aid_stats = _precomp["aid_stats"]
        else:
            from hbllm.hcir.world.epistemic_experiment import EpistemicExperimentSelector

            ee_selector = EpistemicExperimentSelector
            adj_feats = None
            multi_actions = None
            rules_by_aid_pkey = None
            bkey_stats = None
            aid_stats = None

        pkey = canonical_param_key(params)
        p_dict = dict(params) if params else {}
        if rules_by_aid_pkey is not None:
            matching_rules = rules_by_aid_pkey.get((action_id, pkey), ())
        else:
            matching_rules = [
                r
                for r in self.rules.values()
                if r.action_id == action_id and r.param_pattern == p_dict and r.confidence >= 0.25
            ]
        ig_bits = 0.0
        if len(matching_rules) >= 2:
            priors = {r.rule_id: max(0.05, r.confidence) for r in matching_rules}
            outcomes_by_hyp: dict[str, dict[str, float]] = {}
            for r in matching_rules:
                if r.matches(observation.facts):
                    eff_sig = canonical_state_signature(r.effects).hex()[:8]
                    outcomes_by_hyp[r.rule_id] = {
                        eff_sig: r.confidence,
                        "no_change": 1.0 - r.confidence,
                    }
                else:
                    outcomes_by_hyp[r.rule_id] = {"no_change": 0.9, "unexpected": 0.1}
            ig_bits, _, _, _, _ = ee_selector.compute_expected_information_gain(
                priors, outcomes_by_hyp
            )

        if bkey_stats is not None:
            global_attempts, global_mutations = bkey_stats.get((action_id, pkey), (0, 0))
        else:
            matching_recs = [
                rec
                for (_, rec_aid, rec_pk), rec in self.experience_ledger.items()
                if rec_aid == action_id and rec_pk == pkey
            ]
            global_attempts = sum(rec.attempts for rec in matching_recs)
            global_mutations = sum(rec.mutation_count + rec.success_count for rec in matching_recs)
        aid_inert_penalty = 0.0
        aid_globally_inert = False
        if multi_actions is None:
            multi_actions = len(observation.resolved_action_ids()) > 1
        if pkey and multi_actions:
            if aid_stats is not None:
                aid_attempts, aid_mutations = aid_stats.get(action_id, (0, 0))
            else:
                aid_recs = [
                    rec
                    for (_, rec_aid, _), rec in self.experience_ledger.items()
                    if rec_aid == action_id
                ]
                aid_attempts = sum(rec.attempts for rec in aid_recs)
                aid_mutations = sum(rec.mutation_count + rec.success_count for rec in aid_recs)
            if aid_attempts >= 6 and aid_mutations == 0:
                aid_globally_inert = True
                aid_inert_penalty = 1.25
        if adj_feats is None:
            adj_feats = {
                int(v)
                for k, v in observation.facts.items()
                if k.startswith("nbr_") and isinstance(v, int) and v > 0
            }
        b_key = (action_id, pkey)
        unprobed_adj = any(
            b_key not in self._probed_feature_actions.get(fv, set()) for fv in adj_feats
        )
        is_uncalibrated = (
            not pkey
            and b_key not in self._motion_vectors
            and b_key not in self._metric_vectors
            and b_key not in self._non_motion_actions
            and b_key not in self._se2_model.effects
        )
        param_div_bonus = 0.0
        if pkey and global_attempts == 0 and isinstance(params, Mapping):
            num_here = {
                str(k): float(v)
                for k, v in params.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if num_here:
                inert_q = self._inert_param_vecs.get(action_id)
                if inert_q:
                    min_d = min(
                        sum((num_here[k] - float(r_prm[k])) ** 2 for k in num_here if k in r_prm)
                        ** 0.5
                        for r_prm in inert_q
                    )
                    param_div_bonus = 0.20 + min(0.25, 0.01 * min_d)
                else:
                    param_div_bonus = 0.20

        first_try_bonus = (
            1.5
            if is_uncalibrated
            else (
                param_div_bonus
                if param_div_bonus > 0.0
                else (0.35 if unprobed_adj else (0.02 if global_attempts == 0 else 0.0))
            )
        )
        inert_penalty = (
            0.10
            if (
                not is_uncalibrated
                and not unprobed_adj
                and global_attempts >= 1
                and global_mutations == 0
            )
            else 0.0
        )
        progress_weight = max(0.0, 1.0 - self.conflict_level)
        bias = 0.0 if is_uncalibrated else self._action_progress_bias.get((action_id, pkey), 0.0)
        mem_prior = self._score_memory_prior(observation, action_id, params)
        attr_sig = self._extract_binding_attr_sig(action_id, params, observation.metadata)
        lstats = (
            self._lifted_class_stats.get((action_id, attr_sig)) if attr_sig is not None else None
        )
        dstats = self._transform_planner.action_delta_stats.get((action_id, pkey))
        recency_penalty, lifted_bonus, suppress_first = score_param_exploration_adjustments(
            action_id=action_id,
            pkey=pkey,
            global_attempts=global_attempts,
            lstats=lstats,
            delta_stats=dstats,
            episode_trajectory=self.episode_trajectory,
        )
        if suppress_first:
            first_try_bonus = 0.0
        region_bonus = 0.0
        if pkey and isinstance(observation.metadata, Mapping):
            b_attrs = observation.metadata.get("binding_attributes")
            if isinstance(b_attrs, Mapping):
                raw_attr = b_attrs.get(f"{action_id}:{pkey}") or b_attrs.get(pkey)
                if isinstance(raw_attr, Mapping):
                    c_grp = (
                        str(raw_attr["control_group"])
                        if raw_attr.get("control_group") is not None
                        else None
                    )
                    raw_prior = float(raw_attr.get("affordance_prior", 0.0) or 0.0)
                    grp_bonus, trusted_prior, suppress_first = (
                        self._causal_affordance.score_control_group(action_id, c_grp, raw_prior)
                    )
                    if suppress_first:
                        first_try_bonus = 0.0
                    region_bonus += grp_bonus + 0.45 * trusted_prior
        if not pkey:
            ctx_bonus, waive_inert = self._causal_affordance.context_precondition_adjustment(
                action_id, observation.facts, global_attempts, global_mutations
            )
            if waive_inert:
                inert_penalty = 0.0
            region_bonus += ctx_bonus + self._causal_affordance.replenish_bonus(
                action_id, observation.facts
            )
        return (
            0.65 * progress_weight * bias
            + 0.35 * float(neuromod_explore) * ig_bits
            + mem_prior
            + (0.0 if aid_globally_inert else first_try_bonus)
            + lifted_bonus
            + region_bonus
            - inert_penalty
            - aid_inert_penalty
            - recency_penalty
        )

    def _is_fatal_step(
        self,
        observation: SymbolicObservation,
        action_id: str | int,
        params: Mapping[str, Any] | None,
    ) -> bool:
        has_dynamic_fatal = self._entity_tracker.has_moving_or_occluded_fatal(
            self._fatal_features, self._fatal_shapes
        )
        if (
            not self._fatal_features
            and not self._fatal_positions
            and not self._fatal_shapes
            and not has_dynamic_fatal
        ):
            return False
        pg = (
            observation.metadata.get("perceptual_graph")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        if not isinstance(pg, Mapping):
            return False
        ego = pg.get("ego")
        vec = self._motion_vectors.get((action_id, canonical_param_key(params)))
        if not ego or vec is None:
            return False
        cur = (int(ego[0]), int(ego[1]))
        nxt = (cur[0] + vec[0], cur[1] + vec[1])
        if nxt in self._fatal_positions:
            return True
        if has_dynamic_fatal:
            shape_hw = pg.get("shape") or (32, 32)
            barriers = {tuple(pt) for pt in (pg.get("barriers") or ())}
            if not self._entity_tracker.is_grid_step_safe(
                (int(shape_hw[0]), int(shape_hw[1])),
                cur,
                nxt,
                blocked_cells=barriers,
                fatal_features=self._fatal_features,
                fatal_shapes=self._fatal_shapes,
            ):
                return True
        for ent in pg.get("entities") or ():
            ef = int(ent.get("feat", -1))
            sz = int(ent.get("size", 1))
            raw_shp = ent.get("shape")
            shp_hit = (
                sz >= 2
                and isinstance(raw_shp, (list, tuple))
                and len(raw_shp) == 2
                and (int(raw_shp[0]), int(raw_shp[1])) in self._fatal_shapes
            )
            if not (ef in self._fatal_features or shp_hit):
                continue
            ent_cells = {
                tuple(pt) for pt in (ent.get("cells") or (ent.get("pos", ()),)) if len(pt) == 2
            }
            if nxt in ent_cells:
                return True
        return False

    def _plan_frontier_discovery(
        self,
        observation: SymbolicObservation,
        candidates: Sequence[tuple[str | int, dict[str, Any] | None]],
        *,
        neuromod_explore: float = 1.0,
    ) -> PlannedExecution | None:
        from hbllm.hcir.world.epistemic_experiment import EpistemicExperimentSelector

        start_sig = observation.resolved_signature()
        # First prefer untried safe candidate ranked by EES Information Gain + novelty + progress
        edges0 = self.transition_graph.get(start_sig, {})
        rules_by_aid_pkey: dict[tuple[Any, str], list[Any]] = {}
        for r in self.rules.values():
            if r.confidence >= 0.25:
                rpk = canonical_param_key(r.param_pattern) if r.param_pattern else ""
                rules_by_aid_pkey.setdefault((r.action_id, rpk), []).append(r)
        bkey_stats: dict[tuple[Any, str], list[int]] = {}
        aid_stats: dict[Any, list[int]] = {}
        for (_, rec_aid, rec_pk), rec in self.experience_ledger.items():
            mut = rec.mutation_count + rec.success_count
            bk = bkey_stats.get((rec_aid, rec_pk))
            if bk is None:
                bkey_stats[(rec_aid, rec_pk)] = [rec.attempts, mut]
            else:
                bk[0] += rec.attempts
                bk[1] += mut
            ak = aid_stats.get(rec_aid)
            if ak is None:
                aid_stats[rec_aid] = [rec.attempts, mut]
            else:
                ak[0] += rec.attempts
                ak[1] += mut
        precomp = {
            "ee_selector": EpistemicExperimentSelector,
            "adj_feats": {
                int(v)
                for k, v in observation.facts.items()
                if k.startswith("nbr_") and isinstance(v, int) and v > 0
            },
            "multi_actions": len(observation.resolved_action_ids()) > 1,
            "rules_by_aid_pkey": rules_by_aid_pkey,
            "bkey_stats": bkey_stats,
            "aid_stats": aid_stats,
        }
        untried = [
            (
                self._score_candidate_exploration(
                    observation, aid, prm, _precomp=precomp, neuromod_explore=neuromod_explore
                ),
                idx,
                aid,
                prm,
            )
            for idx, (aid, prm) in enumerate(candidates)
            if (aid, canonical_param_key(prm)) not in edges0
            and not self.is_prefix_failed(start_sig, aid, prm)
            and not self._is_memory_blocked(observation.facts, aid)
            and not self._is_fatal_step(observation, aid, prm)
        ]
        stalled_param_aid: str | int | None = None
        fallback_untried: PlannedExecution | None = None
        if untried:
            md, lc, ca = observation.metadata, self._lifted_class_stats, self._causal_affordance
            active_untried = [
                u
                for u in untried
                if not is_proven_inert_candidate(
                    u[2],
                    md,
                    self._extract_binding_attr_sig(u[2], u[3], md),
                    lc,
                    ca,
                    canonical_param_key(u[3]),
                )
            ]
            untried = active_untried or untried
            untried.sort(key=lambda item: (-round(item[0], 6), item[1]))
            best_score, _, best_aid, best_prm = untried[0]
            best_bkey = (best_aid, canonical_param_key(best_prm))
            is_best_uncalibrated = (
                best_prm is None
                and best_bkey not in self._motion_vectors
                and best_bkey not in self._metric_vectors
                and best_bkey not in self._non_motion_actions
                and best_bkey not in self._se2_model.effects
            )
            pg = (
                observation.metadata.get("perceptual_graph")
                if isinstance(observation.metadata, Mapping)
                else None
            )
            distinct_motion_vecs = {v for (_, pk), v in self._motion_vectors.items() if pk == ""}
            if (
                is_best_uncalibrated
                and 1 <= len(distinct_motion_vecs) < 4
                and isinstance(pg, Mapping)
                and pg.get("ego")
                and pg.get("shape")
            ):
                mr, mc = int(pg["ego"][0]), int(pg["ego"][1])
                H, W = int(pg["shape"][0]), int(pg["shape"][1])
                barriers = {tuple(pt) for pt in (pg.get("barriers") or ())}
                caution_cells: set[tuple[int, int]] = set(self._fatal_positions)
                all_entity_cells: set[tuple[int, int]] = set()
                for ent in pg.get("entities") or ():
                    fp = extract_entity_footprint(ent)
                    all_entity_cells.update(fp)
                    if int(ent.get("feat", -1)) not in self._terminal_success_features:
                        caution_cells.update(fp)
                adj_caution_here = sum(
                    1
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    if (mr + dr, mc + dc) in caution_cells
                )
                if adj_caution_here > 0:
                    unparam_avail = {aid for aid, prm in candidates if prm is None}
                    safe_moves: list[tuple[int, int, int, str, str | int]] = []
                    for (m_aid, m_pk), (dr, dc) in self._motion_vectors.items():
                        if m_pk != "" or m_aid not in unparam_avail:
                            continue
                        if (
                            self.is_prefix_failed(start_sig, m_aid, None)
                            or self._is_memory_blocked(observation.facts, m_aid)
                            or self._is_fatal_step(observation, m_aid, None)
                        ):
                            continue
                        nr, nc = mr + int(dr), mc + int(dc)
                        if not (0 <= nr < H and 0 <= nc < W):
                            continue
                        if (
                            (nr, nc) in barriers
                            or (nr, nc) in all_entity_cells
                            or (nr, nc) in self._fatal_positions
                        ):
                            continue
                        edge_m = edges0.get((m_aid, ""))
                        visits = (
                            self._state_visit_counts.get(edge_m.next_sig, 0)
                            if edge_m is not None
                            else 0
                        )
                        if visits >= 3:
                            continue
                        ortho_slip_risk = sum(
                            1
                            for sdr, sdc in ((int(dc), int(dr)), (-int(dc), -int(dr)))
                            if (mr + sdr, mc + sdc) in caution_cells
                        )
                        adj_caution_next = sum(
                            1
                            for d2r, d2c in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            if (nr + d2r, nc + d2c) in caution_cells
                        )
                        if adj_caution_next < adj_caution_here:
                            safe_moves.append(
                                (ortho_slip_risk, adj_caution_next, visits, str(m_aid), m_aid)
                            )
                    chosen_safe_aid: str | int | None = None
                    if safe_moves:
                        safe_moves.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
                        chosen_safe_aid = safe_moves[0][4]
                    else:
                        bfs_cands: list[tuple[int, int, int, int, str, str | int]] = []
                        q_esc: deque[tuple[int, int, int, str | int | None, int, int]] = deque(
                            [(mr, mc, 0, None, 0, 0)]
                        )
                        seen_esc: set[tuple[int, int]] = {(mr, mc)}
                        popped_esc = 0
                        min_goal_depth: int | None = None
                        while q_esc and popped_esc < 48:
                            cr, cc, depth, first_aid, first_ortho, first_vis = q_esc.popleft()
                            popped_esc += 1
                            if min_goal_depth is not None and depth > min_goal_depth:
                                break
                            if depth > 0 and first_aid is not None:
                                adj_here = sum(
                                    1
                                    for d2r, d2c in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                    if (cr + d2r, cc + d2c) in caution_cells
                                )
                                if adj_here < adj_caution_here:
                                    min_goal_depth = depth
                                    bfs_cands.append(
                                        (
                                            first_ortho,
                                            adj_here,
                                            first_vis,
                                            depth,
                                            str(first_aid),
                                            first_aid,
                                        )
                                    )
                                    continue
                            if depth >= 6:
                                continue
                            for (m_aid, m_pk), (dr, dc) in self._motion_vectors.items():
                                if m_pk != "" or m_aid not in unparam_avail:
                                    continue
                                nr, nc = cr + int(dr), cc + int(dc)
                                if not (0 <= nr < H and 0 <= nc < W) or (nr, nc) in seen_esc:
                                    continue
                                if (
                                    (nr, nc) in barriers
                                    or (nr, nc) in all_entity_cells
                                    or (nr, nc) in self._fatal_positions
                                ):
                                    continue
                                f_aid, f_ortho, f_vis = first_aid, first_ortho, first_vis
                                if depth == 0:
                                    if (
                                        self.is_prefix_failed(start_sig, m_aid, None)
                                        or self._is_memory_blocked(observation.facts, m_aid)
                                        or self._is_fatal_step(observation, m_aid, None)
                                    ):
                                        continue
                                    edge_m = edges0.get((m_aid, ""))
                                    vis0 = (
                                        self._state_visit_counts.get(edge_m.next_sig, 0)
                                        if edge_m is not None
                                        else 0
                                    )
                                    if vis0 >= 2:
                                        continue
                                    f_aid = m_aid
                                    f_ortho = sum(
                                        1
                                        for sdr, sdc in ((int(dc), int(dr)), (-int(dc), -int(dr)))
                                        if (mr + sdr, mc + sdc) in caution_cells
                                    )
                                    f_vis = vis0
                                seen_esc.add((nr, nc))
                                q_esc.append((nr, nc, depth + 1, f_aid, f_ortho, f_vis))
                        if bfs_cands:
                            bfs_cands.sort(
                                key=lambda item: (item[0], item[1], item[2], item[3], item[4])
                            )
                            chosen_safe_aid = bfs_cands[0][5]
                    if chosen_safe_aid is not None:
                        safe_step = PlannedStep(
                            action_id=chosen_safe_aid,
                            params=None,
                            rule_id="safe_calibration_step",
                        )
                        safe_stream = compile_symbolic_plan_to_stream(
                            [safe_step], goal_id="epistemic_discovery"
                        )
                        return PlannedExecution(
                            steps=[safe_step],
                            goal_id="epistemic_discovery",
                            instruction_stream=safe_stream,
                            branch="safe_calibration_move",
                            confidence=0.7,
                        )
            multi_action = len(observation.resolved_action_ids()) > 1
            recent_noop_param = bool(
                multi_action
                and best_prm is not None
                and len(self.episode_trajectory) >= 4
                and all(
                    t[1] == best_aid and t[2] != "" and t[4] == 0
                    for t in self.episode_trajectory[-4:]
                )
            )
            step = PlannedStep(action_id=best_aid, params=best_prm, rule_id="explore_untried")
            stream = compile_symbolic_plan_to_stream([step], goal_id="epistemic_discovery")
            cand_exec = PlannedExecution(
                steps=[step],
                goal_id="epistemic_discovery",
                instruction_stream=stream,
                branch="epistemic_untried",
                confidence=0.6,
            )
            if multi_action and best_prm is not None and (recent_noop_param or best_score < -0.5):
                stalled_param_aid = best_aid
                fallback_untried = cand_exec
            else:
                return cand_exec

        if not self.transition_graph:
            return fallback_untried
        hops = plan_frontier_bfs(
            start_sig=start_sig,
            transition_graph=self.transition_graph,
            candidates=candidates,
            stalled_param_aid=stalled_param_aid,
            conflict_level=self.conflict_level,
            state_visit_counts=self._state_visit_counts,
            action_progress_bias=self._action_progress_bias,
            failed_prefixes=self.failed_prefixes,
            prefix_failed_fn=self.is_prefix_failed,
            param_registry=self._param_registry,
            param_key_fn=canonical_param_key,
        )
        if hops:
            steps = [PlannedStep(action_id=aid, params=prm, rule_id=rid) for aid, prm, rid in hops]
            stream = compile_symbolic_plan_to_stream(steps, goal_id="frontier_discovery")
            return PlannedExecution(
                steps=steps,
                goal_id="frontier_discovery",
                instruction_stream=stream,
                branch="frontier_discovery",
                confidence=0.55,
            )
        return fallback_untried

    def _build_stream_execution(
        self,
        steps: list[PlannedStep],
        *,
        goal_id: str,
        branch: str,
        confidence: float,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution:
        stream = compile_symbolic_plan_to_stream(steps, goal_id=goal_id)
        if execute_in_vm:
            execute_instruction_stream_sync(stream, workspace=workspace, services=services)
        self.active_plan_queue = deque(steps[1:])
        return PlannedExecution(
            steps=steps,
            goal_id=goal_id,
            instruction_stream=stream,
            branch=branch,
            confidence=confidence,
        )

    def plan(
        self,
        observation: SymbolicObservation,
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        """Select the next multi-step `PlannedExecution` toward goals or unexplored knowledge."""
        state_sig = observation.resolved_signature()
        avail_ids = observation.resolved_action_ids()
        if not avail_ids and self.action_schemas:
            avail_ids = list(self.action_schemas.keys())
        avail_set = set(avail_ids)
        if not avail_set:
            return None

        if (
            isinstance(observation.metadata, Mapping)
            and observation.metadata.get("turn_based_grid")
            and "turn_grid" in observation.metadata
        ):
            import numpy as _np

            t_grid = _np.asarray(observation.metadata["turn_grid"], dtype=_np.int16)
            self._turn_kinematics.calibrate_orientation(t_grid)
            self._turn_history_hashes.add(bytes(int(x) + 8 for x in t_grid.ravel().tolist()))
            blocked = self._turn_blocked_moves.get(state_sig, set())
            max_depth = int(observation.metadata.get("search_depth", 5))
            budget_ms = float(observation.metadata.get("search_budget_ms", 80.0))
            sel = self._adversarial_search.select_move(
                t_grid,
                blocked_moves=blocked,
                history_hashes=self._turn_history_hashes,
                max_depth=max_depth,
                time_budget_ms=budget_ms,
            )
            if sel is not None:
                (fr, fc, tr, tc), _score, br = sel
                step_p = PlannedStep(
                    action_id=avail_ids[0],
                    params={"fr": fr, "fc": fc, "tr": tr, "tc": tc},
                    rule_id=br,
                )
                return self._finalize_execution(
                    self._build_stream_execution(
                        [step_p],
                        goal_id="adversarial_turn",
                        branch=br,
                        confidence=0.85,
                        workspace=workspace,
                        services=services,
                        execute_in_vm=execute_in_vm,
                    )
                )

        bounds_map = self._continuous_ctrl.extract_actuator_bounds(observation)
        if bounds_map:
            self._actuator_bounds.update(bounds_map)
        pg_here = (
            observation.metadata.get("perceptual_graph")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        if isinstance(observation.metadata, Mapping) and observation.metadata.get(
            "sensor_recalibrated"
        ):
            self._entity_tracker.reset_episode()
        if isinstance(pg_here, Mapping) and self._entity_tracker._step == 0:
            ego_h = pg_here.get("ego")
            ego_f = (float(ego_h[0]), float(ego_h[1])) if ego_h else None
            self._entity_tracker.observe(
                pg_here,
                ego_pos=ego_f,
                fatal_features=self._fatal_features,
                fatal_shapes=self._fatal_shapes,
                goal_features=self._terminal_success_features,
                goal_shapes=self._terminal_success_shapes,
            )

        # -1. Unified 4-layer Hierarchical Coordinator (STN+MILP -> Belief/Frontier -> TAMP+RRT* -> MPC)
        hier_exec = self._plan_hierarchical_step(
            observation,
            pg_here,
            avail_ids,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if hier_exec is not None:
            return self._finalize_execution(hier_exec)

        # 0. Prioritize continuous actuator MPC over discrete skill/rule macros when active
        if self._actuator_bounds:
            cont_fast = self._plan_continuous_or_se2(
                observation,
                pg_here,
                avail_set,
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if cont_fast is not None:
                return self._finalize_execution(cont_fast)

        # 0b. Continue remaining validated steps of an active multi-step skill/plan
        if self.active_plan_queue:
            nxt = self.active_plan_queue[0]
            if (
                nxt.action_id in avail_set
                and (nxt.action_id not in self._actuator_bounds or bool(nxt.params))
                and not self.is_prefix_failed(state_sig, nxt.action_id, nxt.params)
                and not self._is_fatal_step(observation, nxt.action_id, nxt.params)
            ):
                queued_steps = list(self.active_plan_queue)
                self.active_plan_queue.popleft()
                stream = compile_symbolic_plan_to_stream(queued_steps, goal_id="active_plan")
                return self._finalize_execution(
                    PlannedExecution(
                        steps=queued_steps,
                        goal_id="active_plan",
                        instruction_stream=stream,
                        branch="active_skill_queue",
                        source_skill_id=self.active_skill_id,
                        confidence=0.9,
                    )
                )
            self.active_plan_queue.clear()

        # Track 3 & 4: Closed-loop neuromodulation + System-1 spiking reflex arc
        neuromod = services.neuromodulation if services is not None else None
        caution_factor = float(neuromod.get_threshold_factor()) if neuromod is not None else 1.0
        explore_factor = float(neuromod.get_attention_factor()) if neuromod is not None else 1.0
        goal_sig = (
            "|".join(sorted(g.goal_id for g in observation.goals)) if observation.goals else ""
        )
        reflex = self.reflex_arc.evaluate(
            state_sig,
            avail_ids,
            goal_sig=goal_sig,
            neuromodulation=neuromod,
        )
        if (
            reflex.habit_action is not None
            and reflex.habit_action in avail_set
            and not self.is_dead_end(state_sig, reflex.habit_action, reflex.habit_params)
            and not self.is_prefix_failed(state_sig, reflex.habit_action, reflex.habit_params)
            and not self._is_fatal_step(observation, reflex.habit_action, reflex.habit_params)
        ):
            step = PlannedStep(
                action_id=reflex.habit_action,
                params=reflex.habit_params,
                rule_id="snn_system1_reflex",
            )
            stream = compile_symbolic_plan_to_stream([step], goal_id=goal_sig or "reflex")
            return self._finalize_execution(
                PlannedExecution(
                    steps=[step],
                    goal_id=goal_sig or "reflex",
                    instruction_stream=stream,
                    branch="snn_system1_reflex",
                    confidence=reflex.habit_confidence,
                )
            )

        # 1. Rank & execute consolidated SkillNodes via Layer-0 ISA v2 VM
        skill_exec = self._plan_from_skills(
            observation,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if skill_exec is not None:
            return self._finalize_execution(skill_exec)

        def _hops_exec(
            hops: Sequence[tuple[str | int, dict[str, Any] | None, str]]
            | Sequence[tuple[str | int, None, str]]
            | None,
            goal_id: str,
            branch: str,
            conf: float,
            *,
            queue_tail: bool = True,
        ) -> PlannedExecution | None:
            if not hops:
                return None
            steps = [
                PlannedStep(action_id=aid, params=dict(prm) if prm else None, rule_id=rid)
                for aid, prm, rid in hops
            ]
            if queue_tail and len(steps) > 1:
                self.active_plan_queue = deque(steps[1:])
            return PlannedExecution(
                steps=steps,
                goal_id=goal_id,
                instruction_stream=compile_symbolic_plan_to_stream(steps, goal_id=goal_id),
                branch=branch,
                confidence=conf,
            )

        def _blk(sg: bytes, aid: str | int, prm: dict[str, Any] | None) -> bool:
            return (
                self.is_prefix_failed(sg, aid, prm)
                or self._is_memory_blocked(observation.facts, aid)
                or self._is_fatal_step(observation, aid, prm)
            )

        def _osc(sg: bytes, aid: str | int, prm: dict[str, Any] | None) -> bool:
            return self._is_oscillating_partial_step(
                sg, PlannedStep(action_id=aid, params=prm), reaches_top_goal=False
            )

        def _run_causal_precond() -> PlannedExecution | None:
            aid = self._causal_affordance.get_precondition_ready_action(
                non_motion_avail, observation.facts, self.transition_graph.get(state_sig, {})
            )
            last_aid = self.episode_trajectory[-1][1] if self.episode_trajectory else None
            if (
                aid is not None
                and aid != last_aid
                and not _blk(state_sig, aid, None)
                and not _osc(state_sig, aid, None)
            ):
                return _hops_exec(
                    [(aid, None, "precondition_ready")],
                    "precondition_chain",
                    "precondition_chained_action",
                    0.82,
                    queue_tail=False,
                )
            return None

        def _run_non_ego_dynamics() -> PlannedExecution | None:
            if not (isinstance(pg_here, Mapping) and pg_here.get("ego") is None):
                return None
            target_feats = (
                self._terminal_success_features
                | self._causal_affordance.get_dependency_target_features(observation.facts)
            )
            goal_positions = extract_goal_target_positions(pg_here, target_feats)
            if not goal_positions and any(
                aid not in self._global_dynamics.attempted_actions
                and not _blk(state_sig, aid, None)
                for aid in avail_ids
            ):
                return None
            hops = self._global_dynamics.plan_non_ego_action(
                pg=pg_here,
                avail_ids=avail_ids,
                is_blocked_fn=lambda aid: _blk(state_sig, aid, None),
                goal_target_positions=goal_positions,
                recent_actions=[t[1] for t in self.episode_trajectory[-4:]],
            )
            return _hops_exec(hops, "global_set_dynamics", "global_set_dynamics", 0.76)

        def _run_cf_var_align() -> PlannedExecution | None:
            if not (isinstance(s_vars, Mapping) and isinstance(t_vars, Mapping)):
                return None
            hops = self._transform_planner.plan_counterfactual_var_descent(
                curr_vars=s_vars,
                target_vars=t_vars,
                available_candidates=_get_candidates(),
                param_key_fn=canonical_param_key,
                start_sig=state_sig,
                is_blocked_fn=_blk,
                is_oscillating_fn=_osc,
                binding_attributes=b_attrs_cf if isinstance(b_attrs_cf, Mapping) else None,
            )
            gid = observation.goals[0].goal_id if observation.goals else "counterfactual_alignment"
            return _hops_exec(hops, gid, "abstract_counterfactual_model", 0.82)

        def _run_goal_descent() -> PlannedExecution | None:
            if not (eff_goals and eff_gdist is not None):
                return None
            hops = self._transform_planner.plan_goal_descent(
                start_sig=state_sig,
                curr_gdist=float(eff_gdist),
                transition_graph=self.transition_graph,
                state_visit_counts=self._state_visit_counts,
                param_registry=self._param_registry,
                is_blocked_fn=_blk,
                is_oscillating_fn=_osc,
            )
            return _hops_exec(hops, eff_goals[0].goal_id, hops[0][2], 0.78) if hops else None

        def _run_safe_fallback() -> PlannedExecution | None:
            safe_hop = rank_safe_fallback(
                state_sig=state_sig,
                candidates=_get_candidates(),
                edges_here=self.transition_graph.get(state_sig, {}),
                prev_traj_sig=self.episode_trajectory[-1][0] if self.episode_trajectory else None,
                conflict_level=min(1.0, self.conflict_level * caution_factor),
                state_visit_counts=self._state_visit_counts,
                action_progress_bias=self._action_progress_bias,
                memory_prior_fn=lambda aid, prm: self._score_memory_prior(observation, aid, prm),
                unsafe_fn=lambda sg, aid, prm: (
                    aid in reflex.vetoed_actions
                    or self.is_dead_end(sg, aid, prm)
                    or _blk(sg, aid, prm)
                ),
                param_key_fn=canonical_param_key,
            )
            return (
                _hops_exec([safe_hop], "fallback", "safe_fallback", 0.35, queue_tail=False)
                if safe_hop is not None
                else None
            )

        eff_goals = observation.goals
        eff_gdist = observation.goal_distance
        if not eff_goals:
            ind_goal, ind_dist = self._causal_affordance.synthesize_induced_goal(
                observation.facts, curr_metadata=observation.metadata
            )
            if ind_goal is not None and ind_dist is not None:
                eff_goals = (ind_goal,)
                eff_gdist = ind_dist
        s_vars = observation.facts.get("state_vars")
        meta = observation.metadata if isinstance(observation.metadata, Mapping) else {}
        t_vars = meta.get("target_state_vars")
        b_attrs_cf = meta.get("binding_attributes")
        non_motion_avail = {
            a
            for a in avail_set
            if (a, "") not in self._motion_vectors and (a, "") not in self._metric_vectors
        }
        cands_cache: list[tuple[str | int, dict[str, Any] | None]] | None = None

        def _get_candidates() -> list[tuple[str | int, dict[str, Any] | None]]:
            nonlocal cands_cache
            if cands_cache is None:
                cands_cache = build_exploration_candidates(
                    observation.candidate_bindings, avail_ids, avail_set
                )
            return cands_cache

        predicates = extract_planning_predicates(
            has_perceptual_graph=isinstance(pg_here, Mapping),
            has_ego=isinstance(pg_here, Mapping) and pg_here.get("ego") is not None,
            has_explicit_goals=bool(observation.goals),
            has_induced_goal=bool(eff_goals and not observation.goals),
            has_goal_distance=eff_gdist is not None,
            has_state_vars=isinstance(s_vars, Mapping),
            has_target_vars=isinstance(t_vars, Mapping),
            has_rules=bool(self.rules or self.goals),
            has_consolidated_skills=bool(self.consolidated_skills),
            has_actuator_bounds=bool(self._actuator_bounds),
            has_causal_precondition=bool(non_motion_avail),
            has_non_ego_active=isinstance(pg_here, Mapping) and pg_here.get("ego") is None,
            has_low_resource=self._causal_affordance.should_seek_replenish(observation.facts)[0],
            has_state_transform_dependency=bool(
                self._causal_affordance.get_dependency_target_features(observation.facts)
            ),
            has_separated_target=bool(self._separated_features),
        )

        def _vm(fn: Any, *args: Any) -> PlannedExecution | None:
            res: PlannedExecution | None = fn(
                *args, workspace=workspace, services=services, execute_in_vm=execute_in_vm
            )
            return res

        def _mcts() -> PlannedExecution | None:
            return _vm(self._plan_belief_mcts_step, observation, state_sig, avail_ids, avail_set)

        handlers: dict[str, Callable[[], PlannedExecution | None]] = {
            "belief_mcts_goal": _mcts,
            "symbolic_rule_search": lambda: _vm(
                self._plan_multi_step_rules, observation, avail_set
            ),
            "subgoal_backchain": lambda: _vm(self._plan_with_subgoal_stack, observation, avail_set),
            "continuous_control": lambda: _vm(
                self._plan_continuous_or_se2, observation, pg_here, avail_set
            ),
            "perceptual_topology": lambda: _vm(
                self._plan_perceptual_topology, observation, avail_set
            ),
            "causal_precondition_act": _run_causal_precond,
            "non_ego_global_dynamics": _run_non_ego_dynamics,
            "counterfactual_var_align": _run_cf_var_align,
            "goal_descent_search": _run_goal_descent,
            "belief_mcts_explore": lambda: None if observation.goals else _mcts(),
            "frontier_discovery": lambda: self._plan_frontier_discovery(
                observation, _get_candidates(), neuromod_explore=explore_factor
            ),
            "safe_fallback_step": _run_safe_fallback,
        }
        comp_exec, _, comp_sid = self._plan_composer.select_and_execute(predicates, handlers)
        if comp_exec is not None:
            if comp_sid is not None and comp_exec.source_skill_id is None:
                comp_exec.source_skill_id = comp_sid
            return self._finalize_execution(comp_exec)

        candidates = _get_candidates()
        first_aid, first_prm = candidates[0]
        step = PlannedStep(action_id=first_aid, params=first_prm, rule_id="exhausted_fallback")
        stream = compile_symbolic_plan_to_stream([step], goal_id="fallback")
        return self._finalize_execution(
            PlannedExecution(
                steps=[step],
                goal_id="fallback",
                instruction_stream=stream,
                branch="exhausted_fallback",
                confidence=0.1,
            )
        )

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Reset transient episode buffers while keeping learned rules/skills/failures."""
        self.episode_trajectory.clear()
        self.active_skill_id = None
        self.active_plan_queue.clear()
        self.subgoal_stack.clear()
        self._best_goal_dist = float("inf")
        self._prev_goal_dist = float("inf")
        self._action_progress_bias.clear()
        self._state_visit_counts.clear()
        self._steps_without_progress = 0
        self.conflict_level = 0.0
        self.reflex_arc.reset(retain_knowledge=retain_knowledge)
        self._pending_expected_effects.clear()
        self._fatal_positions.clear()
        self._probed_entity_actions.clear()
        self._entity_probe_done.clear()
        self._step_blocked_targets.clear()
        self._dir_blocked_targets.clear()
        self._coupled_unsolvable.clear()
        self._separated_features.clear()
        self._newly_unlocked_features.clear()
        self._last_sep_count = None
        self._last_non_ego_sig = None
        self._metric_step_blocked.clear()
        self._entity_tracker.reset_episode()
        self._general_mpc.reset_episode(retain_knowledge=retain_knowledge)
        self._ilqr_planner.reset_episode(retain_knowledge=retain_knowledge)
        self._hierarchical.reset_episode(retain_knowledge=retain_knowledge)
        self._turn_blocked_moves.clear()
        self._turn_history_hashes.clear()
        self._turn_kinematics.reset_episode_counters()
        self._current_episode_fatal_features.clear()
        self._recent_causal_trigger = None
        self._causal_step_counter = 0
        self._recalibration_probes = 0
        self._affordance_map.reset_episode()
        self._transform_planner.reset_episode(
            retain_knowledge=retain_knowledge, is_same_context=is_same_context
        )
        self._causal_affordance.reset_episode(
            retain_knowledge=retain_knowledge, is_same_context=is_same_context
        )
        self._global_dynamics.reset_episode(
            retain_knowledge=retain_knowledge, is_same_context=is_same_context
        )
        self._plan_composer.reset_episode(
            retain_knowledge=retain_knowledge, is_same_context=is_same_context
        )
        if retain_knowledge and not is_same_context:
            self.transition_graph.clear()
            self.experience_ledger.clear()
            self.failed_prefixes.clear()
            self._belief_tree.clear()
            self.transition_kb.begin_context_epoch()
            self._cross_seed_soft_fatal = True
        if not retain_knowledge:
            self._belief_tree.clear()
            self._turn_kinematics = TurnBasedKinematicModel()
            self._adversarial_search = AdversarialSearchPlanner(self._turn_kinematics)
        if not retain_knowledge:
            self.transition_kb.clear()
            self._affordance_map.clear()
            self.rules.clear()
            self.consolidated_skills.clear()
            self.memory_beliefs.clear()
            self.memory_constraints.clear()
            self.experience_ledger.clear()
            self.transition_graph.clear()
            self.failed_prefixes.clear()
            self.replan_count = 0
            self._motion_vectors.clear()
            self._motion_histograms.clear()
            self._cross_seed_soft_fatal = False
            self._nondeterministic_transitions = 0
            self._metric_vectors.clear()
            self._non_motion_actions.clear()
            self._zero_motion_trials.clear()
            self._coupled_features.clear()
            self._fatal_features.clear()
            self._terminal_success_features.clear()
            self._fatal_shapes.clear()
            self._terminal_success_shapes.clear()
            self._probed_feature_actions.clear()
            self._se2_model.clear()
            self._continuous_ctrl.clear()
            self._actuator_bounds.clear()
            self._inert_param_vecs.clear()
            self._lifted_class_stats.clear()

"""Plan-step execution and dynamic action-intent resolution mixin for CognitiveBlackbox."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from hbllm.drivers.base import DriverAction
from hbllm.drivers.blackbox_state import AgentState
from hbllm.drivers.spatial_planner import EntityGraph, SequencePlanStep
from hbllm.hcir.spatial_entities import EntityRole, SpatialActionIntent
from hbllm.hcir.subgoal_decomposer import HierarchicalGoalDecomposer

if TYPE_CHECKING:
    from hbllm.drivers.cognitive_blackbox import CognitiveBlackbox


class BlackboxActionMixin:
    """Resolves high-level plan steps into concrete driver actions."""

    def _plan_step_to_action(
        self: CognitiveBlackbox,
        step: SequencePlanStep,
        eg: EntityGraph,
        state: AgentState,
        available_actions: list[DriverAction],
        source_id: str = "default",
    ) -> DriverAction:
        """Convert a high-level plan step into a concrete driver action."""
        if not eg.avatar:
            return self._decide_exploratory_action(
                available_actions, state, eg, source_id=source_id
            )

        # Invariant check: If step is DROP but agent is NOT holding anything, discard DROP step
        is_drop = step.action_type in (SpatialActionIntent.DROP, "DROP")
        if is_drop and not getattr(state.carrying, "holding", False):
            if state.current_plan:
                state.current_plan.pop(0)
                if state.current_plan:
                    return self._plan_step_to_action(
                        state.current_plan[0], eg, state, available_actions, source_id=source_id
                    )
            state.current_plan = self.spatial_planner.plan_sequence(eg=eg, workspace=self.workspace)
            if state.current_plan:
                return self._plan_step_to_action(
                    state.current_plan[0], eg, state, available_actions, source_id=source_id
                )

        # Target item existence check for PICKUP steps
        if step.action_type in (SpatialActionIntent.PICKUP, "PICKUP"):
            tgt_ent = eg.entities.get(step.target_entity_id)
            if tgt_ent is None or tgt_ent.is_delivered:
                has_item_near = any(
                    e.role == EntityRole.MANIPULABLE
                    and not e.is_delivered
                    and math.hypot(
                        e.grid_pos[0] - step.target_pos[0], e.grid_pos[1] - step.target_pos[1]
                    )
                    <= max(4.0, float(eg.step_size) * 1.5)
                    for e in eg.entities.values()
                )
                if not has_item_near:
                    # Target item is gone; skip this pickup and its associated drop step
                    if state.current_plan:
                        state.current_plan.pop(0)
                        if state.current_plan and state.current_plan[0].action_type in (
                            SpatialActionIntent.DROP,
                            "DROP",
                        ):
                            state.current_plan.pop(0)
                        if state.current_plan:
                            return self._plan_step_to_action(
                                state.current_plan[0],
                                eg,
                                state,
                                available_actions,
                                source_id=source_id,
                            )
                    state.current_plan = self.spatial_planner.plan_sequence(
                        eg=eg, workspace=self.workspace
                    )
                    if state.current_plan:
                        return self._plan_step_to_action(
                            state.current_plan[0], eg, state, available_actions, source_id=source_id
                        )

        avatar_pos = eg.avatar.grid_pos
        target_pos = step.target_pos
        state.explored_entity_positions.add(avatar_pos)

        # Compute delta to target
        dr = target_pos[0] - avatar_pos[0]
        dc = target_pos[1] - avatar_pos[1]

        step_sz = max(1, eg.step_size)
        if abs(dr) < step_sz and abs(dc) < step_sz:
            if step.target_entity_id:
                state.explored_entity_ids.add(step.target_entity_id)
            state.explored_entity_positions.add(target_pos)

            # If the step requires an interaction/manipulation action at the target entity
            is_navigation = not step.action_type or step.action_type in (
                SpatialActionIntent.NAVIGATE,
                "NAVIGATE",
                "MOVE",
            )
            if not is_navigation:
                # Approach facing orientation check:
                # Only needed for PICKUP of an unheld item when approach_facing is specified
                is_pickup = step.action_type in (SpatialActionIntent.PICKUP, "PICKUP")
                face_dr, face_dc = getattr(step, "approach_facing", None) or (0, 0)
                if (
                    is_pickup
                    and (face_dr != 0 or face_dc != 0)
                    and not getattr(step, "_facing_oriented", False)
                ):
                    face_act_id = self.spatial_planner.get_action_for_delta(
                        face_dr, face_dc, state.action_models
                    )
                    if face_act_id is not None and state.last_action_id != face_act_id:
                        step._facing_oriented = True
                        for a in available_actions:
                            if a.action_id == face_act_id:
                                return a

                action = self._resolve_driver_action(
                    step.action_type, available_actions, state, source_id=source_id
                )
                if action is not None:
                    if state.current_plan:
                        state.current_plan.pop(0)
                    return action

            # Advance plan for completed waypoint/movement
            if state.current_plan:
                state.current_plan.pop(0)
                if state.current_plan:
                    return self._plan_step_to_action(
                        state.current_plan[0], eg, state, available_actions, source_id=source_id
                    )
            return self._decide_exploratory_action(
                available_actions, state, eg, source_id=source_id
            )

        # Geodesic collision-free navigation toward target
        footprint_offsets: list[tuple[int, int]] | None = (
            [(int(round(step.carried_offset[0])), int(round(step.carried_offset[1])))]
            if hasattr(step, "carried_offset") and step.carried_offset != (0, 0)
            else None
        )
        safe_path = None
        _spatio_nav = next(
            (s for s in state.skill_registry if s.skill_name == "spatiotemporal"), None
        )
        has_dynamic_hazards = _spatio_nav is not None and (
            bool(getattr(_spatio_nav, "hazard_features", None))
            or bool(getattr(eg, "dynamic_hazards", None))
        )
        curr_step = getattr(state, "step_count", getattr(state, "step_counter", 0))
        effective_barriers = set(eg.barriers)
        if (
            hasattr(self.spatial_planner, "_learned_barriers")
            and self.spatial_planner._learned_barriers
        ):
            effective_barriers.update(
                self.spatial_planner._learned_barriers - {target_pos, avatar_pos}
            )

        if has_dynamic_hazards:
            safe_path = _spatio_nav.plan_space_time_path(
                start=avatar_pos,
                goal=target_pos,
                current_t=curr_step,
                grid_shape=eg.grid_shape,
                static_barriers=effective_barriers,
            )

        if not safe_path:
            safe_path = self.spatial_planner.compute_safe_path(
                start=avatar_pos,
                goal=target_pos,
                blocked_nodes=effective_barriers,
                grid_shape=eg.grid_shape,
                step_size=eg.step_size,
                footprint_offsets=footprint_offsets,
            )

        step_dr, step_dc = dr, dc
        if safe_path and len(safe_path) > 1:
            next_cell = safe_path[1]
            # Dynamic safety verification at next time step t+1
            if (
                has_dynamic_hazards
                and _spatio_nav is not None
                and not _spatio_nav.is_cell_safe_at_time(next_cell[0], next_cell[1], curr_step + 1)
            ):
                next_cell = avatar_pos  # wait while dynamic hazard crosses

            if next_cell == avatar_pos:
                # Stand still / wait for hazard to pass
                for a in available_actions:
                    if a.action_id in (0, 7):
                        return a

            if (
                next_cell not in eg.barriers
                and next_cell not in self.spatial_planner._learned_barriers
            ):
                step_dr = next_cell[0] - avatar_pos[0]
                step_dc = next_cell[1] - avatar_pos[1]
                action_id = self.spatial_planner.get_action_for_delta(
                    step_dr,
                    step_dc,
                    state.action_models,
                    condition=state.get_active_condition(),
                )
                if action_id is not None:
                    # Dynamic Action Macro Induction (Phase D):
                    # If this straight run continues along a corridor without hazards or turning,
                    # chunk remaining straight steps into state.active_skill_queue.
                    if (
                        len(safe_path) > 2
                        and not has_dynamic_hazards
                        and not state.active_skill_queue
                    ):
                        runs = HierarchicalGoalDecomposer.induce_macro_actions(
                            safe_path, step_size=eg.step_size
                        )
                        if runs and runs[0][1] > 1:
                            macro_len = min(runs[0][1], 8)
                            match_act = next(
                                (a for a in available_actions if a.action_id == action_id), None
                            )
                            if match_act is not None:
                                for _ in range(macro_len - 1):
                                    state.active_skill_queue.append(match_act)
                                return match_act

                    for a in available_actions:
                        if a.action_id == action_id:
                            return a

        # Fallback to direct displacement matching ONLY if not moving into a known barrier
        action_id = self.spatial_planner.get_action_for_delta(
            dr, dc, state.action_models, condition=state.get_active_condition()
        )
        if action_id is not None:
            blocked_act_id = (
                state.last_action_id if getattr(state, "last_action_blocked", False) else None
            )
            if action_id != blocked_act_id:
                m = state.action_models.get(action_id)
                if m:
                    m_dr, m_dc = (
                        m.get_displacement(state.get_active_condition())
                        if hasattr(m, "get_displacement")
                        else (getattr(m, "delta_r", 0), getattr(m, "delta_c", 0))
                    )
                    dest = (avatar_pos[0] + m_dr, avatar_pos[1] + m_dc)
                    if (
                        dest not in eg.barriers
                        and dest not in self.spatial_planner._learned_barriers
                    ):
                        for a in available_actions:
                            if a.action_id == action_id:
                                return a

        # Fallback to intelligent exploratory action rather than blind action 0/1
        return self._decide_exploratory_action(available_actions, state, eg, source_id=source_id)

    def _resolve_driver_action(
        self: CognitiveBlackbox,
        requested_type: str,
        available_actions: list[DriverAction],
        state: AgentState,
        source_id: str = "default",
    ) -> DriverAction | None:
        """Dynamically resolve an action matching requested intent from registered drivers.

        Resolution order:
        1. Registered driver for this source_id (if registered).
        2. Custom action resolver registered for this source_id (if any).
        3. Semantic intent declared by DriverAction.semantic_intent.
        4. In-place / zero-displacement action from learned motor calibration.
        5. Any available action not classified as a directional movement action in learned models.
        """
        # 1. Registered driver resolution
        driver = self._registered_drivers.get(source_id)
        if driver is not None and hasattr(driver, "resolve_action"):
            res = driver.resolve_action(requested_type, available_actions, context={"state": state})
            if res is not None:
                return res

        # 2. Custom driver-registered resolver if provided
        resolver = self._action_resolvers.get(source_id)
        if resolver is not None:
            res = resolver(requested_type, available_actions, state)
            if res is not None:
                return res

        normalized_req = str(requested_type).strip().lower()

        # 3. Semantic intent declared by driver actions
        for a in available_actions:
            if a.semantic_intent:
                norm_intent = a.semantic_intent.strip().lower()
                if (
                    norm_intent == normalized_req
                    or normalized_req in norm_intent
                    or norm_intent in normalized_req
                ):
                    return a

        # 4. Learned zero-displacement in-place action from motor models
        for a in available_actions:
            m = state.action_models.get(a.action_id)
            if (
                m is not None
                and m.delta_r == 0
                and m.delta_c == 0
                and getattr(m, "probes_tested", 0) > 0
            ):
                return a

        # 5. Any available action not classified as a directional movement action in learned models
        directional_ids = {
            act_id for act_id, m in state.action_models.items() if m.delta_r != 0 or m.delta_c != 0
        }
        for a in available_actions:
            if a.action_id not in directional_ids:
                return a

        return None

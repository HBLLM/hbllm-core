"""Domain-blind 4-layer hierarchical planning coordinator.

Composes HBLLM's core planning paradigms into a single top-down decision pipeline
rather than independent early-return fallbacks:

1. Layer 1 — Temporal & Resource Allocation (STN + MILP / LP)
2. Layer 2 — Belief-Space Risk Gating (POMCP / stochastic thresholds) & Active
   Frontier Localization when required symbolic anchors are unlocated
3. Layer 3 — Bilevel Task-and-Motion (symbolic preconditions, macro-route waypoints,
   RRT* collision-free geometric corridors, InteractiveAgentPredictor dynamic threats)
4. Layer 4 — Multi-DoF Low-Level Feedback & MPC Control (iLQR/SE(3), SE(2) bilinear
   MPC with speed limits, or obstacle-aware General R^n MPPI/CEM)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.planning.resource_scheduler import TemporalResourceScheduler
from hbllm.hcir.planning.tamp_rrt import BilevelTAMPPlanner, ContinuousWorkspaceGeometry


@dataclass(frozen=True)
class HierarchicalPlanDecision:
    """Output of a 4-layer hierarchical planning step passed down to execution."""

    mode: str  # "schedule_only" | "symbolic_action" | "continuous_control" | "discrete_wait"
    branch: str
    goal_xy: tuple[float, float] | None = None
    waypoints: tuple[tuple[float, float], ...] = ()
    speed_limit: float | None = None
    action_id: str | int | None = None
    params: dict[str, Any] | None = None
    obstacles: set[tuple[int, int]] = field(default_factory=set)
    bounds_hw: tuple[int, int] = (32, 32)
    threats: tuple[tuple[float, float, float, float, float], ...] = ()
    confidence: float = 0.88


class HierarchicalPlannerCoordinator:
    """Composes STN+MILP, belief risk/frontier localization, Bilevel TAMP+RRT*, and MPC."""

    def __init__(self) -> None:
        self._visited_cells: set[tuple[int, int]] = set()
        self._remembered_anchors: dict[str, tuple[float, float]] = {}

    def reset_episode(self, *, retain_knowledge: bool = False) -> None:
        """Reset transient spatial trail; optionally retain static workspace anchors."""
        self._visited_cells.clear()
        if not retain_knowledge:
            self._remembered_anchors.clear()

    def observe_environment(
        self,
        observation: Any,
        pg: Mapping[str, Any] | None,
        pose: tuple[float, float, float | None, float] | None,
    ) -> None:
        """Record visited regions and perceived operator/entity anchors into spatial memory."""
        if pose is not None:
            self._visited_cells.add((int(round(pose[0])), int(round(pose[1]))))
        meta = getattr(observation, "metadata", None)
        if isinstance(meta, Mapping):
            raw_ops = meta.get("symbolic_operators")
            if isinstance(raw_ops, Sequence):
                for op in raw_ops:
                    if not isinstance(op, Mapping):
                        continue
                    anc = op.get("anchor_xy")
                    if isinstance(anc, Sequence) and len(anc) >= 2:
                        xy = (float(anc[0]), float(anc[1]))
                        op_id = str(op.get("op_id", ""))
                        if op_id:
                            self._remembered_anchors[op_id] = xy
                        eff = op.get("effects")
                        if isinstance(eff, Mapping):
                            for ek in eff:
                                self._remembered_anchors[f"eff:{ek}"] = xy
            known = meta.get("remembered_anchors")
            if isinstance(known, Mapping):
                for k, v in known.items():
                    if isinstance(v, Sequence) and len(v) >= 2:
                        self._remembered_anchors[str(k)] = (float(v[0]), float(v[1]))

        if isinstance(pg, Mapping):
            shape = pg.get("shape") or (32, 32)
            h_cells = max(4, int(shape[0]))
            for ent in pg.get("entities") or ():
                if not isinstance(ent, Mapping):
                    continue
                pos = ent.get("pos")
                if not isinstance(pos, Sequence) or len(pos) < 2:
                    continue
                rr, cc = float(pos[0]), float(pos[1])
                xy = (cc + 0.5, (float(h_cells) - 0.5) - rr)
                eid = ent.get("id")
                if eid is not None:
                    self._remembered_anchors[f"entity:{eid}"] = xy

    @staticmethod
    def _parse_uncertain_gates(
        meta: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        gates: list[dict[str, Any]] = []
        for key in ("uncertain_gates", "stochastic_gates"):
            raw = meta.get(key)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                for item in raw:
                    if isinstance(item, Mapping):
                        gates.append(dict(item))
        return gates

    @staticmethod
    def _extract_waypoints(
        observation: Any, pg: Mapping[str, Any] | None
    ) -> tuple[tuple[float, float], ...]:
        raw_wps = pg.get("waypoints") if isinstance(pg, Mapping) else None
        if not raw_wps and isinstance(getattr(observation, "metadata", None), Mapping):
            raw_wps = observation.metadata.get("waypoints")
        if not isinstance(raw_wps, Sequence):
            return ()
        out: list[tuple[float, float]] = []
        for pt in raw_wps:
            if isinstance(pt, Sequence) and len(pt) >= 2:
                out.append((float(pt[0]), float(pt[1])))
        return tuple(out)

    @staticmethod
    def _resolve_remembered_operators(
        observation: Any,
        remembered: Mapping[str, tuple[float, float]],
        *,
        override_goal_xy: tuple[float, float] | None = None,
    ) -> tuple[Any, bool]:
        """Inject remembered anchors and optional Layer-1 assigned goal coordinates.

        Returns ``(patched_obs_view, has_unlocated_needed_operator)``.
        """
        raw_meta = getattr(observation, "metadata", None)
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        if not meta:
            raw_ops = None
        else:
            raw_ops = meta.get("symbolic_operators")
        has_ops = isinstance(raw_ops, Sequence)

        facts = getattr(observation, "facts", {}) or {}
        goals = list(getattr(observation, "goals", ()) or ())
        target_facts = dict(getattr(goals[0], "target_facts", None) or {}) if goals else {}
        if override_goal_xy is not None:
            target_facts["agent_x"] = float(override_goal_xy[0])
            target_facts["agent_y"] = float(override_goal_xy[1])

        symbolic_goal_keys = {
            str(k)
            for k in target_facts
            if k not in ("agent_x", "agent_y", "target_vec", "target_indices", "state_weights")
            and facts.get(k) != target_facts.get(k)
        }

        patched_ops: list[dict[str, Any]] = []
        needed_unlocated = False
        if has_ops and symbolic_goal_keys:
            needed_keys = set(symbolic_goal_keys)
            # Backward collect unmet preconditions from operators matching goal/unmet keys
            for _ in range(4):
                added = False
                for op in raw_ops:
                    if not isinstance(op, Mapping):
                        continue
                    eff = op.get("effects") or {}
                    if any(str(ek) in needed_keys and eff[ek] != facts.get(ek) for ek in eff):
                        pre = op.get("preconditions") or {}
                        for pk, pv in pre.items():
                            if facts.get(pk) != pv and str(pk) not in needed_keys:
                                needed_keys.add(str(pk))
                                added = True
                if not added:
                    break

            for op in raw_ops:
                if not isinstance(op, Mapping):
                    continue
                op_copy = dict(op)
                anc = op_copy.get("anchor_xy")
                if anc is None:
                    op_id = str(op_copy.get("op_id", ""))
                    eff = op_copy.get("effects") or {}
                    if op_id and op_id in remembered:
                        op_copy["anchor_xy"] = list(remembered[op_id])
                    else:
                        for ek in eff:
                            rk = f"eff:{ek}"
                            if rk in remembered:
                                op_copy["anchor_xy"] = list(remembered[rk])
                                break
                    pre = op_copy.get("preconditions") or {}
                    is_relevant = any(str(ek) in needed_keys for ek in eff)
                    pre_met = all(facts.get(pk) == pv for pk, pv in pre.items())
                    eff_already = bool(eff) and all(facts.get(ek) == ev for ek, ev in eff.items())
                    if (
                        op_copy.get("requires_anchor", False)
                        and is_relevant
                        and pre_met
                        and not eff_already
                        and op_copy.get("anchor_xy") is None
                    ):
                        needed_unlocated = True
                patched_ops.append(op_copy)
        elif has_ops:
            patched_ops = [dict(op) for op in raw_ops if isinstance(op, Mapping)]

        if override_goal_xy is None and not patched_ops and not needed_unlocated:
            return observation, False

        class _GoalProxy:
            def __init__(self, gid: str, tf: dict[str, Any]) -> None:
                self.goal_id = gid
                self.target_facts = tf

        class _ObsProxy:
            def __init__(self, base: Any, new_ops: list[dict[str, Any]]) -> None:
                self.facts = base.facts
                if override_goal_xy is not None:
                    gid = (
                        str(getattr(goals[0], "goal_id", "layer1_assigned"))
                        if goals
                        else "layer1_assigned"
                    )
                    self.goals = (_GoalProxy(gid, target_facts),)
                else:
                    self.goals = base.goals
                self.available_actions = base.available_actions
                self.actuators = getattr(base, "actuators", ())
                self.candidate_bindings = getattr(base, "candidate_bindings", ())
                new_meta = dict(meta)
                if has_ops:
                    new_meta["symbolic_operators"] = new_ops
                self.metadata = new_meta

        return _ObsProxy(observation, patched_ops), needed_unlocated

    def _select_frontier_target(
        self,
        start_xy: tuple[float, float],
        geom: ContinuousWorkspaceGeometry,
        meta: Mapping[str, Any],
        tamp_planner: BilevelTAMPPlanner,
    ) -> tuple[tuple[float, float], list[tuple[float, float]]] | None:
        """Select the nearest reachable unexplored frontier coordinate and RRT* path."""
        candidates: list[tuple[float, float]] = []
        raw_frontiers = meta.get("frontiers")
        if isinstance(raw_frontiers, Sequence) and not isinstance(raw_frontiers, (str, bytes)):
            for pt in raw_frontiers:
                if isinstance(pt, Sequence) and len(pt) >= 2:
                    candidates.append((float(pt[0]), float(pt[1])))

        if not candidates:
            x0, y0, x1, y1 = geom.bounds_xy
            step = max(2.0, min(4.0, (x1 - x0) / 5.0))
            gx = x0 + 0.5 * step
            while gx < x1 - 0.5:
                gy = y0 + 0.5 * step
                while gy < y1 - 0.5:
                    if geom.point_free(gx, gy, clearance=max(0.25, geom.clearance)):
                        candidates.append((round(gx, 2), round(gy, 2)))
                    gy += step
                gx += step

        scored: list[tuple[float, tuple[float, float]]] = []
        for fx, fy in candidates:
            if not geom.point_free(fx, fy, clearance=0.15):
                continue
            min_visit_d = min(
                (math.hypot(fx - vx, fy - vy) for vx, vy in self._visited_cells),
                default=10.0,
            )
            if min_visit_d < 1.8:
                continue
            d_ego = math.hypot(fx - start_xy[0], fy - start_xy[1])
            # Prefer nearby unvisited regions to minimize search time
            score = d_ego - 0.45 * min(6.0, min_visit_d)
            scored.append((score, (fx, fy)))

        scored.sort(key=lambda item: item[0])
        for _, fxy in scored[:6]:
            path = tamp_planner._plan_cached(start_xy, fxy, geom, goal_tol=0.9)
            if path and len(path) >= 2:
                return fxy, path
        return None

    @staticmethod
    def _geometry_to_obstacles(
        geom: ContinuousWorkspaceGeometry,
        base_obstacles: set[tuple[int, int]],
        bounds_hw: tuple[int, int],
    ) -> set[tuple[int, int]]:
        obs = set(base_obstacles)
        h_cells, w_cells = bounds_hw
        if h_cells <= 64 and w_cells <= 64 and (geom.boxes or geom.spheres):
            for rr in range(h_cells):
                cy_c = (float(h_cells) - 0.5) - float(rr)
                for cc in range(w_cells):
                    cx_c = float(cc) + 0.5
                    if not geom.point_free(cx_c, cy_c, clearance=0.2):
                        obs.add((rr, cc))
        return obs

    def plan_step(
        self,
        *,
        observation: Any,
        pg: Mapping[str, Any] | None,
        pose: tuple[float, float, float | None, float] | None,
        avail_ids: Sequence[str | int],
        avail_set: set[str | int],
        has_continuous_actuators: bool,
        scheduler: TemporalResourceScheduler,
        tamp_planner: BilevelTAMPPlanner,
        threats: tuple[tuple[float, float, float, float, float], ...],
        goal_xy: tuple[float, float] | None,
    ) -> HierarchicalPlanDecision | None:
        """Execute coordinated Layer 1 -> Layer 2 -> Layer 3 composition for one tick."""
        meta = getattr(observation, "metadata", None)
        if not isinstance(meta, Mapping):
            meta = {}

        self.observe_environment(observation, pg, pose)

        # ── Layer 1: Temporal STN + MILP / LP Allocation ──
        assigned_goal_xy: tuple[float, float] | None = None
        if "scheduling_problem" in meta or "resource_flow" in meta:
            sched_res = scheduler.plan(observation)
            if sched_res is not None:
                ego_uid = meta.get("ego_unit_id")
                assigns = (sched_res.get("solution") or {}).get("assignments") or {}
                if ego_uid is not None and has_continuous_actuators and str(ego_uid) in assigns:
                    tid = str(assigns[str(ego_uid)])
                    for t_spec in (meta.get("scheduling_problem") or {}).get("tasks") or ():
                        if isinstance(t_spec, Mapping) and str(t_spec.get("task_id")) == tid:
                            tp = t_spec.get("pos")
                            if isinstance(tp, Sequence) and len(tp) >= 2:
                                assigned_goal_xy = (float(tp[0]), float(tp[1]))
                                break
                if assigned_goal_xy is None and avail_ids:
                    return HierarchicalPlanDecision(
                        mode="schedule_only",
                        branch="temporal_milp_scheduler",
                        action_id=avail_ids[0],
                        params=dict(sched_res["solution"]),
                        confidence=0.92,
                    )

        if pose is None:
            return None

        start_xy = (float(pose[0]), float(pose[1]))
        geom = ContinuousWorkspaceGeometry.from_observation(observation, pg)
        if isinstance(pg, Mapping) and pg.get("shape"):
            shape = pg["shape"]
            bounds_hw = (max(4, int(shape[0])), max(4, int(shape[1])))
        else:
            x0, y0, x1, y1 = geom.bounds_xy
            bounds_hw = (max(4, int(math.ceil(y1 - y0))), max(4, int(math.ceil(x1 - x0))))
        base_obs: set[tuple[int, int]] = (
            {(int(pt[0]), int(pt[1])) for pt in (pg.get("barriers") or ())}
            if isinstance(pg, Mapping)
            else set()
        )
        macro_wps = self._extract_waypoints(observation, pg)
        target_goal_xy = assigned_goal_xy or goal_xy

        # ── Layer 2: Stochastic Risk / Gate Belief + Missing-Anchor Active Localization ──
        speed_limit: float | None = None
        if isinstance(meta.get("speed_limit"), (int, float)):
            speed_limit = float(meta["speed_limit"])

        extra_spheres = list(geom.spheres)
        for gate in self._parse_uncertain_gates(meta):
            g_pos = gate.get("pos")
            if not isinstance(g_pos, Sequence) or len(g_pos) < 2:
                continue
            gx, gy = float(g_pos[0]), float(g_pos[1])
            g_rad = float(gate.get("radius", 1.2))
            p_blocked = float(gate.get("p_blocked", 0.0))
            thresh = float(gate.get("threshold", 0.35))
            d_gate = math.hypot(gx - start_xy[0], gy - start_xy[1])
            # Only gate if uncertain zone sits ahead (near/along travel direction) and probability exceeds threshold
            ahead = True
            if pose[2] is not None and d_gate > 0.2:
                ang_diff = abs(
                    (math.atan2(gy - start_xy[1], gx - start_xy[0]) - float(pose[2]) + math.pi)
                    % (2.0 * math.pi)
                    - math.pi
                )
                ahead = ang_diff <= 1.25
            if p_blocked >= thresh and d_gate <= 7.0 and ahead:
                speed_limit = 0.0 if speed_limit is None else min(speed_limit, 0.0)
                extra_spheres.append((gx, gy, max(0.5, g_rad)))
                stop_act = gate.get("wait_action_id")
                if not has_continuous_actuators and stop_act in avail_set:
                    return HierarchicalPlanDecision(
                        mode="discrete_wait",
                        branch="hierarchical_belief_gate_wait",
                        action_id=stop_act,
                        params=None,
                        confidence=min(0.95, max(0.6, p_blocked)),
                    )

        if len(extra_spheres) != len(geom.spheres):
            geom = ContinuousWorkspaceGeometry(
                bounds_xy=geom.bounds_xy,
                spheres=tuple(extra_spheres),
                boxes=geom.boxes,
                clearance=geom.clearance,
            )

        # If speed_limit == 0 and discrete hold/brake exists without continuous actuators, prefer hold
        if speed_limit is not None and speed_limit <= 0.05 and has_continuous_actuators:
            # Let continuous controller brake cleanly to 0 speed at stop line while keeping gate blocked
            obs_grid = self._geometry_to_obstacles(geom, base_obs, bounds_hw)
            hold_goal = target_goal_xy or start_xy
            return HierarchicalPlanDecision(
                mode="continuous_control",
                branch="hierarchical_belief_stop_hold",
                goal_xy=hold_goal,
                waypoints=macro_wps,
                speed_limit=0.0,
                obstacles=obs_grid,
                bounds_hw=bounds_hw,
                threats=threats,
                confidence=0.90,
            )

        # ── Layer 3: Bilevel TAMP + Remembered Anchors + Frontier Localization + Macro/RRT* ──
        obs_proxy, needs_loc = self._resolve_remembered_operators(
            observation,
            self._remembered_anchors,
            override_goal_xy=assigned_goal_xy,
        )
        if "symbolic_operators" in meta or "continuous_obstacles" in meta or needs_loc:
            tamp_cmd = tamp_planner.plan_task_and_motion(
                observation=obs_proxy,
                start_xy=start_xy,
                geom=geom,
                avail_set=avail_set,
            )
            if tamp_cmd is not None:
                if tamp_cmd["mode"] == "symbolic_action":
                    return HierarchicalPlanDecision(
                        mode="symbolic_action",
                        branch=str(tamp_cmd.get("branch", "tamp_symbolic_action")),
                        action_id=tamp_cmd["action_id"],
                        params=tamp_cmd.get("params"),
                        confidence=0.90,
                    )
                if tamp_cmd["mode"] == "motion_waypoints" and has_continuous_actuators:
                    wps = tuple((float(p[0]), float(p[1])) for p in tamp_cmd["waypoints"])
                    obs_grid = self._geometry_to_obstacles(geom, base_obs, bounds_hw)
                    # Follow full RRT* waypoint chain (or subgoal near obstacle) with dynamic threats intact
                    sub_xy = (
                        wps[-1]
                        if len(wps) <= 2
                        else tuple(float(v) for v in tamp_cmd["subgoal_xy"][:2])
                    )
                    return HierarchicalPlanDecision(
                        mode="continuous_control",
                        branch=str(tamp_cmd.get("branch", "tamp_bilevel_rrt_mpc")),
                        goal_xy=(float(sub_xy[0]), float(sub_xy[1])),
                        waypoints=wps,
                        speed_limit=speed_limit,
                        obstacles=obs_grid,
                        bounds_hw=bounds_hw,
                        threats=threats,
                        confidence=0.89,
                    )

            # TAMP could not locate a needed precondition item -> Active Frontier Localization
            if needs_loc and has_continuous_actuators:
                f_res = self._select_frontier_target(start_xy, geom, meta, tamp_planner)
                if f_res is not None:
                    fxy, fpath = f_res
                    wps_f = tuple((float(p[0]), float(p[1])) for p in fpath)
                    obs_grid = self._geometry_to_obstacles(geom, base_obs, bounds_hw)
                    return HierarchicalPlanDecision(
                        mode="continuous_control",
                        branch="hierarchical_frontier_localization",
                        goal_xy=wps_f[-1],
                        waypoints=wps_f,
                        speed_limit=speed_limit,
                        obstacles=obs_grid,
                        bounds_hw=bounds_hw,
                        threats=threats,
                        confidence=0.82,
                    )

        # Hybrid Macro Route + Local Obstacle RRT* Composition when both route waypoints and barriers/obstacles exist
        if (
            macro_wps
            and has_continuous_actuators
            and (geom.boxes or geom.spheres or assigned_goal_xy is not None)
        ):
            # Find first ahead waypoint along macro route not yet passed (> 1.0 unit away)
            ahead_idx = 0
            for idx, wp in enumerate(macro_wps):
                if math.hypot(wp[0] - start_xy[0], wp[1] - start_xy[1]) > 1.25:
                    ahead_idx = idx
                    break
            else:
                ahead_idx = len(macro_wps) - 1
            next_wp = macro_wps[ahead_idx]
            if not geom.segment_free(start_xy, next_wp, clearance=0.2):
                local_path = tamp_planner._plan_cached(start_xy, next_wp, geom, goal_tol=0.9)
                if local_path and len(local_path) >= 2:
                    merged_wps = tuple(local_path) + tuple(macro_wps[ahead_idx + 1 :])
                    obs_grid = self._geometry_to_obstacles(geom, base_obs, bounds_hw)
                    return HierarchicalPlanDecision(
                        mode="continuous_control",
                        branch="hierarchical_route_rrt_mpc",
                        goal_xy=merged_wps[-1],
                        waypoints=merged_wps,
                        speed_limit=speed_limit,
                        obstacles=obs_grid,
                        bounds_hw=bounds_hw,
                        threats=threats,
                        confidence=0.88,
                    )

        # Layer 1 goal or speed_limit constraint passed down even without TAMP operators
        if (assigned_goal_xy is not None or speed_limit is not None) and has_continuous_actuators:
            eff_goal = target_goal_xy or start_xy
            obs_grid = self._geometry_to_obstacles(geom, base_obs, bounds_hw)
            return HierarchicalPlanDecision(
                mode="continuous_control",
                branch="hierarchical_constrained_mpc",
                goal_xy=eff_goal,
                waypoints=macro_wps,
                speed_limit=speed_limit,
                obstacles=obs_grid,
                bounds_hw=bounds_hw,
                threats=threats,
                confidence=0.87,
            )

        return None


__all__ = ["HierarchicalPlanDecision", "HierarchicalPlannerCoordinator"]

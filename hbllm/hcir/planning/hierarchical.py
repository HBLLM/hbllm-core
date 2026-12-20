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
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.planning.multi_agent import (
    MultiAgentBlackboard,
    MultiAgentCoordinator,
    PeerIntentState,
)
from hbllm.hcir.planning.resource_scheduler import TemporalResourceScheduler
from hbllm.hcir.planning.tamp_rrt import BilevelTAMPPlanner, ContinuousWorkspaceGeometry


@dataclass(frozen=True)
class PlanEvaluationContract:
    """Explicit planning decision contract separating utility, probability, and uncertainty."""

    expected_utility: float
    outcome_probability: float
    epistemic_uncertainty: float
    risk_penalty: float
    horizon_steps: int
    calibration_status: str = "geometric_prior"
    constraints_verified: bool = False

    def __post_init__(self) -> None:
        for name, val in (
            ("expected_utility", self.expected_utility),
            ("outcome_probability", self.outcome_probability),
            ("epistemic_uncertainty", self.epistemic_uncertainty),
            ("risk_penalty", self.risk_penalty),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"PlanEvaluationContract.{name} must be finite, got {val!r}")
        if not (0.0 <= self.outcome_probability <= 1.0):
            raise ValueError(
                f"PlanEvaluationContract.outcome_probability out of [0, 1]: {self.outcome_probability!r}"
            )
        if not (0.0 <= self.epistemic_uncertainty <= 1.0):
            raise ValueError(
                f"PlanEvaluationContract.epistemic_uncertainty out of [0, 1]: {self.epistemic_uncertainty!r}"
            )
        if not (0.0 <= self.risk_penalty <= 1.0):
            raise ValueError(
                f"PlanEvaluationContract.risk_penalty out of [0, 1]: {self.risk_penalty!r}"
            )
        if self.horizon_steps < 1:
            raise ValueError(
                f"PlanEvaluationContract.horizon_steps must be >= 1, got {self.horizon_steps!r}"
            )


def _build_plan_evaluation(
    *,
    base: float,
    waypoints: Sequence[tuple[float, float]] = (),
    obstacle_count: int = 0,
    peer_count: int = 0,
    speed_limit: float | None = None,
    clearance: float = 0.0,
    horizon_steps: int | None = None,
    constraints_verified: bool = False,
    calibration_status: str = "geometric_prior",
) -> PlanEvaluationContract:
    """Build an explicit utility/probability/uncertainty contract from geometric plan signals."""
    p_base = max(0.05, min(0.98, base if math.isfinite(base) else 0.5))
    h_steps = max(1, int(horizon_steps if horizon_steps is not None else max(1, len(waypoints))))
    obs_pen = min(0.18, 0.015 * math.log1p(max(0, obstacle_count)))
    peer_pen = min(0.12, 0.03 * max(0, peer_count))
    clr_bonus = min(0.04, 0.02 * clearance) if math.isfinite(clearance) and clearance > 0.0 else 0.0
    stop_bonus = (
        0.03
        if (speed_limit is not None and math.isfinite(speed_limit) and speed_limit <= 0.05)
        else 0.0
    )
    step_prob = max(0.50, min(0.99, p_base - obs_pen - peer_pen + clr_bonus + stop_bonus))
    # Horizon compounding decays long-horizon outcome probability honestly.
    horizon_decay = 0.992 ** max(0, h_steps - 1)
    outcome_prob = max(0.05, min(0.98, step_prob * horizon_decay))
    risk_penalty = max(0.0, min(1.0, obs_pen + peer_pen + (0.0 if constraints_verified else 0.05)))
    epistemic_uncertainty = max(
        0.02,
        min(
            0.95,
            (1.0 - outcome_prob) * 0.65
            + (0.0 if constraints_verified else 0.10)
            + min(0.15, 0.01 * max(0, h_steps - 1)),
        ),
    )
    expected_utility = outcome_prob * (1.0 - risk_penalty) - 0.1 * epistemic_uncertainty
    return PlanEvaluationContract(
        expected_utility=round(expected_utility, 6),
        outcome_probability=round(outcome_prob, 6),
        epistemic_uncertainty=round(epistemic_uncertainty, 6),
        risk_penalty=round(risk_penalty, 6),
        horizon_steps=h_steps,
        calibration_status=calibration_status,
        constraints_verified=constraints_verified,
    )


def _derive_plan_confidence(
    *,
    base: float,
    waypoints: Sequence[tuple[float, float]] = (),
    obstacle_count: int = 0,
    peer_count: int = 0,
    speed_limit: float | None = None,
    clearance: float = 0.0,
) -> float:
    """Derive bounded finite outcome probability from plan geometry and constraints."""
    return _build_plan_evaluation(
        base=base,
        waypoints=waypoints,
        obstacle_count=obstacle_count,
        peer_count=peer_count,
        speed_limit=speed_limit,
        clearance=clearance,
    ).outcome_probability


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
    evaluation: PlanEvaluationContract | None = None


class HierarchicalPlannerCoordinator:
    """Composes STN+MILP, belief risk/frontier localization, Bilevel TAMP+RRT*, and MPC."""

    def __init__(self) -> None:
        self._visited_cells: set[tuple[int, int]] = set()
        self._remembered_anchors: dict[str, tuple[float, float]] = {}
        self._multi_agent = MultiAgentCoordinator()
        self._shared_blackboard: MultiAgentBlackboard | None = None
        self._motion_history: deque[tuple[float, float]] = deque(maxlen=2)

    def set_multi_agent_blackboard(self, blackboard: MultiAgentBlackboard | None) -> None:
        """Attach an optional shared in-memory blackboard across peer agents."""
        self._shared_blackboard = blackboard

    @property
    def shared_blackboard(self) -> MultiAgentBlackboard | None:
        """Read-only handle to the shared multi-agent blackboard, if attached."""
        return self._shared_blackboard

    def reset_episode(self, *, retain_knowledge: bool = False) -> None:
        """Reset transient spatial trail; optionally retain static workspace anchors."""
        self._visited_cells.clear()
        self._motion_history.clear()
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
        *,
        ego_id: str = "ego",
        ego_priority: int = 0,
        peers: Sequence[PeerIntentState] = (),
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

        free_cands: list[tuple[float, float]] = []
        for fx, fy in candidates:
            if not geom.point_free(fx, fy, clearance=0.15):
                continue
            min_visit_d = min(
                (math.hypot(fx - vx, fy - vy) for vx, vy in self._visited_cells),
                default=10.0,
            )
            if min_visit_d < 1.8:
                continue
            free_cands.append((fx, fy))

        if peers and free_cands:
            ordered = self._multi_agent.select_peer_deconflicted_frontier(
                ego_id=ego_id,
                ego_pos=start_xy,
                ego_priority=ego_priority,
                frontiers=free_cands,
                peers=peers,
            )
            scored = [(float(idx), fxy) for idx, fxy in enumerate(ordered)]
        else:
            scored = []
            for fx, fy in free_cands:
                min_visit_d = min(
                    (math.hypot(fx - vx, fy - vy) for vx, vy in self._visited_cells),
                    default=10.0,
                )
                d_ego = math.hypot(fx - start_xy[0], fy - start_xy[1])
                scored.append((d_ego - 0.45 * min(6.0, min_visit_d), (fx, fy)))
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
        if not (geom.boxes or geom.spheres) or h_cells <= 0 or w_cells <= 0:
            return obs
        # Rasterize only obstacle bounding boxes so grids larger than 64x64 never drop obstacles
        clearance = 0.2
        for x0, y0, x1, y1 in geom.boxes:
            r_min = max(0, int(float(h_cells) - (float(y1) + clearance)))
            r_max = min(h_cells - 1, int(float(h_cells) - (float(y0) - clearance)))
            c_min = max(0, int(float(x0) - clearance))
            c_max = min(w_cells - 1, int(float(x1) + clearance))
            for rr in range(r_min, r_max + 1):
                cy_c = (float(h_cells) - 0.5) - float(rr)
                for cc in range(c_min, c_max + 1):
                    if not geom.point_free(float(cc) + 0.5, cy_c, clearance=clearance):
                        obs.add((rr, cc))
        for cx, cy, radius in geom.spheres:
            rad = float(radius) + clearance
            r_min = max(0, int(float(h_cells) - (float(cy) + rad)))
            r_max = min(h_cells - 1, int(float(h_cells) - (float(cy) - rad)))
            c_min = max(0, int(float(cx) - rad))
            c_max = min(w_cells - 1, int(float(cx) + rad))
            for rr in range(r_min, r_max + 1):
                cy_c = (float(h_cells) - 0.5) - float(rr)
                for cc in range(c_min, c_max + 1):
                    if not geom.point_free(float(cc) + 0.5, cy_c, clearance=clearance):
                        obs.add((rr, cc))
        return obs

    def _finalize_continuous_decision(
        self,
        *,
        branch: str,
        goal_xy: tuple[float, float],
        waypoints: tuple[tuple[float, float], ...],
        speed_limit: float | None,
        geom: ContinuousWorkspaceGeometry,
        base_obs: set[tuple[int, int]],
        bounds_hw: tuple[int, int],
        threats: tuple[tuple[float, float, float, float, float], ...],
        confidence: float,
        ego_id: str,
        ego_priority: int,
        ego_pos: tuple[float, float],
        ego_vel: tuple[float, float],
        step_now: int,
        peers: Sequence[PeerIntentState],
        tamp_planner: BilevelTAMPPlanner,
        claimed_op_id: str | None,
        claimed_target: tuple[float, float] | None,
        assigned_frontier: tuple[float, float] | None,
        meta: Mapping[str, Any],
        workspace: Any | None,
    ) -> HierarchicalPlanDecision:
        fin_branch = branch
        fin_goal = goal_xy
        fin_wps = waypoints
        fin_lim = speed_limit
        fin_geom = geom
        fin_threats = threats
        fin_conf = confidence

        if peers:
            deconf = self._multi_agent.deconflict_corridor(
                ego_id=ego_id,
                ego_priority=ego_priority,
                ego_pos=ego_pos,
                ego_goal_xy=goal_xy,
                ego_waypoints=waypoints,
                geom=geom,
                base_threats=threats,
                peers=peers,
                tamp_planner=tamp_planner,
            )
            fin_geom = deconf.geometry
            fin_wps = deconf.waypoints
            fin_threats = deconf.threats
            if deconf.yielding:
                if deconf.goal_override is not None:
                    fin_goal = deconf.goal_override
                    fin_branch = "hierarchical_multiagent_yield"
                    fin_conf = 0.90
                elif deconf.speed_limit is not None:
                    fin_lim = (
                        deconf.speed_limit if fin_lim is None else min(fin_lim, deconf.speed_limit)
                    )
                    fin_branch = "hierarchical_multiagent_yield_hold"
                    fin_conf = 0.90

        if peers or self._shared_blackboard is not None or "multi_agent_blackboard" in meta:
            self._multi_agent.publish_intent(
                intent=PeerIntentState(
                    agent_id=ego_id,
                    step=step_now,
                    pos=ego_pos,
                    vel=ego_vel,
                    priority=ego_priority,
                    waypoints=fin_wps[:5],
                    claimed_op_id=claimed_op_id,
                    claimed_target=claimed_target or fin_goal,
                    assigned_frontier=assigned_frontier,
                ),
                shared_blackboard=self._shared_blackboard,
                meta=meta,
                workspace=workspace,
            )

        obs_grid = self._geometry_to_obstacles(fin_geom, base_obs, bounds_hw)
        eval_contract = _build_plan_evaluation(
            base=fin_conf,
            waypoints=fin_wps,
            obstacle_count=len(obs_grid),
            peer_count=len(peers),
            speed_limit=fin_lim,
            clearance=fin_geom.clearance,
            horizon_steps=max(1, len(fin_wps)),
            constraints_verified=bool(fin_lim is None or fin_lim >= 0.0),
            calibration_status="geometric_prior",
        )
        return HierarchicalPlanDecision(
            mode="continuous_control",
            branch=fin_branch,
            goal_xy=fin_goal,
            waypoints=fin_wps,
            speed_limit=fin_lim,
            obstacles=obs_grid,
            bounds_hw=bounds_hw,
            threats=fin_threats,
            confidence=eval_contract.outcome_probability,
            evaluation=eval_contract,
        )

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
        threats: Sequence[tuple[float, float, float, float, float]],
        goal_xy: tuple[float, float] | None,
        workspace: Any | None = None,
    ) -> HierarchicalPlanDecision | None:
        """Execute coordinated Layer 1 -> Layer 2 -> Layer 3 composition for one tick."""
        raw_meta = getattr(observation, "metadata", None)
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        facts = getattr(observation, "facts", {}) or {}
        threats_t = tuple(threats)

        self.observe_environment(observation, pg, pose)

        # Peer & cooperative context
        ego_id = str(
            meta.get("ego_unit_id")
            or meta.get("agent_id")
            or getattr(observation, "context_id", "ego")
            or "ego"
        )
        ego_priority = int(meta.get("agent_priority", 0))
        step_now = int(meta.get("step", facts.get("step", 0)) or 0)
        peers = self._multi_agent.collect_peers(
            ego_id,
            meta,
            current_step=step_now,
            shared_blackboard=self._shared_blackboard,
        )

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
                    sched_eval = _build_plan_evaluation(
                        base=0.72 + (0.12 if assigns else 0.0),
                        peer_count=len(peers),
                        horizon_steps=max(1, len(assigns)),
                        constraints_verified=True,
                        calibration_status="deterministic_constraint",
                    )
                    return HierarchicalPlanDecision(
                        mode="schedule_only",
                        branch="temporal_milp_scheduler",
                        action_id=avail_ids[0],
                        params=dict(sched_res["solution"]),
                        confidence=sched_eval.outcome_probability,
                        evaluation=sched_eval,
                    )

        if pose is None:
            return None

        start_xy = (float(pose[0]), float(pose[1]))
        if isinstance(facts.get("agent_vx"), (int, float)) and isinstance(
            facts.get("agent_vy"), (int, float)
        ):
            ego_vel = (float(facts["agent_vx"]), float(facts["agent_vy"]))
        elif isinstance(meta.get("agent_velocity"), Sequence) and not isinstance(
            meta.get("agent_velocity"), (str, bytes)
        ):
            vel = meta["agent_velocity"]
            ego_vel = (float(vel[0]), float(vel[1])) if len(vel) >= 2 else (0.0, 0.0)
        elif self._motion_history:
            prev_xy = self._motion_history[-1]
            ego_vel = (start_xy[0] - prev_xy[0], start_xy[1] - prev_xy[1])
        else:
            ego_vel = (0.0, 0.0)
        self._motion_history.append(start_xy)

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
                    wait_p = min(0.95, max(0.6, p_blocked))
                    wait_eval = _build_plan_evaluation(
                        base=wait_p,
                        peer_count=len(peers),
                        speed_limit=0.0,
                        horizon_steps=1,
                        constraints_verified=True,
                        calibration_status="geometric_prior",
                    )
                    return HierarchicalPlanDecision(
                        mode="discrete_wait",
                        branch="hierarchical_belief_gate_wait",
                        action_id=stop_act,
                        params=None,
                        confidence=wait_eval.outcome_probability,
                        evaluation=wait_eval,
                    )

        if len(extra_spheres) != len(geom.spheres):
            geom = ContinuousWorkspaceGeometry(
                bounds_xy=geom.bounds_xy,
                spheres=tuple(extra_spheres),
                boxes=geom.boxes,
                clearance=geom.clearance,
            )

        if speed_limit is not None and speed_limit <= 0.05 and has_continuous_actuators:
            return self._finalize_continuous_decision(
                branch="hierarchical_belief_stop_hold",
                goal_xy=target_goal_xy or start_xy,
                waypoints=macro_wps,
                speed_limit=0.0,
                geom=geom,
                base_obs=base_obs,
                bounds_hw=bounds_hw,
                threats=threats_t,
                confidence=_derive_plan_confidence(
                    base=0.80,
                    waypoints=macro_wps,
                    obstacle_count=len(base_obs) + len(geom.boxes) + len(geom.spheres),
                    peer_count=len(peers),
                    speed_limit=speed_limit,
                    clearance=geom.clearance,
                ),
                ego_id=ego_id,
                ego_priority=ego_priority,
                ego_pos=start_xy,
                ego_vel=ego_vel,
                step_now=step_now,
                peers=peers,
                tamp_planner=tamp_planner,
                claimed_op_id=None,
                claimed_target=target_goal_xy,
                assigned_frontier=None,
                meta=meta,
                workspace=workspace,
            )

        # ── Layer 3: Cooperative Role Deconfliction + Bilevel TAMP + Frontier + Macro/RRT* ──
        claimed_op_id: str | None = None
        claimed_target: tuple[float, float] | None = None
        obs_for_tamp = observation
        raw_ops = meta.get("symbolic_operators")
        if peers and isinstance(raw_ops, Sequence):
            filtered_ops, claimed_op_id, claimed_target = (
                self._multi_agent.assign_roles_and_filter_ops(
                    ego_id=ego_id,
                    ego_pos=start_xy,
                    ego_priority=ego_priority,
                    raw_ops=raw_ops,
                    facts=facts,
                    peers=peers,
                )
            )
            if filtered_ops != list(raw_ops):

                class _RoleObsProxy:
                    def __init__(self, base: Any, f_ops: list[dict[str, Any]]) -> None:
                        self.facts = base.facts
                        self.goals = base.goals
                        self.available_actions = base.available_actions
                        self.actuators = getattr(base, "actuators", ())
                        self.candidate_bindings = getattr(base, "candidate_bindings", ())
                        self.metadata = {**meta, "symbolic_operators": f_ops}

                obs_for_tamp = _RoleObsProxy(observation, filtered_ops)

        obs_proxy, needs_loc = self._resolve_remembered_operators(
            obs_for_tamp,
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
                    if (
                        peers
                        or self._shared_blackboard is not None
                        or "multi_agent_blackboard" in meta
                    ):
                        self._multi_agent.publish_intent(
                            intent=PeerIntentState(
                                agent_id=ego_id,
                                step=step_now,
                                pos=start_xy,
                                vel=ego_vel,
                                priority=ego_priority,
                                claimed_op_id=claimed_op_id,
                                claimed_target=claimed_target,
                            ),
                            shared_blackboard=self._shared_blackboard,
                            meta=meta,
                            workspace=workspace,
                        )
                    sym_eval = _build_plan_evaluation(
                        base=0.82,
                        obstacle_count=len(geom.boxes) + len(geom.spheres),
                        peer_count=len(peers),
                        clearance=geom.clearance,
                        horizon_steps=1,
                        constraints_verified=True,
                        calibration_status="geometric_prior",
                    )
                    return HierarchicalPlanDecision(
                        mode="symbolic_action",
                        branch=str(tamp_cmd.get("branch", "tamp_symbolic_action")),
                        action_id=tamp_cmd["action_id"],
                        params=tamp_cmd.get("params"),
                        confidence=sym_eval.outcome_probability,
                        evaluation=sym_eval,
                    )
                if tamp_cmd["mode"] == "motion_waypoints" and has_continuous_actuators:
                    wps = tuple((float(p[0]), float(p[1])) for p in tamp_cmd["waypoints"])
                    sub_xy = (
                        wps[-1]
                        if len(wps) <= 2
                        else tuple(float(v) for v in tamp_cmd["subgoal_xy"][:2])
                    )
                    return self._finalize_continuous_decision(
                        branch=str(tamp_cmd.get("branch", "tamp_bilevel_rrt_mpc")),
                        goal_xy=(float(sub_xy[0]), float(sub_xy[1])),
                        waypoints=wps,
                        speed_limit=speed_limit,
                        geom=geom,
                        base_obs=base_obs,
                        bounds_hw=bounds_hw,
                        threats=threats_t,
                        confidence=_derive_plan_confidence(
                            base=0.81,
                            waypoints=wps,
                            obstacle_count=len(base_obs) + len(geom.boxes) + len(geom.spheres),
                            peer_count=len(peers),
                            speed_limit=speed_limit,
                            clearance=geom.clearance,
                        ),
                        ego_id=ego_id,
                        ego_priority=ego_priority,
                        ego_pos=start_xy,
                        ego_vel=ego_vel,
                        step_now=step_now,
                        peers=peers,
                        tamp_planner=tamp_planner,
                        claimed_op_id=claimed_op_id,
                        claimed_target=claimed_target or wps[-1],
                        assigned_frontier=None,
                        meta=meta,
                        workspace=workspace,
                    )

            # TAMP could not locate a needed precondition item -> Active Frontier Localization
            if needs_loc and has_continuous_actuators:
                f_res = self._select_frontier_target(
                    start_xy,
                    geom,
                    meta,
                    tamp_planner,
                    ego_id=ego_id,
                    ego_priority=ego_priority,
                    peers=peers,
                )
                if f_res is not None:
                    fxy, fpath = f_res
                    wps_f = tuple((float(p[0]), float(p[1])) for p in fpath)
                    return self._finalize_continuous_decision(
                        branch="hierarchical_frontier_localization",
                        goal_xy=wps_f[-1],
                        waypoints=wps_f,
                        speed_limit=speed_limit,
                        geom=geom,
                        base_obs=base_obs,
                        bounds_hw=bounds_hw,
                        threats=threats_t,
                        confidence=_derive_plan_confidence(
                            base=0.72,
                            waypoints=wps_f,
                            obstacle_count=len(base_obs) + len(geom.boxes) + len(geom.spheres),
                            peer_count=len(peers),
                            speed_limit=speed_limit,
                            clearance=geom.clearance,
                        ),
                        ego_id=ego_id,
                        ego_priority=ego_priority,
                        ego_pos=start_xy,
                        ego_vel=ego_vel,
                        step_now=step_now,
                        peers=peers,
                        tamp_planner=tamp_planner,
                        claimed_op_id=claimed_op_id,
                        claimed_target=fxy,
                        assigned_frontier=fxy,
                        meta=meta,
                        workspace=workspace,
                    )

        # Hybrid Macro Route + Local Obstacle RRT* Composition
        if (
            macro_wps
            and has_continuous_actuators
            and (geom.boxes or geom.spheres or assigned_goal_xy is not None or peers)
        ):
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
                    return self._finalize_continuous_decision(
                        branch="hierarchical_route_rrt_mpc",
                        goal_xy=merged_wps[-1],
                        waypoints=merged_wps,
                        speed_limit=speed_limit,
                        geom=geom,
                        base_obs=base_obs,
                        bounds_hw=bounds_hw,
                        threats=threats_t,
                        confidence=_derive_plan_confidence(
                            base=0.79,
                            waypoints=merged_wps,
                            obstacle_count=len(base_obs) + len(geom.boxes) + len(geom.spheres),
                            peer_count=len(peers),
                            speed_limit=speed_limit,
                            clearance=geom.clearance,
                        ),
                        ego_id=ego_id,
                        ego_priority=ego_priority,
                        ego_pos=start_xy,
                        ego_vel=ego_vel,
                        step_now=step_now,
                        peers=peers,
                        tamp_planner=tamp_planner,
                        claimed_op_id=claimed_op_id,
                        claimed_target=merged_wps[-1],
                        assigned_frontier=None,
                        meta=meta,
                        workspace=workspace,
                    )

        # Layer 1 goal, speed_limit, or multi-agent peer corridor constraint passed down.
        # With no target goal the constraint degenerates to a hold at start_xy.
        eff_goal = target_goal_xy or start_xy
        if (assigned_goal_xy is not None or speed_limit is not None or peers) and (
            has_continuous_actuators
        ):
            return self._finalize_continuous_decision(
                branch="hierarchical_multiagent_mpc" if peers else "hierarchical_constrained_mpc",
                goal_xy=eff_goal,
                waypoints=macro_wps,
                speed_limit=speed_limit,
                geom=geom,
                base_obs=base_obs,
                bounds_hw=bounds_hw,
                threats=threats_t,
                confidence=_derive_plan_confidence(
                    base=0.78,
                    waypoints=macro_wps,
                    obstacle_count=len(base_obs) + len(geom.boxes) + len(geom.spheres),
                    peer_count=len(peers),
                    speed_limit=speed_limit,
                    clearance=geom.clearance,
                ),
                ego_id=ego_id,
                ego_priority=ego_priority,
                ego_pos=start_xy,
                ego_vel=ego_vel,
                step_now=step_now,
                peers=peers,
                tamp_planner=tamp_planner,
                claimed_op_id=claimed_op_id,
                claimed_target=eff_goal,
                assigned_frontier=None,
                meta=meta,
                workspace=workspace,
            )

        return None


__all__ = ["HierarchicalPlanDecision", "HierarchicalPlannerCoordinator"]

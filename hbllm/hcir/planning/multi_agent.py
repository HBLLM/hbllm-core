"""Domain-blind peer & cooperative multi-agent coordination primitives.

Provides three domain-agnostic mechanisms that plug into ``HierarchicalPlannerCoordinator``:
1. Space-time corridor reservation & conflict-based yielding / RRT* detouring
   for narrow doorways and intersections across peer agents.
2. Exclusive symbolic claim/lease deconfliction & parallel role/frontier allocation
   (using Hungarian linear sum assignment) so teammates divide rooms and prerequisites
   instead of chasing identical targets.
3. Optional transactional HCIR ``workspace.commit_operations`` intent publication and
   shared ``MultiAgentBlackboard`` synchronization.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from hbllm.hcir.planning.tamp_rrt import BilevelTAMPPlanner, ContinuousWorkspaceGeometry

logger = logging.getLogger(__name__)


@dataclass
class PeerIntentState:
    """Published intent, near-term trajectory reservation, and exclusive claim of one agent."""

    agent_id: str
    step: int = 0
    pos: tuple[float, float] = (0.0, 0.0)
    vel: tuple[float, float] = (0.0, 0.0)
    priority: int = 0  # Lower integer = higher priority (passes first in narrow bottlenecks)
    radius: float = 0.75
    waypoints: tuple[tuple[float, float], ...] = ()
    claimed_op_id: str | None = None
    claimed_target: tuple[float, float] | None = None
    assigned_frontier: tuple[float, float] | None = None
    ttl: int = 6

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> PeerIntentState | None:
        aid = raw.get("agent_id")
        if aid is None:
            return None
        rp = raw.get("pos") or (0.0, 0.0)
        rv = raw.get("vel") or (0.0, 0.0)
        raw_wps = raw.get("waypoints") or ()
        wps = tuple(
            (float(pt[0]), float(pt[1]))
            for pt in raw_wps
            if isinstance(pt, Sequence) and len(pt) >= 2
        )
        raw_ct = raw.get("claimed_target")
        ct = (
            (float(raw_ct[0]), float(raw_ct[1]))
            if isinstance(raw_ct, Sequence) and len(raw_ct) >= 2
            else None
        )
        raw_af = raw.get("assigned_frontier")
        af = (
            (float(raw_af[0]), float(raw_af[1]))
            if isinstance(raw_af, Sequence) and len(raw_af) >= 2
            else None
        )
        return cls(
            agent_id=str(aid),
            step=int(raw.get("step", 0)),
            pos=(float(rp[0]), float(rp[1])),
            vel=(float(rv[0]), float(rv[1])),
            priority=int(raw.get("priority", 0)),
            radius=float(raw.get("radius", 0.75)),
            waypoints=wps,
            claimed_op_id=str(raw["claimed_op_id"]) if raw.get("claimed_op_id") else None,
            claimed_target=ct,
            assigned_frontier=af,
            ttl=int(raw.get("ttl", 6)),
        )


@dataclass
class MultiAgentBlackboard:
    """In-memory peer intent & lease board shared by multiple engine instances."""

    intents: dict[str, PeerIntentState] = field(default_factory=dict)

    def clear(self) -> None:
        self.intents.clear()

    def publish(self, intent: PeerIntentState) -> None:
        self.intents[intent.agent_id] = intent

    def peers_for(self, ego_id: str, *, current_step: int | None = None) -> list[PeerIntentState]:
        out: list[PeerIntentState] = []
        for aid, st in self.intents.items():
            if aid == ego_id:
                continue
            if current_step is not None and (current_step - st.step) > st.ttl:
                continue
            out.append(st)
        return out


@dataclass(frozen=True)
class DeconflictionResult:
    """Outcome of space-time corridor & intent deconfliction for ego."""

    geometry: ContinuousWorkspaceGeometry
    waypoints: tuple[tuple[float, float], ...]
    threats: tuple[tuple[float, float, float, float, float], ...]
    goal_override: tuple[float, float] | None = None
    speed_limit: float | None = None
    yielding: bool = False


def _point_to_segment_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-8:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _agent_rank(agent_id: str, priority: int) -> tuple[int, str]:
    # Lower tuple = higher priority
    return (int(priority), str(agent_id))


class MultiAgentCoordinator:
    """Coordinates multiple peer engines cleanly without domain-specific heuristics."""

    def collect_peers(
        self,
        ego_id: str,
        meta: Mapping[str, Any],
        *,
        current_step: int | None = None,
        shared_blackboard: MultiAgentBlackboard | None = None,
    ) -> list[PeerIntentState]:
        """Gather active teammate intents from metadata and optional shared blackboard."""
        merged: dict[str, PeerIntentState] = {}

        bb = meta.get("multi_agent_blackboard")
        if isinstance(bb, MultiAgentBlackboard):
            for st in bb.peers_for(ego_id, current_step=current_step):
                merged[st.agent_id] = st
        if shared_blackboard is not None:
            for st in shared_blackboard.peers_for(ego_id, current_step=current_step):
                merged[st.agent_id] = st

        for key in ("peer_intents", "peer_agents"):
            raw = meta.get(key)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                for item in raw:
                    if isinstance(item, Mapping):
                        st_meta = PeerIntentState.from_mapping(item)
                        if st_meta is not None and st_meta.agent_id != ego_id:
                            merged[st_meta.agent_id] = st_meta
        return sorted(merged.values(), key=lambda p: p.agent_id)

    def assign_roles_and_filter_ops(
        self,
        *,
        ego_id: str,
        ego_pos: tuple[float, float],
        ego_priority: int,
        raw_ops: Sequence[Mapping[str, Any]],
        facts: Mapping[str, Any],
        peers: Sequence[PeerIntentState],
    ) -> tuple[list[dict[str, Any]], str | None, tuple[float, float] | None]:
        """Deconflict exclusive symbolic operators across peers via cost-minimal matching.

        Returns ``(filtered_ops, chosen_op_id, chosen_anchor_xy)``.
        """
        if not raw_ops:
            return [], None, None

        # Collect active claims held by higher-priority or non-yielding peers
        claimed_by_peer: dict[str, PeerIntentState] = {}
        for p in peers:
            if p.claimed_op_id:
                prev = claimed_by_peer.get(p.claimed_op_id)
                if prev is None or _agent_rank(p.agent_id, p.priority) < _agent_rank(
                    prev.agent_id, prev.priority
                ):
                    claimed_by_peer[p.claimed_op_id] = p

        # Partition ops into exclusive ready located candidates vs others
        ready_exclusive: list[dict[str, Any]] = []
        non_exclusive: list[dict[str, Any]] = []
        for item in raw_ops:
            if not isinstance(item, Mapping):
                continue
            op_copy = dict(item)
            pre = op_copy.get("preconditions") or {}
            eff = op_copy.get("effects") or {}
            pre_met = all(facts.get(k) == v for k, v in pre.items())
            eff_done = bool(eff) and all(facts.get(k) == v for k, v in eff.items())
            is_excl = bool(op_copy.get("exclusive", True))
            anc = op_copy.get("anchor_xy")
            if is_excl and pre_met and not eff_done and isinstance(anc, Sequence) and len(anc) >= 2:
                ready_exclusive.append(op_copy)
            else:
                non_exclusive.append(op_copy)

        if not ready_exclusive or not peers:
            chosen_id = str(ready_exclusive[0].get("op_id", "")) if ready_exclusive else None
            chosen_anc = (
                (
                    float(ready_exclusive[0]["anchor_xy"][0]),
                    float(ready_exclusive[0]["anchor_xy"][1]),
                )
                if ready_exclusive and isinstance(ready_exclusive[0].get("anchor_xy"), Sequence)
                else None
            )
            return [*ready_exclusive, *non_exclusive], chosen_id, chosen_anc

        # Optimal Hungarian assignment over active team agents x ready exclusive operators
        all_agents = [(ego_id, ego_pos, ego_priority)] + [
            (p.agent_id, p.pos, p.priority) for p in peers
        ]
        all_agents.sort(key=lambda a: _agent_rank(a[0], a[2]))
        ego_row = next(i for i, a in enumerate(all_agents) if a[0] == ego_id)

        n_a = len(all_agents)
        n_o = len(ready_exclusive)
        cost = np.zeros((n_a, n_o), dtype=float)
        for ai, (aid, apos, aprio) in enumerate(all_agents):
            for oi, op in enumerate(ready_exclusive):
                anc = op["anchor_xy"]
                d = math.hypot(float(anc[0]) - apos[0], float(anc[1]) - apos[1])
                op_id = str(op.get("op_id", ""))
                # Mild stickiness bonus if this agent already claimed the op
                claimer = claimed_by_peer.get(op_id)
                sticky = (
                    -1.5
                    if (claimer is not None and claimer.agent_id == aid)
                    else (1.5 if claimer is not None else 0.0)
                )
                cost[ai, oi] = d + sticky + 0.01 * aprio

        row_ind, col_ind = linear_sum_assignment(cost)
        assigned_to_ego: set[str] = set()
        assigned_to_peers: set[str] = set()
        chosen_id = None
        chosen_anc = None
        for r, c in zip(row_ind, col_ind, strict=True):
            op_id = str(ready_exclusive[c].get("op_id", ""))
            if int(r) == ego_row:
                assigned_to_ego.add(op_id)
                chosen_id = op_id or None
                anc = ready_exclusive[c]["anchor_xy"]
                chosen_anc = (float(anc[0]), float(anc[1]))
            else:
                assigned_to_peers.add(op_id)

        # Keep ego's assigned op + any op not claimed/assigned exclusively to a teammate
        filtered: list[dict[str, Any]] = []
        for op in ready_exclusive:
            oid = str(op.get("op_id", ""))
            if oid in assigned_to_ego or oid not in assigned_to_peers:
                filtered.append(op)
        if not filtered:
            filtered = list(ready_exclusive)
        return [*filtered, *non_exclusive], chosen_id, chosen_anc

    def select_peer_deconflicted_frontier(
        self,
        *,
        ego_id: str,
        ego_pos: tuple[float, float],
        ego_priority: int,
        frontiers: Sequence[tuple[float, float]],
        peers: Sequence[PeerIntentState],
    ) -> list[tuple[float, float]]:
        """Order frontiers so agents split unvisited regions without duplicating sweeps."""
        peer_frontiers = [
            p.assigned_frontier or p.claimed_target
            for p in peers
            if _agent_rank(p.agent_id, p.priority) < _agent_rank(ego_id, ego_priority)
            and (p.assigned_frontier is not None or p.claimed_target is not None)
        ]

        def _score(fxy: tuple[float, float]) -> float:
            d_ego = math.hypot(fxy[0] - ego_pos[0], fxy[1] - ego_pos[1])
            peer_penalty = 0.0
            for pf in peer_frontiers:
                if pf is None:
                    continue
                if math.hypot(fxy[0] - pf[0], fxy[1] - pf[1]) < 2.2:
                    peer_penalty += 18.0
            return d_ego + peer_penalty

        return sorted(frontiers, key=_score)

    @staticmethod
    def _find_yield_pocket(
        ego_pos: tuple[float, float],
        peer_pos: tuple[float, float],
        peer_next: tuple[float, float],
        geom: ContinuousWorkspaceGeometry,
        clearance_rad: float,
    ) -> tuple[float, float] | None:
        """Find a collision-free off-corridor staging pocket perpendicular to peer's path."""
        dx = peer_next[0] - peer_pos[0]
        dy = peer_next[1] - peer_pos[1]
        norm = math.hypot(dx, dy)
        if norm < 1e-4:
            dx, dy, norm = ego_pos[0] - peer_pos[0], ego_pos[1] - peer_pos[1], 1.0
            norm = max(1e-4, math.hypot(dx, dy))
        ux, uy = dx / norm, dy / norm
        # Perpendicular vectors + backward escape directions
        dirs = [
            (-uy, ux),
            (uy, -ux),
            (-ux, -uy),
            (-uy * 0.7 - ux * 0.7, ux * 0.7 - uy * 0.7),
            (uy * 0.7 - ux * 0.7, -ux * 0.7 - uy * 0.7),
        ]
        x0, y0, x1, y1 = geom.bounds_xy
        best: tuple[float, tuple[float, float]] | None = None
        for dist in (1.4, 2.0, 2.8):
            for rx, ry in dirs:
                cx = max(x0 + 0.4, min(x1 - 0.4, ego_pos[0] + dist * rx))
                cy = max(y0 + 0.4, min(y1 - 0.4, ego_pos[1] + dist * ry))
                if not geom.point_free(cx, cy, clearance=0.25):
                    continue
                d_line = _point_to_segment_dist(
                    cx, cy, peer_pos[0], peer_pos[1], peer_next[0], peer_next[1]
                )
                if d_line >= clearance_rad + 0.35:
                    score = dist - 0.5 * d_line
                    if best is None or score < best[0]:
                        best = (score, (round(cx, 3), round(cy, 3)))
        return best[1] if best is not None else None

    def deconflict_corridor(
        self,
        *,
        ego_id: str,
        ego_priority: int,
        ego_pos: tuple[float, float],
        ego_goal_xy: tuple[float, float] | None,
        ego_waypoints: Sequence[tuple[float, float]],
        geom: ContinuousWorkspaceGeometry,
        base_threats: Sequence[tuple[float, float, float, float, float]],
        peers: Sequence[PeerIntentState],
        tamp_planner: BilevelTAMPPlanner,
    ) -> DeconflictionResult:
        """Resolve narrow-corridor conflicts against higher-priority teammates' reservations."""
        threats = list(base_threats)
        extra_spheres = list(geom.spheres)
        wps = tuple(ego_waypoints)
        ego_rk = _agent_rank(ego_id, ego_priority)

        blocking_peer: PeerIntentState | None = None
        blocking_target: tuple[float, float] = ego_pos

        for p in peers:
            # Always register teammate's current state + velocity as dynamic threat cone
            rad = max(0.55, p.radius)
            threats.append((p.pos[0], p.pos[1], p.vel[0], p.vel[1], rad))
            p_rk = _agent_rank(p.agent_id, p.priority)
            if p_rk >= ego_rk:
                continue

            # Higher-priority teammate reserves short-horizon corridor points
            res_pts = [p.pos, *list(p.waypoints[:3])]
            for rp in res_pts:
                d_to_ego = math.hypot(rp[0] - ego_pos[0], rp[1] - ego_pos[1])
                if d_to_ego <= 4.5:
                    extra_spheres.append((rp[0], rp[1], rad + 0.25))

            if len(res_pts) >= 2:
                p_next = res_pts[1]
            elif math.hypot(p.vel[0], p.vel[1]) > 0.05:
                p_next = (p.pos[0] + 2.5 * p.vel[0], p.pos[1] + 2.5 * p.vel[1])
            else:
                p_next = p.pos

            d_sep = math.hypot(p.pos[0] - ego_pos[0], p.pos[1] - ego_pos[1])
            d_corr = _point_to_segment_dist(
                ego_pos[0], ego_pos[1], p.pos[0], p.pos[1], p_next[0], p_next[1]
            )
            on_collision_course = d_sep <= 3.6 and (
                d_corr <= rad + 0.9
                or any(
                    _point_to_segment_dist(w[0], w[1], p.pos[0], p.pos[1], p_next[0], p_next[1])
                    <= rad + 0.7
                    for w in (wps[:3] if wps else ((ego_goal_xy,) if ego_goal_xy else ()))
                )
            )
            if on_collision_course and blocking_peer is None:
                blocking_peer = p
                blocking_target = p_next

        adj_geom = (
            ContinuousWorkspaceGeometry(
                bounds_xy=geom.bounds_xy,
                spheres=tuple(extra_spheres),
                boxes=geom.boxes,
                clearance=geom.clearance,
            )
            if len(extra_spheres) != len(geom.spheres)
            else geom
        )

        # If higher-priority teammate conflicts with ego's corridor, detour around or yield to pocket
        if blocking_peer is not None:
            target = ego_goal_xy or (wps[-1] if wps else None)
            if target is not None:
                detour = tamp_planner.rrt.plan(
                    ego_pos, target, adj_geom, max_iters=220, step_size=1.4, goal_tol=0.9
                )
                if detour and len(detour) >= 2:
                    return DeconflictionResult(
                        geometry=adj_geom,
                        waypoints=tuple(detour),
                        threats=tuple(threats),
                        yielding=False,
                    )
            pocket = self._find_yield_pocket(
                ego_pos,
                blocking_peer.pos,
                blocking_target,
                geom,
                max(0.65, blocking_peer.radius),
            )
            if pocket is not None:
                return DeconflictionResult(
                    geometry=geom,
                    waypoints=(ego_pos, pocket),
                    threats=tuple(threats),
                    goal_override=pocket,
                    yielding=True,
                )
            return DeconflictionResult(
                geometry=adj_geom,
                waypoints=wps,
                threats=tuple(threats),
                speed_limit=0.0,
                yielding=True,
            )

        return DeconflictionResult(
            geometry=adj_geom,
            waypoints=wps,
            threats=tuple(threats),
            yielding=False,
        )

    @staticmethod
    def publish_intent(
        *,
        intent: PeerIntentState,
        shared_blackboard: MultiAgentBlackboard | None = None,
        meta: Mapping[str, Any] | None = None,
        workspace: Any | None = None,
    ) -> None:
        """Publish intent to shared blackboard and optionally commit HCIR ConceptNode."""
        if shared_blackboard is not None:
            shared_blackboard.publish(intent)
        if meta is not None:
            bb = meta.get("multi_agent_blackboard")
            if isinstance(bb, MultiAgentBlackboard):
                bb.publish(intent)
        if workspace is not None and hasattr(workspace, "commit_operations"):
            node_id = f"peer_intent_{intent.agent_id}"
            try:
                from hbllm.hcir.nodes import ConceptNode
                from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                from hbllm.hcir.types import Scope

                node = ConceptNode(
                    id=node_id,
                    label=node_id,
                    scope=Scope(tenant_id=getattr(workspace, "tenant_id", None) or "default"),
                    properties={
                        "agent_id": intent.agent_id,
                        "step": intent.step,
                        "pos": list(intent.pos),
                        "priority": intent.priority,
                        "claimed_op_id": intent.claimed_op_id,
                        "waypoints": [list(pt) for pt in intent.waypoints[:4]],
                    },
                )
                workspace.commit_operations(
                    [
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=node.id,
                            node_data=node.model_dump(),
                        )
                    ],
                    author="multi_agent_coordinator",
                )
            except Exception as exc:
                logger.warning("Failed to commit peer intent %s: %s", node_id, exc)
                return


__all__ = [
    "DeconflictionResult",
    "MultiAgentBlackboard",
    "MultiAgentCoordinator",
    "PeerIntentState",
]

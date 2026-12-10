"""Composable domain-blind planning primitives and coordinated motor synergies.

Follows a two-tier control model:
- Tier 1 (Primitives / "fingers"): small, single-purpose pure functions for cycle
  detection, geodesic pathfinding, target ranking, frontier escape, and safety gating.
- Tier 2 (Synergies / "hand grasp"): group coordinators that bind multiple primitives
  into cohesive multi-step Option trajectories (`approach_and_probe`, `escape_frontier`,
  `stochastic_belief_select`, `ranked_safe_fallback`).
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

try:
    import hbllm_simulation_engine as _sim_engine_rs

    _RUST_FRONTIER_FN = getattr(_sim_engine_rs, "search_frontier_bfs", None)
    _RUST_GEODESIC_FN = getattr(_sim_engine_rs, "search_geodesic_reach", None)
    _RUST_MULTI_STEP_FN = getattr(_sim_engine_rs, "search_multi_step_rules", None)
    _RUST_TRANSITION_GRAPH_CLS = getattr(_sim_engine_rs, "NativeTransitionGraph", None)
except Exception:  # pragma: no cover - native crate optional
    _RUST_FRONTIER_FN = None
    _RUST_GEODESIC_FN = None
    _RUST_MULTI_STEP_FN = None
    _RUST_TRANSITION_GRAPH_CLS = None

PlanHop = tuple[str | int, dict[str, Any] | None, str]
MoveAct = tuple[str | int, dict[str, Any] | None, tuple[int, int]]


class EdgeLike(Protocol):
    """Structural protocol for transition graph edges."""

    @property
    def next_sig(self) -> bytes: ...

    @property
    def changed_count(self) -> int: ...

    @property
    def is_failure(self) -> bool: ...


# ---------------------------------------------------------------------------
# Tier 1: Small, single-purpose planning primitives
# ---------------------------------------------------------------------------


def compute_motion_stride(move_acts: Sequence[MoveAct]) -> int:
    """Return the minimal positive axial step stride (>= 1), ignoring diagonal outlier jumps."""
    axial = [abs(dr) + abs(dc) for _, _, (dr, dc) in move_acts if (dr == 0) != (dc == 0)]
    return max(1, min(axial)) if axial else 1


def is_axial_adjacent(pos: tuple[int, int], target: tuple[int, int], stride: int) -> bool:
    """Return True if `pos` is aligned horizontally/vertically within `1..stride` of `target`."""
    dr = abs(pos[0] - target[0])
    dc = abs(pos[1] - target[1])
    return (dr == 0 and 1 <= dc <= stride) or (dc == 0 and 1 <= dr <= stride)


def extract_entity_cells(ent_obj: Mapping[str, Any]) -> set[tuple[int, int]]:
    """Return the canonical centroid anchor cell for pursuit/hazard gating, with `cells` fallback."""
    pos = ent_obj.get("pos")
    if isinstance(pos, (list, tuple)) and len(pos) == 2:
        return {(int(pos[0]), int(pos[1]))}
    raw = ent_obj.get("cells") or ()
    return {(int(pt[0]), int(pt[1])) for pt in raw if len(pt) == 2}


def extract_entity_footprint(ent_obj: Mapping[str, Any]) -> set[tuple[int, int]]:
    """Return all covered cells for an entity descriptor, falling back to its centroid anchor."""
    raw = ent_obj.get("cells") or ()
    cells = {
        (int(pt[0]), int(pt[1])) for pt in raw if isinstance(pt, (list, tuple)) and len(pt) == 2
    }
    if cells:
        return cells
    return extract_entity_cells(ent_obj)


def is_entity_of_kind(
    ent_obj: Mapping[str, Any],
    features: set[int],
    shapes: set[tuple[int, int]],
) -> bool:
    """Return True if an entity matches any classified feature or multi-cell shape."""
    ef = int(ent_obj.get("feat", -1))
    if ef in features:
        return True
    sz = int(ent_obj.get("size", 1))
    if sz < 2:
        return False
    raw_shp = ent_obj.get("shape")
    if isinstance(raw_shp, (list, tuple)) and len(raw_shp) == 2:
        return (int(raw_shp[0]), int(raw_shp[1])) in shapes
    return False


def detect_oscillating_partial_step(
    *,
    transition_graph: Mapping[bytes, Mapping[tuple[str | int, str], EdgeLike]],
    episode_trajectory: Sequence[tuple[Any, ...]],
    state_visit_counts: Mapping[bytes, int],
    start_sig: bytes,
    action_id: str | int,
    param_key: str,
    reaches_top_goal: bool,
    motion_vectors: Mapping[tuple[str | int, str], tuple[int, int]] | None = None,
) -> bool:
    """Reject non-terminal partial/subgoal transitions that ping-pong over visited states."""
    if reaches_top_goal:
        return False
    if motion_vectors is not None and episode_trajectory:
        vec = motion_vectors.get((action_id, param_key))
        last_t = episode_trajectory[-1]
        prev_vec = motion_vectors.get((last_t[1], last_t[2]))
        if (
            vec is not None
            and prev_vec is not None
            and (vec[0] + prev_vec[0] == 0 and vec[1] + prev_vec[1] == 0)
        ):
            recent_xy = [
                (t[6].get("ego_r"), t[6].get("ego_c"))
                for t in episode_trajectory[-6:]
                if len(t) > 6 and isinstance(t[6], Mapping) and "ego_r" in t[6]
            ]
            if len(recent_xy) >= 3 and len(set(recent_xy)) <= 2:
                return True
            last_snap = last_t[6] if len(last_t) > 6 and isinstance(last_t[6], Mapping) else {}
            if last_snap.get("sep_count") is not None:
                recent_no_unlock = all(
                    (t[6].get("sep_count") == last_snap.get("sep_count"))
                    for t in episode_trajectory[-3:]
                    if len(t) > 6 and isinstance(t[6], Mapping)
                )
                if recent_no_unlock and len(recent_xy) >= 4 and len(set(recent_xy[-4:])) <= 3:
                    return True
    if not transition_graph:
        return False
    edge = transition_graph.get(start_sig, {}).get((action_id, param_key))
    if edge is None:
        return False
    if edge.next_sig == start_sig or edge.changed_count == 0:
        return True
    if not episode_trajectory:
        return False
    prev_traj_sig = episode_trajectory[-1][0]
    recent_sigs = [t[0] for t in episode_trajectory[-6:]]
    if edge.next_sig == prev_traj_sig and (
        state_visit_counts.get(edge.next_sig, 0) >= 2
        or (len(recent_sigs) >= 3 and len(set(recent_sigs[-4:])) <= 2)
    ):
        return True
    if (
        len(recent_sigs) >= 4
        and state_visit_counts.get(edge.next_sig, 0) >= 3
        and edge.next_sig in recent_sigs
    ):
        return True
    return False


def compute_corner_step_penalty(
    target_pos: tuple[int, int],
    vec: tuple[int, int],
    obstacles: set[tuple[int, int]],
) -> int:
    """Penalize stepping into a target that backs immediately into walls or pinned corners."""
    dr, dc = vec
    far = (target_pos[0] + dr, target_pos[1] + dc)
    far2 = (far[0] + dr, far[1] + dc)
    if far in obstacles:
        return 80
    has_wall_pair = ((far[0] - 1, far[1]) in obstacles or (far[0] + 1, far[1]) in obstacles) and (
        (far[0], far[1] - 1) in obstacles or (far[0], far[1] + 1) in obstacles
    )
    if far2 in obstacles or has_wall_pair:
        return 60
    return 1


def find_unprobed_adjacent_action(
    *,
    entities: Sequence[Mapping[str, Any]],
    ego: tuple[int, int],
    step_stride: int,
    non_motion: Sequence[tuple[str | int, dict[str, Any] | None]],
    fatal_features: set[int],
    terminal_success_features: set[int],
    sep_count: int,
    entity_probe_done: set[tuple[tuple[int, int], int]],
    probed_entity_actions: Mapping[tuple[tuple[int, int], int], set[tuple[str | int, str]]],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
    moving_features: set[int] | None = None,
) -> PlanHop | None:
    """Return a single probe hop when `ego` is adjacent to an un-probed reachable entity."""
    mr, mc = ego
    m_feats = moving_features or set()
    adj_entities = [
        e
        for e in entities
        if int(e.get("feat", -1)) not in fatal_features
        and int(e.get("feat", -1)) not in m_feats
        and is_axial_adjacent((mr, mc), (int(e["pos"][0]), int(e["pos"][1])), step_stride)
    ]
    adj_entities.sort(
        key=lambda e: (
            0 if int(e.get("feat", -1)) in terminal_success_features else 1,
            0 if (sep_count > 0 and e.get("paired")) else 1,
            0 if int(e.get("count", 0)) == 1 else 1,
        )
    )
    for ent in adj_entities:
        epos = (int(ent["pos"][0]), int(ent["pos"][1]))
        ef = int(ent["feat"])
        if (epos, ef) in entity_probe_done:
            continue
        probed = probed_entity_actions.get((epos, ef), set())
        for nm_aid, nm_prm in non_motion:
            nm_key = (nm_aid, param_key_fn(nm_prm))
            if nm_key not in probed:
                return (nm_aid, nm_prm, "probe_entity_adj")
    return None


def rank_pursuit_targets(
    *,
    entities: Sequence[Mapping[str, Any]],
    move_acts: Sequence[MoveAct],
    non_motion: Sequence[tuple[str | int, dict[str, Any] | None]],
    fatal_features: set[int],
    fatal_shapes: set[tuple[int, int]],
    terminal_success_features: set[int],
    terminal_success_shapes: set[tuple[int, int]],
    fatal_positions: set[tuple[int, int]],
    step_blocked_targets: set[tuple[tuple[int, int], int]],
    entity_probe_done: set[tuple[tuple[int, int], int]],
    probed_entity_actions: Mapping[tuple[tuple[int, int], int], set[tuple[str | int, str]]],
    separated_features: set[int],
    coupled_features: set[int],
    sep_count: int,
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
    moving_features: set[int] | None = None,
    feature_risk_fn: Callable[[int], float] | None = None,
    feature_goal_fn: Callable[[int], float] | None = None,
    hard_fatal_features: set[int] | None = None,
    feature_priority_boosts: Mapping[int, int] | None = None,
    obstacles: set[tuple[int, int]] | None = None,
    newly_unlocked_features: set[int] | None = None,
    cut_set_cells: set[tuple[int, int]] | None = None,
    ego_pos: tuple[int, int] | None = None,
    repeatable_visits: Mapping[tuple[tuple[int, int], int], int] | None = None,
    max_repeatable_visits: int = 4,
) -> tuple[list[tuple[tuple[int, ...], Mapping[str, Any]]], set[tuple[int, int]]]:
    """Rank reachable candidate target entities by Spelke priors, Dirichlet risk, and novelty."""
    hard_fatal = hard_fatal_features if hard_fatal_features is not None else fatal_features
    fatal_cells: set[tuple[int, int]] = set(fatal_positions)
    for ent in entities:
        if not ent.get("reachable") and int(ent.get("feat", -1)) >= 0:
            separated_features.add(int(ent["feat"]))
        if is_entity_of_kind(ent, hard_fatal, fatal_shapes) or is_entity_of_kind(
            ent, fatal_features, fatal_shapes
        ):
            fatal_cells.update(extract_entity_footprint(ent))

    def _collect(allow_soft_suspects: bool) -> list[tuple[tuple[int, ...], Mapping[str, Any]]]:
        out: list[tuple[tuple[int, ...], Mapping[str, Any]]] = []
        for ent in entities:
            if not ent.get("reachable"):
                continue
            if is_entity_of_kind(ent, hard_fatal, fatal_shapes):
                continue
            is_soft_fatal = is_entity_of_kind(ent, fatal_features, fatal_shapes)
            if is_soft_fatal and not allow_soft_suspects:
                continue
            epos = (int(ent["pos"][0]), int(ent["pos"][1]))
            ef = int(ent.get("feat", -1))
            ent_c = extract_entity_footprint(ent)
            if epos in fatal_positions or (ent_c and ent_c.issubset(fatal_positions)):
                continue
            step_blocked = (epos, ef) in step_blocked_targets
            probed = probed_entity_actions.get((epos, ef), set())
            unprobed_nm = (epos, ef) not in entity_probe_done and any(
                (nm_aid, param_key_fn(nm_prm)) not in probed for nm_aid, nm_prm in non_motion
            )
            already_stepped = any((aid, param_key_fn(prm)) in probed for aid, prm, _ in move_acts)
            is_goal = is_entity_of_kind(ent, terminal_success_features, terminal_success_shapes)
            rep_cnt = (
                int(repeatable_visits.get((epos, ef), 0)) if repeatable_visits is not None else 0
            )
            can_repeat = (
                repeatable_visits is not None
                and (epos, ef) in repeatable_visits
                and rep_cnt < max_repeatable_visits
                and (ego_pos is None or epos != ego_pos)
            )
            if step_blocked and not unprobed_nm:
                continue
            if already_stepped and not unprobed_nm and not is_goal and not can_repeat:
                continue
            if ef in coupled_features and any(
                int(o.get("feat", -1)) != ef and int(o.get("count", 0)) == 1 and o.get("reachable")
                for o in entities
            ):
                continue
            raw_gd = ent.get("geo_dist")
            is_moving = bool(moving_features and ef in moving_features)
            if (
                is_moving
                and not is_goal
                and any(
                    e2.get("reachable")
                    and int(e2.get("feat", -1)) not in (moving_features or set())
                    for e2 in entities
                )
            ):
                continue
            risk_q = int(round(100.0 * feature_risk_fn(ef))) if feature_risk_fn is not None else 0
            goal_q = int(round(100.0 * feature_goal_fn(ef))) if feature_goal_fn is not None else 0
            causal_boost = (
                int(feature_priority_boosts.get(ef, 10))
                if feature_priority_boosts is not None
                else 10
            )
            ent_size = int(ent.get("size", 1))
            ent_count = int(ent.get("count", 0))
            is_compact_singleton = ent_count == 1 and ent_size == 1
            if cut_set_cells is not None:
                is_wall_gate = epos in cut_set_cells
            else:
                is_wall_gate = False
                if sep_count > 0 and obstacles is not None and ent_size == 1:
                    r_e, c_e = epos
                    is_wall_gate = (
                        (r_e - 1, c_e) in obstacles and (r_e + 1, c_e) in obstacles
                    ) or ((r_e, c_e - 1) in obstacles and (r_e, c_e + 1) in obstacles)
            pri = (
                2 if is_soft_fatal else (0 if (is_goal or goal_q >= 45) else 1),
                1 if is_moving else 0,
                causal_boost,
                risk_q,
                0 if is_compact_singleton else (1 if ent_count == 1 else 2),
                0 if (is_wall_gate and not step_blocked) else 1,
                0 if (newly_unlocked_features and ef in newly_unlocked_features) else 1,
                0 if not step_blocked else 1,
                1 if (already_stepped and can_repeat) else 0,
                int(raw_gd if raw_gd is not None else 999),
            )
            out.append((pri, ent))
        return out

    candidates = _collect(allow_soft_suspects=False)
    if not candidates and fatal_features != hard_fatal:
        candidates = _collect(allow_soft_suspects=True)

    candidates.sort(key=lambda item: item[0])
    return candidates, fatal_cells


def plan_geodesic_reach(
    *,
    start: tuple[int, int],
    target_pos: tuple[int, int],
    target_feat: int,
    target_cells: set[tuple[int, int]],
    shape: tuple[int, int],
    move_acts: Sequence[MoveAct],
    obstacles: set[tuple[int, int]],
    fatal_cells: set[tuple[int, int]],
    other_entities: set[tuple[int, int]],
    dir_blocked_targets: set[tuple[tuple[int, int], int, tuple[int, int]]],
    first_step_blocked_fn: Callable[[str | int, dict[str, Any] | None], bool],
    adj_only: bool,
    step_stride: int,
    max_expansions: int = 2400,
    use_native: bool = True,
    slip_risk_cells: set[tuple[int, int]] | None = None,
    slip_risk_penalty: int = 80,
) -> list[PlanHop] | None:
    """Compute a clean geometric shortest-path reach without banning valid corridor turns."""
    H, W = shape
    if use_native and not slip_risk_cells and _RUST_GEODESIC_FN is not None and H > 0 and W > 0:
        sr, sc = start
        if 0 <= sr < H and 0 <= sc < W:
            obs_flat = [False] * (H * W)
            for rr, cc in obstacles:
                if 0 <= rr < H and 0 <= cc < W:
                    obs_flat[rr * W + cc] = True
            for rr, cc in fatal_cells:
                if 0 <= rr < H and 0 <= cc < W:
                    obs_flat[rr * W + cc] = True
            ent_flat = [False] * (H * W)
            for rr, cc in other_entities:
                if 0 <= rr < H and 0 <= cc < W:
                    ent_flat[rr * W + cc] = True
            acts_in: list[tuple[int, int, bool]] = []
            for aid, prm, (dr, dc) in move_acts:
                f_blk = bool(first_step_blocked_fn(aid, prm))
                if f_blk and (sr + dr, sc + dc) in target_cells:
                    dir_blocked_targets.add((target_pos, target_feat, (dr, dc)))
                acts_in.append((int(dr), int(dc), f_blk))
            dir_blk_vecs = [
                (int(v[0]), int(v[1]))
                for (tp, tf, v) in dir_blocked_targets
                if tp == target_pos and tf == target_feat
            ]
            t_cells = [(int(r), int(c)) for (r, c) in target_cells if 0 <= r < H and 0 <= c < W]
            act_idxs = _RUST_GEODESIC_FN(
                H,
                W,
                int(sr),
                int(sc),
                int(target_pos[0]),
                int(target_pos[1]),
                t_cells,
                obs_flat,
                ent_flat,
                acts_in,
                dir_blk_vecs,
                bool(adj_only),
                int(step_stride),
                int(max_expansions),
            )
            if act_idxs is None:
                return None
            return [(move_acts[i][0], move_acts[i][1], "pursuit_hop") for i in act_idxs]

    pq: list[tuple[int, int, tuple[int, int], list[PlanHop]]] = [(0, 0, start, [])]
    best_cost: dict[tuple[int, int], int] = {start: 0}
    ctr = 0
    while pq and len(best_cost) < max_expansions:
        cost, _, (cr, cc), path = heapq.heappop(pq)
        if adj_only and path:
            if any(is_axial_adjacent((cr, cc), (tr, tc), step_stride) for tr, tc in target_cells):
                return path
        if not adj_only and path and (cr, cc) in target_cells:
            return path

        for aid, prm, (dr, dc) in move_acts:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            nxt = (nr, nc)
            if nxt in obstacles or nxt in fatal_cells:
                continue
            if nxt not in target_cells and nxt in other_entities:
                continue
            if not path and first_step_blocked_fn(aid, prm):
                if nxt in target_cells:
                    dir_blocked_targets.add((target_pos, target_feat, (dr, dc)))
                continue
            step_penalty = 1
            if nxt in target_cells:
                if (target_pos, target_feat, (dr, dc)) in dir_blocked_targets:
                    continue
                step_penalty = compute_corner_step_penalty(target_pos, (dr, dc), obstacles)
            elif slip_risk_cells and nxt in slip_risk_cells:
                step_penalty += int(slip_risk_penalty)
            new_cost = cost + step_penalty
            if new_cost < best_cost.get(nxt, 10**9):
                best_cost[nxt] = new_cost
                ctr += 1
                heapq.heappush(pq, (new_cost, ctr, nxt, [*path, (aid, prm, "pursuit_hop")]))
    return None


def plan_frontier_bfs(
    *,
    start_sig: bytes,
    transition_graph: Mapping[bytes, Mapping[tuple[str | int, str], EdgeLike]],
    candidates: Sequence[tuple[str | int, dict[str, Any] | None]],
    stalled_param_aid: str | int | None,
    conflict_level: float,
    state_visit_counts: Mapping[bytes, int],
    action_progress_bias: Mapping[tuple[str | int, str], float],
    failed_prefixes: set[Any],
    prefix_failed_fn: Callable[[bytes, str | int, dict[str, Any] | None], bool],
    param_registry: Mapping[str, dict[str, Any] | None],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
    max_states: int = 2048,
    max_depth: int = 128,
    use_native: bool = True,
) -> list[PlanHop] | None:
    """BFS over `transition_graph` to the closest state offering unexplored non-stalled actions."""
    cand_map = {(aid, param_key_fn(prm)): (aid, prm) for aid, prm in candidates}
    active_cand_count = max(
        1,
        sum(
            1
            for (aid_c, _), (_, prm_c) in cand_map.items()
            if not (
                stalled_param_aid is not None and aid_c == stalled_param_aid and prm_c is not None
            )
        ),
    )
    progress_w = max(0.0, 1.0 - conflict_level)

    if use_native and _RUST_FRONTIER_FN is not None and transition_graph:
        sig_to_id: dict[bytes, int] = {start_sig: 0}
        for s_sig, out_edges in transition_graph.items():
            if s_sig not in sig_to_id:
                sig_to_id[s_sig] = len(sig_to_id)
            for edge in out_edges.values():
                if edge.next_sig not in sig_to_id:
                    sig_to_id[edge.next_sig] = len(sig_to_id)
        num_nodes = len(sig_to_id)
        adj: list[list[tuple[int, int, bool]]] = [[] for _ in range(num_nodes)]
        unexplored: list[bool] = [False] * num_nodes
        edge_lookup: list[tuple[str | int, dict[str, Any] | None]] = []

        for s_sig, u_id in sig_to_id.items():
            out_edges = transition_graph.get(s_sig, {})
            if stalled_param_aid is not None:
                unexplored[u_id] = any(
                    (aid_c, pk_c) not in out_edges
                    and not (aid_c == stalled_param_aid and prm_c is not None)
                    for (aid_c, pk_c), (_, prm_c) in cand_map.items()
                )
            else:
                unexplored[u_id] = len(out_edges) < active_cand_count
            if not out_edges:
                continue
            ordered_edges = sorted(
                out_edges.items(),
                key=lambda kv: (
                    state_visit_counts.get(kv[1].next_sig, 0) if conflict_level >= 0.5 else 0,
                    -progress_w * action_progress_bias.get(kv[0], 0.0),
                ),
            )
            for (aid, pkey), edge in ordered_edges:
                if edge.is_failure or edge.changed_count <= 0:
                    continue
                if (s_sig, ((aid, pkey),)) in failed_prefixes:
                    continue
                v_id = sig_to_id[edge.next_sig]
                prm = param_registry.get(pkey)
                first_ok = True
                if s_sig == start_sig and prefix_failed_fn(start_sig, aid, prm):
                    first_ok = False
                e_id = len(edge_lookup)
                edge_lookup.append((aid, prm))
                adj[u_id].append((v_id, e_id, first_ok))

        edge_path = _RUST_FRONTIER_FN(adj, unexplored, 0, int(max_depth), int(max_states))
        if edge_path is None:
            return None
        return [(edge_lookup[ei][0], edge_lookup[ei][1], "frontier_hop") for ei in edge_path]

    queue: deque[tuple[bytes, list[PlanHop]]] = deque([(start_sig, [])])
    visited: set[bytes] = {start_sig}
    while queue and len(visited) < max_states:
        sig, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        out_edges = transition_graph.get(sig, {})
        has_unexplored = (
            any(
                (aid_c, pk_c) not in out_edges
                and not (
                    stalled_param_aid is not None
                    and aid_c == stalled_param_aid
                    and prm_c is not None
                )
                for (aid_c, pk_c), (_, prm_c) in cand_map.items()
            )
            if stalled_param_aid is not None
            else len(out_edges) < active_cand_count
        )
        if sig != start_sig and has_unexplored and path:
            first_aid, first_prm, _ = path[0]
            if not prefix_failed_fn(start_sig, first_aid, first_prm):
                return path
        ordered_edges = sorted(
            out_edges.items(),
            key=lambda kv: (
                state_visit_counts.get(kv[1].next_sig, 0) if conflict_level >= 0.5 else 0,
                -progress_w * action_progress_bias.get(kv[0], 0.0),
            ),
        )
        for (aid, pkey), edge in ordered_edges:
            if edge.is_failure or edge.changed_count <= 0 or edge.next_sig in visited:
                continue
            if (sig, ((aid, pkey),)) in failed_prefixes:
                continue
            visited.add(edge.next_sig)
            prm = param_registry.get(pkey)
            queue.append((edge.next_sig, [*path, (aid, prm, "frontier_hop")]))
    return None


def rank_safe_fallback(
    *,
    state_sig: bytes,
    candidates: Sequence[tuple[str | int, dict[str, Any] | None]],
    edges_here: Mapping[tuple[str | int, str], EdgeLike],
    prev_traj_sig: bytes | None,
    conflict_level: float,
    state_visit_counts: Mapping[bytes, int],
    action_progress_bias: Mapping[tuple[str | int, str], float],
    memory_prior_fn: Callable[[str | int, dict[str, Any] | None], float],
    unsafe_fn: Callable[[bytes, str | int, dict[str, Any] | None], bool],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
    extra_score_fn: Callable[[str | int, dict[str, Any] | None], float] | None = None,
) -> PlanHop | None:
    """Rank safe fallback candidates by mutation, non-reversal, novelty, and progress bias."""
    progress_w = max(0.0, 1.0 - conflict_level)
    ranked: list[tuple[int, int, int, float, int, str | int, dict[str, Any] | None]] = []
    for idx, (aid, prm) in enumerate(candidates):
        if unsafe_fn(state_sig, aid, prm):
            continue
        pkey = param_key_fn(prm)
        known_edge = edges_here.get((aid, pkey))
        mutates = 0 if (known_edge is not None and known_edge.changed_count == 0) else 1
        not_reversal = 0 if (known_edge is not None and known_edge.next_sig == prev_traj_sig) else 1
        dest_visits = (
            -state_visit_counts.get(known_edge.next_sig, 0) if known_edge is not None else 0
        )
        extra_s = extra_score_fn(aid, prm) if extra_score_fn is not None else 0.0
        bias = (
            progress_w * action_progress_bias.get((aid, pkey), 0.0)
            + memory_prior_fn(aid, prm)
            + extra_s
        )
        ranked.append((mutates, not_reversal, dest_visits, bias, -idx, aid, prm))
    if not ranked:
        return None
    ranked.sort(reverse=True)
    _, _, _, _, _, aid, prm = ranked[0]
    return (aid, prm, "safe_fallback")


# ---------------------------------------------------------------------------
# Tier 2: Coordinated Group Synergies ("Hand Grasps")
# ---------------------------------------------------------------------------


def compose_reach_and_probe_synergy(
    *,
    reach_hops: Sequence[PlanHop],
    target_pos: tuple[int, int],
    target_feat: int,
    adj_only: bool,
    non_motion: Sequence[tuple[str | int, dict[str, Any] | None]],
    entity_probe_done: set[tuple[tuple[int, int], int]],
    probed_entity_actions: Mapping[tuple[tuple[int, int], int], set[tuple[str | int, str]]],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
) -> list[PlanHop]:
    """Bind `[reach_hops..., probe_action]` into one coordinated approach-and-interact option."""
    hops = list(reach_hops)
    if not adj_only or not non_motion or (target_pos, target_feat) in entity_probe_done:
        return hops
    probed = probed_entity_actions.get((target_pos, target_feat), set())
    for nm_aid, nm_prm in non_motion:
        if (nm_aid, param_key_fn(nm_prm)) not in probed:
            hops.append((nm_aid, nm_prm, "synergy_probe"))
            break
    return hops


def filter_stochastic_mcts_candidates(
    *,
    state_sig: bytes,
    avail_ids: Sequence[str | int],
    avail_set: set[str | int],
    candidate_bindings: Sequence[tuple[str | int, Mapping[str, Any] | None]],
    edges_here: Mapping[tuple[str | int, str], EdgeLike],
    outcomes: Mapping[tuple[bytes, str | int, str], Mapping[bytes, Any]],
    unsafe_fn: Callable[[bytes, str | int, dict[str, Any] | None], bool],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
) -> list[tuple[str | int, dict[str, Any] | None, str]]:
    """Build pruned candidate list for stochastic POMCP, excluding known wall self-loops."""
    mcts_cands: list[tuple[str | int, dict[str, Any] | None, str]] = []

    def _is_dead_self_loop(aid: str | int, pk: str) -> bool:
        te = edges_here.get((aid, pk))
        if te is None or te.next_sig != state_sig or te.changed_count != 0:
            return False
        return len(outcomes.get((state_sig, aid, pk), {})) < 2

    for aid, prm in candidate_bindings:
        if aid not in avail_set:
            continue
        p_d = dict(prm) if prm else None
        pk = param_key_fn(p_d)
        if unsafe_fn(state_sig, aid, p_d) or _is_dead_self_loop(aid, pk):
            continue
        mcts_cands.append((aid, p_d, pk))

    for aid in avail_ids:
        if any(c[0] == aid for c in mcts_cands):
            continue
        if unsafe_fn(state_sig, aid, None) or _is_dead_self_loop(aid, ""):
            continue
        mcts_cands.append((aid, None, ""))
    return mcts_cands


class RuleLike(Protocol):
    """Structural protocol for domain-blind symbolic transition rules."""

    @property
    def rule_id(self) -> str: ...

    @property
    def action_id(self) -> str | int: ...

    @property
    def param_pattern(self) -> dict[str, Any]: ...

    @property
    def preconditions(self) -> dict[str, Any]: ...

    @property
    def effects(self) -> dict[str, Any]: ...

    @property
    def delta_effects(self) -> dict[str, float]: ...

    def apply_to_facts(self, facts: Mapping[str, Any]) -> dict[str, Any] | None: ...


class GoalLike(Protocol):
    """Structural protocol for symbolic goal specifications."""

    @property
    def target_facts(self) -> dict[str, Any]: ...

    @property
    def absent_keys(self) -> tuple[str, ...]: ...

    @property
    def weight(self) -> float: ...

    def evaluate_distance(self, facts: Mapping[str, Any]) -> float: ...


def plan_multi_step_rules(
    *,
    facts: Mapping[str, Any],
    active_rules: Sequence[Any],
    goal: Any,
    has_override_goals: bool,
    prefix_failed_fn: Callable[[Any], bool],
    oscillating_first_step_fn: Callable[[Any, bool], bool],
    state_signature_fn: Callable[[Mapping[str, Any]], bytes],
    max_depth: int = 16,
    max_expansions: int = 1024,
    use_native: bool = True,
) -> tuple[list[Any], float] | None:
    """Forward A* search over symbolic transition rules with Rust acceleration + Python fallback."""
    if not active_rules:
        return None
    d0 = float(goal.evaluate_distance(facts))
    if d0 <= 1e-9:
        return None

    if use_native and _RUST_MULTI_STEP_FN is not None:
        key_to_id: dict[str, int] = {}
        sym_to_id: dict[str, int] = {}

        def _key_id(k: Any) -> int | None:
            if not isinstance(k, str):
                return None
            idx = key_to_id.get(k)
            if idx is None:
                idx = len(key_to_id)
                key_to_id[k] = idx
            return idx

        def _sym_id(s: str) -> int:
            idx = sym_to_id.get(s)
            if idx is None:
                idx = len(sym_to_id)
                sym_to_id[s] = idx
            return idx

        def _enc_scalar(
            v: Any, *, allow_missing: bool = False, allow_wild: bool = False
        ) -> tuple[int, int, float] | None:
            if allow_missing and v == "__MISSING__":
                return (0, 0, 0.0)
            if allow_wild and isinstance(v, str) and (v == "*" or v.startswith("?")):
                return (255, 0, 0.0)
            if v is None:
                return (1, 0, 0.0)
            if isinstance(v, bool):
                return (2, 1 if v else 0, 0.0)
            if isinstance(v, int):
                if -(1 << 62) <= v <= (1 << 62):
                    return (3, int(v), 0.0)
                return None
            if isinstance(v, float):
                if math.isfinite(v):
                    return (4, 0, float(v))
                return None
            if isinstance(v, str):
                return (5, _sym_id(v), 0.0)
            return None

        native_ok = True
        raw_init: dict[int, tuple[int, int, float]] = {}
        for k, v in facts.items():
            kid = _key_id(k)
            enc = _enc_scalar(v) if kid is not None else None
            if kid is None or enc is None:
                native_ok = False
                break
            raw_init[kid] = enc

        target_in: list[tuple[int, tuple[int, int, float]]] = []
        absent_in: list[int] = []
        if native_ok:
            for k, v in goal.target_facts.items():
                kid = _key_id(k)
                enc = _enc_scalar(v) if kid is not None else None
                if kid is None or enc is None:
                    native_ok = False
                    break
                target_in.append((kid, enc))
        if native_ok:
            for k in goal.absent_keys:
                kid = _key_id(k)
                if kid is None:
                    native_ok = False
                    break
                absent_in.append(kid)

        rules_in: list[Any] = []
        if native_ok:
            for r in active_rules:
                pre_in: list[tuple[int, tuple[int, int, float]]] = []
                eff_in: list[tuple[int, tuple[int, int, float]]] = []
                del_in: list[tuple[int, float]] = []
                for k, v in r.preconditions.items():
                    kid = _key_id(k)
                    enc = _enc_scalar(v, allow_wild=True) if kid is not None else None
                    if kid is None or enc is None:
                        native_ok = False
                        break
                    pre_in.append((kid, enc))
                if not native_ok:
                    break
                for k, v in r.effects.items():
                    kid = _key_id(k)
                    enc = _enc_scalar(v, allow_missing=True) if kid is not None else None
                    if kid is None or enc is None:
                        native_ok = False
                        break
                    eff_in.append((kid, enc))
                if not native_ok:
                    break
                for k, dv in r.delta_effects.items():
                    kid = _key_id(k)
                    if kid is None or not math.isfinite(float(dv)):
                        native_ok = False
                        break
                    del_in.append((kid, float(dv)))
                if not native_ok:
                    break
                rules_in.append(
                    (
                        pre_in,
                        eff_in,
                        del_in,
                        bool(prefix_failed_fn(r)),
                        bool(oscillating_first_step_fn(r, False)),
                        bool(oscillating_first_step_fn(r, True)),
                    )
                )

        if native_ok:
            init_vec = [raw_init.get(i, (0, 0, 0.0)) for i in range(len(key_to_id))]
            empty_sym_id = sym_to_id.get("", -1)
            res = _RUST_MULTI_STEP_FN(
                init_vec,
                rules_in,
                target_in,
                absent_in,
                float(goal.weight),
                int(empty_sym_id),
                bool(has_override_goals),
                int(max_depth),
                int(max_expansions),
            )
            if res is None:
                return None
            r_idxs, bdist = res
            chosen = [active_rules[i] for i in r_idxs]
            return chosen, float(bdist)

    counter = 0
    pq: list[tuple[float, int, int, dict[str, Any], list[Any]]] = [(d0, 0, 0, dict(facts), [])]
    start_sig = state_signature_fn(facts)
    visited: set[bytes] = {start_sig}
    best_path: list[Any] | None = None
    best_dist = d0
    expansions = 0

    while pq and expansions < max_expansions:
        _, g_cost, _, cur_facts, path = heapq.heappop(pq)
        expansions += 1
        if len(path) >= max_depth:
            continue
        for rule in active_rules:
            if not path and prefix_failed_fn(rule):
                continue
            nxt_facts = rule.apply_to_facts(cur_facts)
            if nxt_facts is None:
                continue
            nxt_sig = state_signature_fn(nxt_facts)
            if nxt_sig in visited:
                continue
            d_nxt = float(goal.evaluate_distance(nxt_facts))
            reaches_top_goal = bool(d_nxt <= 1e-9 and not has_override_goals)
            if not path and oscillating_first_step_fn(rule, reaches_top_goal):
                continue
            visited.add(nxt_sig)
            nxt_path = [*path, rule]
            if d_nxt < best_dist - 1e-6:
                best_dist = d_nxt
                best_path = nxt_path
            if d_nxt <= 1e-9:
                best_path = nxt_path
                break
            counter += 1
            heapq.heappush(
                pq, (d_nxt + (g_cost + 1) * 0.25, g_cost + 1, counter, nxt_facts, nxt_path)
            )
        if best_path is not None and best_dist <= 1e-9:
            break

    if not best_path:
        return None
    return best_path, best_dist


def find_safe_calibration_move(
    *,
    mr: int,
    mc: int,
    shape: tuple[int, int],
    motion_vectors: Mapping[tuple[str | int, str], tuple[int, int]],
    unparam_avail: set[str | int],
    barriers: set[tuple[int, int]],
    all_entity_cells: set[tuple[int, int]],
    fatal_positions: set[tuple[int, int]],
    caution_cells: set[tuple[int, int]],
    adj_caution_here: int,
    edges0: Mapping[tuple[str | int, str], EdgeLike],
    state_visit_counts: Mapping[bytes, int],
    first_step_blocked_fn: Callable[[str | int], bool],
) -> str | int | None:
    """Find a 1-step or short BFS step reducing adjacency to unprobed caution entities."""
    H, W = shape
    safe_moves: list[tuple[int, int, int, str, str | int]] = []
    for (m_aid, m_pk), (dr, dc) in motion_vectors.items():
        if m_pk != "" or m_aid not in unparam_avail or first_step_blocked_fn(m_aid):
            continue
        nr, nc = mr + int(dr), mc + int(dc)
        if not (0 <= nr < H and 0 <= nc < W):
            continue
        if (nr, nc) in barriers or (nr, nc) in all_entity_cells or (nr, nc) in fatal_positions:
            continue
        edge_m = edges0.get((m_aid, ""))
        visits = state_visit_counts.get(edge_m.next_sig, 0) if edge_m is not None else 0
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
            safe_moves.append((ortho_slip_risk, adj_caution_next, visits, str(m_aid), m_aid))
    if safe_moves:
        safe_moves.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return safe_moves[0][4]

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
                    (first_ortho, adj_here, first_vis, depth, str(first_aid), first_aid)
                )
                continue
        if depth >= 6:
            continue
        for (m_aid, m_pk), (dr, dc) in motion_vectors.items():
            if m_pk != "" or m_aid not in unparam_avail:
                continue
            nr, nc = cr + int(dr), cc + int(dc)
            if not (0 <= nr < H and 0 <= nc < W) or (nr, nc) in seen_esc:
                continue
            if (nr, nc) in barriers or (nr, nc) in all_entity_cells or (nr, nc) in fatal_positions:
                continue
            f_aid, f_ortho, f_vis = first_aid, first_ortho, first_vis
            if depth == 0:
                if first_step_blocked_fn(m_aid):
                    continue
                edge_m = edges0.get((m_aid, ""))
                vis0 = state_visit_counts.get(edge_m.next_sig, 0) if edge_m is not None else 0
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
        bfs_cands.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
        return bfs_cands[0][5]
    return None

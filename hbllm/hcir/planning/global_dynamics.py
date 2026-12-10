"""Domain-Agnostic Non-Ego Global Entity-Set Dynamics Model (#3).

Induces multi-object displacement laws from consecutive entity-set observations
when no single controlled ego entity exists, then runs bounded BFS over the
learned multi-entity world model to reach novel or goal-aligned configurations.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_MAX_ENTITIES = 64
_MAX_MATCH_DIST = 12
_MAX_VISITED_SIGS = 1024
_MAX_BFS_EXPANSIONS = 1024
_MAX_BFS_DEPTH = 10


def _normalize_shape_2d(pg: Mapping[str, Any] | None) -> tuple[int, int]:
    """Return bounded `(H, W)` shape safely supporting 1D `(L,)` and 2D+ perceptual graphs."""
    raw = pg.get("shape") if isinstance(pg, Mapping) else None
    if isinstance(raw, (tuple, list)):
        if len(raw) >= 2:
            return (max(1, int(raw[0])), max(1, int(raw[1])))
        if len(raw) == 1:
            return (max(1, int(raw[0])), 1)
    return (10, 10)


def _extract_entity_tuples(pg: Mapping[str, Any] | None) -> tuple[tuple[int, int, int], ...]:
    if not isinstance(pg, Mapping):
        return ()
    raw = pg.get("entities")
    if not isinstance(raw, Sequence) or not raw or len(raw) > _MAX_ENTITIES:
        return ()
    pts: list[tuple[int, int, int]] = []
    for ent in raw:
        if not isinstance(ent, Mapping):
            continue
        pos = ent.get("pos")
        if not isinstance(pos, (tuple, list)) or not pos:
            continue
        feat = int(ent.get("feat", 0))
        pts.append((feat, int(pos[0]), int(pos[1]) if len(pos) >= 2 else 0))
    pts.sort()
    return tuple(pts)


def extract_goal_target_positions(
    pg: Mapping[str, Any] | None, target_features: set[int]
) -> list[tuple[int, int]] | None:
    """Return `(row, col)` coordinates of entities in `pg` matching `target_features`."""
    if not target_features or not isinstance(pg, Mapping):
        return None
    out = [
        (int(ent["pos"][0]), int(ent["pos"][1]) if len(ent["pos"]) >= 2 else 0)
        for ent in (pg.get("entities") or ())
        if isinstance(ent, Mapping)
        and isinstance(ent.get("pos"), (tuple, list))
        and len(ent["pos"]) >= 1
        and isinstance(ent.get("feat"), int)
        and int(ent["feat"]) in target_features
    ]
    return out or None


class GlobalSetDynamicsModel:
    """Learns collective entity-set transition laws without an ego avatar anchor."""

    def __init__(self) -> None:
        # action_id -> {feat: Counter[(dr, dc)]}
        self._feat_deltas: dict[str | int, dict[int, Counter[tuple[int, int]]]] = {}
        # action_id -> Counter[(dr, dc)] across all matched entities
        self._global_deltas: dict[str | int, Counter[tuple[int, int]]] = {}
        # action_id -> {old_feat: Counter[new_feat]} for in-place attribute transitions
        self._inplace_attr_deltas: dict[str | int, dict[int, Counter[int]]] = {}
        self._feat_static_counts: dict[str | int, dict[int, int]] = {}
        self._feat_moved_counts: dict[str | int, dict[int, int]] = {}
        # action_id -> [predictions, active_f1_hits]
        self._accuracy: dict[str | int, list[float]] = {}
        self._sample_counts: dict[str | int, int] = {}
        self.attempted_actions: set[str | int] = set()
        self._visited_set_sigs: dict[tuple[tuple[int, int, int], ...], None] = {}
        # N-D generalization for 3D+ coordinates (0D/1D/2D use fast tuple+Rust ALU)
        self._nd_feat_deltas: dict[str | int, dict[int, Counter[tuple[int, ...]]]] = {}
        self._nd_moved_counts: dict[str | int, dict[int, int]] = {}
        self._nd_static_counts: dict[str | int, dict[int, int]] = {}
        self._last_visited_count: int = 0
        self._stagnant_plan_calls: int = 0
        self._cycle_cooldown: int = 0

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Reset visited set configurations while keeping learned non-ego physics if same context."""
        self._visited_set_sigs.clear()
        self._last_visited_count = 0
        self._stagnant_plan_calls = 0
        self._cycle_cooldown = 0
        if not retain_knowledge or not is_same_context:
            self._feat_deltas.clear()
            self._global_deltas.clear()
            self._inplace_attr_deltas.clear()
            self._feat_static_counts.clear()
            self._feat_moved_counts.clear()
            self._nd_feat_deltas.clear()
            self._nd_moved_counts.clear()
            self._nd_static_counts.clear()
            self._accuracy.clear()
            self._sample_counts.clear()
            self.attempted_actions.clear()

    def _analyze_transition(
        self,
        prev_pts: tuple[tuple[int, int, int], ...],
        curr_pts: tuple[tuple[int, int, int], ...],
    ) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]], list[int]]:
        """Decompose transition into ``(disp_matches, inplace_flips, static_feats)``."""
        used_curr: set[int] = set()
        disp_matches: list[tuple[int, int, int]] = []
        inplace_flips: list[tuple[int, int]] = []
        static_feats: list[int] = []
        remaining_prev: list[tuple[int, int, int]] = []

        curr_by_exact: dict[tuple[int, int, int], deque[int]] = {}
        for idx, pt in enumerate(curr_pts):
            curr_by_exact.setdefault(pt, deque()).append(idx)
        for pt in prev_pts:
            dq = curr_by_exact.get(pt)
            if dq:
                used_curr.add(dq.popleft())
                static_feats.append(pt[0])
            else:
                remaining_prev.append(pt)

        curr_by_pos: dict[tuple[int, int], deque[tuple[int, int]]] = {}
        for idx, (cf, cr, cc) in enumerate(curr_pts):
            if idx not in used_curr:
                curr_by_pos.setdefault((cr, cc), deque()).append((idx, cf))

        still_unmatched: list[tuple[int, int, int]] = []
        for feat, pr, pc in remaining_prev:
            pos_dq = curr_by_pos.get((pr, pc))
            if pos_dq:
                c_idx, cf = pos_dq.popleft()
                used_curr.add(c_idx)
                if cf != feat:
                    inplace_flips.append((feat, cf))
            else:
                still_unmatched.append((feat, pr, pc))

        for feat, pr, pc in still_unmatched:
            best_idx = -1
            best_d = _MAX_MATCH_DIST + 1
            for idx, (cf, cr, cc) in enumerate(curr_pts):
                if idx in used_curr or cf != feat:
                    continue
                dist = abs(cr - pr) + abs(cc - pc)
                if dist < best_d:
                    best_d = dist
                    best_idx = idx
            if best_idx >= 0:
                used_curr.add(best_idx)
                _, cr, cc = curr_pts[best_idx]
                disp_matches.append((feat, cr - pr, cc - pc))
        return disp_matches, inplace_flips, static_feats

    def _modal_delta(self, action_id: str | int, feat: int) -> tuple[int, int] | None:
        f_cnts = self._feat_deltas.get(action_id, {}).get(feat)
        if f_cnts:
            return f_cnts.most_common(1)[0][0]
        g_cnts = self._global_deltas.get(action_id)
        if g_cnts:
            return g_cnts.most_common(1)[0][0]
        return None

    def _is_feat_active_for(self, action_id: str | int, feat: int) -> bool:
        m_cnt = self._feat_moved_counts.get(action_id, {}).get(feat, 0)
        if m_cnt == 0:
            return False
        s_cnt = self._feat_static_counts.get(action_id, {}).get(feat, 0)
        return (float(m_cnt) / float(m_cnt + s_cnt)) >= 0.30

    def predict_next_entities(
        self,
        entities: tuple[tuple[int, int, int], ...],
        action_id: str | int,
        barriers: set[tuple[int, int]],
        shape: tuple[int, int],
    ) -> tuple[tuple[int, int, int], ...] | None:
        """Predict next canonical sorted entity positions using factored active-feature dynamics."""
        H, W = shape
        if not entities or H <= 0 or W <= 0:
            return None
        nxt: list[tuple[int, int, int]] = []
        changed = False
        inplace_map = self._inplace_attr_deltas.get(action_id, {})
        for feat, rr, cc in entities:
            if not self._is_feat_active_for(action_id, feat):
                nxt.append((feat, rr, cc))
                continue
            delta = self._modal_delta(action_id, feat)
            if delta is not None and delta != (0, 0):
                nr = max(0, min(H - 1, rr + delta[0]))
                nc = max(0, min(W - 1, cc + delta[1]))
                if (nr, nc) in barriers:
                    nr, nc = rr, cc
                if (nr, nc) != (rr, cc):
                    changed = True
                nxt.append((feat, nr, nc))
                continue
            flip_cnts = inplace_map.get(feat)
            if flip_cnts:
                new_f = flip_cnts.most_common(1)[0][0]
                if new_f != feat:
                    changed = True
                nxt.append((new_f, rr, cc))
                continue
            nxt.append((feat, rr, cc))
        if not changed:
            return None
        nxt.sort()
        return tuple(nxt)

    def observe_transition(
        self,
        prev_pg: Mapping[str, Any],
        action_id: str | int,
        curr_pg: Mapping[str, Any],
    ) -> None:
        """Observe non-ego entity-set transition and update displacement histograms."""
        if prev_pg.get("ego") is not None or curr_pg.get("ego") is not None:
            return
        raw_p = prev_pg.get("entities") or ()
        raw_c = curr_pg.get("entities") or ()
        if any(
            isinstance(e, Mapping)
            and isinstance(e.get("pos"), (tuple, list))
            and len(e["pos"]) >= 3
            for e in (*raw_p, *raw_c)
        ):
            self._observe_transition_nd(raw_p, action_id, raw_c)
            return
        prev_pts = _extract_entity_tuples(prev_pg)
        curr_pts = _extract_entity_tuples(curr_pg)
        if not prev_pts or not curr_pts:
            return
        while len(self._visited_set_sigs) >= _MAX_VISITED_SIGS:
            self._visited_set_sigs.pop(next(iter(self._visited_set_sigs)), None)
        self._visited_set_sigs[prev_pts] = None
        self._visited_set_sigs[curr_pts] = None

        shape = _normalize_shape_2d(prev_pg)
        barriers = {
            (int(pt[0]), int(pt[1]) if len(pt) >= 2 else 0)
            for pt in (prev_pg.get("barriers") or ())
            if isinstance(pt, (tuple, list)) and len(pt) >= 1
        }
        if action_id in self._sample_counts and self._sample_counts[action_id] >= 1:
            pred = self.predict_next_entities(prev_pts, action_id, barriers, shape)
            if pred is not None:
                pred_chg = set(pred) ^ set(prev_pts)
                act_chg = set(curr_pts) ^ set(prev_pts)
                denom = len(pred_chg) + len(act_chg)
                f1 = (2.0 * len(pred_chg & act_chg) / float(denom)) if denom > 0 else 0.0
                acc = self._accuracy.setdefault(action_id, [0.0, 0.0])
                acc[0] += 1.0
                if pred == curr_pts or f1 >= 0.45:
                    acc[1] += 1.0

        self.attempted_actions.add(action_id)
        matches, flips, static_feats = self._analyze_transition(prev_pts, curr_pts)
        sc = self._feat_static_counts.setdefault(action_id, {})
        for sf in static_feats:
            sc[sf] = sc.get(sf, 0) + 1
        if not matches and not flips:
            return
        fd = self._feat_deltas.setdefault(action_id, {})
        gd = self._global_deltas.setdefault(action_id, Counter())
        mc = self._feat_moved_counts.setdefault(action_id, {})
        for feat, dr, dc in matches:
            fd.setdefault(feat, Counter())[(dr, dc)] += 1
            gd[(dr, dc)] += 1
            mc[feat] = mc.get(feat, 0) + 1
        ip = self._inplace_attr_deltas.setdefault(action_id, {})
        for old_f, new_f in flips:
            ip.setdefault(old_f, Counter())[new_f] += 1
            mc[old_f] = mc.get(old_f, 0) + 1
        self._sample_counts[action_id] = self._sample_counts.get(action_id, 0) + 1

    def _observe_transition_nd(
        self,
        raw_p: Sequence[Any],
        action_id: str | int,
        raw_c: Sequence[Any],
    ) -> None:
        """Record factored N-D entity displacements for 3D+ perceptual graphs."""
        dims = max(
            (
                len(e["pos"])
                for e in (*raw_p, *raw_c)
                if isinstance(e, Mapping) and isinstance(e.get("pos"), (tuple, list))
            ),
            default=3,
        )
        p_pts = [
            (int(e.get("feat", 0)), *(int(v) for v in e["pos"]))
            for e in raw_p
            if isinstance(e, Mapping)
            and isinstance(e.get("pos"), (tuple, list))
            and len(e["pos"]) == dims
        ]
        c_pts = [
            (int(e.get("feat", 0)), *(int(v) for v in e["pos"]))
            for e in raw_c
            if isinstance(e, Mapping)
            and isinstance(e.get("pos"), (tuple, list))
            and len(e["pos"]) == dims
        ]
        if not p_pts or not c_pts:
            return
        self.attempted_actions.add(action_id)
        used_c: set[int] = set()
        nd_fd = self._nd_feat_deltas.setdefault(action_id, {})
        mc = self._feat_moved_counts.setdefault(action_id, {})
        sc = self._feat_static_counts.setdefault(action_id, {})
        matched_any = False
        c_set = {pt: idx for idx, pt in enumerate(c_pts)}
        rem_p: list[tuple[int, ...]] = []
        for pt in p_pts:
            idx = c_set.get(pt)
            if idx is not None and idx not in used_c:
                used_c.add(idx)
                sc[pt[0]] = sc.get(pt[0], 0) + 1
            else:
                rem_p.append(pt)
        for pt in rem_p:
            feat = pt[0]
            best_i = -1
            best_d = _MAX_MATCH_DIST + 1
            for idx, cp in enumerate(c_pts):
                if idx in used_c or cp[0] != feat:
                    continue
                d = sum(abs(cp[k] - pt[k]) for k in range(1, dims + 1))
                if d < best_d:
                    best_d = d
                    best_i = idx
            if best_i >= 0:
                used_c.add(best_i)
                delta = tuple(c_pts[best_i][k] - pt[k] for k in range(1, dims + 1))
                nd_fd.setdefault(feat, Counter())[delta] += 1
                mc[feat] = mc.get(feat, 0) + 1
                matched_any = True
        if matched_any:
            self._sample_counts[action_id] = self._sample_counts.get(action_id, 0) + 1

    def plan_non_ego_action(
        self,
        *,
        pg: Mapping[str, Any],
        avail_ids: Sequence[str | int],
        is_blocked_fn: Callable[[str | int], bool],
        goal_target_positions: Sequence[tuple[int, ...]] | None = None,
        recent_actions: Sequence[str | int] | None = None,
        action_boosts: Mapping[str | int, float] | None = None,
        use_native: bool = True,
    ) -> list[tuple[str | int, None, str]] | None:
        """Bounded BFS/A* over factored non-ego set physics toward targets or unvisited states."""
        if pg.get("ego") is not None:
            return None
        # Check whether entities inhabit N >= 3 spatial dimensions
        raw_ents = pg.get("entities")
        if (
            isinstance(raw_ents, Sequence)
            and raw_ents
            and any(
                isinstance(e, Mapping)
                and isinstance(e.get("pos"), (tuple, list))
                and len(e["pos"]) >= 3
                for e in raw_ents
            )
        ):
            return self._plan_non_ego_nd(
                pg=pg,
                avail_ids=avail_ids,
                is_blocked_fn=is_blocked_fn,
                goal_target_positions=goal_target_positions,
                action_boosts=action_boosts,
            )
        start_pts = _extract_entity_tuples(pg)
        if not start_pts:
            return None
        self._visited_set_sigs[start_pts] = None
        if self._cycle_cooldown > 0:
            self._cycle_cooldown -= 1
            if not goal_target_positions:
                return None
        curr_vis_n = len(self._visited_set_sigs)
        if curr_vis_n > self._last_visited_count:
            self._last_visited_count = curr_vis_n
            self._stagnant_plan_calls = 0
        elif not goal_target_positions:
            self._stagnant_plan_calls += 1
            if self._stagnant_plan_calls >= 6:
                return None

        modeled_acts: list[str | int] = []
        active_feats: set[int] = set()
        for aid in avail_ids:
            samples = self._sample_counts.get(aid, 0)
            if samples < 1:
                continue
            acc = self._accuracy.get(aid)
            if acc is not None and acc[0] >= 4.0 and (acc[1] / acc[0]) < 0.25:
                continue
            modeled_acts.append(aid)
            for feat in self._feat_moved_counts.get(aid, {}):
                if self._is_feat_active_for(aid, feat):
                    active_feats.add(feat)
        if len(modeled_acts) < 2:
            return None
        if action_boosts:
            modeled_acts.sort(
                key=lambda a: (-float(action_boosts.get(a, 0.0)), str(a)),
            )

        def _proj(pts: tuple[tuple[int, int, int], ...]) -> tuple[tuple[int, int, int], ...]:
            if not active_feats:
                return pts
            sub = tuple(pt for pt in pts if pt[0] in active_feats)
            return sub or pts

        visited_proj_dict = dict.fromkeys(_proj(vs) for vs in self._visited_set_sigs)
        visited_proj = visited_proj_dict

        shape = _normalize_shape_2d(pg)
        barriers = {
            (int(pt[0]), int(pt[1]) if len(pt) >= 2 else 0)
            for pt in (pg.get("barriers") or ())
            if isinstance(pt, (tuple, list)) and len(pt) >= 1
        }

        streak_blocked: set[str | int] = set()
        if not goal_target_positions and recent_actions and len(recent_actions) >= 3:
            streak_aid = recent_actions[-1]
            is_streak = all(ra == streak_aid for ra in recent_actions[-3:])
            is_two_cycle = (
                len(recent_actions) >= 4
                and recent_actions[-1] == recent_actions[-3]
                and recent_actions[-2] == recent_actions[-4]
                and recent_actions[-1] != recent_actions[-2]
            )
            if is_two_cycle:
                cycle_pair = {recent_actions[-1], recent_actions[-2]}
                non_cycle = [
                    aid for aid in modeled_acts if aid not in cycle_pair and not is_blocked_fn(aid)
                ]
                if non_cycle:
                    streak_blocked.update(cycle_pair)
                else:
                    self._cycle_cooldown = 4
                    return None
            elif is_streak:
                non_streak = [
                    aid for aid in modeled_acts if aid != streak_aid and not is_blocked_fn(aid)
                ]
                if non_streak:
                    streak_blocked.add(streak_aid)

        if use_native:
            try:
                from hbllm_simulation_engine import search_entity_set_dynamics
            except ImportError:
                search_entity_set_dynamics = None
            if search_entity_set_dynamics is not None:
                rust_actions = []
                for aid in modeled_acts:
                    f_deltas = [
                        (
                            int(f),
                            int(cnts.most_common(1)[0][0][0]),
                            int(cnts.most_common(1)[0][0][1]),
                        )
                        for f, cnts in self._feat_deltas.get(aid, {}).items()
                        if cnts
                    ]
                    g_cnts = self._global_deltas.get(aid)
                    g_delta = (
                        (int(g_cnts.most_common(1)[0][0][0]), int(g_cnts.most_common(1)[0][0][1]))
                        if g_cnts
                        else None
                    )
                    flips = [
                        (int(of), int(cnts.most_common(1)[0][0]))
                        for of, cnts in self._inplace_attr_deltas.get(aid, {}).items()
                        if cnts
                    ]
                    a_feats = sorted(
                        int(f)
                        for f in self._feat_moved_counts.get(aid, {})
                        if self._is_feat_active_for(aid, f)
                    )
                    rust_actions.append((f_deltas, g_delta, flips, a_feats))
                blocked_indices = [
                    idx
                    for idx, aid in enumerate(modeled_acts)
                    if is_blocked_fn(aid) or aid in streak_blocked
                ]
                visited_list = [list(vs) for vs in list(visited_proj_dict)[-256:]]
                targets = [(int(r), int(c)) for r, c in (goal_target_positions or ())]
                path_idx = search_entity_set_dynamics(
                    list(start_pts),
                    int(shape[0]),
                    int(shape[1]),
                    sorted(barriers),
                    rust_actions,
                    blocked_indices,
                    visited_list,
                    targets,
                    _MAX_BFS_DEPTH,
                    _MAX_BFS_EXPANSIONS,
                )
                if path_idx:
                    return [(modeled_acts[i], None, "global_set_dynamics") for i in path_idx]
                return None

        def _min_target_dist(pts: tuple[tuple[int, int, int], ...]) -> float:
            if not goal_target_positions or not pts:
                return float("inf")
            sub = _proj(pts)
            return float(
                min(
                    abs(rr - gr) + abs(cc - gc)
                    for _, rr, cc in sub
                    for gr, gc in goal_target_positions
                )
            )

        base_d = _min_target_dist(start_pts)
        queue: deque[tuple[tuple[tuple[int, int, int], ...], list[str | int]]] = deque(
            [(start_pts, [])]
        )
        seen: set[tuple[tuple[int, int, int], ...]] = {start_pts}
        expansions = 0
        best_reducing: tuple[float, int, list[str | int]] | None = None
        best_novel: list[str | int] | None = None

        while queue and expansions < _MAX_BFS_EXPANSIONS:
            cur_pts, path = queue.popleft()
            expansions += 1
            if cur_pts != start_pts and path:
                if goal_target_positions:
                    d_cur = _min_target_dist(cur_pts)
                    if d_cur <= 1e-6:
                        return [(aid, None, "global_set_dynamics") for aid in path]
                    if d_cur < base_d - 1e-6 and (
                        best_reducing is None
                        or (d_cur, len(path)) < (best_reducing[0], best_reducing[1])
                    ):
                        best_reducing = (d_cur, len(path), path)
                if _proj(cur_pts) not in visited_proj and best_novel is None:
                    best_novel = path
                    if not goal_target_positions:
                        return [(aid, None, "global_set_dynamics") for aid in best_novel]
            if len(path) >= _MAX_BFS_DEPTH:
                continue
            for aid in modeled_acts:
                if not path and (is_blocked_fn(aid) or aid in streak_blocked):
                    continue
                nxt_pts = self.predict_next_entities(cur_pts, aid, barriers, shape)
                if nxt_pts is None or nxt_pts in seen:
                    continue
                seen.add(nxt_pts)
                queue.append((nxt_pts, [*path, aid]))

        if best_reducing is not None:
            return [(aid, None, "global_set_dynamics") for aid in best_reducing[2]]
        if best_novel:
            return [(aid, None, "global_set_dynamics") for aid in best_novel]
        return None

    def _plan_non_ego_nd(
        self,
        *,
        pg: Mapping[str, Any],
        avail_ids: Sequence[str | int],
        is_blocked_fn: Callable[[str | int], bool],
        goal_target_positions: Sequence[tuple[int, ...]] | None = None,
        action_boosts: Mapping[str | int, float] | None = None,
    ) -> list[tuple[str | int, None, str]] | None:
        """Factored non-ego N-D BFS fallback for 3D+ perceptual graphs."""
        raw = pg.get("entities")
        if not isinstance(raw, Sequence) or not raw or len(raw) > _MAX_ENTITIES:
            return None
        dims = max(
            (
                len(e["pos"])
                for e in raw
                if isinstance(e, Mapping) and isinstance(e.get("pos"), (tuple, list))
            ),
            default=3,
        )
        start_nd = tuple(
            sorted(
                (int(e.get("feat", 0)), *(int(v) for v in e["pos"]))
                for e in raw
                if isinstance(e, Mapping)
                and isinstance(e.get("pos"), (tuple, list))
                and len(e["pos"]) == dims
            )
        )
        if not start_nd:
            return None
        modeled_acts = [aid for aid in avail_ids if self._sample_counts.get(aid, 0) >= 1]
        if len(modeled_acts) < 2:
            return None
        if action_boosts:
            modeled_acts.sort(key=lambda a: (-float(action_boosts.get(a, 0.0)), str(a)))
        raw_shp = pg.get("shape")
        bounds = (
            tuple(max(1, int(raw_shp[d])) for d in range(dims))
            if isinstance(raw_shp, (tuple, list)) and len(raw_shp) >= dims
            else tuple(10 for _ in range(dims))
        )

        def _pred_nd(
            pts: tuple[tuple[int, ...], ...], aid: str | int
        ) -> tuple[tuple[int, ...], ...] | None:
            changed = False
            out: list[tuple[int, ...]] = []
            fd = self._nd_feat_deltas.get(aid, {}) or self._feat_deltas.get(aid, {})
            gd = self._global_deltas.get(aid)
            g_delta = gd.most_common(1)[0][0] if gd else None
            for pt in pts:
                feat = pt[0]
                if not self._is_feat_active_for(aid, feat):
                    out.append(pt)
                    continue
                cnts = fd.get(feat)
                delta = cnts.most_common(1)[0][0] if cnts else g_delta
                if delta is None or all(v == 0 for v in delta):
                    out.append(pt)
                    continue
                new_coords = [
                    max(0, min(bounds[d] - 1, pt[d + 1] + (int(delta[d]) if d < len(delta) else 0)))
                    for d in range(dims)
                ]
                if tuple(new_coords) != pt[1:]:
                    changed = True
                out.append((feat, *new_coords))
            if not changed:
                return None
            out.sort()
            return tuple(out)

        def _min_d_nd(pts: tuple[tuple[int, ...], ...]) -> float:
            if not goal_target_positions:
                return float("inf")
            return float(
                min(
                    sum(abs(pt[d + 1] - int(gp[d])) for d in range(min(dims, len(gp))))
                    for pt in pts
                    for gp in goal_target_positions
                )
            )

        base_d = _min_d_nd(start_nd)
        queue_nd: deque[tuple[tuple[tuple[int, ...], ...], list[str | int]]] = deque(
            [(start_nd, [])]
        )
        seen_nd: set[tuple[tuple[int, ...], ...]] = {start_nd}
        expansions = 0
        best_red: tuple[float, int, list[str | int]] | None = None
        while queue_nd and expansions < _MAX_BFS_EXPANSIONS:
            cur_pts, path = queue_nd.popleft()
            expansions += 1
            if cur_pts != start_nd and path and goal_target_positions:
                dc = _min_d_nd(cur_pts)
                if dc <= 1e-6:
                    return [(a, None, "global_set_dynamics") for a in path]
                if dc < base_d - 1e-6 and (
                    best_red is None or (dc, len(path)) < (best_red[0], best_red[1])
                ):
                    best_red = (dc, len(path), path)
            if len(path) >= _MAX_BFS_DEPTH:
                continue
            for aid in modeled_acts:
                if not path and is_blocked_fn(aid):
                    continue
                nxt = _pred_nd(cur_pts, aid)
                if nxt is None or nxt in seen_nd:
                    continue
                seen_nd.add(nxt)
                queue_nd.append((nxt, [*path, aid]))
        if best_red is not None:
            return [(a, None, "global_set_dynamics") for a in best_red[2]]
        return None

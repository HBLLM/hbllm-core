"""Domain-Agnostic Non-Ego Global Entity-Set Dynamics Model (#3).

Induces multi-object displacement laws from consecutive entity-set observations
when no single controlled ego entity exists, then runs bounded BFS over the
learned multi-entity world model to reach novel or goal-aligned configurations.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_MAX_ENTITIES = 32
_MAX_MATCH_DIST = 12
_MAX_VISITED_SIGS = 1024
_MAX_BFS_EXPANSIONS = 200
_MAX_BFS_DEPTH = 4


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
        if not isinstance(pos, (tuple, list)) or len(pos) < 2:
            continue
        feat = int(ent.get("feat", 0))
        pts.append((feat, int(pos[0]), int(pos[1])))
    pts.sort()
    return tuple(pts)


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
        self._visited_set_sigs: set[tuple[tuple[int, int, int], ...]] = set()

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Reset visited set configurations while keeping learned non-ego physics if same context."""
        self._visited_set_sigs.clear()
        if not retain_knowledge or not is_same_context:
            self._feat_deltas.clear()
            self._global_deltas.clear()
            self._inplace_attr_deltas.clear()
            self._feat_static_counts.clear()
            self._feat_moved_counts.clear()
            self._accuracy.clear()
            self._sample_counts.clear()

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
        prev_pts = _extract_entity_tuples(prev_pg)
        curr_pts = _extract_entity_tuples(curr_pg)
        if not prev_pts or not curr_pts:
            return
        if len(self._visited_set_sigs) >= _MAX_VISITED_SIGS:
            self._visited_set_sigs.clear()
        self._visited_set_sigs.add(prev_pts)
        self._visited_set_sigs.add(curr_pts)

        shape_raw = prev_pg.get("shape") or (10, 10)
        shape = (int(shape_raw[0]), int(shape_raw[1]))
        barriers = {
            (int(pt[0]), int(pt[1])) for pt in (prev_pg.get("barriers") or ()) if len(pt) >= 2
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

    def plan_non_ego_action(
        self,
        *,
        pg: Mapping[str, Any],
        avail_ids: Sequence[str | int],
        is_blocked_fn: Callable[[str | int], bool],
        goal_target_positions: Sequence[tuple[int, int]] | None = None,
    ) -> list[tuple[str | int, None, str]] | None:
        """Bounded BFS over factored non-ego set physics toward targets or unvisited states."""
        if pg.get("ego") is not None:
            return None
        start_pts = _extract_entity_tuples(pg)
        if not start_pts:
            return None
        self._visited_set_sigs.add(start_pts)

        modeled_acts: list[str | int] = []
        active_feats: set[int] = set()
        for aid in avail_ids:
            samples = self._sample_counts.get(aid, 0)
            if samples < 1:
                continue
            acc = self._accuracy.get(aid)
            if acc is not None and acc[0] >= 2.0 and (acc[1] / acc[0]) < 0.45:
                continue
            modeled_acts.append(aid)
            for feat in self._feat_moved_counts.get(aid, {}):
                if self._is_feat_active_for(aid, feat):
                    active_feats.add(feat)
        if len(modeled_acts) < 2:
            return None

        def _proj(pts: tuple[tuple[int, int, int], ...]) -> tuple[tuple[int, int, int], ...]:
            if not active_feats:
                return pts
            sub = tuple(pt for pt in pts if pt[0] in active_feats)
            return sub or pts

        visited_proj = {_proj(vs) for vs in self._visited_set_sigs}

        shape_raw = pg.get("shape") or (10, 10)
        shape = (int(shape_raw[0]), int(shape_raw[1]))
        barriers = {
            (int(pt[0]), int(pt[1]))
            for pt in (pg.get("barriers") or ())
            if isinstance(pt, (tuple, list)) and len(pt) >= 2
        }

        def _min_target_dist(pts: tuple[tuple[int, int, int], ...]) -> float:
            if not goal_target_positions:
                return float("inf")
            return float(
                min(
                    abs(rr - gr) + abs(cc - gc)
                    for _, rr, cc in pts
                    for gr, gc in goal_target_positions
                )
            )

        base_d = _min_target_dist(start_pts)
        queue: deque[tuple[tuple[tuple[int, int, int], ...], list[str | int]]] = deque(
            [(start_pts, [])]
        )
        seen: set[tuple[tuple[int, int, int], ...]] = {start_pts}
        expansions = 0
        best_novel: list[str | int] | None = None

        while queue and expansions < _MAX_BFS_EXPANSIONS:
            cur_pts, path = queue.popleft()
            expansions += 1
            if cur_pts != start_pts and path:
                if goal_target_positions and _min_target_dist(cur_pts) < base_d - 1e-6:
                    return [(aid, None, "global_set_dynamics") for aid in path]
                if _proj(cur_pts) not in visited_proj and best_novel is None:
                    best_novel = path
                    if not goal_target_positions:
                        return [(aid, None, "global_set_dynamics") for aid in best_novel]
            if len(path) >= _MAX_BFS_DEPTH:
                continue
            for aid in modeled_acts:
                if not path and is_blocked_fn(aid):
                    continue
                nxt_pts = self.predict_next_entities(cur_pts, aid, barriers, shape)
                if nxt_pts is None or nxt_pts in seen:
                    continue
                seen.add(nxt_pts)
                queue.append((nxt_pts, [*path, aid]))

        if best_novel:
            return [(aid, None, "global_set_dynamics") for aid in best_novel]
        return None

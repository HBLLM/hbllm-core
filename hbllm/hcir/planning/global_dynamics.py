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
        # action_id -> [predictions, exact_hits]
        self._accuracy: dict[str | int, list[float]] = {}
        self._sample_counts: dict[str | int, int] = {}
        self._visited_set_sigs: set[tuple[tuple[int, int, int], ...]] = set()

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Reset visited set configurations while keeping learned non-ego physics if same context."""
        self._visited_set_sigs.clear()
        if not retain_knowledge or not is_same_context:
            self._feat_deltas.clear()
            self._global_deltas.clear()
            self._accuracy.clear()
            self._sample_counts.clear()

    def _match_displacements(
        self,
        prev_pts: tuple[tuple[int, int, int], ...],
        curr_pts: tuple[tuple[int, int, int], ...],
    ) -> list[tuple[int, int, int]]:
        """Greedy nearest-neighbor same-feature entity matching returning ``(feat, dr, dc)``."""
        used_curr: set[int] = set()
        matches: list[tuple[int, int, int]] = []
        # Skip stationary identical entities first
        remaining_prev: list[tuple[int, int, int]] = []
        curr_set: dict[tuple[int, int, int], deque[int]] = {}
        for idx, pt in enumerate(curr_pts):
            curr_set.setdefault(pt, deque()).append(idx)
        for pt in prev_pts:
            dq = curr_set.get(pt)
            if dq:
                used_curr.add(dq.popleft())
            else:
                remaining_prev.append(pt)

        for feat, pr, pc in remaining_prev:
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
                matches.append((feat, cr - pr, cc - pc))
        return matches

    def _modal_delta(self, action_id: str | int, feat: int) -> tuple[int, int] | None:
        f_cnts = self._feat_deltas.get(action_id, {}).get(feat)
        if f_cnts:
            return f_cnts.most_common(1)[0][0]
        g_cnts = self._global_deltas.get(action_id)
        if g_cnts:
            return g_cnts.most_common(1)[0][0]
        return None

    def predict_next_entities(
        self,
        entities: tuple[tuple[int, int, int], ...],
        action_id: str | int,
        barriers: set[tuple[int, int]],
        shape: tuple[int, int],
    ) -> tuple[tuple[int, int, int], ...] | None:
        """Predict next canonical sorted entity positions under ``action_id``."""
        H, W = shape
        if not entities or H <= 0 or W <= 0:
            return None
        nxt: list[tuple[int, int, int]] = []
        moved = False
        for feat, rr, cc in entities:
            delta = self._modal_delta(action_id, feat)
            if delta is None or delta == (0, 0):
                nxt.append((feat, rr, cc))
                continue
            nr = max(0, min(H - 1, rr + delta[0]))
            nc = max(0, min(W - 1, cc + delta[1]))
            if (nr, nc) in barriers:
                nr, nc = rr, cc
            if (nr, nc) != (rr, cc):
                moved = True
            nxt.append((feat, nr, nc))
        if not moved:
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
                acc = self._accuracy.setdefault(action_id, [0.0, 0.0])
                acc[0] += 1.0
                if pred == curr_pts:
                    acc[1] += 1.0

        matches = self._match_displacements(prev_pts, curr_pts)
        if not matches:
            return
        fd = self._feat_deltas.setdefault(action_id, {})
        gd = self._global_deltas.setdefault(action_id, Counter())
        for feat, dr, dc in matches:
            fd.setdefault(feat, Counter())[(dr, dc)] += 1
            gd[(dr, dc)] += 1
        self._sample_counts[action_id] = self._sample_counts.get(action_id, 0) + 1

    def plan_non_ego_action(
        self,
        *,
        pg: Mapping[str, Any],
        avail_ids: Sequence[str | int],
        is_blocked_fn: Callable[[str | int], bool],
        goal_target_positions: Sequence[tuple[int, int]] | None = None,
    ) -> list[tuple[str | int, None, str]] | None:
        """Bounded BFS over learned non-ego set physics toward targets or unvisited states."""
        if pg.get("ego") is not None:
            return None
        start_pts = _extract_entity_tuples(pg)
        if not start_pts:
            return None
        self._visited_set_sigs.add(start_pts)

        modeled_acts: list[str | int] = []
        for aid in avail_ids:
            samples = self._sample_counts.get(aid, 0)
            if samples < 1:
                continue
            acc = self._accuracy.get(aid)
            if acc is not None and acc[0] >= 2.0 and (acc[1] / acc[0]) < 0.50:
                continue
            if samples >= 2 or (acc is not None and acc[1] >= 1.0):
                modeled_acts.append(aid)
        if len(modeled_acts) < 2:
            return None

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
                if cur_pts not in self._visited_set_sigs and best_novel is None:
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

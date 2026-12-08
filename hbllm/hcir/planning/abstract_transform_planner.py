"""Domain-Agnostic Abstract State-Transform & Goal-Descent Planner (#4).

Tracks empirical goal-distance transitions, reversible/cyclic operators, and
best-progress state anchors over abstract symbolic observations (`GoalSpec` +
scalar `goal_distance`) so the planner can recover from exploratory regressions
and chain learned state transformations without any domain heuristics.
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

_MAX_TRACKED_STATES = 2048
_MAX_RECOVERY_DEPTH = 5
_MAX_MODEL_VARS = 64
_MAX_MODELED_ACTIONS = 64


class AbstractTransformPlanner:
    """Bounded graph-search & recovery planner over observed goal-distance transitions."""

    def __init__(self) -> None:
        self.best_goal_dist: float = float("inf")
        self.best_goal_sig: bytes | None = None
        self.goal_dist_by_sig: dict[bytes, float] = {}
        # (action_id, pkey) -> [attempts, sum_delta_gdist, improve_count, regress_count]
        self.action_delta_stats: dict[tuple[str | int, str], list[float]] = {}
        self.reversible_actions: set[tuple[str | int, str]] = set()
        self._recent_edge: tuple[bytes, str | int, str, bytes] | None = None
        # (action_id, pkey) -> {var_key: {old_val: new_val}}
        self.var_transitions: dict[tuple[str | int, str], dict[str, dict[int, int]]] = {}
        # (action_id, pkey) -> [predictions, exact_hits]
        self.var_model_accuracy: dict[tuple[str | int, str], list[float]] = {}
        self._observed_var_palette: set[int] = set()

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Clear transient episode anchors while optionally preserving operator stats."""
        self.best_goal_dist = float("inf")
        self.best_goal_sig = None
        self.goal_dist_by_sig.clear()
        self._recent_edge = None
        if not retain_knowledge or not is_same_context:
            self.action_delta_stats.clear()
            self.reversible_actions.clear()
            self.var_transitions.clear()
            self.var_model_accuracy.clear()
            self._observed_var_palette.clear()

    def _record_sig_dist(self, sig: bytes, dist: float) -> None:
        if dist >= float("inf"):
            return
        if len(self.goal_dist_by_sig) >= _MAX_TRACKED_STATES and sig not in self.goal_dist_by_sig:
            self.goal_dist_by_sig.pop(next(iter(self.goal_dist_by_sig)), None)
        self.goal_dist_by_sig[sig] = float(dist)
        if dist < self.best_goal_dist - 1e-6:
            self.best_goal_dist = float(dist)
            self.best_goal_sig = sig

    def record_transition(
        self,
        *,
        prev_sig: bytes,
        action_id: str | int,
        param_key: str,
        curr_sig: bytes,
        prev_gdist: float,
        curr_gdist: float,
    ) -> None:
        """Update empirical goal-distance map, operator deltas, and reversibility."""
        self._record_sig_dist(prev_sig, prev_gdist)
        self._record_sig_dist(curr_sig, curr_gdist)

        if self._recent_edge is not None:
            p0, a0, k0, c0 = self._recent_edge
            if c0 == prev_sig and curr_sig == p0 and (a0, k0) == (action_id, param_key):
                self.reversible_actions.add((action_id, param_key))
        if prev_sig != curr_sig:
            self._recent_edge = (prev_sig, action_id, param_key, curr_sig)

        if prev_gdist < float("inf") and curr_gdist < float("inf") and prev_sig != curr_sig:
            delta = float(prev_gdist - curr_gdist)
            st = self.action_delta_stats.setdefault((action_id, param_key), [0.0, 0.0, 0.0, 0.0])
            st[0] += 1.0
            st[1] += delta
            if delta > 1e-6:
                st[2] += 1.0
            elif delta < -1e-6:
                st[3] += 1.0

    def plan_goal_descent(
        self,
        *,
        start_sig: bytes,
        curr_gdist: float,
        transition_graph: Mapping[bytes, Mapping[tuple[str | int, str], Any]],
        state_visit_counts: Mapping[bytes, int],
        param_registry: Mapping[str, dict[str, Any] | None],
        is_blocked_fn: Callable[[bytes, str | int, dict[str, Any] | None], bool],
        is_oscillating_fn: Callable[[bytes, str | int, dict[str, Any] | None], bool],
    ) -> list[tuple[str | int, dict[str, Any] | None, str]] | None:
        """Find a strict goal-reducing path or shortest recovery path to ``best_goal_sig``."""
        if curr_gdist >= float("inf"):
            return None
        self._record_sig_dist(start_sig, curr_gdist)
        if not transition_graph:
            return None

        # A. Direct observed transition to a strictly lower goal_distance state (non-oscillating)
        direct_cands: list[tuple[float, int, str, str | int, dict[str, Any] | None]] = []
        for (aid, pkey), edge in transition_graph.get(start_sig, {}).items():
            if edge.is_failure or edge.next_sig == start_sig or edge.changed_count == 0:
                continue
            nxt_d = self.goal_dist_by_sig.get(edge.next_sig)
            if nxt_d is None or nxt_d >= curr_gdist - 1e-6:
                continue
            vis = int(state_visit_counts.get(edge.next_sig, 0))
            if vis >= 3:
                continue
            prm = param_registry.get(pkey)
            if is_blocked_fn(start_sig, aid, prm) or is_oscillating_fn(start_sig, aid, prm):
                continue
            direct_cands.append((nxt_d, vis, f"{aid}:{pkey}", aid, prm))
        if direct_cands:
            direct_cands.sort(key=lambda item: (item[0], item[1], item[2]))
            _, _, _, best_aid, best_prm = direct_cands[0]
            return [(best_aid, best_prm, "abstract_goal_descent")]

        # B. Multi-hop BFS (<= 5 steps) across transition_graph toward best_goal_sig or any strictly closer state
        has_regression = (
            self.best_goal_sig is not None
            and self.best_goal_sig != start_sig
            and curr_gdist > self.best_goal_dist + 1e-6
            and state_visit_counts.get(self.best_goal_sig, 0) < 4
        )
        queue: deque[tuple[bytes, list[tuple[str | int, dict[str, Any] | None, str]]]] = deque(
            [(start_sig, [])]
        )
        seen: set[bytes] = {start_sig}
        pops = 0
        best_recovery: (
            tuple[float, int, list[tuple[str | int, dict[str, Any] | None, str]]] | None
        ) = None

        while queue and pops < 128:
            cur_s, path = queue.popleft()
            pops += 1
            if cur_s != start_sig:
                cur_d = self.goal_dist_by_sig.get(cur_s)
                if cur_d is not None and cur_d < curr_gdist - 1e-6:
                    # Prefer paths reaching best_goal_sig (when regressed) or strictly lower dist
                    priority_match = cur_s == self.best_goal_sig
                    if (
                        best_recovery is None
                        or (cur_d < best_recovery[0] - 1e-6)
                        or (priority_match and not has_regression)
                    ):
                        best_recovery = (cur_d, len(path), path)
                    if priority_match or len(path) == 1:
                        break
            if len(path) >= _MAX_RECOVERY_DEPTH:
                continue
            for (aid, pkey), edge in transition_graph.get(cur_s, {}).items():
                if edge.is_failure or edge.changed_count == 0 or edge.next_sig in seen:
                    continue
                if int(state_visit_counts.get(edge.next_sig, 0)) >= 4:
                    continue
                prm = param_registry.get(pkey)
                if is_blocked_fn(cur_s, aid, prm):
                    continue
                if not path and is_oscillating_fn(cur_s, aid, prm):
                    continue
                seen.add(edge.next_sig)
                rule_lbl = "abstract_recovery_hop" if has_regression else "abstract_transform_hop"
                queue.append((edge.next_sig, [*path, (aid, prm, rule_lbl)]))

        if best_recovery is not None and best_recovery[2]:
            return best_recovery[2]
        return None

    def _predict_var(self, val_map: Mapping[int, int], cur_v: int) -> int | None:
        if cur_v in val_map:
            return val_map[cur_v]
        if len(val_map) >= 2:
            deltas = {nv - ov for ov, nv in val_map.items()}
            if len(deltas) == 1:
                cand = cur_v + next(iter(deltas))
                if not self._observed_var_palette or cand in self._observed_var_palette:
                    return cand
        return None

    def observe_var_transition(
        self,
        prev_vars: Mapping[str, int],
        action_id: str | int,
        param_key: str,
        curr_vars: Mapping[str, int],
    ) -> None:
        """Induce and validate empirical discrete variable transition stencils."""
        if not prev_vars or not curr_vars or len(prev_vars) > _MAX_MODEL_VARS:
            return
        for val in prev_vars.values():
            self._observed_var_palette.add(int(val))
        for val in curr_vars.values():
            self._observed_var_palette.add(int(val))

        act_key = (action_id, param_key)
        existing = self.var_transitions.get(act_key)
        if existing:
            all_ok = True
            tested = 0
            for var_k, val_map in existing.items():
                if var_k not in prev_vars or var_k not in curr_vars:
                    continue
                pred_v = self._predict_var(val_map, int(prev_vars[var_k]))
                if pred_v is not None:
                    tested += 1
                    if pred_v != int(curr_vars[var_k]):
                        all_ok = False
                        break
            if tested > 0:
                acc = self.var_model_accuracy.setdefault(act_key, [0.0, 0.0])
                acc[0] += 1.0
                if all_ok:
                    acc[1] += 1.0

        changed_keys = [
            k for k in prev_vars if k in curr_vars and int(prev_vars[k]) != int(curr_vars[k])
        ]
        if not (1 <= len(changed_keys) <= 24):
            return
        if (
            act_key not in self.var_transitions
            and len(self.var_transitions) >= _MAX_MODELED_ACTIONS
        ):
            self.var_transitions.pop(next(iter(self.var_transitions)), None)
        tmap = self.var_transitions.setdefault(act_key, {})
        for k in changed_keys:
            v_map = tmap.setdefault(str(k), {})
            v_map[int(prev_vars[k])] = int(curr_vars[k])

    def plan_counterfactual_var_descent(
        self,
        *,
        curr_vars: Mapping[str, int],
        target_vars: Mapping[str, int],
        available_candidates: Sequence[tuple[str | int, dict[str, Any] | None]],
        param_key_fn: Callable[[Mapping[str, Any] | None], str],
        start_sig: bytes,
        is_blocked_fn: Callable[[bytes, str | int, dict[str, Any] | None], bool],
        is_oscillating_fn: Callable[[bytes, str | int, dict[str, Any] | None], bool],
    ) -> list[tuple[str | int, dict[str, Any] | None, str]] | None:
        """Bounded best-first counterfactual rollout over learned ``var_transitions``."""
        shared_keys = tuple(sorted(k for k in target_vars if k in curr_vars))
        if not shared_keys or len(shared_keys) > _MAX_MODEL_VARS:
            return None
        start_vals = tuple(int(curr_vars[k]) for k in shared_keys)
        goal_vals = tuple(int(target_vars[k]) for k in shared_keys)
        d0 = sum(1 for a, b in zip(start_vals, goal_vals, strict=True) if a != b)
        if d0 == 0:
            return None
        idx_by_key = {k: i for i, k in enumerate(shared_keys)}

        ops: list[tuple[str | int, dict[str, Any] | None, dict[int, Mapping[int, int]]]] = []
        seen_ops: set[tuple[str | int, str]] = set()
        for aid, prm in available_candidates:
            pk = param_key_fn(prm)
            ak = (aid, pk)
            if ak in seen_ops:
                continue
            seen_ops.add(ak)
            tmap = self.var_transitions.get(ak)
            if not tmap:
                continue
            acc = self.var_model_accuracy.get(ak)
            if acc is not None and acc[0] >= 2.0 and (acc[1] / acc[0]) < 0.70:
                continue
            indexed_map: dict[int, Mapping[int, int]] = {
                idx_by_key[k]: v_map for k, v_map in tmap.items() if k in idx_by_key
            }
            if indexed_map:
                ops.append((aid, dict(prm) if prm else None, indexed_map))

        if not ops:
            return None
        if len(ops) == 1:
            # Single operator only qualifies if it immediately reduces d0 without unknown prediction
            aid0, prm0, imap0 = ops[0]
            if is_blocked_fn(start_sig, aid0, prm0) or is_oscillating_fn(start_sig, aid0, prm0):
                return None
            lst0 = list(start_vals)
            for idx_k, v_map in imap0.items():
                nv = self._predict_var(v_map, lst0[idx_k])
                if nv is not None:
                    lst0[idx_k] = nv
            d1 = sum(1 for a, b in zip(lst0, goal_vals, strict=True) if a != b)
            if d1 < d0:
                return [(aid0, prm0, "abstract_counterfactual_model")]
            return None

        tie = 0
        pq: list[
            tuple[
                int, int, int, int, tuple[int, ...], list[tuple[str | int, dict[str, Any] | None]]
            ]
        ] = [(d0, d0, 0, tie, start_vals, [])]
        visited_best_g: dict[tuple[int, ...], int] = {start_vals: 0}
        expansions = 0
        best_reducing: tuple[int, int, list[tuple[str | int, dict[str, Any] | None]]] | None = None

        while pq and expansions < 500:
            _, h_cur, g_cur, _, state_vals, path = heapq.heappop(pq)
            expansions += 1
            if h_cur == 0 and path:
                return [(aid, prm, "abstract_counterfactual_model") for aid, prm in path]
            if state_vals != start_vals and h_cur < d0 and path:
                if best_reducing is None or (h_cur, g_cur) < (best_reducing[0], best_reducing[1]):
                    best_reducing = (h_cur, g_cur, path)
            if g_cur >= 6:
                continue

            for aid, prm, indexed_map in ops:
                if g_cur == 0 and (
                    is_blocked_fn(start_sig, aid, prm) or is_oscillating_fn(start_sig, aid, prm)
                ):
                    continue
                nxt_list = list(state_vals)
                changed_any = False
                for idx_k, v_map in indexed_map.items():
                    nv = self._predict_var(v_map, nxt_list[idx_k])
                    if nv is not None and nv != nxt_list[idx_k]:
                        nxt_list[idx_k] = nv
                        changed_any = True
                if not changed_any:
                    continue
                nxt_vals = tuple(nxt_list)
                ng = g_cur + 1
                prev_g = visited_best_g.get(nxt_vals)
                if prev_g is not None and prev_g <= ng:
                    continue
                visited_best_g[nxt_vals] = ng
                nh = sum(1 for a, b in zip(nxt_vals, goal_vals, strict=True) if a != b)
                tie += 1
                heapq.heappush(
                    pq,
                    (ng + nh, nh, ng, tie, nxt_vals, [*path, (aid, prm)]),
                )

        if best_reducing is not None and best_reducing[2]:
            return [(aid, prm, "abstract_counterfactual_model") for aid, prm in best_reducing[2]]
        return None

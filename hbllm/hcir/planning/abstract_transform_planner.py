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

from hbllm.hcir.planning.relational_operators import RelationalOperatorInducer

_MAX_TRACKED_STATES = 2048
_MAX_RECOVERY_DEPTH = 10
_MAX_RECOVERY_EXPANSIONS = 1024
_MAX_MODEL_VARS = 64
_MAX_MODELED_ACTIONS = 64
_MAX_SEARCH_CACHE = 256

try:
    import hbllm_simulation_engine as _sim_rs
except ImportError:  # pragma: no cover
    _sim_rs = None  # type: ignore[assignment]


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
        self.relational_inducer = RelationalOperatorInducer()
        self._model_version: int = 0
        self._search_cache: dict[
            tuple[Any, ...], list[tuple[str | int, dict[str, Any] | None, str]] | None
        ] = {}
        self._last_anchor_by_action: dict[tuple[str | int, str], tuple[str | None, str | None]] = {}

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Clear transient episode anchors while optionally preserving operator stats."""
        self.best_goal_dist = float("inf")
        self.best_goal_sig = None
        self.goal_dist_by_sig.clear()
        self._recent_edge = None
        self._search_cache.clear()
        self.relational_inducer.reset_episode(
            retain_knowledge=retain_knowledge, is_same_context=is_same_context
        )
        if not retain_knowledge or not is_same_context:
            self.action_delta_stats.clear()
            self.reversible_actions.clear()
            self.var_transitions.clear()
            self.var_model_accuracy.clear()
            self._observed_var_palette.clear()
            self._last_anchor_by_action.clear()
            self._model_version += 1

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
        use_native: bool = True,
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

        # B. Multi-hop BFS (up to depth 10 / 1024 expansions, Rust-accelerated) toward best_goal_sig or lower gdist
        has_regression = (
            self.best_goal_sig is not None
            and self.best_goal_sig != start_sig
            and curr_gdist > self.best_goal_dist + 1e-6
            and state_visit_counts.get(self.best_goal_sig, 0) < 4
        )
        rule_lbl = "abstract_recovery_hop" if has_regression else "abstract_transform_hop"

        if (
            use_native
            and _sim_rs is not None
            and hasattr(_sim_rs, "search_goal_descent_bfs")
            and len(transition_graph) <= _MAX_TRACKED_STATES
        ):
            sig_to_id: dict[bytes, int] = {start_sig: 0}
            for s_sig, out_edges in transition_graph.items():
                if s_sig not in sig_to_id:
                    sig_to_id[s_sig] = len(sig_to_id)
                for edge in out_edges.values():
                    if edge.next_sig not in sig_to_id:
                        sig_to_id[edge.next_sig] = len(sig_to_id)
            num_nodes = len(sig_to_id)
            adj: list[list[tuple[int, int, bool]]] = [[] for _ in range(num_nodes)]
            goal_dists = [float("inf")] * num_nodes
            visit_counts_vec = [0] * num_nodes
            edge_lookup: list[tuple[str | int, dict[str, Any] | None]] = []

            for s_sig, u_id in sig_to_id.items():
                gd = self.goal_dist_by_sig.get(s_sig)
                if gd is not None:
                    goal_dists[u_id] = float(gd)
                visit_counts_vec[u_id] = int(state_visit_counts.get(s_sig, 0))
                for (aid, pkey), edge in transition_graph.get(s_sig, {}).items():
                    if edge.is_failure or edge.changed_count == 0:
                        continue
                    v_id = sig_to_id.get(edge.next_sig)
                    if v_id is None or v_id == u_id:
                        continue
                    prm = param_registry.get(pkey)
                    if is_blocked_fn(s_sig, aid, prm):
                        continue
                    first_ok = True
                    if s_sig == start_sig and is_oscillating_fn(s_sig, aid, prm):
                        first_ok = False
                    eid = len(edge_lookup)
                    edge_lookup.append((aid, prm))
                    adj[u_id].append((v_id, eid, first_ok))

            best_node = (
                sig_to_id[self.best_goal_sig]
                if self.best_goal_sig is not None and self.best_goal_sig in sig_to_id
                else num_nodes
            )
            edge_path = _sim_rs.search_goal_descent_bfs(
                adj,
                goal_dists,
                visit_counts_vec,
                0,
                float(curr_gdist),
                best_node,
                bool(has_regression),
                _MAX_RECOVERY_DEPTH,
                _MAX_RECOVERY_EXPANSIONS,
                4,
            )
            if edge_path:
                return [(edge_lookup[eid][0], edge_lookup[eid][1], rule_lbl) for eid in edge_path]
            return None

        queue: deque[tuple[bytes, list[tuple[str | int, dict[str, Any] | None, str]]]] = deque(
            [(start_sig, [])]
        )
        seen: set[bytes] = {start_sig}
        pops = 0
        best_recovery: (
            tuple[float, int, list[tuple[str | int, dict[str, Any] | None, str]]] | None
        ) = None

        while queue and pops < _MAX_RECOVERY_EXPANSIONS:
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
        *,
        control_group: str | None = None,
        var_anchor: str | None = None,
    ) -> None:
        """Induce and validate empirical discrete variable transition stencils."""
        if not prev_vars or not curr_vars or len(prev_vars) > _MAX_MODEL_VARS:
            return
        for val in prev_vars.values():
            self._observed_var_palette.add(int(val))
        for val in curr_vars.values():
            self._observed_var_palette.add(int(val))

        changed_keys = [
            k for k in prev_vars if k in curr_vars and int(prev_vars[k]) != int(curr_vars[k])
        ]
        act_key = (action_id, param_key)
        existing = self.var_transitions.get(act_key)
        if existing and changed_keys:
            all_ok = True
            tested = 0
            for var_k, val_map in existing.items():
                if var_k not in prev_vars or var_k not in curr_vars:
                    continue
                pv_i = int(prev_vars[var_k])
                if pv_i not in val_map and len(val_map) < 3:
                    continue
                pred_v = self._predict_var(val_map, pv_i)
                if pred_v is not None:
                    tested += 1
                    if pred_v != int(curr_vars[var_k]):
                        all_ok = False
                        break
            if any(k not in existing for k in changed_keys):
                all_ok = False
                tested += 1
            if tested > 0:
                acc = self.var_model_accuracy.setdefault(act_key, [0.0, 0.0])
                acc[0] += 1.0
                if all_ok:
                    acc[1] += 1.0

        if control_group or var_anchor:
            self._last_anchor_by_action[act_key] = (control_group, var_anchor)
        elif act_key in self._last_anchor_by_action:
            control_group, var_anchor = self._last_anchor_by_action[act_key]

        if 1 <= len(changed_keys) <= 32:
            if (
                act_key not in self.var_transitions
                and len(self.var_transitions) >= _MAX_MODELED_ACTIONS
            ):
                self.var_transitions.pop(next(iter(self.var_transitions)), None)
            tmap = self.var_transitions.setdefault(act_key, {})
            for k in changed_keys:
                v_map = tmap.setdefault(str(k), {})
                v_map[int(prev_vars[k])] = int(curr_vars[k])
            self._model_version += 1

        if self.relational_inducer.observe_transition(
            prev_vars=prev_vars,
            action_id=action_id,
            control_group=control_group,
            var_anchor=var_anchor,
            curr_vars=curr_vars,
        ):
            self._model_version += 1

    def _python_search_counterfactual_vars(
        self,
        *,
        start_vals: tuple[int, ...],
        goal_vals: tuple[int, ...],
        ops_indexed: Sequence[Sequence[tuple[int, Sequence[tuple[int, int]]]]],
        blocked_first: set[int],
        max_depth: int = 6,
        max_expansions: int = 500,
    ) -> list[int] | None:
        d0 = sum(1 for a, b in zip(start_vals, goal_vals, strict=True) if a != b)
        if d0 == 0:
            return None
        ops_maps: list[list[tuple[int, dict[int, int]]]] = [
            [(idx_k, dict(pairs)) for idx_k, pairs in op] for op in ops_indexed
        ]
        tie = 0
        pq: list[tuple[int, int, int, int, tuple[int, ...], list[int]]] = [
            (d0, d0, 0, tie, start_vals, [])
        ]
        visited_best_g: dict[tuple[int, ...], int] = {start_vals: 0}
        expansions = 0
        best_reducing: tuple[int, int, list[int]] | None = None

        while pq and expansions < max_expansions:
            _, h_cur, g_cur, _, state_vals, path = heapq.heappop(pq)
            expansions += 1
            if h_cur == 0 and path:
                return path
            if state_vals != start_vals and h_cur < d0 and path:
                if best_reducing is None or (h_cur, g_cur) < (best_reducing[0], best_reducing[1]):
                    best_reducing = (h_cur, g_cur, path)
            if g_cur >= max_depth:
                continue

            for op_idx, op_rules in enumerate(ops_maps):
                if g_cur == 0 and op_idx in blocked_first:
                    continue
                nxt_list = list(state_vals)
                changed_any = False
                for idx_k, v_map in op_rules:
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
                    (ng + nh, nh, ng, tie, nxt_vals, [*path, op_idx]),
                )

        if best_reducing is not None and best_reducing[2]:
            return best_reducing[2]
        return None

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
        binding_attributes: Mapping[str, Mapping[str, Any]] | None = None,
        use_native: bool = True,
    ) -> list[tuple[str | int, dict[str, Any] | None, str]] | None:
        """Bounded best-first counterfactual rollout over grounded & lifted var transitions."""
        shared_keys = tuple(sorted(k for k in target_vars if k in curr_vars))
        if not shared_keys or len(shared_keys) > _MAX_MODEL_VARS:
            return None
        start_vals = tuple(int(curr_vars[k]) for k in shared_keys)
        goal_vals = tuple(int(target_vars[k]) for k in shared_keys)
        d0 = sum(1 for a, b in zip(start_vals, goal_vals, strict=True) if a != b)
        if d0 == 0:
            return None
        idx_by_key = {k: i for i, k in enumerate(shared_keys)}

        ops: list[
            tuple[str | int, dict[str, Any] | None, str, Mapping[str, Mapping[int, int]]]
        ] = []
        seen_ops: set[tuple[str | int, str]] = set()
        for aid, prm in available_candidates:
            pk = param_key_fn(prm)
            ak = (aid, pk)
            if ak in seen_ops:
                continue
            seen_ops.add(ak)
            tmap_grounded: Mapping[str, Mapping[int, int]] | None = self.var_transitions.get(ak)
            tmap: dict[str, dict[int, int]] | None = (
                {
                    str(k): {int(ov): int(nv) for ov, nv in vm.items()}
                    for k, vm in tmap_grounded.items()
                }
                if tmap_grounded is not None
                else None
            )
            if tmap is not None:
                acc = self.var_model_accuracy.get(ak)
                if acc is not None and acc[0] >= 4.0 and (acc[1] / acc[0]) < 0.40:
                    continue
            if binding_attributes is not None and pk:
                raw_attr = binding_attributes.get(f"{aid}:{pk}") or binding_attributes.get(pk)
                if isinstance(raw_attr, Mapping):
                    grp = (
                        str(raw_attr["control_group"])
                        if raw_attr.get("control_group") is not None
                        else None
                    )
                    anc = (
                        str(raw_attr["var_anchor"])
                        if raw_attr.get("var_anchor") is not None
                        else None
                    )
                    rel_tmap = self.relational_inducer.predict_operator_for_anchor(
                        action_id=aid,
                        control_group=grp,
                        var_anchor=anc,
                        state_var_keys=shared_keys,
                    )
                    if rel_tmap:
                        if tmap is None:
                            tmap = rel_tmap
                        else:
                            for rk, r_vm in rel_tmap.items():
                                dst_vm = tmap.setdefault(rk, {})
                                for rov, rnv in r_vm.items():
                                    if rov not in dst_vm:
                                        dst_vm[rov] = rnv
            if not tmap:
                continue
            if any(k in idx_by_key for k in tmap):
                ops.append((aid, dict(prm) if prm else None, pk, tmap))

        if not ops:
            return None
        if len(ops) == 1:
            aid0, prm0, _, tmap0 = ops[0]
            if is_blocked_fn(start_sig, aid0, prm0) or is_oscillating_fn(start_sig, aid0, prm0):
                return None
            lst0 = list(start_vals)
            for k, v_map in tmap0.items():
                idx_k = idx_by_key.get(k)
                if idx_k is None:
                    continue
                nv = self._predict_var(v_map, lst0[idx_k])
                if nv is not None:
                    lst0[idx_k] = nv
            d1 = sum(1 for a, b in zip(lst0, goal_vals, strict=True) if a != b)
            if d1 < d0:
                return [(aid0, prm0, "abstract_counterfactual_model")]
            return None

        blocked_first: list[int] = []
        ops_indexed: list[list[tuple[int, list[tuple[int, int]]]]] = []
        for idx_op, (aid, prm, _, op_tmap) in enumerate(ops):
            if is_blocked_fn(start_sig, aid, prm) or is_oscillating_fn(start_sig, aid, prm):
                blocked_first.append(idx_op)
            op_entries = [
                (idx_by_key[k], sorted((int(ov), int(nv)) for ov, nv in v_map.items()))
                for k, v_map in sorted(op_tmap.items())
                if k in idx_by_key
            ]
            ops_indexed.append(op_entries)

        depth_lim = 12 if len(ops) <= 12 else 9
        exp_lim = 2500 if len(ops) <= 12 else 1000
        cache_key = (
            start_vals,
            goal_vals,
            tuple((aid, pk) for aid, _, pk, _ in ops),
            tuple(blocked_first),
            self._model_version,
            use_native,
            depth_lim,
        )
        if cache_key in self._search_cache:
            return self._search_cache[cache_key]

        op_path: list[int] | None = None
        if use_native and _sim_rs is not None and hasattr(_sim_rs, "search_counterfactual_vars"):
            try:
                palette_list = sorted(self._observed_var_palette)
                op_path = _sim_rs.search_counterfactual_vars(
                    list(start_vals),
                    list(goal_vals),
                    ops_indexed,
                    blocked_first,
                    palette_list,
                    depth_lim,
                    exp_lim,
                )
            except Exception:
                op_path = None
        if op_path is None and (
            not use_native or _sim_rs is None or not hasattr(_sim_rs, "search_counterfactual_vars")
        ):
            op_path = self._python_search_counterfactual_vars(
                start_vals=start_vals,
                goal_vals=goal_vals,
                ops_indexed=ops_indexed,
                blocked_first=set(blocked_first),
                max_depth=depth_lim,
                max_expansions=exp_lim,
            )

        res: list[tuple[str | int, dict[str, Any] | None, str]] | None = None
        if op_path:
            res = [(ops[i][0], ops[i][1], "abstract_counterfactual_model") for i in op_path]
        if len(self._search_cache) >= _MAX_SEARCH_CACHE:
            self._search_cache.pop(next(iter(self._search_cache)), None)
        self._search_cache[cache_key] = res
        return res

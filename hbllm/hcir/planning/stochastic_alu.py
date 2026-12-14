"""Layer-0 Stochastic Shortest-Path (SSP) Bellman risk-backup ALU with Rust/Python parity."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from hbllm.hcir.planning.synergies import MoveAct, PlanHop, is_axial_adjacent

try:
    import hbllm_simulation_engine as _sim_engine_rs

    _RUST_SSP_FN = getattr(_sim_engine_rs, "solve_stochastic_shortest_path", None)
except Exception:  # pragma: no cover - optional native crate
    _RUST_SSP_FN = None

_SSP_INF = 1_000_000.0


def build_empirical_action_kernels(
    move_acts: Sequence[MoveAct],
    motion_histograms: Mapping[tuple[str | int, str], Mapping[tuple[int, int], int]],
    *,
    global_slip_rate: float,
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
) -> list[list[tuple[int, int, float]]]:
    """Build normalized displacement probability distributions per calibrated motion action."""
    raw_slip = float(global_slip_rate)
    slip_p = max(0.0, min(0.5, raw_slip)) if math.isfinite(raw_slip) else 0.0
    prior_weight = 2.0
    kernels: list[list[tuple[int, int, float]]] = []
    for aid, prm, (nom_dr, nom_dc) in move_acts:
        hist = motion_histograms.get((aid, param_key_fn(prm)), {})
        total = sum(cnt for cnt in hist.values() if cnt > 0)
        nom_i = (int(nom_dr), int(nom_dc))
        ortho_a = (int(nom_dc), int(nom_dr))
        ortho_b = (-int(nom_dc), -int(nom_dr))
        if slip_p > 0.03:
            weights: dict[tuple[int, int], float] = {}
            for dvec, prior_p in (
                (nom_i, 1.0 - slip_p),
                (ortho_a, 0.5 * slip_p),
                (ortho_b, 0.5 * slip_p),
            ):
                weights[dvec] = weights.get(dvec, 0.0) + prior_weight * prior_p
            for dvec, cnt in hist.items():
                if cnt > 0:
                    key = (int(dvec[0]), int(dvec[1]))
                    weights[key] = weights.get(key, 0.0) + float(cnt)
            w_sum = sum(weights.values())
            if w_sum > 0.0:
                kernels.append([(dr, dc, w / w_sum) for (dr, dc), w in weights.items() if w > 0.0])
            else:
                kernels.append([(nom_i[0], nom_i[1], 1.0)])
        elif total <= 0:
            kernels.append([(nom_i[0], nom_i[1], 1.0)])
        else:
            kernels.append(
                [
                    (int(d[0]), int(d[1]), float(cnt) / float(total))
                    for d, cnt in hist.items()
                    if cnt > 0
                ]
            )
    return kernels


def solve_stochastic_shortest_path_py(
    height: int,
    width: int,
    start_r: int,
    start_c: int,
    target_cells: Sequence[tuple[int, int]],
    obstacles: Sequence[bool],
    lethal_costs: Sequence[float],
    action_kernels: Sequence[Sequence[tuple[int, int, float]]],
    first_blocked: Sequence[bool],
    adj_only: bool,
    step_stride: int,
    max_iters: int = 128,
    max_plan_len: int = 64,
) -> list[int] | None:
    """Pure-Python Gauss-Seidel Bellman SSP solver matching `rust/simulation_engine` parity."""
    n_sq = height * width
    if (
        height <= 0
        or width <= 0
        or not (0 <= start_r < height and 0 <= start_c < width)
        or len(obstacles) != n_sq
        or len(lethal_costs) != n_sq
        or not action_kernels
        or len(first_blocked) != len(action_kernels)
        or max_plan_len <= 0
    ):
        return None
    for cost in lethal_costs:
        if not math.isfinite(cost) or cost < 0.0:
            return None
    for kernel in action_kernels:
        if not kernel:
            continue
        p_sum = 0.0
        for _, _, prob in kernel:
            if not math.isfinite(prob) or prob < 0.0:
                return None
            p_sum += prob
        if abs(p_sum - 1.0) > 1e-3:
            return None

    is_goal = [False] * n_sq
    if adj_only:
        for r in range(height):
            for c in range(width):
                sq = r * width + c
                if obstacles[sq] or lethal_costs[sq] > 0.0:
                    continue
                if any(is_axial_adjacent((r, c), tc, step_stride) for tc in target_cells):
                    is_goal[sq] = True
    else:
        for tr, tc in target_cells:
            if 0 <= tr < height and 0 <= tc < width:
                sq = tr * width + tc
                if not obstacles[sq] and lethal_costs[sq] <= 0.0:
                    is_goal[sq] = True

    if not any(is_goal):
        return None

    start_sq = start_r * width + start_c
    if is_goal[start_sq]:
        return None
    val = [0.0 if is_goal[sq] else _SSP_INF for sq in range(n_sq)]

    def _eval_q(sq: int, a_idx: int) -> float:
        cr, cc = divmod(sq, width)
        kernel = action_kernels[a_idx]
        if not kernel:
            return _SSP_INF
        p_stay = 0.0
        exp_non_stay = 0.0
        for dr, dc, prob in kernel:
            if prob <= 0.0:
                continue
            if dr == 0 and dc == 0:
                p_stay += prob
                continue
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < height and 0 <= nc < width):
                p_stay += prob
                continue
            nxt = nr * width + nc
            if obstacles[nxt]:
                p_stay += prob
            elif lethal_costs[nxt] > 0.0:
                exp_non_stay += prob * lethal_costs[nxt]
            elif is_goal[nxt]:
                exp_non_stay += 0.0
            else:
                exp_non_stay += prob * val[nxt]
        if p_stay >= 0.999:
            return _SSP_INF
        return min(_SSP_INF, (1.0 + exp_non_stay) / (1.0 - p_stay))

    n_acts = len(action_kernels)
    for _ in range(max(1, max_iters)):
        max_delta = 0.0
        for sq in range(n_sq):
            if obstacles[sq] or lethal_costs[sq] > 0.0 or is_goal[sq]:
                continue
            best_q = _SSP_INF
            for a_idx in range(n_acts):
                q = _eval_q(sq, a_idx)
                if q < best_q:
                    best_q = q
            delta = abs(val[sq] - best_q)
            if delta > max_delta:
                max_delta = delta
            val[sq] = best_q
        if max_delta < 1e-3:
            break

    path: list[int] = []
    cur_sq = start_sq
    seen_rollout = {cur_sq}
    reached_goal = False
    for step_idx in range(max_plan_len):
        best_a = -1
        best_q = _SSP_INF
        best_nxt = -1
        cr, cc = divmod(cur_sq, width)
        for a_idx in range(n_acts):
            if step_idx == 0 and first_blocked[a_idx]:
                continue
            kernel = action_kernels[a_idx]
            if not kernel:
                continue
            dr, dc, _ = max(kernel, key=lambda item: item[2])
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            nxt_sq = nr * width + nc
            if obstacles[nxt_sq] or lethal_costs[nxt_sq] > 0.0 or nxt_sq in seen_rollout:
                continue
            q = _eval_q(cur_sq, a_idx)
            if q < best_q - 1e-9:
                best_q = q
                best_a = a_idx
                best_nxt = nxt_sq
        if best_a < 0 or best_nxt < 0 or best_q >= 0.9 * _SSP_INF:
            break
        path.append(best_a)
        if is_goal[best_nxt]:
            reached_goal = True
            break
        seen_rollout.add(best_nxt)
        cur_sq = best_nxt

    return path if (reached_goal and path) else None


def plan_stochastic_shortest_path(
    *,
    start: tuple[int, int],
    target_cells: set[tuple[int, int]],
    shape: tuple[int, int],
    move_acts: Sequence[MoveAct],
    obstacles: set[tuple[int, int]],
    other_entities: set[tuple[int, int]],
    fatal_cells: set[tuple[int, int]],
    cell_risk_map: Mapping[tuple[int, int], float],
    motion_histograms: Mapping[tuple[str | int, str], Mapping[tuple[int, int], int]],
    global_slip_rate: float,
    first_step_blocked_fn: Callable[[str | int, dict[str, Any] | None], bool],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
    adj_only: bool,
    step_stride: int,
    max_iters: int = 128,
    max_plan_len: int = 64,
    use_native: bool = True,
) -> list[PlanHop] | None:
    """Solve risk-aware SSP shortest path using Rust ALU with identical Python fallback."""
    H, W = shape
    if H <= 0 or W <= 0 or not move_acts or not target_cells:
        return None
    sr, sc = start
    if not (0 <= sr < H and 0 <= sc < W):
        return None

    obs_flat = [False] * (H * W)
    for rr, cc in obstacles:
        if 0 <= rr < H and 0 <= cc < W:
            obs_flat[rr * W + cc] = True

    lethal_flat = [0.0] * (H * W)
    for rr, cc in other_entities:
        if (rr, cc) not in target_cells and 0 <= rr < H and 0 <= cc < W:
            lethal_flat[rr * W + cc] = max(lethal_flat[rr * W + cc], 500.0)
    for rr, cc in fatal_cells:
        if 0 <= rr < H and 0 <= cc < W:
            lethal_flat[rr * W + cc] = max(lethal_flat[rr * W + cc], 5000.0)
    for (rr, cc), risk in cell_risk_map.items():
        if risk > 0.0 and 0 <= rr < H and 0 <= cc < W:
            lethal_flat[rr * W + cc] = max(lethal_flat[rr * W + cc], float(risk))

    kernels = build_empirical_action_kernels(
        move_acts,
        motion_histograms,
        global_slip_rate=global_slip_rate,
        param_key_fn=param_key_fn,
    )
    first_blocked = [bool(first_step_blocked_fn(aid, prm)) for aid, prm, _ in move_acts]
    t_cells = [(int(r), int(c)) for (r, c) in target_cells if 0 <= r < H and 0 <= c < W]

    if use_native and _RUST_SSP_FN is not None:
        act_idxs = _RUST_SSP_FN(
            H,
            W,
            int(sr),
            int(sc),
            t_cells,
            obs_flat,
            lethal_flat,
            kernels,
            first_blocked,
            bool(adj_only),
            int(step_stride),
            int(max_iters),
            int(max_plan_len),
        )
    else:
        act_idxs = solve_stochastic_shortest_path_py(
            H,
            W,
            int(sr),
            int(sc),
            t_cells,
            obs_flat,
            lethal_flat,
            kernels,
            first_blocked,
            bool(adj_only),
            int(step_stride),
            int(max_iters),
            int(max_plan_len),
        )

    if not act_idxs:
        return None
    return [(move_acts[i][0], move_acts[i][1], "pursuit_hop") for i in act_idxs]


__all__ = [
    "build_empirical_action_kernels",
    "plan_stochastic_shortest_path",
    "solve_stochastic_shortest_path_py",
]

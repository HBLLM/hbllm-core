"""Layer-0 Stochastic Shortest-Path (SSP) Bellman risk-backup ALU with Rust/Python parity."""

from __future__ import annotations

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
    slip_p = max(0.0, min(0.5, float(global_slip_rate)))
    kernels: list[list[tuple[int, int, float]]] = []
    for aid, prm, (nom_dr, nom_dc) in move_acts:
        hist = motion_histograms.get((aid, param_key_fn(prm)), {})
        total = sum(hist.values())
        if total <= 0:
            if slip_p > 0.03:
                kernels.append(
                    [
                        (int(nom_dr), int(nom_dc), 1.0 - slip_p),
                        (int(nom_dc), int(nom_dr), 0.5 * slip_p),
                        (int(-nom_dc), int(-nom_dr), 0.5 * slip_p),
                    ]
                )
            else:
                kernels.append([(int(nom_dr), int(nom_dc), 1.0)])
            continue

        probs: dict[tuple[int, int], float] = {
            (int(d[0]), int(d[1])): float(cnt) / float(total) for d, cnt in hist.items() if cnt > 0
        }
        # If global stochastic slip is active but this direction has only nominal samples so far,
        # smooth in symmetric orthogonal wind outcomes so hazard clearance stays conservative.
        if len(probs) == 1 and slip_p > 0.03:
            only_dr, only_dc = next(iter(probs))
            kernels.append(
                [
                    (only_dr, only_dc, 1.0 - slip_p),
                    (only_dc, only_dr, 0.5 * slip_p),
                    (-only_dc, -only_dr, 0.5 * slip_p),
                ]
            )
        else:
            kernels.append([(dr, dc, p) for (dr, dc), p in probs.items()])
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
                if not obstacles[sq]:
                    is_goal[sq] = True

    if not any(is_goal):
        return None

    start_sq = start_r * width + start_c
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
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < height and 0 <= nc < width):
                p_stay += prob
                continue
            nxt = nr * width + nc
            if obstacles[nxt]:
                p_stay += prob
            elif is_goal[nxt]:
                exp_non_stay += 0.0
            elif lethal_costs[nxt] > 0.0:
                exp_non_stay += prob * lethal_costs[nxt]
            else:
                exp_non_stay += prob * val[nxt]
        if p_stay >= 0.999:
            return _SSP_INF
        return min(_SSP_INF, (1.0 + exp_non_stay) / (1.0 - p_stay))

    n_acts = len(action_kernels)
    for _ in range(max(1, max_iters)):
        max_delta = 0.0
        for sq in range(n_sq):
            if obstacles[sq] or lethal_costs[sq] > 0.0:
                continue
            if is_goal[sq] and sq != start_sq:
                continue
            best_q = _SSP_INF
            for a_idx in range(n_acts):
                if sq == start_sq and first_blocked[a_idx]:
                    continue
                q = _eval_q(sq, a_idx)
                if q < best_q:
                    best_q = q
            if sq != start_sq:
                delta = abs(val[sq] - best_q)
                if delta > max_delta:
                    max_delta = delta
                val[sq] = best_q
        if max_delta < 1e-3:
            break

    path: list[int] = []
    cur_sq = start_sq
    seen_rollout = {cur_sq}
    for step_idx in range(max_plan_len):
        best_a = -1
        best_q = _SSP_INF
        for a_idx in range(n_acts):
            if step_idx == 0 and first_blocked[a_idx]:
                continue
            q = _eval_q(cur_sq, a_idx)
            if q < best_q - 1e-9:
                best_q = q
                best_a = a_idx
        if best_a < 0 or best_q >= 0.9 * _SSP_INF:
            break
        kernel = action_kernels[best_a]
        if not kernel:
            break
        dr, dc, _ = max(kernel, key=lambda item: item[2])
        nr, nc = (cur_sq // width) + dr, (cur_sq % width) + dc
        if not (0 <= nr < height and 0 <= nc < width):
            break
        nxt_sq = nr * width + nc
        if obstacles[nxt_sq] or lethal_costs[nxt_sq] > 0.0:
            break
        path.append(best_a)
        if is_goal[nxt_sq] or nxt_sq in seen_rollout:
            break
        seen_rollout.add(nxt_sq)
        cur_sq = nxt_sq

    return path if path else None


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

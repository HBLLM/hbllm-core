"""Layer-0 Space-Time A* (r, c, t) Planner for Dynamic Multi-Agent & Moving-Hazard Avoidance."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from hbllm.hcir.planning.synergies import MoveAct, PlanHop, is_axial_adjacent, is_entity_of_kind


def predict_dynamic_tracks(
    *,
    tracks: Mapping[int, Any],
    shape: tuple[int, int],
    obstacles: set[tuple[int, int]],
    horizon: int,
    fatal_features: set[int],
    fatal_shapes: set[tuple[int, int]],
    feature_risk_fn: Callable[[int], float] | None = None,
    intent_predictor: Any | None = None,
) -> tuple[
    list[set[tuple[int, int]]],
    list[set[tuple[int, int]]],
    list[set[tuple[int, int]]],
]:
    """Roll out tracked moving entities with wall-reflection bounce across `0..horizon`.

    Returns `(lethal_at, neutral_at, caution_at)` indexed by `t in 0..horizon`.
    """
    H, W = shape
    lethal_at: list[set[tuple[int, int]]] = [set() for _ in range(horizon + 1)]
    neutral_at: list[set[tuple[int, int]]] = [set() for _ in range(horizon + 1)]
    caution_at: list[set[tuple[int, int]]] = [set() for _ in range(horizon + 1)]

    for tid, tr in tracks.items():
        vx, vy = float(tr.vel[0]), float(tr.vel[1])
        if abs(vx) <= 0.15 and abs(vy) <= 0.15:
            continue
        ef = int(tr.feat)
        ent_desc = {"feat": ef, "size": tr.size, "shape": tr.shape}
        risk = feature_risk_fn(ef) if feature_risk_fn is not None else 0.0
        is_lethal = bool(
            tr.is_fatal or is_entity_of_kind(ent_desc, fatal_features, fatal_shapes) or risk >= 0.45
        )
        # Discretize unit grid velocity with clean bounce support
        dr = int(round(vx))
        dc = int(round(vy))
        if dr == 0 and dc == 0:
            dr = (
                1 if abs(vx) >= abs(vy) and vx > 0 else (-1 if abs(vx) >= abs(vy) and vx < 0 else 0)
            )
            dc = 1 if dr == 0 and vy > 0 else (-1 if dr == 0 and vy < 0 else 0)

        cr = max(0, min(H - 1, int(round(float(tr.pos[0])))))
        cc = max(0, min(W - 1, int(round(float(tr.pos[1])))))
        target_buckets = lethal_at if is_lethal else neutral_at
        target_buckets[0].add((cr, cc))

        # Include ToM-projected uncertainty halo in early horizon
        caution_rad = 1.0
        if intent_predictor is not None:
            _, _, _, _, rad_eff = intent_predictor.project_threat(
                tid,
                float(tr.pos[0]),
                float(tr.pos[1]),
                vx,
                vy,
                float(getattr(tr, "radius", 0.5) or 0.5),
            )
            caution_rad = max(1.0, rad_eff)

        vr, vc = dr, dc
        for t in range(1, horizon + 1):
            nr, nc = cr + vr, cc + vc
            if not (0 <= nr < H and 0 <= nc < W) or (nr, nc) in obstacles:
                vr, vc = -vr, -vc
                rr, rc = cr + vr, cc + vc
                if 0 <= rr < H and 0 <= rc < W and (rr, rc) not in obstacles:
                    nr, nc = rr, rc
                else:
                    nr, nc = cr, cc
            cr, cc = nr, nc
            target_buckets[t].add((cr, cc))
            if is_lethal and t <= 3:
                spread = 1 if caution_rad < 1.35 else 2
                for ar in range(-spread, spread + 1):
                    for ac in range(-spread, spread + 1):
                        if 0 < abs(ar) + abs(ac) <= spread:
                            sr, sc = cr + ar, cc + ac
                            if 0 <= sr < H and 0 <= sc < W and (sr, sc) not in obstacles:
                                caution_at[t].add((sr, sc))

    return lethal_at, neutral_at, caution_at


def plan_spacetime_reach(
    *,
    start: tuple[int, int],
    target_cells: set[tuple[int, int]],
    shape: tuple[int, int],
    move_acts: Sequence[MoveAct],
    wait_action: tuple[str | int, dict[str, Any] | None] | None,
    obstacles: set[tuple[int, int]],
    static_fatal_cells: set[tuple[int, int]],
    static_other_entities: set[tuple[int, int]],
    tracks: Mapping[int, Any],
    intent_predictor: Any | None,
    fatal_features: set[int],
    fatal_shapes: set[tuple[int, int]],
    first_step_blocked_fn: Callable[[str | int, dict[str, Any] | None], bool],
    adj_only: bool = False,
    step_stride: int = 1,
    feature_risk_fn: Callable[[int], float] | None = None,
    horizon: int = 28,
    max_expansions: int = 4500,
) -> list[PlanHop] | None:
    """Compute collision-free time-indexed Space-Time A* path `(r, c, t)` with wait & alcove yields."""
    H, W = shape
    sr, sc = start
    if H <= 0 or W <= 0 or not (0 <= sr < H and 0 <= sc < W) or not target_cells or not move_acts:
        return None

    lethal_at, neutral_at, caution_at = predict_dynamic_tracks(
        tracks=tracks,
        shape=shape,
        obstacles=obstacles | static_fatal_cells,
        horizon=horizon,
        fatal_features=fatal_features,
        fatal_shapes=fatal_shapes,
        feature_risk_fn=feature_risk_fn,
        intent_predictor=intent_predictor,
    )

    def _goal_reached(pos: tuple[int, int], t: int) -> bool:
        if t == 0:
            return False
        if adj_only:
            return any(is_axial_adjacent(pos, tc, step_stride) for tc in target_cells)
        return pos in target_cells

    def _heur(pos: tuple[int, int]) -> int:
        return min(abs(pos[0] - tr) + abs(pos[1] - tc) for tr, tc in target_cells)

    pq: list[tuple[float, float, int, tuple[int, int, int], list[PlanHop]]] = [
        (float(_heur(start)), 0.0, 0, (sr, sc, 0), [])
    ]
    best_g: dict[tuple[int, int, int], float] = {(sr, sc, 0): 0.0}
    ctr = 0
    expansions = 0

    while pq and expansions < max_expansions:
        _, g_cost, _, (cr, cc, t), path = heapq.heappop(pq)
        if g_cost > best_g.get((cr, cc, t), float("inf")) + 1e-9:
            continue
        expansions += 1
        if _goal_reached((cr, cc), t):
            return path
        if t >= horizon:
            continue
        nt = t + 1

        for aid, prm, (dr, dc) in move_acts:
            if t == 0 and first_step_blocked_fn(aid, prm):
                continue
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            nxt = (nr, nc)
            if nxt in obstacles or nxt in static_fatal_cells:
                continue
            if nxt not in target_cells and nxt in static_other_entities:
                continue
            # Lethal agents occupy nxt at t (step-into) or advance onto nxt at t+1.
            if nxt in lethal_at[t] or nxt in lethal_at[nt]:
                continue
            # Neutral blockers occupy nxt at t (impassable now) or swap/converge at t+1.
            if nxt in neutral_at[t] or (nxt in neutral_at[nt] and nxt not in target_cells):
                continue

            step_cost = 1.0 + (4.0 if nxt in caution_at[nt] else 0.0)
            ng = g_cost + step_cost
            st_key = (nr, nc, nt)
            if ng < best_g.get(st_key, float("inf")) - 1e-9:
                best_g[st_key] = ng
                ctr += 1
                heapq.heappush(
                    pq,
                    (
                        ng + float(_heur(nxt)),
                        ng,
                        ctr,
                        st_key,
                        [*path, (aid, prm, "spacetime_hop")],
                    ),
                )

        # Explicit WAIT transition in place if a non-motion action is calibrated
        if wait_action is not None:
            w_aid, w_prm = wait_action
            if not (t == 0 and first_step_blocked_fn(w_aid, w_prm)):
                cur = (cr, cc)
                if cur not in lethal_at[nt] and cur not in neutral_at[nt]:
                    step_cost = 1.05 + (3.0 if cur in caution_at[nt] else 0.0)
                    ng = g_cost + step_cost
                    st_key = (cr, cc, nt)
                    if ng < best_g.get(st_key, float("inf")) - 1e-9:
                        best_g[st_key] = ng
                        ctr += 1
                        heapq.heappush(
                            pq,
                            (
                                ng + float(_heur(cur)),
                                ng,
                                ctr,
                                st_key,
                                [*path, (w_aid, w_prm, "spacetime_wait")],
                            ),
                        )

    # Immediate 1-step survival evasion if current square is threatened at t=1
    cur = (sr, sc)
    if cur in lethal_at[1] or cur in caution_at[1]:
        best_evade: tuple[float, PlanHop] | None = None
        for aid, prm, (dr, dc) in move_acts:
            if first_step_blocked_fn(aid, prm):
                continue
            nr, nc = sr + dr, sc + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            nxt = (nr, nc)
            if (
                nxt in obstacles
                or nxt in static_fatal_cells
                or (nxt not in target_cells and nxt in static_other_entities)
                or nxt in lethal_at[0]
                or nxt in lethal_at[1]
                or nxt in neutral_at[0]
            ):
                continue
            score = float(_heur(nxt)) + (4.0 if nxt in caution_at[1] else 0.0)
            if best_evade is None or score < best_evade[0]:
                best_evade = (score, (aid, prm, "spacetime_evade"))
        if best_evade is not None:
            return [best_evade[1]]

    return None


__all__ = ["plan_spacetime_reach", "predict_dynamic_tracks"]

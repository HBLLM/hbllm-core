"""Composable domain-blind primitives for empirical dynamics assimilation and attribution.

Follows the two-tier control model used across `hbllm.hcir.planning`:
- Small, single-purpose "finger" primitives calibrate grid/metric motion vectors, classify
  non-motion actions, discover coupled object motion, track probe state, and attribute
  terminal failures or successes without hardcoded domain assumptions.
- Coordinated group steps in `UniversalSymbolicPlanner._assimilate_empirical_dynamics` compose
  these primitives with shallow nesting and zero duplicate geometry logic.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import Any

Vector2I = tuple[int, int]
Vector2F = tuple[float, float]
BindingKey = tuple[str | int, str]
EntityPosKey = tuple[Vector2I, int]


def _extract_pg_entity_cells(ent: Mapping[str, Any]) -> set[Vector2I]:
    """Return perceptual-graph low-res lattice cells covered by an entity descriptor."""
    raw = ent.get("cells") or (ent.get("pos", ()),)
    out: set[Vector2I] = set()
    for pt in raw:
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            out.add((int(pt[0]), int(pt[1])))
    return out


def _extract_entity_shape(ent: Mapping[str, Any]) -> Vector2I | None:
    raw_shp = ent.get("shape")
    if isinstance(raw_shp, (list, tuple)) and len(raw_shp) == 2:
        return (int(raw_shp[0]), int(raw_shp[1]))
    return None


def calibrate_grid_displacement(
    *,
    prev_facts: Mapping[str, Any],
    curr_facts: Mapping[str, Any],
    b_key: BindingKey,
    pkey: str,
    is_failure: bool,
    is_success: bool,
    motion_vectors: dict[BindingKey, Vector2I],
    non_motion_actions: set[BindingKey],
    motion_histograms: dict[BindingKey, dict[Vector2I, int]] | None = None,
) -> tuple[bool, int, int]:
    """Update discrete grid displacement calibration for unparameterized actions."""
    if is_failure or is_success:
        return False, 0, 0
    p_er, p_ec = prev_facts.get("ego_r"), prev_facts.get("ego_c")
    c_er, c_ec = curr_facts.get("ego_r"), curr_facts.get("ego_c")
    if not (
        isinstance(p_er, int)
        and isinstance(p_ec, int)
        and isinstance(c_er, int)
        and isinstance(c_ec, int)
    ):
        return False, 0, 0

    dr_obs = c_er - p_er
    dc_obs = c_ec - p_ec
    if (dr_obs == 0 and dc_obs == 0) or pkey:
        return False, dr_obs, dc_obs

    vec = (int(dr_obs), int(dc_obs))
    if motion_histograms is not None:
        hist = motion_histograms.setdefault(b_key, {})
        hist[vec] = hist.get(vec, 0) + 1
        weighted_cands: list[tuple[int, int, float, str, Vector2I, BindingKey]] = []
        unparam_keys: list[BindingKey] = []
        for k, k_hist in motion_histograms.items():
            if k[1] != "" or not k_hist:
                continue
            unparam_keys.append(k)
            k_total = max(1, sum(k_hist.values()))
            for kv, kcnt in k_hist.items():
                stride = abs(kv[0]) + abs(kv[1])
                if kcnt <= 0:
                    continue
                is_compact = 0 if stride <= 4 else (1 if stride <= 6 else 2)
                weighted_cands.append(
                    (is_compact, -int(kcnt), -float(kcnt) / float(k_total), str(k), kv, k)
                )
        # Assign unparameterized motion vectors via compact stride & descending support without collisions first
        weighted_cands.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
        claimed_keys: set[BindingKey] = set()
        claimed_vecs: set[Vector2I] = set()
        for _, _, _, _, cand_vec, cand_key in weighted_cands:
            if cand_key in claimed_keys or cand_vec in claimed_vecs:
                continue
            motion_vectors[cand_key] = cand_vec
            claimed_keys.add(cand_key)
            claimed_vecs.add(cand_vec)
        for cand_key in unparam_keys:
            if cand_key not in claimed_keys:
                k_hist = motion_histograms[cand_key]
                compact = {
                    kv: cnt
                    for kv, cnt in k_hist.items()
                    if abs(kv[0]) + abs(kv[1]) <= 6 or cnt >= 2
                }
                src_hist = compact or k_hist
                motion_vectors[cand_key] = max(src_hist.items(), key=lambda kv: kv[1])[0]
    else:
        motion_vectors[b_key] = vec
    non_motion_actions.discard(b_key)
    return True, dr_obs, dc_obs


def assimilate_metric_displacement(
    *,
    prev_facts: Mapping[str, Any],
    curr_facts: Mapping[str, Any],
    b_key: BindingKey,
    changed_count: int,
    is_failure: bool,
    is_success: bool,
    saw_rotation: bool,
    metric_vectors: dict[BindingKey, Vector2F],
    metric_step_blocked: dict[Vector2F, set[BindingKey]],
    non_motion_actions: set[BindingKey],
) -> bool:
    """Update continuous Cartesian displacement estimates and blocked-step positions."""
    if is_failure or is_success or saw_rotation:
        return False
    p_ax, p_ay = prev_facts.get("agent_x"), prev_facts.get("agent_y")
    c_ax, c_ay = curr_facts.get("agent_x"), curr_facts.get("agent_y")
    if not (
        isinstance(p_ax, (int, float))
        and isinstance(p_ay, (int, float))
        and isinstance(c_ax, (int, float))
        and isinstance(c_ay, (int, float))
    ):
        return False

    dx = round(float(c_ax) - float(p_ax), 3)
    dy = round(float(c_ay) - float(p_ay), 3)
    if abs(dx) > 1e-4 or abs(dy) > 1e-4:
        metric_vectors[b_key] = (dx, dy)
        non_motion_actions.discard(b_key)
        return True
    if changed_count == 0 and b_key in metric_vectors:
        pos_key = (round(float(p_ax), 2), round(float(p_ay), 2))
        metric_step_blocked.setdefault(pos_key, set()).add(b_key)
    return False


def classify_unparameterized_non_motion(
    *,
    prev_facts: Mapping[str, Any],
    action_id: str | int,
    b_key: BindingKey,
    pkey: str,
    changed_count: int,
    is_failure: bool,
    is_success: bool,
    moved_any: bool,
    motion_vectors: Mapping[BindingKey, Vector2I],
    actuator_bounds: Mapping[str | int, Any],
    zero_motion_trials: dict[BindingKey, int],
    non_motion_actions: set[BindingKey],
    ego_locked: bool = True,
) -> None:
    """Classify unparameterized zero-displacement actions as non-motion away from walls."""
    if (
        is_failure
        or is_success
        or moved_any
        or pkey
        or not ego_locked
        or b_key in motion_vectors
        or action_id in actuator_bounds
    ):
        return
    adjacent_wall = any(prev_facts.get(f"nbr_{d}") == -1 for d in ("u", "d", "l", "r"))
    if adjacent_wall:
        return
    if changed_count > 0:
        non_motion_actions.add(b_key)
    else:
        trials = zero_motion_trials.get(b_key, 0) + 1
        zero_motion_trials[b_key] = trials
        if trials >= 1:
            non_motion_actions.add(b_key)


def discover_coupled_entity_features(
    *,
    prev_facts: Mapping[str, Any],
    curr_facts: Mapping[str, Any],
    dr_obs: int,
    dc_obs: int,
    coupled_features: set[int],
) -> None:
    """Detect singleton entities displaced in lockstep alongside ego motion."""
    p_er, p_ec = prev_facts.get("ego_r"), prev_facts.get("ego_c")
    for fk, fv in prev_facts.items():
        if not (fk.startswith("ent_") and fk.endswith("_r")):
            continue
        mid = fk[4:-2]
        if not mid.isdigit():
            continue
        p_fr, p_fc = fv, prev_facts.get(f"ent_{mid}_c")
        c_fr, c_fc = curr_facts.get(fk), curr_facts.get(f"ent_{mid}_c")
        if not (
            isinstance(p_fr, int)
            and isinstance(p_fc, int)
            and isinstance(c_fr, int)
            and isinstance(c_fc, int)
        ):
            continue
        if (c_fr - p_fr) != dr_obs or (c_fc - p_fc) != dc_obs:
            continue
        if p_er == (c_fr - 2 * dr_obs) and p_ec == (c_fc - 2 * dc_obs):
            coupled_features.add(int(mid))
        elif (
            isinstance(p_er, int)
            and isinstance(p_ec, int)
            and (p_er + dr_obs, p_ec + dc_obs) == (p_fr, p_fc)
        ):
            coupled_features.add(int(mid))


def compute_non_ego_signature(curr_pg: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return a canonical layout signature of static barriers and entities."""
    return (
        tuple(tuple(pt) for pt in (curr_pg.get("barriers") or ())),
        tuple(
            (int(e.get("feat", -1)), tuple(e.get("pos", ())))
            for e in sorted(
                curr_pg.get("entities") or (),
                key=lambda x: (int(x.get("feat", -1)), tuple(x.get("pos", ()))),
            )
        ),
    )


def update_entity_probe_state(
    *,
    p_entities: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    p_er: int,
    p_ec: int,
    b_key: BindingKey,
    moved_grid: bool,
    non_ego_mutated: bool,
    motion_vectors: Mapping[BindingKey, Vector2I],
    dir_blocked_targets: set[tuple[Vector2I, int, Vector2I]],
    step_blocked_targets: set[EntityPosKey],
    probed_entity_actions: dict[EntityPosKey, set[BindingKey]],
    probed_feature_actions: dict[int, set[BindingKey]],
    entity_probe_done: set[EntityPosKey],
    separated_features: set[int],
    dr_obs: int = 0,
    dc_obs: int = 0,
    slip_rate: float = 0.0,
    noop_attempts: int = 1,
    non_motion_actions: AbstractSet[BindingKey] | None = None,
    blocked_cells: set[Vector2I] | None = None,
    c_entities: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...] = (),
    c_er: Any = None,
    c_ec: Any = None,
    state_mutated: bool = False,
    repeatable_visits: dict[EntityPosKey, int] | None = None,
) -> None:
    """Update directional blocks, reachability separations, and adjacent entity probes."""
    if not moved_grid and b_key in motion_vectors and (slip_rate <= 0.03 or noop_attempts >= 2):
        vr, vc = motion_vectors[b_key]
        stepped_pos = (p_er + vr, p_ec + vc)
        all_vecs = set(motion_vectors.values())
        hit_entity = False
        for ent in p_entities:
            ent_cells = _extract_pg_entity_cells(ent)
            if stepped_pos in ent_cells:
                hit_entity = True
                if slip_rate <= 0.03 or noop_attempts >= 3:
                    ef_b = int(ent["feat"])
                    raw_pos_b = ent.get("pos", stepped_pos)
                    epos_b = (int(raw_pos_b[0]), int(raw_pos_b[1]))
                    dir_blocked_targets.add((epos_b, ef_b, (vr, vc)))
                    if all((epos_b, ef_b, dvec) in dir_blocked_targets for dvec in all_vecs):
                        step_blocked_targets.add((epos_b, ef_b))
        if blocked_cells is not None and not non_ego_mutated and not hit_entity:
            blocked_cells.add(stepped_pos)

    is_motion_act = b_key in motion_vectors
    motion_vec = motion_vectors.get(b_key)
    for ent in p_entities:
        raw_pos = ent.get("pos", ())
        ef = int(ent.get("feat", -1))
        if not ent.get("reachable") and ef >= 0:
            separated_features.add(ef)
        if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != 2:
            continue
        epos: Vector2I = (int(raw_pos[0]), int(raw_pos[1]))
        ent_cells = _extract_pg_entity_cells(ent) or {epos}
        if is_motion_act and motion_vec is not None:
            if moved_grid:
                if (p_er + dr_obs, p_ec + dc_obs) in ent_cells:
                    probed_entity_actions.setdefault((epos, ef), set()).add(b_key)
                    if (
                        repeatable_visits is not None
                        and state_mutated
                        and isinstance(c_er, int)
                        and isinstance(c_ec, int)
                        and (c_er, c_ec) == (p_er + dr_obs, p_ec + dc_obs)
                    ):
                        repeatable_visits[(epos, ef)] = repeatable_visits.get((epos, ef), 0) + 1
            elif (slip_rate <= 0.03 or noop_attempts >= 3) and (
                p_er + motion_vec[0],
                p_ec + motion_vec[1],
            ) in ent_cells:
                probed_entity_actions.setdefault((epos, ef), set()).add(b_key)
        elif (non_motion_actions is None or b_key in non_motion_actions) and any(
            abs(cr - p_er) + abs(cc - p_ec) <= 1 for cr, cc in ent_cells
        ):
            probed_entity_actions.setdefault((epos, ef), set()).add(b_key)
            if ef >= 0:
                probed_feature_actions.setdefault(ef, set()).add(b_key)
            if (not moved_grid) and non_ego_mutated:
                entity_probe_done.add((epos, ef))


def attribute_terminal_collision(
    *,
    p_entities: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
    curr_pg: Mapping[str, Any] | None,
    p_er: int,
    p_ec: int,
    c_er: Any,
    c_ec: Any,
    b_key: BindingKey,
    is_failure: bool,
    is_success: bool,
    motion_vectors: Mapping[BindingKey, Vector2I],
    fatal_features: set[int],
    fatal_positions: set[Vector2I],
    fatal_shapes: set[Vector2I],
    terminal_success_features: set[int],
    terminal_success_shapes: set[Vector2I],
) -> None:
    """Attribute discrete collision or continuous trajectory overlap to fatal/goal entities."""
    if not (is_failure or is_success):
        return
    vec = motion_vectors.get(b_key)
    hit_pos: Vector2I | None = None
    if isinstance(c_er, int) and isinstance(c_ec, int) and (c_er, c_ec) != (p_er, p_ec):
        hit_pos = (c_er, c_ec)
    elif vec is not None:
        hit_pos = (p_er + vec[0], p_ec + vec[1])
    elif isinstance(c_er, int) and isinstance(c_ec, int):
        hit_pos = (c_er, c_ec)

    matched_terminal = False
    if hit_pos is not None:
        for ent in p_entities:
            ent_cells = _extract_pg_entity_cells(ent)
            if hit_pos not in ent_cells:
                continue
            matched_terminal = True
            ef = int(ent["feat"])
            sz = int(ent.get("size", 1))
            shp = _extract_entity_shape(ent)
            if is_failure:
                fatal_features.add(ef)
                terminal_success_features.discard(ef)
                fatal_positions.update(ent_cells)
                if sz >= 2 and shp is not None:
                    fatal_shapes.add(shp)
            elif is_success:
                terminal_success_features.add(ef)
                fatal_features.discard(ef)
                if sz >= 2 and shp is not None:
                    terminal_success_shapes.add(shp)

    if matched_terminal or not is_failure or not (isinstance(c_er, int) and isinstance(c_ec, int)):
        return

    seg_dx = float(c_ec - p_ec)
    seg_dy = float(c_er - p_er)
    seg_len2 = seg_dx * seg_dx + seg_dy * seg_dy
    c_entities = list(curr_pg.get("entities") or ()) if isinstance(curr_pg, Mapping) else []
    for ent in c_entities or list(p_entities):
        raw_pos = ent.get("pos", ())
        if not isinstance(raw_pos, (list, tuple)) or len(raw_pos) != 2:
            continue
        sz = int(ent.get("size", 1))
        raw_rad = ent.get("radius")
        rad_v = float(raw_rad) if isinstance(raw_rad, (int, float)) else 0.9 * float(sz)
        thresh = max(1.8, rad_v + 0.75)
        er_f, ec_f = float(raw_pos[0]), float(raw_pos[1])
        d_end = math.hypot(er_f - float(c_er), ec_f - float(c_ec))
        d_seg = d_end
        if seg_len2 > 1e-6:
            t_proj = max(
                0.0,
                min(
                    1.0,
                    ((ec_f - float(p_ec)) * seg_dx + (er_f - float(p_er)) * seg_dy) / seg_len2,
                ),
            )
            proj_r = float(p_er) + t_proj * seg_dy
            proj_c = float(p_ec) + t_proj * seg_dx
            d_seg = min(d_end, math.hypot(er_f - proj_r, ec_f - proj_c))
        if d_seg <= thresh:
            ef = int(ent["feat"])
            fatal_features.add(ef)
            shp = _extract_entity_shape(ent)
            if sz >= 2 and shp is not None:
                fatal_shapes.add(shp)


def resolve_tracker_ego_point(
    curr_pg: Mapping[str, Any],
    c_ax: Any,
    c_ay: Any,
) -> Vector2F | None:
    """Resolve ego position tuple `(row, col)` or `(x, y)` for the dynamic entity tracker."""
    ego_c = curr_pg.get("ego")
    if ego_c:
        return (float(ego_c[0]), float(ego_c[1]))
    if isinstance(c_ax, (int, float)) and isinstance(c_ay, (int, float)):
        return (float(c_ax), float(c_ay))
    return None


def record_kb_outcomes(
    *,
    transition_kb: Any,
    motion_vectors: Mapping[BindingKey, Vector2I],
    fatal_features: set[int],
    current_episode_fatal_features: set[int],
    terminal_success_features: set[int],
    p_entities: Sequence[Mapping[str, Any]],
    p_er: int,
    p_ec: int,
    c_er: Any,
    c_ec: Any,
    b_key: BindingKey,
    moved_grid: bool,
    is_failure: bool,
    is_success: bool,
    before_fatal: set[int],
    before_goal: set[int],
) -> None:
    """Record Dirichlet transition outcomes into ``TransitionKnowledgeBase``."""
    from hbllm.hcir.world.causal.transition_kb import TransitionOutcome

    newly_fatal = fatal_features - before_fatal
    newly_goal = terminal_success_features - before_goal
    if is_failure:
        for ff in newly_fatal:
            current_episode_fatal_features.add(int(ff))
            transition_kb.retract_outcome(int(ff), TransitionOutcome.TERMINAL_WIN, scope="feature")
            transition_kb.record_outcome(
                int(ff), TransitionOutcome.TERMINAL_FAIL, scope="feature", weight=1.5
            )
    elif is_success:
        for gf in newly_goal:
            current_episode_fatal_features.discard(int(gf))
            transition_kb.retract_outcome(int(gf), TransitionOutcome.TERMINAL_FAIL, scope="feature")
            transition_kb.record_outcome(
                int(gf), TransitionOutcome.TERMINAL_WIN, scope="feature", weight=1.5
            )
    elif moved_grid and isinstance(c_er, int) and isinstance(c_ec, int):
        dst = (int(c_er), int(c_ec))
        for ent in p_entities:
            if dst in _extract_pg_entity_cells(ent):
                ef = int(ent.get("feat", -1))
                if ef >= 0:
                    transition_kb.record_outcome(
                        ef, TransitionOutcome.TRAVERSED, scope="feature", weight=1.0
                    )
    elif (not moved_grid) and b_key in motion_vectors:
        vr, vc = motion_vectors[b_key]
        stepped = (p_er + vr, p_ec + vc)
        for ent in p_entities:
            if stepped in _extract_pg_entity_cells(ent):
                ef = int(ent.get("feat", -1))
                if ef >= 0:
                    transition_kb.record_outcome(
                        ef, TransitionOutcome.BLOCKED, scope="feature", weight=0.5
                    )


def invalidate_unlocked_obstacles(
    *,
    curr_facts: Mapping[str, Any],
    last_sep_count: int | None,
    non_ego_mutated: bool,
    moved_grid: bool,
    has_dynamic_entity: bool,
    step_blocked_targets: set[EntityPosKey],
    dir_blocked_targets: set[tuple[Vector2I, int, Vector2I]],
    probed_entity_actions: dict[EntityPosKey, set[BindingKey]],
    entity_probe_done: set[EntityPosKey],
    on_unlock_fn: Callable[[], None],
    blocked_cells: set[Vector2I] | None = None,
) -> int | None:
    """Clear stale step-blocks when topological cut-sets shrink or static world state mutates."""
    c_sep = curr_facts.get("sep_count")
    sep_unlocked = isinstance(c_sep, int) and last_sep_count is not None and c_sep < last_sep_count
    if sep_unlocked or (non_ego_mutated and not has_dynamic_entity):
        blocked_keys = set(step_blocked_targets) | {
            (pos, feat) for pos, feat, _ in dir_blocked_targets
        }
        step_blocked_targets.clear()
        dir_blocked_targets.clear()
        if sep_unlocked and blocked_cells is not None:
            blocked_cells.clear()
        has_locked_regions = sep_unlocked or (isinstance(c_sep, int) and c_sep > 0)
        for k in blocked_keys:
            if has_locked_regions:
                entity_probe_done.discard(k)
                probed_entity_actions.pop(k, None)
            elif k not in entity_probe_done:
                probed_entity_actions.pop(k, None)
        on_unlock_fn()
    return c_sep if isinstance(c_sep, int) else last_sep_count

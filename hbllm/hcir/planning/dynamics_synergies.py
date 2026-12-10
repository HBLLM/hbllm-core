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
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from itertools import zip_longest
from typing import Any

Vector2I = tuple[int, int]
VectorND = tuple[int, ...]
Vector2F = tuple[float, float]
BindingKey = tuple[str | int, str]
EntityPosKey = tuple[Vector2I, int]


def _extract_pg_entity_coords(ent: Mapping[str, Any]) -> set[VectorND]:
    """Return perceptual-graph coordinates of arbitrary dimension covered by an entity."""
    raw = ent.get("cells") or (ent.get("pos", ()),)
    out: set[VectorND] = set()
    for pt in raw:
        if isinstance(pt, (list, tuple)) and pt:
            out.add(tuple(int(v) for v in pt))
    return out


def _extract_pg_entity_cells(ent: Mapping[str, Any]) -> set[Vector2I]:
    """Return 2D perceptual-graph lattice cells covered by an entity descriptor."""
    return {(c[0], c[1]) for c in _extract_pg_entity_coords(ent) if len(c) == 2}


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
    zero_motion_trials: Mapping[BindingKey, int] | None = None,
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
        unparam_keys: list[BindingKey] = [
            k for k, k_hist in motion_histograms.items() if k[1] == "" and k_hist
        ]
        z_map = zero_motion_trials or {}
        # Track minimal unit/axial displacement observed across reliable unparameterized actions
        axial_strides = [
            abs(kv[0]) + abs(kv[1])
            for k in unparam_keys
            for kv, kcnt in motion_histograms[k].items()
            if (kv[0] == 0) != (kv[1] == 0) and not (kcnt == 1 and int(z_map.get(k, 0)) >= 3)
        ]
        if not axial_strides:
            axial_strides = [
                abs(kv[0]) + abs(kv[1])
                for k in unparam_keys
                for kv in motion_histograms[k]
                if (kv[0] == 0) != (kv[1] == 0)
            ]
        min_axial = min(axial_strides) if axial_strides else 1
        weighted_cands: list[tuple[int, int, float, int, str, Vector2I, BindingKey]] = []
        for k in unparam_keys:
            k_hist = motion_histograms[k]
            z_cnt = int(z_map.get(k, 0))
            k_total = max(1, sum(k_hist.values()) + z_cnt)
            for kv, kcnt in k_hist.items():
                if kcnt <= 0:
                    continue
                is_axial = (kv[0] == 0) != (kv[1] == 0)
                stride = abs(kv[0]) + abs(kv[1])
                if not is_axial and kcnt < 2:
                    # Do not lock onto single-shot diagonal jumps/teleports
                    continue
                if kcnt == 1 and z_cnt >= 3:
                    # Ignore fluke displacement from mostly in-place / zero-motion actions
                    continue
                if is_axial and stride <= max(2, min_axial):
                    tier = 0
                elif is_axial:
                    if stride > min_axial and kcnt < 2 and axial_strides:
                        # Defer larger non-unit jumps until repeatedly confirmed
                        continue
                    tier = 1
                else:
                    tier = 2
                weighted_cands.append(
                    (
                        tier,
                        -int(kcnt),
                        -float(kcnt) / float(k_total),
                        stride,
                        str(k),
                        kv,
                        k,
                    )
                )
        # Assign non-colliding axial vectors by reliability and compact stride first
        weighted_cands.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4], item[5]))
        claimed_keys: set[BindingKey] = set()
        claimed_vecs: set[Vector2I] = set()
        for _, _, _, _, _, cand_vec, cand_key in weighted_cands:
            if cand_key in claimed_keys or cand_vec in claimed_vecs:
                continue
            motion_vectors[cand_key] = cand_vec
            claimed_keys.add(cand_key)
            claimed_vecs.add(cand_vec)
        for cand_key in unparam_keys:
            if cand_key in claimed_keys:
                continue
            k_hist = motion_histograms[cand_key]
            z_cnt = int(z_map.get(cand_key, 0))
            best_kv, best_cnt = max(k_hist.items(), key=lambda kv: kv[1])
            is_best_axial = (best_kv[0] == 0) != (best_kv[1] == 0)
            if best_kv not in claimed_vecs and (
                (is_best_axial and not (best_cnt == 1 and z_cnt >= 3))
                or best_cnt >= 2
                or (len(k_hist) == 1 and z_cnt < 3)
            ):
                motion_vectors[cand_key] = best_kv
            elif (
                is_best_axial
                and best_cnt >= 3
                and best_cnt >= max(1, sum(k_hist.values()) + z_cnt) * 0.8
            ):
                motion_vectors[cand_key] = best_kv
            else:
                motion_vectors.pop(cand_key, None)
                if best_cnt <= 1 and z_cnt >= 3:
                    non_motion_actions.add(cand_key)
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
    motion_vectors: dict[BindingKey, Vector2I],
    actuator_bounds: Mapping[str | int, Any],
    zero_motion_trials: dict[BindingKey, int],
    non_motion_actions: set[BindingKey],
    ego_locked: bool = True,
    motion_histograms: Mapping[BindingKey, Mapping[Vector2I, int]] | None = None,
) -> None:
    """Classify unparameterized zero-displacement actions as non-motion away from walls."""
    if (
        is_failure
        or is_success
        or moved_any
        or pkey
        or not ego_locked
        or action_id in actuator_bounds
    ):
        return
    adjacent_obstacle = any(prev_facts.get(f"nbr_{d}", 0) != 0 for d in ("u", "d", "l", "r"))
    if adjacent_obstacle and changed_count == 0:
        return
    if b_key in motion_vectors:
        move_cnt = sum((motion_histograms or {}).get(b_key, {}).values())
        if changed_count > 0 and move_cnt <= 1:
            trials = zero_motion_trials.get(b_key, 0) + 1
            zero_motion_trials[b_key] = trials
            if trials >= 3:
                motion_vectors.pop(b_key, None)
                non_motion_actions.add(b_key)
        return
    trials = zero_motion_trials.get(b_key, 0) + 1
    zero_motion_trials[b_key] = trials
    if changed_count > 0:
        if trials >= 2:
            non_motion_actions.add(b_key)
    elif trials >= 3:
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
        elif (
            not is_motion_act
            and (
                non_motion_actions is None
                or b_key in non_motion_actions
                or (not moved_grid and non_ego_mutated)
            )
            and any(abs(cr - p_er) + abs(cc - p_ec) <= 1 for cr, cc in ent_cells)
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


class MilestonePrefixTracker:
    """Compress partial progress trajectories into reusable replay prefixes across failures."""

    def __init__(self, *, max_replays_per_digest: int = 2) -> None:
        self.baseline_score: tuple[float, float] | None = None
        self.best_score: tuple[float, float] | None = None
        self.best_steps: list[tuple[str | int, str]] = []
        self.best_digest: bytes = b""
        self.replay_counts: dict[bytes, int] = {}
        self.retired_digests: set[bytes] = set()
        self.max_replays_per_digest = int(max_replays_per_digest)

    def clear(self) -> None:
        self.baseline_score = None
        self.best_score = None
        self.best_steps.clear()
        self.best_digest = b""
        self.replay_counts.clear()
        self.retired_digests.clear()

    def retire_current(self) -> None:
        if self.best_digest:
            self.retired_digests.add(self.best_digest)

    @staticmethod
    def _score_facts(facts: Mapping[str, Any], g_dist: float) -> tuple[float, float]:
        td_raw = facts.get("template_diff")
        err_metric = (
            float(td_raw)
            if isinstance(td_raw, (int, float))
            else (float(g_dist) if g_dist < 1e9 else 9999.0)
        )
        sep_raw = facts.get("sep_count")
        sep_val = float(sep_raw) if isinstance(sep_raw, (int, float)) else 0.0
        return (-err_metric, -sep_val)

    def observe_progress(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        g_dist: float,
        is_failure: bool,
        is_success: bool,
        episode_trajectory: Sequence[tuple[Any, ...]],
        motion_vectors: Mapping[BindingKey, Vector2I],
    ) -> None:
        if is_success:
            self.clear()
            return
        if is_failure:
            return
        if self.baseline_score is None:
            self.baseline_score = self._score_facts(curr_facts, g_dist)
            return
        score = self._score_facts(curr_facts, g_dist)
        if score <= self.baseline_score:
            return
        if self.best_score is not None and score <= self.best_score:
            return

        compressed: list[tuple[str | int, str]] = []
        compressed_snaps: list[Mapping[str, Any]] = []
        for t in episode_trajectory:
            changed = int(t[4]) if len(t) > 4 else 0
            if changed <= 0:
                continue
            step_key = (t[1], str(t[2]))
            snap = t[6] if (len(t) > 6 and isinstance(t[6], Mapping)) else {}
            if compressed:
                v_prev = motion_vectors.get(compressed[-1])
                v_cur = motion_vectors.get(step_key)
                p_snap = compressed_snaps[-1]
                if (
                    v_prev is not None
                    and v_cur is not None
                    and v_prev[0] + v_cur[0] == 0
                    and v_prev[1] + v_cur[1] == 0
                    and snap.get("sep_count") == p_snap.get("sep_count")
                    and snap.get("template_diff") == p_snap.get("template_diff")
                ):
                    compressed.pop()
                    compressed_snaps.pop()
                    continue
            compressed.append(step_key)
            compressed_snaps.append(snap)
        if not compressed or len(compressed) > 20:
            return
        digest = "|".join(f"{aid}:{pk}" for aid, pk in compressed).encode("utf-8")
        self.best_score = score
        self.best_steps = compressed
        self.best_digest = digest

    def pop_replay_actions(
        self, param_registry: Mapping[str, dict[str, Any] | None]
    ) -> list[tuple[str | int, dict[str, Any] | None]]:
        if (
            not self.best_steps
            or self.best_digest in self.retired_digests
            or self.replay_counts.get(self.best_digest, 0) >= self.max_replays_per_digest
        ):
            return []
        self.replay_counts[self.best_digest] = self.replay_counts.get(self.best_digest, 0) + 1
        out: list[tuple[str | int, dict[str, Any] | None]] = []
        for aid, pk in self.best_steps:
            prm = param_registry.get(pk) if pk else None
            if pk and prm is None:
                return []
            out.append((aid, dict(prm) if prm is not None else None))
        return out


class ParamDiversityAndUndoTracker:
    """Track spatially stratified parameter probes, mode-shift resets, and empirical undo actions."""

    def __init__(self) -> None:
        self.inert_vecs: dict[str | int, deque[dict[str, float]]] = {}
        self.tried_vecs: dict[str | int, deque[dict[str, float]]] = {}
        self.last_sv_schema: tuple[str, ...] = ()
        self.unlocked_triggers: set[BindingKey] = set()
        self.undo_sources: dict[BindingKey, set[BindingKey]] = {}
        self.revert_counts: dict[BindingKey, int] = {}
        self.cf_ref_best_dist: float = float("inf")
        self.cf_calls_no_gain: int = 0
        self.cf_cooldown: int = 0
        self.cf_plan_hits: dict[tuple[bytes | None, tuple[tuple[str | int, str], ...]], int] = {}
        self.subgoal_best_dist: float = float("inf")
        self.subgoal_sig_hits: dict[tuple[str, bytes], int] = {}
        self.subgoal_id_hits: dict[str, int] = {}
        self.sym_ref_best_dist: float = float("inf")
        self.sym_calls_no_gain: int = 0
        self.sym_cooldown: int = 0

    def clear(self, *, full: bool = True) -> None:
        self.inert_vecs.clear()
        self.tried_vecs.clear()
        self.last_sv_schema = ()
        self.unlocked_triggers.clear()
        self.cf_ref_best_dist = float("inf")
        self.cf_calls_no_gain = 0
        self.cf_cooldown = 0
        self.cf_plan_hits.clear()
        self.subgoal_best_dist = float("inf")
        self.subgoal_sig_hits.clear()
        self.subgoal_id_hits.clear()
        self.sym_ref_best_dist = float("inf")
        self.sym_calls_no_gain = 0
        self.sym_cooldown = 0
        if full:
            self.undo_sources.clear()
            self.revert_counts.clear()

    def allow_sym_call(self, best_dist: float) -> bool:
        if best_dist < self.sym_ref_best_dist - 1e-6:
            self.sym_ref_best_dist = best_dist
            self.sym_calls_no_gain = 0
            self.sym_cooldown = 0
            return True
        if self.sym_cooldown > 0:
            self.sym_cooldown -= 1
            if self.sym_cooldown == 0:
                self.sym_calls_no_gain = 0
            return False
        if self.sym_calls_no_gain >= 3:
            self.sym_cooldown = 12
            return False
        self.sym_calls_no_gain += 1
        return True

    def allow_subgoal_step(self, sg_id: str, state_sig: bytes, best_dist: float) -> bool:
        if best_dist < self.subgoal_best_dist - 1e-6:
            self.subgoal_best_dist = best_dist
            self.subgoal_sig_hits.clear()
            self.subgoal_id_hits.clear()
        sig_c = self.subgoal_sig_hits.get((sg_id, state_sig), 0) + 1
        id_c = self.subgoal_id_hits.get(sg_id, 0) + 1
        self.subgoal_sig_hits[(sg_id, state_sig)] = sig_c
        self.subgoal_id_hits[sg_id] = id_c
        return sig_c <= 1 and id_c <= 3

    def allow_subgoal_push(self, sg_id: str, state_sig: bytes, best_dist: float) -> bool:
        if best_dist < self.subgoal_best_dist - 1e-6:
            self.subgoal_best_dist = best_dist
            self.subgoal_sig_hits.clear()
            self.subgoal_id_hits.clear()
        return (
            self.subgoal_sig_hits.get((sg_id, state_sig), 0) == 0
            and self.subgoal_id_hits.get(sg_id, 0) < 3
        )

    def allow_cf_call(self, best_dist: float) -> bool:
        if best_dist < self.cf_ref_best_dist - 1e-6:
            self.cf_ref_best_dist = best_dist
            self.cf_calls_no_gain = 0
            self.cf_cooldown = 0
            self.cf_plan_hits.clear()
            return True
        if self.cf_cooldown > 0:
            self.cf_cooldown -= 1
            if self.cf_cooldown == 0:
                self.cf_calls_no_gain = 0
            return False
        if self.cf_calls_no_gain >= 8:
            self.cf_cooldown = 16
            return False
        return True

    def check_cf_loop_and_note(
        self,
        hops: Sequence[tuple[str | int, dict[str, Any] | None, str]] | None,
        episode_trajectory: Sequence[tuple[Any, ...]],
        param_key_fn: Callable[[Mapping[str, Any] | None], str],
        *,
        start_sig: bytes | None = None,
    ) -> bool:
        if not hops:
            return False
        plan_sig = tuple((h[0], param_key_fn(h[1])) for h in hops)
        h_bk = plan_sig[0]
        hit_key = (start_sig, plan_sig)
        hits = self.cf_plan_hits.get(hit_key, 0) + 1
        self.cf_plan_hits[hit_key] = hits
        if len(self.cf_plan_hits) > 128:
            self.cf_plan_hits.pop(next(iter(self.cf_plan_hits)), None)
        recent_hits = sum(1 for t in episode_trajectory[-10:] if (t[1], str(t[2])) == h_bk)
        self.cf_calls_no_gain += 1
        if hits >= 2 or recent_hits >= (2 if len(hops) >= 3 else 3):
            self.cf_cooldown = max(self.cf_cooldown, 12)
            return False
        return True

    @staticmethod
    def _num_vec(params: Mapping[str, Any] | None) -> dict[str, float]:
        if not isinstance(params, Mapping):
            return {}
        return {
            str(k): float(v)
            for k, v in params.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }

    @staticmethod
    def _min_euclid(num_here: Mapping[str, float], vecs: deque[dict[str, float]]) -> float | None:
        if not num_here or not vecs:
            return None
        best = float("inf")
        for r_prm in vecs:
            d2 = 0.0
            shared = 0
            for k, v in num_here.items():
                if k in r_prm:
                    shared += 1
                    diff = v - float(r_prm[k])
                    d2 += diff * diff
            if shared > 0:
                best = min(best, math.sqrt(d2))
        return best if best < float("inf") else None

    def observe_transition(
        self,
        *,
        action_id: str | int,
        params: Mapping[str, Any] | None,
        pkey: str,
        curr_sig: bytes | None,
        curr_facts: Mapping[str, Any],
        changed_count: int,
        is_failure: bool,
        is_success: bool,
        is_motion: bool,
        episode_trajectory: Sequence[tuple[Any, ...]],
        motion_vectors: dict[BindingKey, Vector2I],
        motion_histograms: dict[BindingKey, dict[Vector2I, int]],
        lifted_class_stats: dict[Any, Any] | None = None,
    ) -> bool:
        """Record parameter attempt/inertness, invalidate inert on mode unlock, and detect undo."""
        b_key: BindingKey = (action_id, pkey)
        num_p = self._num_vec(params) if pkey else {}
        if num_p:
            tq = self.tried_vecs.get(action_id)
            if tq is None:
                tq = deque(maxlen=128)
                self.tried_vecs[action_id] = tq
            tq.append(num_p)
            if changed_count == 0 and not is_success:
                iq = self.inert_vecs.get(action_id)
                if iq is None:
                    iq = deque(maxlen=512)
                    self.inert_vecs[action_id] = iq
                iq.append(num_p)

        sv = curr_facts.get("state_vars")
        sv_schema = tuple(sorted(str(k) for k in sv)) if isinstance(sv, Mapping) and sv else ()
        schema_shifted = bool(sv_schema and sv_schema != self.last_sv_schema and not is_motion)
        if sv_schema:
            self.last_sv_schema = sv_schema
        if schema_shifted:
            self.inert_vecs.clear()
            if lifted_class_stats is not None:
                lifted_class_stats.clear()

        reverted = False
        if not pkey and not is_motion and not is_failure and not is_success and episode_trajectory:
            last = episode_trajectory[-1]
            p_p_sig, p_aid, p_pk, p_c_sig, p_chg = (
                last[0],
                last[1],
                str(last[2]),
                last[3],
                int(last[4]),
            )
            p_snap = last[6] if len(last) > 6 and isinstance(last[6], Mapping) else {}
            prev_bkey: BindingKey = (p_aid, p_pk)
            if b_key != prev_bkey:
                exact_revert = curr_sig is not None and curr_sig == p_p_sig and p_p_sig != p_c_sig
                same_ego = (
                    p_snap.get("ego_r") is not None
                    and curr_facts.get("ego_r") == p_snap.get("ego_r")
                    and curr_facts.get("ego_c") == p_snap.get("ego_c")
                )
                perceptual_revert = (
                    changed_count >= 12
                    and p_chg >= 12
                    and abs(changed_count - p_chg) <= 4
                    and same_ego
                    and p_snap.get("template_diff") == curr_facts.get("template_diff")
                )
                if exact_revert or perceptual_revert:
                    self.undo_sources.setdefault(b_key, set()).add(prev_bkey)
                    self.revert_counts[b_key] = self.revert_counts.get(b_key, 0) + 1
                    reverted = True
                    if self.is_empirical_undo(b_key):
                        motion_vectors.pop(b_key, None)
                        motion_histograms.pop(b_key, None)
        return reverted

    def is_empirical_undo(self, b_key: BindingKey) -> bool:
        srcs = self.undo_sources.get(b_key)
        return bool(srcs and len(srcs) >= 2)

    def undo_exploration_penalty(
        self, b_key: BindingKey, episode_trajectory: Sequence[tuple[Any, ...]]
    ) -> float:
        srcs = self.undo_sources.get(b_key)
        if not srcs:
            return 0.0
        if len(srcs) >= 2:
            return 3.0
        if episode_trajectory and int(episode_trajectory[-1][4]) >= 12:
            last_bk = (episode_trajectory[-1][1], str(episode_trajectory[-1][2]))
            if last_bk in srcs:
                return 0.85
        return 0.0

    def score_param_diversity(
        self,
        action_id: str | int,
        params: Mapping[str, Any] | None,
        *,
        multi_actions: bool = True,
        global_attempts: int = 0,
    ) -> float:
        num_here = self._num_vec(params)
        if not num_here:
            return 0.0
        score = 0.0
        d_inert = self._min_euclid(num_here, self.inert_vecs.get(action_id, deque()))
        tq = self.tried_vecs.get(action_id, deque())
        d_tried = self._min_euclid(num_here, tq)
        if not multi_actions:
            if global_attempts == 0:
                return 0.20 + (min(0.25, 0.01 * d_inert) if d_inert is not None else 0.0)
            if d_tried is not None and d_tried < 3.0:
                return -0.50
            return 0.0
        if d_inert is not None:
            if d_inert < 2.5:
                score -= 2.0
            elif d_inert < 5.0:
                score -= 1.25 * (1.0 - d_inert / 5.0)
        if d_tried is not None:
            if d_tried < 3.0:
                score -= 2.0
            elif d_tried < 6.0:
                score -= 1.5
            else:
                score += 0.20 + min(0.65, 0.018 * d_tried)
        elif d_inert is None:
            score += 0.25
        return score

    def fallback_extra(
        self,
        action_id: str | int,
        params: Mapping[str, Any] | None,
        experience_ledger: Mapping[tuple[Any, str | int, str], Any],
    ) -> float:
        if not params:
            return 0.0
        a_att = sum(r.attempts for (_, r_a, _), r in experience_ledger.items() if r_a == action_id)
        a_mut = sum(
            r.mutation_count + r.success_count
            for (_, r_a, _), r in experience_ledger.items()
            if r_a == action_id
        )
        pen = -2.0 if (a_att >= 6 and a_mut == 0) else 0.0
        return pen + self.fallback_penalty(action_id, params)

    def fallback_penalty(self, action_id: str | int, params: Mapping[str, Any] | None) -> float:
        num_here = self._num_vec(params)
        if not num_here:
            return 0.0
        pen = 0.0
        d_inert = self._min_euclid(num_here, self.inert_vecs.get(action_id, deque()))
        if d_inert is not None and d_inert < 5.0:
            pen -= 1.5
        d_tried = self._min_euclid(num_here, self.tried_vecs.get(action_id, deque()))
        if d_tried is not None and d_tried < 3.0:
            pen -= 0.75
        return pen


def synthesize_entity_point_bindings(
    cands: list[tuple[str | int, dict[str, Any] | None]],
    perceptual_graph: Any,
    facts: Mapping[str, Any],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
    *,
    max_added: int = 24,
    enabled: bool = True,
) -> list[tuple[str | int, dict[str, Any] | None]]:
    """Augment spatial coordinate candidates with proportional entity centroids from `perceptual_graph`."""
    if not enabled or not isinstance(perceptual_graph, Mapping) or not cands:
        return cands
    coord_aid: str | int | None = None
    for aid, prm in cands:
        if isinstance(prm, Mapping) and "x" in prm and "y" in prm:
            coord_aid = aid
            break
    if coord_aid is None:
        return cands
    shape_str = facts.get("shape")
    pg_shape = perceptual_graph.get("shape")
    if not (
        isinstance(shape_str, str)
        and "x" in shape_str
        and isinstance(pg_shape, (tuple, list))
        and len(pg_shape) == 2
    ):
        return cands
    try:
        h_raw_s, w_raw_s = shape_str.split("x", 1)
        h_raw, w_raw = int(h_raw_s), int(w_raw_s)
        h_cell, w_cell = int(pg_shape[0]), int(pg_shape[1])
    except (TypeError, ValueError):
        return cands
    if h_raw <= 0 or w_raw <= 0 or h_cell <= 0 or w_cell <= 0:
        return cands
    entities = list(perceptual_graph.get("entities") or ())
    if not entities:
        return cands
    seen = {(aid, param_key_fn(prm)) for aid, prm in cands}
    ranked_ents = sorted(
        entities,
        key=lambda e: (int(e.get("count", 99)), int(e.get("size", 99))),
    )
    out = list(cands)
    added = 0
    for ent in ranked_ents:
        if added >= max_added:
            break
        raw_pos = ent.get("pos")
        if not isinstance(raw_pos, (tuple, list)) or len(raw_pos) != 2:
            continue
        er, ec = float(raw_pos[0]), float(raw_pos[1])
        px = max(0, min(w_raw - 1, int((ec + 0.5) * w_raw / w_cell)))
        py = max(0, min(h_raw - 1, int((er + 0.5) * h_raw / h_cell)))
        cand_prm = {"x": px, "y": py}
        ck = (coord_aid, param_key_fn(cand_prm))
        if ck not in seen:
            seen.add(ck)
            out.append((coord_aid, cand_prm))
            added += 1
    return out


def record_turn_based_outcome(
    *,
    prev_metadata: Any,
    curr_metadata: Any,
    params: Any,
    p_sig: bytes,
    is_failure: bool,
    is_success: bool,
    turn_history_hashes: set[bytes],
    turn_blocked_moves: dict[bytes, set[tuple[int, int, int, int]]],
    turn_kinematics: Any,
) -> None:
    """Record mid-lattice history hashes, rejections, and kinematic trials for turn-based grids."""
    if not (
        isinstance(prev_metadata, Mapping)
        and prev_metadata.get("turn_based_grid")
        and "turn_grid" in prev_metadata
        and isinstance(curr_metadata, Mapping)
        and "turn_grid" in curr_metadata
        and isinstance(params, Mapping)
    ):
        return
    import numpy as _np

    p_g = _np.asarray(prev_metadata["turn_grid"], dtype=_np.int16)
    c_g = _np.asarray(curr_metadata["turn_grid"], dtype=_np.int16)
    mid_raw = curr_metadata.get("mid_lattice")
    m_g = _np.asarray(mid_raw, dtype=_np.int16) if mid_raw is not None else None
    if m_g is not None:
        turn_history_hashes.add(bytes(int(x) + 8 for x in m_g.ravel().tolist()))
    rej = bool(curr_metadata.get("actuation_rejected")) or _np.array_equal(p_g, c_g)
    if rej and all(k in params for k in ("fr", "fc", "tr", "tc")):
        turn_blocked_moves.setdefault(p_sig, set()).add(
            (int(params["fr"]), int(params["fc"]), int(params["tr"]), int(params["tc"]))
        )
    term_out = "win" if is_success else ("loss" if is_failure else None)
    turn_kinematics.observe_trial(
        prev_grid=p_g,
        action_params=params,
        curr_grid=c_g,
        rejected=rej,
        mid_grid=m_g,
        terminal_outcome=term_out,
    )


def should_defer_revert_calibration(
    *,
    pkey: str,
    curr_sig: bytes | None,
    b_key: BindingKey,
    p_er: Any,
    p_ec: Any,
    c_er: Any,
    c_ec: Any,
    motion_vectors: Mapping[BindingKey, Vector2I],
    episode_trajectory: Sequence[tuple[Any, ...]],
) -> bool:
    """Defer 1-step revert calibration only when another action already owns that vector."""
    if pkey or curr_sig is None or b_key in motion_vectors or not episode_trajectory:
        return False
    if not (
        isinstance(p_er, int)
        and isinstance(p_ec, int)
        and isinstance(c_er, int)
        and isinstance(c_ec, int)
    ):
        return False
    obs_vec = (c_er - p_er, c_ec - p_ec)
    if not any(k != b_key and v == obs_vec for k, v in motion_vectors.items()):
        return False
    last = episode_trajectory[-1]
    return curr_sig == last[0] and b_key != (last[1], str(last[2]))


def _extract_param_coord_nd(params: Mapping[str, Any] | None) -> tuple[float, ...] | None:
    """Extract an N-D coordinate vector from heterogeneous action parameter dicts."""
    if not isinstance(params, Mapping) or not params:
        return None
    for seq_key in ("pos", "coord", "position", "target_pos", "coords"):
        val = params.get(seq_key)
        if (
            isinstance(val, (tuple, list))
            and val
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val)
        ):
            return tuple(float(x) for x in val)
    for pair_keys in (("x", "y", "z"), ("x", "y"), ("r", "c"), ("row", "col")):
        if all(
            k in params and isinstance(params[k], (int, float)) and not isinstance(params[k], bool)
            for k in pair_keys
        ):
            return tuple(float(params[k]) for k in pair_keys)
    return None


def score_world_and_external_priors(
    *,
    metadata: Mapping[str, Any] | None,
    action_id: str | int,
    pkey: str,
    global_attempts: int,
    causal_affordance: Any,
    params: Mapping[str, Any] | None = None,
) -> tuple[float, bool]:
    """Combine Core World-Model predictions & grounded roles while attenuating external priors."""
    raw_attr: Mapping[str, Any] | None = None
    grp_bonus = 0.0
    trusted_prior = 0.0
    suppress_first = False
    if pkey and isinstance(metadata, Mapping):
        b_attrs = metadata.get("binding_attributes")
        if isinstance(b_attrs, Mapping):
            cand_attr = b_attrs.get(f"{action_id}:{pkey}") or b_attrs.get(pkey)
            if isinstance(cand_attr, Mapping):
                raw_attr = cand_attr
                c_grp = (
                    str(cand_attr["control_group"])
                    if cand_attr.get("control_group") is not None
                    else None
                )
                raw_prior = float(cand_attr.get("affordance_prior", 0.0) or 0.0)
                grp_bonus, trusted_prior, suppress_first = causal_affordance.score_control_group(
                    action_id, c_grp, raw_prior
                )

    wm = metadata.get("world_model_context") if isinstance(metadata, Mapping) else None
    if not isinstance(wm, Mapping):
        return grp_bonus + 0.45 * trusted_prior, suppress_first

    wm_score = 0.0
    eff_prior = trusted_prior

    ap_map = wm.get("action_predictions")
    pred_key = (
        f"{action_id}:{pkey}"
        if pkey and f"{action_id}:{pkey}" in (ap_map or {})
        else str(action_id)
    )
    pred = ap_map.get(pred_key) if isinstance(ap_map, Mapping) else None
    if isinstance(pred, Mapping) and (not pkey or pred_key != str(action_id)):
        lethal_p = float(pred.get("lethal_prob", 0.0) or 0.0)
        conf_p = float(pred.get("confidence", 0.5) or 0.5)
        effects = pred.get("effects")
        if lethal_p >= 0.60:
            return grp_bonus - 2.5, suppress_first
        # Reward predictive confidence only for targeted parameter bindings;
        # avoid biasing untargeted movement directions over frontier exploration.
        if pkey and pred_key != str(action_id) and effects and conf_p >= 0.65:
            wm_score += 0.18

    feat_id = raw_attr.get("feat") if isinstance(raw_attr, Mapping) else None
    role_map = wm.get("role_priors")
    roles = (
        role_map.get(int(feat_id))
        if isinstance(role_map, Mapping) and isinstance(feat_id, int)
        else None
    )
    has_empirical_role = False
    if isinstance(roles, Mapping):
        haz_r = float(roles.get("hazard", 0.0) or 0.0)
        if haz_r >= 0.60:
            return grp_bonus + wm_score - 2.5, suppress_first
        best_pos = max(
            float(roles.get("goal", 0.0) or 0.0),
            float(roles.get("actuator", 0.0) or 0.0),
        )
        has_empirical_role = max((float(v) for v in roles.values()), default=0.0) >= 0.60
        if best_pos >= 0.50:
            wm_score += 0.35 * best_pos

    # Epistemic curiosity alignment over N-D surprising/moving tracked entities
    param_coord = _extract_param_coord_nd(params)
    ep_targets = wm.get("epistemic_targets")
    if param_coord is not None and isinstance(ep_targets, Sequence):
        for tgt in ep_targets:
            if not isinstance(tgt, Mapping):
                continue
            t_pos = tgt.get("position")
            if not isinstance(t_pos, (tuple, list)) or not t_pos:
                continue
            dist = math.sqrt(
                sum((a - float(b)) ** 2 for a, b in zip_longest(param_coord, t_pos, fillvalue=0.0))
            )
            if dist <= 2.0:
                prio = float(tgt.get("priority", 0.5) or 0.5)
                wm_score += 0.10 * prio * (1.0 - 0.25 * min(2.0, dist))
                break

    # Verified causal mediation lift
    med_map = wm.get("verified_mediators")
    med_info = med_map.get(str(action_id)) if isinstance(med_map, Mapping) else None
    if isinstance(med_info, Mapping) and med_info.get("identified"):
        te = float(med_info.get("total_effect", 0.0) or 0.0)
        if te > 0.1:
            wm_score += 0.08 * min(1.0, te)

    if eff_prior > 0.0 and (has_empirical_role or global_attempts >= 12):
        eff_prior *= 0.25

    return grp_bonus + wm_score + 0.45 * eff_prior, suppress_first


def sync_role_views_from_kb(
    transition_kb: Any,
    fatal_features: set[int],
    current_episode_fatal_features: set[int],
    terminal_success_features: set[int],
) -> None:
    """Synchronize compatibility role sets from Dirichlet posteriors in `TransitionKnowledgeBase`."""
    for feat_key, belief in transition_kb._feature_beliefs.items():
        if not isinstance(feat_key, int) or isinstance(feat_key, bool):
            continue
        post = belief.dirichlet_posterior()
        if feat_key in current_episode_fatal_features or (
            post.p_lethal >= 0.45
            and post.p_lethal > post.p_goal
            and not belief.resists_single_fatal_override()
        ):
            fatal_features.add(feat_key)
            terminal_success_features.discard(feat_key)
        elif post.p_goal >= 0.45 and post.p_goal > post.p_lethal:
            terminal_success_features.add(feat_key)
            fatal_features.discard(feat_key)
        elif belief.resists_single_fatal_override():
            fatal_features.discard(feat_key)


def score_memory_prior_pure(
    *,
    facts: Mapping[str, Any],
    memory_constraints: Mapping[str, Any],
    memory_beliefs: Mapping[str, Any],
    action_id: str | int,
    params: Mapping[str, Any] | None,
    facts_match_fn: Callable[[Mapping[str, Any], Mapping[str, Any]], bool],
) -> float:
    """Score seeded/persisted `BeliefNode` and SOFT `ConstraintNode` priors domain-blindly."""
    score = 0.0
    aid_str = str(action_id).lower()
    for cn in memory_constraints.values():
        if str(getattr(cn, "enforcement", "HARD")).upper() == "HARD":
            continue
        props = cn.properties or {}
        if props.get("action_id") == action_id:
            pre = props.get("preconditions")
            if not isinstance(pre, Mapping) or facts_match_fn(facts, pre):
                score += float(props.get("bias", -0.5))

    for bn in memory_beliefs.values():
        conf = float(
            bn.epistemic_confidence
            if bn.epistemic_confidence is not None
            else bn.uncertainty.confidence
        )
        props = bn.properties or {}
        if "action_id" in props:
            if props["action_id"] != action_id:
                continue
            if isinstance(prm_req := props.get("params"), Mapping) and (params or {}) != dict(
                prm_req
            ):
                continue
            pre = props.get("preconditions")
            if isinstance(pre, Mapping) and not facts_match_fn(facts, pre):
                continue
            if "bias" in props:
                score += float(props["bias"]) * conf
            elif str(bn.belief_type).lower() in ("constraint", "warning", "negative"):
                score -= 0.6 * conf
            else:
                score += 0.35 * conf
        elif bn.claim and aid_str and aid_str in bn.claim.lower().split():
            if str(bn.belief_type).lower() in ("constraint", "warning", "negative"):
                score -= 0.4 * conf
            elif str(bn.belief_type).lower() in ("strategic", "preference", "procedural"):
                score += 0.25 * conf
    return score


def extract_binding_attr_sig(
    action_id: str | int,
    params: Mapping[str, Any] | None,
    metadata: Mapping[str, Any] | None,
    *,
    param_key_fn: Callable[[Mapping[str, Any]], str],
    state_sig_fn: Callable[[Any], bytes],
) -> bytes | None:
    """Extract canonical structural attribute signature for a parameterized binding."""
    if not params or not isinstance(metadata, Mapping):
        return None
    b_attrs = metadata.get("binding_attributes")
    if not isinstance(b_attrs, Mapping):
        return None
    pkey = param_key_fn(params)
    raw = b_attrs.get(f"{action_id}:{pkey}") or b_attrs.get(pkey)
    if isinstance(raw, Mapping) and raw:
        filtered = {k: v for k, v in raw.items() if k != "affordance_prior"}
        if filtered:
            return state_sig_fn(filtered)
    return None


def extract_belief_action_priors(
    metadata: Mapping[str, Any] | None,
    candidates: Sequence[tuple[str | int, Any, str]],
) -> dict[tuple[str | int, str], float]:
    """Derive bounded VOI action priors from ``world_model_context`` predictions & mediators."""
    if not isinstance(metadata, Mapping) or not candidates:
        return {}
    wm = metadata.get("world_model_context")
    if not isinstance(wm, Mapping):
        return {}
    ap_map = wm.get("action_predictions")
    med_map = wm.get("verified_mediators")
    ep_targets = wm.get("epistemic_targets")

    priors: dict[tuple[str | int, str], float] = {}
    for aid, prm, pk in candidates:
        score = 0.0
        if isinstance(ap_map, Mapping):
            pred_key = f"{aid}:{pk}" if pk and f"{aid}:{pk}" in ap_map else str(aid)
            pred = ap_map.get(pred_key)
            if isinstance(pred, Mapping):
                lethal_p = float(pred.get("lethal_prob", 0.0) or 0.0)
                if lethal_p >= 0.55:
                    priors[(aid, pk)] = -1.5
                    continue
                conf_p = float(pred.get("confidence", 0.5) or 0.5)
                trav_p = float(pred.get("traversability", 0.5) or 0.5)
                effects = pred.get("effects")
                score += conf_p * (0.25 if effects else 0.05) + 0.15 * max(0.0, trav_p - 0.5)
        if isinstance(med_map, Mapping):
            med_info = med_map.get(str(aid))
            if isinstance(med_info, Mapping) and med_info.get("identified"):
                te = float(med_info.get("total_effect", 0.0) or 0.0)
                if te > 0.05:
                    score += 0.35 * min(1.0, te)
        if prm is not None and isinstance(ep_targets, Sequence):
            p_coord = _extract_param_coord_nd(prm)
            if p_coord is not None:
                for tgt in ep_targets:
                    if not isinstance(tgt, Mapping):
                        continue
                    t_pos = tgt.get("position")
                    if not isinstance(t_pos, (tuple, list)) or not t_pos:
                        continue
                    dist = math.sqrt(
                        sum(
                            (a - float(b)) ** 2
                            for a, b in zip_longest(p_coord, t_pos, fillvalue=0.0)
                        )
                    )
                    if dist <= 2.0:
                        prio = float(tgt.get("priority", 0.5) or 0.5)
                        score += 0.25 * prio * (1.0 - 0.25 * min(2.0, dist))
                        break
        if abs(score) > 1e-6:
            priors[(aid, pk)] = max(-1.5, min(1.2, score))
    return priors


def extract_local_context_features(
    facts: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
) -> frozenset[int]:
    """Extract dimension-agnostic adjacent feature IDs for reflex hazard generalization."""
    feats: set[int] = {
        int(v)
        for k, v in facts.items()
        if isinstance(k, str) and k.startswith("nbr_") and isinstance(v, int) and v > 0
    }
    pg = metadata.get("perceptual_graph") if isinstance(metadata, Mapping) else None
    if not isinstance(pg, Mapping):
        return frozenset(feats)
    raw_ego = pg.get("ego")
    entities = pg.get("entities")
    if not isinstance(entities, Sequence):
        return frozenset(feats)
    if isinstance(raw_ego, (list, tuple)) and raw_ego:
        ego_coord = tuple(int(v) for v in raw_ego)
        dims = len(ego_coord)
        for ent in entities:
            if not isinstance(ent, Mapping):
                continue
            ef = ent.get("feat")
            if not isinstance(ef, int) or ef <= 0:
                continue
            for coord in _extract_pg_entity_coords(ent):
                if len(coord) == dims and all(
                    abs(coord[d] - ego_coord[d]) <= 1 for d in range(dims)
                ):
                    feats.add(int(ef))
                    break
    return frozenset(feats)


def find_stalled_state_transform_hop(
    *,
    start_sig: bytes,
    candidates: Sequence[tuple[str | int, dict[str, Any] | None]],
    edges_map: Mapping[bytes, Mapping[tuple[str | int, str], Any]],
    motion_vectors: Mapping[BindingKey, Any],
    param_registry: Mapping[str, Mapping[str, Any] | None],
    param_key_fn: Callable[[Mapping[str, Any] | None], str],
    is_blocked_fn: Callable[[bytes, str | int, Mapping[str, Any] | None], bool],
    is_oscillating_fn: Callable[[bytes, str | int, Mapping[str, Any] | None], bool],
    is_inert_fn: Callable[[str | int, dict[str, Any] | None], bool],
    max_depth: int = 6,
    max_expansions: int = 128,
) -> list[tuple[str | int, dict[str, Any] | None, str]] | None:
    """BFS over observed transitions for an unprobed non-positional transform when stalled."""
    edges_here = edges_map.get(start_sig, {})
    non_motion_cands: list[tuple[str | int, dict[str, Any] | None, str]] = []
    for aid, prm in candidates:
        pk = param_key_fn(prm)
        if (aid, pk) in motion_vectors:
            continue
        if is_inert_fn(aid, prm):
            continue
        non_motion_cands.append((aid, prm, pk))

    for aid, prm, pk in non_motion_cands:
        if (
            (aid, pk) not in edges_here
            and not is_blocked_fn(start_sig, aid, prm)
            and not is_oscillating_fn(start_sig, aid, prm)
        ):
            return [(aid, prm, "stalled_transform_probe")]

    if not non_motion_cands and not edges_map:
        return None

    queue: deque[tuple[bytes, list[tuple[str | int, dict[str, Any] | None, str]]]] = deque(
        [(start_sig, [])]
    )
    visited: set[bytes] = {start_sig}
    expansions = 0

    while queue and expansions < max_expansions:
        cur_sig, path = queue.popleft()
        expansions += 1
        cur_edges = edges_map.get(cur_sig, {})
        if cur_sig != start_sig and path:
            for aid, prm, pk in non_motion_cands:
                if (aid, pk) not in cur_edges and not is_blocked_fn(cur_sig, aid, prm):
                    return [*path, (aid, prm, "stalled_transform_bfs")]
        if len(path) >= max_depth:
            continue
        for (aid, pk), edge in sorted(cur_edges.items(), key=lambda item: str(item[0])):
            if edge.next_sig == cur_sig or edge.next_sig in visited:
                continue
            raw_p = param_registry.get(pk) if pk else None
            prm = dict(raw_p) if raw_p is not None else None
            if is_blocked_fn(cur_sig, aid, prm):
                continue
            if not path and is_oscillating_fn(cur_sig, aid, prm):
                continue
            visited.add(edge.next_sig)
            queue.append((edge.next_sig, [*path, (aid, prm, "stalled_transform_bfs")]))
    return None


def extract_mediator_action_boosts(
    metadata: Mapping[str, Any] | None,
    avail_ids: Sequence[str | int],
) -> dict[str | int, float] | None:
    """Return identified causal mediator effect boosts for available actions."""
    wm = metadata.get("world_model_context") if isinstance(metadata, Mapping) else None
    med_map = wm.get("verified_mediators") if isinstance(wm, Mapping) else None
    if not isinstance(med_map, Mapping):
        return None
    boosts = {
        aid: float(med_map[str(aid)].get("total_effect", 0.0) or 0.0)
        for aid in avail_ids
        if str(aid) in med_map and med_map[str(aid)].get("identified")
    }
    return boosts or None

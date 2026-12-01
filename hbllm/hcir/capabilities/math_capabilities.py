"""Stateless Layer-0 math, topology, symmetry, and set-cardinality ALUs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from hbllm.hcir.capabilities.cortical_alus import (
    compute_bayesian_posterior_update,
    compute_bellman_risk_backup,
    compute_collision_cone,
    compute_geodesic_field,
)
from hbllm.hcir.fuzzy import (
    BipolarObservation,
    FuzzyExpr,
    FuzzyProfileId,
    RelationCompositionPolicy,
    aggregate_bipolar_evidence,
    apply_hedge,
    evaluate_membership_kernel,
    evaluate_membership_kernel_batch,
    get_fuzzy_profile,
    normalize_by_reference_scale,
)
from hbllm.hcir.primitives import detect_background_color, segment_entities
from hbllm.hcir.reasoning.term_algebra import (
    RewriteRule,
    decode_peano,
    format_term,
    normalize_term,
    term_from_dict,
    term_to_dict,
    unify_terms,
)
from hbllm.hcir.topological_cut_set import TopologicalCutSetAnalyzer

MATH_CAPABILITIES: tuple[str, ...] = (
    "math.connected_components",
    "math.topology_cuts",
    "math.symmetry_score",
    "math.set_cardinality",
    "math.cardinality_propagate",
    "math.geodesic_field",
    "math.bellman_risk_backup",
    "math.collision_cone",
    "math.bayesian_posterior_update",
    "math.term_unify",
    "math.term_eval",
    "math.fuzzy.membership",
    "math.fuzzy.eval",
    "math.fuzzy.compose",
    "math.fuzzy.hedge",
    "math.fuzzy.bipolar",
)


def _to_2d(grid: Any) -> np.ndarray:
    arr = np.asarray(grid)
    return arr[-1] if arr.ndim == 3 else arr


def compute_connected_components(
    grid: Any, *, connectivity: int = 4, bg_color: int | None = None
) -> dict[str, Any]:
    """Segment discrete 4/8-connected entities from a 2D lattice."""
    arr = _to_2d(grid)
    bg = int(detect_background_color(arr)) if bg_color is None else int(bg_color)
    entities = segment_entities(arr, bg_color=bg, connectivity=connectivity)
    return {
        "background_color": bg,
        "count": len(entities),
        "entities": [
            {
                "color": int(e.color),
                "area": int(e.area),
                "width": int(e.width),
                "height": int(e.height),
                "is_frame": bool(e.is_frame),
                "centroid": [float(e.centroid[0]), float(e.centroid[1])],
            }
            for e in entities
        ],
    }


def compute_topology_cuts(
    grid: Any, *, bg_color: int | None = None, walkable_val: int | None = None
) -> dict[str, Any]:
    """Count disconnected passable partitions separated by cut-set barriers."""
    arr = _to_2d(grid)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if walkable_val is not None:
        bg, is_passable = int(walkable_val), arr == int(walkable_val)
    else:
        bg = int(detect_background_color(arr)) if bg_color is None else int(bg_color)
        is_passable = arr != bg
    barriers = {(r, c) for r in range(h) for c in range(w) if not bool(is_passable[r, c])}
    passable = [(r, c) for r in range(h) for c in range(w) if bool(is_passable[r, c])]
    visited: set[tuple[int, int]] = set()
    partitions = 0
    for cell in passable:
        if cell not in visited:
            visited.update(
                TopologicalCutSetAnalyzer.get_reachable_component(
                    start=cell, barrier_cells=barriers, grid_shape=(h, w)
                )
            )
            partitions += 1
    return {"background_color": bg, "partition_count": partitions, "has_cut_set": partitions >= 2}


def compute_symmetry_score(
    grid: Any,
    *,
    axis: str = "vertical",
    max_deviation: float = 2.0,
    min_entities: int = 2,
    min_area: int = 9,
    max_area: int = 36,
    ignore_top_colors: int = 3,
    bg_color: int | None = None,
) -> dict[str, Any]:
    """Measure bilateral centroid symmetry across bounded segmented entities."""
    arr = _to_2d(grid)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    bg = int(detect_background_color(arr)) if bg_color is None else int(bg_color)
    vals, cnts = np.unique(arr, return_counts=True)
    ignored = {int(v) for _, v in sorted(zip(cnts, vals), reverse=True)[:ignore_top_colors]} | {
        0,
        bg,
    }
    entities = [
        e
        for e in segment_entities(arr, bg_color=bg, connectivity=4)
        if e.color not in ignored and min_area <= e.area <= max_area
    ]
    if len(entities) < min_entities:
        return {"symmetric": False, "axis": axis, "min_deviation": float("inf")}
    mid, min_dev, symmetric = (
        (w - 1) / 2.0 if axis == "vertical" else (h - 1) / 2.0,
        float("inf"),
        False,
    )
    for color in {e.color for e in entities}:
        col_ents = [e for e in entities if e.color == color]
        if len(col_ents) in (2, 4):
            coords = [e.centroid[1] if axis == "vertical" else e.centroid[0] for e in col_ents]
            dev = abs((sum(coords) / len(col_ents)) - mid)
            min_dev = min(min_dev, float(dev))
            symmetric = symmetric or (dev <= max_deviation)
    return {"symmetric": symmetric, "axis": axis, "min_deviation": min_dev}


def compute_set_cardinality(
    items_a: Sequence[Any], items_b: Sequence[Any] | None = None
) -> dict[str, Any]:
    """Discrete numerosity & set-comparison ALU."""
    sa, sb = set(items_a), set(items_b or ())
    return {
        "count_a": len(sa),
        "count_b": len(sb),
        "equals": sa == sb,
        "subset": sa.issubset(sb),
        "disjoint": sa.isdisjoint(sb),
    }


def compute_cardinality_propagation(
    constraints: Sequence[Mapping[str, Any]],
    *,
    known_safe: Sequence[Any] = (),
    known_hazard: Sequence[Any] = (),
    max_rounds: int = 64,
) -> dict[str, Any]:
    """Cardinality-constraint propagation ALU (arc-consistency, domain-blind).

    Each constraint is `{"cells": [hashable ids], "count": int}` meaning exactly
    `count` of those ids are hazards. Ids are opaque: cell lists are converted to
    tuples so composite ids (e.g. coordinate lists) work; no spatial logic is applied.

    Unit propagation to a bounded fixpoint:
    - remove known ids from each constraint and subtract known hazards from count;
    - count == 0 marks all remaining ids safe;
    - count == len(remaining) marks all remaining ids hazards;
    - subset rule: when constraint A's cells ⊂ B's cells, derive (B−A, countB−countA).

    Returns {"safe": [...], "hazard": [...], "consistent": bool}, with ids sorted
    by repr for mixed types. consistent=False on contradiction.
    """

    def _norm_id(cell: Any) -> Any:
        return tuple(cell) if isinstance(cell, list) else cell

    safe: set[Any] = {_norm_id(c) for c in known_safe}
    hazard: set[Any] = {_norm_id(c) for c in known_hazard}
    work: list[tuple[frozenset[Any], int]] = [
        (frozenset(_norm_id(c) for c in con.get("cells", ())), int(con.get("count", 0)))
        for con in constraints
    ]

    consistent = True
    for _round in range(max(1, int(max_rounds))):
        changed = False
        reduced: list[tuple[frozenset[Any], int]] = []
        for cells, count in work:
            remaining = cells - safe - hazard
            needed = count - len(cells & hazard)
            if needed < 0 or needed > len(remaining):
                consistent = False
            if needed == 0:
                new_safe = remaining - safe
                if new_safe:
                    safe |= remaining
                    changed = True
            elif len(remaining) > 0 and needed == len(remaining):
                new_haz = remaining - hazard
                if new_haz:
                    hazard |= remaining
                    changed = True
            reduced.append((cells, count))
        work = reduced

        # Subset rule: derive (B−A, countB−countA) when A ⊂ B
        snapshot = list(work)
        derived: set[tuple[frozenset[Any], int]] = set(snapshot)
        for a_cells, a_count in snapshot:
            for b_cells, b_count in snapshot:
                if a_cells < b_cells:
                    cand = (b_cells - a_cells, b_count - a_count)
                    if cand not in derived:
                        derived.add(cand)
                        changed = True
        work = list(derived)

        if not changed or not consistent:
            break

    if safe & hazard:
        consistent = False
    return {
        "safe": sorted(safe, key=repr),
        "hazard": sorted(hazard, key=repr),
        "consistent": consistent,
    }


def compute_fuzzy_membership(
    value: float | Sequence[float],
    *,
    kernel_family: str = "gaussian",
    parameters: Mapping[str, float] | None = None,
    reference_scale_kind: str = "raw",
    scale_context: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate a stateless Layer-0 fuzzy membership kernel over scalar or batch inputs."""
    params_map = {str(k): float(v) for k, v in (parameters or {}).items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        scaled_vals = [
            normalize_by_reference_scale(float(v), reference_scale_kind, scale_context)
            for v in value
        ]
        degs = evaluate_membership_kernel_batch(scaled_vals, kernel_family, params_map)
        return {
            "degrees": [float(d) for d in degs.tolist()],
            "scaled_values": scaled_vals,
            "kernel_family": kernel_family,
            "reference_scale_kind": reference_scale_kind,
        }
    scaled = normalize_by_reference_scale(float(value), reference_scale_kind, scale_context)
    deg = evaluate_membership_kernel(scaled, kernel_family, params_map)
    return {
        "degree": float(deg),
        "scaled_value": float(scaled),
        "kernel_family": kernel_family,
        "reference_scale_kind": reference_scale_kind,
    }


def compute_fuzzy_eval(
    expr: Mapping[str, Any] | FuzzyExpr,
    *,
    bindings: Mapping[str, Any] | None = None,
    profile_id: str = FuzzyProfileId.PRODUCT.value,
    negation_mode: str = "standard",
) -> dict[str, Any]:
    """Evaluate a serialized `FuzzyExpr` AST under a complete `FuzzyLogicProfile`."""
    ast_expr = expr if isinstance(expr, FuzzyExpr) else FuzzyExpr.model_validate(dict(expr))
    prof = get_fuzzy_profile(profile_id, negation_mode=negation_mode)
    deg = ast_expr.evaluate(bindings=bindings, profile=prof)
    return {
        "degree": float(deg),
        "profile_id": prof.profile_id.value,
        "negation_mode": prof.negation_mode.value,
    }


def compute_fuzzy_compose(
    first_relation: str,
    second_relation: str,
    degree_ab: float,
    degree_bc: float,
    *,
    contextual_scope: str = "default",
    geometry_context: Mapping[str, Any] | None = None,
    policy: Mapping[str, Any] | RelationCompositionPolicy | None = None,
) -> dict[str, Any]:
    """Compose two graded relations under a declarative `RelationCompositionPolicy`."""
    if policy is None:
        comp_policy = RelationCompositionPolicy.default_spatial_policy()
    elif isinstance(policy, RelationCompositionPolicy):
        comp_policy = policy
    else:
        comp_policy = RelationCompositionPolicy.model_validate(dict(policy))
    res = comp_policy.compose(
        first_relation,
        second_relation,
        float(degree_ab),
        float(degree_bc),
        contextual_scope=contextual_scope,
        geometry_context=geometry_context,
    )
    return res.model_dump()


def compute_fuzzy_hedge(degree: float, *, hedge: str = "identity") -> dict[str, Any]:
    """Apply a monotonic linguistic hedge modifier to a membership degree."""
    out = apply_hedge(float(degree), hedge)
    return {"degree": float(out), "hedge": hedge}


def compute_fuzzy_bipolar(
    observations: Sequence[Mapping[str, Any] | BipolarObservation],
    *,
    profile_id: str = FuzzyProfileId.LUKASIEWICZ.value,
    ignorance_prior: float = 2.0,
    saturation_scale: float = 1.0,
    half_life_seconds: float | None = None,
) -> dict[str, Any]:
    """Compute correlation-normalized bipolar support/refutation, ignorance, and conflict."""
    parsed = [
        obs if isinstance(obs, BipolarObservation) else BipolarObservation.model_validate(dict(obs))
        for obs in observations
    ]
    state = aggregate_bipolar_evidence(
        parsed,
        profile_id=profile_id,
        ignorance_prior=float(ignorance_prior),
        saturation_scale=float(saturation_scale),
        half_life_seconds=half_life_seconds,
    )
    return state.model_dump()


def compute_term_unify(
    term_a: Mapping[str, Any],
    term_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Stateless first-order structural unification over serialized `SymTerm` dicts."""
    ta = term_from_dict(term_a)
    tb = term_from_dict(term_b)
    subst = unify_terms(ta, tb)
    if subst is None:
        return {"matched": False, "subst": {}}
    return {"matched": True, "subst": {k: term_to_dict(v) for k, v in subst.items()}}


def compute_term_eval(
    term: Mapping[str, Any],
    rules: Sequence[Mapping[str, Any]] = (),
    *,
    fuel: int = 256,
) -> dict[str, Any]:
    """Stateless bounded equational normalization of a `SymTerm` under explicit rules."""
    parsed_term = term_from_dict(term)
    parsed_rules = [RewriteRule.from_dict(r) for r in rules]
    norm, steps = normalize_term(parsed_term, parsed_rules, fuel=max(1, int(fuel)))
    decoded = decode_peano(norm)
    return {
        "term": term_to_dict(norm),
        "formatted": format_term(norm),
        "steps": int(steps),
        "decoded_int": decoded,
    }


class MathCapabilityExecutor:
    """Stateless kernel executor exposing `math.*` Layer-0 ALUs via `Opcode.EXECUTE`."""

    def __init__(self, default_capability: str = "math.topology_cuts") -> None:
        self._default_capability = default_capability

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability", self._default_capability))
        if cap == "math.connected_components":
            return compute_connected_components(
                params["grid"],
                connectivity=int(params.get("connectivity", 4)),
                bg_color=params.get("bg_color"),
            )
        if cap == "math.topology_cuts":
            return compute_topology_cuts(
                params["grid"],
                bg_color=params.get("bg_color"),
                walkable_val=params.get("walkable_val"),
            )
        if cap == "math.symmetry_score":
            return compute_symmetry_score(
                params["grid"],
                axis=str(params.get("axis", "vertical")),
                max_deviation=float(params.get("max_deviation", 2.0)),
                min_entities=int(params.get("min_entities", 2)),
                min_area=int(params.get("min_area", 9)),
                max_area=int(params.get("max_area", 36)),
                ignore_top_colors=int(params.get("ignore_top_colors", 3)),
                bg_color=params.get("bg_color"),
            )
        if cap == "math.set_cardinality":
            return compute_set_cardinality(params.get("items_a", ()), params.get("items_b"))
        if cap == "math.cardinality_propagate":
            return compute_cardinality_propagation(
                params.get("constraints", ()),
                known_safe=params.get("known_safe", ()),
                known_hazard=params.get("known_hazard", ()),
            )
        if cap == "math.geodesic_field":
            return compute_geodesic_field(
                params.get("grid"),
                params.get("goal_cells", ()),
                impassable_cells=params.get("impassable_cells", ()),
                step_costs=params.get("step_costs"),
                start_cell=params.get("start_cell"),
                step_size=int(params.get("step_size", 1)),
            )
        if cap == "math.bellman_risk_backup":
            return compute_bellman_risk_backup(
                params["grid_shape"],
                params.get("goal_cells", ()),
                lethal_cells=params.get("lethal_cells", ()),
                blocked_cells=params.get("blocked_cells", ()),
                transition_noise=float(params.get("transition_noise", 0.0)),
                gamma=float(params.get("gamma", 0.95)),
                goal_reward=float(params.get("goal_reward", 10.0)),
                step_penalty=float(params.get("step_penalty", 0.1)),
                risk_penalty=float(params.get("risk_penalty", 50.0)),
                horizon=int(params.get("horizon", 24)),
                start_cell=params.get("start_cell"),
            )
        if cap == "math.collision_cone":
            return compute_collision_cone(
                params["grid_shape"],
                params.get("avatar_trajectory", ()),
                params.get("threat_states", ()),
                blocked_cells=params.get("blocked_cells", ()),
                step_size=int(params.get("step_size", 1)),
            )
        if cap == "math.bayesian_posterior_update":
            return compute_bayesian_posterior_update(
                alpha_pass=float(params.get("alpha_pass", 0.5)),
                beta_block=float(params.get("beta_block", 0.5)),
                gamma_lethal=float(params.get("gamma_lethal", 0.05)),
                delta_goal=float(params.get("delta_goal", 0.05)),
                observations=params.get("observations", ()),
                risk_weight=float(params.get("risk_weight", 50.0)),
            )
        if cap == "math.fuzzy.membership":
            raw_val = params["values"] if "values" in params else params.get("value", 0.0)
            return compute_fuzzy_membership(
                raw_val,
                kernel_family=str(params.get("kernel_family", "gaussian")),
                parameters=params.get("parameters"),
                reference_scale_kind=str(params.get("reference_scale_kind", "raw")),
                scale_context=params.get("scale_context"),
            )
        if cap == "math.fuzzy.eval":
            return compute_fuzzy_eval(
                params["expr"],
                bindings=params.get("bindings"),
                profile_id=str(params.get("profile_id", FuzzyProfileId.PRODUCT.value)),
                negation_mode=str(params.get("negation_mode", "standard")),
            )
        if cap == "math.fuzzy.compose":
            return compute_fuzzy_compose(
                str(params["first_relation"]),
                str(params["second_relation"]),
                float(params.get("degree_ab", 0.0)),
                float(params.get("degree_bc", 0.0)),
                contextual_scope=str(params.get("contextual_scope", "default")),
                geometry_context=params.get("geometry_context"),
                policy=params.get("policy"),
            )
        if cap == "math.fuzzy.hedge":
            return compute_fuzzy_hedge(
                float(params.get("degree", 0.0)),
                hedge=str(params.get("hedge", "identity")),
            )
        if cap == "math.term_unify":
            return compute_term_unify(params["term_a"], params["term_b"])
        if cap == "math.term_eval":
            return compute_term_eval(
                params["term"],
                params.get("rules", ()),
                fuel=int(params.get("fuel", 256)),
            )
        if cap == "math.fuzzy.bipolar":
            return compute_fuzzy_bipolar(
                params.get("observations", ()),
                profile_id=str(params.get("profile_id", FuzzyProfileId.LUKASIEWICZ.value)),
                ignorance_prior=float(params.get("ignorance_prior", 2.0)),
                saturation_scale=float(params.get("saturation_scale", 1.0)),
                half_life_seconds=params.get("half_life_seconds"),
            )
        return {"error": f"Unknown math capability: {cap}"}


__all__ = [
    "MATH_CAPABILITIES",
    "MathCapabilityExecutor",
    "compute_bayesian_posterior_update",
    "compute_bellman_risk_backup",
    "compute_cardinality_propagation",
    "compute_collision_cone",
    "compute_connected_components",
    "compute_fuzzy_bipolar",
    "compute_fuzzy_compose",
    "compute_fuzzy_eval",
    "compute_fuzzy_hedge",
    "compute_fuzzy_membership",
    "compute_geodesic_field",
    "compute_set_cardinality",
    "compute_symmetry_score",
    "compute_term_eval",
    "compute_term_unify",
    "compute_topology_cuts",
]

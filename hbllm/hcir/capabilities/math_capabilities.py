"""Stateless Layer-0 math, topology, symmetry, and set-cardinality ALUs."""

from __future__ import annotations

import ast
import math
import operator
import uuid
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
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
    "math.eval",
    "math.discover",
    "math.fuzzy.membership",
    "math.fuzzy.eval",
    "math.fuzzy.compose",
    "math.fuzzy.hedge",
    "math.fuzzy.bipolar",
)

# Canonical pure-ALU allowlist excluding effectful/proposal discovery capabilities.
PURE_MATH_CAPABILITIES: tuple[str, ...] = tuple(
    cap for cap in MATH_CAPABILITIES if cap != "math.discover"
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
                    start=cell, blocked_nodes=barriers, grid_shape=(h, w)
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
    bounded_fuel = max(1, min(int(fuel), 10_000))
    norm, steps = normalize_term(parsed_term, parsed_rules, fuel=bounded_fuel)
    decoded = decode_peano(norm)
    return {
        "term": term_to_dict(norm),
        "formatted": format_term(norm),
        "steps": int(steps),
        "decoded_int": decoded,
    }


_SAFE_MATH_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_SAFE_MATH_UNARYOPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _safe_factorial(n: int | float) -> int:
    if isinstance(n, bool) or not float(n).is_integer() or n < 0 or n > 170:
        raise ValueError(f"factorial argument out of bounds [0..170]: {n}")
    return math.factorial(int(n))


def _safe_pow(base: Any, exp: Any, mod: Any | None = None) -> Any:
    if (
        isinstance(base, bool)
        or isinstance(exp, bool)
        or (mod is not None and isinstance(mod, bool))
    ):
        raise ValueError("Boolean operands are not permitted in pow()")
    exp_f = float(exp)
    base_f = float(base)
    if not (math.isfinite(exp_f) and math.isfinite(base_f)):
        raise ValueError("Non-finite operand in pow()")
    if abs(exp_f) > 1000 or (abs(exp_f) > 10 and abs(base_f) > 1e6):
        raise ValueError("Exponent exceeds bounded safety limit")
    if mod is not None:
        return pow(base, exp, mod)
    return pow(base, exp)


_SAFE_MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": _safe_factorial,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": _safe_pow,
}

_MAX_MATH_AST_DEPTH = 64
_MAX_MATH_AST_NODES = 256


def _eval_math_ast(
    node: ast.AST,
    variables: Mapping[str, float],
    *,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> Any:
    if _depth > _MAX_MATH_AST_DEPTH:
        raise ValueError("Math expression exceeds maximum nesting depth")
    if _budget is None:
        _budget = [_MAX_MATH_AST_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ValueError("Math expression exceeds maximum AST node budget")

    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body, variables, _depth=_depth + 1, _budget=_budget)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        raise ValueError(f"Unsupported literal in math expression: {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id in _SAFE_MATH_CONSTANTS:
            return _SAFE_MATH_CONSTANTS[node.id]
        raise ValueError(f"Unknown mathematical identifier: {node.id}")
    if isinstance(node, ast.UnaryOp):
        unary_fn = _SAFE_MATH_UNARYOPS.get(type(node.op))
        if unary_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return unary_fn(_eval_math_ast(node.operand, variables, _depth=_depth + 1, _budget=_budget))
    if isinstance(node, ast.BinOp):
        left = _eval_math_ast(node.left, variables, _depth=_depth + 1, _budget=_budget)
        right = _eval_math_ast(node.right, variables, _depth=_depth + 1, _budget=_budget)
        if isinstance(node.op, ast.Pow):
            return _safe_pow(left, right)
        bin_fn = _SAFE_MATH_BINOPS.get(type(node.op))
        if bin_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return bin_fn(left, right)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Unsupported function call in math expression")
        fn = _SAFE_MATH_FUNCS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unknown mathematical function: {node.func.id}")
        args = [_eval_math_ast(a, variables, _depth=_depth + 1, _budget=_budget) for a in node.args]
        return fn(*args)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_math_ast(e, variables, _depth=_depth + 1, _budget=_budget) for e in node.elts]
    raise ValueError(f"Unsupported math syntax: {type(node).__name__}")


def _format_numeric_result(val: Any) -> str:
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return str(int(val))
    return str(val)


_MAX_MATH_EXPR_LEN = 4096


def _eval_exact_fraction_ast(
    node: ast.AST,
    variables: Mapping[str, Fraction],
    *,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> Fraction:
    if _depth > _MAX_MATH_AST_DEPTH:
        raise ValueError("Math expression exceeds maximum nesting depth")
    if _budget is None:
        _budget = [_MAX_MATH_AST_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ValueError("Math expression exceeds maximum AST node budget")

    if isinstance(node, ast.Expression):
        return _eval_exact_fraction_ast(node.body, variables, _depth=_depth + 1, _budget=_budget)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            raise ValueError(f"Unsupported literal in exact math expression: {node.value!r}")
        if isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node.value, float):
            if not math.isfinite(node.value):
                raise ValueError("Non-finite literal in exact math expression")
            return Fraction(str(node.value))
        raise ValueError(f"Unsupported literal in exact math expression: {node.value!r}")
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        raise ValueError(f"Unknown mathematical identifier: {node.id}")
    if isinstance(node, ast.UnaryOp):
        val = _eval_exact_fraction_ast(node.operand, variables, _depth=_depth + 1, _budget=_budget)
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_exact_fraction_ast(node.left, variables, _depth=_depth + 1, _budget=_budget)
        right = _eval_exact_fraction_ast(node.right, variables, _depth=_depth + 1, _budget=_budget)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return Fraction(left // right)
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ZeroDivisionError("modulo by zero")
            return left % right
        if isinstance(node.op, ast.Pow):
            if right.denominator != 1 or abs(right.numerator) > 64:
                raise ValueError("Exact rational exponent must be an integer with |exp| <= 64")
            return left**right.numerator
        raise ValueError(f"Unsupported binary operator in exact mode: {type(node.op).__name__}")
    raise ValueError(f"Unsupported syntax in exact math expression: {type(node).__name__}")


def _check_additive_unit_compatibility(
    node: ast.AST,
    quantities: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Return canonical unit for *node* or raise ValueError on additive dimensional mismatch."""
    if isinstance(node, ast.Expression):
        return _check_additive_unit_compatibility(node.body, quantities)
    if isinstance(node, ast.Name):
        info = quantities.get(node.id)
        if info is not None and info.get("unit"):
            return str(info["unit"]).strip()
        return None
    if isinstance(node, ast.UnaryOp):
        return _check_additive_unit_compatibility(node.operand, quantities)
    if isinstance(node, ast.BinOp):
        lu = _check_additive_unit_compatibility(node.left, quantities)
        ru = _check_additive_unit_compatibility(node.right, quantities)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if lu and ru and lu != ru:
                raise ValueError(f"Dimensional mismatch: cannot combine '{lu}' with '{ru}'")
            return lu or ru
        if isinstance(node.op, ast.Mult):
            if lu and ru:
                return f"{lu}*{ru}"
            return lu or ru
        if isinstance(node.op, ast.Div):
            if lu and ru:
                return None if lu == ru else f"{lu}/{ru}"
            return lu
        return lu
    return None


def compute_math_eval(
    expression: str | None = None,
    *,
    term: Mapping[str, Any] | None = None,
    rules: Sequence[Mapping[str, Any]] = (),
    variables: Mapping[str, float] | None = None,
    quantities: Mapping[str, Mapping[str, Any]] | None = None,
    exact: bool = False,
    fuel: int = 256,
) -> dict[str, Any]:
    """Safely evaluate arithmetic expressions (AST-only, optional exact Fraction) or `SymTerm` forms."""
    if term is not None:
        try:
            out = compute_term_eval(term, rules=rules, fuel=fuel)
        except (TypeError, ValueError, RecursionError) as exc:
            return {"ok": False, "status": "INVALID", "error": str(exc)}
        return {
            "ok": True,
            "status": "SUCCESS",
            "value_kind": "symbolic_term",
            "expression": str(expression or out.get("formatted", "")),
            "value": out.get("decoded_int")
            if out.get("decoded_int") is not None
            else out["formatted"],
            "content": f"{out['formatted']} = {out['decoded_int']}"
            if out.get("decoded_int") is not None
            else str(out["formatted"]),
            **out,
        }

    expr_str = str(expression or "").strip()
    if not expr_str:
        return {"ok": False, "status": "INVALID", "error": "No mathematical expression provided."}
    if len(expr_str) > _MAX_MATH_EXPR_LEN:
        return {
            "ok": False,
            "status": "INVALID",
            "expression": expr_str[:128],
            "error": f"Expression exceeds maximum length ({_MAX_MATH_EXPR_LEN})",
        }

    clean_vars: dict[str, float | int] = {}
    if variables:
        for k, v in variables.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return {
                    "ok": False,
                    "status": "INVALID",
                    "expression": expr_str,
                    "error": f"Invalid variable '{k}': expected finite number, got {type(v).__name__}",
                }
            if isinstance(v, float) and not math.isfinite(v):
                return {
                    "ok": False,
                    "status": "INVALID",
                    "expression": expr_str,
                    "error": f"Invalid variable '{k}': value must be finite",
                }
            clean_vars[k] = v

    try:
        parsed = ast.parse(expr_str, mode="eval")
        result_unit: str | None = None
        if quantities:
            result_unit = _check_additive_unit_compatibility(parsed, quantities)
            for qk, qinfo in quantities.items():
                if qk not in clean_vars and "value" in qinfo:
                    qv = qinfo["value"]
                    if isinstance(qv, bool) or not isinstance(qv, (int, float)):
                        raise ValueError(f"Invalid quantity value for '{qk}'")
                    if isinstance(qv, float) and not math.isfinite(qv):
                        raise ValueError(f"Non-finite quantity value for '{qk}'")
                    clean_vars[qk] = qv

        if exact:
            frac_vars = {
                k: Fraction(v) if isinstance(v, int) else Fraction(str(v))
                for k, v in clean_vars.items()
            }
            frac = _eval_exact_fraction_ast(parsed, frac_vars)
            if frac.denominator == 1:
                value_kind = "exact_integer"
                normalized_val: Any = frac.numerator
                rendered = str(frac.numerator)
            else:
                value_kind = "exact_rational"
                normalized_val = float(frac)
                rendered = f"{frac.numerator}/{frac.denominator}"
            out_exact: dict[str, Any] = {
                "ok": True,
                "status": "SUCCESS",
                "value_kind": value_kind,
                "numerator": frac.numerator,
                "denominator": frac.denominator,
                "expression": expr_str,
                "value": normalized_val,
                "result_text": rendered,
                "content": f"{expr_str} = {rendered}" + (f" {result_unit}" if result_unit else ""),
            }
            if result_unit:
                out_exact["unit"] = result_unit
            return out_exact

        val = _eval_math_ast(parsed, clean_vars)
        if isinstance(val, complex):
            return {
                "ok": False,
                "status": "UNSUPPORTED",
                "expression": expr_str,
                "error": "Complex numeric results are not supported",
            }
        if isinstance(val, float) and not math.isfinite(val):
            raise ValueError("Numeric result is non-finite")
        if isinstance(val, int) and not isinstance(val, bool):
            value_kind = "exact_integer"
            normalized_val = val
        elif isinstance(val, float) and val.is_integer() and abs(val) < 1e15:
            value_kind = "exact_integer"
            normalized_val = int(val)
        else:
            value_kind = "approximate_float"
            normalized_val = val
        rendered = _format_numeric_result(normalized_val)
    except (
        SyntaxError,
        ValueError,
        TypeError,
        ZeroDivisionError,
        OverflowError,
        RecursionError,
    ) as exc:
        return {"ok": False, "status": "INVALID", "expression": expr_str, "error": str(exc)}

    out_num: dict[str, Any] = {
        "ok": True,
        "status": "SUCCESS",
        "value_kind": value_kind,
        "expression": expr_str,
        "value": normalized_val,
        "result_text": rendered,
        "content": f"{expr_str} = {rendered}" + (f" {result_unit}" if result_unit else ""),
    }
    if result_unit:
        out_num["unit"] = result_unit
    return out_num


def _normalize_inline_math_corpus(raw_content: str) -> str:
    """Convert raw equation lines into canonical MATH_EXAMPLE/MATH_CONJECTURE lines."""
    lines: list[str] = []
    for raw_line in raw_content.splitlines():
        for clause in raw_line.split(";"):
            item = clause.strip()
            if not item:
                continue
            upper = item.upper()
            if upper.startswith(
                ("MATH_EXAMPLE", "EXAMPLE", "MATH_AXIOM", "AXIOM", "MATH_CONJECTURE", "CONJECTURE")
            ):
                lines.append(item)
            elif "=" in item:
                lhs, rhs = item.split("=", 1)
                lhs_s, rhs_s = lhs.strip(), rhs.strip()
                if "(" in lhs_s and ")" in lhs_s and rhs_s.isdigit():
                    lines.append(f"MATH_EXAMPLE: {lhs_s} = {rhs_s}")
                else:
                    lines.append(f"MATH_CONJECTURE: {lhs_s} = {rhs_s}")
    return "\n".join(lines)


def compute_math_discover(
    content: str = "",
    *,
    doc_id: str | None = None,
    tenant_id: str | None = None,
    span_store: Any | None = None,
    workspace: Any | None = None,
    discover_theories: bool = True,
    max_proofs: int = 12,
    max_vars: int = 3,
    compile_report: bool = False,
) -> dict[str, Any]:
    """Run deterministic mathematical law synthesis and verification via `MathematicalCorpusEngine`."""
    from hbllm.hcir.reasoning.mathematical_corpus_bridge import MathematicalCorpusEngine
    from hbllm.hcir.reasoning.operators.base import FrozenGraphView
    from hbllm.hcir.reasoning.operators.theory_discovery import MathematicalDiscoveryOperator
    from hbllm.hcir.stores import InMemorySpanStore, ingest_text

    eff_tenant = tenant_id or getattr(workspace, "tenant_id", None) or "default"
    engine = MathematicalCorpusEngine()

    if span_store is not None and doc_id:
        res = engine.discover_from_corpus(
            span_store,
            tenant_id=eff_tenant,
            doc_id=doc_id,
            workspace=workspace,
            discover_theories=discover_theories,
            max_proofs=max_proofs,
            max_vars=max_vars,
            compile_report=compile_report,
        )
    else:
        normalized = _normalize_inline_math_corpus(content)
        if normalized:
            eff_doc = doc_id or f"inline_math_{uuid.uuid4().hex[:8]}"
            mem_store = InMemorySpanStore()
            ingest_text(mem_store, normalized, tenant_id=eff_tenant, doc_id=eff_doc)
            res = engine.discover_from_corpus(
                mem_store,
                tenant_id=eff_tenant,
                doc_id=eff_doc,
                workspace=workspace,
                discover_theories=discover_theories,
                max_proofs=max_proofs,
                max_vars=max_vars,
                compile_report=compile_report,
            )
        else:
            math_op = MathematicalDiscoveryOperator()
            view = (
                FrozenGraphView.from_graph(workspace.graph)
                if workspace is not None
                else FrozenGraphView(nodes={}, edges={})
            )
            theory_eng = math_op._hydrate_engine(view)
            theorems = (
                theory_eng.discover_conjectures_and_theorems(
                    max_proofs=max_proofs, max_vars=max_vars
                )
                if (discover_theories and theory_eng.operators)
                else []
            )
            proved = [
                {
                    "statement_id": t.statement_id,
                    "claim": f"{format_term(t.lhs)} = {format_term(t.rhs)}",
                    "proof_method": t.proof.method if t.proof is not None else "induction",
                    "status": t.status,
                }
                for t in theorems
                if t.status == "proved"
            ]
            summary = (
                f"Math discovery across {len(theory_eng.operators)} operators: "
                f"{len(proved)} proved theorems."
            )
            return {
                "ok": True,
                "status": "SUCCESS",
                "proof_verified": bool(proved),
                "operators": sorted(theory_eng.operators.keys()),
                "proved_theorems": proved,
                "falsified_conjectures": [],
                "empirical_conjectures": [],
                "nodes_committed": 0,
                "content": summary,
            }

    proved_claims = [t.get("claim", "") for t in res.proved_theorems]
    falsified_claims = [c.get("claim", "") for c in res.falsified_conjectures]
    parts = [
        f"Math discovery ({res.doc_id}): {res.examples_scanned} examples, "
        f"{res.axioms_scanned} axioms, {res.conjectures_scanned} conjectures",
        f"synthesized={list(res.synthesized_operators)}",
        f"proved={len(res.proved_theorems)}",
        f"falsified={len(res.falsified_conjectures)}",
    ]
    if proved_claims:
        parts.append("proved_claims=" + "; ".join(proved_claims[:5]))
    if falsified_claims:
        parts.append("falsified_claims=" + "; ".join(falsified_claims[:3]))
    return {
        "ok": True,
        "status": "SUCCESS",
        "proof_verified": bool(res.proved_theorems),
        "doc_id": res.doc_id,
        "examples_scanned": res.examples_scanned,
        "axioms_scanned": res.axioms_scanned,
        "conjectures_scanned": res.conjectures_scanned,
        "synthesized_operators": list(res.synthesized_operators),
        "proved_theorems": list(res.proved_theorems),
        "falsified_conjectures": list(res.falsified_conjectures),
        "empirical_conjectures": list(res.empirical_conjectures),
        "nodes_committed": res.nodes_committed,
        "content": "; ".join(parts),
    }


class MathCapabilityExecutor:
    """Stateless kernel executor exposing `math.*` Layer-0 ALUs via `Opcode.EXECUTE`."""

    def __init__(
        self,
        default_capability: str = "math.topology_cuts",
        workspace: Any | None = None,
        span_store: Any | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._workspace = workspace
        self._span_store = span_store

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
        if cap == "math.eval":
            return compute_math_eval(
                params.get("expression") or params.get("content") or params.get("target"),
                term=params.get("term"),
                rules=params.get("rules", ()),
                variables=params.get("variables"),
                quantities=params.get("quantities"),
                exact=bool(params.get("exact", False)),
                fuel=int(params.get("fuel", 256)),
            )
        if cap == "math.discover":
            if params.get("read_only") is True or params.get("speculative") is True:
                return {
                    "ok": False,
                    "status": "DENIED",
                    "error": "math.discover is denied in read_only/speculative mode",
                }
            supplied_ws = params.get("workspace")
            if (
                self._workspace is not None
                and supplied_ws is not None
                and supplied_ws is not self._workspace
            ):
                return {
                    "ok": False,
                    "status": "DENIED",
                    "error": "Caller cannot substitute live workspace handle",
                }
            supplied_store = params.get("span_store")
            if (
                self._span_store is not None
                and supplied_store is not None
                and supplied_store is not self._span_store
            ):
                return {
                    "ok": False,
                    "status": "DENIED",
                    "error": "Caller cannot substitute live span_store handle",
                }
            return compute_math_discover(
                str(
                    params.get("content") or params.get("expression") or params.get("target") or ""
                ),
                doc_id=params.get("doc_id"),
                tenant_id=params.get("tenant_id"),
                span_store=self._span_store if self._span_store is not None else supplied_store,
                workspace=self._workspace if self._workspace is not None else supplied_ws,
                discover_theories=bool(params.get("discover_theories", True)),
                max_proofs=int(params.get("max_proofs", 12)),
                max_vars=int(params.get("max_vars", 3)),
                compile_report=bool(params.get("compile_report", False)),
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
    "PURE_MATH_CAPABILITIES",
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
    "compute_math_discover",
    "compute_math_eval",
    "compute_set_cardinality",
    "compute_symmetry_score",
    "compute_term_eval",
    "compute_term_unify",
    "compute_topology_cuts",
]

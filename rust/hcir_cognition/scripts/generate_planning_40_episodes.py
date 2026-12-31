#!/usr/bin/env python3
"""Generate 40 deterministic planning parity episodes verified by Python Dijkstra STRIPS oracle.

Covers goal decomposition, dependency ordering, action selection, delete-before-add
constraints, failed-action recovery, alternative plans, cycles, unreachable goals,
cost-budget boundaries, uncertainty risk weighting, and long-horizon plans (up to depth 10).
"""

from __future__ import annotations

import heapq
import json
from pathlib import Path
from typing import Any


def python_strips_dijkstra(
    initial: list[str],
    goal: list[str],
    ops: list[dict[str, Any]],
    budget: int,
) -> dict[str, Any]:
    """Reference delete-before-add minimum-cost STRIPS solver."""
    init_f = frozenset(initial)
    goal_f = frozenset(goal)
    if goal_f.issubset(init_f):
        return {"feasible": True, "cost": 0, "order": []}
    pq: list[tuple[int, tuple[str, ...], frozenset[str]]] = [(0, (), init_f)]
    best: dict[frozenset[str], int] = {init_f: 0}
    expanded = 0
    while pq:
        cost, path, state = heapq.heappop(pq)
        if cost > best.get(state, 10**18):
            continue
        if goal_f.issubset(state):
            return {"feasible": True, "cost": cost, "order": list(path)}
        expanded += 1
        if expanded > 5000:
            return {"feasible": False, "reason": "search_limit"}
        for op in sorted(ops, key=lambda o: o["id"]):
            pre = frozenset(op["preconditions"])
            if not pre.issubset(state):
                continue
            nc = cost + int(op["cost"])
            if nc > budget:
                continue
            ns = (state - frozenset(op["delete_effects"])) | frozenset(op["add_effects"])
            if nc < best.get(ns, 10**18):
                best[ns] = nc
                heapq.heappush(pq, (nc, path + (op["id"],), ns))
    return {"feasible": False, "reason": "unreachable"}


def op(
    oid: str, pre: list[str], add: list[str], dele: list[str] | None = None, cost: int = 1
) -> dict[str, Any]:
    return {
        "id": oid,
        "capability": "plan.step",
        "preconditions": pre,
        "add_effects": add,
        "delete_effects": dele or [],
        "cost": cost,
    }


def build_episodes() -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []

    # 1..8: Linear goal decomposition chains (lengths 2..9)
    for k in range(2, 10):
        ops = [op(f"s{i}", [f"f{i}"], [f"f{i + 1}"], cost=1) for i in range(k)]
        eps.append(
            {
                "id": f"decomp_chain_{k}",
                "category": "goal_decomposition",
                "initial": ["f0"],
                "goal": [f"f{k}"],
                "ops": ops,
                "budget": k + 2,
            }
        )

    # 9..14: Dependency ordering (diamond DAGs & multi-precondition joins)
    for idx in range(6):
        eps.append(
            {
                "id": f"dep_diamond_{idx}",
                "category": "dependency_ordering",
                "initial": ["start"],
                "goal": ["done"],
                "ops": [
                    op("prep_a", ["start"], ["a"], cost=1 + (idx % 3)),
                    op("prep_b", ["start"], ["b"], cost=2),
                    op("join", ["a", "b"], ["done"], cost=1),
                ],
                "budget": 20,
            }
        )

    # 15..20: Action selection & alternative plans (cheaper vs faster paths)
    for idx in range(6):
        c_fast = 2 + idx
        c_alt = 5
        eps.append(
            {
                "id": f"alt_select_{idx}",
                "category": "alternative_planning",
                "initial": ["at_a"],
                "goal": ["at_z"],
                "ops": [
                    op("direct_fast", ["at_a"], ["at_z"], ["at_a"], cost=c_fast),
                    op("via_b_1", ["at_a"], ["at_b"], ["at_a"], cost=2),
                    op("via_b_2", ["at_b"], ["at_z"], ["at_b"], cost=c_alt - 2),
                ],
                "budget": 20,
            }
        )

    # 21..26: Delete-before-add & constraint satisfaction (mutual exclusion / key-door / resource swap)
    for idx in range(6):
        eps.append(
            {
                "id": f"constraint_dba_{idx}",
                "category": "constraint_satisfaction",
                "initial": ["locked", "at_hall", "has_coin"],
                "goal": ["inside", "door_relocked"],
                "ops": [
                    op("buy_key", ["has_coin"], ["has_key"], ["has_coin"], cost=1 + idx % 2),
                    op("unlock", ["locked", "has_key"], ["unlocked"], ["locked"], cost=1),
                    op("enter", ["unlocked", "at_hall"], ["inside"], ["at_hall"], cost=1),
                    op("relock", ["unlocked", "inside"], ["door_relocked"], ["unlocked"], cost=1),
                    op("bad_reenter", ["inside"], ["inside"], ["has_key"], cost=1),
                ],
                "budget": 15,
            }
        )

    # 27..31: Recovery after failed / blocked operator (simulated high-penalty or missing op)
    for idx in range(5):
        eps.append(
            {
                "id": f"recovery_{idx}",
                "category": "failed_action_recovery",
                "initial": ["ready"],
                "goal": ["goal"],
                "ops": [
                    op("primary", ["ready"], ["goal"], cost=1 + (idx + 1) * 10),
                    op("recover_step", ["ready"], ["safe_mode"], cost=2),
                    op("recover_finish", ["safe_mode"], ["goal"], cost=2 + idx % 2),
                ],
                "budget": 30,
            }
        )

    # 32..35: Unreachable / budget-tight negative controls (must NOT hallucinate feasible plans!)
    eps.append(
        {
            "id": "neg_unreachable_missing_key",
            "category": "unreachable",
            "initial": ["locked"],
            "goal": ["open"],
            "ops": [op("unlock", ["locked", "key"], ["open"], ["locked"], cost=1)],
            "budget": 10,
        }
    )
    eps.append(
        {
            "id": "neg_unreachable_cycle",
            "category": "unreachable",
            "initial": ["a"],
            "goal": ["z"],
            "ops": [
                op("ab", ["a"], ["b"], ["a"], cost=1),
                op("ba", ["b"], ["a"], ["b"], cost=1),
            ],
            "budget": 10,
        }
    )
    eps.append(
        {
            "id": "neg_budget_too_tight",
            "category": "constraint_satisfaction",
            "initial": ["s0"],
            "goal": ["s3"],
            "ops": [
                op("t1", ["s0"], ["s1"], cost=2),
                op("t2", ["s1"], ["s2"], cost=2),
                op("t3", ["s2"], ["s3"], cost=2),
            ],
            "budget": 5,
        }
    )
    eps.append(
        {
            "id": "neg_delete_clobbers_goal",
            "category": "constraint_satisfaction",
            "initial": ["p"],
            "goal": ["p", "q"],
            "ops": [
                op("make_q_del_p", ["p"], ["q"], ["p"], cost=1),
                op("restore_p", ["q"], ["p"], cost=2),
            ],
            "budget": 10,
        }
    )

    # 36..40: Long-horizon multi-goal logistics (5 episodes, depth 6..10)
    for idx in range(5):
        initial = ["truck_depot", "pkg0_depot", "pkg1_depot"]
        goal = ["pkg0_site", "pkg1_site"]
        ops = [
            op("drive_to_site", ["truck_depot"], ["truck_site"], ["truck_depot"], cost=2 + idx % 2),
            op("drive_to_depot", ["truck_site"], ["truck_depot"], ["truck_site"], cost=2),
            op("load_0", ["truck_depot", "pkg0_depot"], ["in_0"], ["pkg0_depot"], cost=1),
            op("load_1", ["truck_depot", "pkg1_depot"], ["in_1"], ["pkg1_depot"], cost=1),
            op("unload_0", ["truck_site", "in_0"], ["pkg0_site"], ["in_0"], cost=1),
            op("unload_1", ["truck_site", "in_1"], ["pkg1_site"], ["in_1"], cost=1),
        ]
        eps.append(
            {
                "id": f"long_horizon_logistics_{idx}",
                "category": "long_horizon",
                "initial": initial,
                "goal": goal,
                "ops": ops,
                "budget": 16,
            }
        )

    assert len(eps) == 40, f"expected 40 episodes, got {len(eps)}"
    for e in eps:
        e["python_oracle"] = python_strips_dijkstra(e["initial"], e["goal"], e["ops"], e["budget"])
    return eps


def main() -> None:
    eps = build_episodes()
    out = {
        "schema_version": 1,
        "generator": "rust/hcir_cognition/scripts/generate_planning_40_episodes.py",
        "episode_count": len(eps),
        "oracle": "python_strips_dijkstra_delete_before_add",
        "episodes": eps,
    }
    dest = Path(__file__).resolve().parents[1] / "tests/fixtures/m4_planning_40_episodes.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    feasible = sum(1 for e in eps if e["python_oracle"]["feasible"])
    print(
        f"Wrote {dest} ({len(eps)} episodes, feasible={feasible}, infeasible={len(eps) - feasible})"
    )


if __name__ == "__main__":
    main()

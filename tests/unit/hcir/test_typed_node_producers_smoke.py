"""F1 smoke test: engine steps + offline consolidation must not produce SchemaVerifier/ScopeVerifier rejections."""

from __future__ import annotations

import asyncio
import math
from typing import Any

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.percept import ActuatorSchema
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

_VERIFIER_AUTHORS = {"SchemaVerifier", "ScopeVerifier"}


def _schema_scope_rejections(tm: Any) -> list[str]:
    rejected = getattr(tm, "rejected_log", None)
    out: list[str] = []
    if not callable(rejected):
        return out
    for tx in rejected():
        for ann in getattr(tx, "annotations", []):
            if (
                getattr(ann, "author", "") in _VERIFIER_AUTHORS
                and getattr(ann, "severity", "") == "error"
            ):
                out.append(f"{ann.author}: {ann.assertion}")
    return out


def test_engine_steps_and_consolidation_produce_no_schema_or_scope_rejections(tmp_path) -> None:
    cfg = CognitiveSystemConfig(
        world_id="smoke_typed_nodes",
        enable_logging=False,
        memory_dir=tmp_path / "mem",
        seed=0,
    )
    system = build_cognitive_system(cfg)
    engine = system.engine

    bounds = {"vx": (-1.0, 1.0), "vy": (-1.0, 1.0)}
    act_move = ActionSchema(
        action_id="move", action_type="continuous", params_schema={"bounds": bounds}
    )
    act_sch = (ActuatorSchema(actuator_id="move", kind="continuous", bounds=bounds),)
    boxes = [(6.0, 9.3, 10.0, 15.8), (6.0, 0.2, 6.8, 6.7), (8.8, 0.2, 10.0, 6.7)]
    goal = (13.0, 8.0)
    x, y = 3.5, 8.0
    last_params: dict[str, Any] | None = None

    for step in range(30):
        obs = SymbolicObservation(
            facts={"agent_x": round(x, 4), "agent_y": round(y, 4), "speed": 0.5, "step": step},
            available_actions=(act_move,),
            actuators=act_sch,
            goals=(GoalSpec(goal_id="g", target_facts={"agent_x": goal[0], "agent_y": goal[1]}),),
            context_id="agent_smoke",
            metadata={
                "ego_unit_id": "agent_smoke",
                "agent_priority": 0,
                "step": step,
                "continuous_obstacles": {"boxes": boxes, "spheres": [], "clearance": 0.3},
                "perceptual_graph": {
                    "shape": (16, 16),
                    "ego": (7, 3),
                    "barriers": [],
                    "continuous": True,
                },
            },
        )
        engine.last_action_params = last_params
        act, meta = engine.step(obs)
        prm = dict(meta.get("params") or {}) if meta.get("params") else None
        last_params = prm
        if act == "move" and prm is not None and math.hypot(goal[0] - x, goal[1] - y) > 1.0:
            nx = x + 0.8 * max(-1.0, min(1.0, float(prm.get("vx", 0.0))))
            ny = y + 0.8 * max(-1.0, min(1.0, float(prm.get("vy", 0.0))))
            if (
                0.5 <= nx <= 15.5
                and 0.5 <= ny <= 15.5
                and not any(bx0 <= nx <= bx1 and by0 <= ny <= by1 for bx0, by0, bx1, by1 in boxes)
            ):
                x, y = nx, ny

    runtime = getattr(system, "runtime", None)
    if runtime is not None:
        asyncio.run(runtime.run_offline_consolidation())

    tiered = system.tiered_workspace
    managers = [
        getattr(ws, "transaction_manager", None)
        for ws in (tiered.persistent, tiered.brain, tiered.working_state)
    ]
    problems: list[str] = []
    for tm in managers:
        if tm is not None:
            problems.extend(_schema_scope_rejections(tm))
    assert problems == [], f"Schema/Scope rejections during smoke run: {problems[:10]}"

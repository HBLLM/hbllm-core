"""Perception lifting from cluttered multi-room TAMP states into `SymbolicObservation`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.percept import ActuatorSchema, TerminalSignal


class TampPerceptionLifter:
    """Lifts continuous geometry, symbolic task state, and grounded interaction operators."""

    def lift(
        self,
        env: Any,
        raw_obs: Mapping[str, Any],
        *,
        terminated: bool = False,
        truncated: bool = False,
        step_index: int = 0,
    ) -> SymbolicObservation:
        bounds = {
            "throttle": (float(env.action_space.low[0]), float(env.action_space.high[0])),
            "steer": (float(env.action_space.low[1]), float(env.action_space.high[1])),
        }
        drive_act = ActionSchema(
            action_id="move", action_type="continuous", params_schema={"bounds": bounds}
        )
        drive_schema = ActuatorSchema(actuator_id="move", kind="continuous", bounds=bounds)

        ops: list[dict[str, Any]] = []
        if raw_obs.get("switch_xy") is not None and not raw_obs.get("gate_open", True):
            sx, sy = raw_obs["switch_xy"]
            ops.append(
                {
                    "op_id": "open_gate",
                    "action_id": "toggle_gate",
                    "preconditions": {"gate_open": False},
                    "effects": {"gate_open": True},
                    "anchor_xy": [float(sx), float(sy)],
                    "anchor_radius": 1.35,
                }
            )
        for iid, (ix, iy) in raw_obs.get("remaining_items") or ():
            pick_pre: dict[str, Any] = {"holding": None}
            if raw_obs.get("switch_xy") is not None:
                pick_pre["gate_open"] = True
            ops.append(
                {
                    "op_id": f"pick_{iid}",
                    "action_id": "interact_pick",
                    "preconditions": pick_pre,
                    "effects": {"holding": iid},
                    "anchor_xy": [float(ix), float(iy)],
                    "anchor_radius": 1.35,
                }
            )
            ops.append(
                {
                    "op_id": f"place_{iid}",
                    "action_id": "interact_place",
                    "preconditions": {"holding": iid},
                    "effects": {"delivered": True},
                    "anchor_xy": [float(raw_obs["drop_xy"][0]), float(raw_obs["drop_xy"][1])],
                    "anchor_radius": 1.35,
                }
            )
        if raw_obs.get("holding") is not None:
            held = raw_obs["holding"]
            ops.append(
                {
                    "op_id": f"place_{held}",
                    "action_id": "interact_place",
                    "preconditions": {"holding": held},
                    "effects": {"delivered": True},
                    "anchor_xy": [float(raw_obs["drop_xy"][0]), float(raw_obs["drop_xy"][1])],
                    "anchor_radius": 1.35,
                }
            )

        terminal: TerminalSignal | None = None
        if raw_obs.get("delivered") or terminated:
            terminal = TerminalSignal.SUCCESS
        elif truncated:
            terminal = TerminalSignal.TIMEOUT

        facts = {
            "agent_x": round(float(raw_obs["x"]), 4),
            "agent_y": round(float(raw_obs["y"]), 4),
            "agent_theta": round(float(raw_obs["theta"]), 4),
            "agent_speed": round(float(raw_obs["speed"]), 4),
            "holding": raw_obs.get("holding"),
            "gate_open": bool(raw_obs.get("gate_open", True)),
            "delivered": bool(raw_obs.get("delivered", False)),
        }
        meta: dict[str, Any] = {
            "step": int(step_index),
            "continuous_obstacles": {
                "bounds_xy": [0.0, 0.0, 20.0, 20.0],
                "boxes": [list(b) for b in raw_obs.get("boxes", ())],
                "spheres": [list(s) for s in raw_obs.get("spheres", ())],
                "clearance": 0.35,
            },
            "symbolic_operators": ops,
        }
        if terminal is not None:
            meta["terminal"] = terminal

        avail: list[Any] = [drive_act, "interact_pick", "interact_place"]
        if raw_obs.get("switch_xy") is not None:
            avail.append("toggle_gate")

        return SymbolicObservation(
            facts=facts,
            available_actions=tuple(avail),
            goals=(GoalSpec(goal_id="tamp_deliver", target_facts={"delivered": True}),),
            context_id=f"tamp_tier_{env.tier}",
            metadata=meta,
            actuators=(drive_schema,),
        )


__all__ = ["TampPerceptionLifter"]

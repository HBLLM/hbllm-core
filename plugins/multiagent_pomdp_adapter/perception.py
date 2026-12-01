"""Perception lifting for PettingZoo MPE2 multi-agent worlds and Gymnasium stochastic POMDPs."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.percept import ActuatorSchema, TerminalSignal


class StochasticMDPPerceptionLifter:
    """Lifts discrete stochastic / partially observable Gymnasium MDPs into `SymbolicObservation`."""

    def __init__(self, env_id: str) -> None:
        self.env_id = str(env_id)

    def lift(
        self,
        env: Any,
        raw_obs: Any,
        *,
        terminated: bool = False,
        truncated: bool = False,
        reward: float = 0.0,
        step_index: int = 0,
    ) -> SymbolicObservation:
        if isinstance(raw_obs, tuple):
            facts = {f"obs_{i}": int(v) for i, v in enumerate(raw_obs)}
            goal_facts = {"obs_0": 20} if "blackjack" in self.env_id.lower() else {}
            g_dist = float(abs(20 - int(raw_obs[0]))) if raw_obs else 0.0
        else:
            idx = int(raw_obs)
            facts = {"discrete_state": idx}
            if "frozenlake" in self.env_id.lower():
                r, c = divmod(idx, 4)
                facts["row"] = r
                facts["col"] = c
                goal_facts = {"discrete_state": 15, "row": 3, "col": 3}
                g_dist = float((3 - r) + (3 - c))
            elif "cliff" in self.env_id.lower():
                r, c = divmod(idx, 12)
                facts["row"] = r
                facts["col"] = c
                goal_facts = {"discrete_state": 47}
                g_dist = float(abs(3 - r) + abs(11 - c))
            else:
                goal_facts = {"won": 1}
                g_dist = max(0.0, 1.0 - float(reward))

        n_act = int(getattr(env.action_space, "n", 4))
        avail = tuple(range(n_act))
        terminal: TerminalSignal | None = None
        if terminated:
            terminal = TerminalSignal.SUCCESS if reward > 0 else TerminalSignal.FAILURE
        elif truncated:
            terminal = TerminalSignal.TIMEOUT

        meta: dict[str, Any] = {"step": int(step_index), "stochastic": True}
        if terminal is not None:
            meta["terminal"] = terminal

        goals = (
            (GoalSpec(goal_id=f"mdp_{self.env_id}", target_facts=goal_facts),) if goal_facts else ()
        )
        return SymbolicObservation(
            facts=facts,
            available_actions=avail,
            goals=goals,
            goal_distance=round(g_dist, 4),
            context_id=self.env_id,
            metadata=meta,
        )


class MPE2PerceptionLifter:
    """Lifts multi-agent PettingZoo MPE2 continuous observations with interactive partner tracking."""

    def __init__(self, env_id: str, agent_name: str, *, world_scale: float = 4.0) -> None:
        self.env_id = str(env_id)
        self.agent_name = str(agent_name)
        self.scale = float(world_scale)
        self.grid_hw = (32, 32)
        self.origin = -4.0

    def _world_to_xy(self, wx: float, wy: float) -> tuple[float, float]:
        return (wx - self.origin) * self.scale, (wy - self.origin) * self.scale

    def _xy_to_rc(self, cx: float, cy: float) -> tuple[int, int]:
        h, w = self.grid_hw
        rr = max(0, min(h - 1, int(round((float(h) - 0.5) - cy))))
        cc = max(0, min(w - 1, int(round(cx - 0.5))))
        return rr, cc

    def lift(
        self,
        env: Any,
        raw_obs: Any,
        *,
        terminated: bool = False,
        truncated: bool = False,
        step_index: int = 0,
    ) -> SymbolicObservation:
        vec = np.asarray(raw_obs, dtype=float).ravel()
        # MPE2 agent obs starts with [vx, vy, px, py, ...]
        vx = float(vec[0]) if len(vec) >= 1 else 0.0
        vy = float(vec[1]) if len(vec) >= 2 else 0.0
        px = float(vec[2]) if len(vec) >= 3 else 0.0
        py = float(vec[3]) if len(vec) >= 4 else 0.0
        cx, cy = self._world_to_xy(px, py)
        er, ec = self._xy_to_rc(cx, cy)

        # Pull ground-truth landmark target and other agents from MPE2 world for clean lifting
        uw = env.unwrapped
        world = getattr(uw, "world", None)
        landmarks = list(getattr(world, "landmarks", ()) or ()) if world is not None else []
        agents = list(getattr(world, "agents", ()) or ()) if world is not None else []

        gx_w, gy_w = px, py
        if landmarks:
            # Pick nearest landmark to assign spatial target cleanly without domain collision
            best_lm = min(
                landmarks,
                key=lambda lm: math.hypot(
                    float(lm.state.p_pos[0]) - px, float(lm.state.p_pos[1]) - py
                ),
            )
            gx_w, gy_w = float(best_lm.state.p_pos[0]), float(best_lm.state.p_pos[1])
        gx_c, gy_c = self._world_to_xy(gx_w, gy_w)

        entities: list[dict[str, Any]] = []
        for idx, ag in enumerate(agents):
            if str(getattr(ag, "name", "")) == self.agent_name:
                continue
            ox, oy = float(ag.state.p_pos[0]), float(ag.state.p_pos[1])
            ox_c, oy_c = self._world_to_xy(ox, oy)
            orr, occ = self._xy_to_rc(ox_c, oy_c)
            is_adv = bool(getattr(ag, "adversary", False))
            entities.append(
                {
                    "id": f"agent_{idx}",
                    "feat": 7 if is_adv else 2,
                    "pos": (orr, occ),
                    "size": 2,
                    "radius": 1.2,
                    "reachable": True,
                }
            )

        aspace = env.action_space(self.agent_name)
        if hasattr(aspace, "low"):
            lows = np.asarray(aspace.low, dtype=float).ravel()
            highs = np.asarray(aspace.high, dtype=float).ravel()
            bounds = {f"u_{i}": (float(lows[i]), float(highs[i])) for i in range(int(lows.size))}
            act_schema = ActuatorSchema(actuator_id="mpe", kind="continuous", bounds=bounds)
            a_schema = ActionSchema(
                action_id="mpe", action_type="continuous", params_schema={"bounds": dict(bounds)}
            )
            avail: tuple[Any, ...] = (a_schema,)
            actuators: tuple[ActuatorSchema, ...] = (act_schema,)
        else:
            n_act = int(getattr(aspace, "n", 5))
            avail = tuple(range(n_act))
            actuators = ()

        terminal: TerminalSignal | None = None
        if terminated:
            terminal = TerminalSignal.FAILURE
        elif truncated:
            terminal = TerminalSignal.TIMEOUT

        facts: dict[str, Any] = {
            "agent_x": round(cx, 4),
            "agent_y": round(cy, 4),
            "agent_vx": round(vx * self.scale, 4),
            "agent_vy": round(vy * self.scale, 4),
            "ego_r": er,
            "ego_c": ec,
            "goal_x": round(gx_c, 4),
            "goal_y": round(gy_c, 4),
        }
        if not actuators:
            facts["state_sig_hint"] = f"{er}_{ec}"
        meta: dict[str, Any] = {
            "perceptual_graph": {
                "shape": self.grid_hw,
                "ego": (er, ec),
                "barriers": [],
                "entities": entities,
                "continuous": True,
            },
            "step": int(step_index),
            "fatal_features": [7, 2],
        }
        if terminal is not None:
            meta["terminal"] = terminal

        return SymbolicObservation(
            facts=facts,
            available_actions=avail,
            goals=(
                GoalSpec(
                    goal_id=f"mpe_{self.agent_name}",
                    target_facts={"agent_x": round(gx_c, 4), "agent_y": round(gy_c, 4)},
                ),
            ),
            goal_distance=round(math.hypot(gx_c - cx, gy_c - cy), 4),
            context_id=f"{self.env_id}_{self.agent_name}",
            metadata=meta,
            actuators=actuators,
        )


__all__ = ["MPE2PerceptionLifter", "StochasticMDPPerceptionLifter"]

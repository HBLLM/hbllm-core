"""Domain-agnostic perception lifting for MuJoCo & Gymnasium continuous-control tasks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.percept import ActuatorSchema, TerminalSignal


def _objective_for_env(env_id: str, obs_dim: int) -> dict[str, Any]:
    """Build domain-blind vector target / utility weights matching the simulator's task."""
    eid = env_id.lower()
    if "reacher" in eid and obs_dim >= 10:
        return {
            "target_indices": [8, 9, 6, 7],
            "target_vec": [0.0, 0.0, 0.0, 0.0],
            "state_weights": [12.0, 12.0, 0.05, 0.05],
        }
    if "inverteddoublependulum" in eid and obs_dim >= 9:
        return {
            "target_indices": [1, 2, 3, 4, 0],
            "target_vec": [0.0, 0.0, 1.0, 1.0, 0.0],
            "state_weights": [15.0, 15.0, 10.0, 10.0, 0.5],
        }
    if "invertedpendulum" in eid and obs_dim >= 4:
        return {
            "target_indices": [1, 3, 0, 2],
            "target_vec": [0.0, 0.0, 0.0, 0.0],
            "state_weights": [25.0, 2.0, 0.5, 0.1],
        }
    if "pendulum" in eid and obs_dim >= 3:
        return {
            "target_indices": [0, 1, 2],
            "target_vec": [1.0, 0.0, 0.0],
            "state_weights": [8.0, 4.0, 0.25],
        }
    if "halfcheetah" in eid and obs_dim >= 9:
        lw = [0.0] * obs_dim
        lw[8] = 4.0
        return {
            "target_indices": [1],
            "target_vec": [0.0],
            "state_weights": [1.5],
            "linear_reward_weights": lw,
        }
    if "swimmer" in eid and obs_dim >= 4:
        lw = [0.0] * obs_dim
        lw[3] = 4.0
        return {"linear_reward_weights": lw}
    if "hopper" in eid and obs_dim >= 6:
        lw = [0.0] * obs_dim
        lw[5] = 4.0
        return {
            "target_indices": [0, 1],
            "target_vec": [1.25, 0.0],
            "state_weights": [6.0, 3.0],
            "linear_reward_weights": lw,
        }
    if "mountaincarcontinuous" in eid and obs_dim >= 2:
        lw = [0.0] * obs_dim
        lw[0] = 2.0
        return {
            "target_indices": [0],
            "target_vec": [0.5],
            "state_weights": [5.0],
            "linear_reward_weights": lw,
        }
    return {
        "target_indices": list(range(obs_dim)),
        "target_vec": [0.0] * obs_dim,
        "state_weights": [1.0] * obs_dim,
    }


class MujocoPerceptionLifter:
    """Lifts Gymnasium MuJoCo / Box continuous state vectors into `SymbolicObservation`."""

    def __init__(self, env_id: str) -> None:
        self.env_id = str(env_id)

    def lift(
        self,
        env: Any,
        raw_obs: Any,
        *,
        info: Mapping[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
        step_index: int = 0,
    ) -> SymbolicObservation:
        """Convert vector observation and Box action bounds into `SymbolicObservation`."""
        vec = np.asarray(raw_obs, dtype=float).ravel()
        state_list = [round(float(v), 5) for v in vec]
        n_dim = len(state_list)

        lows = np.asarray(env.action_space.low, dtype=float).ravel()
        highs = np.asarray(env.action_space.high, dtype=float).ravel()
        bounds = {f"u_{i}": (float(lows[i]), float(highs[i])) for i in range(int(lows.size))}

        act_schema = ActuatorSchema(actuator_id="act", kind="continuous", bounds=bounds)
        action_schema = ActionSchema(
            action_id="act",
            action_type="continuous",
            params_schema={"bounds": dict(bounds)},
        )

        obj_spec = _objective_for_env(self.env_id, n_dim)
        goal_dist = 0.0
        if "target_indices" in obj_spec and "target_vec" in obj_spec:
            t_idx = obj_spec["target_indices"]
            t_vec = obj_spec["target_vec"]
            t_w = obj_spec.get("state_weights", [1.0] * len(t_idx))
            goal_dist = float(
                np.sqrt(
                    sum(
                        float(t_w[k]) * ((float(vec[idx]) - float(t_vec[k])) ** 2)
                        for k, idx in enumerate(t_idx)
                        if idx < n_dim
                    )
                )
            )

        terminal: TerminalSignal | None = None
        if terminated:
            terminal = TerminalSignal.FAILURE
        elif truncated:
            terminal = TerminalSignal.TIMEOUT

        facts: dict[str, Any] = {"state_vec": state_list}
        meta: dict[str, Any] = {
            "step": int(step_index),
            **obj_spec,
        }
        if "inverted" in self.env_id.lower() and "pendulum" in self.env_id.lower():
            meta["control_mode"] = "stabilize"
        if terminal is not None:
            meta["terminal"] = terminal
        if info:
            meta["env_info_keys"] = sorted(str(k) for k in info.keys())

        return SymbolicObservation(
            facts=facts,
            available_actions=(action_schema,),
            goals=(
                GoalSpec(
                    goal_id=f"ctrl_{self.env_id}",
                    target_facts=dict(obj_spec),
                ),
            ),
            goal_distance=round(goal_dist, 5),
            context_id=self.env_id,
            metadata=meta,
            actuators=(act_schema,),
        )


__all__ = ["MujocoPerceptionLifter"]

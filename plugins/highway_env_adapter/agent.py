"""HBLLM Autonomous Epistemic Driving Agent for `highway-env`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.highway_env_adapter.perception import HighwayPerceptionLifter


class HighwayHBLLMAgent:
    """Connects HBLLM Core (`build_cognitive_system`) to any `highway-env` Gymnasium task."""

    def __init__(self, *, seed: int = 0, lookahead_m: float = 18.0) -> None:
        self.system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="highway_env",
                seed=seed,
                exploration_budget=100,
                enable_logging=False,
                memory_dir=None,
            )
        )
        self.engine = self.system.engine
        self.lifter = HighwayPerceptionLifter(lookahead_m=lookahead_m)
        self._last_action_id: Any | None = None
        self._last_params: dict[str, Any] | None = None
        self._step_idx: int = 0

    def reset(self, env: Any, *, retain_knowledge: bool = True) -> None:
        """Reset episode state for a fresh drive while optionally keeping learned kinematics."""
        self.engine.reset_episode(retain_knowledge=retain_knowledge)
        self.lifter.reset(env)
        self._last_action_id = None
        self._last_params = None
        self._step_idx = 0

    @staticmethod
    def _decode_env_action(
        env: Any,
        action_id: Any,
        params: Mapping[str, Any] | None,
    ) -> int | np.ndarray:
        """Convert core `(action_id, params)` back into discrete int or continuous numpy vector."""
        aspace = env.action_space
        if hasattr(aspace, "n"):
            try:
                return int(action_id)
            except (TypeError, ValueError):
                return 1  # IDLE fallback when planner hasn't grounded an action id

        lows = np.asarray(aspace.low, dtype=np.float32).ravel()
        highs = np.asarray(aspace.high, dtype=np.float32).ravel()
        dim = int(lows.size)

        uw = env.unwrapped
        atype = getattr(uw, "action_type", None)
        names: list[str] = []
        if atype is not None:
            if getattr(atype, "longitudinal", False):
                names.append("acceleration")
            if getattr(atype, "lateral", False):
                names.append("steering")
        if len(names) != dim:
            names = (
                ["steering"]
                if dim == 1
                else (["acceleration", "steering"] if dim == 2 else [f"u{i}" for i in range(dim)])
            )

        vec = np.zeros(dim, dtype=np.float32)
        if params:
            for i, nm in enumerate(names):
                if nm in params:
                    vec[i] = float(params[nm])
        return np.clip(vec, lows, highs)

    def act(
        self,
        env: Any,
        raw_obs: Any,
        *,
        info: Mapping[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[int | np.ndarray, dict[str, Any]]:
        """Lift current frame, assimilate previous feedback, and emit next simulator control."""
        sym_obs = self.lifter.lift(
            env,
            raw_obs,
            info=info,
            terminated=terminated,
            truncated=truncated,
            step_index=self._step_idx,
        )
        if self._last_action_id is not None:
            self.engine.last_action_params = self._last_params
        action_id, meta = self.engine.step(sym_obs)
        params = dict(meta.get("params") or {}) if meta.get("params") else None

        self._last_action_id = action_id
        self._last_params = params
        self._step_idx += 1

        env_act = self._decode_env_action(env, action_id, params)
        return env_act, {
            **meta,
            "world_dist": sym_obs.metadata.get("world_dist"),
        }


__all__ = ["HighwayHBLLMAgent"]

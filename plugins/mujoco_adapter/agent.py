"""HBLLM Autonomous Epistemic Control Agent for MuJoCo & High-DoF Simulators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.mujoco_adapter.perception import MujocoPerceptionLifter


class MujocoHBLLMAgent:
    """Connects HBLLM Core (`build_cognitive_system`) to continuous MuJoCo/Gymnasium tasks."""

    def __init__(self, env_id: str, *, seed: int = 0) -> None:
        self.env_id = str(env_id)
        self.system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id=f"mujoco_{self.env_id}",
                seed=seed,
                exploration_budget=100,
                enable_logging=False,
                memory_dir=None,
            )
        )
        self.engine = self.system.engine
        self.lifter = MujocoPerceptionLifter(self.env_id)
        self._last_action_id: Any | None = None
        self._last_params: dict[str, Any] | None = None
        self._step_idx: int = 0

    def reset(self, *, retain_knowledge: bool = True) -> None:
        """Reset episode state while optionally keeping learned affine dynamics."""
        self.engine.reset_episode(retain_knowledge=retain_knowledge)
        self._last_action_id = None
        self._last_params = None
        self._step_idx = 0

    @staticmethod
    def _decode_action(env: Any, params: Mapping[str, Any] | None) -> np.ndarray:
        lows = np.asarray(env.action_space.low, dtype=np.float32).ravel()
        highs = np.asarray(env.action_space.high, dtype=np.float32).ravel()
        dim = int(lows.size)
        vec = np.zeros(dim, dtype=np.float32)
        if params:
            for i in range(dim):
                key = f"u_{i}"
                if key in params:
                    vec[i] = float(params[key])
        return np.clip(vec, lows, highs)

    def act(
        self,
        env: Any,
        raw_obs: Any,
        *,
        info: Mapping[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Lift state vector and return clipped actuator vector + metadata."""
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
        return self._decode_action(env, params), meta


__all__ = ["MujocoHBLLMAgent"]

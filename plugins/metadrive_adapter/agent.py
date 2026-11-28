"""HBLLM Autonomous Epistemic Driving Agent for MetaDrive 3D Simulator."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.metadrive_adapter.perception import MetaDrivePerceptionLifter


class MetaDriveHBLLMAgent:
    """Connects HBLLM Core (`build_cognitive_system`) directly to `MetaDriveEnv`."""

    def __init__(self, *, seed: int = 0, lookahead_m: float = 18.0) -> None:
        self.system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="metadrive",
                seed=seed,
                exploration_budget=100,
                enable_logging=False,
                memory_dir=None,
            )
        )
        self.engine = self.system.engine
        self.lifter = MetaDrivePerceptionLifter(lookahead_m=lookahead_m)
        self._last_action_id: Any | None = None
        self._last_params: dict[str, Any] | None = None
        self._step_idx: int = 0

    def reset(self, env: Any, *, retain_knowledge: bool = True) -> None:
        """Reset episode state while optionally retaining learned continuous Jacobian."""
        self.engine.reset_episode(retain_knowledge=retain_knowledge)
        self.lifter.reset(env)
        self._last_action_id = None
        self._last_params = None
        self._step_idx = 0

    @staticmethod
    def _decode_action(env: Any, params: Mapping[str, Any] | None) -> np.ndarray:
        """Map `(steering, throttle_brake)` dictionary into clipped `[steering, throttle_brake]`."""
        lows = np.asarray(env.action_space.low, dtype=np.float32).ravel()
        highs = np.asarray(env.action_space.high, dtype=np.float32).ravel()
        steer = float(params.get("steering", 0.0)) if params else 0.0
        throttle = float(params.get("throttle_brake", 0.0)) if params else 0.0
        return np.clip(np.array([steer, throttle], dtype=np.float32), lows, highs)

    def act(
        self,
        env: Any,
        *,
        info: Mapping[str, Any] | None = None,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Lift current MetaDrive state and emit continuous `[steering, throttle_brake]`."""
        sym_obs = self.lifter.lift(
            env,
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

        return self._decode_action(env, params), {
            **meta,
            "world_dist": sym_obs.metadata.get("world_dist"),
        }


__all__ = ["MetaDriveHBLLMAgent"]

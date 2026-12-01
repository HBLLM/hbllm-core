"""HBLLM Multi-Agent & Stochastic POMDP Cognitive Agent via `build_cognitive_system`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


class MultiAgentPOMDPHBLLMAgent:
    """Wraps HBLLM Core (`build_cognitive_system`) for stochastic MDPs or multi-agent PettingZoo."""

    def __init__(self, world_id: str, lifter: Any, *, seed: int = 0) -> None:
        self.system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id=str(world_id),
                seed=seed,
                exploration_budget=100,
                enable_logging=False,
                memory_dir=None,
            )
        )
        self.engine = self.system.engine
        self.lifter = lifter
        self._last_action_id: Any | None = None
        self._last_params: dict[str, Any] | None = None
        self._step_idx: int = 0

    def reset(self, *, retain_knowledge: bool = True) -> None:
        self.engine.reset_episode(retain_knowledge=retain_knowledge)
        self._last_action_id = None
        self._last_params = None
        self._step_idx = 0

    @staticmethod
    def _decode(aspace: Any, action_id: Any, params: Mapping[str, Any] | None) -> int | np.ndarray:
        if hasattr(aspace, "low"):
            lows = np.asarray(aspace.low, dtype=np.float32).ravel()
            highs = np.asarray(aspace.high, dtype=np.float32).ravel()
            vec = np.array(
                [float((params or {}).get(f"u_{i}", 0.0)) for i in range(int(lows.size))],
                dtype=np.float32,
            )
            return np.clip(vec, lows, highs)
        try:
            return int(action_id)
        except (TypeError, ValueError):
            return 0

    def act(
        self,
        env: Any,
        raw_obs: Any,
        aspace: Any,
        *,
        reward: float = 0.0,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[int | np.ndarray, dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "terminated": terminated,
            "truncated": truncated,
            "step_index": self._step_idx,
        }
        if hasattr(self.lifter, "agent_name"):
            sym_obs = self.lifter.lift(env, raw_obs, **kwargs)
        else:
            sym_obs = self.lifter.lift(env, raw_obs, reward=reward, **kwargs)

        if self._last_action_id is not None:
            self.engine.last_action_params = self._last_params
        action_id, meta = self.engine.step(sym_obs)
        params = dict(meta.get("params") or {}) if meta.get("params") else None
        self._last_action_id = action_id
        self._last_params = params
        self._step_idx += 1
        return self._decode(aspace, action_id, params), meta


__all__ = ["MultiAgentPOMDPHBLLMAgent"]

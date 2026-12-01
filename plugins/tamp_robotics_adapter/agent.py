"""HBLLM Bilevel TAMP Agent via `build_cognitive_system`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.tamp_robotics_adapter.perception import TampPerceptionLifter


class TampRoboticsHBLLMAgent:
    """Connects HBLLM Core (`build_cognitive_system`) to cluttered multi-room TAMP worlds."""

    def __init__(self, *, seed: int = 0) -> None:
        self.system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="tamp_robotics",
                seed=seed,
                exploration_budget=100,
                enable_logging=False,
                memory_dir=None,
            )
        )
        self.engine = self.system.engine
        self.lifter = TampPerceptionLifter()
        self._last_action_id: Any | None = None
        self._last_params: dict[str, Any] | None = None
        self._step_idx: int = 0

    def reset(self, *, retain_knowledge: bool = True) -> None:
        self.engine.reset_episode(retain_knowledge=retain_knowledge)
        self._last_action_id = None
        self._last_params = None
        self._step_idx = 0

    def act(
        self,
        env: Any,
        raw_obs: Mapping[str, Any],
        *,
        terminated: bool = False,
        truncated: bool = False,
    ) -> tuple[str | int, dict[str, Any] | None, dict[str, Any]]:
        sym_obs = self.lifter.lift(
            env, raw_obs, terminated=terminated, truncated=truncated, step_index=self._step_idx
        )
        if self._last_action_id is not None:
            self.engine.last_action_params = self._last_params
        action_id, meta = self.engine.step(sym_obs)
        params = dict(meta.get("params") or {}) if meta.get("params") else None
        self._last_action_id = action_id
        self._last_params = params
        self._step_idx += 1
        return action_id, params, meta


__all__ = ["TampRoboticsHBLLMAgent"]

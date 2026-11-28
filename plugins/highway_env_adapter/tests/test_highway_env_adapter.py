"""Unit and integration smoke tests for `plugins.highway_env_adapter`."""

from __future__ import annotations

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np

from plugins.highway_env_adapter.agent import HighwayHBLLMAgent
from plugins.highway_env_adapter.perception import HighwayPerceptionLifter


def test_lifter_emits_continuous_pose_and_actuator_for_parking() -> None:
    env = gym.make("parking-v0")
    obs, _ = env.reset(seed=0)
    lifter = HighwayPerceptionLifter()
    lifter.reset(env)
    sym = lifter.lift(env, obs)
    env.close()

    assert "agent_x" in sym.facts and "agent_y" in sym.facts
    assert "agent_theta" in sym.facts and "agent_speed" in sym.facts
    assert "goal_x" in sym.facts and "goal_y" in sym.facts
    assert len(sym.actuators) == 1
    assert sym.actuators[0].kind == "continuous"
    assert set(sym.actuators[0].bounds.keys()) == {"acceleration", "steering"}


def test_closed_loop_agent_steps_parking_and_highway_cleanly() -> None:
    for eid in ("parking-v0", "highway-fast-v0"):
        env = gym.make(eid)
        obs, info = env.reset(seed=1)
        agent = HighwayHBLLMAgent(seed=1)
        agent.reset(env, retain_knowledge=False)

        for _ in range(10):
            act, meta = agent.act(env, obs, info=info)
            assert "branch" in meta
            if hasattr(env.action_space, "n"):
                assert isinstance(act, int)
            else:
                assert isinstance(act, np.ndarray)
            obs, _r, term, trunc, info = env.step(act)
            if term or trunc:
                break
        env.close()

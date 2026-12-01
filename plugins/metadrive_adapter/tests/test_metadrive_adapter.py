"""Unit and integration smoke tests for `plugins.metadrive_adapter`."""

from __future__ import annotations

import numpy as np
from metadrive import MetaDriveEnv

from plugins.metadrive_adapter.agent import MetaDriveHBLLMAgent
from plugins.metadrive_adapter.perception import MetaDrivePerceptionLifter


def test_lifter_emits_continuous_pose_and_actuator_for_metadrive() -> None:
    env = MetaDriveEnv(dict(use_render=False, num_scenarios=1, start_seed=0, map="S"))
    try:
        _obs, info = env.reset(seed=0)
        lifter = MetaDrivePerceptionLifter()
        lifter.reset(env)
        sym = lifter.lift(env, info=info)
    finally:
        env.close()

    assert "agent_x" in sym.facts and "agent_y" in sym.facts
    assert "agent_theta" in sym.facts and "agent_speed" in sym.facts
    assert "goal_x" in sym.facts and "goal_y" in sym.facts
    assert len(sym.actuators) == 1
    assert set(sym.actuators[0].bounds.keys()) == {"steering", "throttle_brake"}


def test_closed_loop_agent_steps_metadrive_cleanly() -> None:
    env = MetaDriveEnv(
        dict(use_render=False, num_scenarios=1, start_seed=0, map="S", traffic_density=0.0)
    )
    try:
        _obs, info = env.reset(seed=0)
        agent = MetaDriveHBLLMAgent(seed=0)
        agent.reset(env, retain_knowledge=False)
        for _ in range(10):
            act, meta = agent.act(env, info=info)
            assert isinstance(act, np.ndarray) and act.shape == (2,)
            assert meta.get("branch") == "continuous_mpc_control"
            _obs, _r, term, trunc, info = env.step(act)
            if term or trunc:
                break
    finally:
        env.close()

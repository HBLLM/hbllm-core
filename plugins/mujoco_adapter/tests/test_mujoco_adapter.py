"""Smoke tests verifying HBLLM Core closed-loop control on MuJoCo / Gymnasium robotics."""

from __future__ import annotations

from plugins.mujoco_adapter.benchmark import evaluate_mujoco_env


def test_mujoco_reacher_and_halfcheetah_closed_loop() -> None:
    """Verify GeneralMPCPlanner routes and runs on 2-DoF Reacher and 6-DoF HalfCheetah."""
    r_summary = evaluate_mujoco_env("Reacher-v5", episodes=1, max_steps=30, base_seed=0)
    assert r_summary["details"][0]["steps"] == 30
    assert "general_mppi_cem_control" in r_summary["details"][0]["branches"]

    c_summary = evaluate_mujoco_env("HalfCheetah-v5", episodes=1, max_steps=30, base_seed=0)
    assert c_summary["details"][0]["steps"] == 30
    assert "general_mppi_cem_control" in c_summary["details"][0]["branches"]

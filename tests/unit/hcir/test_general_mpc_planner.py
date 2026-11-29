"""Tests for domain-blind GeneralMPCPlanner (Class-1 R^n CEM/MPPI over learned affine dynamics)."""

from __future__ import annotations

import numpy as np

from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import ActuatorSchema


def test_general_mppi_solves_high_dof_linear_system() -> None:
    """Engine learns 6-state / 4-actuator affine dynamics online and stabilizes target without heuristics."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=4)
    # 6D state, 4D actuator: A slightly coupled damped integrator, B full rank
    rng = np.random.default_rng(11)
    A = np.eye(6, dtype=float) * 0.92 + rng.normal(0.0, 0.02, size=(6, 6))
    B = np.array(
        [
            [0.35, 0.05, 0.0, -0.05],
            [0.0, 0.35, 0.05, 0.0],
            [0.0, 0.0, 0.35, 0.05],
            [-0.05, 0.0, 0.0, 0.35],
            [0.2, 0.2, 0.0, 0.0],
            [0.0, 0.0, 0.2, 0.2],
        ],
        dtype=float,
    )
    x = np.array([2.0, -1.8, 1.5, -1.2, 1.0, -1.0], dtype=float)
    target = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    bounds = {f"u_{i}": (-1.0, 1.0) for i in range(4)}
    schema = ActuatorSchema(actuator_id="ctrl_nd", kind="continuous", bounds=bounds)
    act_schema = ActionSchema(
        action_id="ctrl_nd",
        action_type="continuous",
        params_schema={"bounds": dict(bounds)},
    )

    last_action = None
    last_params = None
    branches: set[str] = set()
    initial_err = float(np.linalg.norm(x - target))

    for _step in range(35):
        obs = SymbolicObservation(
            facts={"state_vec": [round(float(v), 5) for v in x]},
            available_actions=(act_schema,),
            goals=(
                GoalSpec(
                    goal_id="stabilize_nd",
                    target_facts={
                        "target_vec": target.tolist(),
                        "state_weights": [1.0] * 6,
                    },
                ),
            ),
            goal_distance=float(np.linalg.norm(x - target)),
            actuators=(schema,),
        )
        if last_action is not None:
            engine.last_action_params = last_params
        act, meta = engine.step(obs)
        branches.add(str(meta.get("branch")))
        prm = dict(meta.get("params") or {})
        last_action = act
        last_params = prm
        u = np.array([float(prm.get(f"u_{i}", 0.0)) for i in range(4)], dtype=float)
        x = A @ x + B @ u

    final_err = float(np.linalg.norm(x - target))
    assert "general_mppi_cem_control" in branches
    assert final_err < 0.25 * initial_err, (
        f"6D/4-DoF system did not converge: {initial_err:.2f} -> {final_err:.2f}"
    )

"""Tests for domain-blind TemporalResourceScheduler (Class-5 STN + MILP + LP)."""

from __future__ import annotations

from hbllm.hcir.planning.resource_scheduler import (
    SimpleTemporalNetwork,
    TemporalResourceScheduler,
)
from hbllm.hcir.planning.universal import SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine


def test_stn_detects_infeasible_windows_and_solves_slack() -> None:
    """STN propagates earliest/latest bounds and flags tight precedence conflicts."""
    stn = SimpleTemporalNetwork()
    stn.add_window("t1", 0.0, 10.0)
    stn.add_window("t2", 0.0, 8.0)
    stn.add_precedence("t1", "t2", min_lag=4.0)
    win = stn.solve_windows()
    assert win is not None
    assert win["t1"][1] <= 4.0 + 1e-6
    assert win["t2"][0] >= 4.0 - 1e-6

    # Contradictory minimum lag exceeding deadline
    stn_bad = SimpleTemporalNetwork()
    stn_bad.add_window("t1", 5.0, 10.0)
    stn_bad.add_window("t2", 0.0, 7.0)
    stn_bad.add_precedence("t1", "t2", min_lag=4.0)
    assert stn_bad.solve_windows() is None


def test_milp_scheduler_and_lp_flow_through_engine() -> None:
    """Core emits optimal capacity/deadline MILP assignments and LP conserved flows."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=0)
    sched_obs = SymbolicObservation(
        facts={"step": 0},
        available_actions=("dispatch_schedule",),
        metadata={
            "scheduling_problem": {
                "time_now": 0.0,
                "travel_speed": 1.0,
                "units": [
                    {
                        "unit_id": "u_heavy",
                        "capacity": 10.0,
                        "available_at": 0.0,
                        "pos": [0.0, 0.0],
                    },
                    {"unit_id": "u_light", "capacity": 3.0, "available_at": 0.0, "pos": [1.0, 0.0]},
                ],
                "tasks": [
                    {
                        "task_id": "task_heavy",
                        "demand": 8.0,
                        "duration": 2.0,
                        "earliest": 0.0,
                        "deadline": 6.0,
                        "utility": 5.0,
                        "pos": [1.0, 0.0],
                    },
                    {
                        "task_id": "task_light",
                        "demand": 2.0,
                        "duration": 1.0,
                        "earliest": 0.0,
                        "deadline": 4.0,
                        "utility": 4.0,
                        "pos": [2.0, 0.0],
                    },
                ],
            }
        },
    )
    act, meta = engine.step(sched_obs)
    assert act == "dispatch_schedule"
    assert meta.get("branch") == "temporal_milp_scheduler"
    assignments = (meta.get("params") or {}).get("assignments", {})
    assert assignments == {"u_heavy": "task_heavy", "u_light": "task_light"}

    # Flow LP: node balance f0 + f1 = 10, bounds [0, 7] and [0, 8], costs [1.0, 3.0] -> optimal f0=7, f1=3
    flow_sol = TemporalResourceScheduler().solve_continuous_flow(
        {
            "costs": [1.0, 3.0],
            "A_eq": [[1.0, 1.0]],
            "b_eq": [10.0],
            "bounds": [(0.0, 7.0), (0.0, 8.0)],
        }
    )
    assert flow_sol is not None
    assert abs(flow_sol["flow"][0] - 7.0) < 1e-4
    assert abs(flow_sol["flow"][1] - 3.0) < 1e-4

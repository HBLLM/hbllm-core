"""End-to-end tests for the Temporal Resource Scheduler & Flow Dispatch adapter."""

from __future__ import annotations

from plugins.resource_scheduler_adapter.benchmark import evaluate_scheduler_mode


def test_fleet_stn_milp_completes_all_orders_within_deadlines() -> None:
    """Fleet STN + MILP completes all precedence-constrained orders without missed deadlines."""
    summary = evaluate_scheduler_mode(mode="fleet_stn", episodes=2, max_steps=35, seed=0)
    assert summary["success_rate"] == 1.0
    assert "temporal_milp_scheduler" in summary["branches"]
    for detail in summary["details"]:
        assert detail["extra"]["missed_deadlines"] == 0
        assert detail["extra"]["completed"] == detail["extra"]["total_tasks"]


def test_energy_flow_lp_maintains_exact_node_balance() -> None:
    """Microgrid LP flow planner preserves zero balance residual across changing load/solar."""
    summary = evaluate_scheduler_mode(mode="energy_flow", episodes=2, max_steps=24, seed=1)
    assert summary["success_rate"] == 1.0
    assert "temporal_milp_scheduler" in summary["branches"]
    for detail in summary["details"]:
        assert detail["extra"]["max_residual"] < 1e-3

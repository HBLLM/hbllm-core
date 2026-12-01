"""Smoke tests verifying SE(3) iLQR control on 6-DoF quadrotor flight."""

from __future__ import annotations

from plugins.flight_3d_adapter.benchmark import evaluate_flight_3d


def test_quadrotor_hover_and_waypoints_closed_loop() -> None:
    """Verify SE(3) iLQR routes and avoids crashes on 6-DoF quadrotor hover & flight."""
    hover = evaluate_flight_3d("hover", episodes=1, max_steps=100, base_seed=0)
    assert hover["crash_rate"] == 0.0
    assert hover["mean_dist"] < 1.2
    assert "ilqr_feedback_stabilization" in hover["details"][0]["branches"]

    wp = evaluate_flight_3d("waypoints", episodes=1, max_steps=140, base_seed=0)
    assert wp["crash_rate"] == 0.0
    assert "ilqr_feedback_stabilization" in wp["details"][0]["branches"]

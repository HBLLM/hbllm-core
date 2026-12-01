"""Smoke tests verifying Class-4 Bilevel TAMP across multi-room tiers."""

from __future__ import annotations

from plugins.tamp_robotics_adapter.benchmark import evaluate_tamp_tier


def test_cluttered_multiroom_tamp_tiers() -> None:
    """Verify Bilevel TAMP completes multi-room pick-place and locked-gate tasks."""
    t1 = evaluate_tamp_tier(tier=1, episodes=1, max_steps=160, seed=0)
    assert t1["success_rate"] == 1.0
    assert "tamp_bilevel_rrt_mpc" in t1["details"][0]["branches"]
    assert "tamp_symbolic_action" in t1["details"][0]["branches"]

    t2 = evaluate_tamp_tier(tier=2, episodes=1, max_steps=180, seed=0)
    assert t2["success_rate"] == 1.0

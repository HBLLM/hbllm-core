"""Smoke tests for Class-3 stochastic MDPs and multi-agent PettingZoo MPE2."""

from __future__ import annotations

from plugins.multiagent_pomdp_adapter.benchmark import evaluate_mpe2, evaluate_stochastic_mdp


def test_frozenlake_and_mpe2_closed_loop() -> None:
    """Verify stochastic FrozenLake POMDP routes to belief_mcts_pomcp and MPE2 runs cleanly."""
    lake = evaluate_stochastic_mdp("FrozenLake-v1", episodes=12, max_steps=30, seed=0)
    assert "belief_mcts_pomcp" in lake["branches"]

    mpe = evaluate_mpe2("simple_spread_v4", episodes=1, max_steps=15, seed=0)
    assert (
        "general_mppi_cem_control" in mpe["branches"] or "continuous_mpc_control" in mpe["branches"]
    )

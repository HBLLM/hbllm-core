"""Tests for domain-blind BeliefTreePlanner (Class-3 POMCP/MCTS + Bayesian Theory-of-Mind)."""

from __future__ import annotations

import random

from hbllm.hcir.planning.belief_tree import InteractiveAgentPredictor
from hbllm.hcir.planning.universal import GoalSpec, SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import TerminalSignal


def test_belief_mcts_solves_stochastic_mdp_with_slippery_action() -> None:
    """Core uses POMCP/MCTS over stochastic outcome posteriors when deterministic rules contradict."""
    engine = AutonomousEpistemicEngine(enable_logging=False, seed=3)
    rng = random.Random(99)
    # 4-state stochastic MDP: state 0 -> 1 -> 2 -> 3 (win).
    # Action "act_a" reliably advances +1 (85%); "act_b" resets to 0 or hazards (35% fail).
    for _ep in range(18):
        engine.reset_episode(retain_knowledge=True)
        pos = 0
        for _step in range(10):
            obs = SymbolicObservation(
                facts={"cell_pos": pos},
                available_actions=("act_a", "act_b"),
                goals=(GoalSpec(goal_id="reach", target_facts={"cell_pos": 3}),),
                goal_distance=float(3 - pos),
                metadata={"stochastic": True},
            )
            act, _meta = engine.step(obs)
            is_win = False
            is_fail = False
            if act == "act_a":
                if rng.random() < 0.85:
                    pos += 1
                is_win = pos >= 3
            else:
                if rng.random() < 0.35:
                    is_fail = True
                else:
                    pos = max(0, pos - 1)
            if is_win or is_fail:
                term_obs = SymbolicObservation(
                    facts={"cell_pos": pos},
                    available_actions=("act_a", "act_b"),
                    goals=(GoalSpec(goal_id="reach", target_facts={"cell_pos": 3}),),
                    goal_distance=0.0 if is_win else 3.0,
                    metadata={
                        "stochastic": True,
                        "terminal": TerminalSignal.SUCCESS if is_win else TerminalSignal.FAILURE,
                    },
                )
                engine.step(term_obs)
                break

    # Final evaluation episode should select reliable act_a via stochastic belief tree
    engine.reset_episode(retain_knowledge=True)
    obs0 = SymbolicObservation(
        facts={"cell_pos": 0},
        available_actions=("act_a", "act_b"),
        goals=(GoalSpec(goal_id="reach", target_facts={"cell_pos": 3}),),
        goal_distance=3.0,
        metadata={"stochastic": True},
    )
    act, meta = engine.step(obs0)
    assert engine.planner._belief_tree.model.is_stochastic
    assert act == "act_a", (
        f"Expected reliable stochastic action act_a, got {act} via {meta.get('branch')}"
    )


def test_interactive_theory_of_mind_predictor() -> None:
    """InteractiveAgentPredictor distinguishes approaching vs yielding external agents."""
    pred = InteractiveAgentPredictor()
    # Agent 1 accelerating toward ego at (10, 0)
    pred.observe(1, (2.0, 0.0), (1.0, 0.0), ego_pos=(10.0, 0.0))
    pred.observe(1, (3.2, 0.0), (1.4, 0.0), ego_pos=(10.0, 0.0))
    e_conv = pred.observe(1, (4.8, 0.0), (1.8, 0.0), ego_pos=(10.0, 0.0))

    # Agent 2 decelerating / veering away from ego at (10, 0)
    pred.observe(2, (2.0, 1.0), (1.0, 0.0), ego_pos=(10.0, 0.0))
    pred.observe(2, (2.7, 1.5), (0.5, 0.5), ego_pos=(10.0, 0.0))
    e_yield = pred.observe(2, (3.0, 2.2), (0.1, 0.8), ego_pos=(10.0, 0.0))

    assert e_conv.converging_prob > e_yield.converging_prob
    t_conv = pred.project_threat(1, 4.8, 0.0, 1.8, 0.0, 1.0)
    t_yield = pred.project_threat(2, 3.0, 2.2, 0.1, 0.8, 1.0)
    assert t_conv[4] > t_yield[4]

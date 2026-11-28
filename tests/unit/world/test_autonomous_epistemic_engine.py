"""Domain-Blind Engine & World Kernel Unit Tests."""

from __future__ import annotations

from hbllm.hcir.planning.universal import GoalSpec, SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.causal import HCIRSymbolicWorldTheory, TransitionOutcome
from hbllm.hcir.world.percept import EmbodiedObservation, EpisodeBoundary, EpisodeBoundaryKind
from hbllm.hcir.world.surprise_engine import SurpriseEngine


def test_engine_symbolic_loop_and_boundary_retention() -> None:
    """Engine plans, assimilates outcomes, and retains learned knowledge on retry boundaries."""
    engine = AutonomousEpistemicEngine(world_id="unit_world", enable_logging=False)
    goal = GoalSpec(goal_id="g1", target_facts={"done": True})

    obs0 = SymbolicObservation(
        facts={"step": 0, "done": False},
        available_actions=("a1", "a2"),
        goals=(goal,),
    )
    act0, meta0 = engine.step(obs0)
    assert act0 in ("a1", "a2")
    assert meta0["instruction_stream"] is not None

    engine.on_boundary(EpisodeBoundary(kind=EpisodeBoundaryKind.DEATH, retain_dynamics=True))
    assert engine.prev_facts is None

    emb = EmbodiedObservation(facts={"step": 0, "done": False}, available_actions=("a1",))
    act1, _ = engine.step(emb)
    assert act1 == "a1"


def test_symbolic_theory_prunable_and_surprise_engine() -> None:
    """HCIRSymbolicWorldTheory records domain-blind outcomes and SurpriseEngine scores variance."""
    theory = HCIRSymbolicWorldTheory(world_id="test")
    theory.record_outcome("deploy", TransitionOutcome.MUTATED_STATE, context_key="ci")
    assert theory.prune_stale_hypotheses() == 0

    surprise = SurpriseEngine()
    ev = surprise.evaluate_surprise(
        "pred_1",
        expected_state={"status": 200},
        actual_state={"status": 500},
        confidence=0.9,
    )
    assert ev.is_surprising is True

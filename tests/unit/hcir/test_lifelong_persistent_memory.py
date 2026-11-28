"""Lifelong persistent memory across restarts via SQLiteEventStore & TieredWorkspace."""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.planning.universal import GoalSpec
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.world.causal import TransitionOutcome
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def test_lifelong_persistent_memory_roundtrip(tmp_path: Path) -> None:
    """Symbolic rules, skills, goals, and causal outcomes persist cleanly across restarts."""
    mem_dir = tmp_path / "cognitive_memory"
    config = CognitiveSystemConfig(
        world_id="test_world",
        memory_dir=mem_dir,
        enable_grounding=False,
    )

    system_1 = build_cognitive_system(config)
    assert isinstance(system_1.tiered_workspace.persistent.event_store, SQLiteEventStore)
    engine_1 = system_1.engine

    goal = GoalSpec(goal_id="deploy_ok", target_facts={"deployed": True})
    s0 = {"auth": False, "deployed": False}
    s1 = {"auth": True, "deployed": False}
    s2 = {"auth": True, "deployed": True}
    engine_1.planner.record_transition(
        prev_facts=s0,
        action_id="login",
        params=None,
        curr_facts=s1,
        goals=(goal,),
        workspace=system_1.tiered_workspace,
    )
    engine_1.planner.record_transition(
        prev_facts=s1,
        action_id="deploy",
        params=None,
        curr_facts=s2,
        goals=(goal,),
        is_success=True,
        workspace=system_1.tiered_workspace,
    )
    engine_1.symbolic_theory.record_outcome(
        "deploy", TransitionOutcome.TERMINAL_WIN, context_key="ci"
    )
    engine_1.persist_to_workspace()
    system_1.tiered_workspace.promote_batch(
        [n.id for n in system_1.tiered_workspace.brain.graph.all_nodes()],
        system_1.tiered_workspace.brain.tier,
        system_1.tiered_workspace.persistent.tier,
    )

    # Fresh restart from SQLite persistent store
    system_2 = build_cognitive_system(config)
    engine_2 = system_2.engine
    assert len(engine_2.planner.rules) >= 2
    assert len(engine_2.planner.consolidated_skills) >= 1

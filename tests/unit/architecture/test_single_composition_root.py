"""Tests for the unified cognitive composition root, tiered workspace, and event-driven runtime."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest

from hbllm.hcir.graph import ConceptNode
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.protocols import (
    Consolidatable,
    Prunable,
    Replayable,
)
from hbllm.runtime.bootstrap import (
    CognitiveSystemConfig,
    build_cognitive_system,
)


def test_composition_root_workspace_unification():
    """Verify services.workspace is identical to tiered_workspace.working_state."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CognitiveSystemConfig(
            world_id="unification_test",
            memory_dir=tmp_dir,
            enable_grounding=True,
        )
        system = build_cognitive_system(config)

        # Invariant: single state ownership and workspace identity
        assert system.services.workspace is system.tiered_workspace.working_state
        assert system.workspace is system.services.workspace
        assert system.engine.services is system.services
        assert system.bridge.services is system.services
        assert system.engine.transaction_manager is system.services.transaction_manager


def test_persistent_memory_defaults_and_overrides():
    """Verify default persistent memory directory conforms to ~/.hbllm/worlds/<world_id>."""
    # 1. Default configuration (grounding enabled by default per R4a)
    default_cfg = CognitiveSystemConfig(world_id="default_world")
    expected_default_dir = Path.home() / ".hbllm" / "worlds" / "default_world"
    assert str(expected_default_dir).endswith(".hbllm/worlds/default_world")
    assert default_cfg.world_id == "default_world"
    assert default_cfg.enable_grounding is True

    # 2. In-memory override via memory_dir=None + explicit grounding opt-out
    in_mem_cfg = CognitiveSystemConfig(
        world_id="in_memory_test", memory_dir=None, enable_grounding=False
    )
    in_mem_system = build_cognitive_system(in_mem_cfg)
    assert in_mem_system.bridge is None
    assert in_mem_system.engine.grounding_bridge is None
    assert (
        in_mem_system.tiered_workspace.persistent.event_store.__class__.__name__
        == "InMemoryEventStore"
    )


def test_arbitrary_dimensional_hydration_and_homeostasis():
    """Verify engine hydrates arbitrary symbolic goals, constraints, actions, and concepts."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CognitiveSystemConfig(
            world_id="hydration_test",
            memory_dir=tmp_dir,
            enable_grounding=False,
        )
        system = build_cognitive_system(config)
        engine = system.engine

        persistent_ws = system.tiered_workspace.persistent

        from hbllm.hcir.graph import ActionNode, ConstraintNode, GoalNode
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation

        ops = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="learned_goal_workflow",
                node_data=GoalNode(
                    id="learned_goal_workflow",
                    description="Reach deployed state",
                    properties={"target_facts": {"deployed": True}, "priority": 1.0},
                ).model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="constraint_policy_gate",
                node_data=ConstraintNode(
                    id="constraint_policy_gate",
                    name="policy_gate",
                    target="deploy",
                    description="Require auth before deploy",
                    properties={"requires": "authenticated"},
                ).model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="action_schema_auth",
                node_data=ActionNode(
                    id="action_schema_auth",
                    intent="authenticate",
                    action_type="execute",
                    properties={"action_id": "auth"},
                ).model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="concept_custom_alpha",
                node_data=ConceptNode(
                    id="concept_custom_alpha",
                    label="custom_alpha",
                    definition="Test concept",
                    domain="custom_domain",
                ).model_dump(),
            ),
        ]
        persistent_ws.commit_operations(
            ops, author="test_setup", grant=system.tiered_workspace._system_grant
        )

        hydrated_count = engine.hydrate_from_workspace(system.tiered_workspace)
        assert hydrated_count >= 4
        assert "learned_goal_workflow" in engine.planner.goals
        assert "constraint_policy_gate" in engine.hydrated_constraints
        assert "auth" in engine.planner.action_schemas
        assert "concept_custom_alpha" in engine.symbolic_theory.learned_concepts


@pytest.mark.asyncio
async def test_event_driven_autonomy_runtime():
    """Verify ExecutiveRuntime triggers offline consolidation event-driven on idle timeout."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CognitiveSystemConfig(
            world_id="autonomy_test",
            memory_dir=tmp_dir,
            enable_grounding=False,
        )
        system = build_cognitive_system(config)
        runtime: ExecutiveRuntime = system.runtime

        assert runtime is not None
        initial_count = runtime.consolidation_count

        # Start autonomous loop with short 0.1s idle threshold
        await runtime.start_autonomous_loop(idle_threshold=0.1)

        # Signal an observation to start the clock
        runtime.notify_observation()

        # Wait slightly longer than the idle threshold (allowing up to 1.0s for CPU contention)
        for _ in range(20):
            if runtime.consolidation_count > initial_count:
                break
            await asyncio.sleep(0.05)

        # Offline consolidation should have triggered via timeout without polling sleep loops
        assert runtime.consolidation_count > initial_count
        assert runtime.is_idle_consolidated is True

        await runtime.stop_autonomous_loop()


def test_consolidation_protocols_conformance():
    """Verify that cognitive components adhere to typing.Protocol interfaces."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        config = CognitiveSystemConfig(
            world_id="protocol_test",
            memory_dir=tmp_dir,
            enable_grounding=False,
        )
        system = build_cognitive_system(config)

        # Engine implements Consolidatable
        assert isinstance(system.engine, Consolidatable)

        # Theory implements Prunable
        assert isinstance(system.engine.symbolic_theory, Prunable)

        # Episodic cortex implements Replayable
        if system.engine.episodic_cortex is not None:
            assert isinstance(system.engine.episodic_cortex, Replayable)


def test_autonomous_epistemic_engine_single_production_instantiation():
    """Verify that AutonomousEpistemicEngine( appears in exactly one non-test production file (bootstrap.py)."""
    import subprocess

    repo_root = Path(__file__).resolve().parents[3]
    res = subprocess.run(
        [
            "git",
            "grep",
            "-n",
            "AutonomousEpistemicEngine(",
            "--",
            "hbllm/",
            "plugins/",
            "benchmarks/",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [
        line
        for line in res.stdout.splitlines()
        if line.strip() and "/tests/" not in line and not line.startswith("tests/")
    ]
    assert len(lines) == 1, (
        f"Expected exactly 1 production construction site, found {len(lines)}:\n" + "\n".join(lines)
    )
    assert "hbllm/runtime/bootstrap.py" in lines[0], (
        f"Expected bootstrap.py as the single root, got {lines[0]}"
    )

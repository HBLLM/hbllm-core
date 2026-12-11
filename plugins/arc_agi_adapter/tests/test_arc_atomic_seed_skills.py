"""Tests for minimal atomic ARC seed skills and composable CALL macros in plugin."""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.bytecode import InstructionStream, Opcode
from hbllm.hcir.planning.universal_types import execute_skill_stream_dispatches_sync
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.arc_agi_adapter.arc_macro_actions import (
    compile_arc_composite_skill,
    register_arc_macro_actions,
)

EXPECTED_ATOMIC_IDS = (
    "arc_atom_move_up",
    "arc_atom_move_down",
    "arc_atom_move_left",
    "arc_atom_move_right",
    "arc_atom_interact",
    "arc_atom_click_cell",
    "arc_atom_undo",
)


def test_arc_training_priors_hydrates_atomic_and_compositional_skills() -> None:
    """`arc_training_priors.hcir.yaml` provides 7 atomic actions and CALL-based seed skills."""
    seed_path = Path(__file__).resolve().parents[1] / "seeds" / "arc_training_priors.hcir.yaml"
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="arc_atomic_seed_test",
            seed=0,
            enable_logging=False,
            memory_dir=None,
            plugin_seed_paths=(seed_path,),
        )
    )
    planner = sys.engine.working_memory.symbolic_rule_planner

    for atom_id in EXPECTED_ATOMIC_IDS:
        node = planner.consolidated_skills.get(atom_id)
        assert node is not None, f"Missing seeded atomic skill {atom_id}"
        assert "atomic_action_seed" in (node.tags or ())
        assert node.bytecode_stream is not None
        stream = InstructionStream.model_validate(node.bytecode_stream)
        assert any(ins.opcode == Opcode.EXECUTE for ins in stream.instructions)

    for comp_id in (
        "arc_seed_skill_symmetry_probe",
        "arc_seed_skill_topology_detour",
        "arc_seed_skill_causal_chain_discovery",
    ):
        node = planner.consolidated_skills.get(comp_id)
        assert node is not None
        stream = InstructionStream.model_validate(node.bytecode_stream)
        called = [
            ins.params.get("skill_id") for ins in stream.instructions if ins.opcode == Opcode.CALL
        ]
        assert called and all(cid in EXPECTED_ATOMIC_IDS for cid in called)


def test_compile_arc_composite_skill_and_register_executes_in_vm() -> None:
    """User-defined ARC plugin macros compose atomic seed skills via CALL and run in VM."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="arc_macro_reg_test", seed=0, enable_logging=False, memory_dir=None
        )
    )
    tw = sys.tiered_workspace
    assert tw is not None

    composite = compile_arc_composite_skill(
        skill_id="arc_user_left_click_act",
        skill_name="left_click_act",
        description="Step left, click cell, then interact",
        atom_calls=[
            ("arc_atom_move_left", None),
            ("arc_atom_click_cell", {"x": 12, "y": 8}),
            ("arc_atom_interact", None),
        ],
    )
    hydrated_count = register_arc_macro_actions(tw, extra_skills=[composite])
    assert hydrated_count >= len(EXPECTED_ATOMIC_IDS) + 1

    planner = sys.engine.working_memory.symbolic_rule_planner
    planner.hydrate_from_workspace(tw)
    assert "arc_user_left_click_act" in planner.consolidated_skills

    stream = InstructionStream.model_validate(composite.bytecode_stream)
    dispatches, _ = execute_skill_stream_dispatches_sync(
        stream, workspace=tw, services=sys.services
    )
    assert [(d["action_id"], d["params"]) for d in dispatches] == [
        (3, None),
        (6, {"x": 12, "y": 8}),
        (5, None),
    ]

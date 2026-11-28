"""Homoiconic Cortical Control Programs (Domain-Blind ISA v2 Streams)."""

from __future__ import annotations

from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.types import Provenance


def _ins(opcode: Opcode, cost: int = 5, /, **params: Any) -> Instruction:
    return Instruction(opcode=opcode, params=params, cost_estimate=cost)


def build_epistemic_phase_arbitration_program(
    author: str = "cortical_program",
) -> InstructionStream:
    """Build ISA v2 program selecting EXPLOITATION vs EPISTEMIC_EXPLORATION."""
    goal_belief = {
        "id": "cortical_phase_decision",
        "node_type": "belief",
        "claim": "Epistemic phase: EXPLOITATION toward active goal",
        "properties": {"domain": "cortical_control", "target_phase": "EXPLOITATION"},
    }
    explore_belief = {
        "id": "cortical_phase_decision",
        "node_type": "belief",
        "claim": "Epistemic phase: EPISTEMIC_EXPLORATION for causal discovery",
        "properties": {"domain": "cortical_control", "target_phase": "EPISTEMIC_EXPLORATION"},
    }
    return InstructionStream(
        author=author,
        description="Cortical epistemic phase arbitration over FrozenGraphView",
        instructions=[
            _ins(Opcode.UNIFY, 5, pattern={"node_type": "goal"}, bind="$r0"),
            _ins(
                Opcode.BRANCH, 1, condition="if_empty", register="$r0", target_label="explore_phase"
            ),
            _ins(Opcode.ASSERT, 5, node_data=goal_belief, author=author, bind="$r1"),
            _ins(Opcode.RETURN, 0, **{"yield": ["$r1"]}),
            _ins(
                Opcode.ASSERT,
                5,
                node_data=explore_belief,
                author=author,
                bind="$r1",
                label="explore_phase",
            ),
            _ins(Opcode.RETURN, 0, **{"yield": ["$r1"]}),
        ],
    )


def build_cortical_control_skill_node(
    skill_id: str = "skill_epistemic_arbitration",
    author: str = "cortical_program",
) -> SkillNode:
    """Build an executable homoiconic SkillNode wrapping cortical phase arbitration."""
    stream = build_epistemic_phase_arbitration_program(author=author)
    return SkillNode(
        id=skill_id,
        skill_name=skill_id,
        description="Universal ISA v2 epistemic arbitration program",
        bytecode_stream=stream.model_dump(),
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by=author),
        tags=["cortical_program", "domain_blind"],
    )


__all__ = ["build_cortical_control_skill_node", "build_epistemic_phase_arbitration_program"]

"""ARC-AGI Domain Macro-Actions (Plugin Layer Only)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class MacroAction:
    name: str
    intent: str = "execute"

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        return (available_actions[0], None) if available_actions else None


@dataclass
class ArcPrimitiveAction(MacroAction):
    action_id: int = 1
    action_data: dict[str, Any] | None = None

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        return (self.action_id, self.action_data) if self.action_id in available_actions else None


@dataclass
class ArcClickCell(MacroAction):
    target_pos: tuple[int, int] = (0, 0)

    def __init__(self, target_pos: tuple[int, int], description: str = "") -> None:
        super().__init__(name=description or f"ArcClickCell({target_pos})", intent="interact")
        self.target_pos = (int(target_pos[0]), int(target_pos[1]))

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        if 6 in available_actions:
            return 6, {"x": self.target_pos[1], "y": self.target_pos[0]}
        return (available_actions[0], None) if available_actions else None


@dataclass
class ToggleSwitch(MacroAction):
    switch_pos: tuple[int, int] = (0, 0)
    switch_id: str = ""
    switch_feature: int = 0

    def __init__(
        self,
        switch_pos: tuple[int, int],
        switch_id: str = "",
        switch_feature: int = 0,
        description: str = "",
    ) -> None:
        super().__init__(name=description or f"ToggleSwitch({switch_pos})", intent="interact")
        self.switch_pos = (int(switch_pos[0]), int(switch_pos[1]))
        self.switch_id = switch_id
        self.switch_feature = switch_feature

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        if 6 in available_actions:
            return 6, {"x": self.switch_pos[1], "y": self.switch_pos[0]}
        return (
            (5, None)
            if 5 in available_actions
            else ((available_actions[0], None) if available_actions else None)
        )


def arc_macro_plan_synthesis_hook(*args: Any, **kwargs: Any) -> list[MacroAction]:
    return []


def compile_arc_composite_skill(
    *,
    skill_id: str,
    skill_name: str,
    description: str,
    atom_calls: Sequence[tuple[str, dict[str, Any] | None]],
    precondition_pattern: dict[str, Any] | None = None,
    postcondition_pattern: dict[str, Any] | None = None,
    tags: Sequence[str] = (),
) -> Any:
    """Compile a sequence of minimal atomic ARC skills into a homoiconic CALL `SkillNode`."""
    from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
    from hbllm.hcir.graph import NodeLifecycle, SkillNode
    from hbllm.hcir.types import Provenance

    instructions = [
        Instruction(
            opcode=Opcode.CALL,
            params={
                "skill_id": atom_id,
                **({"args": dict(args)} if args else {}),
                "bind": "$r4",
            },
            cost_estimate=1,
        )
        for atom_id, args in atom_calls
    ]
    instructions.append(
        Instruction(opcode=Opcode.RETURN, params={"yield": ["$r4"]}, cost_estimate=0)
    )
    stream = InstructionStream(
        author="arc_plugin_adapter",
        description=description,
        instructions=instructions,
    )
    return SkillNode(
        id=skill_id,
        skill_name=skill_name,
        description=description,
        precondition_pattern=dict(precondition_pattern or {}),
        postcondition_pattern=dict(postcondition_pattern or {"intent": skill_name}),
        bytecode_stream=stream.model_dump(),
        alpha_success=3.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.VALIDATED,
        provenance=Provenance(created_by="plugins/arc_agi_adapter"),
        properties={"composed_from": [aid for aid, _ in atom_calls]},
        tags=list(dict.fromkeys(["arc_seed_composite", "compositional_skill", *tags])),
    )


def register_arc_macro_actions(
    workspace: Any | None = None,
    *,
    extra_skills: Sequence[Any] = (),
    tenant_id: str | None = None,
) -> int:
    """Hydrate ARC atomic seed skills (and optional composites) into *workspace* if provided."""
    if workspace is None:
        return 0
    from pathlib import Path

    from hbllm.hcir.seed.loader import hydrate_hcir_seed
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    seed_path = Path(__file__).resolve().parent / "seeds" / "arc_training_priors.hcir.yaml"
    count = 0
    if seed_path.exists():
        grant = getattr(workspace, "system_grant", None)
        count += hydrate_hcir_seed(workspace, seed_path, grant=grant, tenant_id=tenant_id)
    if extra_skills:
        ws = workspace.brain if isinstance(workspace, TieredWorkspace) else workspace
        grant = getattr(workspace, "system_grant", None)
        ops = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=sk.id,
                node_data=sk.model_dump(),
            )
            for sk in extra_skills
        ]
        res = ws.commit_operations(
            ops,
            author="plugins/arc_agi_adapter",
            grant=grant,
            tenant_id=tenant_id,
        )
        if res.is_committed:
            count += len(ops)
    return count


__all__ = [
    "ArcClickCell",
    "ArcPrimitiveAction",
    "MacroAction",
    "ToggleSwitch",
    "arc_macro_plan_synthesis_hook",
    "compile_arc_composite_skill",
    "register_arc_macro_actions",
]

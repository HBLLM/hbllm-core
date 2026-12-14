"""Bottom-Up Symbolic Option & Skill Consolidation into HCIR `SkillNode`s."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.receipt import ExecutionReceipt
from hbllm.hcir.types import EpistemicModality, Provenance


@dataclass
class DiscoveredOption:
    """Learned multi-step symbolic option compiled to an ISA v2 SkillNode."""

    option_id: str
    action_sequence: tuple[Any, ...]
    description: str = ""
    confidence: float = 0.8
    bottleneck: Any = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_declarative_skill(self) -> Any:
        from hbllm.hcir.skills.declarative import (
            DeclarativeNeuroSymbolicSkill,
            SubgoalSequence,
            SymbolicSubgoal,
        )
        from hbllm.hcir.spatial_entities import SpatialActionIntent

        skill = DeclarativeNeuroSymbolicSkill()
        skill.skill_name = self.option_id
        skill.description = self.description
        skill.program = SubgoalSequence(
            *[
                SymbolicSubgoal(intent=SpatialActionIntent.ACTUATE, target_query={"action": a})
                for a in self.action_sequence
            ]
        )
        return skill

    def to_skill_node(self, *, verified: bool = False) -> SkillNode:
        target_val: Any = (
            list(self.bottleneck) if isinstance(self.bottleneck, (tuple, list)) else self.bottleneck
        )
        instructions: list[Instruction] = [
            Instruction(
                opcode=Opcode.UNIFY,
                params={"pattern": {"node_type": "goal"}, "bind": "$r1"},
                cost_estimate=1,
            )
        ]
        for idx, act in enumerate(self.action_sequence):
            instructions.append(
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={
                        "capability": "motor.interact",
                        "params": {"step_index": idx, "action_id": act},
                        "bind": "$r2",
                    },
                    cost_estimate=5,
                )
            )
        yield_reg = "$r2" if self.action_sequence else "$r1"
        instructions.append(
            Instruction(opcode=Opcode.RETURN, params={"yield": [yield_reg]}, cost_estimate=0)
        )
        stream = InstructionStream(
            author="option_discovery",
            description=self.description or f"Option {self.option_id}",
            instructions=instructions,
        )
        postcondition = (
            {"intent": "reach_bottleneck", "target": "?target"}
            if self.bottleneck is not None
            else None
        )
        parameters = (
            [{"name": "?target", "type": "any", "default": target_val}]
            if self.bottleneck is not None
            else [{"name": "?params", "type": "dict"}]
        )
        return SkillNode(
            id=f"option_skill_{self.option_id}",
            skill_name=self.option_id,
            description=self.description or f"Discovered {len(self.action_sequence)}-step option",
            parameters=parameters,
            postcondition_pattern=postcondition,
            bytecode_stream=stream.model_dump(),
            alpha_success=2.0 if verified else 1.0,
            beta_failure=1.0,
            success_rate=self.confidence if verified else 0.0,
            lifecycle=NodeLifecycle.ACTIVE if verified else NodeLifecycle.OBSERVED,
            provenance=Provenance(created_by="option_discovery"),
            properties={"sequence": [{"action_id": a} for a in self.action_sequence]},
            tags=["discovered_option", "domain_blind"],
        )


class SymbolicOptionDiscovery:
    """Maintains recurring multi-step action motifs as executable `SkillNode`s."""

    def __init__(self) -> None:
        self.discovered_options: dict[str, DiscoveredOption] = {}
        self._recorded_receipt_ids: set[str] = set()

    def register_sequence(
        self, option_id: str, seq: Sequence[Any], description: str = ""
    ) -> SkillNode:
        opt = DiscoveredOption(
            option_id=option_id,
            action_sequence=tuple(seq),
            description=description,
        )
        self.discovered_options[option_id] = opt
        return opt.to_skill_node()

    def induce_option(
        self,
        bottleneck: Any = None,
        subgoal_sequence: Sequence[Any] = (),
        option_id: str | None = None,
    ) -> DiscoveredOption:
        seq = tuple(subgoal_sequence)
        if not seq:
            raise ValueError("subgoal_sequence must be non-empty")
        oid = option_id or f"opt_{bottleneck}"
        opt = DiscoveredOption(
            option_id=oid,
            action_sequence=seq,
            description=f"Option induced for {oid}",
            bottleneck=bottleneck,
        )
        self.discovered_options[oid] = opt
        return opt

    def emit_to_library_learner(
        self,
        option: DiscoveredOption,
        learner: Any,
        *,
        tenant_id: str | None = None,
        verified_receipt: ExecutionReceipt | None = None,
    ) -> None:
        """Emit a discovered option's ISA v2 stream into ``LibraryLearner``."""
        is_verified = (
            isinstance(verified_receipt, ExecutionReceipt)
            and verified_receipt.success is True
            and bool(verified_receipt.execution_id.strip())
        )
        skill_node = option.to_skill_node(verified=is_verified)
        if skill_node.bytecode_stream is None:
            return
        stream = InstructionStream.model_validate(skill_node.bytecode_stream)
        if not is_verified:
            learner.record_stream(
                stream,
                success=False,
                tenant_id=tenant_id,
                domain="option_discovery",
                epistemic_modality=EpistemicModality.HYPOTHETICAL,
                non_executable=True,
            )
            return
        assert verified_receipt is not None
        if verified_receipt.execution_id in self._recorded_receipt_ids:
            return
        self._recorded_receipt_ids.add(verified_receipt.execution_id)
        learner.record_stream(
            stream,
            success=True,
            tenant_id=tenant_id,
            domain="option_discovery",
            epistemic_modality=EpistemicModality.OBSERVED,
        )


OptionDiscoveryEngine = SymbolicOptionDiscovery

__all__ = ["DiscoveredOption", "OptionDiscoveryEngine", "SymbolicOptionDiscovery"]

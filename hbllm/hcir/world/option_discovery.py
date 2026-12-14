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

    def _compile_stream(self) -> InstructionStream:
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
        return InstructionStream(
            author="option_discovery",
            description=self.description or f"Option {self.option_id}",
            instructions=instructions,
        )

    def to_skill_node(
        self,
        *,
        verified_receipt: ExecutionReceipt | None = None,
        expected_scope: str | None = None,
    ) -> SkillNode:
        target_val: Any = (
            list(self.bottleneck) if isinstance(self.bottleneck, (tuple, list)) else self.bottleneck
        )
        stream = self._compile_stream()
        is_verified = _verify_option_execution_receipt(
            self, stream, verified_receipt, expected_scope=expected_scope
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
            alpha_success=2.0 if is_verified else 1.0,
            beta_failure=1.0,
            success_rate=self.confidence if is_verified else 0.0,
            lifecycle=NodeLifecycle.ACTIVE if is_verified else NodeLifecycle.OBSERVED,
            provenance=Provenance(created_by="option_discovery"),
            properties={"sequence": [{"action_id": a} for a in self.action_sequence]},
            tags=["discovered_option", "domain_blind"],
        )


def _verify_option_execution_receipt(
    option: DiscoveredOption,
    stream: InstructionStream,
    receipt: ExecutionReceipt | None,
    *,
    expected_scope: str | None = None,
) -> bool:
    """Verify an ExecutionReceipt cryptographically and semantically against *option*."""
    if not isinstance(receipt, ExecutionReceipt):
        return False
    if receipt.success is not True or receipt.error is not None or not receipt.execution_id.strip():
        return False
    if not receipt.verify_certificate_hash():
        return False
    branch_mode = str(receipt.outputs.get("branch_mode", "live")).strip().lower()
    if branch_mode not in {"live", "reality"} or receipt.outputs.get("simulated") is True:
        return False
    if expected_scope is not None and receipt.outputs.get("scope_key") != expected_scope:
        return False
    sem_match = bool(
        receipt.semantic_stream_hash
        and receipt.semantic_stream_hash == stream.compute_semantic_full_hash()
    )
    full_match = bool(
        receipt.instruction_stream_full_hash
        and receipt.instruction_stream_full_hash == stream.compute_full_hash()
    )
    if not (sem_match or full_match):
        return False
    if option.action_sequence and "motor.interact" not in receipt.capabilities_used:
        return False
    return True


class SymbolicOptionDiscovery:
    """Maintains recurring multi-step action motifs as executable `SkillNode`s."""

    def __init__(self, *, recorded_receipt_keys: set[str] | None = None) -> None:
        self.discovered_options: dict[str, DiscoveredOption] = {}
        self._recorded_receipt_keys: set[str] = (
            recorded_receipt_keys if recorded_receipt_keys is not None else set()
        )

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
        expected_scope: str | None = None,
    ) -> None:
        """Emit a discovered option's ISA v2 stream into ``LibraryLearner``."""
        skill_node = option.to_skill_node(
            verified_receipt=verified_receipt,
            expected_scope=expected_scope,
        )
        if skill_node.bytecode_stream is None:
            return
        stream = InstructionStream.model_validate(skill_node.bytecode_stream)
        is_verified = skill_node.lifecycle == NodeLifecycle.ACTIVE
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
        receipt_key = (
            f"{verified_receipt.execution_id}:{verified_receipt.compute_certificate_hash()}"
        )
        if receipt_key in self._recorded_receipt_keys:
            return
        self._recorded_receipt_keys.add(receipt_key)
        learner.record_stream(
            stream,
            success=True,
            tenant_id=tenant_id,
            domain="option_discovery",
            capabilities_used=verified_receipt.capabilities_used,
            epistemic_modality=EpistemicModality.OBSERVED,
        )


OptionDiscoveryEngine = SymbolicOptionDiscovery

__all__ = ["DiscoveredOption", "OptionDiscoveryEngine", "SymbolicOptionDiscovery"]

"""
HCIR Optimizer — Intermediate Representation (CIR) & Bytecode Optimization.

Pipeline::

    SemanticAST / Frontends
              ↓
    Cognitive IR (CIR)
              ↓
    HCIROptimizer Passes
      ├── DeadInstructionEliminationPass
      ├── QueryMergingPass
      ├── TransactionBatchingPass
      └── CostPruningPass
              ↓
    Optimized Bytecode Stream
"""

from __future__ import annotations

import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode

logger = logging.getLogger(__name__)

__all__ = [
    "CIRBlock",
    "CognitiveIRProgram",
    "CostPruningPass",
    "DeadInstructionEliminationPass",
    "HCIROptimizer",
    "IOptimizerPass",
    "QueryMergingPass",
    "TransactionBatchingPass",
]


# ═══════════════════════════════════════════════════════════════════════════
# Cognitive IR (CIR)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class CIRBlock:
    """A basic block of Cognitive IR instructions."""

    block_id: str
    instructions: list[Instruction] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CognitiveIRProgram:
    """Intermediate Representation program before bytecode emission."""

    author: str = ""
    description: str = ""
    blocks: list[CIRBlock] = field(default_factory=list)

    def flatten(self) -> InstructionStream:
        """Convert CIR program to an InstructionStream."""
        all_ins: list[Instruction] = []
        for block in self.blocks:
            all_ins.extend(block.instructions)
        return InstructionStream(
            author=self.author,
            description=self.description,
            instructions=all_ins,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Optimizer Pass Base Interface
# ═══════════════════════════════════════════════════════════════════════════


class IOptimizerPass(ABC):
    """Abstract interface for an HCIR optimization pass."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def run(self, stream: InstructionStream) -> InstructionStream:
        """Transform an InstructionStream into an optimized InstructionStream."""
        ...


# ═══════════════════════════════════════════════════════════════════════════
# Concrete Optimization Passes
# ═══════════════════════════════════════════════════════════════════════════


def _relocate_branch_targets(
    instructions: list[Instruction],
    old_to_new: dict[int, int],
    new_len: int,
) -> list[Instruction]:
    """Relocate numeric BRANCH target_pc parameters after instruction removal."""
    relocated: list[Instruction] = []
    for ins in instructions:
        if ins.opcode != Opcode.BRANCH:
            relocated.append(ins)
            continue
        tpc = ins.params.get("target_pc")
        if tpc is None or isinstance(tpc, bool) or not isinstance(tpc, int):
            relocated.append(ins)
            continue
        if tpc in old_to_new:
            mapped_pc = old_to_new[tpc]
        else:
            # Map removed target to the next surviving instruction (or stream end).
            next_candidates = [old_to_new[k] for k in sorted(old_to_new) if k > tpc]
            mapped_pc = next_candidates[0] if next_candidates else new_len
        if mapped_pc == tpc:
            relocated.append(ins)
            continue
        new_params = dict(ins.params)
        new_params["target_pc"] = mapped_pc
        relocated.append(
            Instruction(
                id=ins.id,
                opcode=ins.opcode,
                params=new_params,
                label=ins.label,
                cost_estimate=ins.cost_estimate,
            )
        )
    return relocated


class DeadInstructionEliminationPass(IOptimizerPass):
    """Eliminates redundant or no-op instructions."""

    @property
    def name(self) -> str:
        return "DeadInstructionElimination"

    def run(self, stream: InstructionStream) -> InstructionStream:
        optimized: list[Instruction] = []
        old_to_new: dict[int, int] = {}
        for old_idx, ins in enumerate(stream.instructions):
            if ins.label is not None:
                old_to_new[old_idx] = len(optimized)
                optimized.append(ins)
                continue
            # Eliminate ASSERT with empty node_data and edge_data
            if (
                ins.opcode == Opcode.ASSERT
                and not ins.params.get("node_data")
                and not ins.params.get("edge_data")
            ):
                logger.debug("Pruned empty ASSERT instruction")
                continue
            # Eliminate RETRACT with missing node_id and edge_id
            if (
                ins.opcode == Opcode.RETRACT
                and not ins.params.get("node_id")
                and not ins.params.get("edge_id")
            ):
                logger.debug("Pruned empty RETRACT instruction")
                continue
            old_to_new[old_idx] = len(optimized)
            optimized.append(ins)

        optimized = _relocate_branch_targets(optimized, old_to_new, len(optimized))
        return InstructionStream(
            author=stream.author,
            description=f"{stream.description} [opt:dead_elim]",
            instructions=optimized,
        )


class QueryMergingPass(IOptimizerPass):
    """Combines consecutive identical or compatible QUERY instructions."""

    @property
    def name(self) -> str:
        return "QueryMerging"

    def run(self, stream: InstructionStream) -> InstructionStream:
        optimized: list[Instruction] = []
        prev_query: Instruction | None = None
        old_to_new: dict[int, int] = {}

        for old_idx, ins in enumerate(stream.instructions):
            if ins.label is not None:
                prev_query = None
                old_to_new[old_idx] = len(optimized)
                optimized.append(ins)
                continue
            if ins.opcode == Opcode.QUERY:
                if prev_query is not None and prev_query.params == ins.params:
                    # Duplicate consecutive query — skip
                    logger.debug("Merged duplicate QUERY instruction: %s", ins.params)
                    continue
                prev_query = ins
            else:
                prev_query = None

            old_to_new[old_idx] = len(optimized)
            optimized.append(ins)

        optimized = _relocate_branch_targets(optimized, old_to_new, len(optimized))
        return InstructionStream(
            author=stream.author,
            description=f"{stream.description} [opt:query_merge]",
            instructions=optimized,
        )


class TransactionBatchingPass(IOptimizerPass):
    """Groups consecutive mutating instructions into atomic transaction batches.

    Annotates contiguous sequences of mutating instructions (ASSERT, RETRACT)
    with a shared ``batch_id`` in their parameter dictionary. This allows the
    interpreter or transaction manager to commit them within a single transaction
    block rather than incurring transaction overhead per instruction.
    """

    def __init__(self, max_batch_size: int = 50) -> None:
        self._max_batch_size = max_batch_size

    @property
    def name(self) -> str:
        return "TransactionBatching"

    def run(self, stream: InstructionStream) -> InstructionStream:
        optimized: list[Instruction] = []
        batch_id: str | None = None
        current_batch_count = 0
        mutating_opcodes = {Opcode.ASSERT, Opcode.RETRACT}

        for ins in stream.instructions:
            if ins.label is not None:
                batch_id = None
                current_batch_count = 0
            if ins.opcode in mutating_opcodes:
                if batch_id is None or current_batch_count >= self._max_batch_size:
                    batch_id = f"batch_{uuid.uuid4().hex[:8]}"
                    current_batch_count = 0

                new_params = dict(ins.params)
                new_params["batch_id"] = batch_id
                current_batch_count += 1

                optimized.append(
                    Instruction(
                        id=ins.id,
                        opcode=ins.opcode,
                        params=new_params,
                        label=ins.label,
                        cost_estimate=ins.cost_estimate,
                    )
                )
            else:
                batch_id = None
                current_batch_count = 0
                optimized.append(ins)

        return InstructionStream(
            author=stream.author,
            description=f"{stream.description} [opt:tx_batch]",
            instructions=optimized,
        )


class CostPruningPass(IOptimizerPass):
    """Prunes instructions if total estimated cost exceeds a budget limit."""

    def __init__(self, max_cost_budget: int = 1000) -> None:
        self._max_cost_budget = max_cost_budget

    @property
    def name(self) -> str:
        return "CostPruning"

    def run(self, stream: InstructionStream) -> InstructionStream:
        optimized: list[Instruction] = []
        accumulated_cost = 0
        required_labels: set[str] = set()
        seen_labels: set[str] = set()
        max_required_pc = -1
        pruned = False

        for old_idx, ins in enumerate(stream.instructions):
            if pruned:
                if (ins.label is not None and ins.label in required_labels) or (
                    old_idx <= max_required_pc
                ):
                    optimized.append(ins)
                    if ins.label is not None:
                        seen_labels.add(ins.label)
                    if ins.opcode == Opcode.BRANCH:
                        tlabel = ins.params.get("target_label")
                        if isinstance(tlabel, str):
                            required_labels.add(tlabel)
                        tpc = ins.params.get("target_pc")
                        if not isinstance(tpc, bool) and isinstance(tpc, int) and tpc >= 0:
                            max_required_pc = max(max_required_pc, tpc)
                elif not (required_labels - seen_labels) and old_idx > max_required_pc:
                    break
                continue
            if accumulated_cost + ins.cost_estimate > self._max_cost_budget:
                # Never drop a target label or numeric target_pc required by an already-kept BRANCH.
                if (ins.label is not None and ins.label in required_labels) or (
                    old_idx <= max_required_pc
                ):
                    accumulated_cost += ins.cost_estimate
                    optimized.append(ins)
                    if ins.label is not None:
                        seen_labels.add(ins.label)
                    if ins.opcode == Opcode.BRANCH:
                        tlabel = ins.params.get("target_label")
                        if isinstance(tlabel, str):
                            required_labels.add(tlabel)
                        tpc = ins.params.get("target_pc")
                        if not isinstance(tpc, bool) and isinstance(tpc, int) and tpc >= 0:
                            max_required_pc = max(max_required_pc, tpc)
                    continue
                logger.warning(
                    "CostPruningPass: Pruned instruction %s due to budget (%d + %d > %d)",
                    ins.opcode,
                    accumulated_cost,
                    ins.cost_estimate,
                    self._max_cost_budget,
                )
                pruned = True
                if not (required_labels - seen_labels) and old_idx > max_required_pc:
                    break
                continue
            accumulated_cost += ins.cost_estimate
            optimized.append(ins)
            if ins.label is not None:
                seen_labels.add(ins.label)
            if ins.opcode == Opcode.BRANCH:
                tlabel = ins.params.get("target_label")
                if isinstance(tlabel, str):
                    required_labels.add(tlabel)
                tpc = ins.params.get("target_pc")
                if not isinstance(tpc, bool) and isinstance(tpc, int) and tpc >= 0:
                    max_required_pc = max(max_required_pc, tpc)

        return InstructionStream(
            author=stream.author,
            description=f"{stream.description} [opt:cost_prune]",
            instructions=optimized,
        )


# ═══════════════════════════════════════════════════════════════════════════
# HCIROptimizer Pipeline
# ═══════════════════════════════════════════════════════════════════════════


class HCIROptimizer:
    """Optimization pipeline for HCIR bytecode streams.

    Usage::

        optimizer = HCIROptimizer([
            DeadInstructionEliminationPass(),
            QueryMergingPass(),
        ])
        optimized_stream = optimizer.optimize(raw_stream)
    """

    def __init__(self, passes: list[IOptimizerPass] | None = None) -> None:
        self._passes = passes or [
            DeadInstructionEliminationPass(),
            QueryMergingPass(),
            TransactionBatchingPass(),
        ]

    def optimize(self, stream: InstructionStream) -> InstructionStream:
        """Run all optimization passes sequentially."""
        current = stream
        for opt_pass in self._passes:
            current = opt_pass.run(current)
        return current

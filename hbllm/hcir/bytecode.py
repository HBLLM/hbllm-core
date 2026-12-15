"""
HCIR Bytecode — minimal register-unification cognitive instruction set (ISA v2).

12 canonical opcodes.  State operations (ASSERT, RETRACT, QUERY, EXECUTE,
WAIT, FORK, MERGE, ROLLBACK) compose with unification and subroutine control
flow (UNIFY, BRANCH, CALL, RETURN) over working-memory registers (`$r0`..`$r7`).
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from enum import Enum, StrEnum
from typing import Any

from pydantic import BaseModel, Field

from hbllm.hcir.types import CostMetric

# ═══════════════════════════════════════════════════════════════════════════
# Opcode Enumeration
# ═══════════════════════════════════════════════════════════════════════════


class Opcode(StrEnum):
    """The 12 canonical HCIR ISA v2 opcodes."""

    ASSERT = "ASSERT"  # Inject state, goal, or belief into the graph
    RETRACT = "RETRACT"  # Deprecate or remove an active node
    QUERY = "QUERY"  # Retrieve elements matching a structural constraint
    EXECUTE = "EXECUTE"  # Dispatch a declarative Layer-0 syscall via CapabilityResolver
    WAIT = "WAIT"  # Block execution thread until condition resolves
    FORK = "FORK"  # Clone current execution context for simulation
    MERGE = "MERGE"  # Commit simulated modifications back to parent
    ROLLBACK = "ROLLBACK"  # Reset state to a prior event log index
    UNIFY = "UNIFY"  # Match GraphPattern against workspace or $rN and bind ?vars
    BRANCH = "BRANCH"  # Conditional/unconditional jump on registers, labels, or surprise
    CALL = "CALL"  # Invoke homoiconic SkillNode/ProcedureNode in child CallFrame
    RETURN = "RETURN"  # Pop CallFrame and yield register outputs to caller


# ═══════════════════════════════════════════════════════════════════════════
# Instruction
# ═══════════════════════════════════════════════════════════════════════════


class Instruction(BaseModel):
    """A single bytecode instruction."""

    id: str = Field(default_factory=lambda: f"ins_{uuid.uuid4().hex[:8]}")
    opcode: Opcode
    params: dict[str, Any] = Field(default_factory=dict)
    label: str | None = None
    cost_estimate: CostMetric = 0  # Estimated cost in tokens

    def __repr__(self) -> str:
        param_str = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        prefix = f"{self.label}: " if self.label else ""
        return f"{prefix}{self.opcode}({param_str})"


# ═══════════════════════════════════════════════════════════════════════════
# Instruction Stream
# ═══════════════════════════════════════════════════════════════════════════


def _canonicalize_json_value(val: Any) -> Any:
    """Validate and canonicalize instruction stream values without lossy ``default=str`` coercion."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float {val!r} is forbidden in InstructionStream hash")
        return val
    if isinstance(val, Enum):
        return _canonicalize_json_value(val.value)
    if isinstance(val, (list, tuple)):
        return [_canonicalize_json_value(v) for v in val]
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str):
                raise TypeError(
                    f"Non-string dict key {k!r} is forbidden in canonical InstructionStream payload"
                )
            out[k] = _canonicalize_json_value(v)
        return out
    if hasattr(val, "model_dump"):
        return _canonicalize_json_value(val.model_dump())
    raise TypeError(f"Unsupported type {type(val).__name__} in canonical InstructionStream payload")


def _strict_json_dumps(obj: Any) -> str:
    return json.dumps(
        _canonicalize_json_value(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _canonical_instructions(
    instructions: list[Instruction], *, include_cost: bool = False
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for ins in instructions:
        entry: dict[str, Any] = {"opcode": ins.opcode.value, "params": ins.params}
        if ins.label is not None:
            entry["label"] = ins.label
        if include_cost:
            entry["cost_estimate"] = ins.cost_estimate
        items.append(entry)
    return items


class InstructionStream(BaseModel):
    """An ordered sequence of ISA v2 bytecode instructions."""

    id: str = Field(default_factory=lambda: f"stream_{uuid.uuid4().hex[:8]}")
    instructions: list[Instruction] = Field(default_factory=list)
    author: str = ""  # Node that compiled this stream
    description: str = ""

    @property
    def total_cost_estimate(self) -> int:
        return sum(i.cost_estimate for i in self.instructions)

    @property
    def length(self) -> int:
        return len(self.instructions)

    def append(self, instruction: Instruction) -> None:
        self.instructions.append(instruction)

    def compute_full_hash(self) -> str:
        """Compute full 256-bit (64-hex) canonical SHA256 checksum including cost estimates."""
        payload = _strict_json_dumps(
            {
                "version": "v2",
                "author": self.author,
                "description": self.description,
                "instructions": _canonical_instructions(self.instructions, include_cost=True),
            }
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def compute_hash(self) -> str:
        """Compute 16-hex SHA256 checksum prefix including cost estimates."""
        return self.compute_full_hash()[:16]

    def compute_semantic_full_hash(self) -> str:
        """Compute full 256-bit (64-hex) SHA256 checksum of instructions only."""
        payload = _strict_json_dumps(_canonical_instructions(self.instructions))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def semantic_hash(self) -> str:
        """Compute 16-hex SHA256 checksum prefix of instructions only."""
        return self.compute_semantic_full_hash()[:16]

    def semantic_digest(self) -> str:
        """Compute canonical BLAKE3 semantic identity digest (independent of id/author)."""
        from hbllm.hcir.sexpr import semantic_digest as _semantic_digest

        return _semantic_digest(self)

    def exact_digest(self) -> str:
        """Compute exact BLAKE3 digest preserving stream and instruction IDs."""
        from hbllm.hcir.sexpr import exact_digest as _exact_digest

        return _exact_digest(self)

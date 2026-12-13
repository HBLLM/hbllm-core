"""Static verification of ISA v2 ``InstructionStream``s before they are committed.

Catches structurally invalid bytecode (unbound ``RETURN`` yields, dangling
``BRANCH`` targets, non-Layer-0 ``EXECUTE`` capabilities, bytecode-chosen
authors/tenants, and unresolvable ``WAIT``s) so malformed skills are rejected
by the verification pipeline instead of failing at execution time.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.interpreter import SyscallAllowlist
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.registers import is_register_ref

MAX_STREAM_INSTRUCTIONS = 1024
MAX_CFG_VISITS = 8192

_REG_BIT: dict[str, int] = {f"$r{i}": 1 << i for i in range(8)}
_REG_REF_PATTERN = re.compile(r"\$r[0-7]\b")
_WRITE_AND_LABEL_KEYS = frozenset({"bind", "bind_all", "label", "target_label"})
_BINDING_OPCODES = frozenset(
    {
        Opcode.UNIFY,
        Opcode.CALL,
        Opcode.QUERY,
        Opcode.EXECUTE,
        Opcode.ASSERT,
        Opcode.RETRACT,
        Opcode.WAIT,
        Opcode.FORK,
        Opcode.MERGE,
        Opcode.ROLLBACK,
    }
)


@dataclass(frozen=True)
class StreamIssue:
    """A single static-analysis finding on an instruction stream."""

    severity: str  # "error" | "warning"
    message: str
    instruction_index: int


def _instruction_bind_mask(ins: Instruction) -> int:
    """Return bitmask of registers potentially bound by *ins*."""
    if ins.opcode not in _BINDING_OPCODES:
        return 0
    mask = 0
    spec = ins.params.get("bind")
    if isinstance(spec, str) and spec in _REG_BIT:
        mask |= _REG_BIT[spec]
    elif isinstance(spec, dict):
        for target_reg in spec.values():
            if isinstance(target_reg, str) and target_reg in _REG_BIT:
                mask |= _REG_BIT[target_reg]
    if ins.opcode == Opcode.UNIFY:
        spec_all = ins.params.get("bind_all")
        if isinstance(spec_all, str) and spec_all in _REG_BIT:
            mask |= _REG_BIT[spec_all]
    return mask


def _collect_register_reads(obj: Any, *, exclude_keys: frozenset[str] = frozenset()) -> set[str]:
    """Return register identifiers ($r0..$r7) referenced in *obj* outside write/label keys."""
    reads: set[str] = set()
    if isinstance(obj, str):
        reads.update(_REG_REF_PATTERN.findall(obj))
    elif isinstance(obj, dict):
        for key, val in obj.items():
            if isinstance(key, str) and key in exclude_keys:
                continue
            reads.update(_collect_register_reads(val))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            reads.update(_collect_register_reads(item))
    return reads


def _resolve_branch_target(
    ins: Instruction,
    label_map: dict[str, int],
    n: int,
) -> tuple[int | None, str | None]:
    """Resolve a BRANCH target PC or label without silent bool/float coercion."""
    tlabel = ins.params.get("target_label")
    tpc = ins.params.get("target_pc")
    if tlabel is not None:
        if not isinstance(tlabel, str) or tlabel not in label_map:
            return None, f"BRANCH target_label '{tlabel}' not found"
        return label_map[tlabel], None
    if tpc is not None:
        if isinstance(tpc, bool) or not isinstance(tpc, int):
            return None, f"BRANCH target_pc {tpc!r} out of range"
        if not (0 <= tpc <= n):
            return None, f"BRANCH target_pc {tpc!r} out of range"
        return tpc, None
    return None, "BRANCH missing 'target_label' and 'target_pc'"


def verify_stream(
    stream: InstructionStream,
    allowlist: SyscallAllowlist | None = None,
    parameters: Sequence[Any] | None = None,
) -> list[StreamIssue]:
    """Statically verify an ``InstructionStream``; returns issues (errors reject)."""
    allowlist = allowlist or SyscallAllowlist(strict=True)
    issues: list[StreamIssue] = []
    n = len(stream.instructions)
    if n > MAX_STREAM_INSTRUCTIONS:
        return [
            StreamIssue(
                "error",
                f"Stream length {n} exceeds static verification bound {MAX_STREAM_INSTRUCTIONS}",
                -1,
            )
        ]

    # Build label map while rejecting duplicates (HB-009).
    label_map: dict[str, int] = {}
    for idx, ins in enumerate(stream.instructions):
        if ins.label:
            if ins.label in label_map:
                issues.append(StreamIssue("error", f"Duplicate label '{ins.label}'", idx))
            else:
                label_map[ins.label] = idx

    # Declared parameters occupy the first parameter registers in the callee frame.
    param_mask = 0
    for i in range(min(8, len(list(parameters or [])))):
        param_mask |= 1 << i

    succs: list[list[int]] = [[] for _ in range(n)]
    for idx, ins in enumerate(stream.instructions):
        params: dict[str, Any] = ins.params
        if "bind_all" in params and ins.opcode != Opcode.UNIFY:
            issues.append(
                StreamIssue(
                    "error",
                    f"'bind_all' is only supported on UNIFY, not {ins.opcode}",
                    idx,
                )
            )
        match ins.opcode:
            case Opcode.RETURN:
                succs[idx] = []
            case Opcode.BRANCH:
                target_pc, err = _resolve_branch_target(ins, label_map, n)
                if err is not None:
                    issues.append(StreamIssue("error", err, idx))
                else:
                    assert target_pc is not None
                    cond = str(params.get("condition", "unconditional"))
                    next_list: list[int] = []
                    if cond != "unconditional" and idx + 1 < n:
                        next_list.append(idx + 1)
                    if target_pc < n and target_pc not in next_list:
                        next_list.append(target_pc)
                    succs[idx] = next_list
            case Opcode.EXECUTE:
                if idx + 1 < n:
                    succs[idx] = [idx + 1]
                capability = str(params.get("capability") or "")
                if allowlist.classify(capability) != "allowed":
                    issues.append(
                        StreamIssue(
                            "error",
                            f"EXECUTE capability '{capability}' not allowed by strict "
                            "SyscallAllowlist",
                            idx,
                        )
                    )
            case Opcode.ASSERT | Opcode.RETRACT | Opcode.MERGE:
                if idx + 1 < n:
                    succs[idx] = [idx + 1]
                if "author" in params:
                    issues.append(
                        StreamIssue(
                            "error",
                            f"{ins.opcode} carries 'author'; the interpreter stamps it",
                            idx,
                        )
                    )
            case Opcode.QUERY:
                if idx + 1 < n:
                    succs[idx] = [idx + 1]
                if "scope_tenant" in params:
                    issues.append(
                        StreamIssue(
                            "error",
                            "QUERY carries 'scope_tenant'; the kernel stamps scope",
                            idx,
                        )
                    )
            case Opcode.WAIT:
                if idx + 1 < n:
                    succs[idx] = [idx + 1]
                has_event = bool(params.get("event_type") or params.get("event"))
                has_pattern = params.get("pattern") is not None
                condition = params.get("condition")
                has_condition = False
                if condition:
                    try:
                        HCIRNodeType(str(condition))
                        has_condition = True
                    except ValueError:
                        has_condition = False
                if not (has_event or has_pattern or has_condition):
                    issues.append(
                        StreamIssue(
                            "error",
                            "WAIT has none of 'event_type'/'pattern'/HCIRNodeType 'condition'",
                            idx,
                        )
                    )
            case _:
                if idx + 1 < n:
                    succs[idx] = [idx + 1]

    # Forward definite-assignment dataflow over the CFG (HB-001, HB-015).
    if n > 0:
        in_masks: list[int | None] = [None] * n
        in_masks[0] = param_mask
        queue: deque[int] = deque([0])
        in_queue: set[int] = {0}
        visits = 0

        while queue:
            visits += 1
            if visits > MAX_CFG_VISITS:
                issues.append(StreamIssue("error", "CFG verification work budget exceeded", -1))
                return issues
            cur = queue.popleft()
            in_queue.discard(cur)
            cur_in = in_masks[cur]
            if cur_in is None:
                continue
            out_mask = cur_in | _instruction_bind_mask(stream.instructions[cur])
            for nxt in succs[cur]:
                prev = in_masks[nxt]
                merged = out_mask if prev is None else (prev & out_mask)
                if prev is None or merged != prev:
                    in_masks[nxt] = merged
                    if nxt not in in_queue:
                        queue.append(nxt)
                        in_queue.add(nxt)

        for idx, ins in enumerate(stream.instructions):
            reach_mask = in_masks[idx]
            if reach_mask is None:
                continue
            if ins.opcode == Opcode.RETURN:
                raw_yield = ins.params.get("yield", ins.params.get("value"))
                yield_items = raw_yield if isinstance(raw_yield, (list, tuple)) else [raw_yield]
                for reg in yield_items:
                    if (
                        isinstance(reg, str)
                        and is_register_ref(reg)
                        and (reach_mask & _REG_BIT.get(reg, 0)) == 0
                    ):
                        issues.append(
                            StreamIssue(
                                "error",
                                f"RETURN yields register '{reg}' not definitely bound on all "
                                "reachable paths",
                                idx,
                            )
                        )
                continue
            if ins.opcode not in (Opcode.BRANCH, Opcode.EXECUTE, Opcode.CALL):
                continue
            read_regs = _collect_register_reads(ins.params, exclude_keys=_WRITE_AND_LABEL_KEYS)
            for reg in sorted(read_regs):
                if (reach_mask & _REG_BIT.get(reg, 0)) == 0:
                    issues.append(
                        StreamIssue(
                            "error",
                            f"{ins.opcode} reads register '{reg}' not definitely bound on all "
                            "reachable paths",
                            idx,
                        )
                    )
    return issues


def verify_stream_data(
    stream_data: Any, parameters: Sequence[Any] | None = None
) -> list[StreamIssue]:
    """Verify a serialized ``bytecode_stream`` (dict or InstructionStream)."""
    try:
        stream = (
            stream_data
            if isinstance(stream_data, InstructionStream)
            else InstructionStream.model_validate(stream_data)
        )
    except Exception as exc:
        return [StreamIssue("error", f"Invalid bytecode_stream: {exc}", -1)]
    return verify_stream(stream, parameters=parameters)


__all__ = ["StreamIssue", "verify_stream", "verify_stream_data"]

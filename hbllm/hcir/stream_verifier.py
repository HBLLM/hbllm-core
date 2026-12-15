"""Static verification of ISA v2 ``InstructionStream``s before they are committed.

Catches structurally invalid bytecode (unbound ``RETURN`` yields, dangling
``BRANCH`` targets, non-Layer-0 ``EXECUTE`` capabilities, bytecode-chosen
authors/tenants, and unresolvable ``WAIT``s) so malformed skills are rejected
by the verification pipeline instead of failing at execution time.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.interpreter import SyscallAllowlist
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.registers import (
    MAX_OPERAND_DEPTH,
    MAX_OPERAND_ITEMS,
    RegisterRef,
    VMRuntimeError,
    validate_operand_structure,
)

MAX_STREAM_INSTRUCTIONS = 1024
MAX_CFG_VISITS = 8192

_REG_BIT: dict[str, int] = {f"$r{i}": 1 << i for i in range(8)}
_REG_REF_PATTERN = re.compile(r"\$r[0-7]\b")
_WRITE_AND_LABEL_KEYS = frozenset({"bind", "bind_var", "bind_all", "target_label", "label"})
_BOUNDNESS_PROBE_CONDITIONS = frozenset({"if_empty", "if_not_empty", "if_true", "if_false"})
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


def _transfer_masks(ins: Instruction, def_mask: int, maybe_mask: int) -> tuple[int, int]:
    """Compute post-instruction ``(definitely_bound, maybe_bound)`` register bitmasks."""
    if ins.opcode not in _BINDING_OPCODES:
        return def_mask, maybe_mask
    params = ins.params
    if ins.opcode == Opcode.UNIFY:
        if params.get("pattern") is None:
            return def_mask, maybe_mask
        new_def, new_maybe = def_mask, maybe_mask
        spec = params.get("bind")
        if isinstance(spec, str) and spec in _REG_BIT:
            bit = _REG_BIT[spec]
            # Empty UNIFY match calls frame.registers.unset(bind), killing prior definiteness.
            new_def &= ~bit
            new_maybe |= bit
        elif isinstance(spec, Mapping):
            for target_reg in spec.values():
                if isinstance(target_reg, str) and target_reg in _REG_BIT:
                    new_maybe |= _REG_BIT[target_reg]
        spec_all = params.get("bind_all")
        if isinstance(spec_all, str) and spec_all in _REG_BIT:
            bit = _REG_BIT[spec_all]
            new_def |= bit
            new_maybe |= bit
        return new_def, new_maybe

    if ins.opcode == Opcode.QUERY:
        spec = params.get("bind")
        # sys_query passes a list (`matches`) to `_bind_output`; mapping `bind` cannot bind lists.
        if isinstance(spec, str) and spec in _REG_BIT:
            bit = _REG_BIT[spec]
            return def_mask | bit, maybe_mask | bit
        return def_mask, maybe_mask

    new_def, new_maybe = def_mask, maybe_mask
    spec = params.get("bind")
    if isinstance(spec, str) and spec in _REG_BIT:
        bit = _REG_BIT[spec]
        new_def |= bit
        new_maybe |= bit
    elif isinstance(spec, Mapping):
        # Dict bindings depend on runtime key presence and cannot be statically definite.
        for target_reg in spec.values():
            if isinstance(target_reg, str) and target_reg in _REG_BIT:
                new_maybe |= _REG_BIT[target_reg]
    return new_def, new_maybe


def _collect_register_reads(ins: Instruction) -> tuple[set[str], str | None]:
    """Iteratively extract `$r0..$r7` reads outside top-level destination/label keys."""
    top_skip = _WRITE_AND_LABEL_KEYS
    if ins.opcode == Opcode.BRANCH:
        cond = str(ins.params.get("condition", "unconditional"))
        if cond in _BOUNDNESS_PROBE_CONDITIONS:
            top_skip = _WRITE_AND_LABEL_KEYS | {"register"}

    reads: set[str] = set()
    stack: list[tuple[Any, int]] = [(ins.params, 0)]
    items_seen = 0

    while stack:
        node, depth = stack.pop()
        items_seen += 1
        if items_seen > MAX_OPERAND_ITEMS:
            return reads, f"Instruction operand item count exceeds bound {MAX_OPERAND_ITEMS}"
        if depth > MAX_OPERAND_DEPTH:
            return reads, f"Instruction operand nesting depth exceeds bound {MAX_OPERAND_DEPTH}"
        if isinstance(node, RegisterRef):
            reads.add(node.slot)
        elif isinstance(node, str):
            reads.update(_REG_REF_PATTERN.findall(node))
        elif isinstance(node, Mapping):
            if items_seen + len(node) > MAX_OPERAND_ITEMS:
                return reads, f"Instruction operand item count exceeds bound {MAX_OPERAND_ITEMS}"
            for key, val in node.items():
                if depth == 0 and isinstance(key, str) and key in top_skip:
                    try:
                        items_seen = validate_operand_structure(
                            val,
                            max_depth=MAX_OPERAND_DEPTH,
                            max_items=MAX_OPERAND_ITEMS,
                            initial_items=items_seen,
                            initial_depth=depth + 1,
                            context="Skipped instruction operand",
                        )
                    except VMRuntimeError as exc:
                        return reads, str(exc)
                    continue
                stack.append((val, depth + 1))
        elif isinstance(node, (list, tuple)):
            if items_seen + len(node) > MAX_OPERAND_ITEMS:
                return reads, f"Instruction operand item count exceeds bound {MAX_OPERAND_ITEMS}"
            for item in node:
                stack.append((item, depth + 1))
    return reads, None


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

    succs: list[list[tuple[int, str]]] = [[] for _ in range(n)]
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
                    next_list: list[tuple[int, str]] = []
                    if cond != "unconditional" and idx + 1 < n:
                        next_list.append((idx + 1, "fallthrough"))
                    if target_pc < n:
                        next_list.append((target_pc, "taken"))
                    succs[idx] = next_list
            case Opcode.EXECUTE:
                if idx + 1 < n:
                    succs[idx] = [(idx + 1, "seq")]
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
                    succs[idx] = [(idx + 1, "seq")]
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
                    succs[idx] = [(idx + 1, "seq")]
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
                    succs[idx] = [(idx + 1, "seq")]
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
                    succs[idx] = [(idx + 1, "seq")]

    # Forward definite-assignment `(def_mask, maybe_mask)` dataflow over the CFG (HB-001, HB-015).
    if n > 0:
        in_states: list[tuple[int, int] | None] = [None] * n
        in_states[0] = (param_mask, param_mask)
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
            cur_state = in_states[cur]
            if cur_state is None:
                continue
            cur_def, cur_maybe = cur_state
            ins_cur = stream.instructions[cur]
            out_def, out_maybe = _transfer_masks(ins_cur, cur_def, cur_maybe)

            for nxt, edge_kind in succs[cur]:
                edge_def, edge_maybe = out_def, out_maybe
                if ins_cur.opcode == Opcode.BRANCH:
                    cond = str(ins_cur.params.get("condition", "unconditional"))
                    probe_reg = ins_cur.params.get("register")
                    if isinstance(probe_reg, str) and probe_reg in _REG_BIT:
                        pbit = _REG_BIT[probe_reg]
                        if (cur_maybe & pbit) != 0:
                            if edge_kind == "fallthrough" and cond in ("if_empty", "if_false"):
                                edge_def |= pbit
                            elif edge_kind == "taken" and cond in ("if_not_empty", "if_true"):
                                edge_def |= pbit
                prev = in_states[nxt]
                if prev is None:
                    merged = (edge_def, edge_maybe)
                else:
                    merged = (prev[0] & edge_def, prev[1] | edge_maybe)
                if prev is None or merged != prev:
                    in_states[nxt] = merged
                    if nxt not in in_queue:
                        queue.append(nxt)
                        in_queue.add(nxt)

        for idx, ins in enumerate(stream.instructions):
            read_regs, bound_err = _collect_register_reads(ins)
            if bound_err is not None:
                issues.append(StreamIssue("error", bound_err, idx))
                continue
            reach_state = in_states[idx]
            if reach_state is None:
                continue
            reach_def, _ = reach_state
            for reg in sorted(read_regs):
                if (reach_def & _REG_BIT.get(reg, 0)) == 0:
                    verb = "yields" if ins.opcode == Opcode.RETURN else "reads"
                    issues.append(
                        StreamIssue(
                            "error",
                            f"{ins.opcode} {verb} register '{reg}' not definitely bound on all "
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

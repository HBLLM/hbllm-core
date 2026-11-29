"""Static verification of ISA v2 ``InstructionStream``s before they are committed.

Catches structurally invalid bytecode (unbound ``RETURN`` yields, dangling
``BRANCH`` targets, non-Layer-0 ``EXECUTE`` capabilities, bytecode-chosen
authors/tenants, and unresolvable ``WAIT``s) so malformed skills are rejected
by the verification pipeline instead of failing at execution time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.bytecode import InstructionStream, Opcode
from hbllm.hcir.interpreter import SyscallAllowlist
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.registers import is_register_ref


@dataclass(frozen=True)
class StreamIssue:
    """A single static-analysis finding on an instruction stream."""

    severity: str  # "error" | "warning"
    message: str
    instruction_index: int


def _bound_registers(stream: InstructionStream, upto: int) -> set[str]:
    bound: set[str] = set()
    for ins in stream.instructions[:upto]:
        for key in ("bind", "bind_all"):
            reg = ins.params.get(key)
            if isinstance(reg, str):
                bound.add(reg)
    return bound


def verify_stream(
    stream: InstructionStream,
    allowlist: SyscallAllowlist | None = None,
    parameters: Sequence[Any] | None = None,
) -> list[StreamIssue]:
    """Statically verify an ``InstructionStream``; returns issues (errors reject)."""
    allowlist = allowlist or SyscallAllowlist(strict=True)
    issues: list[StreamIssue] = []
    labels = {ins.label for ins in stream.instructions if ins.label}
    n = len(stream.instructions)
    # Declared parameters occupy the first parameter registers in the callee frame.
    param_regs = {f"$r{i}" for i in range(min(8, len(list(parameters or []))))}

    for idx, ins in enumerate(stream.instructions):
        params: dict[str, Any] = ins.params
        match ins.opcode:
            case Opcode.RETURN:
                bound = _bound_registers(stream, idx)
                for reg in params.get("yield", []) or []:
                    if (
                        isinstance(reg, str)
                        and is_register_ref(reg)
                        and reg not in bound
                        and reg not in param_regs
                    ):
                        issues.append(
                            StreamIssue(
                                "error",
                                f"RETURN yields register '{reg}' never bound by a prior "
                                "instruction's bind/bind_all",
                                idx,
                            )
                        )
            case Opcode.BRANCH:
                tlabel, tpc = params.get("target_label"), params.get("target_pc")
                if tlabel is not None:
                    if tlabel not in labels:
                        issues.append(
                            StreamIssue("error", f"BRANCH target_label '{tlabel}' not found", idx)
                        )
                elif tpc is not None:
                    try:
                        pc = int(tpc)
                    except (TypeError, ValueError):
                        pc = -1
                    if not (0 <= pc <= n):
                        issues.append(
                            StreamIssue("error", f"BRANCH target_pc {tpc!r} out of range", idx)
                        )
                else:
                    issues.append(
                        StreamIssue("error", "BRANCH missing 'target_label' and 'target_pc'", idx)
                    )
            case Opcode.EXECUTE:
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
                if "author" in params:
                    issues.append(
                        StreamIssue(
                            "error",
                            f"{ins.opcode} carries 'author'; the interpreter stamps it",
                            idx,
                        )
                    )
            case Opcode.QUERY:
                if "scope_tenant" in params:
                    issues.append(
                        StreamIssue(
                            "error",
                            "QUERY carries 'scope_tenant'; the kernel stamps scope",
                            idx,
                        )
                    )
            case Opcode.WAIT:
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
                pass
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

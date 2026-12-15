"""HCIR ISA v2 working-memory registers, symbolic variables, and bounded call frames."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field, field_validator

if TYPE_CHECKING:
    from hbllm.hcir.bytecode import InstructionStream

REGISTER_NAMES: frozenset[str] = frozenset(f"$r{i}" for i in range(8))
DEFAULT_SKIP_KEYS: frozenset[str] = frozenset(
    {"bind", "bind_var", "bind_all", "target_label", "register", "var"}
)
MAX_OPERAND_DEPTH: int = 64
MAX_OPERAND_ITEMS: int = 4096


class VMRuntimeError(RuntimeError):
    """Base error raised on ISA v2 VM invariant or termination violations."""


class VMFuelExhaustedError(VMRuntimeError):
    """Raised when an instruction stream exhausts its VM execution fuel budget."""


class VMCallDepthExceededError(VMRuntimeError):
    """Raised when nested CALL invocations exceed CallStack.max_depth."""


class VMCallCycleError(VMRuntimeError):
    """Raised when a CALL repeats the exact (callee, args, graph_version) signature."""


def normalize_var_name(name: str) -> str:
    """Return canonical `?name` form for a symbolic variable identifier."""
    stripped = name.strip()
    if not stripped:
        raise ValueError("Symbolic variable name must be non-empty")
    return stripped if stripped.startswith("?") else f"?{stripped}"


def is_register_ref(value: Any) -> bool:
    """Return True if *value* is a RegisterRef or a canonical `$r0`..`$r7` token."""
    return isinstance(value, RegisterRef) or (isinstance(value, str) and value in REGISTER_NAMES)


def is_symbolic_var(value: Any) -> bool:
    """Return True if *value* is a SymbolicVar or a `?name` symbolic variable token."""
    return isinstance(value, SymbolicVar) or (
        isinstance(value, str) and len(value) > 1 and value.startswith("?") and not value.isspace()
    )


class RegisterRef(BaseModel):
    """Reference to one of the 8 VM working-memory registers (`$r0`..`$r7`)."""

    slot: str

    @field_validator("slot")
    @classmethod
    def _validate_slot(cls, value: str) -> str:
        if value not in REGISTER_NAMES:
            raise ValueError(f"Invalid register slot {value!r}; expected one of $r0..$r7")
        return value


class SymbolicVar(BaseModel):
    """Symbolic pattern variable (`?name`) with optional node-type/trait guards."""

    name: str
    node_type: str | None = None
    traits: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return normalize_var_name(value)


class SymbolicParam(BaseModel):
    """Declared formal parameter for a homoiconic `SkillNode` or `ProcedureNode`."""

    name: str
    node_type: str | None = None
    role: str = ""
    required: bool = True
    default: Any = None


class RegisterFile:
    """Bounded 8-slot working-memory register file (`$r0`..`$r7`) per call frame."""

    def __init__(self, initial: Mapping[str, Any] | None = None) -> None:
        self._slots: dict[str, Any] = {f"$r{i}": None for i in range(8)}
        self._bound: set[str] = set()
        if initial:
            for slot, val in initial.items():
                self.set(slot, val)

    @staticmethod
    def _check_slot(slot: str) -> str:
        if slot not in REGISTER_NAMES:
            raise ValueError(f"Invalid register slot {slot!r}; expected $r0..$r7")
        return slot

    def is_bound(self, slot: str) -> bool:
        """Return True if *slot* has been explicitly assigned in this frame."""
        return self._check_slot(slot) in self._bound

    def get(self, slot: str, default: Any = None) -> Any:
        """Read *slot* (returning *default* when unbound)."""
        key = self._check_slot(slot)
        return self._slots[key] if key in self._bound else default

    def set(self, slot: str, value: Any) -> None:
        """Bind *slot* to *value* (preserving falsy values like 0, False, '', [])."""
        key = self._check_slot(slot)
        self._slots[key] = value
        self._bound.add(key)

    def unset(self, slot: str) -> None:
        """Clear binding for *slot*."""
        key = self._check_slot(slot)
        self._slots[key] = None
        self._bound.discard(key)

    def clear(self) -> None:
        """Reset all 8 register slots to unbound."""
        for key in self._slots:
            self._slots[key] = None
        self._bound.clear()

    def snapshot(self) -> dict[str, Any]:
        """Return currently bound register values keyed by canonical slot name."""
        return {slot: self._slots[slot] for slot in sorted(self._bound)}

    def to_dict(self) -> dict[str, Any]:
        """Return all 8 register slots in sorted order."""
        return {f"$r{i}": self._slots[f"$r{i}"] for i in range(8)}


def validate_operand_structure(
    value: Any,
    *,
    max_depth: int = MAX_OPERAND_DEPTH,
    max_items: int = MAX_OPERAND_ITEMS,
    initial_items: int = 0,
    initial_depth: int = 0,
    context: str = "Operand",
) -> int:
    """Iteratively validate container depth/item bounds with O(1) pre-allocation rejection."""
    items_seen = initial_items
    stack: list[tuple[Any, int]] = [(value, initial_depth)]
    while stack:
        node, depth = stack.pop()
        items_seen += 1
        if items_seen > max_items:
            raise VMRuntimeError(f"{context} exceeded max_items={max_items}")
        if depth > max_depth:
            raise VMRuntimeError(f"{context} nesting depth exceeded max_depth={max_depth}")
        if isinstance(node, Mapping):
            if items_seen + len(node) > max_items:
                raise VMRuntimeError(f"{context} exceeded max_items={max_items}")
            for val in node.values():
                stack.append((val, depth + 1))
        elif isinstance(node, (list, tuple)):
            if items_seen + len(node) > max_items:
                raise VMRuntimeError(f"{context} exceeded max_items={max_items}")
            for elem in node:
                stack.append((elem, depth + 1))
    return items_seen


def resolve_operands(
    value: Any,
    registers: RegisterFile,
    bindings: Mapping[str, Any] | None = None,
    *,
    preserve_unbound_vars: bool = False,
    skip_keys: frozenset[str] = DEFAULT_SKIP_KEYS,
    resolve_bound_var_dicts: bool = False,
    strict_registers: bool = False,
    max_depth: int = MAX_OPERAND_DEPTH,
    max_items: int = MAX_OPERAND_ITEMS,
) -> Any:
    """Iteratively substitute `$rN` and `?var` references without mutating inputs."""

    def _lookup_binding(var_ref: Any) -> tuple[bool, Any]:
        if bindings is None:
            return False, None
        vname = var_ref.name if isinstance(var_ref, SymbolicVar) else str(var_ref)
        if vname in bindings:
            return True, bindings[vname]
        bare = vname.lstrip("?")
        if bare in bindings:
            return True, bindings[bare]
        return False, None

    stack: list[tuple[str, Any]] = [("eval", (value, 0))]
    results: list[Any] = []
    items_seen = 0

    while stack:
        op, payload = stack.pop()
        if op == "eval":
            item, depth = payload
            items_seen += 1
            if items_seen > max_items:
                raise VMRuntimeError(f"Operand resolution exceeded max_items={max_items}")
            if depth > max_depth:
                raise VMRuntimeError(f"Operand nesting depth exceeded max_depth={max_depth}")
            if isinstance(item, RegisterRef):
                if strict_registers and not registers.is_bound(item.slot):
                    raise VMRuntimeError(f"Read of unbound register reference: {item.slot}")
                reg_val = registers.get(item.slot)
                items_seen = validate_operand_structure(
                    reg_val,
                    max_depth=max_depth,
                    max_items=max_items,
                    initial_items=items_seen - 1,
                    initial_depth=depth,
                    context="Resolved register operand",
                )
                results.append(reg_val)
            elif isinstance(item, str) and item in REGISTER_NAMES:
                if strict_registers and not registers.is_bound(item):
                    raise VMRuntimeError(f"Read of unbound register reference: {item}")
                reg_val = registers.get(item)
                items_seen = validate_operand_structure(
                    reg_val,
                    max_depth=max_depth,
                    max_items=max_items,
                    initial_items=items_seen - 1,
                    initial_depth=depth,
                    context="Resolved register operand",
                )
                results.append(reg_val)
            elif is_symbolic_var(item):
                found, bound_val = _lookup_binding(item)
                if found:
                    items_seen = validate_operand_structure(
                        bound_val,
                        max_depth=max_depth,
                        max_items=max_items,
                        initial_items=items_seen - 1,
                        initial_depth=depth,
                        context="Resolved binding operand",
                    )
                    results.append(bound_val)
                else:
                    results.append(item if preserve_unbound_vars else None)
            elif isinstance(item, dict):
                if items_seen + len(item) > max_items:
                    raise VMRuntimeError(f"Operand resolution exceeded max_items={max_items}")
                if resolve_bound_var_dicts and len(item) == 1 and "var" in item:
                    var_ref = item["var"]
                    if is_symbolic_var(var_ref):
                        found, bound_val = _lookup_binding(var_ref)
                        if found:
                            items_seen = validate_operand_structure(
                                bound_val,
                                max_depth=max_depth,
                                max_items=max_items,
                                initial_items=items_seen - 1,
                                initial_depth=depth,
                                context="Resolved binding operand",
                            )
                            results.append(bound_val)
                        else:
                            results.append({"var": var_ref})
                        continue
                keys_meta: list[tuple[Any, bool, Any]] = []
                eval_children: list[Any] = []
                for k, v in item.items():
                    if depth == 0 and isinstance(k, str) and k in skip_keys:
                        items_seen = validate_operand_structure(
                            v,
                            max_depth=max_depth,
                            max_items=max_items,
                            initial_items=items_seen,
                            initial_depth=depth + 1,
                            context="Skipped operand",
                        )
                        keys_meta.append((k, True, v))
                    else:
                        keys_meta.append((k, False, None))
                        eval_children.append(v)
                stack.append(("build_dict", keys_meta))
                for child in reversed(eval_children):
                    stack.append(("eval", (child, depth + 1)))
            elif isinstance(item, list):
                n_children = len(item)
                if items_seen + n_children > max_items:
                    raise VMRuntimeError(f"Operand resolution exceeded max_items={max_items}")
                stack.append(("build_list", n_children))
                for child in reversed(item):
                    stack.append(("eval", (child, depth + 1)))
            elif isinstance(item, tuple):
                n_children = len(item)
                if items_seen + n_children > max_items:
                    raise VMRuntimeError(f"Operand resolution exceeded max_items={max_items}")
                stack.append(("build_tuple", n_children))
                for child in reversed(item):
                    stack.append(("eval", (child, depth + 1)))
            else:
                results.append(item)
        elif op == "build_list":
            n_children = payload
            if n_children == 0:
                results.append([])
            else:
                vals = results[-n_children:]
                del results[-n_children:]
                results.append(vals)
        elif op == "build_tuple":
            n_children = payload
            if n_children == 0:
                results.append(())
            else:
                vals = results[-n_children:]
                del results[-n_children:]
                results.append(tuple(vals))
        elif op == "build_dict":
            keys_meta = payload
            n_eval = sum(1 for _, is_skip, _ in keys_meta if not is_skip)
            if n_eval == 0:
                eval_vals: list[Any] = []
            else:
                eval_vals = results[-n_eval:]
                del results[-n_eval:]
            ev_iter = iter(eval_vals)
            out_dict: dict[Any, Any] = {}
            for k, is_skip, raw_v in keys_meta:
                out_dict[k] = raw_v if is_skip else next(ev_iter)
            results.append(out_dict)

    return results[0]


@dataclass
class CallFrame:
    """Single activation record on the HCIR ISA v2 call stack."""

    callee_id: str
    stream: InstructionStream
    pc: int = 0
    registers: RegisterFile = field(default_factory=RegisterFile)
    bindings: dict[str, Any] = field(default_factory=dict)
    return_bind: str | dict[str, str] | None = None
    branch_name: str | None = None
    call_signature: tuple[str, str, int] = ("", "", 0)
    label_index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.label_index:
            index: dict[str, int] = {}
            for idx, ins in enumerate(self.stream.instructions):
                if ins.label:
                    if ins.label in index:
                        raise ValueError(
                            f"Duplicate branch label '{ins.label}' in InstructionStream"
                        )
                    index[ins.label] = idx
            self.label_index = index


class CallStack:
    """Bounded VM call stack enforcing `max_depth`, cycle detection, and fuel budget."""

    def __init__(self, max_depth: int = 16, max_fuel: int = 1024) -> None:
        if max_depth < 1 or max_fuel < 1:
            raise ValueError("max_depth and max_fuel must be >= 1")
        self.max_depth, self.max_fuel, self.fuel_remaining = max_depth, max_fuel, max_fuel
        self._frames: list[CallFrame] = []

    @property
    def depth(self) -> int:
        return len(self._frames)

    @property
    def is_empty(self) -> bool:
        return not self._frames

    @property
    def current(self) -> CallFrame:
        if not self._frames:
            raise VMRuntimeError("CallStack is empty")
        return self._frames[-1]

    def consume_fuel(self, cost: int = 1) -> None:
        """Consume at least 1 fuel unit per instruction; fail deterministically on 0."""
        step_cost = max(1, int(cost))
        if self.fuel_remaining < step_cost:
            raise VMFuelExhaustedError(f"VM fuel exhausted (remaining={self.fuel_remaining})")
        self.fuel_remaining -= step_cost

    def push(self, frame: CallFrame) -> None:
        """Push an activation frame after validating depth and zero-progress cycle guards."""
        if len(self._frames) >= self.max_depth:
            raise VMCallDepthExceededError(f"CallStack max_depth={self.max_depth} exceeded")
        if frame.callee_id and frame.call_signature[0]:
            for active in self._frames:
                if active.call_signature == frame.call_signature:
                    raise VMCallCycleError(f"Non-progressive call cycle for '{frame.callee_id}'")
        self._frames.append(frame)

    def pop(self) -> CallFrame:
        """Pop and return the active top frame."""
        if not self._frames:
            raise VMRuntimeError("Cannot pop from empty CallStack")
        return self._frames.pop()

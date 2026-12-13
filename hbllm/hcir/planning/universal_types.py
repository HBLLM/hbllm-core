"""Core data types, VM execution bridge, and stream compiler for UniversalSymbolicPlanner."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import hashlib
import json
import logging
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as dc_replace
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import (
    ActionNode,
    GoalNode,
    LearnedRuleNode,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.types import Provenance

logger = logging.getLogger(__name__)

_EXECUTOR: concurrent.futures.ThreadPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()
_THREAD_LOOP = threading.local()
_WORKER_LOOPS: list[asyncio.AbstractEventLoop] = []


def _shutdown_worker_executor() -> None:
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        ex = _EXECUTOR
        _EXECUTOR = None
        loops = list(_WORKER_LOOPS)
        _WORKER_LOOPS.clear()
    if ex is not None:
        ex.shutdown(wait=False)
    for lp in loops:
        if not lp.is_closed() and not lp.is_running():
            lp.close()


def _get_worker_executor() -> concurrent.futures.ThreadPoolExecutor:
    """Lazily create a bounded worker executor pool for synchronous VM execution."""
    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = concurrent.futures.ThreadPoolExecutor(
                max_workers=4,
                thread_name_prefix="hcir-vm-worker",
            )
            atexit.register(_shutdown_worker_executor)
        return _EXECUTOR


def _run_coro_on_worker(coro_fn: Any) -> Any:
    """Reuse one persistent asyncio event loop per worker thread to avoid per-step loop churn."""
    loop = getattr(_THREAD_LOOP, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _THREAD_LOOP.loop = loop
        with _EXECUTOR_LOCK:
            _WORKER_LOOPS.append(loop)
    return loop.run_until_complete(coro_fn())


def _run_vm_stream_raw_sync(
    stream: InstructionStream,
    *,
    workspace: Any | None = None,
    services: Any | None = None,
    initial_registers: Mapping[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> Any:
    """Execute an `InstructionStream` on the Layer-0 `HCIRInterpreter` VM with cancellation."""
    if workspace is None or services is None:
        return None
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    is_tiered = isinstance(workspace, TieredWorkspace)
    ws = workspace.working_state if is_tiered else workspace
    interp_services = services
    if is_tiered and getattr(services, "tiered_workspace", None) is None:
        try:
            interp_services = dc_replace(services, tiered_workspace=workspace)
        except Exception:
            interp_services = services
    interp = HCIRInterpreter(workspace=ws, services=interp_services)
    eff_timeout = max(0.01, float(timeout_s))
    deadline = time.monotonic() + eff_timeout
    cancel_event = threading.Event()
    state_lock = threading.Lock()
    active_task: dict[str, Any] = {"loop": None, "task": None}

    async def _run() -> Any:
        if cancel_event.is_set():
            return None
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        with state_lock:
            active_task["loop"] = loop
            active_task["task"] = task
        return await asyncio.wait_for(
            interp.execute(
                stream,
                initial_registers=initial_registers,
                deadline_monotonic=deadline,
                cancel_event=cancel_event,
            ),
            timeout=max(0.01, deadline - time.monotonic()),
        )

    future = _get_worker_executor().submit(_run_coro_on_worker, _run)
    try:
        return future.result(timeout=eff_timeout + 0.1)
    except (TimeoutError, concurrent.futures.TimeoutError):
        cancel_event.set()
        future.cancel()
        with state_lock:
            loop = active_task.get("loop")
            task = active_task.get("task")
        if loop is not None and task is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError as cancel_exc:
                logger.debug("Worker loop already stopped during cancellation: %s", cancel_exc)
        quiescent = False
        try:
            future.result(timeout=0.5)
            quiescent = True
        except concurrent.futures.CancelledError:
            quiescent = True
        except BaseException as wait_exc:
            if future.done():
                quiescent = True
            logger.debug("Timed-out VM worker task exited with: %s", type(wait_exc).__name__)
        if not quiescent:
            raise TimeoutError(
                f"VM synchronous stream timed out after {eff_timeout:.2f}s "
                "(indeterminate: worker not quiescent, late commits fenced)"
            ) from None
        raise TimeoutError(f"VM synchronous stream timed out after {eff_timeout:.2f}s") from None


def execute_instruction_stream_sync(
    stream: InstructionStream,
    *,
    workspace: Any | None = None,
    services: Any | None = None,
    initial_registers: Mapping[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any] | None:
    """Execute an `InstructionStream` on the Layer-0 `HCIRInterpreter` VM synchronously."""
    res = _run_vm_stream_raw_sync(
        stream,
        workspace=workspace,
        services=services,
        initial_registers=initial_registers,
        timeout_s=timeout_s,
    )
    if res is None or not getattr(res, "success", False):
        return None
    events = getattr(res, "events", None) or ()
    for evt in events:
        if isinstance(evt, Mapping):
            ret = evt.get("return_value")
            if isinstance(ret, list) and ret and isinstance(ret[0], Mapping):
                return dict(ret[0])
            if isinstance(ret, Mapping):
                return dict(ret)
    return None


def execute_skill_stream_dispatches_sync(
    stream: InstructionStream,
    *,
    workspace: Any | None = None,
    services: Any | None = None,
    initial_registers: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Run a hierarchical `InstructionStream` in VM and collect ordered motor dispatches."""
    res = _run_vm_stream_raw_sync(
        stream, workspace=workspace, services=services, initial_registers=initial_registers
    )
    if res is None or not getattr(res, "success", False):
        return [], None
    dispatches: list[dict[str, Any]] = []
    ret_val: dict[str, Any] | None = None
    for evt in getattr(res, "events", None) or ():
        if not isinstance(evt, Mapping):
            continue
        raw_ret = evt.get("return_value")
        if isinstance(raw_ret, list) and raw_ret and isinstance(raw_ret[0], Mapping):
            ret_val = dict(raw_ret[0])
        elif isinstance(raw_ret, Mapping):
            ret_val = dict(raw_ret)
        for item in evt.get("results") or ():
            if not isinstance(item, Mapping):
                continue
            cap = str(item.get("capability") or "")
            inner = item.get("result")
            if cap.startswith("motor.") and isinstance(inner, Mapping) and "action_id" in inner:
                raw_p = inner.get("action_params")
                if not isinstance(raw_p, Mapping):
                    raw_p = inner.get("params")
                dispatches.append(
                    {
                        "action_id": inner["action_id"],
                        "params": dict(raw_p) if isinstance(raw_p, Mapping) and raw_p else None,
                        "capability": cap,
                    }
                )
    return dispatches, ret_val


_MAX_EXPERIENCE_RECORDS = 4096
_MAX_TRANSITIONS = 4096
_MAX_FAILED_PREFIXES = 2048
_MAX_SKILLS = 512
_MAX_RULES = 1024


def canonical_state_signature(facts: Mapping[str, Any] | None) -> bytes:
    """Compute a deterministic compact signature for any symbolic state mapping."""
    if not facts:
        return hashlib.blake2b(b"{}", digest_size=12).digest()
    payload = json.dumps(facts, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=12).digest()


def canonical_param_key(params: Mapping[str, Any] | None) -> str:
    """Normalize arbitrary action parameters into a deterministic hashable key."""
    if not params:
        return ""
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


def compute_fact_diff(
    prev_facts: Mapping[str, Any],
    curr_facts: Mapping[str, Any],
) -> tuple[dict[str, tuple[Any, Any]], int]:
    """Return `(changed_key -> (old_val, new_val), changed_count)` between symbolic states."""
    deltas: dict[str, tuple[Any, Any]] = {}
    all_keys = set(prev_facts.keys()) | set(curr_facts.keys())
    for k in all_keys:
        v_prev = prev_facts.get(k, "__MISSING__")
        v_curr = curr_facts.get(k, "__MISSING__")
        if v_prev != v_curr:
            deltas[str(k)] = (v_prev, v_curr)
    return deltas, len(deltas)


@dataclass(frozen=True)
class ActionSchema:
    """Domain-agnostic declaration of an executable agent action."""

    action_id: str | int
    name: str = ""
    action_type: str = "execute"
    params_schema: dict[str, Any] = field(default_factory=dict)
    preconditions: dict[str, Any] = field(default_factory=dict)
    cost: float = 1.0
    tags: tuple[str, ...] = ()

    @classmethod
    def from_action_node(cls, node: ActionNode) -> ActionSchema:
        """Lift an HCIR `ActionNode` into a planner `ActionSchema`."""
        props = node.properties or {}
        raw_id = props.get("action_id", node.id)
        return cls(
            action_id=raw_id,
            name=node.intent or node.action_type or str(raw_id),
            action_type=node.action_type or "execute",
            params_schema=dict(node.parameters or {}),
            preconditions=dict(props.get("preconditions", {})),
            cost=float(node.estimated_cost or 1.0),
            tags=tuple(node.tags or ()),
        )

    def to_action_node(self) -> ActionNode:
        """Serialize schema into a canonical HCIR `ActionNode`."""
        return ActionNode(
            id=f"action_{self.action_id}",
            intent=self.name or str(self.action_id),
            action_type=self.action_type,
            estimated_cost=int(max(1, round(self.cost))),
            parameters=dict(self.params_schema),
            properties={
                "action_id": self.action_id,
                "preconditions": dict(self.preconditions),
            },
            tags=list(self.tags),
        )


@dataclass(frozen=True)
class GoalSpec:
    """Declarative domain-blind symbolic goal condition."""

    goal_id: str
    target_facts: dict[str, Any] = field(default_factory=dict)
    absent_keys: tuple[str, ...] = ()
    weight: float = 1.0
    description: str = ""

    def evaluate_distance(self, facts: Mapping[str, Any]) -> float:
        """Return `0.0` when all goal conditions hold; positive distance otherwise."""
        dist = 0.0
        for key, desired in self.target_facts.items():
            actual = facts.get(key)
            if actual != desired:
                if (
                    isinstance(desired, (int, float))
                    and not isinstance(desired, bool)
                    and isinstance(actual, (int, float))
                    and not isinstance(actual, bool)
                ):
                    dist += min(5.0, abs(float(desired) - float(actual)))
                else:
                    dist += 1.0
        for key in self.absent_keys:
            if key in facts and facts[key] not in (None, False, 0, ""):
                dist += 1.0
        return dist * self.weight

    def is_satisfied(self, facts: Mapping[str, Any]) -> bool:
        return self.evaluate_distance(facts) <= 1e-9

    @classmethod
    def from_goal_node(cls, node: GoalNode) -> GoalSpec | None:
        props = node.properties or {}
        target_facts = props.get("target_facts")
        absent_keys = props.get("absent_keys", ())
        if not isinstance(target_facts, dict) and not absent_keys:
            return None
        return cls(
            goal_id=str(node.id),
            target_facts=dict(target_facts or {}),
            absent_keys=tuple(str(k) for k in absent_keys),
            weight=float(props.get("weight", max(0.1, float(node.priority)))),
            description=node.description,
        )


@dataclass
class SymbolicObservation:
    """Normalized observation consumed by Core from any connected adapter/agent."""

    facts: dict[str, Any]
    available_actions: tuple[ActionSchema | str | int, ...] = ()
    candidate_bindings: tuple[tuple[str | int, dict[str, Any] | None], ...] = ()
    goals: tuple[GoalSpec, ...] = ()
    goal_distance: float | None = None
    state_signature: bytes | None = None
    context_id: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)
    actuators: tuple[Any, ...] = ()

    def resolved_signature(self) -> bytes:
        if self.state_signature is not None:
            return self.state_signature
        return canonical_state_signature(self.facts)

    def resolved_action_ids(self) -> list[str | int]:
        ids: list[str | int] = []
        seen: set[str | int] = set()
        for act in self.available_actions:
            aid = act.action_id if isinstance(act, ActionSchema) else act
            if aid not in seen:
                seen.add(aid)
                ids.append(aid)
        return ids


@dataclass
class ExperienceRecord:
    """Empirical outcomes for `(state_sig, action_id, param_key)` across attempts."""

    attempts: int = 0
    noop_count: int = 0
    mutation_count: int = 0
    fatal_count: int = 0
    success_count: int = 0

    @property
    def is_proven_dead_end(self) -> bool:
        """True if this exact `(state, action, params)` proved fatal or zero-effect."""
        if self.success_count > 0:
            return False
        if self.fatal_count > 0:
            return True
        return self.noop_count >= 1 and self.mutation_count == 0


@dataclass(frozen=True)
class TransitionEdge:
    """Empirical edge in the domain-blind state transition graph."""

    next_sig: bytes
    changed_count: int
    is_failure: bool
    is_success: bool


def _is_wildcard_pattern(val: Any) -> bool:
    return isinstance(val, str) and (val == "*" or val.startswith("?"))


@dataclass
class SymbolicTransitionRule:
    """Bottom-up induced rule mapping `(action_id, preconditions) -> fact_deltas`."""

    rule_id: str
    action_id: str | int
    param_pattern: dict[str, Any] = field(default_factory=dict)
    preconditions: dict[str, Any] = field(default_factory=dict)
    effects: dict[str, Any] = field(default_factory=dict)  # key -> desired/observed value
    delta_effects: dict[str, float] = field(default_factory=dict)  # key -> numeric delta
    occurrences: int = 1
    contradictions: int = 0

    @property
    def confidence(self) -> float:
        return (self.occurrences + 1.0) / (self.occurrences + self.contradictions + 2.0)

    def matches(self, facts: Mapping[str, Any]) -> bool:
        for k, v in self.preconditions.items():
            if _is_wildcard_pattern(v):
                if k not in facts or facts[k] is None:
                    return False
            elif facts.get(k) != v:
                return False
        return True

    def apply_to_facts(self, facts: Mapping[str, Any]) -> dict[str, Any] | None:
        if not self.matches(facts) or (not self.effects and not self.delta_effects):
            return None
        out = dict(facts)
        changed = False
        for k, val in self.effects.items():
            if val == "__MISSING__":
                if k in out:
                    out.pop(k, None)
                    changed = True
            elif out.get(k) != val:
                out[k] = val
                changed = True
        for k, dv in self.delta_effects.items():
            cur_v = out.get(k)
            if isinstance(cur_v, (int, float)) and not isinstance(cur_v, bool) and abs(dv) > 1e-9:
                nxt_v = round(float(cur_v) + float(dv), 4)
                if isinstance(cur_v, int) and abs(dv - round(dv)) < 1e-6:
                    out[k] = int(round(nxt_v))
                else:
                    out[k] = nxt_v
                changed = True
        return out if changed else None

    def to_learned_rule_node(self) -> LearnedRuleNode:
        return LearnedRuleNode(
            id=f"learned_rule_{self.rule_id}",
            condition=f"action={self.action_id}&pre={self.preconditions}",
            prediction=f"effects={self.effects}&delta={self.delta_effects}",
            confidence=self.confidence,
            source_error_count=self.occurrences,
            domain="universal_symbolic_planner",
            parameters=[{"name": k, "value": v} for k, v in self.param_pattern.items()],
            properties={
                "rule_id": self.rule_id,
                "action_id": self.action_id,
                "param_pattern": dict(self.param_pattern),
                "preconditions": dict(self.preconditions),
                "effects": dict(self.effects),
                "delta_effects": dict(self.delta_effects),
                "occurrences": self.occurrences,
                "contradictions": self.contradictions,
            },
        )

    @classmethod
    def from_learned_rule_node(cls, node: LearnedRuleNode) -> SymbolicTransitionRule | None:
        if node.domain != "universal_symbolic_planner":
            return None
        props = node.properties or {}
        rule_id = str(props.get("rule_id") or "").strip()
        if not rule_id or "action_id" not in props:
            return None
        raw_deltas = props.get("delta_effects") or {}
        delta_effects = (
            {str(k): float(v) for k, v in raw_deltas.items()}
            if isinstance(raw_deltas, Mapping)
            else {}
        )
        return cls(
            rule_id=rule_id,
            action_id=props["action_id"],
            param_pattern=dict(props.get("param_pattern") or {}),
            preconditions=dict(props.get("preconditions") or {}),
            effects=dict(props.get("effects") or {}),
            delta_effects=delta_effects,
            occurrences=int(props.get("occurrences", 1)),
            contradictions=int(props.get("contradictions", 0)),
        )


@dataclass
class PlannedStep:
    """Single domain-blind instruction step inside a `PlannedExecution`."""

    action_id: str | int
    params: dict[str, Any] | None = None
    rule_id: str = "symbolic_step"
    expected_effects: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlannedExecution:
    """Multi-step plan and executable ISA v2 `InstructionStream` emitted to the agent."""

    steps: list[PlannedStep]
    goal_id: str
    instruction_stream: InstructionStream
    branch: str = "universal_symbolic_plan"
    source_skill_id: str | None = None
    confidence: float = 0.85

    def to_skill_node(
        self, skill_id: str | None = None, existing_skills: Sequence[SkillNode] = ()
    ) -> SkillNode:
        """Promote this plan into an executable homoiconic `SkillNode`."""
        stream = self.instruction_stream
        if existing_skills:
            from hbllm.hcir.skills.library_learner import rewrite_stream_with_library

            stream = rewrite_stream_with_library(stream, existing_skills)
        steps_seq = [
            {
                "action_id": s.action_id,
                "params": dict(s.params) if s.params else None,
                "expected_effects": dict(s.expected_effects),
            }
            for s in self.steps
        ]
        sid = skill_id or self.source_skill_id
        if not sid:
            digest = hashlib.blake2b(repr(steps_seq).encode("utf-8"), digest_size=6).hexdigest()
            sid = f"skill_plan_{digest}"
        return SkillNode(
            id=sid,
            skill_name=f"plan_{self.goal_id}",
            description=f"Universal {len(self.steps)}-step symbolic skill toward {self.goal_id}",
            parameters=[{"name": "?params", "type": "dict"}],
            precondition_pattern={"goal_id": self.goal_id, "step_count": len(self.steps)},
            postcondition_pattern={"intent": self.goal_id, "goal_satisfied": True},
            bytecode_stream=stream.model_dump(),
            alpha_success=2.0,
            beta_failure=1.0,
            success_rate=max(0.5, min(0.99, self.confidence)),
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=Provenance(created_by="universal_symbolic_planner"),
            properties={"sequence": steps_seq, "goal_id": self.goal_id},
            tags=["universal_skill", "multi_step_skill"],
        )


def compile_symbolic_plan_to_stream(
    steps: Sequence[PlannedStep],
    *,
    goal_id: str,
    author: str = "universal_symbolic_planner",
    atomic_skill_ids: Sequence[str | None] | None = None,
) -> InstructionStream:
    """Compile a multi-step symbolic plan into an executable ISA v2 `InstructionStream`."""
    instructions: list[Instruction] = []
    if steps:
        instructions.append(
            Instruction(
                opcode=Opcode.UNIFY,
                params={"pattern": {"id": f"learned_rule_{steps[0].rule_id}"}, "bind": "$r0"},
                cost_estimate=1,
            )
        )
    for idx, step in enumerate(steps):
        atom_id = (
            atomic_skill_ids[idx]
            if atomic_skill_ids is not None and idx < len(atomic_skill_ids)
            else None
        )
        step_params = dict(step.params) if step.params else {}
        if atom_id is not None:
            instructions.append(
                Instruction(
                    opcode=Opcode.CALL,
                    params={
                        "skill_id": atom_id,
                        "args": {
                            "action_id": step.action_id,
                            "action_params": step_params,
                            **step_params,
                        },
                        "bind": "$r1",
                    },
                    cost_estimate=max(1, len(steps) - idx),
                )
            )
        else:
            instructions.append(
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={
                        "capability": "motor.interact",
                        "params": {
                            "step_index": idx,
                            "action_id": step.action_id,
                            "action_params": step_params,
                        },
                        "bind": "$r1",
                    },
                    cost_estimate=max(1, len(steps) - idx),
                )
            )
    instructions.append(
        Instruction(
            opcode=Opcode.ASSERT,
            params={
                "node_data": {
                    "id": f"symbolic_plan_{goal_id}",
                    "node_type": "belief",
                    "claim": f"Synthesized {len(steps)}-step plan toward {goal_id}",
                    "properties": {"goal_id": goal_id, "step_count": len(steps)},
                },
                "bind": "$r2",
            },
            cost_estimate=1,
        )
    )
    instructions.append(
        Instruction(
            opcode=Opcode.RETURN,
            params={
                "yield": [
                    {
                        "action_id": steps[0].action_id if steps else None,
                        "params": dict(steps[0].params) if (steps and steps[0].params) else None,
                        "step_count": len(steps),
                    }
                ]
            },
            cost_estimate=0,
        )
    )
    return InstructionStream(
        author=author,
        description=f"Universal {len(steps)}-step plan toward {goal_id}",
        instructions=instructions,
    )

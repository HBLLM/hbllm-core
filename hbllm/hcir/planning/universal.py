"""Domain-Blind Universal Symbolic Planner & Bottom-Up Skill Synthesis.

Operates strictly over abstract symbolic states (``facts: dict[str, Any]``),
available action schemas (``ActionSchema``), goal specifications (``GoalSpec``),
and empirical outcome signals. Contains zero assumptions about grids, pixels,
backgrounds, walkable paths, barriers, or spatial coordinates.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import heapq
import json
import math
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import (
    ActionNode,
    BeliefNode,
    ConstraintNode,
    GoalNode,
    LearnedRuleNode,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.planning.belief_tree import BeliefTreePlanner
from hbllm.hcir.planning.general_mpc import GeneralMPCPlanner
from hbllm.hcir.planning.hierarchical import HierarchicalPlannerCoordinator
from hbllm.hcir.planning.resource_scheduler import TemporalResourceScheduler
from hbllm.hcir.planning.spatiotemporal import (
    ContinuousControlSynthesizer,
    DynamicEntityTracker,
    SE2KinematicModel,
    extract_continuous_pose,
)
from hbllm.hcir.planning.stabilization_ilqr import (
    IterativeLQRPlanner,
    extract_se3_pose,
    prefers_ilqr_stabilization,
)
from hbllm.hcir.planning.tamp_rrt import BilevelTAMPPlanner, ContinuousWorkspaceGeometry
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance

_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1)
_THREAD_LOOP = threading.local()


def _run_coro_on_worker(coro_fn: Any) -> Any:
    """Reuse one persistent asyncio event loop per worker thread to avoid per-step loop churn."""
    loop = getattr(_THREAD_LOOP, "loop", None)
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        _THREAD_LOOP.loop = loop
    return loop.run_until_complete(coro_fn())


def execute_instruction_stream_sync(
    stream: InstructionStream,
    *,
    workspace: Any | None = None,
    services: Any | None = None,
    initial_registers: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Execute an `InstructionStream` on the Layer-0 `HCIRInterpreter` VM synchronously."""
    if workspace is None or services is None:
        return None
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    ws = workspace.working_state if isinstance(workspace, TieredWorkspace) else workspace
    interp = HCIRInterpreter(workspace=ws, services=services)

    async def _run() -> Any:
        return await interp.execute(stream, initial_registers=initial_registers)

    res = _EXECUTOR.submit(_run_coro_on_worker, _run).result(timeout=5.0)

    events = getattr(res, "events", None) or ()
    for evt in events:
        if isinstance(evt, Mapping):
            ret = evt.get("return_value")
            if isinstance(ret, list) and ret and isinstance(ret[0], Mapping):
                return dict(ret[0])
            if isinstance(ret, Mapping):
                return dict(ret)
    return None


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

    def to_skill_node(self, skill_id: str | None = None) -> SkillNode:
        """Promote this plan into an executable homoiconic `SkillNode`."""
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
            bytecode_stream=self.instruction_stream.model_dump(),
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
        instructions.append(
            Instruction(
                opcode=Opcode.EXECUTE,
                params={
                    "capability": "motor.interact",
                    "params": {
                        "step_index": idx,
                        "action_id": step.action_id,
                        "action_params": dict(step.params) if step.params else {},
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


class UniversalSymbolicPlanner:
    """Task- and agent-agnostic bottom-up skill learner & multi-step symbolic planner."""

    def __init__(self) -> None:
        self.action_schemas: dict[str | int, ActionSchema] = {}
        self.rules: dict[str, SymbolicTransitionRule] = {}
        self.consolidated_skills: dict[str, SkillNode] = {}
        self.goals: dict[str, GoalSpec] = {}
        self.seeded_memories: dict[str, str] = {}
        self.memory_beliefs: dict[str, BeliefNode] = {}
        self.memory_constraints: dict[str, ConstraintNode] = {}
        self.experience_ledger: dict[tuple[bytes, str | int, str], ExperienceRecord] = {}
        self.transition_graph: dict[bytes, dict[tuple[str | int, str], TransitionEdge]] = {}
        self._param_registry: dict[str, dict[str, Any] | None] = {"": None}
        self.episode_trajectory: list[
            tuple[bytes, str | int, str, bytes, int, float, dict[str, Any]]
        ] = []
        self.failed_prefixes: set[tuple[bytes, tuple[tuple[str | int, str], ...]]] = set()
        self.active_skill_id: str | None = None
        self.active_plan_queue: deque[PlannedStep] = deque()
        self.subgoal_stack: list[GoalSpec] = []
        self._best_goal_dist: float = float("inf")
        self._prev_goal_dist: float = float("inf")
        self._action_progress_bias: dict[tuple[str | int, str], float] = {}
        self._state_visit_counts: dict[bytes, int] = {}
        self._steps_without_progress: int = 0
        self.conflict_level: float = 0.0
        self.replan_count: int = 0
        self._pending_expected_effects: dict[str, Any] = {}
        # Empirically calibrated domain-blind kinematics, affordances & constraints
        self._motion_vectors: dict[tuple[str | int, str], tuple[int, int]] = {}
        self._metric_vectors: dict[tuple[str | int, str], tuple[float, float]] = {}
        self._non_motion_actions: set[tuple[str | int, str]] = set()
        self._zero_motion_trials: dict[tuple[str | int, str], int] = {}
        self._coupled_features: set[int] = set()
        self._fatal_features: set[int] = set()
        self._terminal_success_features: set[int] = set()
        self._fatal_shapes: set[tuple[int, int]] = set()
        self._terminal_success_shapes: set[tuple[int, int]] = set()
        self._fatal_positions: set[tuple[int, int]] = set()
        self._probed_entity_actions: dict[
            tuple[tuple[int, int], int], set[tuple[str | int, str]]
        ] = {}
        self._probed_feature_actions: dict[int, set[tuple[str | int, str]]] = {}
        self._entity_probe_done: set[tuple[tuple[int, int], int]] = set()
        self._step_blocked_targets: set[tuple[tuple[int, int], int]] = set()
        self._dir_blocked_targets: set[tuple[tuple[int, int], int, tuple[int, int]]] = set()
        self._coupled_unsolvable: set[tuple[int, int, int, int, tuple[int, int]]] = set()
        self._separated_features: set[int] = set()
        self._last_sep_count: int | None = None
        self._last_non_ego_sig: tuple[Any, ...] | None = None
        self._metric_step_blocked: dict[tuple[float, float], set[tuple[str | int, str]]] = {}
        self._synced_op_versions: dict[tuple[int, str], str] = {}
        self._entity_tracker = DynamicEntityTracker()
        self._se2_model = SE2KinematicModel()
        self._continuous_ctrl = ContinuousControlSynthesizer()
        self._general_mpc = GeneralMPCPlanner()
        self._ilqr_planner = IterativeLQRPlanner()
        self._belief_tree = BeliefTreePlanner()
        self._tamp_planner = BilevelTAMPPlanner()
        self._scheduler = TemporalResourceScheduler()
        self._hierarchical = HierarchicalPlannerCoordinator()
        self._actuator_bounds: dict[str | int, dict[str, tuple[float, float]]] = {}
        self._inert_param_vecs: dict[str | int, deque[dict[str, float]]] = {}
        # Domain-blind attribute-class affordance generalization: (action_id, attr_sig) -> [attempts, mutations, goal_delta_sum]
        self._lifted_class_stats: dict[tuple[str | int, bytes], list[float]] = {}

    def set_multi_agent_blackboard(self, blackboard: Any | None) -> None:
        """Attach a shared multi-agent blackboard so peer engines coordinate intents."""
        self._hierarchical.set_multi_agent_blackboard(blackboard)

    @staticmethod
    def _resolve_graph_workspace(workspace: Any | None) -> Any | None:
        if workspace is None:
            return None
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        return workspace.brain if isinstance(workspace, TieredWorkspace) else workspace

    @staticmethod
    def _failed_prefix_to_node(
        state_sig: bytes,
        seq: tuple[tuple[str | int, str], ...],
    ) -> ConstraintNode:
        digest = hashlib.blake2b(state_sig + repr(seq).encode("utf-8"), digest_size=8).hexdigest()
        return ConstraintNode(
            id=f"mem_fail_{digest}",
            name="failed_prefix_constraint",
            constraint_type="failed_prefix",
            target=state_sig.hex(),
            enforcement="HARD",
            properties={
                "state_hex": state_sig.hex(),
                "seq": [[aid, pkey] for aid, pkey in seq],
            },
            tags=["universal_memory", "failed_prefix"],
        )

    def _edge_to_belief_node(
        self,
        prev_sig: bytes,
        action_id: str | int,
        pkey: str,
        edge: TransitionEdge,
    ) -> BeliefNode:
        digest = hashlib.blake2b(
            prev_sig + f":{action_id}:{pkey}".encode(), digest_size=8
        ).hexdigest()
        rec = self.experience_ledger.get((prev_sig, action_id, pkey))
        return BeliefNode(
            id=f"mem_edge_{digest}",
            claim=f"transition:{prev_sig.hex()[:12]}:{action_id}->{edge.next_sig.hex()[:12]}",
            belief_type="episodic_transition",
            epistemic_confidence=0.95 if (edge.changed_count > 0 and not edge.is_failure) else 0.7,
            properties={
                "prev_hex": prev_sig.hex(),
                "action_id": action_id,
                "param_key": pkey,
                "params": self._param_registry.get(pkey),
                "next_hex": edge.next_sig.hex(),
                "changed_count": edge.changed_count,
                "is_failure": edge.is_failure,
                "is_success": edge.is_success,
                "attempts": rec.attempts if rec else 1,
                "noop_count": rec.noop_count if rec else 0,
                "mutation_count": rec.mutation_count if rec else 0,
                "fatal_count": rec.fatal_count if rec else (1 if edge.is_failure else 0),
                "success_count": rec.success_count if rec else (1 if edge.is_success else 0),
            },
            tags=["universal_memory", "episodic_transition"],
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Serialize learned rules, skills, failed prefixes, and episodic edges into HCIR ops."""
        ops: list[TransactionOperation] = []
        for r in self.rules.values():
            rn = r.to_learned_rule_node()
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=rn.id, node_data=rn.model_dump()
                )
            )
        for s in self.consolidated_skills.values():
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=s.id, node_data=s.model_dump()
                )
            )
        for state_sig, seq in list(self.failed_prefixes)[-128:]:
            cn = self._failed_prefix_to_node(state_sig, seq)
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=cn.id, node_data=cn.model_dump()
                )
            )
        edge_items: list[tuple[bytes, str | int, str, TransitionEdge]] = [
            (p_sig, aid, pk, edge)
            for p_sig, out in self.transition_graph.items()
            for (aid, pk), edge in out.items()
        ]
        for p_sig, aid, pk, edge in edge_items[-64:]:
            bn = self._edge_to_belief_node(p_sig, aid, pk, edge)
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=bn.id, node_data=bn.model_dump()
                )
            )
        for ff in sorted(self._fatal_features):
            cn = ConstraintNode(
                id=f"mem_fatal_feat_{ff}",
                name="fatal_feature_constraint",
                constraint_type="fatal_feature",
                target=str(ff),
                enforcement="HARD",
                properties={"feature": int(ff)},
                tags=["universal_memory", "fatal_feature"],
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=cn.id, node_data=cn.model_dump()
                )
            )
        if (
            self._motion_vectors
            or self._metric_vectors
            or self._coupled_features
            or self._terminal_success_features
        ):
            kin_node = BeliefNode(
                id="mem_kinematic_priors",
                claim="Empirically calibrated domain-blind motion and affordance priors",
                belief_type="kinematic_priors",
                epistemic_confidence=0.95,
                properties={
                    "motion_vectors": [
                        [aid, pk, dr, dc] for (aid, pk), (dr, dc) in self._motion_vectors.items()
                    ],
                    "metric_vectors": [
                        [aid, pk, dx, dy] for (aid, pk), (dx, dy) in self._metric_vectors.items()
                    ],
                    "non_motion_actions": [[aid, pk] for aid, pk in self._non_motion_actions],
                    "coupled_features": sorted(self._coupled_features),
                    "terminal_success_features": sorted(self._terminal_success_features),
                    "fatal_shapes": [list(s) for s in sorted(self._fatal_shapes)],
                    "terminal_success_shapes": [
                        list(s) for s in sorted(self._terminal_success_shapes)
                    ],
                },
                tags=["universal_memory", "kinematic_priors"],
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=kin_node.id,
                    node_data=kin_node.model_dump(),
                )
            )
        return ops

    def sync_to_workspace(
        self,
        workspace: Any | None,
        *,
        rule: SymbolicTransitionRule | None = None,
        skill: SkillNode | None = None,
        constraint: ConstraintNode | None = None,
    ) -> int:
        """Persist induced rules, skills, and failure/transition memory atomically into HCIR."""
        from hbllm.hcir.workspace import HCIRWorkspaceState
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        target_ws = self._resolve_graph_workspace(workspace)
        if not isinstance(target_ws, HCIRWorkspaceState):
            return 0
        ops: list[TransactionOperation] = []
        if skill is not None:
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=skill.id, node_data=skill.model_dump()
                )
            )
        elif rule is not None:
            rn = rule.to_learned_rule_node()
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=rn.id, node_data=rn.model_dump()
                )
            )
        elif constraint is not None:
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=constraint.id,
                    node_data=constraint.model_dump(),
                )
            )
        else:
            ops.extend(self.to_transaction_operations())
        if not ops:
            return 0
        ws_key = id(target_ws)
        dirty_ops: list[TransactionOperation] = []
        pending_versions: dict[str, str] = {}
        for op in ops:
            nid = str(op.node_id or "")
            ver_sig = hashlib.blake2b(
                json.dumps(op.node_data, sort_keys=True, separators=(",", ":"), default=str).encode(
                    "utf-8"
                ),
                digest_size=8,
            ).hexdigest()
            if self._synced_op_versions.get((ws_key, nid)) == ver_sig:
                continue
            dirty_ops.append(op)
            pending_versions[nid] = ver_sig
        if not dirty_ops:
            return 0
        ops = dirty_ops
        eff_tenant = (
            getattr(workspace, "tenant_id", None)
            or getattr(target_ws, "tenant_id", None)
            or "default"
        )
        for op in ops:
            if isinstance(op.node_data, dict):
                scope_d = op.node_data.get("scope")
                if not isinstance(scope_d, dict):
                    scope_d = {}
                    op.node_data["scope"] = scope_d
                scope_d["tenant_id"] = eff_tenant
        grant = (
            getattr(workspace, "system_grant", None)
            if isinstance(workspace, TieredWorkspace)
            else None
        )
        res = target_ws.commit_operations(
            ops,
            author="universal_symbolic_planner",
            grant=grant,
            tenant_id=eff_tenant,
        )
        if res.is_committed:
            for nid, ver_sig in pending_versions.items():
                self._synced_op_versions[(ws_key, nid)] = ver_sig
            if len(self._synced_op_versions) > 4096:
                self._synced_op_versions.clear()
            return len(ops)
        return 0

    def hydrate_from_workspace(self, workspace: Any | None) -> int:
        """Load seeded actions, rules, skills, goals, and episodic/belief memory from workspace."""
        if workspace is None:
            return 0
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        graphs: list[Any] = []
        if isinstance(workspace, TieredWorkspace):
            for fr in workspace.active_task_frames:
                graphs.append(fr.workspace.graph)
            graphs.append(workspace.working_state.graph)
            graphs.append(workspace.brain.graph)
            graphs.append(workspace.persistent.graph)
        elif getattr(workspace, "graph", None) is not None:
            graphs.append(workspace.graph)

        hydrated = 0
        for g in graphs:
            for node in g.nodes.values():
                if isinstance(node, ActionNode):
                    schema = ActionSchema.from_action_node(node)
                    if schema.action_id not in self.action_schemas:
                        self.action_schemas[schema.action_id] = schema
                        hydrated += 1
                elif isinstance(node, LearnedRuleNode):
                    restored = SymbolicTransitionRule.from_learned_rule_node(node)
                    if restored is not None and restored.rule_id not in self.rules:
                        self.rules[restored.rule_id] = restored
                        hydrated += 1
                elif isinstance(node, SkillNode):
                    existing = self.consolidated_skills.get(node.id)
                    if existing is None or node.invocation_count > existing.invocation_count:
                        self.consolidated_skills[node.id] = node
                        hydrated += 1
                elif isinstance(node, GoalNode):
                    gs = GoalSpec.from_goal_node(node)
                    if gs is not None and gs.goal_id not in self.goals:
                        self.goals[gs.goal_id] = gs
                        hydrated += 1
                elif isinstance(node, ConstraintNode):
                    if node.constraint_type == "failed_prefix":
                        props = node.properties or {}
                        s_hex = str(props.get("state_hex") or "")
                        raw_seq = props.get("seq") or ()
                        if s_hex and raw_seq:
                            seq = tuple(
                                (item[0], str(item[1])) for item in raw_seq if len(item) == 2
                            )
                            if seq:
                                self.failed_prefixes.add((bytes.fromhex(s_hex), seq))
                                hydrated += 1
                    elif node.constraint_type == "fatal_feature":
                        props = node.properties or {}
                        if "feature" in props:
                            self._fatal_features.add(int(props["feature"]))
                            hydrated += 1
                    elif node.id not in self.memory_constraints:
                        self.memory_constraints[node.id] = node
                        hydrated += 1
                elif isinstance(node, BeliefNode):
                    if node.belief_type == "episodic_transition":
                        hydrated += self._hydrate_episodic_belief(node)
                    elif node.belief_type == "kinematic_priors":
                        props = node.properties or {}
                        for row in props.get("motion_vectors") or ():
                            if len(row) == 4:
                                self._motion_vectors[(row[0], str(row[1]))] = (
                                    int(row[2]),
                                    int(row[3]),
                                )
                        for row in props.get("metric_vectors") or ():
                            if len(row) == 4:
                                self._metric_vectors[(row[0], str(row[1]))] = (
                                    float(row[2]),
                                    float(row[3]),
                                )
                        for row in props.get("non_motion_actions") or ():
                            if len(row) == 2:
                                self._non_motion_actions.add((row[0], str(row[1])))
                        for f in props.get("coupled_features") or ():
                            self._coupled_features.add(int(f))
                        for f in props.get("terminal_success_features") or ():
                            self._terminal_success_features.add(int(f))
                        for row in props.get("fatal_shapes") or ():
                            if len(row) == 2:
                                self._fatal_shapes.add((int(row[0]), int(row[1])))
                        for row in props.get("terminal_success_shapes") or ():
                            if len(row) == 2:
                                self._terminal_success_shapes.add((int(row[0]), int(row[1])))
                        hydrated += 1
                    else:
                        if node.claim:
                            self.seeded_memories[node.id] = node.claim
                        if node.id not in self.memory_beliefs:
                            self.memory_beliefs[node.id] = node
                            hydrated += 1
        return hydrated

    def _hydrate_episodic_belief(self, node: BeliefNode) -> int:
        props = node.properties or {}
        p_hex = str(props.get("prev_hex") or "")
        n_hex = str(props.get("next_hex") or "")
        if not p_hex or not n_hex or "action_id" not in props:
            return 0
        p_sig = bytes.fromhex(p_hex)
        n_sig = bytes.fromhex(n_hex)
        aid = props["action_id"]
        pkey = str(props.get("param_key") or "")
        prm = props.get("params")
        if pkey not in self._param_registry and isinstance(prm, Mapping):
            self._param_registry[pkey] = dict(prm)
        edge = TransitionEdge(
            next_sig=n_sig,
            changed_count=int(props.get("changed_count", 0)),
            is_failure=bool(props.get("is_failure", False)),
            is_success=bool(props.get("is_success", False)),
        )
        self.transition_graph.setdefault(p_sig, {})[(aid, pkey)] = edge
        exp_key = (p_sig, aid, pkey)
        if exp_key not in self.experience_ledger:
            self.experience_ledger[exp_key] = ExperienceRecord(
                attempts=int(props.get("attempts", 1)),
                noop_count=int(props.get("noop_count", 0)),
                mutation_count=int(props.get("mutation_count", 0)),
                fatal_count=int(props.get("fatal_count", 1 if edge.is_failure else 0)),
                success_count=int(props.get("success_count", 1 if edge.is_success else 0)),
            )
        return 1

    def _register_skill_node(self, skill: SkillNode, workspace: Any | None = None) -> None:
        existing = self.consolidated_skills.get(skill.id)
        if existing is not None:
            # Frozen SkillNode: update performance counters on the registry entry.
            object.__setattr__(existing, "alpha_success", existing.alpha_success + 1.0)
            object.__setattr__(existing, "invocation_count", existing.invocation_count + 1)
            total = max(1e-6, existing.alpha_success + existing.beta_failure)
            object.__setattr__(
                existing,
                "success_rate",
                max(0.0, min(1.0, existing.alpha_success / total)),
            )
            target = existing
        else:
            if len(self.consolidated_skills) >= _MAX_SKILLS:
                weakest = min(
                    self.consolidated_skills.values(),
                    key=lambda s: (s.success_rate, s.invocation_count),
                )
                if not any(t in weakest.tags for t in ("core_prior", "plugin_seed")):
                    self.consolidated_skills.pop(weakest.id, None)
            self.consolidated_skills[skill.id] = skill
            target = skill
        if workspace is not None:
            self.sync_to_workspace(workspace, skill=target)

    def _compile_sequence_skill(
        self,
        *,
        skill_id: str,
        skill_name: str,
        description: str,
        seq: Sequence[tuple[str | int, dict[str, Any] | None, dict[str, Any]]],
        goal_id: str,
        alpha_init: float = 2.0,
        tags: Sequence[str] = ("discovered_multi_step",),
    ) -> SkillNode:
        steps = [
            PlannedStep(
                action_id=aid,
                params=dict(prm) if prm else None,
                rule_id=f"step_{aid}_{idx}",
                expected_effects=dict(eff),
            )
            for idx, (aid, prm, eff) in enumerate(seq)
        ]
        stream = compile_symbolic_plan_to_stream(
            steps, goal_id=goal_id, author="bottom_up_induction"
        )
        first_pre = dict(seq[0][2]) if seq else {}
        return SkillNode(
            id=skill_id,
            skill_name=skill_name,
            description=description,
            parameters=[{"name": "?params", "type": "dict"}],
            precondition_pattern={
                "goal_id": goal_id,
                "action_id": seq[0][0],
                "step_count": len(seq),
            },
            postcondition_pattern={"intent": goal_id, "effects": first_pre},
            bytecode_stream=stream.model_dump(),
            alpha_success=alpha_init,
            beta_failure=1.0,
            success_rate=alpha_init / (alpha_init + 1.0),
            invocation_count=1,
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=Provenance(created_by="bottom_up_induction"),
            properties={
                "sequence": [
                    {
                        "action_id": aid,
                        "params": dict(prm) if prm else None,
                        "preconditions": dict(pre),
                    }
                    for aid, prm, pre in seq
                ],
                "goal_id": goal_id,
            },
            tags=list(tags),
        )

    def _induce_leaf_rule(
        self,
        prev_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        deltas: Mapping[str, tuple[Any, Any]],
        workspace: Any | None = None,
    ) -> SymbolicTransitionRule | None:
        if not deltas:
            return None
        effects = {k: new_v for k, (_, new_v) in deltas.items()}
        pre: dict[str, Any] = {
            k: old_v for k, (old_v, _) in deltas.items() if old_v != "__MISSING__"
        }
        if len(pre) < len(prev_facts):
            extras = {
                k: v
                for k, v in prev_facts.items()
                if k not in deltas and isinstance(v, (bool, int, str))
            }
            for ek in sorted(extras)[:2]:
                pre.setdefault(ek, extras[ek])
        p_dict = dict(params) if params else {}
        sig_payload = (
            f"{action_id}:{sorted(pre.items())}:{sorted(p_dict.items())}:{sorted(effects.keys())}"
        )
        rule_id = hashlib.blake2b(sig_payload.encode("utf-8"), digest_size=6).hexdigest()

        existing = self.rules.get(rule_id)
        if existing is not None:
            existing.occurrences += 1
            rule = existing
        else:
            if len(self.rules) >= _MAX_RULES:
                weakest_id = min(self.rules, key=lambda rid: self.rules[rid].confidence)
                self.rules.pop(weakest_id, None)
            rule = SymbolicTransitionRule(
                rule_id=rule_id,
                action_id=action_id,
                param_pattern=p_dict,
                preconditions=pre,
                effects=effects,
            )
            self.rules[rule_id] = rule

        if workspace is not None:
            self.sync_to_workspace(workspace, rule=rule)
        return rule

    def _record_skill_feedback(
        self,
        *,
        curr_sig: bytes,
        changed_count: int,
        is_failure: bool,
        is_success: bool,
        goal_improved: bool,
    ) -> None:
        if not self.active_skill_id:
            return
        skill = self.consolidated_skills.get(self.active_skill_id)
        if not self.active_plan_queue or is_failure or is_success:
            self.active_skill_id = None
        if skill is None:
            return
        # SkillNode is frozen; update the in-memory performance counters on the
        # live registry entry (persisted separately via skill store commits).
        object.__setattr__(skill, "invocation_count", skill.invocation_count + 1)
        revisit_loop = self._state_visit_counts.get(curr_sig, 0) >= 2
        if is_success or (goal_improved and not is_failure):
            object.__setattr__(skill, "alpha_success", skill.alpha_success + 1.0)
        elif is_failure or revisit_loop or changed_count == 0:
            object.__setattr__(skill, "beta_failure", skill.beta_failure + 1.0)
        total = max(1e-6, skill.alpha_success + skill.beta_failure)
        object.__setattr__(skill, "success_rate", max(0.0, min(1.0, skill.alpha_success / total)))

    def _record_failed_prefixes(
        self,
        curr_sig: bytes,
        *,
        is_failure: bool,
        workspace: Any | None = None,
    ) -> None:
        n_traj = len(self.episode_trajectory)
        if n_traj < 1:
            return
        added: list[tuple[bytes, tuple[tuple[str | int, str], ...]]] = []
        if is_failure:
            for k in (1, 2, 3):
                if n_traj >= k:
                    sub = self.episode_trajectory[-k:]
                    seq = tuple((s[1], s[2]) for s in sub)
                    entry = (sub[0][0], seq)
                    if (
                        len(self.failed_prefixes) < _MAX_FAILED_PREFIXES
                        and entry not in self.failed_prefixes
                    ):
                        self.failed_prefixes.add(entry)
                        added.append(entry)
            if workspace is not None:
                for s_sig, seq in added:
                    self.sync_to_workspace(
                        workspace, constraint=self._failed_prefix_to_node(s_sig, seq)
                    )
            return
        if n_traj < 2:
            return
        lookback = max(0, n_traj - 7)
        for idx in range(lookback, n_traj - 1):
            if self.episode_trajectory[idx][0] == curr_sig:
                sub = self.episode_trajectory[idx:]
                if 2 <= len(sub) <= 4 and len(self.failed_prefixes) < _MAX_FAILED_PREFIXES:
                    self.failed_prefixes.add((sub[0][0], tuple((s[1], s[2]) for s in sub)))
                break

    def _discover_prerequisite_skill(
        self,
        *,
        action_id: str | int,
        params: Mapping[str, Any] | None,
        param_key: str,
        changed_count: int,
        is_success: bool,
        curr_facts_snapshot: Mapping[str, Any],
        workspace: Any | None = None,
    ) -> SkillNode | None:
        """Promote `A -> B` causal prerequisite chain when previously no-op `B` succeeds after `A`."""
        if (changed_count <= 0 and not is_success) or len(self.episode_trajectory) < 3:
            return None
        traj = self.episode_trajectory
        search_start = max(0, len(traj) - 12)
        noop_idx: int | None = None
        for idx in range(len(traj) - 2, search_start - 1, -1):
            if traj[idx][4] == 0 and traj[idx][1] == action_id and traj[idx][2] == param_key:
                noop_idx = idx
                break
        if noop_idx is None:
            return None

        enabler_step = None
        for idx in range(len(traj) - 2, noop_idx, -1):
            if traj[idx][4] > 0 and (traj[idx][1], traj[idx][2]) != (action_id, param_key):
                enabler_step = traj[idx]
                break
        if enabler_step is None:
            return None

        e_act, e_pkey, e_pre_facts = enabler_step[1], enabler_step[2], enabler_step[6]
        e_params = self._param_registry.get(e_pkey)
        b_params = dict(params) if params else None
        # Keep only compact scalar precondition keys
        pre_a = {k: v for k, v in e_pre_facts.items() if isinstance(v, (bool, int, str))}
        pre_b = {k: v for k, v in curr_facts_snapshot.items() if isinstance(v, (bool, int, str))}
        digest = hashlib.blake2b(
            f"{e_act}:{e_pkey}->{action_id}:{param_key}".encode(), digest_size=6
        ).hexdigest()
        skill = self._compile_sequence_skill(
            skill_id=f"skill_chain_{digest}",
            skill_name=f"prerequisite_{e_act}_then_{action_id}",
            description=f"Causal prerequisite chain: {e_act} unlocks {action_id}",
            seq=[(e_act, e_params, pre_a), (action_id, b_params, pre_b)],
            goal_id="causal_prerequisite",
            alpha_init=2.5,
            tags=("discovered_chain", "multi_step_skill"),
        )
        self._register_skill_node(skill, workspace=workspace)
        return skill

    def _consolidate_trajectory_skill(
        self,
        *,
        is_success: bool,
        goal_improved: bool,
        workspace: Any | None = None,
    ) -> SkillNode | None:
        if not (is_success or goal_improved):
            return None
        if self._actuator_bounds and any(
            s[1] in self._actuator_bounds for s in self.episode_trajectory[-4:]
        ):
            return None
        effective = [s for s in self.episode_trajectory[-8:] if s[4] > 0 or is_success]
        if len(effective) < 2:
            return None
        # Reject loop trajectories whose start and end state signatures collide unless terminal win
        if not is_success and effective[0][0] == effective[-1][3]:
            return None
        # Only consolidate progress macros when overall trajectory strictly reduced goal_distance
        if not is_success:
            g_start, g_end = effective[0][5], effective[-1][5]
            if not (g_end < g_start - 1e-6):
                return None
        seq = [
            (
                s_act,
                self._param_registry.get(s_pkey),
                {k: v for k, v in s_facts.items() if isinstance(v, (bool, int, str))},
            )
            for _, s_act, s_pkey, _, _, _, s_facts in effective[-6:]
        ]
        digest = hashlib.blake2b(repr(seq).encode("utf-8"), digest_size=6).hexdigest()
        tag = "win_macro" if is_success else "progress_macro"
        skill = self._compile_sequence_skill(
            skill_id=f"skill_{tag}_{digest}",
            skill_name=f"{tag}_{len(seq)}steps",
            description=f"Bottom-up {len(seq)}-step {tag} consolidated from experience",
            seq=seq,
            goal_id=tag,
            alpha_init=3.0 if is_success else 2.0,
            tags=("discovered_multi_step", tag),
        )
        self._register_skill_node(skill, workspace=workspace)
        return skill

    def _assimilate_empirical_dynamics(
        self,
        *,
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        action_id: str | int,
        pkey: str,
        changed_count: int,
        is_failure: bool,
        is_success: bool,
        params: Mapping[str, Any] | None = None,
        prev_metadata: Mapping[str, Any] | None = None,
        curr_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Induce domain-blind motion vectors, SE(2)/continuous dynamics, and fatal/goal priors."""
        b_key = (action_id, pkey)
        p_er, p_ec = prev_facts.get("ego_r"), prev_facts.get("ego_c")
        c_er, c_ec = curr_facts.get("ego_r"), curr_facts.get("ego_c")
        moved_grid = False
        dr_obs = 0
        dc_obs = 0
        if (
            not is_failure
            and not is_success
            and isinstance(p_er, int)
            and isinstance(p_ec, int)
            and isinstance(c_er, int)
            and isinstance(c_ec, int)
        ):
            dr_obs = c_er - p_er
            dc_obs = c_ec - p_ec
            if (dr_obs != 0 or dc_obs != 0) and not pkey:
                self._motion_vectors[b_key] = (int(dr_obs), int(dc_obs))
                self._non_motion_actions.discard(b_key)
                moved_grid = True

        se2_moved = False
        cont_moved = False
        if not is_failure and not is_success:
            se2_moved = self._se2_model.assimilate(
                prev_facts=prev_facts,
                curr_facts=curr_facts,
                action_id=action_id,
                pkey=pkey,
            )
            if se2_moved:
                self._non_motion_actions.discard(b_key)
            if self._actuator_bounds and params:
                b_act = self._actuator_bounds.get(action_id, {})
                has_se3 = extract_se3_pose(curr_facts) is not None
                use_general = (
                    "state_vec" in curr_facts
                    or extract_continuous_pose(curr_facts) is None
                    or ("agent_theta" not in curr_facts and len(b_act) >= 3)
                )
                if has_se3:
                    cont_moved = self._ilqr_planner.assimilate(
                        prev_facts=prev_facts,
                        curr_facts=curr_facts,
                        action_id=action_id,
                        params=params,
                        bounds_map=self._actuator_bounds,
                    )
                elif use_general:
                    cont_moved = self._general_mpc.assimilate(
                        prev_facts=prev_facts,
                        curr_facts=curr_facts,
                        action_id=action_id,
                        params=params,
                        bounds_map=self._actuator_bounds,
                    )
                    if self._ilqr_planner.assimilate(
                        prev_facts=prev_facts,
                        curr_facts=curr_facts,
                        action_id=action_id,
                        params=params,
                        bounds_map=self._actuator_bounds,
                    ):
                        cont_moved = True
                else:
                    cont_moved = self._continuous_ctrl.assimilate(
                        prev_facts=prev_facts,
                        curr_facts=curr_facts,
                        action_id=action_id,
                        params=params,
                        bounds_map=self._actuator_bounds,
                    )
                if cont_moved:
                    self._non_motion_actions.discard(b_key)

        p_ax, p_ay = prev_facts.get("agent_x"), prev_facts.get("agent_y")
        c_ax, c_ay = curr_facts.get("agent_x"), curr_facts.get("agent_y")
        moved_metric = False
        if (
            not is_failure
            and not is_success
            and not self._se2_model.saw_rotation
            and isinstance(p_ax, (int, float))
            and isinstance(p_ay, (int, float))
            and isinstance(c_ax, (int, float))
            and isinstance(c_ay, (int, float))
        ):
            dx = round(float(c_ax) - float(p_ax), 3)
            dy = round(float(c_ay) - float(p_ay), 3)
            if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                self._metric_vectors[b_key] = (dx, dy)
                self._non_motion_actions.discard(b_key)
                moved_metric = True
            elif changed_count == 0 and b_key in self._metric_vectors:
                blocked_set = self._metric_step_blocked.setdefault(
                    (round(float(p_ax), 2), round(float(p_ay), 2)), set()
                )
                blocked_set.add(b_key)

        if (
            not is_failure
            and not is_success
            and not moved_grid
            and not moved_metric
            and not se2_moved
            and not cont_moved
            and not pkey
            and b_key not in self._motion_vectors
            and action_id not in self._actuator_bounds
        ):
            # Classify as non-motion action if it changed world state without moving ego,
            # or repeatedly produced zero ego displacement away from static boundary (-1).
            adjacent_wall = any(prev_facts.get(f"nbr_{d}") == -1 for d in ("u", "d", "l", "r"))
            if changed_count > 0:
                self._non_motion_actions.add(b_key)
            elif not adjacent_wall:
                trials = self._zero_motion_trials.get(b_key, 0) + 1
                self._zero_motion_trials[b_key] = trials
                if trials >= 1:
                    self._non_motion_actions.add(b_key)

        # Empirical coupled displacement discovery: non-ego singleton shifts identically to ego
        if moved_grid:
            for fk, fv in prev_facts.items():
                if not (fk.startswith("ent_") and fk.endswith("_r")):
                    continue
                mid = fk[4:-2]
                if not mid.isdigit():
                    continue
                feat_id = int(mid)
                p_fr, p_fc = fv, prev_facts.get(f"ent_{mid}_c")
                c_fr, c_fc = curr_facts.get(fk), curr_facts.get(f"ent_{mid}_c")
                if (
                    isinstance(p_fr, int)
                    and isinstance(p_fc, int)
                    and isinstance(c_fr, int)
                    and isinstance(c_fc, int)
                ):
                    if (
                        (c_fr - p_fr) == dr_obs
                        and (c_fc - p_fc) == dc_obs
                        and p_er == (c_fr - dr_obs - dr_obs)
                        and p_ec == (c_fc - dc_obs - dc_obs)
                    ) or (
                        (c_fr - p_fr) == dr_obs
                        and (c_fc - p_fc) == dc_obs
                        and isinstance(p_er, int)
                        and isinstance(p_ec, int)
                        and (p_er + dr_obs, p_ec + dc_obs) == (p_fr, p_fc)
                    ):
                        self._coupled_features.add(feat_id)

        # Record action probe on adjacent entities in prev_perceptual_graph
        prev_pg = (
            prev_metadata.get("perceptual_graph") if isinstance(prev_metadata, Mapping) else None
        )
        curr_pg = (
            curr_metadata.get("perceptual_graph") if isinstance(curr_metadata, Mapping) else None
        )
        non_ego_mutated = False
        if isinstance(curr_pg, Mapping):
            curr_non_ego = (
                tuple(tuple(pt) for pt in (curr_pg.get("barriers") or ())),
                tuple(
                    (int(e.get("feat", -1)), tuple(e.get("pos", ())))
                    for e in sorted(
                        curr_pg.get("entities") or (),
                        key=lambda x: (int(x.get("feat", -1)), tuple(x.get("pos", ()))),
                    )
                ),
            )
            if self._last_non_ego_sig is not None and curr_non_ego != self._last_non_ego_sig:
                non_ego_mutated = True
            self._last_non_ego_sig = curr_non_ego

        if isinstance(prev_pg, Mapping) and isinstance(p_er, int) and isinstance(p_ec, int):
            p_entities = prev_pg.get("entities") or ()
            if not moved_grid and b_key in self._motion_vectors:
                vr, vc = self._motion_vectors[b_key]
                stepped_pos = (p_er + vr, p_ec + vc)
                for ent in p_entities:
                    ent_cells = {
                        tuple(pt)
                        for pt in (ent.get("cells") or (ent.get("pos", ()),))
                        if len(pt) == 2
                    }
                    if stepped_pos in ent_cells:
                        ef_b = int(ent["feat"])
                        epos_b = tuple(ent.get("pos", stepped_pos))
                        self._dir_blocked_targets.add((epos_b, ef_b, (vr, vc)))
                        if all(
                            (epos_b, ef_b, dvec) in self._dir_blocked_targets
                            for dvec in set(self._motion_vectors.values())
                        ):
                            self._step_blocked_targets.add((epos_b, ef_b))
            for ent in p_entities:
                epos = tuple(ent.get("pos", ()))
                ef = int(ent.get("feat", -1))
                ent_cells = {tuple(pt) for pt in (ent.get("cells") or (epos,)) if len(pt) == 2}
                if not ent.get("reachable") and ef >= 0:
                    self._separated_features.add(ef)
                if len(epos) != 2:
                    continue
                is_adj = any(abs(cr - p_er) + abs(cc - p_ec) <= 1 for cr, cc in ent_cells)
                is_motion_act = b_key in self._motion_vectors
                if is_motion_act:
                    vr, vc = self._motion_vectors[b_key]
                    if (p_er + vr, p_ec + vc) in ent_cells:
                        self._probed_entity_actions.setdefault((epos, ef), set()).add(b_key)
                elif is_adj:
                    self._probed_entity_actions.setdefault((epos, ef), set()).add(b_key)
                    if ef >= 0:
                        self._probed_feature_actions.setdefault(ef, set()).add(b_key)
                    if (not moved_grid) and non_ego_mutated:
                        self._entity_probe_done.add((epos, ef))

            # Terminal failure or terminal success feature & shape attribution
            if is_failure or is_success:
                vec = self._motion_vectors.get(b_key)
                hit_pos: tuple[int, int] | None = None
                if vec is not None:
                    hit_pos = (p_er + vec[0], p_ec + vec[1])
                elif moved_grid and isinstance(c_er, int) and isinstance(c_ec, int):
                    hit_pos = (c_er, c_ec)
                elif isinstance(c_er, int) and isinstance(c_ec, int):
                    hit_pos = (c_er, c_ec)
                matched_terminal = False
                if hit_pos is not None:
                    for ent in p_entities:
                        ent_cells = {
                            tuple(pt)
                            for pt in (ent.get("cells") or (ent.get("pos", ()),))
                            if len(pt) == 2
                        }
                        if hit_pos in ent_cells:
                            matched_terminal = True
                            ef = int(ent["feat"])
                            sz = int(ent.get("size", 1))
                            raw_shp = ent.get("shape")
                            shp = (
                                (int(raw_shp[0]), int(raw_shp[1]))
                                if isinstance(raw_shp, (list, tuple)) and len(raw_shp) == 2
                                else None
                            )
                            if is_failure:
                                self._fatal_features.add(ef)
                                self._fatal_positions.update(ent_cells)
                                if sz >= 2 and shp is not None:
                                    self._fatal_shapes.add(shp)
                            elif is_success:
                                self._terminal_success_features.add(ef)
                                if sz >= 2 and shp is not None:
                                    self._terminal_success_shapes.add(shp)
                # Fallback for continuous / SE(2) trajectories where entities move or span >1 cell
                if (
                    not matched_terminal
                    and is_failure
                    and isinstance(c_er, int)
                    and isinstance(c_ec, int)
                ):
                    seg_dx = float(c_ec - p_ec)
                    seg_dy = float(c_er - p_er)
                    seg_len2 = seg_dx * seg_dx + seg_dy * seg_dy
                    c_entities = (
                        list(curr_pg.get("entities") or ()) if isinstance(curr_pg, Mapping) else []
                    )
                    for ent in c_entities or list(p_entities):
                        epos = tuple(ent.get("pos", ()))
                        if len(epos) != 2:
                            continue
                        sz = int(ent.get("size", 1))
                        raw_rad = ent.get("radius")
                        rad_v = (
                            float(raw_rad) if isinstance(raw_rad, (int, float)) else 0.9 * float(sz)
                        )
                        thresh = max(1.8, rad_v + 0.75)
                        er_f, ec_f = float(epos[0]), float(epos[1])
                        d_end = math.hypot(er_f - float(c_er), ec_f - float(c_ec))
                        d_seg = d_end
                        if seg_len2 > 1e-6:
                            t_proj = max(
                                0.0,
                                min(
                                    1.0,
                                    ((ec_f - float(p_ec)) * seg_dx + (er_f - float(p_er)) * seg_dy)
                                    / seg_len2,
                                ),
                            )
                            proj_r = float(p_er) + t_proj * seg_dy
                            proj_c = float(p_ec) + t_proj * seg_dx
                            d_seg = min(d_end, math.hypot(er_f - proj_r, ec_f - proj_c))
                        if d_seg <= thresh:
                            ef = int(ent["feat"])
                            self._fatal_features.add(ef)
                            if sz >= 2 and isinstance(ent.get("shape"), (list, tuple)):
                                raw_shp = ent["shape"]
                                if len(raw_shp) == 2:
                                    self._fatal_shapes.add((int(raw_shp[0]), int(raw_shp[1])))

        # Track dynamic entity velocities & Spelke object permanence across frames
        has_dynamic_entity = False
        if isinstance(curr_pg, Mapping) and not is_failure and not is_success:
            ego_c = curr_pg.get("ego")
            ego_pt = (
                (float(ego_c[0]), float(ego_c[1]))
                if ego_c
                else (
                    (float(c_ax), float(c_ay))
                    if isinstance(c_ax, (int, float)) and isinstance(c_ay, (int, float))
                    else None
                )
            )
            self._entity_tracker.observe(
                curr_pg,
                ego_pos=ego_pt,
                fatal_features=self._fatal_features,
                fatal_shapes=self._fatal_shapes,
                goal_features=self._terminal_success_features,
                goal_shapes=self._terminal_success_shapes,
            )
            has_dynamic_entity = any(
                abs(tr.vel[0]) > 0.15 or abs(tr.vel[1]) > 0.15
                for tr in self._entity_tracker.tracks.values()
            )

        # Invalidate blocked target cache & stagnation when topological cut-set or non-ego state unlocks
        c_sep = curr_facts.get("sep_count")
        sep_unlocked = (
            isinstance(c_sep, int)
            and self._last_sep_count is not None
            and c_sep < self._last_sep_count
        )
        if sep_unlocked or (non_ego_mutated and not moved_grid and not has_dynamic_entity):
            self._step_blocked_targets.clear()
            self._dir_blocked_targets.clear()
            self._probed_entity_actions = {
                k: v for k, v in self._probed_entity_actions.items() if k in self._entity_probe_done
            }
            self.conflict_level = 0.0
            self._steps_without_progress = 0
        if isinstance(c_sep, int):
            self._last_sep_count = c_sep

    def record_transition(
        self,
        *,
        prev_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        curr_facts: Mapping[str, Any],
        prev_sig: bytes | None = None,
        curr_sig: bytes | None = None,
        goals: Sequence[GoalSpec] = (),
        goal_distance: float | None = None,
        is_failure: bool = False,
        is_success: bool = False,
        prev_metadata: Mapping[str, Any] | None = None,
        curr_metadata: Mapping[str, Any] | None = None,
        workspace: Any | None = None,
    ) -> ExperienceRecord:
        """Record an empirical transition outcome and run bottom-up rule + skill induction."""
        p_sig = prev_sig if prev_sig is not None else canonical_state_signature(prev_facts)
        c_sig = curr_sig if curr_sig is not None else canonical_state_signature(curr_facts)
        pkey = canonical_param_key(params)
        if pkey not in self._param_registry and len(self._param_registry) < _MAX_EXPERIENCE_RECORDS:
            self._param_registry[pkey] = dict(params) if params else None

        exp_key = (p_sig, action_id, pkey)
        rec = self.experience_ledger.get(exp_key)
        if rec is None:
            if len(self.experience_ledger) >= _MAX_EXPERIENCE_RECORDS:
                self.experience_ledger.pop(next(iter(self.experience_ledger)), None)
            rec = ExperienceRecord()
            self.experience_ledger[exp_key] = rec

        deltas, changed_count = compute_fact_diff(prev_facts, curr_facts)
        if (
            isinstance(curr_metadata, Mapping)
            and curr_metadata.get("actuation_rejected")
            and not is_failure
            and not is_success
        ):
            deltas = {}
            changed_count = 0
        rec.attempts += 1
        if is_success:
            rec.success_count += 1
        if is_failure:
            rec.fatal_count += 1
        if changed_count > 0:
            rec.mutation_count += 1
        elif not is_success:
            rec.noop_count += 1
            if pkey and isinstance(params, Mapping):
                num_p = {
                    str(k): float(v)
                    for k, v in params.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                if num_p:
                    q = self._inert_param_vecs.get(action_id)
                    if q is None:
                        q = deque(maxlen=32)
                        self._inert_param_vecs[action_id] = q
                    q.append(num_p)

        if len(self.transition_graph) >= _MAX_TRANSITIONS and p_sig not in self.transition_graph:
            self.transition_graph.pop(next(iter(self.transition_graph)), None)
        self.transition_graph.setdefault(p_sig, {})[(action_id, pkey)] = TransitionEdge(
            next_sig=c_sig,
            changed_count=changed_count,
            is_failure=bool(is_failure),
            is_success=bool(is_success),
        )

        # Evaluate goal progress (caller distance or GoalSpec evaluation)
        g_dist = float("inf")
        if goal_distance is not None:
            g_dist = float(goal_distance)
        else:
            active_goals = list(goals) or (
                [self.subgoal_stack[-1]] if self.subgoal_stack else list(self.goals.values())
            )
            if active_goals:
                g_dist = active_goals[0].evaluate_distance(curr_facts)
        goal_improved = False
        if g_dist < self._best_goal_dist - 1e-6:
            goal_improved = self._best_goal_dist < float("inf")
            self._best_goal_dist = g_dist

        # Update domain-blind scalar progress bias per (action_id, param_key)
        b_key = (action_id, pkey)
        self._assimilate_empirical_dynamics(
            prev_facts=prev_facts,
            curr_facts=curr_facts,
            action_id=action_id,
            pkey=pkey,
            changed_count=changed_count,
            is_failure=is_failure,
            is_success=is_success,
            params=params,
            prev_metadata=prev_metadata,
            curr_metadata=curr_metadata,
        )
        if is_failure:
            self._action_progress_bias[b_key] = -10.0
        elif changed_count == 0 and not is_success:
            if b_key not in self._motion_vectors and b_key not in self._metric_vectors:
                old_b = self._action_progress_bias.get(b_key, 0.0)
                self._action_progress_bias[b_key] = min(old_b, -0.25)
        elif g_dist < float("inf") and self._prev_goal_dist < float("inf"):
            delta = self._prev_goal_dist - g_dist
            old_b = self._action_progress_bias.get(b_key)
            self._action_progress_bias[b_key] = (
                delta if old_b is None else (0.5 * old_b + 0.5 * delta)
            )
        if not self._actuator_bounds:
            step_rew = (
                max(-1.0, min(2.0, self._prev_goal_dist - g_dist))
                if (g_dist < float("inf") and self._prev_goal_dist < float("inf"))
                else 0.0
            )
            self._belief_tree.model.record(
                prev_sig=p_sig,
                action_id=action_id,
                pkey=pkey,
                curr_sig=c_sig,
                curr_facts=curr_facts,
                step_reward=step_rew,
                is_success=is_success,
                is_failure=is_failure,
            )
        attr_sig = self._extract_binding_attr_sig(action_id, params, prev_metadata)
        if attr_sig is not None:
            st = self._lifted_class_stats.setdefault((action_id, attr_sig), [0.0, 0.0, 0.0])
            st[0] += 1.0
            if changed_count > 0 or is_success:
                st[1] += 1.0
            if g_dist < float("inf") and self._prev_goal_dist < float("inf"):
                st[2] += max(-1.0, min(2.0, self._prev_goal_dist - g_dist))
        if g_dist < float("inf"):
            self._prev_goal_dist = g_dist

        # Note preconditions from prior snapshot (before this step changed them)
        prev_snapshot = {k: v for k, v in prev_facts.items() if isinstance(v, (bool, int, str))}
        self.episode_trajectory.append(
            (p_sig, action_id, pkey, c_sig, changed_count, g_dist, prev_snapshot)
        )
        if len(self.episode_trajectory) > 256:
            del self.episode_trajectory[: len(self.episode_trajectory) - 256]

        self._update_rule_contradictions_and_divergence(
            prev_facts=prev_facts,
            action_id=action_id,
            params=params,
            curr_facts=curr_facts,
            is_failure=is_failure,
        )
        # Induce L1 rule + L2 prerequisite + L2+ trajectory macro
        if changed_count > 0 and not is_failure:
            self._induce_leaf_rule(prev_facts, action_id, params, deltas, workspace=workspace)
        self._record_skill_feedback(
            curr_sig=c_sig,
            changed_count=changed_count,
            is_failure=is_failure,
            is_success=is_success,
            goal_improved=goal_improved,
        )
        self._update_conflict_state(
            c_sig=c_sig,
            is_failure=is_failure,
            is_success=is_success,
            goal_improved=goal_improved,
        )
        self._pop_satisfied_subgoals(curr_facts)
        self._record_failed_prefixes(c_sig, is_failure=is_failure, workspace=workspace)
        self._discover_prerequisite_skill(
            action_id=action_id,
            params=params,
            param_key=pkey,
            changed_count=changed_count,
            is_success=is_success,
            curr_facts_snapshot=prev_snapshot,
            workspace=workspace,
        )
        self._consolidate_trajectory_skill(
            is_success=is_success,
            goal_improved=goal_improved,
            workspace=workspace,
        )
        return rec

    def _update_rule_contradictions_and_divergence(
        self,
        *,
        prev_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        curr_facts: Mapping[str, Any],
        is_failure: bool,
    ) -> None:
        """Detect mismatches between predicted effects and actual outcomes; replan on diverge."""
        p_dict = dict(params) if params else {}
        for rule in list(self.rules.values()):
            if rule.action_id != action_id or rule.param_pattern != p_dict:
                continue
            if not rule.matches(prev_facts):
                continue
            matched_effects = all(
                curr_facts.get(k, "__MISSING__") == ev for k, ev in rule.effects.items()
            )
            if not matched_effects:
                rule.contradictions += 1

        diverged = bool(is_failure and self.active_plan_queue)
        if self._pending_expected_effects:
            for k, exp_v in self._pending_expected_effects.items():
                if curr_facts.get(k, "__MISSING__") != exp_v:
                    diverged = True
                    break
        self._pending_expected_effects.clear()
        if diverged and self.active_plan_queue:
            self.active_plan_queue.clear()
            self.replan_count += 1
            if self.active_skill_id and (sk := self.consolidated_skills.get(self.active_skill_id)):
                object.__setattr__(sk, "beta_failure", sk.beta_failure + 1.0)
                total = max(1e-6, sk.alpha_success + sk.beta_failure)
                object.__setattr__(sk, "success_rate", max(0.0, min(1.0, sk.alpha_success / total)))
            self.active_skill_id = None

    def _update_conflict_state(
        self,
        *,
        c_sig: bytes,
        is_failure: bool,
        is_success: bool,
        goal_improved: bool,
    ) -> None:
        """Track domain-blind stagnation and failures to suppress misleading greedy biases."""
        visits = self._state_visit_counts.get(c_sig, 0) + 1
        if (
            len(self._state_visit_counts) >= _MAX_TRANSITIONS
            and c_sig not in self._state_visit_counts
        ):
            self._state_visit_counts.pop(next(iter(self._state_visit_counts)), None)
        self._state_visit_counts[c_sig] = visits

        if is_success or goal_improved:
            self._steps_without_progress = 0
            self.conflict_level = 0.0
        elif is_failure or visits >= 3:
            self._steps_without_progress += 1
            delta = 0.25 if is_failure else 0.20
            self.conflict_level = min(1.0, self.conflict_level + delta)

    def _pop_satisfied_subgoals(self, curr_facts: Mapping[str, Any]) -> None:
        while self.subgoal_stack and self.subgoal_stack[-1].is_satisfied(curr_facts):
            self.subgoal_stack.pop()

    def generalize_rules(self, workspace: Any | None = None) -> int:
        """Abstract differing constant preconditions into `?var` patterns across matching rules."""
        grouped: dict[tuple[Any, tuple[tuple[str, Any], ...]], list[SymbolicTransitionRule]] = {}
        for r in self.rules.values():
            if any(_is_wildcard_pattern(v) for v in r.preconditions.values()):
                continue
            eff_sig = tuple(sorted((k, repr(v)) for k, v in r.effects.items()))
            grouped.setdefault((r.action_id, eff_sig), []).append(r)

        promoted = 0
        for (aid, eff_sig), bucket in grouped.items():
            if len(bucket) < 2:
                continue
            shared_keys = set(bucket[0].preconditions.keys())
            for r in bucket[1:]:
                shared_keys &= set(r.preconditions.keys())
            if not shared_keys:
                continue
            abstract_pre: dict[str, Any] = {}
            has_wildcard = False
            var_idx = 0
            for k in sorted(shared_keys):
                vals = {repr(r.preconditions[k]) for r in bucket}
                if len(vals) == 1:
                    abstract_pre[k] = bucket[0].preconditions[k]
                else:
                    abstract_pre[k] = f"?{k}_{var_idx}"
                    var_idx += 1
                    has_wildcard = True
            if not has_wildcard:
                continue
            digest = hashlib.blake2b(
                f"gen:{aid}:{sorted(abstract_pre.keys())}:{eff_sig}".encode(), digest_size=6
            ).hexdigest()
            rid = f"gen_{digest}"
            if rid not in self.rules and len(self.rules) < _MAX_RULES:
                gen_rule = SymbolicTransitionRule(
                    rule_id=rid,
                    action_id=aid,
                    param_pattern=dict(bucket[0].param_pattern),
                    preconditions=abstract_pre,
                    effects=dict(bucket[0].effects),
                    occurrences=sum(r.occurrences for r in bucket),
                    contradictions=sum(r.contradictions for r in bucket),
                )
                self.rules[rid] = gen_rule
                promoted += 1
                if workspace is not None:
                    self.sync_to_workspace(workspace, rule=gen_rule)
        return promoted

    def is_dead_end(
        self,
        state_sig: bytes,
        action_id: str | int,
        params: Mapping[str, Any] | None = None,
    ) -> bool:
        pkey = canonical_param_key(params)
        rec = self.experience_ledger.get((state_sig, action_id, pkey))
        return rec is not None and rec.is_proven_dead_end

    def is_prefix_failed(
        self,
        state_sig: bytes,
        action_id: str | int,
        params: Mapping[str, Any] | None = None,
        next_step: tuple[str | int, Mapping[str, Any] | None] | None = None,
    ) -> bool:
        if self.is_dead_end(state_sig, action_id, params):
            return True
        pkey = canonical_param_key(params)
        tok = (action_id, pkey)
        if (state_sig, (tok,)) in self.failed_prefixes:
            return True
        if next_step is not None:
            nxt_tok = (next_step[0], canonical_param_key(next_step[1]))
            if (state_sig, (tok, nxt_tok)) in self.failed_prefixes:
                return True
        edges = self.transition_graph.get(state_sig)
        if edges and tok in edges:
            edge = edges[tok]
            if edge.is_failure and edge.changed_count == 0:
                return True
            nxt_edges = self.transition_graph.get(edge.next_sig, {})
            if len(nxt_edges) >= 2 and all(e.is_failure for e in nxt_edges.values()):
                return True
        return False

    def _plan_from_skills(
        self,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        if not self.consolidated_skills:
            return None
        state_sig = observation.resolved_signature()
        ranked = sorted(
            self.consolidated_skills.values(),
            key=lambda s: (
                s.alpha_success / max(1.0, s.alpha_success + s.beta_failure),
                s.invocation_count,
            ),
            reverse=True,
        )
        has_pg = (
            isinstance(observation.metadata, Mapping) and "perceptual_graph" in observation.metadata
        )
        for skill in ranked:
            if skill.alpha_success <= skill.beta_failure:
                continue
            if has_pg and "win_macro" not in (skill.tags or ()):
                continue
            seq = (skill.properties or {}).get("sequence")
            if not isinstance(seq, list) or not seq:
                continue
            step0 = seq[0]
            if not isinstance(step0, dict) or "action_id" not in step0:
                continue
            aid0 = step0["action_id"]
            if aid0 not in avail_set:
                continue
            pre0 = step0.get("preconditions")
            if isinstance(pre0, dict) and pre0:
                # Match scalar preconditions present in observation.facts
                mismatch = any(
                    k in observation.facts and observation.facts[k] != v for k, v in pre0.items()
                )
                if mismatch:
                    continue
            prm0 = step0.get("params")
            nxt_pair = None
            if len(seq) >= 2 and isinstance(seq[1], dict) and "action_id" in seq[1]:
                nxt_pair = (seq[1]["action_id"], seq[1].get("params"))
            if self.is_prefix_failed(
                state_sig, aid0, prm0, next_step=nxt_pair
            ) or self._is_fatal_step(observation, aid0, prm0):
                continue
            steps = [
                PlannedStep(
                    action_id=s["action_id"],
                    params=dict(s["params"]) if isinstance(s.get("params"), dict) else None,
                    rule_id=str(skill.id),
                )
                for s in seq
                if isinstance(s, dict) and s.get("action_id") in avail_set
            ]
            if not steps:
                continue
            goal_label = str((skill.properties or {}).get("goal_id") or skill.skill_name)
            stream = compile_symbolic_plan_to_stream(steps, goal_id=goal_label)
            if execute_in_vm:
                vm_out = execute_instruction_stream_sync(
                    stream, workspace=workspace, services=services
                )
                if vm_out is not None and "action_id" in vm_out:
                    steps[0].action_id = vm_out["action_id"]
            self.active_skill_id = skill.id
            self.active_plan_queue = deque(steps[1:])
            return PlannedExecution(
                steps=steps,
                goal_id=goal_label,
                instruction_stream=stream,
                branch="consolidated_skill",
                source_skill_id=skill.id,
                confidence=float(skill.success_rate),
            )
        return None

    def _is_oscillating_partial_step(
        self,
        start_sig: bytes,
        first_step: PlannedStep,
        *,
        reaches_top_goal: bool,
    ) -> bool:
        """Reject non-terminal heuristic/subgoal steps that ping-pong over recently visited states."""
        if reaches_top_goal or not self.transition_graph:
            return False
        pkey = canonical_param_key(first_step.params)
        edge = self.transition_graph.get(start_sig, {}).get((first_step.action_id, pkey))
        if edge is None:
            return False
        if edge.next_sig == start_sig or edge.changed_count == 0:
            return True
        if not self.episode_trajectory:
            return False
        prev_traj_sig = self.episode_trajectory[-1][0]
        recent_sigs = [t[0] for t in self.episode_trajectory[-6:]]
        if edge.next_sig == prev_traj_sig and (
            self._state_visit_counts.get(edge.next_sig, 0) >= 2
            or (len(recent_sigs) >= 3 and len(set(recent_sigs[-4:])) <= 2)
        ):
            return True
        if (
            len(recent_sigs) >= 4
            and self._state_visit_counts.get(edge.next_sig, 0) >= 3
            and edge.next_sig in recent_sigs
        ):
            return True
        return False

    def _plan_multi_step_rules(
        self,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        override_goals: Sequence[GoalSpec] | None = None,
        max_depth: int = 5,
        max_expansions: int = 128,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        goals = (
            list(override_goals)
            if override_goals is not None
            else (list(observation.goals) or list(self.goals.values()))
        )
        if not goals or not self.rules:
            return None
        primary = goals[0]
        d0 = primary.evaluate_distance(observation.facts)
        if d0 <= 1e-9:
            return None

        start_sig = observation.resolved_signature()
        active_rules = [
            r for r in self.rules.values() if r.action_id in avail_set and r.confidence >= 0.45
        ]
        if not active_rules:
            return None

        counter = 0
        pq: list[tuple[float, int, int, dict[str, Any], list[PlannedStep]]] = [
            (d0, 0, 0, dict(observation.facts), [])
        ]
        visited: set[bytes] = {start_sig}
        best_path: list[PlannedStep] | None = None
        best_dist = d0
        expansions = 0

        while pq and expansions < max_expansions:
            _, g_cost, _, cur_facts, path = heapq.heappop(pq)
            expansions += 1
            if len(path) >= max_depth:
                continue
            for rule in active_rules:
                if len(path) == 0 and self.is_prefix_failed(
                    start_sig, rule.action_id, rule.param_pattern
                ):
                    continue
                nxt_facts = rule.apply_to_facts(cur_facts)
                if nxt_facts is None:
                    continue
                nxt_sig = canonical_state_signature(nxt_facts)
                if nxt_sig in visited:
                    continue
                step = PlannedStep(
                    action_id=rule.action_id,
                    params=dict(rule.param_pattern) if rule.param_pattern else None,
                    rule_id=rule.rule_id,
                    expected_effects=dict(rule.effects),
                )
                d_nxt = primary.evaluate_distance(nxt_facts)
                first_step = path[0] if path else step
                reaches_top_goal = bool(d_nxt <= 1e-9 and override_goals is None)
                if not path and self._is_oscillating_partial_step(
                    start_sig, first_step, reaches_top_goal=reaches_top_goal
                ):
                    continue
                visited.add(nxt_sig)
                nxt_path = [*path, step]
                if d_nxt < best_dist - 1e-6:
                    best_dist = d_nxt
                    best_path = nxt_path
                if d_nxt <= 1e-9:
                    best_path = nxt_path
                    break
                counter += 1
                heapq.heappush(
                    pq, (d_nxt + (g_cost + 1) * 0.25, g_cost + 1, counter, nxt_facts, nxt_path)
                )
            if best_path is not None and best_dist <= 1e-9:
                break

        if not best_path:
            return None
        if self._is_oscillating_partial_step(
            start_sig,
            best_path[0],
            reaches_top_goal=bool(best_dist <= 1e-9 and override_goals is None),
        ):
            return None
        stream = compile_symbolic_plan_to_stream(best_path, goal_id=primary.goal_id)
        if execute_in_vm:
            execute_instruction_stream_sync(stream, workspace=workspace, services=services)
        self.active_plan_queue = deque(best_path[1:])
        return PlannedExecution(
            steps=best_path,
            goal_id=primary.goal_id,
            instruction_stream=stream,
            branch="multi_step_symbolic_plan",
            confidence=max(0.5, 1.0 - (best_dist / max(1.0, d0))),
        )

    def _plan_with_subgoal_stack(
        self,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        """Backward-chain unmet rule preconditions onto `subgoal_stack` and plan subgoals."""
        self._pop_satisfied_subgoals(observation.facts)
        if self.subgoal_stack:
            sub_exec = self._plan_multi_step_rules(
                observation,
                avail_set,
                override_goals=[self.subgoal_stack[-1]],
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if sub_exec is not None:
                return sub_exec
            if (
                len(self.episode_trajectory) >= 4
                and len({t[0] for t in self.episode_trajectory[-4:]}) <= 2
            ):
                self.subgoal_stack.pop()

        goals = list(observation.goals) or list(self.goals.values())
        if not goals or not self.rules:
            return None
        primary = goals[0]
        unmet_goal = {
            k: v for k, v in primary.target_facts.items() if observation.facts.get(k) != v
        }
        if not unmet_goal:
            return None

        start_sig = observation.resolved_signature()
        active_ids = {s.goal_id for s in self.subgoal_stack}
        for rule in sorted(self.rules.values(), key=lambda r: -r.confidence):
            if rule.action_id not in avail_set or rule.confidence < 0.45:
                continue
            if not any(rule.effects.get(k) == v for k, v in unmet_goal.items()):
                continue
            unmet_pre = {
                pk: pv
                for pk, pv in rule.preconditions.items()
                if not _is_wildcard_pattern(pv) and observation.facts.get(pk) != pv
            }
            if not unmet_pre:
                continue
            sg_id = f"subgoal_{rule.rule_id}"
            if sg_id not in active_ids and len(self.subgoal_stack) < 6:
                self.subgoal_stack.append(
                    GoalSpec(
                        goal_id=sg_id,
                        target_facts=unmet_pre,
                        description=f"Satisfy preconditions for {rule.action_id}",
                    )
                )
            sub_exec = self._plan_multi_step_rules(
                observation,
                avail_set,
                override_goals=[self.subgoal_stack[-1]],
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if sub_exec is not None:
                first_step = sub_exec.steps[0]
                if not self.is_prefix_failed(start_sig, first_step.action_id, first_step.params):
                    return sub_exec
            if sg_id not in active_ids:
                break
        return None

    @staticmethod
    def _facts_match_pattern(facts: Mapping[str, Any], pattern: Mapping[str, Any]) -> bool:
        for k, v in pattern.items():
            if _is_wildcard_pattern(v):
                if k not in facts or facts[k] is None:
                    return False
            elif facts.get(k) != v:
                return False
        return True

    def _is_memory_blocked(self, facts: Mapping[str, Any], action_id: str | int) -> bool:
        """Return True if a persisted or seeded HARD `ConstraintNode` blocks this action."""
        for node in self.memory_constraints.values():
            if str(getattr(node, "enforcement", "HARD")).upper() != "HARD":
                continue
            props = node.properties or {}
            if "action_id" not in props or props["action_id"] != action_id:
                continue
            pre = props.get("preconditions")
            if not isinstance(pre, Mapping) or self._facts_match_pattern(facts, pre):
                return True
        return False

    def _score_memory_prior(
        self,
        observation: SymbolicObservation,
        action_id: str | int,
        params: Mapping[str, Any] | None,
    ) -> float:
        """Score seeded/persisted `BeliefNode` and SOFT `ConstraintNode` priors domain-blindly."""
        score = 0.0
        facts = observation.facts
        aid_str = str(action_id).lower()
        for cn in self.memory_constraints.values():
            if str(getattr(cn, "enforcement", "HARD")).upper() == "HARD":
                continue
            props = cn.properties or {}
            if props.get("action_id") == action_id:
                pre = props.get("preconditions")
                if not isinstance(pre, Mapping) or self._facts_match_pattern(facts, pre):
                    score += float(props.get("bias", -0.5))

        for bn in self.memory_beliefs.values():
            conf = float(
                bn.epistemic_confidence
                if bn.epistemic_confidence is not None
                else bn.uncertainty.confidence
            )
            props = bn.properties or {}
            if "action_id" in props:
                if props["action_id"] != action_id:
                    continue
                if isinstance(prm_req := props.get("params"), Mapping) and (params or {}) != dict(
                    prm_req
                ):
                    continue
                pre = props.get("preconditions")
                if isinstance(pre, Mapping) and not self._facts_match_pattern(facts, pre):
                    continue
                if "bias" in props:
                    score += float(props["bias"]) * conf
                elif str(bn.belief_type).lower() in ("constraint", "warning", "negative"):
                    score -= 0.6 * conf
                else:
                    score += 0.35 * conf
            elif bn.claim and aid_str and aid_str in bn.claim.lower().split():
                if str(bn.belief_type).lower() in ("constraint", "warning", "negative"):
                    score -= 0.4 * conf
                elif str(bn.belief_type).lower() in ("strategic", "preference", "procedural"):
                    score += 0.25 * conf
        return score

    @staticmethod
    def _extract_binding_attr_sig(
        action_id: str | int,
        params: Mapping[str, Any] | None,
        metadata: Mapping[str, Any] | None,
    ) -> bytes | None:
        """Extract canonical structural attribute signature for a parameterized binding."""
        if not params or not isinstance(metadata, Mapping):
            return None
        b_attrs = metadata.get("binding_attributes")
        if not isinstance(b_attrs, Mapping):
            return None
        pkey = canonical_param_key(params)
        raw = b_attrs.get(f"{action_id}:{pkey}") or b_attrs.get(pkey)
        if isinstance(raw, Mapping) and raw:
            return canonical_state_signature(raw)
        return None

    def _score_candidate_exploration(
        self,
        observation: SymbolicObservation,
        action_id: str | int,
        params: Mapping[str, Any] | None,
    ) -> float:
        """Compute EES Information Gain + memory prior + conflict-modulated progress + novelty."""
        from hbllm.hcir.world.epistemic_experiment import EpistemicExperimentSelector

        pkey = canonical_param_key(params)
        p_dict = dict(params) if params else {}
        matching_rules = [
            r
            for r in self.rules.values()
            if r.action_id == action_id and r.param_pattern == p_dict and r.confidence >= 0.25
        ]
        ig_bits = 0.0
        if len(matching_rules) >= 2:
            priors = {r.rule_id: max(0.05, r.confidence) for r in matching_rules}
            outcomes_by_hyp: dict[str, dict[str, float]] = {}
            for r in matching_rules:
                if r.matches(observation.facts):
                    eff_sig = canonical_state_signature(r.effects).hex()[:8]
                    outcomes_by_hyp[r.rule_id] = {
                        eff_sig: r.confidence,
                        "no_change": 1.0 - r.confidence,
                    }
                else:
                    outcomes_by_hyp[r.rule_id] = {"no_change": 0.9, "unexpected": 0.1}
            ig_bits, _, _, _, _ = EpistemicExperimentSelector.compute_expected_information_gain(
                priors, outcomes_by_hyp
            )

        matching_recs = [
            rec
            for (_, rec_aid, rec_pk), rec in self.experience_ledger.items()
            if rec_aid == action_id and rec_pk == pkey
        ]
        global_attempts = sum(rec.attempts for rec in matching_recs)
        global_mutations = sum(rec.mutation_count + rec.success_count for rec in matching_recs)
        aid_inert_penalty = 0.0
        aid_globally_inert = False
        if pkey and len(observation.resolved_action_ids()) > 1:
            aid_recs = [
                rec
                for (_, rec_aid, _), rec in self.experience_ledger.items()
                if rec_aid == action_id
            ]
            aid_attempts = sum(rec.attempts for rec in aid_recs)
            aid_mutations = sum(rec.mutation_count + rec.success_count for rec in aid_recs)
            if aid_attempts >= 6 and aid_mutations == 0:
                aid_globally_inert = True
                aid_inert_penalty = 1.25
        adj_feats = {
            int(v)
            for k, v in observation.facts.items()
            if k.startswith("nbr_") and isinstance(v, int) and v > 0
        }
        b_key = (action_id, pkey)
        unprobed_adj = any(
            b_key not in self._probed_feature_actions.get(fv, set()) for fv in adj_feats
        )
        is_uncalibrated = (
            not pkey
            and b_key not in self._motion_vectors
            and b_key not in self._metric_vectors
            and b_key not in self._non_motion_actions
            and b_key not in self._se2_model.effects
        )
        param_div_bonus = 0.0
        if pkey and global_attempts == 0 and isinstance(params, Mapping):
            num_here = {
                str(k): float(v)
                for k, v in params.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            if num_here:
                inert_q = self._inert_param_vecs.get(action_id)
                if inert_q:
                    min_d = min(
                        sum((num_here[k] - float(r_prm[k])) ** 2 for k in num_here if k in r_prm)
                        ** 0.5
                        for r_prm in inert_q
                    )
                    param_div_bonus = 0.20 + min(0.25, 0.01 * min_d)
                else:
                    param_div_bonus = 0.20

        first_try_bonus = (
            1.5
            if is_uncalibrated
            else (
                param_div_bonus
                if param_div_bonus > 0.0
                else (0.35 if unprobed_adj else (0.02 if global_attempts == 0 else 0.0))
            )
        )
        inert_penalty = (
            0.10
            if (
                not is_uncalibrated
                and not unprobed_adj
                and global_attempts >= 1
                and global_mutations == 0
            )
            else 0.0
        )
        progress_weight = max(0.0, 1.0 - self.conflict_level)
        bias = 0.0 if is_uncalibrated else self._action_progress_bias.get((action_id, pkey), 0.0)
        mem_prior = self._score_memory_prior(observation, action_id, params)
        recency_penalty = 0.0
        if pkey and self.episode_trajectory:
            recent_same = sum(
                1
                for item in self.episode_trajectory[-16:]
                if item[1] == action_id and item[2] == pkey
            )
            if recent_same >= 2:
                recency_penalty = 0.55 * float(recent_same - 1)
        lifted_bonus = 0.0
        attr_sig = self._extract_binding_attr_sig(action_id, params, observation.metadata)
        if attr_sig is not None:
            lstats = self._lifted_class_stats.get((action_id, attr_sig))
            if lstats is not None and lstats[0] >= 1.0:
                mut_rate = lstats[1] / lstats[0]
                mean_gd = lstats[2] / lstats[0]
                if lstats[0] >= 2.0 and lstats[1] == 0.0:
                    first_try_bonus = min(first_try_bonus, 0.02)
                    lifted_bonus = -0.75
                elif mut_rate > 0.0:
                    lifted_bonus = 0.40 * mut_rate + 0.50 * max(0.0, mean_gd)
        return (
            0.65 * progress_weight * bias
            + 0.35 * ig_bits
            + mem_prior
            + (0.0 if aid_globally_inert else first_try_bonus)
            + lifted_bonus
            - inert_penalty
            - aid_inert_penalty
            - recency_penalty
        )

    def _is_fatal_step(
        self,
        observation: SymbolicObservation,
        action_id: str | int,
        params: Mapping[str, Any] | None,
    ) -> bool:
        has_dynamic_fatal = self._entity_tracker.has_moving_or_occluded_fatal(
            self._fatal_features, self._fatal_shapes
        )
        if (
            not self._fatal_features
            and not self._fatal_positions
            and not self._fatal_shapes
            and not has_dynamic_fatal
        ):
            return False
        pg = (
            observation.metadata.get("perceptual_graph")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        if not isinstance(pg, Mapping):
            return False
        ego = pg.get("ego")
        vec = self._motion_vectors.get((action_id, canonical_param_key(params)))
        if not ego or vec is None:
            return False
        cur = (int(ego[0]), int(ego[1]))
        nxt = (cur[0] + vec[0], cur[1] + vec[1])
        if nxt in self._fatal_positions:
            return True
        if has_dynamic_fatal:
            shape_hw = pg.get("shape") or (32, 32)
            barriers = {tuple(pt) for pt in (pg.get("barriers") or ())}
            if not self._entity_tracker.is_grid_step_safe(
                (int(shape_hw[0]), int(shape_hw[1])),
                cur,
                nxt,
                blocked_cells=barriers,
                fatal_features=self._fatal_features,
                fatal_shapes=self._fatal_shapes,
            ):
                return True
        for ent in pg.get("entities") or ():
            ef = int(ent.get("feat", -1))
            sz = int(ent.get("size", 1))
            raw_shp = ent.get("shape")
            shp_hit = (
                sz >= 2
                and isinstance(raw_shp, (list, tuple))
                and len(raw_shp) == 2
                and (int(raw_shp[0]), int(raw_shp[1])) in self._fatal_shapes
            )
            if not (ef in self._fatal_features or shp_hit):
                continue
            ent_cells = {
                tuple(pt) for pt in (ent.get("cells") or (ent.get("pos", ()),)) if len(pt) == 2
            }
            if nxt in ent_cells:
                return True
        return False

    def _plan_frontier_discovery(
        self,
        observation: SymbolicObservation,
        candidates: Sequence[tuple[str | int, dict[str, Any] | None]],
    ) -> PlannedExecution | None:
        start_sig = observation.resolved_signature()
        # First prefer untried safe candidate ranked by EES Information Gain + novelty + progress
        edges0 = self.transition_graph.get(start_sig, {})
        untried = [
            (
                self._score_candidate_exploration(observation, aid, prm),
                idx,
                aid,
                prm,
            )
            for idx, (aid, prm) in enumerate(candidates)
            if (aid, canonical_param_key(prm)) not in edges0
            and not self.is_prefix_failed(start_sig, aid, prm)
            and not self._is_memory_blocked(observation.facts, aid)
            and not self._is_fatal_step(observation, aid, prm)
        ]
        stalled_param_aid: str | int | None = None
        fallback_untried: PlannedExecution | None = None
        if untried:
            untried.sort(key=lambda item: (-round(item[0], 6), item[1]))
            best_score, _, best_aid, best_prm = untried[0]
            multi_action = len(observation.resolved_action_ids()) > 1
            recent_noop_param = bool(
                multi_action
                and best_prm is not None
                and len(self.episode_trajectory) >= 4
                and all(
                    t[1] == best_aid and t[2] != "" and t[4] == 0
                    for t in self.episode_trajectory[-4:]
                )
            )
            step = PlannedStep(action_id=best_aid, params=best_prm, rule_id="explore_untried")
            stream = compile_symbolic_plan_to_stream([step], goal_id="epistemic_discovery")
            cand_exec = PlannedExecution(
                steps=[step],
                goal_id="epistemic_discovery",
                instruction_stream=stream,
                branch="epistemic_untried",
                confidence=0.6,
            )
            if multi_action and best_prm is not None and (recent_noop_param or best_score < -0.5):
                stalled_param_aid = best_aid
                fallback_untried = cand_exec
            else:
                return cand_exec

        if not self.transition_graph:
            return fallback_untried
        cand_map = {(aid, canonical_param_key(prm)): (aid, prm) for aid, prm in candidates}
        active_cand_count = max(
            1,
            sum(
                1
                for (aid_c, _), (_, prm_c) in cand_map.items()
                if not (
                    stalled_param_aid is not None
                    and aid_c == stalled_param_aid
                    and prm_c is not None
                )
            ),
        )
        queue: deque[tuple[bytes, list[PlannedStep]]] = deque([(start_sig, [])])
        visited: set[bytes] = {start_sig}
        progress_w = max(0.0, 1.0 - self.conflict_level)
        while queue and len(visited) < 512:
            sig, path = queue.popleft()
            if len(path) >= 12:
                continue
            out_edges = self.transition_graph.get(sig, {})
            has_unexplored = (
                any(
                    (aid_c, pk_c) not in out_edges
                    and not (
                        stalled_param_aid is not None
                        and aid_c == stalled_param_aid
                        and prm_c is not None
                    )
                    for (aid_c, pk_c), (_, prm_c) in cand_map.items()
                )
                if stalled_param_aid is not None
                else len(out_edges) < active_cand_count
            )
            if sig != start_sig and has_unexplored and path:
                first = path[0]
                if not self.is_prefix_failed(start_sig, first.action_id, first.params):
                    stream = compile_symbolic_plan_to_stream(path, goal_id="frontier_discovery")
                    return PlannedExecution(
                        steps=path,
                        goal_id="frontier_discovery",
                        instruction_stream=stream,
                        branch="frontier_discovery",
                        confidence=0.55,
                    )
            ordered_edges = sorted(
                out_edges.items(),
                key=lambda kv: (
                    self._state_visit_counts.get(kv[1].next_sig, 0)
                    if self.conflict_level >= 0.5
                    else 0,
                    -progress_w * self._action_progress_bias.get(kv[0], 0.0),
                ),
            )
            for (aid, pkey), edge in ordered_edges:
                if edge.is_failure or edge.changed_count <= 0 or edge.next_sig in visited:
                    continue
                if (sig, ((aid, pkey),)) in self.failed_prefixes:
                    continue
                visited.add(edge.next_sig)
                prm = self._param_registry.get(pkey)
                queue.append(
                    (
                        edge.next_sig,
                        [*path, PlannedStep(action_id=aid, params=prm, rule_id="frontier_hop")],
                    )
                )
        return fallback_untried

    def _build_stream_execution(
        self,
        steps: list[PlannedStep],
        *,
        goal_id: str,
        branch: str,
        confidence: float,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution:
        stream = compile_symbolic_plan_to_stream(steps, goal_id=goal_id)
        if execute_in_vm:
            execute_instruction_stream_sync(stream, workspace=workspace, services=services)
        self.active_plan_queue = deque(steps[1:])
        return PlannedExecution(
            steps=steps,
            goal_id=goal_id,
            instruction_stream=stream,
            branch=branch,
            confidence=confidence,
        )

    def _plan_kinematic_detour(
        self,
        observation: SymbolicObservation,
        pg: Mapping[str, Any],
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        ax = observation.facts.get("agent_x")
        ay = observation.facts.get("agent_y")
        if not isinstance(ax, (int, float)) or not isinstance(ay, (int, float)):
            return None
        metric_acts = [
            (aid, self._param_registry.get(pk), vec)
            for (aid, pk), vec in self._metric_vectors.items()
            if aid in avail_set
            and not self.is_prefix_failed(observation.resolved_signature(), aid, None)
        ]
        if len(metric_acts) < 2:
            return None
        shape = pg.get("shape") or (10, 10)
        H, W = int(shape[0]), int(shape[1])
        obstacles = {tuple(pt) for pt in (pg.get("barriers") or ())}
        entities = [
            e
            for e in (pg.get("entities") or ())
            if int(e.get("feat", -1)) not in self._fatal_features
        ]
        targets = [e for e in entities if int(e.get("count", 0)) == 1 and e.get("reachable")]
        if not targets:
            targets = entities
        if not targets:
            return None
        tr, tc = tuple(targets[0]["pos"])
        gx, gy = float(tc) + 0.5, (float(H) - 0.5) - float(tr)
        start = (round(float(ax), 2), round(float(ay), 2))
        h0 = ((start[0] - gx) ** 2 + (start[1] - gy) ** 2) ** 0.5
        pq: list[tuple[float, float, int, tuple[float, float], list[PlannedStep]]] = [
            (h0, 0.0, 0, start, [])
        ]
        visited: set[tuple[float, float]] = {start}
        best_path: list[PlannedStep] | None = None
        best_h = h0
        ctr = 0
        expansions = 0
        while pq and expansions < 420:
            _, g_cost, _, (cx, cy), path = heapq.heappop(pq)
            expansions += 1
            cur_h = ((cx - gx) ** 2 + (cy - gy) ** 2) ** 0.5
            if cur_h <= 0.7 and path:
                best_path = path
                break
            if len(path) >= 28:
                continue
            blocked_here = self._metric_step_blocked.get((cx, cy), set())
            for aid, prm, (dx, dy) in metric_acts:
                pkey = canonical_param_key(prm)
                if (aid, pkey) in blocked_here:
                    continue
                nx = round(cx + dx, 2)
                ny = round(cy + dy, 2)
                if not (0.5 <= nx <= float(W) - 0.5 and 0.5 <= ny <= float(H) - 0.5):
                    continue
                rr = max(0, min(H - 1, int(round((float(H) - 0.5) - ny))))
                cc = max(0, min(W - 1, int(round(nx - 0.5))))
                if (rr, cc) in obstacles:
                    continue
                nkey = (nx, ny)
                if nkey in visited:
                    continue
                visited.add(nkey)
                nh = ((nx - gx) ** 2 + (ny - gy) ** 2) ** 0.5
                step = PlannedStep(action_id=aid, params=prm, rule_id="kinematic_detour")
                nxt_path = [*path, step]
                if nh < best_h - 1e-4:
                    best_h = nh
                    best_path = nxt_path
                ctr += 1
                step_cost = max(0.1, (dx * dx + dy * dy) ** 0.5)
                heapq.heappush(
                    pq, (g_cost + step_cost + nh, g_cost + step_cost, ctr, nkey, nxt_path)
                )
        if not best_path:
            return None
        return self._build_stream_execution(
            best_path,
            goal_id="kinematic_detour",
            branch="kinematic_detour_plan",
            confidence=0.85,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )

    def _plan_coupled_transfer(
        self,
        pg: Mapping[str, Any],
        move_acts: list[tuple[str | int, dict[str, Any] | None, tuple[int, int]]],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        if not self._coupled_features or not move_acts:
            return None
        ego = pg.get("ego")
        shape = pg.get("shape")
        if not ego or not shape:
            return None
        H, W = int(shape[0]), int(shape[1])
        er0, ec0 = int(ego[0]), int(ego[1])
        obstacles = {tuple(pt) for pt in (pg.get("barriers") or ())}
        entities = list(pg.get("entities") or ())
        occ_entities = self._entity_tracker.occluded_entities()
        if occ_entities:
            entities.extend(occ_entities)
        movable = [
            e
            for e in entities
            if int(e.get("feat", -1)) in self._coupled_features and e.get("reachable")
        ]
        if not movable:
            return None
        m_ent = movable[0]
        m_feat = int(m_ent["feat"])
        br0, bc0 = int(m_ent["pos"][0]), int(m_ent["pos"][1])
        targets = [
            e
            for e in entities
            if int(e.get("feat", -1)) != m_feat
            and int(e.get("feat", -1)) not in self._fatal_features
            and int(e.get("count", 0)) == 1
            and e.get("reachable")
        ]
        if not targets:
            return None
        targets.sort(
            key=lambda e: (
                0 if int(e.get("feat", -1)) in self._terminal_success_features else 1,
                abs(int(e["pos"][0]) - br0) + abs(int(e["pos"][1]) - bc0),
            )
        )
        tpos = (int(targets[0]["pos"][0]), int(targets[0]["pos"][1]))
        fatal_static = {
            tuple(e["pos"]) for e in entities if int(e.get("feat", -1)) in self._fatal_features
        } | self._fatal_positions

        start = (br0, bc0, er0, ec0)
        cache_key = (br0, bc0, er0, ec0, tpos)
        if cache_key in self._coupled_unsolvable:
            return None
        h0 = abs(br0 - tpos[0]) + abs(bc0 - tpos[1])
        pq: list[tuple[int, int, int, tuple[int, int, int, int], list[PlannedStep]]] = [
            (h0, 0, 0, start, [])
        ]
        seen: set[tuple[int, int, int, int]] = {start}
        ctr = 0
        expansions = 0
        while pq and expansions < 650:
            _, g_cost, _, (br, bc, ar, ac), path = heapq.heappop(pq)
            expansions += 1
            if (br, bc) == tpos and path:
                return self._build_stream_execution(
                    path,
                    goal_id="coupled_transfer",
                    branch="coupled_transfer_plan",
                    confidence=0.9,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
            if len(path) >= 32:
                continue
            for aid, prm, (dr, dc) in move_acts:
                nar, nac = ar + dr, ac + dc
                if not (0 <= nar < H and 0 <= nac < W):
                    continue
                if (nar, nac) in obstacles or (nar, nac) in fatal_static:
                    continue
                if (nar, nac) == (br, bc):
                    nbr, nbc = br + dr, bc + dc
                    if not (0 <= nbr < H and 0 <= nbc < W):
                        continue
                    if (nbr, nbc) in obstacles or (nbr, nbc) in fatal_static:
                        continue
                    # Prune corner-locked displaced box states early unless at target
                    if (nbr, nbc) != tpos:
                        v_blk = (nbr - 1, nbc) in obstacles or (nbr + 1, nbc) in obstacles
                        h_blk = (nbr, nbc - 1) in obstacles or (nbr, nbc + 1) in obstacles
                        if v_blk and h_blk:
                            continue
                    nxt = (nbr, nbc, nar, nac)
                else:
                    nxt = (br, bc, nar, nac)
                if nxt not in seen:
                    seen.add(nxt)
                    ctr += 1
                    h_b = abs(nxt[0] - tpos[0]) + abs(nxt[1] - tpos[1])
                    h_a = abs(nxt[2] - nxt[0]) + abs(nxt[3] - nxt[1])
                    heapq.heappush(
                        pq,
                        (
                            g_cost + 1 + 2 * h_b + (1 if h_a > 2 else 0),
                            g_cost + 1,
                            ctr,
                            nxt,
                            [*path, PlannedStep(action_id=aid, params=prm, rule_id="coupled_step")],
                        ),
                    )
        self._coupled_unsolvable.add(cache_key)
        return None

    def _plan_entity_pursuit(
        self,
        observation: SymbolicObservation,
        pg: Mapping[str, Any],
        avail_set: set[str | int],
        move_acts: list[tuple[str | int, dict[str, Any] | None, tuple[int, int]]],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        ego = pg.get("ego")
        shape = pg.get("shape")
        if not ego or not shape or not move_acts:
            return None
        H, W = int(shape[0]), int(shape[1])
        mr, mc = int(ego[0]), int(ego[1])
        obstacles = {tuple(pt) for pt in (pg.get("barriers") or ())}
        entities = list(pg.get("entities") or ())
        occ_entities = self._entity_tracker.occluded_entities()
        if occ_entities:
            entities.extend(occ_entities)
        has_dynamic_fatal = self._entity_tracker.has_moving_or_occluded_fatal(
            self._fatal_features, self._fatal_shapes
        )
        non_motion = [
            (aid, self._param_registry.get(pk))
            for (aid, pk) in sorted(self._non_motion_actions, key=lambda x: str(x[0]))
            if aid in avail_set
            and not self._is_memory_blocked(observation.facts, aid)
            and not self.is_prefix_failed(observation.resolved_signature(), aid, None)
        ]

        step_stride = max(1, max((abs(dr) + abs(dc) for _, _, (dr, dc) in move_acts), default=1))
        # 1. If already adjacent to an un-probed reachable entity, test calibrated non-motion actions first
        sep_count = int(observation.facts.get("sep_count", 0) or 0)
        adj_entities = [
            e
            for e in entities
            if int(e.get("feat", -1)) not in self._fatal_features
            and 1 <= abs(int(e["pos"][0]) - mr) + abs(int(e["pos"][1]) - mc) <= step_stride
        ]
        adj_entities.sort(
            key=lambda e: (
                0 if int(e.get("feat", -1)) in self._terminal_success_features else 1,
                0 if (sep_count > 0 and e.get("paired")) else 1,
                0 if int(e.get("count", 0)) == 1 else 1,
            )
        )
        for ent in adj_entities:
            epos = (int(ent["pos"][0]), int(ent["pos"][1]))
            ef = int(ent["feat"])
            if (epos, ef) in self._entity_probe_done:
                continue
            probed = self._probed_entity_actions.get((epos, ef), set())
            for nm_aid, nm_prm in non_motion:
                nm_key = (nm_aid, canonical_param_key(nm_prm))
                if nm_key not in probed:
                    step = PlannedStep(action_id=nm_aid, params=nm_prm, rule_id="probe_entity_adj")
                    return self._build_stream_execution(
                        [step],
                        goal_id="entity_probe",
                        branch="epistemic_entity_probe",
                        confidence=0.75,
                        workspace=workspace,
                        services=services,
                        execute_in_vm=execute_in_vm,
                    )

        # 2. Rank reachable candidate target entities cleanly by Spelke priors + novelty
        def _ent_cells(ent_obj: Mapping[str, Any]) -> set[tuple[int, int]]:
            return {
                (int(pt[0]), int(pt[1]))
                for pt in (ent_obj.get("cells") or (ent_obj.get("pos", ()),))
                if len(pt) == 2
            }

        def _is_fatal_ent(ent_obj: Mapping[str, Any]) -> bool:
            ef_e = int(ent_obj.get("feat", -1))
            sz_e = int(ent_obj.get("size", 1))
            raw_shp = ent_obj.get("shape")
            shp_hit = (
                sz_e >= 2
                and isinstance(raw_shp, (list, tuple))
                and len(raw_shp) == 2
                and (int(raw_shp[0]), int(raw_shp[1])) in self._fatal_shapes
            )
            return ef_e in self._fatal_features or shp_hit

        def _is_success_ent(ent_obj: Mapping[str, Any]) -> bool:
            ef_e = int(ent_obj.get("feat", -1))
            sz_e = int(ent_obj.get("size", 1))
            raw_shp = ent_obj.get("shape")
            shp_hit = (
                sz_e >= 2
                and isinstance(raw_shp, (list, tuple))
                and len(raw_shp) == 2
                and (int(raw_shp[0]), int(raw_shp[1])) in self._terminal_success_shapes
            )
            return ef_e in self._terminal_success_features or shp_hit

        fatal_cells: set[tuple[int, int]] = set(self._fatal_positions)
        for e in entities:
            if _is_fatal_ent(e):
                fatal_cells.update(_ent_cells(e))
        has_locked_or_sep = sep_count > 0 or bool(self._step_blocked_targets)
        candidates: list[tuple[tuple[int, int, int, int, int, int], dict[str, Any]]] = []
        for ent in entities:
            ef = int(ent.get("feat", -1))
            if not ent.get("reachable") and ef >= 0:
                self._separated_features.add(ef)
            if _is_fatal_ent(ent) or not ent.get("reachable"):
                continue
            epos = (int(ent["pos"][0]), int(ent["pos"][1]))
            ent_c = _ent_cells(ent)
            if epos in self._fatal_positions or (ent_c and ent_c.issubset(self._fatal_positions)):
                continue
            step_blocked = (epos, ef) in self._step_blocked_targets
            probed = self._probed_entity_actions.get((epos, ef), set())
            unprobed_nm = (epos, ef) not in self._entity_probe_done and any(
                (nm_aid, canonical_param_key(nm_prm)) not in probed for nm_aid, nm_prm in non_motion
            )
            already_stepped = any(
                (aid, canonical_param_key(prm)) in probed for aid, prm, _ in move_acts
            )
            is_goal = _is_success_ent(ent)
            if step_blocked and not unprobed_nm:
                continue
            if already_stepped and not unprobed_nm and not is_goal:
                continue
            if ef in self._coupled_features and any(
                int(o.get("feat", -1)) != ef and int(o.get("count", 0)) == 1 and o.get("reachable")
                for o in entities
            ):
                continue
            is_goal_pri = 0 if is_goal else 1
            unlocked_pri = 0 if ef in self._separated_features else 1
            paired_pri = 0 if (has_locked_or_sep and ent.get("paired")) else 1
            singleton_pri = 0 if int(ent.get("count", 0)) == 1 else 1
            fresh_pri = 0 if not step_blocked else 1
            gd = int(ent.get("geo_dist") if ent.get("geo_dist") is not None else 999)
            candidates.append(
                ((is_goal_pri, unlocked_pri, paired_pri, singleton_pri, fresh_pri, gd), ent)
            )

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        other_non_win = set(fatal_cells)

        for _, ent in candidates:
            tpos = (int(ent["pos"][0]), int(ent["pos"][1]))
            target_cells = _ent_cells(ent) or {tpos}
            ef = int(ent["feat"])
            adj_only = (tpos, ef) in self._step_blocked_targets
            other_entities: set[tuple[int, int]] = set()
            for e in entities:
                if tuple(e["pos"]) != tpos:
                    other_entities.update(_ent_cells(e))
            pq: list[tuple[int, int, tuple[int, int], list[PlannedStep]]] = [(0, 0, (mr, mc), [])]
            best_cost: dict[tuple[int, int], int] = {(mr, mc): 0}
            found: list[PlannedStep] | None = None
            ctr = 0
            while pq and len(best_cost) < 600:
                cost, _, (cr, cc), path = heapq.heappop(pq)
                if (
                    adj_only
                    and any(
                        1 <= abs(cr - tr) + abs(cc - tc) <= step_stride for tr, tc in target_cells
                    )
                    and path
                ):
                    found = path
                    break
                if not adj_only and (cr, cc) in target_cells and path:
                    found = path
                    break
                for aid, prm, (dr, dc) in move_acts:
                    nr, nc = cr + dr, cc + dc
                    if not (0 <= nr < H and 0 <= nc < W):
                        continue
                    nxt = (nr, nc)
                    if nxt in obstacles or nxt in fatal_cells or nxt in other_non_win:
                        continue
                    if nxt not in target_cells and nxt in other_entities:
                        continue
                    if not path and (
                        self.is_prefix_failed(observation.resolved_signature(), aid, prm)
                        or self._is_fatal_step(observation, aid, prm)
                        or self._is_oscillating_partial_step(
                            observation.resolved_signature(),
                            PlannedStep(action_id=aid, params=prm, rule_id="pursuit_hop"),
                            reaches_top_goal=False,
                        )
                    ):
                        if nxt in target_cells:
                            self._dir_blocked_targets.add((tpos, ef, (dr, dc)))
                        continue
                    step_penalty = 1
                    if nxt in target_cells:
                        if (tpos, ef, (dr, dc)) in self._dir_blocked_targets:
                            continue
                        far = (tpos[0] + dr, tpos[1] + dc)
                        far2 = (far[0] + dr, far[1] + dc)
                        if far in obstacles:
                            step_penalty = 80
                        elif far2 in obstacles or (
                            ((far[0] - 1, far[1]) in obstacles or (far[0] + 1, far[1]) in obstacles)
                            and (
                                (far[0], far[1] - 1) in obstacles
                                or (far[0], far[1] + 1) in obstacles
                            )
                        ):
                            step_penalty = 60
                    new_cost = cost + step_penalty
                    if new_cost < best_cost.get(nxt, 10**9):
                        best_cost[nxt] = new_cost
                        ctr += 1
                        heapq.heappush(
                            pq,
                            (
                                new_cost,
                                ctr,
                                nxt,
                                [
                                    *path,
                                    PlannedStep(action_id=aid, params=prm, rule_id="pursuit_hop"),
                                ],
                            ),
                        )
            if found and has_dynamic_fatal:
                traj_pts = [(mr, mc)]
                tr_r, tr_c = mr, mc
                for st_p in found:
                    v_p = self._motion_vectors.get(
                        (st_p.action_id, canonical_param_key(st_p.params))
                    )
                    if v_p is None:
                        break
                    tr_r += v_p[0]
                    tr_c += v_p[1]
                    traj_pts.append((tr_r, tr_c))
                if not self._entity_tracker.is_grid_trajectory_safe(
                    (H, W),
                    traj_pts,
                    blocked_cells=obstacles,
                    fatal_features=self._fatal_features,
                    fatal_shapes=self._fatal_shapes,
                ):
                    # Try safest 1-step dodge or wait action when shortest trajectory intersects cone
                    safe_move = next(
                        (
                            (aid_s, prm_s)
                            for aid_s, prm_s, (dr_s, dc_s) in move_acts
                            if 0 <= mr + dr_s < H
                            and 0 <= mc + dc_s < W
                            and (mr + dr_s, mc + dc_s) not in obstacles
                            and (mr + dr_s, mc + dc_s) not in fatal_cells
                            and self._entity_tracker.is_grid_step_safe(
                                (H, W),
                                (mr, mc),
                                (mr + dr_s, mc + dc_s),
                                blocked_cells=obstacles,
                                fatal_features=self._fatal_features,
                                fatal_shapes=self._fatal_shapes,
                            )
                        ),
                        None,
                    )
                    if safe_move is not None:
                        found = [
                            PlannedStep(
                                action_id=safe_move[0],
                                params=safe_move[1],
                                rule_id="cone_evade",
                            )
                        ]
                    elif non_motion:
                        found = [
                            PlannedStep(
                                action_id=non_motion[0][0],
                                params=non_motion[0][1],
                                rule_id="cone_wait",
                            )
                        ]
                    else:
                        found = None
            if found:
                return self._build_stream_execution(
                    found,
                    goal_id=f"target_feat_{ef}",
                    branch="topological_pursuit",
                    confidence=0.82,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
            elif not adj_only and abs(mr - tpos[0]) + abs(mc - tpos[1]) == 1:
                self._step_blocked_targets.add((tpos, ef))
        return None

    def _resolve_continuous_goal_xy(
        self,
        observation: SymbolicObservation,
        pg: Mapping[str, Any] | None,
    ) -> tuple[float, float] | None:
        """Resolve a continuous target ``(gx, gy)`` from GoalSpecs, facts, or entities."""
        for g in list(observation.goals) + list(self.goals.values()):
            tf = getattr(g, "target_facts", None) or {}
            gx = tf.get("agent_x", tf.get("goal_x"))
            gy = tf.get("agent_y", tf.get("goal_y"))
            if isinstance(gx, (int, float)) and isinstance(gy, (int, float)):
                return float(gx), float(gy)
        fx = observation.facts.get("goal_x")
        fy = observation.facts.get("goal_y")
        if isinstance(fx, (int, float)) and isinstance(fy, (int, float)):
            return float(fx), float(fy)
        if isinstance(pg, Mapping):
            shape = pg.get("shape") or (10, 10)
            h_cells = int(shape[0])
            entities = [
                e
                for e in (pg.get("entities") or ())
                if int(e.get("feat", -1)) not in self._fatal_features
            ]
            entities.extend(self._entity_tracker.occluded_entities())
            targets = [e for e in entities if int(e.get("count", 0)) == 1 and e.get("reachable")]
            if not targets:
                targets = [
                    e for e in entities if int(e.get("feat", -1)) not in self._fatal_features
                ]
            if targets:
                tr, tc = tuple(targets[0]["pos"])
                return float(tc) + 0.5, (float(h_cells) - 0.5) - float(tr)
        return None

    def _plan_continuous_or_se2(
        self,
        observation: SymbolicObservation,
        pg: Mapping[str, Any] | None,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        pose = extract_continuous_pose(observation.facts)
        # 0. Stabilizing iLQR / SE(3) feedback control for unstable equilibria & 3D flight
        if self._actuator_bounds and prefers_ilqr_stabilization(
            observation, observation.facts, has_continuous_actuators=True
        ):
            ilqr_synth = self._ilqr_planner.synthesize_action(observation=observation)
            if ilqr_synth is not None and ilqr_synth[0] in avail_set:
                aid, p_dict = ilqr_synth
                step = PlannedStep(action_id=aid, params=p_dict, rule_id="ilqr_stabilization")
                return self._build_stream_execution(
                    [step],
                    goal_id="ilqr_stabilization",
                    branch="ilqr_feedback_stabilization",
                    confidence=0.88,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )

        # 0b. Generalized R^n / R^m CEM+MPPI continuous optimizer when state_vec, non-pose, or holonomic m>=3
        if self._actuator_bounds:
            use_general = (
                "state_vec" in observation.facts
                or pose is None
                or (
                    "agent_theta" not in observation.facts
                    and any(len(b) >= 3 for b in self._actuator_bounds.values())
                )
            )
            if use_general:
                shape_g = (pg.get("shape") if isinstance(pg, Mapping) else None) or (32, 32)
                b_hw_g = (max(4, int(shape_g[0])), max(4, int(shape_g[1])))
                obs_g = (
                    {tuple(pt) for pt in (pg.get("barriers") or ())}
                    if isinstance(pg, Mapping)
                    else set()
                )
                thr_g = self._entity_tracker.continuous_threats(
                    self._fatal_features,
                    self._fatal_shapes,
                    h_cells=b_hw_g[0],
                    include_moving=bool(pg.get("continuous")) if isinstance(pg, Mapping) else False,
                    goal_features=self._terminal_success_features,
                )
                gen_synth = self._general_mpc.synthesize_action(
                    observation=observation,
                    obstacles=obs_g,
                    bounds_hw=b_hw_g,
                    dynamic_threats=thr_g,
                )
                if gen_synth is not None and gen_synth[0] in avail_set:
                    aid, p_dict = gen_synth
                    step = PlannedStep(action_id=aid, params=p_dict, rule_id="general_mppi_cem")
                    return self._build_stream_execution(
                        [step],
                        goal_id="general_mppi_cem",
                        branch="general_mppi_cem_control",
                        confidence=0.86,
                        workspace=workspace,
                        services=services,
                        execute_in_vm=execute_in_vm,
                    )

        if pose is None:
            return None

        # 0c. Bilevel TAMP + sampling RRT* corridor planning for hybrid symbolic/geometric worlds
        meta_obs = observation.metadata if isinstance(observation.metadata, Mapping) else {}
        if "continuous_obstacles" in meta_obs or "symbolic_operators" in meta_obs:
            geom = ContinuousWorkspaceGeometry.from_observation(observation, pg)
            tamp_cmd = self._tamp_planner.plan_task_and_motion(
                observation=observation,
                start_xy=(pose[0], pose[1]),
                geom=geom,
                avail_set=avail_set,
            )
            if tamp_cmd is not None:
                if tamp_cmd["mode"] == "symbolic_action":
                    return self._build_stream_execution(
                        [
                            PlannedStep(
                                action_id=tamp_cmd["action_id"],
                                params=tamp_cmd.get("params"),
                                rule_id="tamp_symbolic",
                            )
                        ],
                        goal_id="tamp_symbolic",
                        branch=str(tamp_cmd.get("branch", "tamp_symbolic_action")),
                        confidence=0.90,
                        workspace=workspace,
                        services=services,
                        execute_in_vm=execute_in_vm,
                    )
                if tamp_cmd["mode"] == "motion_waypoints" and self._actuator_bounds:
                    x0, y0, x1, y1 = geom.bounds_xy
                    b_hw = (max(4, int(math.ceil(y1 - y0))), max(4, int(math.ceil(x1 - x0))))
                    tamp_obs: set[tuple[int, int]] = set()
                    if b_hw[0] <= 64 and b_hw[1] <= 64:
                        for rr in range(b_hw[0]):
                            cy_c = (float(b_hw[0]) - 0.5) - float(rr)
                            for cc in range(b_hw[1]):
                                cx_c = float(cc) + 0.5
                                if not geom.point_free(cx_c, cy_c, clearance=0.2):
                                    tamp_obs.add((rr, cc))
                    wps = tuple(tamp_cmd["waypoints"])
                    sg_xy = wps[-1] if len(wps) <= 2 else tuple(tamp_cmd["subgoal_xy"])
                    tamp_threats = self._entity_tracker.continuous_threats(
                        self._fatal_features,
                        self._fatal_shapes,
                        h_cells=b_hw[0],
                        include_moving=bool(pg.get("continuous"))
                        if isinstance(pg, Mapping)
                        else False,
                        goal_features=self._terminal_success_features,
                    )
                    synth_t = self._continuous_ctrl.synthesize_action(
                        observation=observation,
                        goal_xy=(float(sg_xy[0]), float(sg_xy[1])),
                        obstacles=tamp_obs,
                        bounds_hw=b_hw,
                        dynamic_threats=tamp_threats,
                        waypoints=wps,
                    )
                    if synth_t is not None and synth_t[0] in avail_set:
                        return self._build_stream_execution(
                            [
                                PlannedStep(
                                    action_id=synth_t[0], params=synth_t[1], rule_id="tamp_rrt_mpc"
                                )
                            ],
                            goal_id="tamp_rrt_mpc",
                            branch="tamp_bilevel_rrt_mpc",
                            confidence=0.88,
                            workspace=workspace,
                            services=services,
                            execute_in_vm=execute_in_vm,
                        )

        shape = (pg.get("shape") if isinstance(pg, Mapping) else None) or (64, 64)
        bounds_hw = (max(4, int(shape[0])), max(4, int(shape[1])))
        obstacles = (
            {tuple(pt) for pt in (pg.get("barriers") or ())} if isinstance(pg, Mapping) else set()
        )
        goal_xy = self._resolve_continuous_goal_xy(observation, pg)
        if goal_xy is None:
            return None
        threats = self._entity_tracker.continuous_threats(
            self._fatal_features,
            self._fatal_shapes,
            h_cells=bounds_hw[0],
            include_moving=bool(pg.get("continuous")) if isinstance(pg, Mapping) else False,
            goal_features=self._terminal_success_features,
        )

        # 1. Continuous Box-bounded actuators (steering/throttle/velocity MPC)
        if self._actuator_bounds:
            goal_theta: float | None = None
            for g in list(observation.goals) + list(self.goals.values()):
                gt = (getattr(g, "target_facts", None) or {}).get("agent_theta")
                if isinstance(gt, (int, float)) and not isinstance(gt, bool):
                    goal_theta = float(gt)
                    break
            raw_wps = pg.get("waypoints") if isinstance(pg, Mapping) else None
            if not raw_wps and isinstance(observation.metadata, Mapping):
                raw_wps = observation.metadata.get("waypoints")
            waypoints: tuple[tuple[float, float], ...] = tuple(
                (float(pt[0]), float(pt[1]))
                for pt in (raw_wps or ())
                if isinstance(pt, (list, tuple)) and len(pt) >= 2
            )
            synth = self._continuous_ctrl.synthesize_action(
                observation=observation,
                goal_xy=goal_xy,
                obstacles=obstacles,
                bounds_hw=bounds_hw,
                dynamic_threats=threats,
                goal_theta=goal_theta,
                waypoints=waypoints,
            )
            if synth is not None and synth[0] in avail_set:
                aid, p_dict = synth
                step = PlannedStep(action_id=aid, params=p_dict, rule_id="continuous_mpc")
                return self._build_stream_execution(
                    [step],
                    goal_id="continuous_mpc",
                    branch="continuous_mpc_control",
                    confidence=0.86,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )

        # 2. Only delay SE(2) planning for un-probed actions if all learned actions currently decelerate
        if (
            not self._actuator_bounds
            and self._se2_model.saw_heading
            and self._se2_model.effects
            and all(e.delta_speed < -0.05 for e in self._se2_model.effects.values())
            and len(self.episode_trajectory) < max(6, len(avail_set))
        ):
            unprobed_se2 = [
                aid
                for aid in sorted(avail_set, key=str)
                if (aid, "") not in self._se2_model.effects
                and (aid, "") not in self._non_motion_actions
                and not self.is_prefix_failed(observation.resolved_signature(), aid, None)
            ]
            if unprobed_se2:
                return None

        # 3. Discrete SE(2) non-holonomic hybrid A* when heading/rotation dynamics are active
        if self._se2_model.is_active and pose[2] is not None:
            se2_path = self._se2_model.plan_hybrid_astar(
                start_pose=(pose[0], pose[1], pose[2], pose[3]),
                goal_xy=goal_xy,
                bounds_hw=bounds_hw,
                obstacles=obstacles,
                avail_set=avail_set,
                param_registry=self._param_registry,
                dynamic_threats=threats,
            )
            if se2_path:
                steps = [
                    PlannedStep(action_id=aid, params=prm, rule_id="se2_hybrid_astar")
                    for aid, prm, _ in se2_path[: (1 if threats else len(se2_path))]
                ]
                return self._build_stream_execution(
                    steps,
                    goal_id="se2_navigation",
                    branch="se2_hybrid_astar",
                    confidence=0.88,
                    workspace=workspace,
                    services=services,
                    execute_in_vm=execute_in_vm,
                )
        return None

    def _plan_perceptual_topology(
        self,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        pg = (
            observation.metadata.get("perceptual_graph")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        if not isinstance(pg, Mapping):
            return None

        # Stage 0: Calibrate un-probed zero-parameter actions safely before topological pathing
        zero_param_bindings = {aid for aid, prm in observation.candidate_bindings if prm is None}
        has_point_bindings = any(prm is not None for _, prm in observation.candidate_bindings)
        uncalibrated_zero = [
            aid
            for aid in sorted(avail_set, key=str)
            if (not observation.candidate_bindings or aid in zero_param_bindings)
            and (aid, "") not in self._motion_vectors
            and (aid, "") not in self._metric_vectors
            and (aid, "") not in self._non_motion_actions
            and (aid, "") not in self._se2_model.effects
            and not self.is_prefix_failed(observation.resolved_signature(), aid, None)
        ]
        if uncalibrated_zero and len(self.episode_trajectory) < 10:
            return None

        if pg.get("continuous"):
            detour = self._plan_kinematic_detour(
                observation,
                pg,
                avail_set,
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if detour is not None:
                return detour

        move_acts = [
            (aid, self._param_registry.get(pk), vec)
            for (aid, pk), vec in sorted(self._motion_vectors.items(), key=lambda x: str(x[0]))
            if aid in avail_set
        ]
        if not move_acts:
            return None

        coupled_exec = self._plan_coupled_transfer(
            pg,
            move_acts,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if coupled_exec is not None:
            return coupled_exec

        pursuit_exec = self._plan_entity_pursuit(
            observation,
            pg,
            avail_set,
            move_acts,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if pursuit_exec is not None:
            return pursuit_exec

        # Allow untried point-bindings (e.g., parameterized actuation) if entity pursuit exhausted
        if has_point_bindings:
            return None
        return None

    def _finalize_execution(self, execution: PlannedExecution) -> PlannedExecution:
        if execution.steps:
            self._pending_expected_effects = dict(execution.steps[0].expected_effects)
        return execution

    def plan(
        self,
        observation: SymbolicObservation,
        *,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        """Select the next multi-step `PlannedExecution` toward goals or unexplored knowledge."""
        state_sig = observation.resolved_signature()
        avail_ids = observation.resolved_action_ids()
        if not avail_ids and self.action_schemas:
            avail_ids = list(self.action_schemas.keys())
        avail_set = set(avail_ids)
        if not avail_set:
            return None

        bounds_map = self._continuous_ctrl.extract_actuator_bounds(observation)
        if bounds_map:
            self._actuator_bounds.update(bounds_map)
        pg_here = (
            observation.metadata.get("perceptual_graph")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        if isinstance(pg_here, Mapping) and self._entity_tracker._step == 0:
            ego_h = pg_here.get("ego")
            ego_f = (float(ego_h[0]), float(ego_h[1])) if ego_h else None
            self._entity_tracker.observe(
                pg_here,
                ego_pos=ego_f,
                fatal_features=self._fatal_features,
                fatal_shapes=self._fatal_shapes,
                goal_features=self._terminal_success_features,
                goal_shapes=self._terminal_success_shapes,
            )

        # -1. Unified 4-layer Hierarchical Coordinator (STN+MILP -> Belief/Frontier -> TAMP+RRT* -> MPC)
        meta_plan = observation.metadata if isinstance(observation.metadata, Mapping) else {}
        use_hier = (
            "scheduling_problem" in meta_plan
            or "resource_flow" in meta_plan
            or "uncertain_gates" in meta_plan
            or "stochastic_gates" in meta_plan
            or "speed_limit" in meta_plan
            or "symbolic_operators" in meta_plan
            or "continuous_obstacles" in meta_plan
            or "peer_intents" in meta_plan
            or "peer_agents" in meta_plan
            or "multi_agent_blackboard" in meta_plan
            or self._hierarchical.shared_blackboard is not None
        )
        if use_hier:
            pose_h = extract_continuous_pose(observation.facts)
            shape_h = (pg_here.get("shape") if isinstance(pg_here, Mapping) else None) or (32, 32)
            h_cells_h = max(4, int(shape_h[0]))
            threats_h = self._entity_tracker.continuous_threats(
                self._fatal_features,
                self._fatal_shapes,
                h_cells=h_cells_h,
                include_moving=bool(pg_here.get("continuous"))
                if isinstance(pg_here, Mapping)
                else False,
                goal_features=self._terminal_success_features,
            )
            goal_xy_h = self._resolve_continuous_goal_xy(observation, pg_here)
            hier_dec = self._hierarchical.plan_step(
                observation=observation,
                pg=pg_here,
                pose=pose_h,
                avail_ids=avail_ids,
                avail_set=avail_set,
                has_continuous_actuators=bool(self._actuator_bounds),
                scheduler=self._scheduler,
                tamp_planner=self._tamp_planner,
                threats=tuple(threats_h),
                goal_xy=goal_xy_h,
                workspace=workspace,
            )
            if hier_dec is not None:
                if hier_dec.mode in ("schedule_only", "discrete_wait", "symbolic_action"):
                    if hier_dec.action_id in avail_set:
                        return self._finalize_execution(
                            self._build_stream_execution(
                                [
                                    PlannedStep(
                                        action_id=hier_dec.action_id,
                                        params=hier_dec.params,
                                        rule_id=hier_dec.branch,
                                    )
                                ],
                                goal_id=hier_dec.branch,
                                branch=hier_dec.branch,
                                confidence=hier_dec.confidence,
                                workspace=workspace,
                                services=services,
                                execute_in_vm=execute_in_vm,
                            )
                        )
                elif (
                    hier_dec.mode == "continuous_control"
                    and hier_dec.goal_xy is not None
                    and self._actuator_bounds
                ):
                    use_gen_h = (
                        "state_vec" in observation.facts
                        or pose_h is None
                        or (
                            "agent_theta" not in observation.facts
                            and any(len(b) >= 3 for b in self._actuator_bounds.values())
                        )
                    )
                    synth_h = (
                        self._general_mpc.synthesize_action(
                            observation=observation,
                            obstacles=hier_dec.obstacles,
                            bounds_hw=hier_dec.bounds_hw,
                            dynamic_threats=hier_dec.threats,
                            max_speed=hier_dec.speed_limit,
                        )
                        if use_gen_h
                        else self._continuous_ctrl.synthesize_action(
                            observation=observation,
                            goal_xy=hier_dec.goal_xy,
                            obstacles=hier_dec.obstacles,
                            bounds_hw=hier_dec.bounds_hw,
                            dynamic_threats=hier_dec.threats,
                            waypoints=hier_dec.waypoints,
                            max_speed=hier_dec.speed_limit,
                        )
                    )
                    if synth_h is not None and synth_h[0] in avail_set:
                        return self._finalize_execution(
                            self._build_stream_execution(
                                [
                                    PlannedStep(
                                        action_id=synth_h[0],
                                        params=synth_h[1],
                                        rule_id=hier_dec.branch,
                                    )
                                ],
                                goal_id=hier_dec.branch,
                                branch=hier_dec.branch,
                                confidence=hier_dec.confidence,
                                workspace=workspace,
                                services=services,
                                execute_in_vm=execute_in_vm,
                            )
                        )

        # 0. Prioritize continuous actuator MPC over discrete skill/rule macros when active
        if self._actuator_bounds:
            cont_fast = self._plan_continuous_or_se2(
                observation,
                pg_here,
                avail_set,
                workspace=workspace,
                services=services,
                execute_in_vm=execute_in_vm,
            )
            if cont_fast is not None:
                return self._finalize_execution(cont_fast)

        # 0b. Continue remaining validated steps of an active multi-step skill/plan
        if self.active_plan_queue:
            nxt = self.active_plan_queue[0]
            if (
                nxt.action_id in avail_set
                and (nxt.action_id not in self._actuator_bounds or bool(nxt.params))
                and not self.is_prefix_failed(state_sig, nxt.action_id, nxt.params)
                and not self._is_fatal_step(observation, nxt.action_id, nxt.params)
            ):
                queued_steps = list(self.active_plan_queue)
                self.active_plan_queue.popleft()
                stream = compile_symbolic_plan_to_stream(queued_steps, goal_id="active_plan")
                return self._finalize_execution(
                    PlannedExecution(
                        steps=queued_steps,
                        goal_id="active_plan",
                        instruction_stream=stream,
                        branch="active_skill_queue",
                        source_skill_id=self.active_skill_id,
                        confidence=0.9,
                    )
                )
            self.active_plan_queue.clear()

        # 1. Rank & execute consolidated SkillNodes via Layer-0 ISA v2 VM
        skill_exec = self._plan_from_skills(
            observation,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if skill_exec is not None:
            return self._finalize_execution(skill_exec)

        # 1b. Stochastic POMCP / MCTS belief-tree search only when active belief particles
        # or local stochastic branching exist at the current state (never hijack deterministic paths).
        raw_parts = (
            observation.metadata.get("belief_particles")
            if isinstance(observation.metadata, Mapping)
            else None
        )
        particles = tuple(p for p in (raw_parts or ()) if isinstance(p, bytes))
        edges_here = self.transition_graph.get(state_sig, {})
        local_branching = any(
            k[0] == state_sig and len(b) >= 2 for k, b in self._belief_tree.model.outcomes.items()
        )
        is_stoch_obs = (
            self._belief_tree.model.is_stochastic
            and (bool(particles) or local_branching)
            and not self._actuator_bounds
        )
        if is_stoch_obs:
            mcts_cands: list[tuple[str | int, dict[str, Any] | None, str]] = []
            if observation.candidate_bindings:
                for aid, prm in observation.candidate_bindings:
                    if aid in avail_set:
                        p_d = dict(prm) if prm else None
                        pk = canonical_param_key(p_d)
                        te = edges_here.get((aid, pk))
                        has_branch_k = (
                            len(self._belief_tree.model.outcomes.get((state_sig, aid, pk), {})) >= 2
                        )
                        if (
                            self.is_dead_end(state_sig, aid, p_d)
                            or self.is_prefix_failed(state_sig, aid, p_d)
                            or self._is_memory_blocked(observation.facts, aid)
                            or self._is_fatal_step(observation, aid, p_d)
                            or (
                                te is not None
                                and te.next_sig == state_sig
                                and te.changed_count == 0
                                and not has_branch_k
                            )
                        ):
                            continue
                        mcts_cands.append((aid, p_d, pk))
            for aid in avail_ids:
                if not any(c[0] == aid for c in mcts_cands):
                    te = edges_here.get((aid, ""))
                    has_branch_k = (
                        len(self._belief_tree.model.outcomes.get((state_sig, aid, ""), {})) >= 2
                    )
                    if (
                        self.is_dead_end(state_sig, aid, None)
                        or self.is_prefix_failed(state_sig, aid, None)
                        or self._is_memory_blocked(observation.facts, aid)
                        or self._is_fatal_step(observation, aid, None)
                        or (
                            te is not None
                            and te.next_sig == state_sig
                            and te.changed_count == 0
                            and not has_branch_k
                        )
                    ):
                        continue
                    mcts_cands.append((aid, None, ""))
            g_list = list(observation.goals) or list(self.goals.values())
            g_eval = g_list[0].evaluate_distance if g_list else None
            mcts_res = (
                self._belief_tree.plan(
                    state_sig=state_sig,
                    candidates=mcts_cands,
                    belief_particles=particles,
                    goal_evaluator=g_eval,
                )
                if mcts_cands
                else None
            )
            if mcts_res is not None:
                m_aid, m_prm, m_conf = mcts_res
                return self._finalize_execution(
                    self._build_stream_execution(
                        [PlannedStep(action_id=m_aid, params=m_prm, rule_id="belief_mcts_pomcp")],
                        goal_id="belief_mcts_pomcp",
                        branch="belief_mcts_pomcp",
                        confidence=m_conf,
                        workspace=workspace,
                        services=services,
                        execute_in_vm=execute_in_vm,
                    )
                )

        # 2. Multi-step search over bottom-up induced SymbolicTransitionRules
        rule_exec = self._plan_multi_step_rules(
            observation,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if rule_exec is not None:
            return self._finalize_execution(rule_exec)

        # 2b. Generalized subgoal stack & backward-chaining over unmet rule preconditions
        subgoal_exec = self._plan_with_subgoal_stack(
            observation,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if subgoal_exec is not None:
            return self._finalize_execution(subgoal_exec)

        # 2c. Domain-blind topological, SE(2), continuous MPC, & empirical kinematic search
        cont_or_se2 = self._plan_continuous_or_se2(
            observation,
            pg_here,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if cont_or_se2 is not None:
            return self._finalize_execution(cont_or_se2)

        topo_exec = self._plan_perceptual_topology(
            observation,
            avail_set,
            workspace=workspace,
            services=services,
            execute_in_vm=execute_in_vm,
        )
        if topo_exec is not None:
            return self._finalize_execution(topo_exec)

        # 3. Domain-blind candidate pool for exploration & frontier discovery
        candidates: list[tuple[str | int, dict[str, Any] | None]] = []
        if observation.candidate_bindings:
            candidates.extend(
                (aid, dict(prm) if prm else None)
                for aid, prm in observation.candidate_bindings
                if aid in avail_set
            )
        for aid in avail_ids:
            if not any(c_aid == aid for c_aid, _ in candidates):
                candidates.append((aid, None))

        front_exec = self._plan_frontier_discovery(observation, candidates)
        if front_exec is not None:
            return self._finalize_execution(front_exec)

        # 4. Safe fallback avoiding dead-ends, self-loops, immediate reversals, and revisited states
        edges_here = self.transition_graph.get(state_sig, {})
        prev_traj_sig = self.episode_trajectory[-1][0] if self.episode_trajectory else None
        progress_w = max(0.0, 1.0 - self.conflict_level)
        safe_ranked: list[tuple[int, int, int, float, int, str | int, dict[str, Any] | None]] = []
        for idx, (aid, prm) in enumerate(candidates):
            if (
                self.is_dead_end(state_sig, aid, prm)
                or self.is_prefix_failed(state_sig, aid, prm)
                or self._is_memory_blocked(observation.facts, aid)
                or self._is_fatal_step(observation, aid, prm)
            ):
                continue
            pkey = canonical_param_key(prm)
            known_edge = edges_here.get((aid, pkey))
            mutates = 0 if (known_edge is not None and known_edge.changed_count == 0) else 1
            not_reversal = (
                0 if (known_edge is not None and known_edge.next_sig == prev_traj_sig) else 1
            )
            dest_visits = (
                -self._state_visit_counts.get(known_edge.next_sig, 0)
                if known_edge is not None
                else 0
            )
            bias = progress_w * self._action_progress_bias.get(
                (aid, pkey), 0.0
            ) + self._score_memory_prior(observation, aid, prm)
            safe_ranked.append((mutates, not_reversal, dest_visits, bias, -idx, aid, prm))
        if safe_ranked:
            safe_ranked.sort(reverse=True)
            _, _, _, _, _, aid, prm = safe_ranked[0]
            step = PlannedStep(action_id=aid, params=prm, rule_id="safe_fallback")
            stream = compile_symbolic_plan_to_stream([step], goal_id="fallback")
            return self._finalize_execution(
                PlannedExecution(
                    steps=[step],
                    goal_id="fallback",
                    instruction_stream=stream,
                    branch="safe_fallback",
                    confidence=0.35,
                )
            )

        first_aid, first_prm = candidates[0]
        step = PlannedStep(action_id=first_aid, params=first_prm, rule_id="exhausted_fallback")
        stream = compile_symbolic_plan_to_stream([step], goal_id="fallback")
        return self._finalize_execution(
            PlannedExecution(
                steps=[step],
                goal_id="fallback",
                instruction_stream=stream,
                branch="exhausted_fallback",
                confidence=0.1,
            )
        )

    def reset_episode(self, *, retain_knowledge: bool = True) -> None:
        """Reset transient episode buffers while keeping learned rules/skills/failures."""
        self.episode_trajectory.clear()
        self.active_skill_id = None
        self.active_plan_queue.clear()
        self.subgoal_stack.clear()
        self._best_goal_dist = float("inf")
        self._prev_goal_dist = float("inf")
        self._action_progress_bias.clear()
        self._state_visit_counts.clear()
        self._steps_without_progress = 0
        self.conflict_level = 0.0
        self._pending_expected_effects.clear()
        self._fatal_positions.clear()
        self._probed_entity_actions.clear()
        self._entity_probe_done.clear()
        self._step_blocked_targets.clear()
        self._dir_blocked_targets.clear()
        self._coupled_unsolvable.clear()
        self._separated_features.clear()
        self._last_sep_count = None
        self._last_non_ego_sig = None
        self._metric_step_blocked.clear()
        self._entity_tracker.reset_episode()
        self._general_mpc.reset_episode(retain_knowledge=retain_knowledge)
        self._ilqr_planner.reset_episode(retain_knowledge=retain_knowledge)
        self._hierarchical.reset_episode(retain_knowledge=retain_knowledge)
        if not retain_knowledge:
            self._belief_tree.clear()
        if not retain_knowledge:
            self.rules.clear()
            self.consolidated_skills.clear()
            self.memory_beliefs.clear()
            self.memory_constraints.clear()
            self.experience_ledger.clear()
            self.transition_graph.clear()
            self.failed_prefixes.clear()
            self.replan_count = 0
            self._motion_vectors.clear()
            self._metric_vectors.clear()
            self._non_motion_actions.clear()
            self._zero_motion_trials.clear()
            self._coupled_features.clear()
            self._fatal_features.clear()
            self._terminal_success_features.clear()
            self._fatal_shapes.clear()
            self._terminal_success_shapes.clear()
            self._probed_feature_actions.clear()
            self._se2_model.clear()
            self._continuous_ctrl.clear()
            self._actuator_bounds.clear()
            self._inert_param_vecs.clear()
            self._lifted_class_stats.clear()

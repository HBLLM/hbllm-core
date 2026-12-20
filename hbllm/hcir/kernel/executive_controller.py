"""
Executive Controller & Cognitive Cycle Engine — top-level cognitive orchestration.

Unified executive controller executing the 8-phase cognitive loop:

             ExecutiveController
                     │
         ┌───────────┴───────────┐
         │ 1. Observe (Sensors)  │
         │ 2. Orient (Attention) │
         │ 3. Predict (World)    │
         │ 4. Simulate (Planner) │
         │ 5. Decide (Executive) │
         │ 6. Execute (VM)       │
         │ 7. Reflect (Errors)   │
         │ 8. Learn (Skills)     │
         └───────────────────────┘
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ActionNode, GoalNode, HCIRNodeType
from hbllm.hcir.kernel.attention_graph import AttentionManager
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.types import Scope

if TYPE_CHECKING:
    from hbllm.hcir.cognitive_state import UnifiedCognitiveState


class ReasoningRuntimeProtocol(Protocol):
    """Minimal structural interface for an injected classical reasoning runtime."""

    def reason_for_cycle(
        self,
        graph: Any,
        *,
        problem_id: str,
        description: str,
        goal_node_ids: tuple[str, ...] = (),
        snapshot_sequence: int = 0,
    ) -> Any: ...


logger = logging.getLogger(__name__)

_VERIFIED_GOAL_STATUSES: frozenset[str] = frozenset(
    {"completed", "achieved", "satisfied", "verified"}
)


@dataclass
class CognitiveCycleResult:
    """Output metrics and state from a single executive cognitive cycle."""

    cycle_index: int
    elapsed_ms: int
    goal_evaluated: str | None
    selected_action: str | None
    prediction_error_detected: bool
    skills_induced: int
    state_snapshot: UnifiedCognitiveState
    reasoning_committed: bool = True
    reasoning_commit_reason: str = ""
    execution_blocked: bool = False
    goal_verified: bool = False
    reward_basis: str = "unverified_execution"


class KernelExecutiveController:
    """Top-level executive brain orchestrator running the closed cognitive loop.

    Usage::

        executive = KernelExecutiveController(services)
        res = await executive.run_cycle()
    """

    def __init__(
        self,
        services: KernelServices,
        reasoning_runtime: ReasoningRuntimeProtocol | None = None,
        goal_verifier: Callable[[GoalNode, Any], bool] | None = None,
    ) -> None:
        from hbllm.hcir.counterfactual_planner import CounterfactualPlanner
        from hbllm.hcir.interpreter import HCIRInterpreter
        from hbllm.hcir.learning_loop import LearningLoopEngine
        from hbllm.hcir.world_kernel import WorldKernel

        self._services = services
        self._workspace = services.workspace
        self._attention_mgr = AttentionManager(self._workspace)
        self._world_kernel = getattr(services, "world_kernel", None) or WorldKernel(self._workspace)
        self._cf_planner = CounterfactualPlanner(self._workspace, services)
        self._interpreter = HCIRInterpreter(self._workspace, services)
        self._learning_engine = LearningLoopEngine(
            self._workspace,
            services.transaction_manager,
            receipt_lookup=getattr(services, "receipt_lookup", None),
            strict_mode=bool(getattr(services, "receipt_lookup", None) is not None),
        )
        self._goal_verifier = goal_verifier
        self._reasoning_runtime: ReasoningRuntimeProtocol | None = (
            reasoning_runtime
            if reasoning_runtime is not None
            else services.extensions.get("reasoning_runtime")
        )
        self._cycle_count = 0

    def _is_goal_verified(self, goal: GoalNode) -> bool:
        """Return True only when post-execution goal achievement is authoritatively verified."""
        if self._goal_verifier is not None:
            return bool(self._goal_verifier(goal, self._workspace))
        live_goal = self._workspace.graph.get_node(goal.id)
        if live_goal is None:
            return False
        props = getattr(live_goal, "properties", None)
        if isinstance(props, dict) and props.get("verified_achieved") is True:
            return True
        raw_status = getattr(live_goal, "status", "")
        status_str = str(getattr(raw_status, "value", raw_status) or "").strip().lower()
        return status_str in _VERIFIED_GOAL_STATUSES

    @property
    def reasoning_runtime(self) -> ReasoningRuntimeProtocol | None:
        """Return the formal LLM-free reasoning runtime bound to this controller."""
        return self._reasoning_runtime

    def attach_reasoning_runtime(self, runtime: ReasoningRuntimeProtocol) -> None:
        """Bind a higher-layer classical reasoning runtime via dependency injection."""
        self._reasoning_runtime = runtime

    async def run_cycle(
        self,
        candidate_actions: list[ActionNode] | None = None,
        process_id: str = "proc_exec",
    ) -> CognitiveCycleResult:
        """Execute a full 8-phase cognitive cycle."""
        start_time = time.monotonic()
        self._cycle_count += 1

        # Phase 1: OBSERVE — Ingest pending sensor telemetry & update world model
        _ = self._world_kernel.get_current_world_state()

        # Phase 2: ORIENT — Recompute attention salience across goals & surprise signals
        attn_graph = self._attention_mgr.recompute_attention()

        # Phase 3: PREDICT — Evaluate active predictions against world state
        default_act = ActionNode(id="act_predict_default", intent="evaluate_baseline_stability")
        _ = self._world_kernel.predict(default_act)

        # Phase 4 & 5: SIMULATE & DECIDE — Evaluate candidate actions via counterfactual simulation
        active_goals = self._workspace.active_goals()
        primary_goal = (
            active_goals[0]
            if active_goals
            else GoalNode(id="goal_default", description="Maintain baseline stability")
        )
        cycle_goal_ids = {primary_goal.id}

        # Invoke formal reasoning operators over immutable FrozenGraphView when graph has state
        reasoning_trace: Any | None = None
        reasoning_committed = True
        reasoning_commit_reason = ""
        if self._reasoning_runtime is not None and self._workspace.graph.node_count > 0:
            reasoning_trace = self._reasoning_runtime.reason_for_cycle(
                graph=self._workspace.graph,
                problem_id=f"cycle_{self._cycle_count}_{primary_goal.id}",
                description=primary_goal.description or primary_goal.id,
                goal_node_ids=(primary_goal.id,)
                if self._workspace.graph.get_node(primary_goal.id) is not None
                else (),
                snapshot_sequence=self._cycle_count,
            )
            if (
                reasoning_trace.proposed_transaction
                and reasoning_trace.proposed_transaction.operations
            ):
                from hbllm.hcir.reasoning.unified_runtime import UnifiedReasoningRuntime

                revalidate_fn = getattr(
                    self._reasoning_runtime,
                    "revalidate_and_commit",
                    UnifiedReasoningRuntime.revalidate_and_commit,
                )
                eff_scope = Scope(tenant_id=self._workspace.tenant_id or "default")
                reasoning_committed, reasoning_commit_reason = revalidate_fn(
                    reasoning_trace,
                    self._workspace,
                    transaction_manager=self._services.transaction_manager,
                    scope=eff_scope,
                    require_snapshot_match=True,
                )
                if not reasoning_committed:
                    logger.warning(
                        "ExecutiveController cycle #%d: reasoning commit rejected (%s); "
                        "blocking dependent action execution",
                        self._cycle_count,
                        reasoning_commit_reason,
                    )
                    elapsed_ms = int((time.monotonic() - start_time) * 1000)
                    from hbllm.hcir.cognitive_state import UnifiedCognitiveState

                    snapshot = UnifiedCognitiveState.from_workspace(self._workspace, attn_graph)
                    return CognitiveCycleResult(
                        cycle_index=self._cycle_count,
                        elapsed_ms=elapsed_ms,
                        goal_evaluated=primary_goal.id,
                        selected_action=None,
                        prediction_error_detected=False,
                        skills_induced=0,
                        state_snapshot=snapshot,
                        reasoning_committed=False,
                        reasoning_commit_reason=reasoning_commit_reason,
                        execution_blocked=True,
                        goal_verified=False,
                        reward_basis="reasoning_commit_rejected",
                    )

        selected_action_id = None
        selected_action = None
        if candidate_actions:
            decision = await self._cf_planner.evaluate_and_select(primary_goal, candidate_actions)
            selected_action = decision.action
            selected_action_id = decision.action.id

        # Phase 6: EXECUTE — Compile & run instruction stream via VM Interpreter
        instructions = [
            Instruction(opcode=Opcode.QUERY, params={"node_type": "goal"}),
        ]
        if selected_action is not None and (selected_action.intent or selected_action.action_type):
            instructions.append(
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={
                        "capability": selected_action.intent or selected_action.action_type,
                        "params": selected_action.parameters,
                    },
                )
            )
        else:
            instructions.append(Instruction(opcode=Opcode.RETURN, params={"yield": []}))

        stream = InstructionStream(instructions=instructions)
        exec_res, receipt = await self._interpreter.execute_with_receipt(
            stream, process_id=process_id, thread_id=f"thr_cycle_{self._cycle_count}"
        )

        # Phase 7: REFLECT — Check cycle-scoped prediction errors (never unrelated global nodes)
        cycle_trace_id = getattr(receipt, "execution_id", "") or ""
        error_nodes = [
            n
            for n in self._workspace.graph.nodes_by_type(HCIRNodeType.PREDICTION_ERROR)
            if (
                str(getattr(getattr(n, "provenance", None), "trace_id", "") or "") == cycle_trace_id
                or str(getattr(getattr(n, "provenance", None), "goal_id", "") or "")
                in cycle_goal_ids
                or int(getattr(getattr(n, "provenance", None), "reasoning_step", -1))
                == self._cycle_count
            )
        ]
        has_errors = len(error_nodes) > 0

        # Phase 8: LEARN — Verified goal-outcome-based reinforcement (never execution-only)
        cycle_ok = bool(exec_res.success) and bool(getattr(receipt, "success", exec_res.success))
        goal_verified = bool(cycle_ok and not has_errors and self._is_goal_verified(primary_goal))
        if goal_verified:
            computed_reward = 1.0
            reward_basis = "verified_goal_achieved"
        elif not cycle_ok or has_errors:
            computed_reward = -1.0
            reward_basis = "execution_failure_or_error"
        else:
            computed_reward = 0.0
            reward_basis = "unverified_execution"

        # Propagate verified goal correctness back to reasoning operators (if any ran)
        reg = getattr(self._reasoning_runtime, "registry", None)
        if (
            reg is not None
            and reasoning_trace is not None
            and (goal_verified or not cycle_ok or has_errors)
        ):
            for inv in getattr(reasoning_trace, "invocations", ()):
                reg.record_outcome(
                    inv.operator_id,
                    cycle_ok,
                    verified_correct=goal_verified,
                )

        skills_before = len(self._workspace.graph.nodes_by_type(HCIRNodeType.SKILL))
        rlookup = getattr(self._services, "receipt_lookup", None)
        self._learning_engine.process_and_learn(
            receipt,
            user_reward=computed_reward,
            source_stream=stream,
            goal_verified=goal_verified,
            require_verified_goal=True,
            receipt_lookup=rlookup,
            require_issued_receipt=rlookup is not None,
        )
        skills_after = len(self._workspace.graph.nodes_by_type(HCIRNodeType.SKILL))
        skills_induced = max(0, skills_after - skills_before)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        from hbllm.hcir.cognitive_state import UnifiedCognitiveState

        snapshot = UnifiedCognitiveState.from_workspace(self._workspace, attn_graph)

        logger.info(
            "Completed Cognitive Cycle #%d in %d ms (action=%s, skills_induced=%d, goal_verified=%s)",
            self._cycle_count,
            elapsed_ms,
            selected_action_id,
            skills_induced,
            goal_verified,
        )

        return CognitiveCycleResult(
            cycle_index=self._cycle_count,
            elapsed_ms=elapsed_ms,
            goal_evaluated=primary_goal.id,
            selected_action=selected_action_id,
            prediction_error_detected=has_errors,
            skills_induced=skills_induced,
            state_snapshot=snapshot,
            reasoning_committed=reasoning_committed,
            reasoning_commit_reason=reasoning_commit_reason,
            execution_blocked=False,
            goal_verified=goal_verified,
            reward_basis=reward_basis,
        )

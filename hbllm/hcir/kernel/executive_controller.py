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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ActionNode, GoalNode, HCIRNodeType
from hbllm.hcir.kernel.attention_graph import AttentionManager
from hbllm.hcir.kernel.services import KernelServices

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
        self._learning_engine = LearningLoopEngine(self._workspace, services.transaction_manager)
        self._reasoning_runtime: ReasoningRuntimeProtocol | None = (
            reasoning_runtime
            if reasoning_runtime is not None
            else services.extensions.get("reasoning_runtime")
        )
        self._cycle_count = 0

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
        if self._reasoning_runtime is not None and self._workspace.graph.node_count > 0:
            trace = self._reasoning_runtime.reason_for_cycle(
                graph=self._workspace.graph,
                problem_id=f"cycle_{self._cycle_count}_{primary_goal.id}",
                description=primary_goal.description or primary_goal.id,
                goal_node_ids=(primary_goal.id,)
                if self._workspace.graph.get_node(primary_goal.id) is not None
                else (),
                snapshot_sequence=self._cycle_count,
            )
            if trace.proposed_transaction and trace.proposed_transaction.operations:
                tx = self._workspace.commit_operations(
                    list(trace.proposed_transaction.operations),
                    author="reasoning_runtime",
                )
                if not getattr(tx, "is_committed", False):
                    logger.warning(
                        "ExecutiveController cycle #%d: reasoning commit rejected (status=%s)",
                        self._cycle_count,
                        getattr(tx, "status", "unknown"),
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
            instructions.append(
                Instruction(opcode=Opcode.ASSERT, params={"condition": "system_healthy"})
            )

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

        # Phase 8: LEARN — Derive reward strictly from execution success and cycle error status
        cycle_ok = bool(exec_res.success) and bool(getattr(receipt, "success", exec_res.success))
        computed_reward = (1.0 if not has_errors else 0.25) if cycle_ok else -1.0
        skills_before = len(self._workspace.graph.nodes_by_type(HCIRNodeType.SKILL))
        self._learning_engine.process_and_learn(receipt, user_reward=computed_reward)
        skills_after = len(self._workspace.graph.nodes_by_type(HCIRNodeType.SKILL))
        skills_induced = max(0, skills_after - skills_before)

        elapsed_ms = int((time.monotonic() - start_time) * 1000)
        from hbllm.hcir.cognitive_state import UnifiedCognitiveState

        snapshot = UnifiedCognitiveState.from_workspace(self._workspace, attn_graph)

        logger.info(
            "Completed Cognitive Cycle #%d in %d ms (action=%s, skills_induced=%d)",
            self._cycle_count,
            elapsed_ms,
            selected_action_id,
            skills_induced,
        )

        return CognitiveCycleResult(
            cycle_index=self._cycle_count,
            elapsed_ms=elapsed_ms,
            goal_evaluated=primary_goal.id,
            selected_action=selected_action_id,
            prediction_error_detected=has_errors,
            skills_induced=skills_induced,
            state_snapshot=snapshot,
        )

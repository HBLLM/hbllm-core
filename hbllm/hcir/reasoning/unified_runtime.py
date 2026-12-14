"""
A12 — Unified Reasoning Runtime.

The runtime is the CPU of HBLLM cognition.  It:
1. Builds an immutable CognitiveContext from live HCIR state.
2. Queries the OperatorRegistry for applicable operators.
3. Executes operators (single or pipeline).
4. Collects CognitiveResults and assembles a deterministic OperatorTrace.
5. Proposes an HCIRTransaction from the results — NEVER directly mutates HCIR.

Acceptance criterion:
    Given the same HCIR snapshot and the same ReasoningProblem, the runtime
    produces the same operator trace and equivalent cognitive result.

Design notes:
    - Pipeline composition: result of operator A feeds operator B by
      enriching the CognitiveContext with intermediate conclusions.
    - The runtime respects ReasoningBudget at every step.
    - The OperatorTrace enables deterministic replay and provenance
      reconstruction.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIRNodeType
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, CapabilityResolver
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    FrozenGraphView,
    OperatorInvocation,
    OperatorTrace,
    ProblemType,
    ProvenanceChain,
    ReasoningBudget,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
)
from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOperation,
)
from hbllm.hcir.types import BranchMode, Provenance, Scope

logger = logging.getLogger(__name__)


class _SpeculativeCapabilityResolver(CapabilityResolver):
    """Effect-denied resolver for speculative reasoning forks (permits only pure math.* ALUs)."""

    def __init__(self, base_resolver: CapabilityResolver | None = None) -> None:
        super().__init__()
        self._base_resolver = base_resolver

    @staticmethod
    def _is_pure_math_alu(capability_name: str) -> bool:
        return isinstance(capability_name, str) and capability_name.startswith("math.")

    def resolve_implementation(self, capability_name: str) -> CapabilityImplementation | None:
        if self._base_resolver is not None and self._is_pure_math_alu(capability_name):
            return self._base_resolver.resolve_implementation(capability_name)
        return None

    async def resolve(self, capability_name: str) -> Any:
        if self._base_resolver is not None and self._is_pure_math_alu(capability_name):
            return await self._base_resolver.resolve(capability_name)
        return None

    async def resolve_cheapest(
        self,
        capability_name: str,
        max_cost: int | None = None,
        max_latency_ms: int | None = None,
    ) -> CapabilityImplementation | None:
        if self._base_resolver is not None and self._is_pure_math_alu(capability_name):
            return await self._base_resolver.resolve_cheapest(
                capability_name, max_cost=max_cost, max_latency_ms=max_latency_ms
            )
        return None

    async def resolve_and_execute(
        self,
        capability_name: str,
        params: dict[str, Any],
        budget: int | None = None,
        required_permissions: set[str] | list[str] | None = None,
        timeout_override: float | None = None,
    ) -> dict[str, Any]:
        if self._base_resolver is not None and self._is_pure_math_alu(capability_name):
            return await self._base_resolver.resolve_and_execute(
                capability_name,
                params,
                budget=budget,
                required_permissions=required_permissions,
                timeout_override=timeout_override,
            )
        return {
            "error": (
                f"Side-effecting capability '{capability_name}' is denied in speculative reasoning fork"
            )
        }


@dataclass
class RuntimeConfig:
    """Configuration for the reasoning runtime."""

    # Maximum operators to invoke in a single reasoning pass
    max_operators_per_pass: int = 5

    # Minimum composite score to consider an operator
    min_selection_score: float = 0.001

    # Whether to stop pipeline on first NO_RESULT
    stop_on_no_result: bool = False

    # Whether to merge results or keep only the best
    merge_results: bool = True


class UnifiedReasoningRuntime:
    """The cognitive execution model — A12 core.

    Usage::

        runtime = UnifiedReasoningRuntime(registry)

        # Build context from live graph
        trace = runtime.reason(
            graph=live_graph,
            problem=problem,
            budget=budget,
            scope=scope,
        )

        # Inspect trace
        for inv in trace.invocations:
            print(f"  {inv.operator_id}: {inv.result.status}")

        # The trace contains a proposed transaction — commit via
        # TransactionManager (not the runtime's responsibility).
        if trace.proposed_transaction:
            tx_manager.submit(trace.proposed_transaction)
    """

    def __init__(
        self,
        registry: OperatorRegistry,
        config: RuntimeConfig | None = None,
    ) -> None:
        self._registry = registry
        self._config = config or RuntimeConfig()

    @property
    def registry(self) -> OperatorRegistry:
        return self._registry

    def reason_for_cycle(
        self,
        graph: CognitiveGraph,
        *,
        problem_id: str,
        description: str,
        goal_node_ids: tuple[str, ...] = (),
        snapshot_sequence: int = 0,
    ) -> OperatorTrace:
        """Execute a predictive reasoning pass for an executive cognitive cycle."""
        problem = ReasoningProblem(
            problem_id=problem_id,
            problem_type=ProblemType.PREDICTION,
            description=description,
            goal_node_ids=goal_node_ids,
        )
        return self.reason(
            graph=graph,
            problem=problem,
            snapshot_sequence=snapshot_sequence,
        )

    # ── Primary Entry Point ──────────────────────────────────────────

    def reason(
        self,
        graph: CognitiveGraph,
        problem: ReasoningProblem,
        budget: ReasoningBudget | None = None,
        scope: Scope | None = None,
        cognitive_mode: str = "standard",
        node_ids: set[str] | None = None,
        snapshot_sequence: int = 0,
    ) -> OperatorTrace:
        """Execute reasoning over HCIR state.

        This is the main entry point.  It:
        1. Creates an immutable FrozenGraphView from the live graph.
        2. Builds a CognitiveContext.
        3. Selects and executes operators.
        4. Assembles an OperatorTrace with a proposed transaction.

        Args:
            graph: The live CognitiveGraph (read-only access — a frozen
                snapshot is taken immediately).
            problem: What to reason about.
            budget: Resource constraints.
            scope: Tenant/workspace isolation.
            cognitive_mode: Reasoning mode (standard, discovery, etc.).
            node_ids: Optional subset of HCIR nodes to include in the
                frozen view.  If None, relevant nodes are auto-selected
                from the problem definition.
            snapshot_sequence: Event-log sequence number for the snapshot.

        Returns:
            A complete OperatorTrace with deterministic replay data and
            a proposed HCIRTransaction (if any conclusions were reached).
        """
        start_mono = time.monotonic()

        _budget = budget or ReasoningBudget()
        _scope = scope or Scope()

        # ── Step 1: Build bounded frozen view ────────────────────────
        view_node_ids = self._compute_view_boundary(graph, problem, node_ids)
        frozen_view = FrozenGraphView.from_graph(graph, view_node_ids, snapshot_sequence)

        # ── Step 0: Pre-execution budget admission gate ──────────────
        if _budget.compute_ms <= 0 or _budget.max_operators <= 0:
            trace = OperatorTrace(
                problem=problem,
                context_hash=frozen_view.content_hash,
                final_result=CognitiveResult(
                    status=ResultStatus.BUDGET_EXCEEDED,
                    operator_id="unified_runtime",
                    metadata={"reason": "Zero or exhausted compute/operator budget at admission"},
                ),
                total_wall_clock_ms=(time.monotonic() - start_mono) * 1000.0,
            )
            return trace

        # ── Step 2: Build immutable context ──────────────────────────
        context = CognitiveContext(
            graph_view=frozen_view,
            problem=problem,
            budget=_budget,
            scope=_scope,
            cognitive_mode=cognitive_mode,
        )

        # ── Step 3: Select operators ─────────────────────────────────
        selection = self._registry.select(
            problem, context, min_applicability=self._config.min_selection_score
        )
        selection = [s for s in selection if s.composite_score >= self._config.min_selection_score]

        if not selection:
            trace = OperatorTrace(
                problem=problem,
                context_hash=frozen_view.content_hash,
                final_result=CognitiveResult(
                    status=ResultStatus.NO_RESULT,
                    operator_id="unified_runtime",
                    metadata={"reason": "No admissible operators selected within budget"},
                ),
                total_wall_clock_ms=(time.monotonic() - start_mono) * 1000.0,
            )
            logger.warning("No operators selected for problem '%s'", problem.problem_id)
            return trace

        # ── Step 4: Execute operators (pipeline) ─────────────────────
        trace = OperatorTrace(
            problem=problem,
            context_hash=frozen_view.content_hash,
        )

        results: list[CognitiveResult] = []
        operators_run = 0
        total_sim_steps = 0
        budget_exhausted = False

        for score in selection:
            if operators_run >= self._config.max_operators_per_pass:
                logger.info(
                    "Reached max operators per pass (%d)",
                    self._config.max_operators_per_pass,
                )
                break

            if operators_run >= _budget.max_operators:
                logger.info(
                    "Reached budget operator limit (%d)",
                    _budget.max_operators,
                )
                break

            elapsed_ms = (time.monotonic() - start_mono) * 1000.0
            remaining_ms = _budget.compute_ms - elapsed_ms
            remaining_sim = _budget.simulation_steps - total_sim_steps
            if remaining_ms <= 0.0 or (_budget.simulation_steps > 0 and remaining_sim <= 0):
                budget_exhausted = True
                logger.info("Budget exhausted before operator '%s'", score.operator_id)
                break

            operator = self._registry.get(score.operator_id)
            if operator is None:
                continue

            # Check prerequisites
            if not self._prerequisites_satisfied(operator.prerequisites, trace):
                logger.debug(
                    "Skipping operator '%s' — prerequisites not met",
                    score.operator_id,
                )
                continue

            step_budget = ReasoningBudget(
                compute_ms=max(1, int(remaining_ms)),
                simulation_steps=max(0, remaining_sim),
                memory_bytes=_budget.memory_bytes,
                max_operators=max(0, _budget.max_operators - operators_run),
                operator_depth=_budget.operator_depth,
            )
            step_context = CognitiveContext(
                graph_view=frozen_view,
                problem=problem,
                budget=step_budget,
                scope=_scope,
                cognitive_mode=cognitive_mode,
            )

            # Execute
            inv_wall_start = time.time()
            inv_start = time.monotonic()
            try:
                result = operator.execute(problem, step_context)
                result.operator_id = score.operator_id
            except Exception as e:
                logger.error(
                    "Operator '%s' raised during execute: %s",
                    score.operator_id,
                    e,
                    exc_info=True,
                )
                result = CognitiveResult(
                    status=ResultStatus.ERROR,
                    operator_id=score.operator_id,
                    metadata={"error": str(e)},
                )
                self._registry.record_outcome(score.operator_id, False)
            else:
                success = result.status in (ResultStatus.SUCCESS, ResultStatus.PARTIAL)
                self._registry.record_outcome(score.operator_id, success)

            inv_end = time.monotonic()
            inv_wall_end = time.time()
            inv_ms = (inv_end - inv_start) * 1000.0
            if result.resource_cost.wall_clock_ms <= 0.0:
                result.resource_cost.wall_clock_ms = inv_ms
            total_sim_steps += max(0, int(result.resource_cost.simulation_steps_used))

            invocation = OperatorInvocation(
                operator_id=score.operator_id,
                problem_id=problem.problem_id,
                context_hash=frozen_view.content_hash,
                result=result,
                started_at=inv_wall_start,
                finished_at=inv_wall_end,
                selection_score=score.composite_score,
            )
            trace.invocations.append(invocation)
            results.append(result)
            operators_run += 1

            post_elapsed_ms = (time.monotonic() - start_mono) * 1000.0
            if post_elapsed_ms >= _budget.compute_ms or (
                _budget.simulation_steps > 0 and total_sim_steps >= _budget.simulation_steps
            ):
                budget_exhausted = True
                logger.info("Budget exhausted after %d operators", operators_run)
                break

            if self._config.stop_on_no_result and result.status == ResultStatus.NO_RESULT:
                break

        # ── Step 5: Merge results ────────────────────────────────────
        if not results and budget_exhausted:
            final_result = CognitiveResult(
                status=ResultStatus.BUDGET_EXCEEDED,
                operator_id="unified_runtime",
                metadata={"reason": "Compute or simulation budget exhausted"},
            )
        else:
            final_result = self._merge_results(results, problem)
        trace.final_result = final_result

        # ── Step 6: Assemble proposed transaction (eligible results only) ──
        if (
            final_result.status in (ResultStatus.SUCCESS, ResultStatus.PARTIAL)
            and final_result.proposed_transitions
        ):
            transaction = HCIRTransaction(
                author=f"reasoning_runtime:{problem.problem_id}",
                parent_snapshot_hash=frozen_view.content_hash,
                operations=final_result.proposed_transitions,
                provenance=Provenance(
                    created_by="unified_reasoning_runtime",
                    trace_id=trace.trace_id,
                    reason=f"Reasoning result for {problem.problem_type}",
                    source_type="inferred",
                ),
            )
            trace.proposed_transaction = transaction

        trace.total_wall_clock_ms = (time.monotonic() - start_mono) * 1000.0

        logger.info(
            "Reasoning complete: problem='%s' operators=%d wall_clock=%.1fms conclusions=%d",
            problem.problem_id,
            operators_run,
            trace.total_wall_clock_ms,
            len(final_result.conclusions),
        )

        return trace

    # ── View Boundary Computation ────────────────────────────────────

    @staticmethod
    def _compute_view_boundary(
        graph: CognitiveGraph,
        problem: ReasoningProblem,
        explicit_ids: set[str] | None,
    ) -> set[str] | None:
        """Determine which HCIR nodes to include in the frozen view.

        If explicit_ids is provided, use those.
        Otherwise, auto-select from problem definition.
        If no node IDs are specified anywhere, return None (full graph).
        """
        if explicit_ids is not None:
            return explicit_ids

        # Auto-select from problem definition
        auto_ids: set[str] = set()
        auto_ids.update(problem.goal_node_ids)
        auto_ids.update(problem.evidence_node_ids)
        auto_ids.update(problem.constraint_node_ids)
        auto_ids.update(problem.focus_node_ids)

        # For planning problems, the action affordances and physical entities form the decision space
        if problem.problem_type == ProblemType.PLANNING:
            for act in graph.nodes_by_type(HCIRNodeType.ACTION):
                auto_ids.add(act.id)
            for ent in graph.nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY):
                auto_ids.add(ent.id)

        if not auto_ids:
            return None  # Full graph view

        # Expand to include 1-hop neighbors for context
        expanded: set[str] = set(auto_ids)
        for nid in auto_ids:
            for edge in graph.edges_from(nid):
                expanded.update(edge.targets)
                expanded.add(edge.id)  # Not a node, but keep edge refs
            for edge in graph.edges_to(nid):
                expanded.update(edge.sources)

        # Filter to actual nodes
        return {nid for nid in expanded if graph.has_node(nid)}

    # ── Pipeline Helpers ─────────────────────────────────────────────

    @staticmethod
    def _prerequisites_satisfied(
        prerequisites: tuple[str, ...],
        trace: OperatorTrace,
    ) -> bool:
        """Check if all prerequisite operators have already run successfully."""
        if not prerequisites:
            return True

        completed = {
            inv.operator_id
            for inv in trace.invocations
            if inv.result.status in (ResultStatus.SUCCESS, ResultStatus.PARTIAL)
        }
        return all(p in completed for p in prerequisites)

    def _merge_results(
        self,
        results: list[CognitiveResult],
        problem: ReasoningProblem,
    ) -> CognitiveResult:
        """Merge multiple operator results into a final result.

        Strategy:
        - Conclusions from all operators are merged (later overrides earlier
          for same key).
        - Confidence is the weighted average by applicability.
        - Evidence refs are unioned.
        - Assumptions are unioned.
        - Proposed transitions are concatenated.
        - Provenance chains are collected.
        - Resource costs are summed.
        """
        if not results:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                metadata={"reason": "No operator results to merge"},
            )

        if len(results) == 1:
            return results[0]

        # Merge
        merged_conclusions: dict[str, Any] = {}
        merged_evidence: list[str] = []
        merged_assumptions: list[str] = []
        merged_transitions: list[TransactionOperation] = []
        merged_provenance: list[ProvenanceChain] = []
        total_cost = ResourceCost()
        confidences: list[float] = []

        seen_evidence: set[str] = set()
        seen_assumptions: set[str] = set()
        best_action_conf = -1.0
        error_messages: list[str] = []

        for result in results:
            total_cost.wall_clock_ms += result.resource_cost.wall_clock_ms
            total_cost.operators_invoked += 1
            total_cost.simulation_steps_used += result.resource_cost.simulation_steps_used
            total_cost.nodes_read += result.resource_cost.nodes_read
            total_cost.edges_read += result.resource_cost.edges_read

            if result.status not in (ResultStatus.SUCCESS, ResultStatus.PARTIAL):
                err = result.metadata.get("error") if isinstance(result.metadata, dict) else None
                if err:
                    error_messages.append(f"{result.operator_id}: {err}")
                continue

            for k, v in result.conclusions.items():
                if k == "best_action":
                    if v and result.confidence > best_action_conf:
                        merged_conclusions["best_action"] = v
                        best_action_conf = result.confidence
                        if "action_id" in result.conclusions:
                            merged_conclusions["action_id"] = result.conclusions["action_id"]
                elif k == "action_id":
                    if not merged_conclusions.get("action_id"):
                        merged_conclusions["action_id"] = v
                else:
                    merged_conclusions[k] = v

            confidences.append(result.confidence)

            for ref in result.evidence_refs:
                if ref not in seen_evidence:
                    merged_evidence.append(ref)
                    seen_evidence.add(ref)

            for assumption in result.assumptions:
                if assumption not in seen_assumptions:
                    merged_assumptions.append(assumption)
                    seen_assumptions.add(assumption)

            merged_transitions.extend(result.proposed_transitions)
            merged_provenance.extend(result.provenance_chains)

        # Average confidence across eligible results only
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        # Truthful aggregate status
        statuses = [r.status for r in results]
        if all(s == ResultStatus.SUCCESS for s in statuses):
            final_status = ResultStatus.SUCCESS
        elif any(s in (ResultStatus.SUCCESS, ResultStatus.PARTIAL) for s in statuses):
            final_status = ResultStatus.PARTIAL
        elif any(s == ResultStatus.ERROR for s in statuses):
            final_status = ResultStatus.ERROR
        elif any(s == ResultStatus.BUDGET_EXCEEDED for s in statuses):
            final_status = ResultStatus.BUDGET_EXCEEDED
        elif all(s == ResultStatus.NO_RESULT for s in statuses):
            final_status = ResultStatus.NO_RESULT
        else:
            final_status = ResultStatus.ERROR

        meta: dict[str, Any] = {}
        if error_messages:
            meta["errors"] = error_messages

        return CognitiveResult(
            status=final_status,
            conclusions=merged_conclusions,
            confidence=avg_confidence,
            evidence_refs=merged_evidence,
            assumptions=merged_assumptions,
            proposed_transitions=merged_transitions,
            provenance_chains=merged_provenance,
            operator_id="unified_runtime_merged",
            resource_cost=total_cost,
            metadata=meta,
        )

    async def execute_homoiconic_program(
        self,
        graph: CognitiveGraph,
        stream: Any,
        services: Any,
        *,
        problem_id: str = "cortical_program",
        scope: Scope | None = None,
        initial_bindings: dict[str, Any] | None = None,
    ) -> OperatorTrace:
        """Execute an ISA v2 `InstructionStream` on an isolated simulation fork and propose a transaction."""
        from collections.abc import Mapping as _Mapping

        from hbllm.hcir.interpreter import HCIRInterpreter
        from hbllm.hcir.kernel.event_bus import KernelEventBus
        from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
        from hbllm.hcir.kernel.services import KernelServices
        from hbllm.hcir.kernel.transaction_manager import TransactionManager
        from hbllm.hcir.kernel.verification import create_default_pipeline
        from hbllm.hcir.transactions import TransactionOp
        from hbllm.hcir.workspace import HCIRWorkspaceState

        start_mono = time.monotonic()
        frozen_view = FrozenGraphView.from_graph(graph)
        eff_scope = scope or Scope()
        fork_graph = graph.fork()
        base_ids = set(graph.nodes.keys())
        base_edge_ids = set(graph.edges.keys())

        fork_ws = HCIRWorkspaceState(
            graph=fork_graph,
            tenant_id=eff_scope.tenant_id,
            branch_mode=BranchMode.SIMULATION,
            branch_name=f"reasoning_fork:{problem_id}",
        )
        isolated_bus = KernelEventBus()
        isolated_scheduler = KernelInstructionScheduler()
        spec_resolver = _SpeculativeCapabilityResolver(
            base_resolver=getattr(services, "capability_resolver", None)
            if services is not None
            else None
        )
        if services is None:
            fork_tx_mgr = TransactionManager(
                fork_ws,
                verification_stages=create_default_pipeline(default_scope=eff_scope),
                event_bus=None,
            )
            fork_services = KernelServices(
                workspace=fork_ws,
                transaction_manager=fork_tx_mgr,
                capability_resolver=spec_resolver,
                scheduler=isolated_scheduler,
                event_bus=isolated_bus,
            )
        else:
            fork_tx_mgr = services.transaction_manager.spawn_for(fork_ws, suppress_events=True)
            fork_services = KernelServices(
                workspace=fork_ws,
                transaction_manager=fork_tx_mgr,
                capability_resolver=spec_resolver,
                scheduler=isolated_scheduler,
                event_bus=isolated_bus,
            )
        fork_ws.attach_transaction_manager(fork_tx_mgr)

        interp = HCIRInterpreter(fork_ws, services=fork_services)
        binds = dict(initial_bindings) if isinstance(initial_bindings, _Mapping) else None
        exec_error: str | None = None
        try:
            exec_res = await interp.execute(stream, initial_bindings=binds)
            exec_ok = bool(exec_res.success)
            exec_error = exec_res.error
            completed_evt = exec_res.events[0] if exec_res.events else {}
        except Exception as exc:
            logger.warning("Speculative homoiconic program '%s' raised: %s", problem_id, exc)
            exec_ok = False
            exec_error = str(exc)
            completed_evt = {}

        proposed_ops: list[TransactionOperation] = []
        if exec_ok:
            for nid, node in fork_ws.graph.nodes.items():
                prev_node = graph.nodes.get(nid)
                if prev_node is None or prev_node.model_dump() != node.model_dump():
                    proposed_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE
                            if nid in base_ids
                            else TransactionOp.ADD_NODE,
                            node_id=nid,
                            node_data=node.model_dump(),
                        )
                    )
            for nid in base_ids - set(fork_ws.graph.nodes.keys()):
                proposed_ops.append(TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=nid))
            for eid, edge in fork_ws.graph.edges.items():
                prev_edge = graph.edges.get(eid)
                if prev_edge is None or prev_edge.model_dump() != edge.model_dump():
                    proposed_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE
                            if eid in base_edge_ids
                            else TransactionOp.ADD_EDGE,
                            edge_id=eid,
                            edge_data=edge.model_dump(),
                        )
                    )
            for eid in base_edge_ids - set(fork_ws.graph.edges.keys()):
                proposed_ops.append(TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=eid))

        final_res = CognitiveResult(
            status=ResultStatus.SUCCESS if exec_ok else ResultStatus.ERROR,
            conclusions={
                "program_description": getattr(stream, "description", problem_id),
                "return_value": completed_evt.get("return_value") if exec_ok else None,
                "registers": completed_evt.get("registers", {}) if exec_ok else {},
            },
            confidence=1.0 if exec_ok else 0.0,
            proposed_transitions=proposed_ops,
            operator_id=problem_id,
            metadata={"error": exec_error} if exec_error else {},
        )
        tx = (
            HCIRTransaction(
                author=f"reasoning_runtime:{problem_id}",
                tenant_id=eff_scope.tenant_id,
                parent_snapshot_hash=frozen_view.content_hash,
                operations=proposed_ops,
                provenance=Provenance(
                    created_by="unified_reasoning_runtime", source_type="inferred"
                ),
            )
            if (exec_ok and proposed_ops)
            else None
        )
        return OperatorTrace(
            problem=ReasoningProblem(
                problem_id=problem_id,
                problem_type=ProblemType.CUSTOM,
                description=getattr(stream, "description", problem_id),
            ),
            context_hash=frozen_view.content_hash,
            final_result=final_res,
            proposed_transaction=tx,
            total_wall_clock_ms=(time.monotonic() - start_mono) * 1000.0,
        )

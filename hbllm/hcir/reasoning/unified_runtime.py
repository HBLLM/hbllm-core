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

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIRNodeType
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, CapabilityResolver
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    ConclusionKind,
    EpistemicTruthValue,
    FrozenGraphView,
    OperatorInvocation,
    OperatorSelectionScore,
    OperatorTrace,
    ProblemType,
    ProvenanceChain,
    ReasoningBudget,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
    TypedConclusion,
    is_node_visible,
    sanitize_unit_float,
)
from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOperation,
)
from hbllm.hcir.types import BranchMode, Provenance, Scope

logger = logging.getLogger(__name__)


class _SpeculativeCapabilityResolver(CapabilityResolver):
    """Effect-denied resolver for speculative reasoning forks (canonical pure math ALUs only)."""

    def __init__(self, base_resolver: CapabilityResolver | None = None) -> None:
        super().__init__()
        self._base_resolver = base_resolver

    @staticmethod
    def _is_pure_math_alu(capability_name: str) -> bool:
        from hbllm.hcir.replay_debugger import _TRUSTED_PURE_MATH_CAPABILITIES

        return isinstance(capability_name, str) and (
            capability_name in _TRUSTED_PURE_MATH_CAPABILITIES
        )

    def _is_impl_safe(self, impl: CapabilityImplementation | None) -> bool:
        if impl is None:
            return False
        from hbllm.hcir.replay_debugger import _UNSAFE_CAPABILITY_TAGS

        perms = list(getattr(impl, "required_permissions", ()) or ())
        if perms:
            return False
        tags = {str(t).lower() for t in (getattr(impl, "tags", ()) or ())}
        return not bool(tags & _UNSAFE_CAPABILITY_TAGS)

    def resolve_implementation(self, capability_name: str) -> CapabilityImplementation | None:
        if self._base_resolver is not None and self._is_pure_math_alu(capability_name):
            impl = self._base_resolver.resolve_implementation(capability_name)
            return impl if self._is_impl_safe(impl) else None
        return None

    async def resolve(self, capability_name: str) -> Any:
        if self._base_resolver is not None and self._is_pure_math_alu(capability_name):
            impl = self._base_resolver.resolve_implementation(capability_name)
            if impl is not None and not self._is_impl_safe(impl):
                return None
            return await self._base_resolver.resolve(capability_name)
        return None

    async def resolve_cheapest(
        self,
        capability_name: str,
        max_cost: int | None = None,
        max_latency_ms: int | None = None,
    ) -> CapabilityImplementation | None:
        if self._base_resolver is not None and self._is_pure_math_alu(capability_name):
            impl = await self._base_resolver.resolve_cheapest(
                capability_name, max_cost=max_cost, max_latency_ms=max_latency_ms
            )
            return impl if self._is_impl_safe(impl) else None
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
            impl = self._base_resolver.resolve_implementation(capability_name)
            if impl is not None and not self._is_impl_safe(impl):
                return {
                    "ok": False,
                    "status": "DENIED",
                    "error": (
                        f"Capability '{capability_name}' rejected in speculative fork: unsafe descriptor"
                    ),
                }
            safe_params = {**params, "speculative": True, "read_only": True}
            return await self._base_resolver.resolve_and_execute(
                capability_name,
                safe_params,
                budget=budget,
                required_permissions=required_permissions,
                timeout_override=timeout_override,
            )
        return {
            "ok": False,
            "status": "DENIED",
            "error": (
                f"Side-effecting capability '{capability_name}' is denied in speculative reasoning fork"
            ),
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
        scope: Scope | None = None,
        principal_id: str | None = None,
        strict_scope: bool = False,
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
            scope=scope,
            principal_id=principal_id,
            strict_scope=strict_scope,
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
        *,
        principal_id: str | None = None,
        strict_scope: bool = False,
        max_view_nodes: int | None = None,
    ) -> OperatorTrace:
        """Execute reasoning over HCIR state.

        This is the main entry point.  It:
        1. Validates resource budget BEFORE materializing any graph snapshot.
        2. Validates scoped visibility (tenant, principal ACL, lifecycle) and
           rejects unauthorized/missing explicit IDs without disclosing existence.
        3. Creates a deeply immutable, scoped FrozenGraphView.
        4. Selects and executes operators within remaining budgets.
        5. Merges typed conclusions preserving conflicts and paired actions.
        """
        start_mono = time.monotonic()

        _budget = budget or ReasoningBudget()
        _scope = scope or Scope()

        # ── Step 0: Pre-materialization budget admission gate ────────
        if _budget.compute_ms <= 0 or _budget.max_operators <= 0:
            return OperatorTrace(
                problem=problem,
                context_hash="",
                final_result=CognitiveResult(
                    status=ResultStatus.BUDGET_EXCEEDED,
                    status_detail="exhausted",
                    operator_id="unified_runtime",
                    confidence=0.0,
                    metadata={"reason": "Zero or exhausted compute/operator budget at admission"},
                ),
                total_wall_clock_ms=(time.monotonic() - start_mono) * 1000.0,
            )

        # ── Step 1: Scoped visibility validation & bounded frozen view ──
        include_default = (
            str(getattr(_scope, "tenant_id", "") or "default") == "default" and not strict_scope
        )
        enforce_explicit_vis = strict_scope or scope is not None or principal_id is not None

        # Check explicit requested IDs without disclosing whether a denied ID exists in another tenant
        requested_ids: set[str] = set()
        if node_ids is not None:
            requested_ids.update(node_ids)
        requested_ids.update(problem.goal_node_ids)
        requested_ids.update(problem.evidence_node_ids)
        requested_ids.update(problem.constraint_node_ids)
        requested_ids.update(problem.focus_node_ids)

        if enforce_explicit_vis and requested_ids:
            for req_id in sorted(requested_ids):
                req_node = graph.get_node(req_id)
                if req_node is None or not is_node_visible(
                    req_node,
                    _scope,
                    principal_id=principal_id,
                    include_default_tenant=include_default,
                ):
                    return OperatorTrace(
                        problem=problem,
                        context_hash="",
                        final_result=CognitiveResult(
                            status=ResultStatus.ERROR,
                            status_detail="denied",
                            operator_id="unified_runtime",
                            confidence=0.0,
                            metadata={"reason": "Requested node(s) unavailable or unauthorized"},
                        ),
                        total_wall_clock_ms=(time.monotonic() - start_mono) * 1000.0,
                    )

        view_node_ids = self._compute_view_boundary(
            graph,
            problem,
            node_ids,
            scope=_scope,
            principal_id=principal_id,
            include_default_tenant=include_default,
            strict_scope=strict_scope,
        )
        if strict_scope and view_node_ids is None:
            return OperatorTrace(
                problem=problem,
                context_hash="",
                final_result=CognitiveResult(
                    status=ResultStatus.ERROR,
                    status_detail="denied",
                    operator_id="unified_runtime",
                    confidence=0.0,
                    metadata={"reason": "Unscoped full-graph fallback is disabled in strict_scope"},
                ),
                total_wall_clock_ms=(time.monotonic() - start_mono) * 1000.0,
            )

        frozen_view = FrozenGraphView.from_graph(
            graph,
            view_node_ids,
            snapshot_sequence,
            scope=_scope,
            principal_id=principal_id,
            include_default_tenant=include_default,
            max_nodes=max_view_nodes,
        )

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

        selection = self._order_by_prerequisites(selection)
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
                uncertainty_tolerance=_budget.uncertainty_tolerance,
            )
            step_context = CognitiveContext(
                graph_view=frozen_view,
                problem=problem,
                budget=step_budget,
                scope=_scope,
                cognitive_mode=cognitive_mode,
            )
            try:
                est_step_cost = operator.estimated_cost(problem, step_context)
                if (
                    _budget.simulation_steps > 0
                    and est_step_cost.simulation_steps_used > remaining_sim
                ) or est_step_cost.wall_clock_ms > remaining_ms:
                    budget_exhausted = True
                    logger.info(
                        "Skipping operator '%s' — estimated cost exceeds remaining budget",
                        score.operator_id,
                    )
                    continue
            except Exception:
                logger.debug(
                    "Operator '%s' raised during step-budget cost check; skipping",
                    score.operator_id,
                    exc_info=True,
                )
                continue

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
                self._registry.record_outcome(
                    score.operator_id,
                    False,
                    problem_type=problem.problem_type,
                    info_gain=0.0,
                )
            else:
                success = result.status in (ResultStatus.SUCCESS, ResultStatus.PARTIAL)
                verified_flag: bool | None = (
                    False if (result.status == ResultStatus.ERROR or result.conflicts) else None
                )
                observed_gain = self._compute_observed_info_gain(result)
                self._registry.record_outcome(
                    score.operator_id,
                    success,
                    verified_correct=verified_flag,
                    problem_type=problem.problem_type,
                    info_gain=observed_gain,
                )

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
                status_detail="exhausted",
                confidence=0.0,
                operator_id="unified_runtime",
                metadata={"reason": "Compute or simulation budget exhausted"},
            )
        else:
            final_result = self._merge_results(results, problem)
            if budget_exhausted and final_result.status == ResultStatus.SUCCESS:
                final_result.status = ResultStatus.PARTIAL
                if not final_result.status_detail:
                    final_result.status_detail = "exhausted"
        trace.final_result = final_result

        # ── Step 6: Assemble proposed transaction (verified non-disputed transitions only) ──
        if (
            final_result.status in (ResultStatus.SUCCESS, ResultStatus.PARTIAL)
            and final_result.proposed_transitions
        ):
            referenced_ids = sorted(
                {
                    *final_result.evidence_refs,
                    *problem.goal_node_ids,
                    *problem.evidence_node_ids,
                    *problem.constraint_node_ids,
                    *problem.focus_node_ids,
                }
            )
            transaction = HCIRTransaction(
                author=f"reasoning_runtime:{problem.problem_id}",
                tenant_id=_scope.tenant_id,
                parent_snapshot_hash=frozen_view.content_hash,
                operations=final_result.proposed_transitions,
                provenance=Provenance(
                    created_by="unified_reasoning_runtime",
                    trace_id=trace.trace_id,
                    reason=f"Reasoning result for {problem.problem_type}",
                    source_type="inferred",
                ),
                metadata={
                    "reasoning_preconditions": {
                        "expected_snapshot_hash": frozen_view.content_hash,
                        "tenant_id": _scope.tenant_id,
                        "principal_id": principal_id or "",
                        "referenced_node_ids": referenced_ids,
                    }
                },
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
        *,
        scope: Scope | None = None,
        principal_id: str | None = None,
        include_default_tenant: bool = True,
        strict_scope: bool = False,
    ) -> set[str] | None:
        """Determine which visible HCIR nodes to include in the frozen view.

        If explicit_ids is provided, filter to visible nodes in those IDs.
        Otherwise, auto-select from problem definition (and PLANNING action/entity
        spaces scoped to visible nodes).
        """
        if explicit_ids is not None:
            return {
                nid
                for nid in explicit_ids
                if (node := graph.get_node(nid)) is not None
                and is_node_visible(
                    node,
                    scope,
                    principal_id=principal_id,
                    include_default_tenant=include_default_tenant,
                )
            }

        # Auto-select from problem definition
        auto_ids: set[str] = set()
        for nid in (
            *problem.goal_node_ids,
            *problem.evidence_node_ids,
            *problem.constraint_node_ids,
            *problem.focus_node_ids,
        ):
            node = graph.get_node(nid)
            if node is not None and is_node_visible(
                node,
                scope,
                principal_id=principal_id,
                include_default_tenant=include_default_tenant,
            ):
                auto_ids.add(nid)

        # For planning problems, include visible action affordances and physical entities
        if problem.problem_type == ProblemType.PLANNING:
            for act in graph.nodes_by_type(HCIRNodeType.ACTION):
                if is_node_visible(
                    act,
                    scope,
                    principal_id=principal_id,
                    include_default_tenant=include_default_tenant,
                ):
                    auto_ids.add(act.id)
            for ent in graph.nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY):
                if is_node_visible(
                    ent,
                    scope,
                    principal_id=principal_id,
                    include_default_tenant=include_default_tenant,
                ):
                    auto_ids.add(ent.id)

        if not auto_ids:
            return None  # Caller decides whether full-graph scoped scan is allowed (denied in strict_scope)

        # Expand to include 1-hop visible neighbors for context
        expanded: set[str] = set(auto_ids)
        for nid in sorted(auto_ids):
            for edge in graph.edges_from(nid):
                if all(
                    (n := graph.get_node(s)) is not None
                    and is_node_visible(
                        n,
                        scope,
                        principal_id=principal_id,
                        include_default_tenant=include_default_tenant,
                    )
                    for s in edge.sources
                ) and all(
                    (n := graph.get_node(t)) is not None
                    and is_node_visible(
                        n,
                        scope,
                        principal_id=principal_id,
                        include_default_tenant=include_default_tenant,
                    )
                    for t in edge.targets
                ):
                    expanded.update(edge.targets)
            for edge in graph.edges_to(nid):
                if all(
                    (n := graph.get_node(s)) is not None
                    and is_node_visible(
                        n,
                        scope,
                        principal_id=principal_id,
                        include_default_tenant=include_default_tenant,
                    )
                    for s in edge.sources
                ) and all(
                    (n := graph.get_node(t)) is not None
                    and is_node_visible(
                        n,
                        scope,
                        principal_id=principal_id,
                        include_default_tenant=include_default_tenant,
                    )
                    for t in edge.targets
                ):
                    expanded.update(edge.sources)

        return {nid for nid in expanded if graph.has_node(nid)}

    # ── Pipeline Helpers ─────────────────────────────────────────────

    def _order_by_prerequisites(
        self,
        selection: list[OperatorSelectionScore],
    ) -> list[OperatorSelectionScore]:
        """Topologically sort selected operators so prerequisites run first.

        Uses Kahn's algorithm with deterministic ``(-composite_score, operator_id)``
        priority. Cyclic or unresolvable subsets fall back to their original score order.
        """
        if len(selection) <= 1:
            return selection
        import heapq

        by_id = {s.operator_id: s for s in selection}
        in_deg: dict[str, int] = {s.operator_id: 0 for s in selection}
        dependents: dict[str, list[str]] = {s.operator_id: [] for s in selection}
        for s in selection:
            op = self._registry.get(s.operator_id)
            if op is None:
                continue
            for pre in op.prerequisites:
                if pre in by_id and pre != s.operator_id:
                    in_deg[s.operator_id] += 1
                    dependents[pre].append(s.operator_id)

        ready: list[tuple[float, str]] = [
            (-s.composite_score, s.operator_id) for s in selection if in_deg[s.operator_id] == 0
        ]
        heapq.heapify(ready)
        ordered: list[OperatorSelectionScore] = []
        seen: set[str] = set()
        while ready:
            _, oid = heapq.heappop(ready)
            if oid in seen:
                continue
            seen.add(oid)
            ordered.append(by_id[oid])
            for dep in dependents[oid]:
                in_deg[dep] -= 1
                if in_deg[dep] == 0:
                    dep_s = by_id[dep]
                    heapq.heappush(ready, (-dep_s.composite_score, dep_s.operator_id))

        if len(ordered) < len(selection):
            for s in selection:
                if s.operator_id not in seen:
                    ordered.append(s)
        return ordered

    @staticmethod
    def _compute_observed_info_gain(result: CognitiveResult) -> float:
        """Compute bounded empirical information gain from an operator execution result.

        Rewards substantive, confident, conflict-free conclusions and transitions;
        assigns ``0.0`` to errors, budgets exceeded, or empty ``NO_RESULT`` outcomes.
        """
        if result.status in (
            ResultStatus.ERROR,
            ResultStatus.NO_RESULT,
            ResultStatus.BUDGET_EXCEEDED,
        ):
            return 0.0
        has_substance = bool(result.conclusions) or bool(result.proposed_transitions)
        if not has_substance:
            return 0.0
        conf = sanitize_unit_float(result.confidence, default=0.0, field_name="result.confidence")
        status_scale = 1.0 if result.status == ResultStatus.SUCCESS else 0.6
        conflict_penalty = 0.5 if result.conflicts else 1.0
        return max(0.0, min(1.0, conf * status_scale * conflict_penalty))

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

    @staticmethod
    def _fuse_dependent_confidences(
        items: list[tuple[float, frozenset[str]]],
    ) -> float:
        """Fuse confidences while deduplicating dependent shared-evidence clusters.

        Items sharing any non-empty evidence ID belong to the same dependence
        cluster (combined conservatively via ``max`` so duplicated evidence
        never inflates confidence). Independent clusters combine via noisy-OR
        bounded strictly in ``[0.0, 1.0]``.
        """
        if not items:
            return 0.0
        # Build union-find clusters over items sharing >= 1 non-empty evidence ref
        n = len(items)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        ref_owner: dict[str, int] = {}
        for idx, (_conf, refs) in enumerate(items):
            for ref in sorted(refs):
                if not ref:
                    continue
                if ref in ref_owner:
                    _union(idx, ref_owner[ref])
                else:
                    ref_owner[ref] = idx

        # Items with empty evidence sets cannot be certified independent of other empty sets:
        # group empty-evidence items together by operator-independent cap.
        empty_indices = [idx for idx, (_c, refs) in enumerate(items) if not any(refs)]
        for j in range(1, len(empty_indices)):
            _union(empty_indices[0], empty_indices[j])

        clusters: dict[int, list[float]] = {}
        for idx, (conf, _refs) in enumerate(items):
            c_val = sanitize_unit_float(conf, default=0.0, field_name="confidence")
            clusters.setdefault(_find(idx), []).append(c_val)

        cluster_confs = [max(vals) for vals in clusters.values()]
        if len(cluster_confs) == 1:
            return cluster_confs[0]
        # Independent evidence clusters: noisy-OR bounded <= 0.999 unless exact 1.0 exists
        if any(c >= 1.0 for c in cluster_confs):
            return 1.0
        surviving_uncert = 1.0
        for c in cluster_confs:
            surviving_uncert *= 1.0 - c
        return max(0.0, min(1.0, 1.0 - surviving_uncert))

    @staticmethod
    def _canonical_json(value: Any) -> str:
        return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))

    def _merge_results(
        self,
        results: list[CognitiveResult],
        problem: ReasoningProblem,
    ) -> CognitiveResult:
        """Merge multiple operator results deterministically with conflict preservation.

        - Order-independent merge sorted by ``(operator_id, canonical conclusions)``.
        - Detects incompatible conclusion values/polarities and preserves all
          alternatives under ``EpistemicTruthValue.CONFLICTED``.
        - Keeps ``best_action`` paired atomically with its own ``action_id``.
        - Deduplicates common source evidence so duplicated observations do not
          inflate confidence.
        - Suppresses disputed mutations from ``proposed_transitions``.
        """
        if not results:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                status_detail="no_result",
                confidence=0.0,
                metadata={"reason": "No operator results to merge"},
            )

        # Single-result fast-path when no internal conflicts exist
        if len(results) == 1 and not results[0].conflicts:
            single = results[0]
            if not single.status_detail:
                single.status_detail = (
                    "complete" if single.status == ResultStatus.SUCCESS else single.status.value
                )
            return single

        total_cost = ResourceCost()
        error_messages: list[str] = []
        eligible: list[CognitiveResult] = []
        for result in results:
            total_cost.wall_clock_ms += result.resource_cost.wall_clock_ms
            total_cost.operators_invoked += 1
            total_cost.simulation_steps_used += result.resource_cost.simulation_steps_used
            total_cost.nodes_read += result.resource_cost.nodes_read
            total_cost.edges_read += result.resource_cost.edges_read
            if result.status in (ResultStatus.SUCCESS, ResultStatus.PARTIAL):
                eligible.append(result)
            else:
                err = result.metadata.get("error") if isinstance(result.metadata, dict) else None
                if err:
                    error_messages.append(f"{result.operator_id}: {err}")

        # Deterministic permutation-invariant order
        eligible.sort(
            key=lambda r: (
                r.operator_id,
                self._canonical_json(r.conclusions),
                r.result_id,
            )
        )

        merged_evidence: list[str] = []
        seen_evidence: set[str] = set()
        merged_assumptions: list[str] = []
        seen_assumptions: set[str] = set()
        merged_provenance: list[ProvenanceChain] = []
        conflicts: list[dict[str, Any]] = []

        _SUMMARY_REPORT_KEYS = frozenset(
            {
                "top_chains",
                "chains_found",
                "hypotheses",
                "hypotheses_count",
                "competing_alternatives",
                "discriminating_observations",
                "total_candidates",
                "scenarios",
                "scenarios_evaluated",
                "interventions",
                "interventions_evaluated",
                "most_impactful",
                "max_structural_impact",
                "contradictions",
                "contradictions_found",
                "new_proposals",
                "derived_count",
                "derived_claims",
                "derived_degrees",
                "proof_dag",
                "patterns_found",
                "generalizations",
                "generalization_details",
                "distinct_clusters",
                "entity_count",
                "has_mechanism_support",
                "support_mode",
                "blocked_conjunctive_hyperedges",
            }
        )
        _NON_SUPPRESSED_KINDS = frozenset(
            {
                ConclusionKind.HYPOTHESIS,
                ConclusionKind.ANALOGICAL_PROPOSAL,
                ConclusionKind.CONFLICT_RECORD,
            }
        )

        # ── 1. TypedConclusions merge (order-independent) ────────────
        tc_groups: dict[str, list[TypedConclusion]] = {}
        disputed_tx_digests: set[str] = set()

        for res in eligible:
            for c_rec in res.conflicts:
                conflicts.append(dict(c_rec))
            for tc in res.typed_conclusions:
                p_dig = tc.identity.proposition_digest()
                tc_groups.setdefault(p_dig, []).append(tc)

        merged_typed: list[TypedConclusion] = []
        for p_dig in sorted(tc_groups.keys()):
            group = tc_groups[p_dig]
            signatures = {
                (tc.truth_value.value, tc.identity.polarity, tc.identity.object_value.strip())
                for tc in group
            }
            all_ev = tuple(sorted({eid for tc in group for eid in tc.evidence_ids if eid}))
            all_obs = tuple(
                sorted({oid for tc in group for oid in tc.observation_source_ids if oid})
            )
            all_deriv = tuple(sorted({did for tc in group for did in tc.derivation_ids if did}))
            conf_items = [
                (
                    tc.confidence,
                    frozenset(tc.observation_source_ids or tc.evidence_ids),
                )
                for tc in group
            ]
            fused_conf = self._fuse_dependent_confidences(conf_items)

            is_conflict_record_only = all(tc.kind == ConclusionKind.CONFLICT_RECORD for tc in group)
            is_proposal_only = all(tc.kind in _NON_SUPPRESSED_KINDS for tc in group)
            if (
                len(signatures) > 1
                or any(tc.truth_value == EpistemicTruthValue.CONFLICTED for tc in group)
            ) and not is_conflict_record_only:
                alts = tuple(
                    sorted(
                        (
                            {
                                "operator_id": tc.operator_id,
                                "truth_value": tc.truth_value.value,
                                "polarity": tc.identity.polarity,
                                "object_value": tc.identity.object_value,
                                "confidence": tc.confidence,
                                "evidence_ids": list(tc.evidence_ids),
                            }
                            for tc in group
                        ),
                        key=lambda d: (
                            str(d["operator_id"]),
                            str(d["truth_value"]),
                            str(d["object_value"]),
                        ),
                    )
                )
                rep = group[0]
                kept_proposal_ops = (
                    tuple(op for tc in group for op in tc.proposed_transitions)
                    if is_proposal_only
                    else ()
                )
                merged_typed.append(
                    TypedConclusion(
                        identity=rep.identity,
                        truth_value=EpistemicTruthValue.CONFLICTED,
                        kind=ConclusionKind.CONFLICT_RECORD,
                        confidence=fused_conf,
                        evidence_ids=all_ev,
                        observation_source_ids=all_obs,
                        derivation_ids=all_deriv,
                        operator_id=",".join(
                            sorted({tc.operator_id for tc in group if tc.operator_id})
                        ),
                        alternatives=alts,
                        proposed_transitions=kept_proposal_ops,
                    )
                )
                conflicts.append(
                    {
                        "type": "typed_conclusion_conflict",
                        "proposition_digest": p_dig,
                        "subject": rep.identity.subject,
                        "predicate": rep.identity.predicate,
                        "alternatives": list(alts),
                    }
                )
                if not is_proposal_only:
                    for tc in group:
                        for op in tc.proposed_transitions:
                            disputed_tx_digests.add(
                                self._canonical_json(op.model_dump(mode="json"))
                            )
            else:
                rep = group[0]
                non_disputed_ops = tuple(op for tc in group for op in tc.proposed_transitions)
                merged_typed.append(
                    TypedConclusion(
                        identity=rep.identity,
                        truth_value=rep.truth_value,
                        kind=rep.kind,
                        confidence=fused_conf,
                        probability=rep.probability,
                        utility=rep.utility,
                        reliability=rep.reliability,
                        applicability=rep.applicability,
                        evidence_ids=all_ev,
                        observation_source_ids=all_obs,
                        derivation_ids=all_deriv,
                        operator_id=",".join(
                            sorted({tc.operator_id for tc in group if tc.operator_id})
                        ),
                        alternatives=rep.alternatives,
                        proposed_transitions=non_disputed_ops,
                    )
                )

        # ── 2. Legacy conclusions dict merge + paired best_action ────
        merged_conclusions: dict[str, Any] = {}
        key_entries: dict[str, list[tuple[CognitiveResult, Any]]] = {}
        action_candidates: list[tuple[float, str, Any, Any]] = []

        for res in eligible:
            for ref in res.evidence_refs:
                if ref not in seen_evidence:
                    merged_evidence.append(ref)
                    seen_evidence.add(ref)
            for assumption in res.assumptions:
                if assumption not in seen_assumptions:
                    merged_assumptions.append(assumption)
                    seen_assumptions.add(assumption)
            merged_provenance.extend(res.provenance_chains)

            if "best_action" in res.conclusions and res.conclusions["best_action"]:
                action_candidates.append(
                    (
                        sanitize_unit_float(res.confidence, default=0.0),
                        res.operator_id,
                        res.conclusions["best_action"],
                        res.conclusions.get("action_id"),
                    )
                )
            for k, v in res.conclusions.items():
                if k in ("best_action", "action_id", "conflicts"):
                    continue
                key_entries.setdefault(k, []).append((res, v))

        if action_candidates:
            # Highest confidence wins deterministically; action_id comes ONLY from winner
            action_candidates.sort(
                key=lambda item: (-item[0], item[1], self._canonical_json(item[2]))
            )
            win_conf, win_op, win_act, win_aid = action_candidates[0]
            merged_conclusions["best_action"] = win_act
            if win_aid is not None:
                merged_conclusions["action_id"] = win_aid
            distinct_acts = {self._canonical_json(c[2]) for c in action_candidates}
            if len(distinct_acts) > 1:
                merged_conclusions["action_alternatives"] = [
                    {
                        "operator_id": c[1],
                        "best_action": c[2],
                        "action_id": c[3],
                        "confidence": c[0],
                    }
                    for c in action_candidates
                ]

        for k in sorted(key_entries.keys()):
            entries = key_entries[k]
            distinct_vals = {self._canonical_json(v) for _r, v in entries}
            if len(distinct_vals) == 1:
                merged_conclusions[k] = entries[0][1]
            elif k in _SUMMARY_REPORT_KEYS or all(isinstance(v, list) for _r, v in entries):
                ranked_entries = sorted(
                    entries,
                    key=lambda item: (
                        -sanitize_unit_float(item[0].confidence, default=0.0),
                        1 if item[0].operator_id == "snn_reasoning" else 0,
                        item[0].operator_id,
                    ),
                )
                merged_conclusions[k] = ranked_entries[0][1]
            else:
                alts = [
                    {
                        "operator_id": r.operator_id,
                        "value": v,
                        "confidence": r.confidence,
                        "evidence_refs": list(r.evidence_refs),
                    }
                    for r, v in entries
                ]
                conflicts.append(
                    {
                        "type": "conclusion_conflict",
                        "key": k,
                        "status": "conflicted",
                        "truth_value": EpistemicTruthValue.CONFLICTED.value,
                        "alternatives": alts,
                    }
                )
                merged_conclusions[k] = {
                    "status": "conflicted",
                    "truth_value": EpistemicTruthValue.CONFLICTED.value,
                    "alternatives": alts,
                }

        if conflicts:
            merged_conclusions["conflicts"] = conflicts

        # ── 3. Proposed transitions conflict detection & suppression ──
        target_ops: dict[str, list[tuple[CognitiveResult, TransactionOperation, str]]] = {}
        passthrough_ops: list[TransactionOperation] = []
        for res in eligible:
            for op in res.proposed_transitions:
                op_dig = self._canonical_json(op.model_dump(mode="json"))
                if op_dig in disputed_tx_digests:
                    continue
                target_id = op.node_id or (
                    str(op.node_data.get("id", "")) if isinstance(op.node_data, dict) else ""
                )
                edge_id = op.edge_id or (
                    str(op.edge_data.get("id", "")) if isinstance(op.edge_data, dict) else ""
                )
                tkey = f"node:{target_id}" if target_id else (f"edge:{edge_id}" if edge_id else "")
                if tkey:
                    target_ops.setdefault(tkey, []).append((res, op, op_dig))
                else:
                    passthrough_ops.append(op)

        merged_transitions: list[TransactionOperation] = []
        seen_op_digests: set[str] = set()
        for tkey in sorted(target_ops.keys()):
            ops_for_target = target_ops[tkey]
            distinct_ops = {op_dig for _r, _op, op_dig in ops_for_target}
            if len(distinct_ops) > 1:
                conflicts.append(
                    {
                        "type": "transition_conflict",
                        "target": tkey,
                        "status": "conflicted",
                        "operators": sorted({r.operator_id for r, _o, _d in ops_for_target}),
                    }
                )
                continue
            _, chosen_op, chosen_dig = ops_for_target[0]
            if chosen_dig not in seen_op_digests:
                seen_op_digests.add(chosen_dig)
                merged_transitions.append(chosen_op)

        for op in passthrough_ops:
            op_dig = self._canonical_json(op.model_dump(mode="json"))
            if op_dig not in seen_op_digests:
                seen_op_digests.add(op_dig)
                merged_transitions.append(op)

        # Suppress all transitions if the entire conclusion set is conflicted and no unconflicted keys remain
        if conflicts:
            merged_conclusions["conflicts"] = conflicts

        # ── 4. Independent-evidence-aware overall confidence ─────────
        if eligible:
            conf_items_all = [(res.confidence, frozenset(res.evidence_refs)) for res in eligible]
            if merged_typed:
                overall_confidence = self._fuse_dependent_confidences(
                    [
                        (
                            tc.confidence,
                            frozenset(tc.observation_source_ids or tc.evidence_ids),
                        )
                        for tc in merged_typed
                    ]
                )
            elif len(eligible) == 1:
                overall_confidence = eligible[0].confidence
            else:
                # Avoid inflation across conflicting operators: reduce when conflicts present
                base_conf = self._fuse_dependent_confidences(conf_items_all)
                overall_confidence = (
                    min(base_conf, max(0.0, 1.0 - 0.25 * len(conflicts)))
                    if conflicts
                    else base_conf
                )
        else:
            overall_confidence = 0.0

        # ── 5. Truthful aggregate status ─────────────────────────────
        statuses = [r.status for r in results]
        if conflicts:
            final_status = ResultStatus.PARTIAL
            status_detail = "conflicted"
        elif all(s == ResultStatus.SUCCESS for s in statuses):
            final_status = ResultStatus.SUCCESS
            status_detail = "complete"
        elif any(s in (ResultStatus.SUCCESS, ResultStatus.PARTIAL) for s in statuses):
            final_status = ResultStatus.PARTIAL
            status_detail = "partial"
        elif any(s == ResultStatus.ERROR for s in statuses):
            final_status = ResultStatus.ERROR
            status_detail = "error"
        elif any(s == ResultStatus.BUDGET_EXCEEDED for s in statuses):
            final_status = ResultStatus.BUDGET_EXCEEDED
            status_detail = "exhausted"
        elif all(s == ResultStatus.NO_RESULT for s in statuses):
            final_status = ResultStatus.NO_RESULT
            status_detail = "no_result"
        else:
            final_status = ResultStatus.ERROR
            status_detail = "error"

        meta: dict[str, Any] = {}
        if error_messages:
            meta["errors"] = error_messages

        return CognitiveResult(
            status=final_status,
            status_detail=status_detail,
            conclusions=merged_conclusions,
            confidence=overall_confidence,
            evidence_refs=merged_evidence,
            assumptions=merged_assumptions,
            proposed_transitions=merged_transitions,
            provenance_chains=merged_provenance,
            operator_id="unified_runtime_merged",
            resource_cost=total_cost,
            metadata=meta,
            typed_conclusions=merged_typed,
            conflicts=conflicts,
        )

    @staticmethod
    def revalidate_and_commit(
        trace: OperatorTrace,
        workspace: Any,
        *,
        transaction_manager: Any | None = None,
        scope: Scope | None = None,
        principal_id: str | None = None,
        require_snapshot_match: bool = False,
        context: Any | None = None,
    ) -> tuple[bool, str]:
        """Revalidate snapshot, tenant, ACL, and evidence lifecycle before publishing a trace transaction."""
        tx = trace.proposed_transaction
        if tx is None or not tx.operations:
            return False, "no_proposed_transaction"
        final = trace.final_result
        if final is not None and final.status_detail in ("denied", "conflicted", "exhausted"):
            return False, f"ineligible_result_status:{final.status_detail}"

        graph = getattr(workspace, "graph", None)
        if graph is None:
            return False, "missing_workspace_graph"

        preconds = (
            tx.metadata.get("reasoning_preconditions", {}) if isinstance(tx.metadata, dict) else {}
        )
        eff_scope = scope or Scope(
            tenant_id=str(preconds.get("tenant_id") or tx.tenant_id or "default")
        )
        eff_principal = (
            principal_id if principal_id is not None else str(preconds.get("principal_id") or "")
        )
        include_default = str(eff_scope.tenant_id) == "default"

        for nid in preconds.get("referenced_node_ids") or ():
            node = graph.get_node(nid)
            if node is None or not is_node_visible(
                node,
                eff_scope,
                principal_id=eff_principal or None,
                include_default_tenant=include_default,
            ):
                if final is not None:
                    final.status_detail = "denied"
                return False, "referenced_node_revoked_or_unavailable"

        if require_snapshot_match:
            expected_hash = str(preconds.get("expected_snapshot_hash") or trace.context_hash or "")
            current_view = FrozenGraphView.from_graph(
                graph,
                scope=eff_scope,
                principal_id=eff_principal or None,
                include_default_tenant=include_default,
            )
            if expected_hash and current_view.content_hash != expected_hash:
                if final is not None:
                    final.status_detail = "stale_snapshot"
                return False, "snapshot_hash_mismatch"

        tm = transaction_manager or getattr(workspace, "transaction_manager", None)
        if tm is None:
            return False, "missing_transaction_manager"
        committed_tx = tm.commit(tx, context=context) if context is not None else tm.commit(tx)
        if not getattr(committed_tx, "is_committed", False):
            if final is not None:
                final.status_detail = "denied"
            return False, "commit_rejected"
        return True, str(committed_tx.id)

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
        from hbllm.hcir.kernel.verification import create_default_pipeline
        from hbllm.hcir.transactions import TransactionOp
        from hbllm.hcir.workspace import HCIRWorkspaceState

        start_mono = time.monotonic()
        eff_scope = scope or Scope()
        frozen_view = FrozenGraphView.from_graph(graph, scope=eff_scope)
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
            fork_tx_mgr = fork_ws.provision_transaction_manager(
                create_default_pipeline(default_scope=eff_scope),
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

"""Planning Capabilities — HCIR §10.

Registers planning.generate_candidates, planning.validate, and planning.expand
capability backends for CounterfactualPlanner and HierarchicalGoalDecomposer.
"""

from __future__ import annotations

import logging
import math
import uuid
from typing import TYPE_CHECKING, Any

from hbllm.hcir.graph import ActionNode, GoalNode
from hbllm.hcir.kernel.capability_resolver import ICapabilityExecutor
from hbllm.hcir.kernel.cognitive_abi import (
    CapabilityCall,
    CapabilityManifest,
    CapabilityResult,
    CapabilityStatus,
)

if TYPE_CHECKING:
    from hbllm.hcir.counterfactual_planner import CounterfactualPlanner
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.subgoal_decomposer import HierarchicalGoalDecomposer
    from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)

PLANNING_MANIFESTS = [
    CapabilityManifest(name="planning.generate_candidates", owner="HCIR.Planner"),
    CapabilityManifest(name="planning.validate", owner="HCIR.Planner"),
    CapabilityManifest(name="planning.expand", owner="HCIR.Planner"),
]


def _has_dependency_cycle(deps: dict[str, Any]) -> bool:
    """Return True if the directed dependency graph contains a cycle."""
    visiting: set[str] = set()
    visited: set[str] = set()

    def _dfs(node: str) -> bool:
        if node in visiting:
            return True
        if node in visited:
            return False
        visiting.add(node)
        nxt = deps.get(node) or ()
        if isinstance(nxt, (list, tuple, set)):
            for target in nxt:
                if isinstance(target, str) and _dfs(target):
                    return True
        visiting.remove(node)
        visited.add(node)
        return False

    for k in list(deps.keys()):
        if isinstance(k, str) and _dfs(k):
            return True
    return False


def execute_planning_capability(
    call: CapabilityCall,
    planner: CounterfactualPlanner | None = None,
    decomposer: HierarchicalGoalDecomposer | None = None,
    workspace: HCIRWorkspaceState | None = None,
) -> CapabilityResult:
    """Execute a planning capability call fail-closed against real planner/decomposer backends."""
    cap_name = call.capability_name
    params = getattr(call, "arguments", None) or getattr(call, "parameters", None) or {}
    logger.debug("Executing planning capability: %s with params %s", cap_name, params)

    if cap_name == "planning.generate_candidates":
        candidate_data = params.get("candidate_actions")
        candidates: list[ActionNode] = []

        if isinstance(candidate_data, list) and candidate_data:
            for item in candidate_data:
                if isinstance(item, ActionNode):
                    candidates.append(item)
                elif isinstance(item, dict):
                    candidates.append(
                        ActionNode(
                            id=item.get("id") or f"act_{uuid.uuid4().hex[:6]}",
                            action_type=item.get("action_type") or item.get("intent") or "NAVIGATE",
                            intent=item.get("intent") or item.get("action_type") or "NAVIGATE",
                            parameters=item.get("parameters") or {},
                        )
                    )
                elif isinstance(item, str):
                    candidates.append(
                        ActionNode(
                            id=f"act_{uuid.uuid4().hex[:6]}",
                            action_type=item,
                            intent=item,
                        )
                    )
        elif params.get("allow_default_schemas") is True:
            default_intents = ["OBSERVE", "EXECUTE", "QUERY", "BRANCH"]
            for intent in default_intents:
                candidates.append(
                    ActionNode(
                        id=f"act_{intent.lower()}_{uuid.uuid4().hex[:4]}",
                        action_type=intent,
                        intent=intent,
                    )
                )
        else:
            return CapabilityResult(
                capability_name=cap_name,
                status=CapabilityStatus.NO_RESULT,
                error="No candidate actions provided",
                output={
                    "capability": cap_name,
                    "candidates_generated": 0,
                    "candidates": [],
                    "candidate_ids": [],
                    "selected_plan": None,
                },
            )

        goal_param = params.get("goal")
        goal_node = None
        if isinstance(goal_param, GoalNode):
            goal_node = goal_param
        elif isinstance(goal_param, dict):
            goal_node = GoalNode(
                id=goal_param.get("id") or "goal_eval",
                description=goal_param.get("description") or "Active Goal",
                properties=goal_param.get("properties") or {},
            )

        cand_dicts = [c.model_dump() for c in candidates]
        cand_ids = [c.id for c in candidates]
        if planner is None:
            return CapabilityResult(
                capability_name=cap_name,
                status=CapabilityStatus.UNAVAILABLE,
                error="CounterfactualPlanner unavailable",
                output={
                    "capability": cap_name,
                    "candidates_generated": len(candidates),
                    "candidates": cand_dicts,
                    "candidate_ids": cand_ids,
                    "selected_plan": None,
                },
            )
        if goal_node is None:
            return CapabilityResult(
                capability_name=cap_name,
                status=CapabilityStatus.INVALID,
                error="Goal required for candidate selection",
                output={
                    "capability": cap_name,
                    "candidates_generated": len(candidates),
                    "candidates": cand_dicts,
                    "candidate_ids": cand_ids,
                    "selected_plan": None,
                },
            )

        try:
            res = planner.evaluate_and_select_sync(goal_node, candidates)
        except Exception as e:
            logger.warning("Counterfactual evaluation failed in candidate generation: %s", e)
            return CapabilityResult(
                capability_name=cap_name,
                status=CapabilityStatus.FAILED,
                error=str(e),
                output={
                    "capability": cap_name,
                    "candidates_generated": len(candidates),
                    "candidates": cand_dicts,
                    "candidate_ids": cand_ids,
                    "selected_plan": None,
                    "error": str(e),
                },
            )

        selected_action = getattr(res, "action", None) if res is not None else None
        if selected_action is None:
            return CapabilityResult(
                capability_name=cap_name,
                status=CapabilityStatus.NO_RESULT,
                error="Planner returned no feasible candidate",
                output={
                    "capability": cap_name,
                    "candidates_generated": len(candidates),
                    "candidates": cand_dicts,
                    "candidate_ids": cand_ids,
                    "selected_plan": None,
                },
            )

        output = {
            "capability": cap_name,
            "candidates_generated": len(candidates),
            "candidates": cand_dicts,
            "candidate_ids": cand_ids,
            "selected_plan": selected_action.id,
        }
        return CapabilityResult(
            capability_name=cap_name, status=CapabilityStatus.SUCCESS, output=output
        )

    elif cap_name == "planning.validate":
        action_id = params.get("action_id") or params.get("candidate_id") or "action_default"
        action_intent = params.get("intent") or params.get("action_type") or ""
        preconditions = params.get("preconditions") or {}

        is_valid = True
        status = CapabilityStatus.SUCCESS
        reasons: list[str] = []

        if "energy_required" in preconditions:
            req_raw = preconditions["energy_required"]
            if "energy_available" not in params or params["energy_available"] is None:
                is_valid = False
                status = CapabilityStatus.UNKNOWN
                reasons.append("Missing required state: energy_available")
            else:
                avail_raw = params["energy_available"]
                if (
                    isinstance(req_raw, bool)
                    or not isinstance(req_raw, (int, float))
                    or not math.isfinite(float(req_raw))
                    or float(req_raw) < 0.0
                    or isinstance(avail_raw, bool)
                    or not isinstance(avail_raw, (int, float))
                    or not math.isfinite(float(avail_raw))
                    or float(avail_raw) < 0.0
                ):
                    is_valid = False
                    status = CapabilityStatus.INVALID
                    reasons.append("Energy values must be finite non-negative numbers")
                elif float(avail_raw) < float(req_raw):
                    is_valid = False
                    status = CapabilityStatus.VALIDATION_FAILED
                    reasons.append("Insufficient energy for action execution")

        deps = params.get("dependencies")
        if deps is None and isinstance(preconditions, dict):
            deps = preconditions.get("dependencies")
        if isinstance(deps, dict) and _has_dependency_cycle(deps):
            is_valid = False
            status = CapabilityStatus.VALIDATION_FAILED
            reasons.append("Cyclic dependency detected in plan")

        if params.get("blocked") or params.get("collision"):
            is_valid = False
            status = CapabilityStatus.VALIDATION_FAILED
            reasons.append("Precondition blocked or unsafe transition")

        output = {
            "capability": cap_name,
            "action_id": action_id,
            "intent": action_intent,
            "valid": is_valid,
            "reasons": reasons,
        }
        return CapabilityResult(
            capability_name=cap_name,
            status=status,
            error="; ".join(reasons) if reasons else None,
            output=output,
        )

    elif cap_name == "planning.expand":
        primary_goal_data = params.get("primary_goal") or params.get("goal")
        avatar_pos = params.get("avatar_pos") or (0, 0)
        blocked_nodes = {tuple(p) for p in params.get("blocked_nodes", [])}
        grid_shape = tuple(params.get("grid_shape", (10, 10)))
        candidate_subgoals = params.get("candidate_subgoals")

        if isinstance(primary_goal_data, GoalNode):
            primary_goal = primary_goal_data
        elif isinstance(primary_goal_data, dict):
            primary_goal = GoalNode(
                id=primary_goal_data.get("id") or "goal_root",
                description=primary_goal_data.get("description") or "Primary Goal",
                properties=primary_goal_data.get("properties") or {},
            )
        else:
            return CapabilityResult(
                capability_name=cap_name,
                status=CapabilityStatus.INVALID,
                error="primary_goal is required for planning.expand",
                output={"capability": cap_name, "error": "primary_goal is required"},
            )

        if decomposer is None or workspace is None:
            return CapabilityResult(
                capability_name=cap_name,
                status=CapabilityStatus.UNAVAILABLE,
                error="Goal decomposer or workspace unavailable",
                output={
                    "capability": cap_name,
                    "primary_goal_id": primary_goal.id,
                    "active_subgoal_id": None,
                },
            )

        active_leaf = decomposer.decompose_goal(
            workspace=workspace,
            primary_goal=primary_goal,
            avatar_pos=avatar_pos,
            blocked_nodes=blocked_nodes,
            grid_shape=grid_shape,
            candidate_subgoals=candidate_subgoals,
        )
        output = {
            "capability": cap_name,
            "primary_goal_id": primary_goal.id,
            "active_subgoal_id": active_leaf.id,
            "active_subgoal_description": active_leaf.description,
            "is_primary": active_leaf.id == primary_goal.id,
        }
        return CapabilityResult(
            capability_name=cap_name, status=CapabilityStatus.SUCCESS, output=output
        )

    else:
        return CapabilityResult(
            capability_name=cap_name,
            status=CapabilityStatus.UNSUPPORTED,
            error=f"Planning capability '{cap_name}' is not recognized",
            output={"error": f"Planning capability '{cap_name}' is not recognized"},
        )


class PlanningCapabilityExecutor(ICapabilityExecutor):
    """Capability executor for planning.* capabilities registered with CapabilityResolver."""

    def __init__(
        self,
        workspace: HCIRWorkspaceState | None = None,
        services: KernelServices | None = None,
        planner: CounterfactualPlanner | None = None,
        decomposer: HierarchicalGoalDecomposer | None = None,
        default_capability: str = "planning.generate_candidates",
    ) -> None:
        self._workspace = workspace or (services.workspace if services else None)
        self._services = services
        self._planner = planner
        self._decomposer = decomposer
        self._default_capability = default_capability

    @property
    def is_available(self) -> bool:
        return self._planner is not None or self._decomposer is not None

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """Execute planning capability via CapabilityResolver."""
        cap_name = (
            params.get("capability") or params.get("capability_name") or self._default_capability
        )
        call = CapabilityCall(
            capability_name=cap_name,
            arguments=params.get("params") or params,
        )
        res = execute_planning_capability(
            call=call,
            planner=self._planner,
            decomposer=self._decomposer,
            workspace=self._workspace,
        )
        payload: dict[str, Any] = {
            "status": str(res.status),
            "ok": res.status == CapabilityStatus.SUCCESS,
            "receipt_id": res.receipt_id,
            **(res.output if isinstance(res.output, dict) else {}),
        }
        if res.error:
            payload.setdefault("error", res.error)
        return payload

"""
Embodied Causal Reasoning Operator — domain-agnostic causal goal resolution over HCIR.

Resolves embodied goals by performing backward-chaining causal dependency analysis
across declarative ActionNodes and physical entity state:

    Goal State (e.g. holds(apple) or inside(apple, microwave))
        ↓
    Match Action that produces goal condition (e.g. PutObject)
        ↓
    Evaluate Action preconditions against current FrozenGraphView
        ├── If all preconditions met → Execute immediately
        └── If precondition missing (e.g. near(microwave), holds(apple))
                ↓
            Spawn causal sub-goal recursively
                ↓
            Find primitive action satisfying sub-goal (e.g. Navigate, Open, Pickup)

Independence Level: L1 (100% deterministic, 0 LLM tokens).
"""

from __future__ import annotations

import logging
import math
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

from hbllm.hcir.graph import (
    ActionNode,
    BeliefNode,
    GoalNode,
    HCIREdgeType,
    HCIRNodeType,
    PhysicalEntityNode,
)
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    FrozenGraphView,
    ProblemType,
    ProvenanceChain,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
)

logger = logging.getLogger(__name__)

# Type for domain predicate evaluators: (args, graph_view, agent_properties) -> satisfied
PredicateHandler = Callable[[list[str], FrozenGraphView, dict[str, Any]], bool]

# Regex pattern for condition strings: predicate(arg1, arg2, ...)
_COND_PATTERN = re.compile(r"^([a-zA-Z0-9_]+)(?:\((.*)\))?$")


def split_args_respecting_parentheses(s: str) -> list[str]:
    """Split comma-separated arguments while respecting nested parentheses."""
    args: list[str] = []
    current: list[str] = []
    depth = 0
    for char in s:
        if char == "(":
            depth += 1
            current.append(char)
        elif char == ")":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            token = "".join(current).strip()
            if token:
                args.append(token)
            current = []
        else:
            current.append(char)
    token = "".join(current).strip()
    if token:
        args.append(token)
    return args


def parse_condition(cond: str) -> tuple[str, list[str]]:
    """Parse condition string 'predicate(arg1, arg2)' into ('predicate', ['arg1', 'arg2'])."""
    cleaned = cond.strip()
    match = _COND_PATTERN.match(cleaned)
    if not match:
        return cleaned, []
    pred = match.group(1)
    args_str = match.group(2)
    if not args_str:
        return pred, []
    args = split_args_respecting_parentheses(args_str)
    return pred, args


# Module-level predicate extension registry: plugins register domain predicates
# before operator construction; each operator instance snapshots the registry so
# later registrations cannot leak into live instances.
_predicate_registry: dict[str, PredicateHandler] = {}


class EmbodiedCausalOperator:
    """Domain-agnostic causal goal resolution and precondition backward-chaining operator.

    Evaluates active goals against the current physical state in FrozenGraphView
    and selects the causal primitive action that advances toward goal satisfaction.

    Supports custom domain predicates via the open Predicate Extension Registry.
    """

    @classmethod
    def register_predicate(cls, name: str, handler: PredicateHandler) -> None:
        """Register a domain-specific predicate evaluator (e.g. from environment plugins)."""
        _predicate_registry[name] = handler

    @classmethod
    def unregister_predicate(cls, name: str) -> None:
        """Unregister a domain-specific predicate evaluator."""
        _predicate_registry.pop(name, None)

    @classmethod
    def clear_registered_predicates(cls) -> None:
        """Clear all registered custom predicates."""
        _predicate_registry.clear()

    def __init__(
        self,
        default_reach_distance: float = 1.6,
        max_recursion_depth: int = 10,
        custom_predicates: dict[str, PredicateHandler] | None = None,
        enable_counterfactual_simulation: bool = True,
    ) -> None:
        self.default_reach_distance = default_reach_distance
        self.max_recursion_depth = max_recursion_depth
        self.instance_predicates: dict[str, PredicateHandler] = custom_predicates or {}
        self._custom_predicates: dict[str, PredicateHandler] = _predicate_registry
        self.enable_counterfactual_simulation = enable_counterfactual_simulation

    @property
    def operator_id(self) -> str:
        return "embodied_causal"

    @property
    def operator_name(self) -> str:
        return "Embodied Causal Goal Resolution Operator"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(self, problem: ReasoningProblem, context: CognitiveContext) -> float:
        """Score applicability for planning and embodied manipulation problems."""
        view = context.graph_view
        n_actions = view.count_by_type(HCIRNodeType.ACTION)
        n_entities = view.count_by_type(HCIRNodeType.PHYSICAL_ENTITY)

        if problem.problem_type == ProblemType.PLANNING:
            if n_actions > 0 and n_entities > 0:
                return 0.98
            elif n_actions > 0:
                return 0.90
            return 0.40
        elif problem.problem_type == ProblemType.CAUSAL:
            return 0.65
        return 0.05

    def estimated_cost(self, problem: ReasoningProblem, context: CognitiveContext) -> ResourceCost:
        n_actions = context.graph_view.count_by_type(HCIRNodeType.ACTION)
        n_entities = context.graph_view.count_by_type(HCIRNodeType.PHYSICAL_ENTITY)
        return ResourceCost(
            wall_clock_ms=max(1.0, (n_actions + n_entities) * 0.1),
            nodes_read=n_actions + n_entities,
            edges_read=context.graph_view.edge_count,
        )

    def execute(self, problem: ReasoningProblem, context: CognitiveContext) -> CognitiveResult:
        """Execute backward-chaining causal resolution to select the next action."""
        start_time = time.time()
        view = context.graph_view

        # 1. Extract Goal Conditions
        goal_conditions = self._extract_goal_conditions(problem, view)
        if not goal_conditions:
            elapsed_ms = (time.time() - start_time) * 1000
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "No goal conditions found in problem or graph"},
                resource_cost=ResourceCost(wall_clock_ms=elapsed_ms, nodes_read=view.node_count),
            )

        # 2. Check if all goal conditions are already satisfied
        unsatisfied_initial = [
            c for c in goal_conditions if not self.is_condition_satisfied(c, view)
        ]
        if not unsatisfied_initial:
            elapsed_ms = (time.time() - start_time) * 1000
            return CognitiveResult(
                status=ResultStatus.SUCCESS,
                conclusions={
                    "status": "goal_satisfied",
                    "best_action": "no_op",
                    "action_id": "",
                    "action_properties": {},
                    "unsatisfied_conditions": [],
                },
                confidence=1.0,
                evidence_refs=[],
                provenance_chains=[
                    ProvenanceChain(
                        conclusion="All goal conditions are already satisfied in current state",
                        evidence_node_ids=[],
                        operator_id=self.operator_id,
                        reasoning_steps=["Goal state verified against active graph view"],
                        confidence=1.0,
                    )
                ],
                operator_id=self.operator_id,
                resource_cost=ResourceCost(
                    wall_clock_ms=elapsed_ms,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        # 3. Extract Candidate Actions
        candidate_actions = [
            n for n in view.iter_nodes_by_type(HCIRNodeType.ACTION) if isinstance(n, ActionNode)
        ]
        if not candidate_actions:
            elapsed_ms = (time.time() - start_time) * 1000
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "No ActionNodes available in graph view"},
                resource_cost=ResourceCost(wall_clock_ms=elapsed_ms, nodes_read=view.node_count),
            )

        # 4. Resolve Goal via Causal Backward Chaining
        provenance_steps: list[str] = []
        protected_invariants: set[str] = set()
        for c in goal_conditions:
            if self.is_condition_satisfied(c, view):
                protected_invariants.add(c)
        if hasattr(problem, "parameters") and problem.parameters:
            params_dict = (
                dict(problem.parameters)
                if isinstance(problem.parameters, tuple)
                else problem.parameters
            )
            if isinstance(params_dict, dict):
                for inv in params_dict.get("protected_invariants", []):
                    protected_invariants.add(inv)

        selected_action, unsatisfied_conditions = self._resolve_backward(
            goal_conditions=goal_conditions,
            candidate_actions=candidate_actions,
            view=view,
            depth=0,
            visited_conditions=set(),
            provenance_steps=provenance_steps,
            protected_invariants=protected_invariants,
        )

        elapsed_ms = (time.time() - start_time) * 1000

        # Check if already satisfied (from backward chaining)
        if not unsatisfied_conditions:
            return CognitiveResult(
                status=ResultStatus.SUCCESS,
                conclusions={
                    "status": "goal_satisfied",
                    "best_action": "no_op",
                    "action_id": "",
                    "action_properties": {},
                    "unsatisfied_conditions": [],
                },
                confidence=1.0,
                evidence_refs=[],
                provenance_chains=[
                    ProvenanceChain(
                        conclusion="All goal conditions are already satisfied in current state",
                        evidence_node_ids=[],
                        operator_id=self.operator_id,
                        reasoning_steps=["Goal state verified against active graph view"],
                        confidence=1.0,
                    )
                ],
                operator_id=self.operator_id,
                resource_cost=ResourceCost(
                    wall_clock_ms=elapsed_ms,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        if selected_action is None and self.enable_counterfactual_simulation and candidate_actions:
            # Fallback: if candidate_actions exist, evaluate them counterfactually against unsatisfied conditions
            target_desc = unsatisfied_conditions[0] if unsatisfied_conditions else "advance_goal"
            cf_action = self._evaluate_candidates_counterfactually(
                candidate_actions,
                target_desc,
                view,
                provenance_steps,
            )
            if cf_action is not None:
                selected_action = cf_action

        if selected_action is None:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                conclusions={
                    "status": "unresolvable",
                    "best_action": "",
                    "action_id": "",
                    "unsatisfied_conditions": unsatisfied_conditions,
                },
                confidence=0.0,
                evidence_refs=[],
                provenance_chains=[
                    ProvenanceChain(
                        conclusion="Could not resolve causal chain to satisfy preconditions",
                        evidence_node_ids=[],
                        operator_id=self.operator_id,
                        reasoning_steps=provenance_steps,
                        confidence=0.0,
                    )
                ],
                operator_id=self.operator_id,
                resource_cost=ResourceCost(
                    wall_clock_ms=elapsed_ms,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        # Successfully selected next primitive action
        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            conclusions={
                "status": "in_progress",
                "best_action": selected_action.intent,
                "action_id": selected_action.id,
                "action_properties": selected_action.properties,
                "requirements": selected_action.requirements,
                "produces": selected_action.produces,
                "unsatisfied_conditions": unsatisfied_conditions,
                "is_macro": getattr(selected_action, "sub_actions", None) is not None,
                "macro_current_action": getattr(
                    getattr(selected_action, "current_action", None),
                    "intent",
                    selected_action.intent,
                ),
            },
            confidence=0.95,
            evidence_refs=[selected_action.id],
            provenance_chains=[
                ProvenanceChain(
                    conclusion=f"Selected action '{selected_action.intent}' to advance toward goal",
                    evidence_node_ids=[selected_action.id],
                    operator_id=self.operator_id,
                    reasoning_steps=provenance_steps,
                    confidence=0.95,
                )
            ],
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                edges_read=view.edge_count,
            ),
        )

    # ── Invariant Guard & Anti-Sussman Protection ────────────────────

    def violates_invariant(
        self,
        action: ActionNode,
        protected_invariants: set[str],
        view: FrozenGraphView,
    ) -> tuple[bool, str | None]:
        """Check whether candidate action violates any protected invariant (Anti-Sussman guard)."""
        if not protected_invariants:
            return False, None

        props = action.properties if hasattr(action, "properties") else {}
        explicit_negates = set(
            props.get("negates", [])
            + props.get("deletes", [])
            + list(getattr(action, "composite_negates", []))
        )

        for inv in protected_invariants:
            if inv in explicit_negates:
                return True, f"Action explicitly negates protected invariant '{inv}'"

            i_pred, i_args = parse_condition(inv)
            # Mutually exclusive holds: agent holding X cannot hold Y != X without losing X
            if i_pred in ("holds", "holding", "has_object") and i_args:
                inv_obj = i_args[0]
                for prod in action.produces:
                    p_pred, p_args = parse_condition(prod)
                    if p_pred in ("holds", "holding", "has_object") and p_args:
                        prod_obj = p_args[0]
                        if prod_obj != inv_obj:
                            return (
                                True,
                                f"Action drops protected held object '{inv_obj}' to hold '{prod_obj}'",
                            )

            # Explicit drop of held object
            if i_pred in ("holds", "holding") and i_args:
                inv_obj = i_args[0]
                drops = props.get("drops")
                if drops == inv_obj or (isinstance(drops, list) and inv_obj in drops):
                    return True, f"Action drops protected held object '{inv_obj}'"

            # Inverted container states
            if i_pred == "is_opened" and i_args:
                for prod in action.produces:
                    p_pred, p_args = parse_condition(prod)
                    if p_pred == "is_closed" and p_args == i_args:
                        return True, f"Action closes protected open container '{i_args[0]}'"

            if i_pred == "is_closed" and i_args:
                for prod in action.produces:
                    p_pred, p_args = parse_condition(prod)
                    if p_pred == "is_opened" and p_args == i_args:
                        return True, f"Action opens protected closed container '{i_args[0]}'"

        return False, None

    # ── Causal Backward Chaining ─────────────────────────────────────

    def _resolve_backward(
        self,
        goal_conditions: list[str],
        candidate_actions: list[ActionNode],
        view: FrozenGraphView,
        depth: int,
        visited_conditions: set[str],
        provenance_steps: list[str],
        protected_invariants: set[str] | None = None,
    ) -> tuple[ActionNode | None, list[str]]:
        """Recursively resolve preconditions until an immediately executable action is found."""
        if protected_invariants is None:
            protected_invariants = set()

        if depth > self.max_recursion_depth:
            provenance_steps.append(
                f"Depth limit ({self.max_recursion_depth}) exceeded in causal recursion"
            )
            return None, goal_conditions

        # 1. Identify which goal conditions are currently unsatisfied
        unsatisfied: list[str] = []
        for cond in goal_conditions:
            if not self.is_condition_satisfied(cond, view):
                unsatisfied.append(cond)
            else:
                protected_invariants.add(cond)
                provenance_steps.append(
                    f"Condition '{cond}' is SATISFIED in current state (Locked as Invariant)"
                )

        if not unsatisfied:
            return None, []

        # 2. Pick the primary unsatisfied condition to resolve
        target_cond = unsatisfied[0]
        if target_cond in visited_conditions:
            provenance_steps.append(f"Circular dependency detected for condition '{target_cond}'")
            return None, unsatisfied
        visited_conditions.add(target_cond)

        provenance_steps.append(f"[Depth {depth}] Resolving unsatisfied condition: '{target_cond}'")

        # 3. Find candidate action(s) that produce target_cond
        t_pred, t_args = parse_condition(target_cond)
        producing_actions = []
        for act in candidate_actions:
            matched = False
            for p in act.produces:
                p_clean = p.strip()
                if p_clean == target_cond:
                    matched = True
                    break
                p_pred, p_args = parse_condition(p_clean)
                if p_pred and p_pred == t_pred and p_args and t_args:
                    if p_pred == "has":
                        if p_args[0] == t_args[0]:
                            matched = True
                            break
                    elif len(p_args) == len(t_args) and all(
                        p_a == t_a for p_a, t_a in zip(p_args, t_args)
                    ):
                        matched = True
                        break
            if matched:
                producing_actions.append(act)

        if not producing_actions:
            # Special case: check if target_cond is 'not_contained_in_closed(X)'
            # which requires opening the closed parent container
            pred, args = parse_condition(target_cond)
            if pred == "not_contained_in_closed" and args:
                target_obj_id = args[0]
                target_node = view.get_node(target_obj_id)
                if target_node and hasattr(target_node, "properties"):
                    parents = target_node.properties.get("parent_receptacles", [])
                    for parent_id in parents:
                        p_node = view.get_node(parent_id)
                        if p_node and hasattr(p_node, "properties"):
                            if p_node.properties.get("is_openable") and not p_node.properties.get(
                                "is_opened"
                            ):
                                open_cond = f"is_opened({parent_id})"
                                provenance_steps.append(
                                    f"Target '{target_obj_id}' is enclosed in closed '{parent_id}' -> Sub-goal: '{open_cond}'"
                                )
                                return self._resolve_backward(
                                    goal_conditions=[open_cond],
                                    candidate_actions=candidate_actions,
                                    view=view,
                                    depth=depth + 1,
                                    visited_conditions=visited_conditions,
                                    provenance_steps=provenance_steps,
                                    protected_invariants=protected_invariants,
                                )

            provenance_steps.append(f"No candidate action produces condition '{target_cond}'")
            return None, unsatisfied

        # Filter producing actions through Invariant Lock (Anti-Sussman guard)
        valid_producing_actions = []
        for act in producing_actions:
            violates, reason = self.violates_invariant(act, protected_invariants, view)
            if violates:
                provenance_steps.append(
                    f"[Depth {depth}] [Invariant Lock] Pruned action '{act.intent}': {reason}"
                )
                continue
            valid_producing_actions.append(act)

        eval_actions = valid_producing_actions if valid_producing_actions else producing_actions

        # 4. Evaluate producing action requirements
        immediately_executable: list[ActionNode] = []
        unexecutable: list[tuple[ActionNode, list[str]]] = []

        for act in eval_actions:
            provenance_steps.append(
                f"[Depth {depth}] Evaluating candidate action '{act.intent}' (requires {act.requirements})"
            )
            act_unsatisfied_reqs = [
                req for req in act.requirements if not self.is_condition_satisfied(req, view)
            ]
            # Prioritize container unblocking preconditions before direct approach
            act_unsatisfied_reqs.sort(
                key=lambda r: 0 if r.startswith("not_contained_in_closed") else 1
            )

            if not act_unsatisfied_reqs:
                immediately_executable.append(act)
            else:
                unexecutable.append((act, act_unsatisfied_reqs))

        # If we have immediately executable actions:
        if immediately_executable:
            if len(immediately_executable) == 1 and not self._has_simulation_cues(
                immediately_executable[0], view
            ):
                act = immediately_executable[0]
                provenance_steps.append(
                    f"[Depth {depth}] All requirements satisfied for '{act.intent}' -> SELECTING ACTION"
                )
                return act, unsatisfied

            if self.enable_counterfactual_simulation:
                best_act = self._evaluate_candidates_counterfactually(
                    immediately_executable,
                    target_cond,
                    view,
                    provenance_steps,
                )
                if best_act is not None:
                    return best_act, unsatisfied

            act = immediately_executable[0]
            provenance_steps.append(
                f"[Depth {depth}] All requirements satisfied for '{act.intent}' -> SELECTING ACTION"
            )
            return act, unsatisfied

        # Action has unsatisfied requirements -> Recurse on requirements
        for act, act_unsatisfied_reqs in unexecutable:
            provenance_steps.append(
                f"[Depth {depth}] Action '{act.intent}' has unsatisfied requirements: {act_unsatisfied_reqs}"
            )
            sub_action, _ = self._resolve_backward(
                goal_conditions=act_unsatisfied_reqs,
                candidate_actions=candidate_actions,
                view=view,
                depth=depth + 1,
                visited_conditions=visited_conditions,
                provenance_steps=provenance_steps,
                protected_invariants=protected_invariants,
            )
            if sub_action is not None:
                return sub_action, unsatisfied

        return None, unsatisfied

    def _has_simulation_cues(self, action: ActionNode, view: FrozenGraphView) -> bool:
        """Detect whether action evaluation should leverage predictive simulation / MCTS."""
        if "predicted_state" in action.properties:
            return True

        entities = view.nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY)
        has_movable = any(
            isinstance(e, PhysicalEntityNode)
            and not e.properties.get("is_avatar", False)
            and (
                e.properties.get("movable", False)
                or "PUSHABLE" in e.properties.get("affordances", [])
            )
            for e in entities
        )
        has_obstacles = any(
            isinstance(e, PhysicalEntityNode)
            and not e.properties.get("is_avatar", False)
            and not e.properties.get("passable", True)
            for e in entities
        )
        if has_movable and has_obstacles:
            return True

        if any(
            isinstance(n, BeliefNode) and n.properties.get("is_latent", False)
            for n in view.nodes_by_type(HCIRNodeType.BELIEF)
        ):
            return True

        return False

    def _evaluate_candidates_counterfactually(
        self,
        candidates: list[ActionNode],
        target_cond: str,
        view: FrozenGraphView,
        provenance_steps: list[str],
    ) -> ActionNode | None:
        """Simulate candidate actions via CounterfactualPlanner and select the branch with highest utility."""
        if not candidates:
            return None

        try:
            from hbllm.hcir.counterfactual_planner import CounterfactualPlanner
            from hbllm.hcir.kernel.services import KernelServices

            ws = view.to_workspace()
            services = KernelServices.create_default(ws)
            planner = CounterfactualPlanner(ws, services)
            goal_node = GoalNode(
                id=f"g_causal_{uuid.uuid4().hex[:6]}",
                description=f"Resolve condition '{target_cond}'",
            )
            result = planner.evaluate_and_select_sync(
                goal=goal_node,
                candidate_actions=candidates,
                horizon=2,
            )
            matched = next((c for c in candidates if c.id == result.candidate_id), result.action)
            provenance_steps.append(
                f"Counterfactual simulation selected '{matched.intent}' "
                f"(utility={result.utility_score:.3f}, branch='{result.branch_name}')"
            )
            return matched
        except Exception as exc:
            logger.debug("Counterfactual simulation fallback: %s", exc)
            return None

    # ── Condition Evaluation Against HCIR Graph ───────────────────────

    def is_condition_satisfied(self, cond: str, view: FrozenGraphView) -> bool:
        """Evaluate whether a semantic predicate is satisfied in the current FrozenGraphView."""
        pred, args = parse_condition(cond)
        agent = view.get_node("agent")
        agent_props: dict[str, Any] = (
            agent.properties if agent and hasattr(agent, "properties") else {}
        )

        reach = float(agent_props.get("reach_distance", self.default_reach_distance))

        # ── Composite Logic Operators ────────────────────────────────
        if pred in ("AND", "and"):
            return all(self.is_condition_satisfied(arg, view) for arg in args)

        elif pred in ("OR", "or"):
            return any(self.is_condition_satisfied(arg, view) for arg in args)

        elif pred in ("NOT", "not"):
            return not self.is_condition_satisfied(args[0], view) if args else True

        # ── Relational Containment & Adjacency ────────────────────────
        elif pred == "adjacent_to":
            if len(args) < 2:
                return False
            node_a = view.get_node(args[0])
            node_b = view.get_node(args[1])
            if (
                node_a
                and node_b
                and hasattr(node_a, "properties")
                and hasattr(node_b, "properties")
            ):
                pos_a = node_a.properties.get("position")
                pos_b = node_b.properties.get("position")
                if (
                    isinstance(pos_a, (tuple, list))
                    and isinstance(pos_b, (tuple, list))
                    and len(pos_a) >= 2
                    and len(pos_b) >= 2
                ):
                    dr = abs(pos_a[0] - pos_b[0])
                    dc = abs(pos_a[1] - pos_b[1])
                    return max(dr, dc) <= 1
                dist = float(node_b.properties.get("distance", float("inf")))
                return dist <= reach
            return False

        elif pred == "contained_in":
            if len(args) < 2:
                return False
            obj_id, rec_id = args[0], args[1]
            obj = view.get_node(obj_id)
            if not obj or not hasattr(obj, "properties"):
                return False
            parent_recs = obj.properties.get("parent_receptacles", [])
            if rec_id in parent_recs:
                return True
            for edge in view.edges_from(obj_id):
                if (
                    edge
                    and rec_id in edge.targets
                    and edge.edge_type in (HCIREdgeType.PART_OF, HCIREdgeType.DEPENDS_ON)
                ):
                    return True
            return False

        # ── POMDP Latent Belief State ─────────────────────────────────
        elif pred in ("latent_belief", "latent_state"):
            if not args:
                return False
            subj = args[0]
            expected_val = args[1] if len(args) > 1 else None
            for node in view.nodes_by_type(HCIRNodeType.BELIEF):
                if isinstance(node, BeliefNode) and node.properties.get("is_latent", False):
                    if node.properties.get("subject") == subj:
                        if expected_val is None:
                            return True
                        return str(node.properties.get("value")) == str(expected_val)
            return False

        elif pred == "holds":
            if not args:
                return False
            target_id = args[0]
            # Check agent held property
            if agent_props.get("held_object_id") == target_id:
                return True
            # Check graph edge from agent to target
            for edge in view.edges_from("agent"):
                if (
                    edge
                    and target_id in edge.targets
                    and edge.edge_type
                    in (
                        HCIREdgeType.DEPENDS_ON,
                        HCIREdgeType.REQUIRES,
                    )
                ):
                    return True
            return False

        elif pred == "near":
            if not args:
                return False
            target_id = args[0]
            obj = view.get_node(target_id)
            if not obj:
                candidates = [
                    n
                    for n in view.iter_nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY)
                    if isinstance(n, PhysicalEntityNode)
                    and (
                        n.entity_name == target_id
                        or n.entity_type == target_id
                        or target_id in n.id
                    )
                ]
                if candidates:
                    return any(
                        float(c.properties.get("distance", float("inf"))) <= reach
                        for c in candidates
                        if hasattr(c, "properties")
                    )
                return False
            if not hasattr(obj, "properties"):
                return False
            if "distance" in obj.properties:
                dist = float(obj.properties["distance"])
            elif "position" in obj.properties and "position" in agent_props:
                p_agent = agent_props["position"]
                p_obj = obj.properties["position"]
                if (
                    isinstance(p_agent, (tuple, list))
                    and isinstance(p_obj, (tuple, list))
                    and len(p_agent) >= 2
                    and len(p_obj) >= 2
                ):
                    dist = math.hypot(p_agent[0] - p_obj[0], p_agent[1] - p_obj[1])
                else:
                    dist = float("inf")
            else:
                dist = float("inf")
            return dist <= reach

        elif pred == "is_opened":
            if not args:
                return False
            target_id = args[0]
            obj = view.get_node(target_id)
            if not obj or not hasattr(obj, "properties"):
                return False
            return bool(obj.properties.get("is_opened", False))

        elif pred == "is_toggled":
            if not args:
                return False
            target_id = args[0]
            obj = view.get_node(target_id)
            if not obj or not hasattr(obj, "properties"):
                return False
            return bool(obj.properties.get("is_toggled", False))

        elif pred == "inside":
            if len(args) < 2:
                return False
            obj_id, rec_id = args[0], args[1]
            obj = view.get_node(obj_id)
            if not obj or not hasattr(obj, "properties"):
                return False
            parent_recs = obj.properties.get("parent_receptacles", [])
            if rec_id in parent_recs:
                return True
            # Check containment edges
            for edge in view.edges_from(obj_id):
                if (
                    edge
                    and rec_id in edge.targets
                    and edge.edge_type in (HCIREdgeType.PART_OF, HCIREdgeType.DEPENDS_ON)
                ):
                    return True
            return False

        elif pred == "not_contained_in_closed":
            if not args:
                return True
            target_id = args[0]
            obj = view.get_node(target_id)
            if not obj or not hasattr(obj, "properties"):
                return True
            parent_recs = obj.properties.get("parent_receptacles", [])
            for pid in parent_recs:
                p_node = view.get_node(pid)
                if p_node and hasattr(p_node, "properties"):
                    is_openable = p_node.properties.get("is_openable", False)
                    is_opened = p_node.properties.get("is_opened", False)
                    if is_openable and not is_opened:
                        return False
            return True

        elif pred == "has":
            if not args:
                return False
            item_name = args[0]
            req_count = int(args[1]) if len(args) > 1 else 1

            # 0. Check empty hands / empty inventory condition
            if item_name in ("none", "empty"):
                held_id = agent_props.get("held_object_id")
                carrying = agent_props.get("carrying")
                is_held_empty = held_id in (None, "", "none", "empty")
                is_carrying_empty = (
                    carrying is None
                    or carrying == {}
                    or (
                        isinstance(carrying, dict)
                        and carrying.get("type") in (None, "", "none", "empty")
                    )
                )
                return is_held_empty and is_carrying_empty

            # 1. Check agent inventory dictionary
            inv = agent_props.get("inventory", {})
            if isinstance(inv, dict):
                if inv.get(item_name, 0) >= req_count:
                    return True
                # Case-insensitive or normalized check
                for k, v in inv.items():
                    if k.lower() == item_name.lower() and v >= req_count:
                        return True

            # 2. Check agent achievements/items
            achs = agent_props.get("achievements", [])
            if isinstance(achs, (list, tuple, set)):
                if item_name in achs:
                    return True
                for a in achs:
                    if str(a).lower() == item_name.lower():
                        return True
            elif isinstance(achs, dict):
                if item_name in achs:
                    return True
                for k in achs.keys():
                    if str(k).lower() == item_name.lower():
                        return True
            elif isinstance(achs, str):
                if achs.lower() == item_name.lower():
                    return True

            # 3. Check agent carrying / held item
            held_id = agent_props.get("held_object_id")
            if isinstance(held_id, str) and held_id:
                if held_id == item_name or item_name in held_id:
                    return True
                held_node = view.get_node(held_id)
                if isinstance(held_node, PhysicalEntityNode) and (
                    held_node.entity_name == item_name or held_node.entity_type == item_name
                ):
                    return True

            carrying = agent_props.get("carrying")
            if isinstance(carrying, dict) and (
                carrying.get("type") == item_name or carrying.get("color") == item_name
            ):
                return True
            return False

        elif pred == "standing_on":
            if not args:
                return False
            target_id = args[0]
            agent_pos = agent_props.get("coords") or (
                agent_props.get("x", 0),
                agent_props.get("y", 0),
            )
            target = view.get_node(target_id)
            if not target:
                # Search by entity_name or entity_type
                for n in view.iter_nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY):
                    if isinstance(n, PhysicalEntityNode) and (
                        n.entity_name == target_id or n.entity_type == target_id
                    ):
                        target = n
                        break
            if not target or not hasattr(target, "properties"):
                return False
            t_pos = target.properties.get("coords") or (
                target.properties.get("x", 0),
                target.properties.get("y", 0),
            )
            return agent_pos == t_pos

        elif pred == "adjacent":
            if not args:
                return False
            target_id = args[0]
            agent_pos = agent_props.get("coords") or (
                agent_props.get("x", 0),
                agent_props.get("y", 0),
            )
            target = view.get_node(target_id)
            if not target:
                for n in view.iter_nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY):
                    if isinstance(n, PhysicalEntityNode) and (
                        n.entity_name == target_id or n.entity_type == target_id
                    ):
                        target = n
                        break
            if not target or not hasattr(target, "properties"):
                return False
            t_pos = target.properties.get("coords") or (
                target.properties.get("x", 0),
                target.properties.get("y", 0),
            )
            dist = abs(agent_pos[0] - t_pos[0]) + abs(agent_pos[1] - t_pos[1])
            return dist <= 1

        elif pred == "is_unlocked":
            if not args:
                return False
            target_id = args[0]
            target = view.get_node(target_id)
            if not target or not hasattr(target, "properties"):
                return False
            return (
                not bool(target.properties.get("is_locked", False))
                and target.properties.get("state") != "locked"
            )

        # Check custom registered predicates (domain extensions from plugins)
        handler = self.instance_predicates.get(pred) or self._custom_predicates.get(pred)
        if handler is not None:
            try:
                return handler(args, view, agent_props)
            except Exception as e:
                logger.warning("Custom predicate '%s' evaluation error: %s", pred, e)
                return False

        # Fallback: check custom properties if condition is 'prop_name(node_id)'
        if len(args) == 1:
            target_id = args[0]
            node = view.get_node(target_id)
            if node and hasattr(node, "properties"):
                val = node.properties.get(pred)
                if isinstance(val, bool):
                    return val
                return val is not None

        return False

    # ── Goal Extraction Helper ───────────────────────────────────────

    def _extract_goal_conditions(
        self, problem: ReasoningProblem, view: FrozenGraphView
    ) -> list[str]:
        """Extract target goal condition strings from problem definition or GoalNodes."""
        conditions: list[str] = []

        # 1. From problem parameters
        params = problem.param_dict
        if "target_conditions" in params:
            conds = params["target_conditions"]
            if isinstance(conds, (list, tuple)):
                conditions.extend(str(c) for c in conds)
            elif isinstance(conds, str):
                conditions.append(conds)

        if conditions:
            return conditions

        # 2. From GoalNodes referenced in problem.goal_node_ids
        for gid in problem.goal_node_ids:
            node = view.get_node(gid)
            if isinstance(node, GoalNode):
                conds = self._parse_goal_node_conditions(node)
                conditions.extend(conds)

        if conditions:
            return conditions

        # 3. Fallback: Search any GoalNode in the view
        for node in view.iter_nodes_by_type(HCIRNodeType.GOAL):
            if isinstance(node, GoalNode) and not node.resolved:
                conds = self._parse_goal_node_conditions(node)
                conditions.extend(conds)
                if conditions:
                    break

        if conditions:
            return conditions

        # 4. Fallback: Problem description directly
        if problem.description:
            desc = problem.description.strip()
            if "(" in desc and desc.endswith(")"):
                conditions.append(desc)
            elif desc and " " not in desc:
                conditions.append(desc)

        return conditions

    @staticmethod
    def _parse_goal_node_conditions(goal: GoalNode) -> list[str]:
        """Extract condition strings from GoalNode properties/criteria."""
        conditions: list[str] = []
        props = goal.properties if hasattr(goal, "properties") else {}

        # Check explicit target_conditions list
        if "target_conditions" in props:
            tc = props["target_conditions"]
            if isinstance(tc, (list, tuple)):
                return [str(c) for c in tc]
            elif isinstance(tc, str):
                return [tc]

        # Check criteria dictionary
        criteria = props.get("criteria", {})
        if isinstance(criteria, dict):
            for key, val in criteria.items():
                if key == "holds" and val:
                    conditions.append(f"holds({val})")
                elif key == "is_opened" and val:
                    conditions.append(f"is_opened({val})")
                elif key == "is_toggled" and val:
                    conditions.append(f"is_toggled({val})")
                elif key == "inside" and isinstance(val, (tuple, list)) and len(val) >= 2:
                    conditions.append(f"inside({val[0]}, {val[1]})")

        # Check target_object_id / target_receptacle_id attributes
        target_obj = props.get("target_object_id")
        target_rec = props.get("target_receptacle_id")

        if target_rec and target_obj:
            conditions.append(f"inside({target_obj}, {target_rec})")
        elif target_rec and not target_obj:
            # Check if receptacle is openable or toggleable
            action_type = props.get("goal_type", "")
            if "toggle" in action_type:
                conditions.append(f"is_toggled({target_rec})")
            else:
                conditions.append(f"is_opened({target_rec})")
        elif target_obj and not target_rec:
            conditions.append(f"holds({target_obj})")

        # Check description if matches a predicate pattern or single-token condition
        if goal.description:
            desc = goal.description.strip()
            if "(" in desc and desc.endswith(")"):
                conditions.append(desc)
            elif desc and " " not in desc:
                conditions.append(desc)

        # Check tags
        for tag in getattr(goal, "tags", []):
            if "(" in tag and tag.endswith(")"):
                conditions.append(tag.strip())
            elif tag and " " not in tag:
                conditions.append(tag.strip())

        return conditions

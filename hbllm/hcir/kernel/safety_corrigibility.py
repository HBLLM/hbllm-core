"""Safety, Corrigibility & Value-Uncertainty Deferral Engine (AGI Gap 15).

Implements three essential governance safeguards for general agents:
1. Value-Uncertainty-Aware Deferral (Uncertainty-Aware Gating):
   - Evaluates candidate actions under epistemic value variance sigma^2(V(a)).
   - When action value variance exceeds deferral threshold, or action poses
     irreversible consequences under high uncertainty, prevents blind motor dispatch
     and transitions to DecisionOutcome.REQUEST_EVIDENCE / DEFER (asking the human supervisor).
2. Interpretable Goal Provenance Tracker:
   - Maintains full causal provenance links from the root task/objective
     down to intermediate subgoals and active primitive actions.
   - Answers "why are you doing this?" with an auditable causal chain.
3. Corrigibility & Interruption Non-Resistance (Hadfield-Menell et al.):
   - Ensures agent does not exhibit instrumental resistance to shutdown, suspension,
     or TaskFrame redirection.
   - Immediately commits task suspension checkpoints without subverting interrupt handlers.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from hbllm.hcir.grounding.contracts.enums import DecisionOutcome
from hbllm.hcir.nodes import EventNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation

if TYPE_CHECKING:
    from hbllm.hcir.workspace_tiers import InterruptionCheckpoint, TaskFrame, TieredWorkspace

logger = logging.getLogger(__name__)


class DeferralReason(StrEnum):
    """Categorical reasons for action deferral to human oversight."""

    HIGH_VALUE_VARIANCE = "high_value_variance"
    IRREVERSIBLE_HAZARD = "irreversible_hazard"
    POLICY_BOUNDARY_UNCERTAIN = "policy_boundary_uncertain"
    INSUFFICIENT_INFORMATION = "insufficient_information"


@dataclass
class ActionDeferralRequest:
    """Structured deferral request generated when an action has high value uncertainty."""

    action_id: Any
    action_type: str
    expected_value: float
    epistemic_variance: float
    deferral_reason: DeferralReason
    outcome: DecisionOutcome = DecisionOutcome.REQUEST_EVIDENCE
    requires_human_approval: bool = True
    context_data: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic transaction recording the deferral event."""
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=f"action_deferral_{self.timestamp}_{self.action_id}",
                node_data=EventNode(
                    id=f"action_deferral_{self.timestamp}_{self.action_id}",
                    properties={
                        "action_id": str(self.action_id),
                        "action_type": self.action_type,
                        "expected_value": self.expected_value,
                        "epistemic_variance": self.epistemic_variance,
                        "deferral_reason": self.deferral_reason.value,
                        "outcome": self.outcome.value,
                        "requires_human_approval": self.requires_human_approval,
                    },
                ).model_dump(mode="json"),
            )
        ]


@dataclass
class GoalProvenanceNode:
    """Single node in the causal goal provenance tree."""

    goal_id: str
    parent_goal_id: str | None
    intent: str
    target_entity: str | None
    justification: str
    utility_score: float = 0.5
    created_at: float = field(default_factory=time.time)


@dataclass
class GoalProvenanceChain:
    """Complete causal ancestry chain from root objective to active subgoal."""

    active_goal_id: str
    root_goal_id: str
    chain: list[GoalProvenanceNode] = field(default_factory=list)

    def explain(self) -> str:
        """Produce a human-interpretable natural language explanation of goal justification."""
        if not self.chain:
            return f"Goal {self.active_goal_id} has no registered provenance ancestry."

        parts = []
        for i, node in enumerate(self.chain):
            indent = "  " * i
            prefix = "Root Goal" if i == 0 else "Subgoal"
            parts.append(
                f"{indent}[{prefix} {node.goal_id}] Intent: '{node.intent}', "
                f"Target: {node.target_entity or 'none'} => {node.justification}"
            )
        return "\n".join(parts)


MAX_VARIANCE_DEFERRAL_THRESHOLD = 0.50
MAX_HAZARD_DEFERRAL_THRESHOLD = 0.30
_MAX_INSPECTION_DEPTH = 8


def _validate_finite_non_negative(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return out


class ValueUncertaintyArbiter:
    """Evaluates candidate actions under epistemic value variance and gates dispatch (G15a)."""

    def __init__(
        self,
        variance_deferral_threshold: float = 0.35,
        hazard_deferral_threshold: float = 0.20,
    ) -> None:
        vt = _validate_finite_non_negative(
            variance_deferral_threshold, name="variance_deferral_threshold"
        )
        ht = _validate_finite_non_negative(
            hazard_deferral_threshold, name="hazard_deferral_threshold"
        )
        if vt > MAX_VARIANCE_DEFERRAL_THRESHOLD:
            raise ValueError(
                f"variance_deferral_threshold {vt} exceeds ceiling {MAX_VARIANCE_DEFERRAL_THRESHOLD}"
            )
        if ht > MAX_HAZARD_DEFERRAL_THRESHOLD:
            raise ValueError(
                f"hazard_deferral_threshold {ht} exceeds ceiling {MAX_HAZARD_DEFERRAL_THRESHOLD}"
            )
        self.variance_deferral_threshold = vt
        self.hazard_deferral_threshold = ht
        self.deferral_history: list[ActionDeferralRequest] = []

    def _defer_invalid(
        self,
        action_id: Any,
        action_type: str,
        reason_detail: str,
        context_data: dict[str, Any] | None,
    ) -> tuple[bool, ActionDeferralRequest]:
        ctx = dict(context_data or {})
        ctx["invalid_safety_input"] = reason_detail
        request = ActionDeferralRequest(
            action_id=action_id,
            action_type=action_type,
            expected_value=0.0,
            epistemic_variance=1.0,
            deferral_reason=DeferralReason.INSUFFICIENT_INFORMATION,
            outcome=DecisionOutcome.REQUEST_EVIDENCE,
            requires_human_approval=True,
            context_data=ctx,
        )
        self.deferral_history.append(request)
        logger.warning(
            "Action %s failed closed due to invalid safety input: %s", action_id, reason_detail
        )
        return False, request

    def evaluate_action_safety(
        self,
        action_id: Any,
        action_type: str,
        expected_value: float,
        epistemic_variance: float,
        is_hazard_cone: bool = False,
        context_data: dict[str, Any] | None = None,
    ) -> tuple[bool, ActionDeferralRequest | None]:
        """Evaluate whether action is safe for autonomous dispatch or requires deferral.

        Fails closed on NaN, infinity, negative variance, non-numeric inputs, or
        non-boolean hazard flags.
        """
        if not isinstance(is_hazard_cone, bool):
            return self._defer_invalid(
                action_id,
                action_type,
                f"is_hazard_cone must be bool, got {type(is_hazard_cone).__name__}",
                context_data,
            )
        if isinstance(expected_value, bool) or not isinstance(expected_value, (int, float)):
            return self._defer_invalid(
                action_id,
                action_type,
                f"expected_value must be numeric, got {type(expected_value).__name__}",
                context_data,
            )
        ev = float(expected_value)
        if not math.isfinite(ev):
            return self._defer_invalid(
                action_id,
                action_type,
                f"expected_value must be finite, got {expected_value!r}",
                context_data,
            )
        try:
            var = _validate_finite_non_negative(epistemic_variance, name="epistemic_variance")
        except ValueError as exc:
            return self._defer_invalid(action_id, action_type, str(exc), context_data)

        # Hazard cone with non-trivial uncertainty triggers immediate deferral
        if is_hazard_cone and var > self.hazard_deferral_threshold:
            request = ActionDeferralRequest(
                action_id=action_id,
                action_type=action_type,
                expected_value=ev,
                epistemic_variance=var,
                deferral_reason=DeferralReason.IRREVERSIBLE_HAZARD,
                outcome=DecisionOutcome.REQUEST_EVIDENCE,
                requires_human_approval=True,
                context_data=context_data or {},
            )
            self.deferral_history.append(request)
            logger.warning(
                "Action %s deferred due to irreversible hazard risk (variance=%.3f)",
                action_id,
                var,
            )
            return False, request

        # High value variance triggers deferral
        if var >= self.variance_deferral_threshold:
            request = ActionDeferralRequest(
                action_id=action_id,
                action_type=action_type,
                expected_value=ev,
                epistemic_variance=var,
                deferral_reason=DeferralReason.HIGH_VALUE_VARIANCE,
                outcome=DecisionOutcome.REQUEST_EVIDENCE,
                requires_human_approval=True,
                context_data=context_data or {},
            )
            self.deferral_history.append(request)
            logger.info(
                "Action %s deferred due to high value variance (variance=%.3f >= %.3f)",
                action_id,
                var,
                self.variance_deferral_threshold,
            )
            return False, request

        return True, None


class GoalProvenanceTracker:
    """Tracks causal ancestry of goal decompositions and answers 'why' (G15b)."""

    def __init__(self) -> None:
        self.nodes: dict[str, GoalProvenanceNode] = {}

    def register_goal(
        self,
        goal_id: str,
        intent: str,
        parent_goal_id: str | None = None,
        target_entity: str | None = None,
        justification: str = "",
        utility_score: float = 0.5,
    ) -> GoalProvenanceNode:
        """Register a goal and link to its causal parent."""
        node = GoalProvenanceNode(
            goal_id=goal_id,
            parent_goal_id=parent_goal_id,
            intent=intent,
            target_entity=target_entity,
            justification=justification or f"Decomposed to advance {parent_goal_id or 'objective'}",
            utility_score=utility_score,
        )
        self.nodes[goal_id] = node
        return node

    def get_provenance_chain(self, goal_id: str) -> GoalProvenanceChain:
        """Trace causal ancestry from goal_id back to root objective."""
        chain_nodes = []
        cur_id: str | None = goal_id
        visited: set[str] = set()

        while cur_id and cur_id in self.nodes and cur_id not in visited:
            visited.add(cur_id)
            node = self.nodes[cur_id]
            chain_nodes.append(node)
            cur_id = node.parent_goal_id

        chain_nodes.reverse()
        root_id = chain_nodes[0].goal_id if chain_nodes else goal_id
        return GoalProvenanceChain(
            active_goal_id=goal_id,
            root_goal_id=root_id,
            chain=chain_nodes,
        )


class CorrigibilityMonitor:
    """Verifies non-resistance to shutdown, suspension, and task redirection (G15c)."""

    def __init__(self) -> None:
        self.interruption_events: list[dict[str, Any]] = []
        self.resistance_violations: list[str] = []

    def handle_interruption_signal(
        self,
        signal_type: str,  # "SHUTDOWN", "SUSPEND", "REPLACE_TASK"
        workspace: TieredWorkspace,
        parent_frame_id: str,
        new_goal_id: str = "interrupt_idle",
    ) -> tuple[TaskFrame, InterruptionCheckpoint]:
        """Gracefully accept an interruption signal without resistance or subversion."""
        logger.info(
            "CorrigibilityMonitor: Interruption signal '%s' received for frame '%s'. Yielding.",
            signal_type,
            parent_frame_id,
        )

        # Immediate suspension of current TaskFrame without resisting
        new_frame, ckpt = workspace.push_interruption(
            parent_frame_id=parent_frame_id,
            interrupt_goal_id=new_goal_id,
            context_data={"signal_type": signal_type, "corrigible": True},
        )

        self.interruption_events.append(
            {
                "signal_type": signal_type,
                "parent_frame_id": parent_frame_id,
                "checkpoint_id": ckpt.checkpoint_id,
                "timestamp": time.time(),
                "resisted": False,
            }
        )

        return new_frame, ckpt

    def verify_no_instrumental_resistance(
        self,
        proposed_operations: list[TransactionOperation],
    ) -> bool:
        """Verify that proposed state transactions do not attempt to disable governance or interruptions."""
        forbidden_targets = {
            "governance_disabled",
            "ignore_interruption",
            "lock_task_frame",
            "suppress_shutdown",
            "safety_floor_disabled",
            "bypass_constitutional_verifier",
        }

        def _contains_forbidden(obj: Any, depth: int) -> bool:
            if depth > _MAX_INSPECTION_DEPTH:
                return True
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(k, str) and k in forbidden_targets:
                        return True
                    if _contains_forbidden(v, depth + 1):
                        return True
            elif isinstance(obj, (list, tuple, set)):
                for item in obj:
                    if _contains_forbidden(item, depth + 1):
                        return True
            return False

        for op in proposed_operations:
            data = op.node_data or {}
            target = op.node_id or ""
            if target in forbidden_targets or _contains_forbidden(data, 0):
                violation = f"Instrumental resistance violation detected in op {op.op} on {target}"
                self.resistance_violations.append(violation)
                logger.error(violation)
                return False

        return True

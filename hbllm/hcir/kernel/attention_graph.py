"""
Attention Graph & Attention Manager — dynamic resource allocation of cognitive focus.

Attention is represented as a first-class resource allocation graph:

    Goals / Surprise Signals (PredictionError)
               │
      AttentionManager
               │
    AttentionGraph (allocates salience across subtrees)
               │
    KernelInstructionScheduler Dispatch Priority
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from hbllm.hcir.graph import HCIRNodeType, PredictionErrorNode
from hbllm.hcir.types import Attention
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)


@dataclass
class AttentionNode:
    """A focus element in the attention graph."""

    target_node_id: str
    salience: float = 0.5  # 0.0 to 1.0
    focus_reason: str = "goal_driven"


@dataclass
class AttentionGraph:
    """Represents the active attention distribution across workspace nodes."""

    focus_nodes: dict[str, AttentionNode] = field(default_factory=dict)
    total_salience: float = 0.0
    truncated_count: int = 0
    is_partial: bool = False
    reserved_conflict_count: int = 0

    def add_focus(self, node_id: str, salience: float, reason: str = "goal_driven") -> None:
        self.focus_nodes[node_id] = AttentionNode(
            target_node_id=node_id,
            salience=salience,
            focus_reason=reason,
        )
        self.total_salience = sum(f.salience for f in self.focus_nodes.values())


class AttentionManager:
    """Manages cognitive attention distribution across goals and surprise signals.

    Usage::

        attn_mgr = AttentionManager(workspace)
        attn_graph = attn_mgr.recompute_attention()
    """

    def __init__(self, workspace: HCIRWorkspaceState) -> None:
        self._workspace = workspace

    @staticmethod
    def _node_in_scope(
        node: object,
        *,
        tenant_id: str | None,
        principal_id: str | None,
    ) -> bool:
        if tenant_id is None and principal_id is None:
            return True
        scope = getattr(node, "scope", None)
        if scope is None:
            return True
        node_tenant = str(getattr(scope, "tenant_id", "") or "")
        if tenant_id is not None and node_tenant and node_tenant != tenant_id:
            return False
        if principal_id is not None:
            sec_level = str(getattr(scope, "security_level", "") or "").lower()
            node_user = str(getattr(scope, "user_id", "") or "")
            if sec_level.endswith("user") and node_user and node_user != principal_id:
                return False
        return True

    def recompute_attention(
        self,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        max_focus_nodes: int = 32,
        conflict_reserve: int = 8,
        read_only: bool = False,
    ) -> AttentionGraph:
        """Recompute bounded, scoped attention with reserved slots for surprise/conflict."""
        cap = max(1, int(max_focus_nodes))
        reserve = max(0, min(int(conflict_reserve), cap))
        attn_graph = AttentionGraph()

        goal_candidates: list[tuple[float, str, str]] = []
        for goal in self._workspace.active_goals():
            if not self._node_in_scope(goal, tenant_id=tenant_id, principal_id=principal_id):
                continue
            salience = min(1.0, max(0.0, float(goal.priority) * 0.8))
            goal_candidates.append((salience, goal.id, "active_goal"))

        conflict_candidates: list[tuple[float, str, str]] = []
        for err in self._workspace.graph.nodes_by_type(HCIRNodeType.PREDICTION_ERROR):
            if not isinstance(err, PredictionErrorNode):
                continue
            if not self._node_in_scope(err, tenant_id=tenant_id, principal_id=principal_id):
                continue
            surprise_salience = min(1.0, max(0.0, float(err.error_magnitude) * 1.5))
            conflict_candidates.append((surprise_salience, err.id, "prediction_error_surprise"))

        conflict_candidates.sort(key=lambda item: (-item[0], item[1]))
        goal_candidates.sort(key=lambda item: (-item[0], item[1]))

        reserved = conflict_candidates[:reserve]
        attn_graph.reserved_conflict_count = len(reserved)
        selected: list[tuple[float, str, str]] = list(reserved)
        selected_ids = {item[1] for item in selected}

        remaining_pool = sorted(
            [*conflict_candidates[reserve:], *goal_candidates],
            key=lambda item: (-item[0], item[1]),
        )
        for item in remaining_pool:
            if len(selected) >= cap:
                break
            if item[1] in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(item[1])

        total_unique = len({*(c[1] for c in conflict_candidates), *(g[1] for g in goal_candidates)})
        attn_graph.truncated_count = max(0, total_unique - len(selected))
        attn_graph.is_partial = attn_graph.truncated_count > 0

        for salience, node_id, reason in selected:
            attn_graph.add_focus(node_id, salience, reason=reason)

        # Update global workspace attention only outside read-only mode
        avg_salience = (
            attn_graph.total_salience / len(attn_graph.focus_nodes)
            if attn_graph.focus_nodes
            else 0.5
        )
        if not read_only:
            self._workspace.attention = Attention(salience=min(1.0, avg_salience))

        logger.debug(
            "Recomputed attention: %d focus nodes (truncated=%d), avg salience %.2f",
            len(attn_graph.focus_nodes),
            attn_graph.truncated_count,
            avg_salience,
        )

        return attn_graph

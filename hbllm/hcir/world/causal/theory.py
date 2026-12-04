"""Domain-Blind Neuro-Symbolic Causal World Theory.

Maintains empirical causal transition beliefs (`TransitionKnowledgeBase`) and learned
symbolic action-effect rules without any spatial, terrain, or domain assumptions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import ConceptNode, LearnedRuleNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import SecurityLevel
from hbllm.hcir.world.causal.predicates import CausalPredicate
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome


def invalidate_stale_context_ontology(theory: HCIRSymbolicWorldTheory) -> int:
    """Clear episode-stale transient caches when switching execution contexts."""
    before = len(theory.action_effects)
    theory.action_effects.clear()
    return before


@dataclass
class HCIRSymbolicWorldTheory:
    """Domain-blind symbolic causal theory backed by `TransitionKnowledgeBase`."""

    world_id: str = "default"
    transition_kb: TransitionKnowledgeBase = field(default_factory=TransitionKnowledgeBase)
    learned_rules: dict[str, LearnedRuleNode] = field(default_factory=dict)
    learned_concepts: dict[str, ConceptNode] = field(default_factory=dict)
    causal_predicates: list[CausalPredicate] = field(default_factory=list)
    goal_predicates: list[CausalPredicate] = field(default_factory=list)
    goal_features: set[Any] = field(default_factory=set)
    lethal_features: set[Any] = field(default_factory=set)
    barrier_features: set[Any] = field(default_factory=set)
    tool_barrier_affinities: dict[Any, Any] = field(default_factory=dict)
    action_effects: dict[Any, dict[str, Any]] = field(default_factory=dict)

    def induce_goal(self, feature_id: Any, evidence: str = "") -> None:
        self.goal_features.add(feature_id)

    def induce_candidate_goal(self, feature_id: Any, evidence: str = "") -> None:
        self.induce_goal(feature_id, evidence=evidence)
        self.lethal_features.discard(feature_id)

    def retract_goal(self, feature_id: Any, reason: str = "") -> None:
        self.goal_features.discard(feature_id)

    def is_barrier(self, feature_id: Any) -> bool:
        return feature_id in self.barrier_features

    def record_causal_predicate(self, pred: CausalPredicate) -> None:
        self.causal_predicates.append(pred)

    def record_outcome(
        self,
        action_id: Any,
        outcome: TransitionOutcome,
        context_key: str = "global",
    ) -> None:
        self.transition_kb.record_outcome(f"{context_key}:{action_id}", outcome, scope="feature")

    def prune_stale_hypotheses(self) -> int:
        """Implement `Prunable` protocol: prune contradictionary low-confidence rules."""
        stale = [
            rid for rid, rn in self.learned_rules.items() if getattr(rn, "confidence", 1.0) < 0.15
        ]
        for rid in stale:
            self.learned_rules.pop(rid, None)
        return len(stale)

    def to_transaction_operations(self) -> list[TransactionOperation]:
        ops: list[TransactionOperation] = []
        for rn in self.learned_rules.values():
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=rn.id, node_data=rn.model_dump()
                )
            )
        for cn in self.learned_concepts.values():
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=cn.id, node_data=cn.model_dump()
                )
            )
        ops.extend(self.transition_kb.to_transaction_operations())
        return ops

    def sync_to_workspace(self, workspace: Any | None) -> int:
        if workspace is None:
            return 0
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        target_ws = workspace.brain if isinstance(workspace, TieredWorkspace) else workspace
        ops = self.to_transaction_operations()
        if not ops or not hasattr(target_ws, "commit_operations"):
            return 0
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
            ops, author="symbolic_world_theory", grant=grant, tenant_id=eff_tenant
        )
        return len(ops) if res.is_committed else 0

    def hydrate_from_workspace(self, workspace: Any | None) -> int:
        if workspace is None:
            return 0
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        ws_tenant = getattr(workspace, "tenant_id", None)
        graphs: Sequence[Any] = (
            [workspace.persistent.graph, workspace.brain.graph, workspace.working_state.graph]
            if isinstance(workspace, TieredWorkspace)
            else ([workspace.graph] if getattr(workspace, "graph", None) is not None else [])
        )
        count = 0
        filtered_nodes: list[Any] = []
        for g in graphs:
            for node in g.nodes.values():
                if ws_tenant:
                    scope = getattr(node, "scope", None)
                    if scope is not None:
                        sec = getattr(scope, "security_level", None)
                        is_sys = (
                            sec is not None
                            and str(getattr(sec, "value", sec)) == SecurityLevel.SYSTEM.value
                        )
                        node_tenant = getattr(scope, "tenant_id", None)
                        if not is_sys and node_tenant not in (None, ws_tenant, "default", "system"):
                            continue
                filtered_nodes.append(node)
                if isinstance(node, LearnedRuleNode) and node.id not in self.learned_rules:
                    self.learned_rules[node.id] = node
                    count += 1
                elif isinstance(node, ConceptNode) and node.id not in self.learned_concepts:
                    self.learned_concepts[node.id] = node
                    count += 1
        if filtered_nodes:
            count += self.transition_kb.hydrate_from_nodes(filtered_nodes)
        return count


__all__ = ["HCIRSymbolicWorldTheory", "invalidate_stale_context_ontology"]

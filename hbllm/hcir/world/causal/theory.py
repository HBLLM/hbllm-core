"""Domain-Blind Neuro-Symbolic Causal World Theory.

Maintains empirical causal transition beliefs (`TransitionKnowledgeBase`) and learned
symbolic action-effect rules without any spatial, terrain, or domain assumptions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from hbllm.hcir.graph import ConceptNode, LearnedRuleNode
from hbllm.hcir.nodes import NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal.predicates import CausalPredicate
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome


@runtime_checkable
class _CommitWorkspace(Protocol):
    tenant_id: str | None

    def commit_operations(self, ops: Any, **kwargs: Any) -> Any: ...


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
    _hydrated_rule_ids: set[str] = field(default_factory=set, repr=False)
    _hydrated_concept_ids: set[str] = field(default_factory=set, repr=False)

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
        stale = [rid for rid, rn in self.learned_rules.items() if rn.confidence < 0.15]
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

        is_tiered = isinstance(workspace, TieredWorkspace)
        target_ws = workspace.brain if is_tiered else workspace
        ops = self.to_transaction_operations()
        if not ops or not isinstance(target_ws, _CommitWorkspace):
            return 0
        ws_tenant = (
            workspace.tenant_id
            if isinstance(workspace, (TieredWorkspace, _CommitWorkspace))
            else None
        )
        eff_tenant = ws_tenant or target_ws.tenant_id or "default"
        for op in ops:
            if isinstance(op.node_data, dict):
                scope_d = op.node_data.get("scope")
                if not isinstance(scope_d, dict):
                    scope_d = {}
                    op.node_data["scope"] = scope_d
                scope_d["tenant_id"] = eff_tenant
        grant = workspace.system_grant if is_tiered else None
        res = target_ws.commit_operations(
            ops, author="symbolic_world_theory", grant=grant, tenant_id=eff_tenant
        )
        return len(ops) if res.is_committed else 0

    def hydrate_from_workspace(self, workspace: Any | None) -> int:
        if workspace is None:
            return 0
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        is_tiered = isinstance(workspace, TieredWorkspace)
        ws_tenant = (
            workspace.tenant_id
            if isinstance(workspace, (TieredWorkspace, HCIRWorkspaceState))
            else None
        )
        graphs: Sequence[Any] = (
            [workspace.persistent.graph, workspace.brain.graph, workspace.working_state.graph]
            if is_tiered
            else ([workspace.graph] if isinstance(workspace, HCIRWorkspaceState) else [])
        )
        count = 0
        winning_nodes: dict[str, tuple[tuple[float, int], Any]] = {}
        for tier_rank, g in enumerate(graphs):
            for node in g.nodes.values():
                if ws_tenant:
                    scope = node.scope
                    sec = scope.security_level
                    is_sys = sec == SecurityLevel.SYSTEM or str(sec) == SecurityLevel.SYSTEM.value
                    node_tenant = scope.tenant_id
                    if not is_sys and node_tenant not in (None, ws_tenant, "default", "system"):
                        continue
                precedence = (float(node.provenance.timestamp), tier_rank)
                prev = winning_nodes.get(node.id)
                if prev is None or precedence >= prev[0]:
                    winning_nodes[node.id] = (precedence, node)

        filtered_nodes: list[Any] = []
        seen_rules: set[str] = set()
        seen_concepts: set[str] = set()
        for _, node in winning_nodes.values():
            if node.lifecycle in (NodeLifecycle.ARCHIVED, NodeLifecycle.FORGOTTEN):
                continue
            filtered_nodes.append(node)
            if isinstance(node, LearnedRuleNode):
                seen_rules.add(node.id)
                if self.learned_rules.get(node.id) != node:
                    self.learned_rules[node.id] = node
                    count += 1
            elif isinstance(node, ConceptNode):
                seen_concepts.add(node.id)
                if self.learned_concepts.get(node.id) != node:
                    self.learned_concepts[node.id] = node
                    count += 1
        for stale_rid in self._hydrated_rule_ids - seen_rules:
            self.learned_rules.pop(stale_rid, None)
        for stale_cid in self._hydrated_concept_ids - seen_concepts:
            self.learned_concepts.pop(stale_cid, None)
        self._hydrated_rule_ids = seen_rules
        self._hydrated_concept_ids = seen_concepts
        if filtered_nodes:
            count += self.transition_kb.hydrate_from_nodes(filtered_nodes)
        return count


__all__ = ["HCIRSymbolicWorldTheory", "invalidate_stale_context_ontology"]

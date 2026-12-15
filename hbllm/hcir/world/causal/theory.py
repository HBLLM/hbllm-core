"""Domain-Blind Neuro-Symbolic Causal World Theory.

Maintains empirical causal transition beliefs (`TransitionKnowledgeBase`) and learned
symbolic action-effect rules without any spatial, terrain, or domain assumptions.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from hbllm.hcir.graph import ConceptNode, LearnedRuleNode
from hbllm.hcir.nodes import CognitiveCategory, NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal.axioms import (
    GovernedSetView,
    OntologyEvidenceRank,
    parse_evidence,
)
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
    candidate_goal_features: set[Any] = field(default_factory=set)
    lethal_features: set[Any] = field(default_factory=set)
    barrier_features: set[Any] = field(default_factory=set)
    tool_barrier_affinities: dict[Any, Any] = field(default_factory=dict)
    action_effects: dict[Any, dict[str, Any]] = field(default_factory=dict)
    _goal_evidence: dict[Any, tuple[int, str]] = field(default_factory=dict, repr=False)
    _lethal_evidence: dict[Any, tuple[int, str]] = field(default_factory=dict, repr=False)
    _barrier_evidence: dict[Any, tuple[int, str]] = field(default_factory=dict, repr=False)
    _hydrated_rule_ids: set[str] = field(default_factory=set, repr=False)
    _hydrated_concept_ids: set[str] = field(default_factory=set, repr=False)

    def __post_init__(self) -> None:
        raw_goals = list(self.goal_features)
        raw_cands = list(self.candidate_goal_features)
        raw_lethals = list(self.lethal_features)
        raw_barriers = list(self.barrier_features)
        for gf in raw_goals:
            self._goal_evidence.setdefault(
                gf, (int(OntologyEvidenceRank.HYDRATION_DEFAULT), "init")
            )
        for lf in raw_lethals:
            self._lethal_evidence.setdefault(lf, (int(OntologyEvidenceRank.LETHAL), "init"))
        for bf in raw_barriers:
            self._barrier_evidence.setdefault(
                bf, (int(OntologyEvidenceRank.HYDRATION_DEFAULT), "init")
            )

        self.goal_features = GovernedSetView(
            raw_goals,
            on_add=self._on_goal_added,
            on_discard=self._on_goal_discarded,
            on_clear=self._goal_evidence.clear,
        )
        self.candidate_goal_features = GovernedSetView(raw_cands)
        self.lethal_features = GovernedSetView(
            raw_lethals,
            on_add=self._on_lethal_added,
            on_discard=self._on_lethal_discarded,
            on_clear=self._lethal_evidence.clear,
        )
        self.barrier_features = GovernedSetView(
            raw_barriers,
            on_add=self._on_barrier_added,
            on_discard=self._on_barrier_discarded,
            on_clear=self._barrier_evidence.clear,
        )

    def _on_goal_added(self, feature_id: Any) -> None:
        if feature_id in self.lethal_features:
            raise ValueError(
                f"Cannot promote lethal feature {feature_id!r} to goal_features without authorized lethal retraction"
            )
        self._goal_evidence.setdefault(
            feature_id, (int(OntologyEvidenceRank.HYDRATION_DEFAULT), "direct")
        )

    def _on_goal_discarded(self, feature_id: Any) -> None:
        self._goal_evidence.pop(feature_id, None)

    def _on_lethal_added(self, feature_id: Any) -> None:
        self._lethal_evidence.setdefault(feature_id, (int(OntologyEvidenceRank.LETHAL), "direct"))
        self.candidate_goal_features.discard(feature_id)

    def _on_lethal_discarded(self, feature_id: Any) -> None:
        self._lethal_evidence.pop(feature_id, None)

    def _on_barrier_added(self, feature_id: Any) -> None:
        self._barrier_evidence.setdefault(
            feature_id, (int(OntologyEvidenceRank.HYDRATION_DEFAULT), "direct")
        )

    def _on_barrier_discarded(self, feature_id: Any) -> None:
        self._barrier_evidence.pop(feature_id, None)

    def induce_lethal(self, feature_id: Any, evidence: Any = "lethal") -> bool:
        """Record lethal feature classification with parsed empirical evidence."""
        rank, prov = parse_evidence(evidence)
        if rank <= int(OntologyEvidenceRank.UNVERIFIED):
            return False
        self._lethal_evidence[feature_id] = (max(rank, int(OntologyEvidenceRank.LETHAL)), prov)
        self.candidate_goal_features.discard(feature_id)
        if feature_id not in self.lethal_features:
            set.add(self.lethal_features, feature_id)
        set.discard(self.goal_features, feature_id)
        self._goal_evidence.pop(feature_id, None)
        return True

    def induce_goal(self, feature_id: Any, evidence: Any = "") -> bool:
        """Promote a goal feature only if authorized against any prior lethal classification."""
        rank, prov = parse_evidence(evidence)
        effective_rank = rank if rank > 0 else int(OntologyEvidenceRank.HYDRATION_DEFAULT)
        if feature_id in self.lethal_features:
            lethal_rank = self._lethal_evidence.get(
                feature_id, (int(OntologyEvidenceRank.LETHAL), "lethal")
            )[0]
            # Only strictly outranking verified reward evidence may revise lethal classification
            if rank <= lethal_rank:
                return False
            self._lethal_evidence.pop(feature_id, None)
            set.discard(self.lethal_features, feature_id)
        prev_rank = self._goal_evidence.get(feature_id, (-1, ""))[0]
        if effective_rank >= prev_rank:
            self._goal_evidence[feature_id] = (effective_rank, prov)
        self.candidate_goal_features.discard(feature_id)
        set.add(self.goal_features, feature_id)
        return True

    def induce_candidate_goal(self, feature_id: Any, evidence: Any = "") -> bool:
        """Record an unverified candidate goal separately without clearing lethal features."""
        rank, prov = parse_evidence(evidence)
        if feature_id in self.lethal_features:
            return False
        self.candidate_goal_features.add(feature_id)
        if rank >= int(OntologyEvidenceRank.TERMINAL_REWARD):
            self._goal_evidence[feature_id] = (rank, prov)
            set.add(self.goal_features, feature_id)
        return True

    def retract_goal(self, feature_id: Any, reason: str = "") -> None:
        del reason
        self.goal_features.discard(feature_id)
        self.candidate_goal_features.discard(feature_id)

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

    @staticmethod
    def _ontology_node_id(world_id: str) -> str:
        return f"world_ontology_{world_id}"

    def _has_ontology_state(self) -> bool:
        return bool(
            self.goal_features
            or self.candidate_goal_features
            or self.lethal_features
            or self.barrier_features
            or self.causal_predicates
            or self.goal_predicates
            or self.tool_barrier_affinities
        )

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
        if self._has_ontology_state():
            ont_id = self._ontology_node_id(self.world_id)
            ont_payload = {
                "world_id": self.world_id,
                "goal_features": list(self.goal_features),
                "candidate_goal_features": list(self.candidate_goal_features),
                "lethal_features": list(self.lethal_features),
                "barrier_features": list(self.barrier_features),
                "goal_evidence": [[k, v[0], v[1]] for k, v in self._goal_evidence.items()],
                "lethal_evidence": [[k, v[0], v[1]] for k, v in self._lethal_evidence.items()],
                "barrier_evidence": [[k, v[0], v[1]] for k, v in self._barrier_evidence.items()],
                "causal_predicates": [p.to_dict() for p in self.causal_predicates],
                "goal_predicates": [p.to_dict() for p in self.goal_predicates],
                "tool_barrier_affinities": [
                    [k, v] for k, v in self.tool_barrier_affinities.items()
                ],
            }
            ont_node = ConceptNode(
                id=ont_id,
                label=f"ontology:{self.world_id}",
                category=CognitiveCategory.MEMORY,
                properties={"ontology_json": json.dumps(ont_payload)},
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=ont_id,
                    node_data=ont_node.model_dump(),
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
        ont_node_id = self._ontology_node_id(self.world_id)
        for _, node in winning_nodes.values():
            if node.lifecycle in (NodeLifecycle.ARCHIVED, NodeLifecycle.FORGOTTEN):
                continue
            if node.id == ont_node_id and isinstance(node, ConceptNode):
                raw_json = node.properties.get("ontology_json")
                if isinstance(raw_json, str):
                    try:
                        ont = json.loads(raw_json)
                        self._goal_evidence.clear()
                        self._lethal_evidence.clear()
                        self._barrier_evidence.clear()
                        for k, rank_v, prov_v in ont.get("lethal_evidence", []):
                            self._lethal_evidence[k] = (int(rank_v), str(prov_v))
                        for k, rank_v, prov_v in ont.get("goal_evidence", []):
                            self._goal_evidence[k] = (int(rank_v), str(prov_v))
                        for k, rank_v, prov_v in ont.get("barrier_evidence", []):
                            self._barrier_evidence[k] = (int(rank_v), str(prov_v))

                        set.clear(self.lethal_features)
                        for lf in ont.get("lethal_features", []):
                            set.add(self.lethal_features, lf)
                        set.clear(self.goal_features)
                        for gf in ont.get("goal_features", []):
                            if gf not in self.lethal_features:
                                set.add(self.goal_features, gf)
                        set.clear(self.candidate_goal_features)
                        for cf in ont.get("candidate_goal_features", []):
                            if cf not in self.lethal_features:
                                set.add(self.candidate_goal_features, cf)
                        set.clear(self.barrier_features)
                        for bf in ont.get("barrier_features", []):
                            set.add(self.barrier_features, bf)

                        self.causal_predicates = [
                            CausalPredicate.from_dict(pd) for pd in ont.get("causal_predicates", [])
                        ]
                        self.goal_predicates = [
                            CausalPredicate.from_dict(pd) for pd in ont.get("goal_predicates", [])
                        ]
                        self.tool_barrier_affinities = {
                            item[0]: item[1]
                            for item in ont.get("tool_barrier_affinities", [])
                            if isinstance(item, list) and len(item) == 2
                        }
                        count += 1
                    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                        pass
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

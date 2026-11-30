from __future__ import annotations

import hashlib
import logging
import time
import uuid
from collections.abc import Mapping, Sequence

from hbllm.hcir.fuzzy import FuzzyAssertion
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.concepts.lifecycle import ConceptPromotionProposal
from hbllm.hcir.grounding.concepts.model import GroundedConcept
from hbllm.hcir.grounding.contracts.beliefs import BeliefState
from hbllm.hcir.grounding.contracts.claims import GroundingClaim
from hbllm.hcir.grounding.contracts.decisions import GroundingDecision
from hbllm.hcir.grounding.contracts.enums import ConceptLifecycle, DecisionOutcome
from hbllm.hcir.grounding.contracts.references import (
    EntityCandidateRef,
    GroundedEntityRef,
    LatentRelationRef,
    LiteralValueRef,
    PredicateRef,
)
from hbllm.hcir.grounding.tracking.operations import EntityReidentificationOp
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.nodes import (
    BeliefNode,
    GroundedConceptNode,
    HCIREdgeType,
    PhysicalEntityNode,
)
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOp,
    TransactionOperation,
    TransactionStatus,
)
from hbllm.hcir.types import Scope

logger = logging.getLogger(__name__)


def _gen_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class HCIRCommitter:
    """The authoritative bridge committing grounded state into the Canonical CognitiveGraph.

    Upholds Invariant 1 (State Ownership Invariant):
    The SGE Perception, Tracking, and Epistemics modules do not directly mutate graph state.
    Only the HCIRCommitter translates validated GroundingDecisions and ConceptPromotionProposals
    into formal TransactionOperations committed atomically via TransactionManager.
    """

    def __init__(self, transaction_manager: TransactionManager) -> None:
        self._tx_manager = transaction_manager

    @property
    def transaction_manager(self) -> TransactionManager:
        return self._tx_manager

    def _effective_scope(self, scope: Scope | None = None) -> Scope:
        """Resolve explicit scope or inherit tenant_id from the workspace."""
        if scope is not None:
            return scope
        ws = self._tx_manager.workspace
        ws_tid = ws.tenant_id if ws is not None else None
        return Scope(tenant_id=ws_tid or "default")

    def _commit_operations_in_batches(
        self,
        operations: Sequence[TransactionOperation],
        *,
        author: str,
        tenant_id: str,
        tx_prefix: str,
        description_fn: Mapping[int, str] | None = None,
        single_description: str | None = None,
        max_batch: int = 200,
    ) -> list[HCIRTransaction]:
        """Commit a non-empty operation list through TransactionManager in bounded chunks."""
        if not operations:
            return []
        committed_txs: list[HCIRTransaction] = []
        op_list = list(operations)
        total = len(op_list)
        for i in range(0, total, max_batch):
            batch_ops = op_list[i : i + max_batch]
            tx_id = f"{tx_prefix}_{hashlib.blake2b(f'{len(batch_ops)}:{time.time()}:{i}'.encode(), digest_size=8).hexdigest()}"
            desc = (
                single_description
                if single_description is not None and i == 0 and total <= max_batch
                else (
                    description_fn.get(i // max_batch, f"Batched commit ({len(batch_ops)} ops)")
                    if description_fn is not None
                    else f"Batched commit chunk {i // max_batch + 1} ({len(batch_ops)} ops)"
                )
            )
            tx = HCIRTransaction(
                id=tx_id,
                author=author,
                tenant_id=tenant_id,
                operations=batch_ops,
                metadata={"description": desc},
            )
            committed_tx = self._tx_manager.commit(tx)
            if committed_tx.status != TransactionStatus.COMMITTED:
                logger.error(
                    "Failed to commit grounding transaction (%s): %s", author, committed_tx.status
                )
            committed_txs.append(committed_tx)
        return committed_txs

    def build_decision_operations(
        self,
        items: Sequence[tuple[GroundingDecision, GroundingClaim, BeliefState | None]],
        *,
        scope: Scope | None = None,
    ) -> tuple[list[TransactionOperation], list[str]]:
        """Build deduplicated operations for accepted claims, skipping unchanged nodes/edges."""
        if not items:
            return [], []
        eff_scope = self._effective_scope(scope)
        ws = self._tx_manager.workspace
        graph = ws.graph if ws is not None else None
        operations: list[TransactionOperation] = []
        seen_ops: set[tuple[TransactionOp, str]] = set()
        statements: list[str] = []

        def _add_op(op: TransactionOperation) -> None:
            key = (op.op, str(op.node_id or op.edge_id))
            if key not in seen_ops:
                seen_ops.add(key)
                operations.append(op)

        for decision, claim, belief in items:
            if decision.outcome != DecisionOutcome.ACCEPT:
                continue

            subj_id = claim.subject_ref.id
            if graph is None or not graph.has_node(subj_id):
                subj_node = PhysicalEntityNode(id=subj_id, entity_name=subj_id, scope=eff_scope)
                _add_op(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=subj_id,
                        node_data=subj_node.model_dump(),
                    )
                )

            obj_ref = claim.object_ref
            target_node_id: str | None = None
            statement = f"{claim.predicate_ref}({subj_id}, {obj_ref})"

            if isinstance(obj_ref, (GroundedEntityRef, EntityCandidateRef)):
                target_node_id = obj_ref.id
                if graph is None or not graph.has_node(target_node_id):
                    obj_node = PhysicalEntityNode(
                        id=target_node_id, entity_name=target_node_id, scope=eff_scope
                    )
                    _add_op(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=target_node_id,
                            node_data=obj_node.model_dump(),
                        )
                    )

                edge_type = self._map_predicate_to_edge_type(claim.predicate_ref)
                pred_str = str(
                    claim.predicate_ref.name
                    if isinstance(claim.predicate_ref, PredicateRef)
                    else (
                        claim.predicate_ref.id
                        if isinstance(claim.predicate_ref, LatentRelationRef)
                        else claim.predicate_ref
                    )
                )
                rel_edge_id = f"edge_rel_{hashlib.blake2b(f'{subj_id}:{pred_str}:{target_node_id}'.encode(), digest_size=8).hexdigest()}"
                existing_rel = graph.get_edge(rel_edge_id) if graph is not None else None
                if (
                    existing_rel is None
                    or existing_rel.properties.get("polarity") != claim.polarity.value
                    or abs(float(existing_rel.weight) - float(decision.posterior_belief)) >= 0.05
                ):
                    rel_edge = HCIREdge(
                        id=rel_edge_id,
                        edge_type=edge_type,
                        sources=[subj_id],
                        targets=[target_node_id],
                        properties={
                            "predicate": pred_str,
                            "polarity": claim.polarity.value,
                            "confidence": decision.posterior_belief,
                        },
                        weight=decision.posterior_belief,
                    )
                    _add_op(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE,
                            edge_id=rel_edge.id,
                            edge_data=rel_edge.model_dump(),
                        )
                    )
            elif isinstance(obj_ref, LiteralValueRef):
                statement = (
                    f"{claim.predicate_ref}({subj_id}) = {obj_ref.value} {obj_ref.unit}".strip()
                )

            statements.append(statement)

            belief_id = (
                belief.belief_id
                if (belief and belief.belief_id)
                else f"belief_{hashlib.blake2b(f'{subj_id}:{claim.predicate_ref}:{obj_ref}:{claim.polarity.value}'.encode(), digest_size=8).hexdigest()}"
            )
            existing_belief = graph.get_node(belief_id) if graph is not None else None
            if (
                not isinstance(existing_belief, BeliefNode)
                or existing_belief.epistemic_confidence is None
                or abs(
                    float(existing_belief.epistemic_confidence) - float(decision.posterior_belief)
                )
                >= 0.05
            ):
                belief_node = BeliefNode(
                    id=belief_id,
                    statement=statement,
                    claim=statement,
                    epistemic_confidence=decision.posterior_belief,
                    evidence_sources=list(decision.supporting_evidence_ids),
                    scope=eff_scope,
                )
                _add_op(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=belief_id,
                        node_data=belief_node.model_dump(),
                    )
                )

            target_str = target_node_id or ""
            support_edge_id = f"edge_sup_{hashlib.blake2b(f'{belief_id}:{subj_id}:{target_str}'.encode(), digest_size=8).hexdigest()}"
            existing_sup = graph.get_edge(support_edge_id) if graph is not None else None
            if (
                existing_sup is None
                or abs(float(existing_sup.weight) - float(decision.posterior_belief)) >= 0.05
            ):
                support_edge = HCIREdge(
                    id=support_edge_id,
                    edge_type=HCIREdgeType.SUPPORTS,
                    sources=[belief_id],
                    targets=[subj_id] if not target_node_id else [subj_id, target_node_id],
                    properties={"posterior": decision.posterior_belief},
                    weight=decision.posterior_belief,
                )
                _add_op(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_EDGE,
                        edge_id=support_edge.id,
                        edge_data=support_edge.model_dump(),
                    )
                )

        return operations, statements

    def commit_decisions(
        self,
        items: list[tuple[GroundingDecision, GroundingClaim, BeliefState | None]],
        author: str = "SGE_Committer",
        scope: Scope | None = None,
    ) -> list[HCIRTransaction]:
        """Translates multiple accepted GroundingDecisions and claims into an atomic HCIRTransaction."""
        if not items:
            return []
        eff_scope = self._effective_scope(scope)
        operations, statements = self.build_decision_operations(items, scope=eff_scope)
        if not operations:
            return []

        max_batch = 200
        if len(items) == 1 and len(operations) <= max_batch and items[0][0].transaction_proposal_id:
            tx = HCIRTransaction(
                id=items[0][0].transaction_proposal_id,
                author=author,
                tenant_id=eff_scope.tenant_id,
                operations=operations,
                metadata={"description": f"Grounded state assertion: {statements[0]}"},
            )
            committed_tx = self._tx_manager.commit(tx)
            if committed_tx.status != TransactionStatus.COMMITTED:
                logger.error("Failed to commit grounding transaction: %s", committed_tx.status)
            return [committed_tx]

        single_desc = (
            f"Grounded state assertion: {statements[0]}"
            if len(statements) == 1 and len(operations) <= max_batch
            else f"Grounded state assertions batch ({len(items)} claims, chunk 1)"
        )
        return self._commit_operations_in_batches(
            operations,
            author=author,
            tenant_id=eff_scope.tenant_id,
            tx_prefix="tx_grounding_batch",
            single_description=single_desc,
            max_batch=max_batch,
        )

    def commit_decision(
        self,
        decision: GroundingDecision,
        claim: GroundingClaim,
        belief: BeliefState | None = None,
        author: str = "SGE_Committer",
        scope: Scope | None = None,
    ) -> HCIRTransaction:
        """Translates an accepted GroundingDecision and claim into an atomic HCIRTransaction."""
        if decision.outcome != DecisionOutcome.ACCEPT:
            raise ValueError(
                f"Cannot commit non-accepted decision (outcome={decision.outcome.value})"
            )
        res = self.commit_decisions([(decision, claim, belief)], author=author, scope=scope)
        return res[0]

    def commit_concept_promotion(
        self,
        proposal: ConceptPromotionProposal,
        concept: GroundedConcept,
        author: str = "SGE_ConceptPromoter",
        scope: Scope | None = None,
    ) -> HCIRTransaction:
        """Promotes a consolidated concept from Working Store into canonical CognitiveGraph."""
        eff_scope = self._effective_scope(scope)
        concept_id = proposal.concept_ref.id
        operations: list[TransactionOperation] = []
        pred_util = max(0.0, min(1.0, float(proposal.quality_summary.predictive_utility)))

        # 1. Create GroundedConceptNode
        concept_node = GroundedConceptNode(
            id=concept_id,
            concept_name=concept_id,
            scope=eff_scope,
            feature_prototype=concept.prototypes[-1] if concept.prototypes else {},
            behavioral_regularities=sorted(concept.affordances) or list(proposal.affordances),
            causal_rule_ids=list(concept.predictive_models.keys()),
            prediction_accuracy=pred_util,
            confidence=pred_util,
            exemplar_count=proposal.exemplar_count,
            tags=["grounded_concept", "sge_promoted"],
            properties={
                "feature_distributions": {
                    k: [float(v[0]), float(v[1])] for k, v in concept.feature_distributions.items()
                },
                "concept_version": int(concept.concept_version),
                "affordances": sorted(concept.affordances),
            },
        )
        operations.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=concept_id,
                node_data=concept_node.model_dump(),
            )
        )
        if concept.feature_distributions:
            amm_node = concept.to_adaptive_membership_model().to_node(scope=eff_scope)
            operations.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=amm_node.id,
                    node_data=amm_node.model_dump(),
                )
            )

        # 2. Attach validated exemplars via INSTANCE_OF edges
        ws = self._tx_manager.workspace
        for exemplar_id in concept.exemplar_entity_ids:
            # Ensure exemplar entity node exists
            if ws is None or not ws.graph.has_node(exemplar_id):
                exemplar_node = PhysicalEntityNode(
                    id=exemplar_id, entity_name=exemplar_id, scope=eff_scope
                )
                operations.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=exemplar_id,
                        node_data=exemplar_node.model_dump(),
                    )
                )

            inst_edge_id = f"edge_inst_{hashlib.blake2b(f'{exemplar_id}:{concept_id}'.encode(), digest_size=8).hexdigest()}"
            inst_edge = HCIREdge(
                id=inst_edge_id,
                edge_type=HCIREdgeType.INSTANCE_OF,
                sources=[exemplar_id],
                targets=[concept_id],
                properties={"utility": pred_util},
                weight=pred_util,
            )
            operations.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_EDGE,
                    edge_id=inst_edge.id,
                    edge_data=inst_edge.model_dump(),
                )
            )

        tx = HCIRTransaction(
            id=proposal.proposal_id,
            author=author,
            tenant_id=eff_scope.tenant_id,
            operations=operations,
            metadata={
                "description": f"Promoted grounded concept {concept_id}: {proposal.rationale}"
            },
        )

        committed_tx = self._tx_manager.commit(tx)
        if committed_tx.status == TransactionStatus.COMMITTED:
            concept.transition_to(
                ConceptLifecycle.CANONICAL,
                reason=f"Committed to CognitiveGraph via tx {committed_tx.id}",
            )
        return committed_tx

    def build_concept_promotion_operations(
        self,
        items: Sequence[tuple[ConceptPromotionProposal, GroundedConcept]],
        *,
        scope: Scope | None = None,
    ) -> tuple[list[TransactionOperation], list[GroundedConcept]]:
        """Build deduplicated operations for promoting concepts to Canonical CognitiveGraph."""
        if not items:
            return [], []
        eff_scope = self._effective_scope(scope)
        ws = self._tx_manager.workspace
        operations: list[TransactionOperation] = []
        seen_ops: set[tuple[TransactionOp, str]] = set()
        promoted_concepts: list[GroundedConcept] = []

        def _add_op(op: TransactionOperation) -> None:
            key = (op.op, str(op.node_id or op.edge_id))
            if key not in seen_ops:
                seen_ops.add(key)
                operations.append(op)

        for proposal, concept in items:
            concept_id = proposal.concept_ref.id
            pred_util = max(0.0, min(1.0, float(proposal.quality_summary.predictive_utility)))
            concept_node = GroundedConceptNode(
                id=concept_id,
                concept_name=concept_id,
                scope=eff_scope,
                feature_prototype=concept.prototypes[-1] if concept.prototypes else {},
                behavioral_regularities=sorted(concept.affordances) or list(proposal.affordances),
                causal_rule_ids=list(concept.predictive_models.keys()),
                prediction_accuracy=pred_util,
                confidence=pred_util,
                exemplar_count=proposal.exemplar_count,
                tags=["grounded_concept", "sge_promoted"],
                properties={
                    "feature_distributions": {
                        k: [float(v[0]), float(v[1])]
                        for k, v in concept.feature_distributions.items()
                    },
                    "concept_version": int(concept.concept_version),
                    "affordances": sorted(concept.affordances),
                },
            )
            _add_op(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=concept_id,
                    node_data=concept_node.model_dump(),
                )
            )
            if concept.feature_distributions:
                amm_node = concept.to_adaptive_membership_model().to_node(scope=eff_scope)
                _add_op(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=amm_node.id,
                        node_data=amm_node.model_dump(),
                    )
                )
            for exemplar_id in concept.exemplar_entity_ids:
                if ws is None or not ws.graph.has_node(exemplar_id):
                    exemplar_node = PhysicalEntityNode(
                        id=exemplar_id, entity_name=exemplar_id, scope=eff_scope
                    )
                    _add_op(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=exemplar_id,
                            node_data=exemplar_node.model_dump(),
                        )
                    )
                inst_edge_id = f"edge_inst_{hashlib.blake2b(f'{exemplar_id}:{concept_id}'.encode(), digest_size=8).hexdigest()}"
                inst_edge = HCIREdge(
                    id=inst_edge_id,
                    edge_type=HCIREdgeType.INSTANCE_OF,
                    sources=[exemplar_id],
                    targets=[concept_id],
                    properties={"utility": pred_util},
                    weight=pred_util,
                )
                _add_op(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_EDGE,
                        edge_id=inst_edge.id,
                        edge_data=inst_edge.model_dump(),
                    )
                )
            promoted_concepts.append(concept)

        return operations, promoted_concepts

    def commit_concept_promotions_batch(
        self,
        items: Sequence[tuple[ConceptPromotionProposal, GroundedConcept]],
        author: str = "SGE_ConceptPromoter",
        scope: Scope | None = None,
    ) -> list[HCIRTransaction]:
        """Batch-promote consolidated concepts into canonical CognitiveGraph."""
        if not items:
            return []
        eff_scope = self._effective_scope(scope)
        operations, promoted_concepts = self.build_concept_promotion_operations(
            items, scope=eff_scope
        )
        if not operations:
            return []
        committed_txs = self._commit_operations_in_batches(
            operations,
            author=author,
            tenant_id=eff_scope.tenant_id,
            tx_prefix="tx_concept_batch",
            single_description=f"Batch concept promotions ({len(promoted_concepts)} concepts)",
            max_batch=250,
        )
        if committed_txs and all(tx.status == TransactionStatus.COMMITTED for tx in committed_txs):
            last_id = committed_txs[-1].id
            for concept in promoted_concepts:
                concept.transition_to(
                    ConceptLifecycle.CANONICAL,
                    reason=f"Committed to CognitiveGraph via batch tx {last_id}",
                )
        return committed_txs

    def commit_entity_reidentification(
        self,
        reid_op: EntityReidentificationOp,
        author: str = "SGE_EntityTracker",
        scope: Scope | None = None,
    ) -> HCIRTransaction:
        """Commits confirmed entity identity equivalence (SAME_AS) into CognitiveGraph."""
        eff_scope = self._effective_scope(scope)
        cand_id = reid_op.candidate_ref.id
        grounded_id = reid_op.grounded_ref.id

        cand_node = PhysicalEntityNode(id=cand_id, entity_name=cand_id, scope=eff_scope)
        grounded_node = PhysicalEntityNode(id=grounded_id, entity_name=grounded_id, scope=eff_scope)
        same_as_edge_id = f"edge_same_as_{hashlib.blake2b(f'{cand_id}:{grounded_id}'.encode(), digest_size=8).hexdigest()}"
        same_as_edge = HCIREdge(
            id=same_as_edge_id,
            edge_type=HCIREdgeType.SAME_AS,
            sources=[cand_id],
            targets=[grounded_id],
            properties=dict(reid_op.similarity_metrics),
            weight=reid_op.confidence,
        )

        operations = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=cand_id,
                node_data=cand_node.model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=grounded_id,
                node_data=grounded_node.model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_EDGE,
                edge_id=same_as_edge.id,
                edge_data=same_as_edge.model_dump(),
            ),
        ]

        tx = HCIRTransaction(
            id=reid_op.operation_id,
            author=author,
            tenant_id=eff_scope.tenant_id,
            operations=operations,
            metadata={"description": f"Confirmed identity: {cand_id} SAME_AS {grounded_id}"},
        )

        return self._tx_manager.commit(tx)

    def build_fuzzy_assertion_operations(
        self,
        assertions: Sequence[FuzzyAssertion],
        *,
        posterior_by_assertion: Mapping[str, float] | None = None,
        adaptive_ops: Sequence[TransactionOperation] = (),
        scope: Scope | None = None,
    ) -> list[TransactionOperation]:
        """Build deduplicated node and edge operations for FuzzyAssertions and adaptive models."""
        if not assertions and not adaptive_ops:
            return []
        eff_scope = self._effective_scope(scope)
        ws = self._tx_manager.workspace
        node_ops: list[TransactionOperation] = []
        edge_ops: list[TransactionOperation] = []
        entity_memberships: dict[str, dict[str, FuzzyAssertion]] = {}
        relation_assertions: list[FuzzyAssertion] = []

        for fa in assertions:
            if fa.target_ref is None:
                entity_memberships.setdefault(fa.subject_ref, {})[fa.semantics] = fa
            else:
                relation_assertions.append(fa)

        seen_entity_upserts: set[str] = set()
        for subj_id, memb_map in entity_memberships.items():
            seen_entity_upserts.add(subj_id)
            if ws is not None:
                existing_node = ws.graph.get_node(subj_id)
                if isinstance(existing_node, PhysicalEntityNode):
                    prev_fm = existing_node.properties.get("fuzzy_memberships")
                    if self._fuzzy_memberships_unchanged(prev_fm, memb_map):
                        continue
                    dumped_map = {sem: fa.model_dump() for sem, fa in memb_map.items()}
                    merged_props: dict[str, object] = dict(existing_node.properties)
                    combined_fm = dict(prev_fm) if isinstance(prev_fm, Mapping) else {}
                    combined_fm.update(dumped_map)
                    merged_props["fuzzy_memberships"] = combined_fm
                else:
                    merged_props = {
                        "fuzzy_memberships": {sem: fa.model_dump() for sem, fa in memb_map.items()}
                    }
            else:
                merged_props = {
                    "fuzzy_memberships": {sem: fa.model_dump() for sem, fa in memb_map.items()}
                }
            ent_node = PhysicalEntityNode(
                id=subj_id,
                entity_name=subj_id,
                scope=eff_scope,
                properties=merged_props,
            )
            node_ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=ent_node.id,
                    node_data=ent_node.model_dump(),
                )
            )

        for fa in relation_assertions:
            if fa.target_ref is None:
                logger.warning(
                    "Skipping relation assertion %s with missing target_ref", fa.assertion_id
                )
                continue
            for nid in (fa.subject_ref, fa.target_ref):
                if nid not in seen_entity_upserts and (ws is None or not ws.graph.has_node(nid)):
                    seen_entity_upserts.add(nid)
                    ent = PhysicalEntityNode(id=nid, entity_name=nid, scope=eff_scope)
                    node_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=ent.id,
                            node_data=ent.model_dump(),
                        )
                    )

            pred_name = fa.semantics.removeprefix("relation:")
            edge_type = self._map_predicate_to_edge_type(pred_name)
            rel_edge_id = (
                "edge_frel_"
                + hashlib.blake2b(
                    f"{fa.subject_ref}:{fa.semantics}:{fa.target_ref}".encode(),
                    digest_size=8,
                ).hexdigest()
            )
            existing_edge = ws.graph.get_edge(rel_edge_id) if ws is not None else None
            if existing_edge is not None:
                prev_ver = existing_edge.properties.get("model_version")
                if (
                    prev_ver == int(fa.model_version)
                    and abs(float(existing_edge.weight) - float(fa.degree)) < 0.05
                    and posterior_by_assertion is None
                ):
                    continue
            posterior = (
                float(posterior_by_assertion[fa.assertion_id])
                if posterior_by_assertion and fa.assertion_id in posterior_by_assertion
                else None
            )
            edge_props: dict[str, object] = {
                "predicate": pred_name,
                "fuzzy_assertion": fa.model_dump(),
                "semantic_degree": float(fa.degree),
                "model_id": fa.model_id,
                "model_version": int(fa.model_version),
                "profile_id": fa.profile_id.value,
            }
            if posterior is not None:
                edge_props["posterior_belief"] = posterior

            rel_edge = HCIREdge(
                id=rel_edge_id,
                edge_type=edge_type,
                sources=[fa.subject_ref],
                targets=[fa.target_ref],
                properties=edge_props,
                weight=float(fa.degree),
            )
            edge_ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_EDGE,
                    edge_id=rel_edge.id,
                    edge_data=rel_edge.model_dump(),
                )
            )

        return list(adaptive_ops) + node_ops + edge_ops

    def commit_fuzzy_assertions(
        self,
        assertions: Sequence[FuzzyAssertion],
        *,
        posterior_by_assertion: Mapping[str, float] | None = None,
        adaptive_ops: Sequence[TransactionOperation] = (),
        scope: Scope | None = None,
        author: str = "SGE_FuzzyCommitter",
    ) -> list[HCIRTransaction]:
        """Persist FuzzyAssertions and AdaptiveMembership ops without collapsing epistemic beliefs."""
        if not assertions and not adaptive_ops:
            return []
        eff_scope = self._effective_scope(scope)
        operations = self.build_fuzzy_assertion_operations(
            assertions,
            posterior_by_assertion=posterior_by_assertion,
            adaptive_ops=adaptive_ops,
            scope=eff_scope,
        )
        return self._commit_operations_in_batches(
            operations,
            author=author,
            tenant_id=eff_scope.tenant_id,
            tx_prefix="tx_fuzzy_batch",
            single_description=f"Fuzzy grounding assertions batch ({len(assertions)} assertions)",
            max_batch=200,
        )

    def commit_perception_batch(
        self,
        *,
        decisions: Sequence[tuple[GroundingDecision, GroundingClaim, BeliefState | None]] = (),
        fuzzy_assertions: Sequence[FuzzyAssertion] = (),
        concept_promotions: Sequence[tuple[ConceptPromotionProposal, GroundedConcept]] = (),
        posterior_by_assertion: Mapping[str, float] | None = None,
        adaptive_ops: Sequence[TransactionOperation] = (),
        scope: Scope | None = None,
        author: str = "SGE_PerceptionBatch",
    ) -> tuple[list[HCIRTransaction], list[GroundedConcept]]:
        """Coalesce claim decisions, fuzzy assertions, and concept promotions into one commit."""
        eff_scope = self._effective_scope(scope)
        dec_ops, _ = self.build_decision_operations(decisions, scope=eff_scope)
        promo_ops, promoted_concepts = self.build_concept_promotion_operations(
            concept_promotions, scope=eff_scope
        )
        fuzzy_ops = self.build_fuzzy_assertion_operations(
            fuzzy_assertions,
            posterior_by_assertion=posterior_by_assertion,
            adaptive_ops=adaptive_ops,
            scope=eff_scope,
        )

        # Merge operations with node ops ordered before edge ops and last-write-wins enrichment.
        node_map: dict[str, TransactionOperation] = {}
        edge_map: dict[str, TransactionOperation] = {}
        other_ops: list[TransactionOperation] = []
        for op in (*dec_ops, *promo_ops, *fuzzy_ops):
            if op.op == TransactionOp.UPSERT_NODE and op.node_id is not None:
                node_map[op.node_id] = op
            elif op.op == TransactionOp.UPSERT_EDGE and op.edge_id is not None:
                edge_map[op.edge_id] = op
            else:
                other_ops.append(op)

        operations = [*other_ops, *node_map.values(), *edge_map.values()]
        if not operations:
            return [], []

        committed_txs = self._commit_operations_in_batches(
            operations,
            author=author,
            tenant_id=eff_scope.tenant_id,
            tx_prefix="tx_sge_step",
            single_description=(
                f"Coalesced SGE step ({len(decisions)} claims, {len(fuzzy_assertions)} fuzzy, "
                f"{len(concept_promotions)} promotions)"
            ),
            max_batch=250,
        )
        if (
            promoted_concepts
            and committed_txs
            and all(tx.status == TransactionStatus.COMMITTED for tx in committed_txs)
        ):
            last_id = committed_txs[-1].id
            for concept in promoted_concepts:
                concept.transition_to(
                    ConceptLifecycle.CANONICAL,
                    reason=f"Committed to CognitiveGraph via batch tx {last_id}",
                )
        return committed_txs, promoted_concepts

    @staticmethod
    def _fuzzy_memberships_unchanged(
        prev_fm: object,
        memb_map: Mapping[str, FuzzyAssertion],
    ) -> bool:
        """Return True when all incoming entity fuzzy memberships match stored values."""
        if not isinstance(prev_fm, Mapping):
            return False
        for sem, fa in memb_map.items():
            prev_entry = prev_fm.get(sem)
            if not isinstance(prev_entry, Mapping):
                return False
            if prev_entry.get("model_version") != int(fa.model_version):
                return False
            prev_deg = prev_entry.get("degree", 0.0)
            if not isinstance(prev_deg, (int, float)):
                return False
            if abs(float(prev_deg) - float(fa.degree)) >= 0.05:
                return False
        return True

    @staticmethod
    def _map_predicate_to_edge_type(
        predicate: str | PredicateRef | LatentRelationRef,
    ) -> HCIREdgeType:
        """Maps semantic relational predicate strings to formal HCIREdgeTypes."""
        if isinstance(predicate, PredicateRef):
            name = predicate.name
        elif isinstance(predicate, LatentRelationRef):
            name = predicate.id
        else:
            name = str(predicate)
        pred = name.upper()
        if pred in ("IN", "INSIDE", "CONTAINED_IN", "LOCATED_IN"):
            return HCIREdgeType.LOCATED_IN
        elif pred in ("NEAR", "BESIDE", "CLOSE_TO", "LOCATED_NEAR"):
            return HCIREdgeType.NEAR
        elif pred in ("ON", "ABOVE", "ON_TOP_OF"):
            return HCIREdgeType.ABOVE
        elif pred in ("BELOW", "UNDER"):
            return HCIREdgeType.BELOW
        elif pred in ("TOUCHING", "CONTACT"):
            return HCIREdgeType.TOUCHING
        elif pred in ("OVERLAPPING",):
            return HCIREdgeType.OVERLAPPING
        elif pred in ("SAME_AS", "IDENTICAL"):
            return HCIREdgeType.SAME_AS
        elif pred in ("INSTANCE_OF", "TYPE_OF"):
            return HCIREdgeType.INSTANCE_OF
        return HCIREdgeType.CORRELATES_WITH

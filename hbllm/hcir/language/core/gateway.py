"""HCIR Gateway for A16.

Connects Language SemanticFrames to HCIR cognitive operations:
- Assertions -> Ingested as EvidenceNodes (Language is an evidence modality).
- Queries -> Evaluated against A13 World Model & A11 Epistemics, returning CognitiveEpistemicState.
- Commands -> Converted to GoalNode / Intent proposals for A12 Execution & Planning.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from hbllm.hcir.graph import (
    CognitiveGraph,
    EvidenceNode,
    GoalNode,
    GroundedConceptNode,
    HCIRNodeType,
    PhysicalEntityNode,
)
from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState, TruthState
from hbllm.hcir.language.core.semantic_frame import (
    GroundedSemanticFrame,
    ThematicRole,
)
from hbllm.hcir.nodes import HCIREdgeType

logger = logging.getLogger(__name__)

_SPATIAL_FAMILY_MAP: dict[str, str] = {
    "located_on": "on",
    "on": "on",
    "located_in": "in",
    "in": "in",
    "located_at": "at",
    "at": "at",
    "located_under": "under",
    "located_beneath": "under",
    "under": "under",
    "below": "under",
    "beneath": "under",
    "located_above": "above",
    "above": "above",
    "located_near": "near",
    "located_beside": "near",
    "near": "near",
    "beside": "near",
}
_SPATIAL_PREDICATES: frozenset[str] = frozenset(_SPATIAL_FAMILY_MAP.keys())


@lru_cache(maxsize=1)
def _standalone_cause_program() -> dict[str, Any]:
    """Use the shipped program when a standalone gateway has no seed tier."""
    from hbllm.hcir.seed.loader import load_core_priors_spec

    return next(
        s["bytecode_stream"]
        for s in load_core_priors_spec()["skills"]
        if s["id"] == "prior_query_cause"
    )


class HCIRGateway:
    """Bridges grounded linguistic frames with HCIR cognition.

    Usage::

        gateway = HCIRGateway(graph)
        # Assertions
        evidence_node = gateway.process_assertion(grounded_frame)

        # Queries
        epistemic_state = gateway.process_query(grounded_frame)

        # Commands
        goal_node = gateway.process_command(grounded_frame)
    """

    def __init__(
        self,
        graph: CognitiveGraph,
        workspace: Any | None = None,
        ontology_store: Any | None = None,
        tiered_workspace: Any | None = None,
    ) -> None:
        self._graph = graph
        if workspace is None:
            from hbllm.hcir.workspace import HCIRWorkspaceState

            workspace = HCIRWorkspaceState(graph=graph)
        self._workspace = workspace
        self._ontology_store = ontology_store
        self._tiered_workspace = tiered_workspace

    # ── Commit result checking ────────────────────────────────────────

    @staticmethod
    def _is_strict_workspace(ws: Any | None) -> bool:
        tm = getattr(ws, "transaction_manager", None) if ws is not None else None
        return bool(
            tm is not None
            and (
                getattr(tm, "_require_context", False) is True
                or getattr(tm, "_require_envelope", False) is True
            )
        )

    @staticmethod
    def _check_commit(tx: Any, *, persistent: bool, strict: bool = False) -> None:
        """Surface durable-commit failures and strict policy denials."""
        if getattr(tx, "is_committed", False):
            return
        reason = str(getattr(tx, "rejection_reason", None) or "transaction rejected")
        low = reason.lower()
        policy_denied = strict or any(
            tok in low
            for tok in ("policy", "envelope", "context", "principal", "authority", "tenant")
        )
        if persistent or policy_denied:
            from hbllm.hcir.kernel.contracts import HCIRPersistenceError

            raise HCIRPersistenceError(str(getattr(tx, "id", "") or ""), reason)
        logger.warning("HCIRGateway: working-tier commit rejected: %s", reason)

    def _persistent_commit(
        self,
        p_ws: Any,
        ops: list[Any],
        *,
        grant: Any = None,
        turn_context: Any | None = None,
    ) -> Any:
        """Commit to a persistent-tier workspace, raising ``HCIRPersistenceError`` on failure."""
        from hbllm.hcir.kernel.contracts import HCIRPersistenceError
        from hbllm.hcir.language.core.turn_context import commit_language_operations

        try:
            tx = commit_language_operations(
                p_ws,
                ops,
                turn_context=turn_context,
                author="hcir_language_gateway",
                capability_name="language.persistent_write",
                grant=grant,
            )
        except HCIRPersistenceError:
            raise
        except Exception as exc:
            raise HCIRPersistenceError("", f"persistent commit raised: {exc}") from exc
        self._check_commit(tx, persistent=True, strict=self._is_strict_workspace(p_ws))
        return tx

    def _commit_node(
        self,
        node: EvidenceNode | GoalNode,
        *,
        turn_context: Any | None = None,
    ) -> None:
        from hbllm.hcir.kernel.contracts import HCIRPersistenceError
        from hbllm.hcir.language.core.turn_context import commit_language_operations
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
        from hbllm.hcir.types import Scope

        tenant_id = (
            (turn_context.tenant_id if turn_context is not None else None)
            or getattr(self._workspace, "tenant_id", None)
            or "default"
        )
        node_to_commit = node
        if getattr(getattr(node, "scope", None), "tenant_id", "default") != tenant_id:
            node_to_commit = node.model_copy(update={"scope": Scope(tenant_id=tenant_id)})

        cap = "language.command" if isinstance(node_to_commit, GoalNode) else "language.assert"
        try:
            tx = commit_language_operations(
                self._workspace,
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=node_to_commit.id,
                        node_data=node_to_commit.model_dump(),
                    )
                ],
                turn_context=turn_context,
                author="hcir_language_gateway",
                capability_name=cap,
                tenant_id=tenant_id,
            )
        except HCIRPersistenceError:
            raise
        except Exception as exc:
            raise HCIRPersistenceError("", f"evidence commit raised: {exc}") from exc
        self._check_commit(
            tx,
            persistent=False,
            strict=self._is_strict_workspace(self._workspace),
        )

    # ── Assertion: Language as Evidence ───────────────────────────────

    def process_assertion(
        self,
        grounded: GroundedSemanticFrame,
        speaker: str = "human",
        *,
        turn_context: Any | None = None,
    ) -> EvidenceNode:
        """Ingest a linguistic assertion atomically into HCIR working and conceptual state.

        Language does NOT directly mutate truth; it is treated as a perception
        modality with explicit linguistic provenance and atomic transactions.
        """
        from hbllm.hcir.graph import HCIREdge
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
        from hbllm.hcir.types import Scope

        frame = grounded.frame
        subject_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
        is_negated = not getattr(frame.metadata, "polarity", True)
        is_spatial_pred = (frame.predicate or "").startswith("located_") or frame.predicate in (
            "below",
            "above",
            "near",
            "is_property",
        )
        object_ref = (
            (frame.get_role(ThematicRole.LOCATION) or frame.get_role(ThematicRole.PATIENT))
            if is_spatial_pred
            else (frame.get_role(ThematicRole.PATIENT) or frame.get_role(ThematicRole.LOCATION))
        )

        subject_name: str = (
            subject_ref.concept_name if (subject_ref and subject_ref.concept_name) else "entity"
        )
        target_entity_id = grounded.grounded_entities.get(
            ThematicRole.THEME
        ) or grounded.grounded_entities.get(ThematicRole.AGENT)
        location_entity_id = grounded.grounded_entities.get(
            ThematicRole.LOCATION
        ) or grounded.grounded_entities.get(ThematicRole.PATIENT)
        if location_entity_id == target_entity_id:
            location_entity_id = None

        obj_desc = ""
        if object_ref:
            if object_ref.concept_name:
                obj_desc = object_ref.concept_name
            elif object_ref.properties:
                obj_desc = "_".join(f"{k}_{v}" for k, v in sorted(object_ref.properties.items()))

        tenant_id = getattr(self._workspace, "tenant_id", None) or "default"
        claim_str = f"{subject_name} {frame.predicate} {obj_desc}".strip()
        tags = [
            "language_evidence",
            frame.metadata.language,
            speaker,
            frame.predicate,
            subject_name,
        ]
        if is_negated:
            tags.append("negated")
        evidence = EvidenceNode(
            claim_id=claim_str,
            methodology=f"language_assertion:{frame.metadata.language}:{claim_str}",
            confidence=0.85,
            source_uri=f"language://{frame.metadata.language}/{speaker}/{frame.metadata.utterance_id}",
            tags=tags,
            scope=Scope(tenant_id=tenant_id),
        )

        working_ops: list[TransactionOperation] = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=evidence.id,
                node_data=evidence.model_dump(),
            )
        ]

        # Collect staged entities (from pure grounding) + isolate subject vs object properties
        staged_by_id: dict[str, PhysicalEntityNode] = {
            ent.id: ent.model_copy(deep=True)
            for ent in (grounded.staged_entity_nodes or {}).values()
            if isinstance(ent, PhysicalEntityNode)
        }
        updated_entities: dict[str, PhysicalEntityNode] = dict(staged_by_id)

        def _get_mutable_entity(eid: str | None) -> PhysicalEntityNode | None:
            if not eid:
                return None
            if eid in updated_entities:
                return updated_entities[eid]
            existing = self._graph.get_node(eid)
            if isinstance(existing, PhysicalEntityNode):
                copy = existing.model_copy(deep=True)
                updated_entities[eid] = copy
                return copy
            return None

        target_ent = _get_mutable_entity(target_entity_id)
        if target_ent is not None:
            t_dict = (
                target_ent.properties
                if hasattr(target_ent, "properties") and isinstance(target_ent.properties, dict)
                else target_ent.observed_properties
            )
            # Clear positive properties copied prematurely onto staged entity when negated
            if (
                is_negated
                and frame.predicate == "is_property"
                and object_ref
                and object_ref.properties
            ):
                neg_map = t_dict.get("negated_properties")
                if not isinstance(neg_map, dict):
                    neg_map = {}
                for pk, pv in object_ref.properties.items():
                    pv_low = str(pv).lower()
                    if str(t_dict.get(pk, "")).lower() == pv_low:
                        t_dict.pop(pk, None)
                    existing_neg = list(neg_map.get(pk, []))
                    if pv_low not in [str(x).lower() for x in existing_neg]:
                        existing_neg.append(str(pv))
                    neg_map[pk] = existing_neg
                t_dict["negated_properties"] = neg_map
            else:
                if subject_ref and subject_ref.properties:
                    t_dict.update(subject_ref.properties)
                # Apply object_ref.properties to subject ONLY when the assertion is a subject property predication
                if (
                    frame.predicate == "is_property"
                    and location_entity_id is None
                    and object_ref
                    and object_ref.properties
                ):
                    t_dict.update(object_ref.properties)

        loc_ent = _get_mutable_entity(location_entity_id)
        if loc_ent is not None and object_ref and object_ref.properties and not is_negated:
            l_dict = (
                loc_ent.properties
                if hasattr(loc_ent, "properties") and isinstance(loc_ent.properties, dict)
                else loc_ent.observed_properties
            )
            l_dict.update(object_ref.properties)

        for ent_id, ent_node in updated_entities.items():
            if getattr(getattr(ent_node, "scope", None), "tenant_id", "default") != tenant_id:
                ent_node = ent_node.model_copy(update={"scope": Scope(tenant_id=tenant_id)})
            working_ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=ent_id,
                    node_data=ent_node.model_dump(),
                )
            )

        # Stage spatial edge creation / retraction with explicit polarity handling
        if target_entity_id and location_entity_id and target_entity_id != location_entity_id:
            predicate = frame.predicate or "located_on"
            edge_type = self._predicate_to_edge_type(predicate)
            if edge_type is not None:
                pred_family = _SPATIAL_FAMILY_MAP.get(predicate.lower(), predicate.lower())
                if is_negated:
                    for existing_e in list(self._graph.edges_from(target_entity_id)):
                        if location_entity_id not in existing_e.targets:
                            continue
                        ex_type = getattr(
                            existing_e.edge_type, "value", str(existing_e.edge_type)
                        ).lower()
                        ex_rel = str(
                            existing_e.properties.get("predicate")
                            or existing_e.properties.get("relation")
                            or ex_type
                        ).lower()
                        if (
                            _SPATIAL_FAMILY_MAP.get(ex_rel, ex_rel) == pred_family
                            or existing_e.edge_type == edge_type
                        ):
                            working_ops.append(
                                TransactionOperation(
                                    op=TransactionOp.REMOVE_EDGE,
                                    edge_id=existing_e.id,
                                )
                            )
                    contra_edge = HCIREdge(
                        edge_type=HCIREdgeType.CONTRADICTS,
                        sources=[target_entity_id],
                        targets=[location_entity_id],
                        properties={
                            "predicate": f"not_{predicate}",
                            "relation": f"not_{predicate}",
                            "polarity": False,
                            "speaker": speaker,
                        },
                    )
                    working_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE,
                            edge_id=contra_edge.id,
                            edge_data=contra_edge.model_dump(),
                        )
                    )
                else:
                    for existing_e in list(self._graph.edges_from(target_entity_id)):
                        if location_entity_id not in existing_e.targets:
                            continue
                        if getattr(existing_e, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                            ex_rel = str(
                                existing_e.properties.get("predicate")
                                or existing_e.properties.get("relation")
                                or ""
                            ).lower()
                            if not ex_rel or ex_rel in (f"not_{predicate}", predicate):
                                working_ops.append(
                                    TransactionOperation(
                                        op=TransactionOp.REMOVE_EDGE,
                                        edge_id=existing_e.id,
                                    )
                                )
                    edge = HCIREdge(
                        edge_type=edge_type,
                        sources=[target_entity_id],
                        targets=[location_entity_id],
                        properties={
                            "predicate": predicate,
                            "relation": predicate,
                            "polarity": True,
                            "speaker": speaker,
                        },
                    )
                    existing_edges = {e.id for e in self._graph.edges_from(target_entity_id)}
                    if edge.id not in existing_edges:
                        working_ops.append(
                            TransactionOperation(
                                op=TransactionOp.UPSERT_EDGE,
                                edge_id=edge.id,
                                edge_data=edge.model_dump(),
                            )
                        )

        from hbllm.hcir.kernel.contracts import HCIRPersistenceError
        from hbllm.hcir.language.core.turn_context import commit_language_operations

        def _commit_working_tier(*, require_strict: bool = False) -> None:
            try:
                tx = commit_language_operations(
                    self._workspace,
                    working_ops,
                    turn_context=turn_context,
                    author="hcir_language_gateway",
                    capability_name="language.assert",
                    tenant_id=tenant_id,
                )
            except HCIRPersistenceError:
                raise
            except Exception as exc:
                raise HCIRPersistenceError("", f"assertion atomic commit raised: {exc}") from exc
            self._check_commit(
                tx,
                persistent=False,
                strict=require_strict or self._is_strict_workspace(self._workspace),
            )
            logger.debug(
                "HCIRGateway: Atomically ingested language assertion as EvidenceNode %s (%s)",
                evidence.id,
                evidence.methodology,
            )

        # Also materialize conceptual, property, causal, dependency & SVO relations into persistent tier
        is_spatial_only = frame.predicate in (
            "located_on",
            "located_in",
            "located_at",
            "located_inside",
            "located_within",
            "located_under",
            "located_beneath",
            "located_above",
            "located_near",
            "located_beside",
            "below",
            "above",
            "near",
        )
        loc_or_inst_ref = (
            frame.get_role(ThematicRole.LOCATION)
            or frame.get_role(ThematicRole.DESTINATION)
            or frame.get_role(ThematicRole.INSTRUMENT)
        )
        effective_obj = obj_desc
        if not effective_obj and loc_or_inst_ref and loc_or_inst_ref.concept_name:
            effective_obj = loc_or_inst_ref.concept_name

        concept_rel = (
            "has_property" if frame.predicate == "is_property" else (frame.predicate or "")
        )
        persistent_comp_ws: Any | None = None
        persistent_comp_grant: Any | None = None
        pre_p_nodes: dict[str, Any] = {}
        pre_p_edges: dict[str, Any] = {}
        pre_p_node_ids: set[str] = set()
        pre_p_edge_ids: set[str] = set()
        if (
            concept_rel
            and not is_spatial_only
            and subject_name
            and effective_obj
            and self._tiered_workspace is not None
        ):
            p_ws = getattr(self._tiered_workspace, "persistent", None) or self._workspace
            p_graph_snap = getattr(p_ws, "graph", None)
            if p_ws is not None and p_ws is not self._workspace and p_graph_snap is not None:
                persistent_comp_ws = p_ws
                persistent_comp_grant = getattr(self._tiered_workspace, "system_grant", None)
                pre_p_node_ids = set(getattr(p_graph_snap, "nodes", {}).keys())
                pre_p_edge_ids = set(getattr(p_graph_snap, "edges", {}).keys())
                pre_p_nodes = {
                    nid: n.model_copy(deep=True)
                    for nid, n in getattr(p_graph_snap, "nodes", {}).items()
                    if subject_name.lower().replace(" ", "_") in nid
                    or effective_obj.lower().replace(" ", "_") in nid
                }
                pre_p_edges = {
                    eid: e.model_copy(deep=True)
                    for eid, e in getattr(p_graph_snap, "edges", {}).items()
                }
            try:
                if p_ws is not None and hasattr(p_ws, "commit_operations"):
                    grant = self._tiered_workspace.system_grant
                    raw_sent = getattr(frame.metadata, "raw_text", "") or claim_str
                    is_negated = not getattr(frame.metadata, "polarity", True)
                    from hbllm.hcir.language.english.morphology import singularize_noun
                    from hbllm.hcir.language.reading_curriculum import _extract_np_modifiers

                    s_raw_clean = subject_name.lower().replace(" ", "_")
                    subj_raw_surface = (getattr(subject_ref, "raw_text", "") or "").strip()
                    is_proper_s_name = bool(
                        subj_raw_surface
                        and subj_raw_surface[0].isupper()
                        and not subj_raw_surface.lower().startswith(("a ", "an ", "the "))
                        and s_raw_clean.endswith(("as", "os"))
                    )
                    s_clean = s_raw_clean if is_proper_s_name else singularize_noun(s_raw_clean)
                    o_raw_clean = effective_obj.lower().replace(" ", "_")
                    o_clean = (
                        o_raw_clean
                        if concept_rel == "has_property"
                        else singularize_noun(o_raw_clean)
                    )

                    mod_pairs: list[tuple[str, str]] = []
                    if concept_rel == "is_a" and object_ref and object_ref.raw_text:
                        mod_pairs.extend(_extract_np_modifiers(object_ref.raw_text))
                    if concept_rel != "has_property":
                        for extra_ref in (
                            frame.get_role(ThematicRole.LOCATION),
                            frame.get_role(ThematicRole.DESTINATION),
                            frame.get_role(ThematicRole.INSTRUMENT),
                        ):
                            if extra_ref and extra_ref.concept_name:
                                prep = str(extra_ref.properties.get("prep", "")).strip().lower()
                                tgt_c = singularize_noun(
                                    extra_ref.concept_name.lower().replace(" ", "_")
                                )
                                if prep and tgt_c:
                                    mod_pairs.append((prep, tgt_c))

                    from hbllm.hcir.transactions import TransactionOp, TransactionOperation

                    if not is_negated:
                        # Retract any prior contradiction edges or negative beliefs for clean belief revision
                        p_graph = getattr(p_ws, "graph", None)
                        if p_graph is not None:
                            src_id = f"t4_concept_{s_clean}"
                            dst_id = f"t4_concept_{o_clean}"
                            retract_ops: list[TransactionOperation] = []
                            foreign_neg = False
                            for edge in list(p_graph.edges_from(src_id)):
                                if any(t == dst_id for t in edge.targets):
                                    rel = str(edge.properties.get("relation", "")).lower()
                                    etype = getattr(
                                        edge.edge_type, "value", str(edge.edge_type)
                                    ).lower()
                                    ed_spk = str(edge.properties.get("speaker", "") or "")
                                    if etype == "contradicts" and ed_spk not in ("", speaker):
                                        foreign_neg = True
                                        continue
                                    if (
                                        etype == "contradicts"
                                        or rel == f"not_{concept_rel}"
                                        or rel == concept_rel
                                    ):
                                        retract_ops.append(
                                            TransactionOperation(
                                                op=TransactionOp.REMOVE_EDGE,
                                                edge_id=edge.id,
                                            )
                                        )
                            # Also check reverse edges for contradiction
                            for edge in list(p_graph.edges_from(dst_id)):
                                if any(t == src_id for t in edge.targets):
                                    etype = getattr(
                                        edge.edge_type, "value", str(edge.edge_type)
                                    ).lower()
                                    ed_spk = str(edge.properties.get("speaker", "") or "")
                                    if etype == "contradicts" and ed_spk not in ("", speaker):
                                        foreign_neg = True
                                        continue
                                    if etype == "contradicts":
                                        retract_ops.append(
                                            TransactionOperation(
                                                op=TransactionOp.REMOVE_EDGE,
                                                edge_id=edge.id,
                                            )
                                        )
                            for c_eid in (
                                f"t4_contradicts_{src_id}__{dst_id}",
                                f"t4_contradicts_{src_id}__{dst_id}__not_{concept_rel}",
                            ):
                                c_edge = (
                                    p_graph.get_edge(c_eid)
                                    if getattr(p_graph, "get_edge", None)
                                    else None
                                )
                                if c_edge is not None and str(
                                    c_edge.properties.get("speaker", "") or ""
                                ) in ("", speaker):
                                    retract_ops.append(
                                        TransactionOperation(
                                            op=TransactionOp.REMOVE_EDGE,
                                            edge_id=c_eid,
                                        )
                                    )
                            neg_b_id = f"t4_belief_{s_clean}_not_{concept_rel}_{o_clean}"
                            if p_graph.get_node(neg_b_id) is not None and not foreign_neg:
                                retract_ops.append(
                                    TransactionOperation(
                                        op=TransactionOp.REMOVE_NODE,
                                        node_id=neg_b_id,
                                    )
                                )
                            if retract_ops:
                                self._persistent_commit(
                                    p_ws, retract_ops, grant=grant, turn_context=turn_context
                                )

                        from hbllm.hcir.language.reading_curriculum import (
                            ExtractedProposition,
                            commit_propositions,
                        )

                        props_to_commit = [
                            ExtractedProposition(
                                subject=s_clean,
                                relation=concept_rel,
                                obj=o_clean,
                                source_file="dialogue_assertion",
                                sentence=raw_sent,
                                polarity=True,
                                modifiers=tuple(mod_pairs),
                            )
                        ]
                        inf_verb = (
                            str(object_ref.properties.get("infinitive_verb", "")).strip().lower()
                            if object_ref and object_ref.properties
                            else ""
                        )
                        if inf_verb and concept_rel == "causes":
                            props_to_commit.append(
                                ExtractedProposition(
                                    subject=s_clean,
                                    relation="causes",
                                    obj=f"{o_clean}_{inf_verb}",
                                    source_file="dialogue_assertion",
                                    sentence=raw_sent,
                                )
                            )
                            props_to_commit.append(
                                ExtractedProposition(
                                    subject=s_clean,
                                    relation="causes",
                                    obj=inf_verb,
                                    source_file="dialogue_assertion",
                                    sentence=raw_sent,
                                )
                            )

                        try:
                            commit_propositions(
                                props_to_commit,
                                p_ws,
                                ontology_store=self._ontology_store,
                                grant=grant,
                                author="hcir_language_gateway",
                                strict=True,
                            )
                        except HCIRPersistenceError:
                            raise
                        except Exception as exc:
                            raise HCIRPersistenceError(
                                "", f"proposition commit failed: {exc}"
                            ) from exc
                    else:
                        from hbllm.hcir.graph import BeliefNode, ConceptNode

                        src_id = f"t4_concept_{s_clean}"
                        dst_id = f"t4_concept_{o_clean}"
                        tx_ops: list[TransactionOperation] = []

                        # Ensure concept nodes exist (without erasing existing definitions)
                        p_graph = getattr(p_ws, "graph", None)
                        for term, cid in ((s_clean, src_id), (o_clean, dst_id)):
                            display = term.replace("_", " ")
                            existing_n = p_graph.get_node(cid) if p_graph is not None else None
                            existing_def = (
                                getattr(existing_n, "definition", None)
                                if existing_n is not None
                                else None
                            )
                            if existing_def:
                                continue
                            cnode = ConceptNode(
                                id=cid,
                                label=display,
                                domain="dialogue_negation",
                                tags=["t4_negation", display],
                            )
                            tx_ops.append(
                                TransactionOperation(
                                    op=TransactionOp.UPSERT_NODE,
                                    node_id=cnode.id,
                                    node_data=cnode.model_dump(),
                                )
                            )

                        # Retract existing positive edges between src_id and dst_id, but never
                        # another speaker's assertion and never a different predicate.
                        foreign_pos = self._has_foreign_positive_evidence(
                            subject_name, frame.predicate or "", obj_desc, speaker
                        )
                        if p_graph is not None and not foreign_pos:
                            for edge in list(p_graph.edges_from(src_id)):
                                if any(t == dst_id for t in edge.targets):
                                    rel = str(edge.properties.get("relation", "")).lower()
                                    etype = getattr(
                                        edge.edge_type, "value", str(edge.edge_type)
                                    ).lower()
                                    mapped = self._predicate_to_edge_type(concept_rel)
                                    mapped_val = (
                                        getattr(mapped, "value", "").lower() if mapped else ""
                                    )
                                    if (rel and rel == concept_rel) or (
                                        not rel and mapped_val and etype == mapped_val
                                    ):
                                        tx_ops.append(
                                            TransactionOperation(
                                                op=TransactionOp.REMOVE_EDGE,
                                                edge_id=edge.id,
                                            )
                                        )

                        # Retract existing positive belief node if any (same-speaker revision only)
                        belief_id = f"t4_belief_{s_clean}_{concept_rel}_{o_clean}"
                        if (
                            p_graph is not None
                            and not foreign_pos
                            and p_graph.get_node(belief_id) is not None
                        ):
                            tx_ops.append(
                                TransactionOperation(
                                    op=TransactionOp.REMOVE_NODE,
                                    node_id=belief_id,
                                )
                            )

                        # Commit speaker-attributed contradiction edge
                        edge_id = (
                            f"t4_contradicts_{src_id}__{dst_id}__{speaker}"
                            if foreign_pos
                            else f"t4_contradicts_{src_id}__{dst_id}"
                        )
                        contra_edge = HCIREdge(
                            id=edge_id,
                            edge_type=HCIREdgeType.CONTRADICTS,
                            sources=[src_id],
                            targets=[dst_id],
                            weight=1.0,
                            properties={
                                "relation": f"not_{concept_rel}",
                                "polarity": False,
                                "source_file": "dialogue_assertion",
                                "sentence": raw_sent,
                                "speaker": speaker,
                            },
                        )
                        tx_ops.append(
                            TransactionOperation(
                                op=TransactionOp.UPSERT_EDGE,
                                edge=contra_edge,
                            )
                        )

                        # Commit negative belief node
                        bnode = BeliefNode(
                            id=f"t4_belief_{s_clean}_not_{concept_rel}_{o_clean}",
                            statement=f"{s_clean.replace('_', ' ')} not_{concept_rel} {o_clean.replace('_', ' ')}",
                            confidence=0.98,
                            tags=["t4_negation", f"not_{concept_rel}"],
                            properties={"sentence": raw_sent},
                        )
                        tx_ops.append(
                            TransactionOperation(
                                op=TransactionOp.UPSERT_NODE,
                                node_id=bnode.id,
                                node_data=bnode.model_dump(),
                            )
                        )

                        self._persistent_commit(
                            p_ws, tx_ops, grant=grant, turn_context=turn_context
                        )
            except HCIRPersistenceError:
                raise
            except Exception as exc:
                raise HCIRPersistenceError(
                    "", f"conceptual persistent commit failed: {exc}"
                ) from exc

        # Cross-tier saga: working tier commits only AFTER persistent tier accepted;
        # if working tier rejects or raises, compensate persistent tier back cleanly.
        try:
            _commit_working_tier(require_strict=persistent_comp_ws is not None)
        except HCIRPersistenceError:
            if persistent_comp_ws is not None:
                p_graph_cur = getattr(persistent_comp_ws, "graph", None)
                if p_graph_cur is not None:
                    from hbllm.hcir.transactions import TransactionOp, TransactionOperation

                    comp_ops: list[TransactionOperation] = []
                    cur_node_ids = set(getattr(p_graph_cur, "nodes", {}).keys())
                    cur_edge_ids = set(getattr(p_graph_cur, "edges", {}).keys())
                    for added_eid in cur_edge_ids - pre_p_edge_ids:
                        comp_ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=added_eid)
                        )
                    for removed_eid in pre_p_edge_ids - cur_edge_ids:
                        if removed_eid in pre_p_edges:
                            comp_ops.append(
                                TransactionOperation(
                                    op=TransactionOp.UPSERT_EDGE,
                                    edge=pre_p_edges[removed_eid],
                                )
                            )
                    for added_nid in cur_node_ids - pre_p_node_ids:
                        comp_ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=added_nid)
                        )
                    for orig_nid, orig_node in pre_p_nodes.items():
                        cur_n = p_graph_cur.get_node(orig_nid)
                        if cur_n is None or cur_n.model_dump() != orig_node.model_dump():
                            comp_ops.append(
                                TransactionOperation(
                                    op=TransactionOp.UPSERT_NODE,
                                    node_id=orig_nid,
                                    node_data=orig_node.model_dump(),
                                )
                            )
                    if comp_ops:
                        try:
                            self._persistent_commit(
                                persistent_comp_ws,
                                comp_ops,
                                grant=persistent_comp_grant,
                                turn_context=turn_context,
                            )
                        except Exception as comp_exc:
                            logger.error(
                                "HCIRGateway: persistent compensation failed: %s", comp_exc
                            )
            raise
        return evidence

    # ── Compositional MeaningIR Lowering (ADR 0019 / Work Package B) ──

    def process_meaning_ir(
        self,
        meaning: Any,
        *,
        turn_context: Any | None = None,
    ) -> tuple[str, Any, str | None]:
        """Lower a compositional MeaningIR into typed HCIR evidence/queries safely.

        Never executes commands embedded in ConditionalClause, QuotationAttribution,
        or non-executable InstructionPlanIR (Meaning != Permission).
        Returns ``(response_text, epistemic_state, committed_node_id)``.
        """
        from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState
        from hbllm.hcir.language.core.meaning_ir import (
            ComparisonSpec,
            CompoundClause,
            ConditionalClause,
            ConditionalKind,
            IllocutionaryAct,
            InstructionPlanIR,
            PropositionIR,
            QuantifierKind,
            QuestionSpec,
            QuotationAttribution,
        )

        root = meaning.root
        speaker = turn_context.speaker_id if turn_context is not None else "human"
        digest = meaning.canonical_digest()

        def _commit_ev(
            claim_text: str,
            tags: list[str],
            props: dict[str, Any],
        ) -> str:
            from hbllm.hcir.types import Scope

            tenant_id = getattr(self._workspace, "tenant_id", None) or "default"
            ev = EvidenceNode(
                claim_id=claim_text,
                methodology=f"meaning_ir:{meaning.language}:{claim_text[:80]}",
                confidence=float(meaning.confidence),
                source_uri=f"language://{meaning.language}/{speaker}/{meaning.meaning_id}",
                tags=["language_evidence", meaning.language, speaker, *tags],
                scope=Scope(tenant_id=tenant_id),
                properties={
                    "meaning_digest": digest,
                    "schema_version": meaning.schema_version,
                    "raw_text": meaning.raw_text,
                    **props,
                },
            )
            self._commit_node(ev, turn_context=turn_context)
            return ev.id

        if isinstance(root, ComparisonSpec) or (
            isinstance(root, QuestionSpec) and isinstance(root.body, ComparisonSpec)
        ):
            cmp_node = root if isinstance(root, ComparisonSpec) else root.body
            assert isinstance(cmp_node, ComparisonSpec)
            is_q = isinstance(root, QuestionSpec)
            # Strict read-only comparison: zero graph mutations!
            l_name = (
                (cmp_node.left_ref.concept_name or cmp_node.left_ref.raw_text or "").strip().lower()
            )
            r_name = (
                (cmp_node.right_ref.concept_name or cmp_node.right_ref.raw_text or "")
                .strip()
                .lower()
                if cmp_node.right_ref
                else ""
            )
            matches_left = [
                getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))
                for n in self._graph.nodes.values()
                if l_name
                and l_name
                in str(
                    getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))
                ).lower()
                and (not is_q or cmp_node.dimension in str(getattr(n, "claim_id", "")).lower())
            ]
            matches_right = [
                getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))
                for n in self._graph.nodes.values()
                if r_name
                and r_name
                in str(
                    getattr(n, "claim_id", getattr(n, "statement", getattr(n, "label", "")))
                ).lower()
                and (not is_q or cmp_node.dimension in str(getattr(n, "claim_id", "")).lower())
            ]
            has_evidence = (
                bool(matches_left and matches_right)
                if is_q
                else bool(matches_left or matches_right)
            )
            if has_evidence:
                l_desc = matches_left[0] if matches_left else f"no recorded details for {l_name}"
                r_desc = matches_right[0] if matches_right else f"no recorded details for {r_name}"
                resp = f"Read-only comparison ({l_name} vs {r_name}): {l_desc}; {r_desc}."
            elif is_q:
                resp = (
                    f"I do not have enough evidence to determine whether '{l_name}' is "
                    f"{cmp_node.dimension} than '{r_name}'."
                )
            else:
                resp = (
                    f"I do not have sufficient stored details to compare "
                    f"'{l_name or 'item_1'}' and '{r_name or 'item_2'}' (read-only)."
                )
            ep = CognitiveEpistemicState(
                target_predicate="comparison",
                target_subject=f"{l_name} vs {r_name}".strip(),
                confidence=0.88 if has_evidence else 0.15,
                uncertainty=0.12 if has_evidence else 0.85,
                support_count=len(matches_left) + len(matches_right),
                is_known=has_evidence,
                provenance="read_only_meaning_ir_compare",
            )
            return resp, ep, None

        if isinstance(root, QuotationAttribution):
            spk = (root.speaker_ref.concept_name or root.speaker_ref.raw_text or speaker).strip()
            ev_id = _commit_ev(
                meaning.raw_text.strip(),
                ["reported_speech", f"speaker:{spk}"],
                {
                    "illocutionary_act": IllocutionaryAct.QUOTATION.value,
                    "reported_speaker": spk,
                    "reporting_verb": root.reporting_verb,
                    "is_executable": False,
                },
            )
            ep = CognitiveEpistemicState(
                target_predicate=f"reported:{root.reporting_verb}",
                target_subject=spk,
                confidence=0.80,
                uncertainty=0.20,
                support_count=1,
                is_known=True,
                provenance="reported_attribution",
            )
            return f"Noted that {meaning.raw_text.strip().rstrip('.')}.", ep, ev_id

        if isinstance(root, ConditionalClause):
            is_hyp = root.kind in (ConditionalKind.IF, ConditionalKind.UNLESS)
            ev_id = _commit_ev(
                meaning.raw_text.strip(),
                ["conditional_rule" if is_hyp else f"discourse:{root.kind.value}"],
                {
                    "conditional_kind": root.kind.value,
                    "is_executable": False,
                    "illocutionary_act": meaning.illocutionary_act.value,
                },
            )
            ep = CognitiveEpistemicState(
                target_predicate=f"conditional:{root.kind.value}",
                target_subject=meaning.raw_text.strip(),
                confidence=0.85,
                uncertainty=0.15,
                support_count=1,
                is_known=True,
                provenance="conditional_meaning_ir",
            )
            msg = (
                "Understood conditional rule (stored without executing consequent)."
                if is_hyp
                else "Understood."
            )
            return msg, ep, ev_id

        if isinstance(root, PropositionIR):
            theme = root.get_role("theme") or root.get_role("agent")
            subj_name = theme.concept_name if theme and theme.concept_name else "entity"
            q_kind = (
                theme.quantifier.kind.value
                if theme and theme.quantifier
                else QuantifierKind.NONE.value
            )
            exc = theme.quantifier.exception_concept if theme and theme.quantifier else None
            ev_id = _commit_ev(
                meaning.raw_text.strip(),
                ["quantified" if q_kind != "none" else "compositional_prop"],
                {
                    "predicate": root.predicate,
                    "quantifier_kind": q_kind,
                    "exception_concept": exc or "",
                    "polarity": root.polarity,
                    "constraints": [c.description for c in root.constraints],
                },
            )
            ep = CognitiveEpistemicState(
                target_predicate=root.predicate,
                target_subject=subj_name,
                confidence=0.92,
                uncertainty=0.08,
                support_count=1,
                is_known=True,
                provenance="compositional_proposition",
            )
            return "Understood.", ep, ev_id

        if isinstance(root, CompoundClause):
            ev_id = _commit_ev(
                meaning.raw_text.strip(),
                ["compound_clause", f"op:{root.operator.value}"],
                {"operator": root.operator.value, "operand_count": len(root.operands)},
            )
            ep = CognitiveEpistemicState(
                target_predicate=f"compound:{root.operator.value}",
                target_subject="compound_proposition",
                confidence=0.90,
                uncertainty=0.10,
                support_count=max(1, len(root.operands)),
                is_known=True,
                provenance="compositional_compound",
            )
            return "Understood.", ep, ev_id

        if isinstance(root, InstructionPlanIR):
            if not root.is_executable or any(c.negated_side_effect for c in root.constraints):
                ep = CognitiveEpistemicState(
                    target_predicate=root.action_predicate,
                    target_subject=(
                        (root.target_specs[0].concept_name or "") if root.target_specs else ""
                    ),
                    confidence=0.90,
                    uncertainty=0.10,
                    support_count=1,
                    is_known=True,
                    provenance="constrained_instruction",
                )
                return (
                    f"Cannot execute mutating action '{root.action_predicate}' under non-executing/read-only constraint.",
                    ep,
                    None,
                )

        raise ValueError(f"Unsupported compositional MeaningNode: {type(root).__name__}")

    # ── Query: Epistemic State Resolution ─────────────────────────────

    def _has_foreign_positive_evidence(
        self, subject: str, predicate: str, obj: str, speaker: str
    ) -> bool:
        """True if a DIFFERENT speaker previously asserted the same positive claim."""
        claim = f"{subject} {predicate} {obj}".strip()
        graphs: list[Any] = [self._graph]
        tw = self._tiered_workspace
        if tw is not None:
            for tier in ("working_state", "persistent"):
                g = getattr(getattr(tw, tier, None), "graph", None)
                if g is not None and g not in graphs:
                    graphs.append(g)
        for g in graphs:
            for node in g.nodes_by_type(HCIRNodeType.EVIDENCE):
                if getattr(node, "claim_id", "") != claim:
                    continue
                tags = list(getattr(node, "tags", []) or [])
                if "negated" in tags or "language_evidence" not in tags:
                    continue
                if speaker not in tags:
                    return True
        return False

    # ── Query: Epistemic State Resolution ─────────────────────────────

    def process_query(self, grounded: GroundedSemanticFrame) -> CognitiveEpistemicState:
        """Query HCIR world model and epistemics for a grounded question."""
        frame = grounded.frame

        # 0. Specialized query routing
        if frame.query_target == "verification":
            return self._process_verification_query(grounded)
        elif frame.query_target == "cause":
            return self._process_cause_query(grounded)
        elif frame.query_target in ("procedure", "requirement") or frame.predicate == "requires":
            return self._process_requirement_query(grounded)
        elif frame.query_target in ("enables", "enable") or frame.predicate == "enables":
            return self._process_enable_query(grounded)
        elif frame.query_target == "identity":
            return self._process_identity_query(grounded)
        elif frame.query_target == "svo_object":
            return self._process_svo_object_query(grounded)
        elif frame.query_target == "svo_location":
            return self._process_svo_location_query(grounded)
        elif frame.query_target == "svo_subject":
            return self._process_svo_subject_query(grounded)

        target_role = (
            ThematicRole.THEME
            if frame.get_role(ThematicRole.THEME) is not None
            else (
                ThematicRole.AGENT
                if frame.get_role(ThematicRole.AGENT) is not None
                else (
                    ThematicRole.THEME
                    if ThematicRole.THEME in grounded.grounded_entities
                    else ThematicRole.AGENT
                )
            )
        )
        entity_id = grounded.grounded_entities.get(target_role)

        subject_ref = frame.get_role(target_role)
        subject_name: str = (
            subject_ref.concept_name if (subject_ref and subject_ref.concept_name) else "entity"
        )

        # If entity could not be grounded, try epistemic prior before giving up
        if not entity_id:
            prior = self._lookup_epistemic_prior(
                subject_name, query_target=frame.query_target or "definition"
            )
            if prior is not None:
                return prior
            return CognitiveEpistemicState(
                target_predicate=frame.predicate,
                target_subject=subject_name,
                is_known=False,
                confidence=0.0,
                uncertainty=1.0,
                support_count=0,
                contradiction_count=0,
            )

        ent_node = self._graph.get_node(entity_id)
        ent_props: dict[str, Any] = {}
        if isinstance(ent_node, PhysicalEntityNode):
            ent_props = (
                ent_node.properties
                if hasattr(ent_node, "properties") and isinstance(ent_node.properties, dict)
                else ent_node.observed_properties
            )

        freshness_val = float(ent_props.get("freshness", 1.0))

        # 1. Spatial / Location Query ("Where is the X?")
        if frame.query_target == "location":
            # Search outbound edges from entity
            loc_found: str | None = None
            edge_type_found: str = "located_on"
            best_edge_deg: float | None = None
            best_edge_post: float = 0.96

            for edge in self._graph.edges_from(entity_id):
                if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                    continue
                eprops = edge.properties if isinstance(edge.properties, dict) else {}
                if eprops.get("polarity") is False:
                    continue
                etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                rel = str(eprops.get("predicate") or eprops.get("relation") or "").lower()
                if etype not in _SPATIAL_PREDICATES and rel not in _SPATIAL_PREDICATES:
                    continue
                has_deg = isinstance(eprops.get("semantic_degree"), (int, float))
                edeg = float(eprops["semantic_degree"]) if has_deg else float(edge.weight)
                epost = (
                    float(eprops["posterior_belief"])
                    if isinstance(eprops.get("posterior_belief"), (int, float))
                    else 0.96
                )
                for target_id in edge.targets:
                    target_node = self._graph.get_node(target_id)
                    if isinstance(target_node, PhysicalEntityNode):
                        if best_edge_deg is None or edeg > best_edge_deg:
                            loc_found = target_node.entity_type
                            edge_type_found = (
                                rel if rel in _SPATIAL_PREDICATES else edge.edge_type.value
                            )
                            best_edge_deg = float(eprops["semantic_degree"]) if has_deg else None
                            best_edge_post = epost

            # Fallback: check properties dictionary
            if not loc_found:
                loc_found = ent_props.get("location")

            if loc_found:
                return CognitiveEpistemicState(
                    target_predicate=edge_type_found,
                    target_subject=subject_name,
                    target_object=loc_found,
                    confidence=best_edge_post,
                    uncertainty=max(0.0, 1.0 - best_edge_post),
                    support_count=5,
                    freshness=freshness_val,
                    is_known=True,
                    raw_belief_value=loc_found,
                    semantic_degree=best_edge_deg,
                )
            else:
                # Check if concepts provide a default location
                concept_id = grounded.grounded_concepts.get(target_role)
                if concept_id:
                    concept_node = self._graph.get_node(concept_id)
                    if (
                        isinstance(concept_node, GroundedConceptNode)
                        and "location" in concept_node.feature_prototype
                    ):
                        default_loc = str(concept_node.feature_prototype["location"])
                        return CognitiveEpistemicState(
                            target_predicate="located_on",
                            target_subject=subject_name,
                            target_object=default_loc,
                            confidence=0.65,  # Plausible inference from concept
                            uncertainty=0.35,
                            support_count=1,
                            freshness=freshness_val,
                            is_known=True,
                            raw_belief_value=default_loc,
                        )

                return CognitiveEpistemicState(
                    target_predicate="located_on",
                    target_subject=subject_name,
                    is_known=False,
                    confidence=0.10,
                    uncertainty=0.90,
                )

        # 2. Property / Color Query ("What color is the X?")
        elif frame.query_target == "property":
            prop_key = frame.predicate.replace("color_of", "color").replace("property_", "")

            # Check for conflicting language evidence in the graph
            evidence_nodes = [
                n
                for n in self._graph.nodes_by_type(HCIRNodeType.EVIDENCE)
                if isinstance(n, EvidenceNode)
                and ("language_evidence" in n.tags and subject_name in n.tags)
                and (
                    prop_key == "property"
                    or prop_key in n.tags
                    or any(prop_key in str(t) for t in n.tags)
                )
            ]
            distinct_claims = {ev.methodology for ev in evidence_nodes if ev.methodology}
            if len(distinct_claims) > 1:
                return CognitiveEpistemicState(
                    target_predicate=prop_key,
                    target_subject=subject_name,
                    is_known=True,
                    support_count=1,
                    contradiction_count=len(distinct_claims),
                    truth_state=TruthState.CONFLICTED,
                )

            prop_val = ent_props.get(prop_key)
            if prop_val:
                return CognitiveEpistemicState(
                    target_predicate=prop_key,
                    target_subject=subject_name,
                    target_object=str(prop_val),
                    confidence=0.98,
                    uncertainty=0.02,
                    support_count=4,
                    is_known=True,
                    raw_belief_value=str(prop_val),
                )

            # ── Epistemic Prior Fallback: "What is X?" definition queries ──
            # When prop_key is "property" (from "property_property" predicate, i.e.
            # "What is X?"), consult LexicalOntologyStore and persistent memory.
            if prop_key == "property":
                prior = self._lookup_epistemic_prior(subject_name)
                if prior is not None:
                    return prior

            return CognitiveEpistemicState(
                target_predicate=prop_key,
                target_subject=subject_name,
                is_known=False,
            )

        # ── General fallback: consult epistemic priors before giving up ──
        prior = self._lookup_epistemic_prior(subject_name)
        if prior is not None:
            return prior

        return CognitiveEpistemicState(
            target_predicate=frame.predicate,
            target_subject=subject_name,
            is_known=False,
        )

    # ── Specialized Conceptual Query Processors ───────────────────────

    def _find_concept_ids(self, name: str) -> set[str]:
        """Find matching ConceptNode IDs across persistent, brain, and working graphs (O(1) first)."""
        from hbllm.hcir.language.english.morphology import singularize_noun

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        b_ws = getattr(self._tiered_workspace, "brain", None)
        b_graph = getattr(b_ws, "graph", None)
        graphs = [g for g in (p_graph, b_graph, self._graph) if g is not None]

        clean = name.lower().strip().replace(" ", "_")
        sing = singularize_noun(clean)
        forms = (clean, sing) if sing != clean else (clean,)
        ids: set[str] = set()
        cand_ids = {
            pfx for form in forms for pfx in (f"t4_concept_{form}", f"concept_{form}", form)
        }
        for g in graphs:
            for cid in cand_ids:
                if g.get_node(cid) is not None:
                    ids.add(cid)
        if ids:
            return ids

        # Fallback: label scan only when direct O(1) ID lookup had no hit
        clean_sp = clean.replace("_", " ")
        sing_sp = sing.replace("_", " ")
        for g in graphs:
            for node in g.nodes_by_type(HCIRNodeType.CONCEPT):
                lbl = (
                    (getattr(node, "label", "") or getattr(node, "concept_name", "") or "")
                    .lower()
                    .strip()
                )
                if lbl in (clean, clean_sp, sing, sing_sp):
                    ids.add(node.id)
        return ids

    def _collect_is_a_ancestors(
        self, seed_ids: set[str], graphs: list[Any], max_depth: int = 4
    ) -> list[str]:
        """Return ordered concept IDs starting with seed_ids followed by transitive is_a parents."""
        ordered = list(seed_ids)
        visited = set(seed_ids)
        queue = [(sid, 0) for sid in ordered]
        while queue:
            curr, depth = queue.pop(0)
            if depth >= max_depth:
                continue
            for g in graphs:
                for edge in g.edges_from(curr):
                    if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                        continue
                    rel = str(edge.properties.get("relation", "")).lower()
                    etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                    if etype == "generalizes" or rel in ("is_a", "type_of"):
                        for tid in edge.targets:
                            if tid not in visited:
                                visited.add(tid)
                                ordered.append(tid)
                                queue.append((tid, depth + 1))
        return ordered

    @staticmethod
    def _resolve_four_valued_verification(
        *,
        subject: str,
        predicate: str,
        obj: str,
        pos_count: int,
        neg_count: int,
        pos_confidence: float = 0.96,
        neg_confidence: float = 0.94,
    ) -> CognitiveEpistemicState:
        """Resolve verification counts into four-valued Belnap TruthState."""
        if pos_count > 0 and neg_count > 0:
            return CognitiveEpistemicState(
                target_predicate=predicate,
                target_subject=subject,
                target_object=obj,
                confidence=0.50,
                uncertainty=0.50,
                support_count=pos_count,
                contradiction_count=neg_count,
                is_known=True,
                raw_belief_value=None,
                truth_state=TruthState.CONFLICTED,
            )
        if pos_count > 0:
            conf = float(pos_confidence)
            return CognitiveEpistemicState(
                target_predicate=predicate,
                target_subject=subject,
                target_object=obj,
                confidence=conf,
                uncertainty=round(max(0.0, 1.0 - conf), 4),
                support_count=pos_count,
                contradiction_count=0,
                is_known=True,
                raw_belief_value=True,
                truth_state=TruthState.TRUE,
            )
        if neg_count > 0:
            conf = float(neg_confidence)
            return CognitiveEpistemicState(
                target_predicate=predicate,
                target_subject=subject,
                target_object=obj,
                confidence=conf,
                uncertainty=round(max(0.0, 1.0 - conf), 4),
                support_count=neg_count,
                contradiction_count=0,
                is_known=True,
                raw_belief_value=False,
                truth_state=TruthState.FALSE,
            )
        return CognitiveEpistemicState(
            target_predicate=predicate,
            target_subject=subject,
            target_object=obj,
            confidence=0.08,
            uncertainty=0.92,
            support_count=0,
            contradiction_count=0,
            is_known=False,
            raw_belief_value=None,
            truth_state=TruthState.UNKNOWN,
        )

    @staticmethod
    def _target_matches_token(
        g: Any, target_id: str, target_ids: set[str], norm_token: str
    ) -> bool:
        """Exact normalized match against target node ID, stripped prefix, or node label."""
        if not norm_token:
            return False
        if target_id in target_ids:
            return True
        t_low = target_id.lower().strip()
        for pfx in ("t4_concept_", "concept_", "prop_", "property_"):
            if t_low.startswith(pfx):
                t_low = t_low[len(pfx) :]
                break
        if t_low.replace(" ", "_") == norm_token:
            return True
        tnode = g.get_node(target_id)
        if tnode is not None:
            lbl = (
                (getattr(tnode, "label", "") or getattr(tnode, "concept_name", "") or "")
                .lower()
                .strip()
            )
            if lbl.replace(" ", "_") == norm_token:
                return True
        return False

    def _process_verification_query(
        self, grounded: GroundedSemanticFrame
    ) -> CognitiveEpistemicState:
        """Process verification / yes-no queries for both physical entities and conceptual knowledge."""
        frame = grounded.frame
        target_role = (
            ThematicRole.THEME
            if frame.get_role(ThematicRole.THEME) is not None
            else (
                ThematicRole.AGENT
                if frame.get_role(ThematicRole.AGENT) is not None
                else ThematicRole.THEME
            )
        )
        object_role = (
            ThematicRole.PATIENT
            if frame.get_role(ThematicRole.PATIENT) is not None
            else (
                ThematicRole.LOCATION
                if frame.get_role(ThematicRole.LOCATION) is not None
                else (
                    ThematicRole.DESTINATION
                    if frame.get_role(ThematicRole.DESTINATION) is not None
                    else ThematicRole.PATIENT
                )
            )
        )
        entity_id = grounded.grounded_entities.get(target_role)
        object_id = grounded.grounded_entities.get(object_role)

        subject_ref = frame.get_role(target_role)
        subject_name = (
            subject_ref.concept_name if (subject_ref and subject_ref.concept_name) else "entity"
        )
        object_ref = frame.get_role(object_role)
        expected_object_name = (
            object_ref.concept_name if (object_ref and object_ref.concept_name) else ""
        )
        pred = frame.predicate or "is_a"
        pred_low = pred.lower()

        # Case 1: Physical / Spatial / Property verification ONLY for property_* or spatial predicates
        if entity_id and (pred_low.startswith("property_") or pred_low in _SPATIAL_PREDICATES):
            ent_node = self._graph.get_node(entity_id)
            ent_props: dict[str, Any] = (
                ent_node.properties
                if hasattr(ent_node, "properties") and isinstance(ent_node.properties, dict)
                else getattr(ent_node, "observed_properties", {})
            )
            if pred_low.startswith("property_"):
                prop_key = pred_low.replace("property_", "")
                prop_val = ent_props.get(prop_key)
                if prop_val is not None:
                    expected_vals = set()
                    if expected_object_name:
                        expected_vals.add(expected_object_name.lower())
                    if object_ref and object_ref.properties:
                        expected_vals.update(str(v).lower() for v in object_ref.properties.values())
                    matched = bool(expected_vals and str(prop_val).lower() in expected_vals)
                    return self._resolve_four_valued_verification(
                        subject=subject_name,
                        predicate=pred,
                        obj=expected_object_name,
                        pos_count=3 if matched else 0,
                        neg_count=0 if matched else 2,
                        pos_confidence=0.96,
                        neg_confidence=0.92,
                    )
                # Absent property value -> open-world UNKNOWN (do not fall through to spatial edges)
                neg_props = ent_props.get("negated_properties")
                if (
                    isinstance(neg_props, (dict, list, set))
                    and expected_object_name
                    and expected_object_name.lower()
                    in (
                        [str(x).lower() for x in neg_props.get(prop_key, ())]
                        if isinstance(neg_props, dict)
                        else [str(x).lower() for x in neg_props]
                    )
                ):
                    return self._resolve_four_valued_verification(
                        subject=subject_name,
                        predicate=pred,
                        obj=expected_object_name,
                        pos_count=0,
                        neg_count=1,
                        neg_confidence=0.92,
                    )
                return self._resolve_four_valued_verification(
                    subject=subject_name,
                    predicate=pred,
                    obj=expected_object_name,
                    pos_count=0,
                    neg_count=0,
                )

            query_family = _SPATIAL_FAMILY_MAP.get(pred_low, pred_low)
            pos_count = 0
            neg_count = 0
            known_other_locations: list[str] = []

            for edge in self._graph.edges_from(entity_id):
                etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                rel = str(
                    edge.properties.get("predicate") or edge.properties.get("relation") or ""
                ).lower()
                target_matches = bool(object_id and object_id in edge.targets) or any(
                    isinstance(self._graph.get_node(tid), PhysicalEntityNode)
                    and getattr(self._graph.get_node(tid), "entity_type", "")
                    == expected_object_name
                    for tid in edge.targets
                )
                if etype == "contradicts" or edge.properties.get("polarity") is False:
                    if target_matches:
                        neg_count += 1
                    continue
                if etype not in _SPATIAL_PREDICATES and rel not in _SPATIAL_PREDICATES:
                    continue
                edge_rel = rel if rel in _SPATIAL_PREDICATES else etype
                edge_family = _SPATIAL_FAMILY_MAP.get(edge_rel, edge_rel)
                if target_matches:
                    if edge_family == query_family or (
                        not rel and etype == "located_in" and query_family in ("on", "in")
                    ):
                        pos_count += 1
                    else:
                        neg_count += 1
                else:
                    for tid in edge.targets:
                        tnode = self._graph.get_node(tid)
                        if isinstance(tnode, PhysicalEntityNode):
                            known_other_locations.append(tnode.entity_type)

            loc_prop = str(ent_props.get("location", "")).strip()
            if loc_prop and expected_object_name:
                if loc_prop.lower() == expected_object_name.lower():
                    if pos_count == 0:
                        pos_count += 1
                else:
                    known_other_locations.append(loc_prop)

            if pos_count == 0 and neg_count == 0 and known_other_locations:
                neg_count = 1

            return self._resolve_four_valued_verification(
                subject=subject_name,
                predicate=pred or "located_on",
                obj=expected_object_name,
                pos_count=pos_count,
                neg_count=neg_count,
                pos_confidence=0.96,
                neg_confidence=0.92,
            )

        # Case 2: Conceptual verification
        return self._verify_conceptual_relation(subject_name, expected_object_name, pred)

    def _verify_conceptual_relation(
        self, subj: str, obj: str, pred: str
    ) -> CognitiveEpistemicState:
        """Verify conceptual relations (taxonomy, causality, properties, SVO) over HCIR graphs."""
        from hbllm.hcir.language.english.morphology import singularize_noun

        s_clean = singularize_noun(subj.lower().strip().replace(" ", "_"))
        raw_o_clean = obj.lower().strip().replace(" ", "_")
        norm_pred = "has_property" if pred.startswith("property_") else pred.lower()
        o_clean = raw_o_clean if norm_pred == "has_property" else singularize_noun(raw_o_clean)

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        b_ws = getattr(self._tiered_workspace, "brain", None)
        b_graph = getattr(b_ws, "graph", None)
        graphs = [g for g in (p_graph, b_graph, self._graph) if g is not None]

        s_ids = self._find_concept_ids(s_clean)
        o_ids = self._find_concept_ids(o_clean) if o_clean else set()

        has_s_ont = bool(
            self._ontology_store is not None and self._ontology_store.has_word(s_clean)
        )
        has_o_ont = bool(
            o_clean and self._ontology_store is not None and self._ontology_store.has_word(o_clean)
        )

        # Unknown subject -> Abstain; unknown object when object required -> Abstain
        if not s_ids and not has_s_ont:
            return self._resolve_four_valued_verification(
                subject=subj, predicate=norm_pred, obj=obj, pos_count=0, neg_count=0
            )
        if o_clean and norm_pred in ("is_a", "type_of", "causes", "enables", "requires"):
            if not o_ids and not has_o_ont:
                return self._resolve_four_valued_verification(
                    subject=subj, predicate=norm_pred, obj=obj, pos_count=0, neg_count=0
                )

        # Collect predicate-scoped negative / contradicting evidence counts
        neg_count = 0
        neg_rel_names = {
            f"not_{norm_pred}",
            f"not_{pred.lower()}",
            "not_a" if norm_pred in ("is_a", "type_of") else "",
            "not_type_of" if norm_pred in ("is_a", "type_of") else "",
            "not_is_a" if norm_pred == "type_of" else "",
        } - {""}
        for g in graphs:
            for sid in s_ids:
                for edge in g.edges_from(sid):
                    etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                    rel = str(edge.properties.get("relation", "")).lower()
                    target_ok = not o_clean or any(
                        self._target_matches_token(g, t, o_ids, o_clean) for t in edge.targets
                    )
                    if not target_ok:
                        continue
                    is_scoped_contra = (
                        (
                            etype == "contradicts"
                            and (
                                not rel or rel in (norm_pred, pred.lower()) or rel in neg_rel_names
                            )
                        )
                        or rel in neg_rel_names
                        or (
                            edge.properties.get("polarity") is False
                            and (not rel or rel in (norm_pred, pred.lower()))
                        )
                    )
                    if is_scoped_contra:
                        neg_count += 1

        pos_count = 0
        if norm_pred in ("is_a", "type_of"):
            found = False
            visited = set(s_ids)
            queue = list(s_ids)
            while queue:
                curr = queue.pop(0)
                if curr in o_ids:
                    found = True
                    break
                for g in graphs:
                    for edge in g.edges_from(curr):
                        if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                            continue
                        if edge.properties.get("polarity") is False:
                            continue
                        rel = str(edge.properties.get("relation", "")).lower()
                        etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                        if etype == "generalizes" or rel in ("is_a", "type_of"):
                            for target_id in edge.targets:
                                if target_id not in visited:
                                    visited.add(target_id)
                                    queue.append(target_id)

            if not found and self._ontology_store is not None:
                try:
                    hyps = {
                        h.lower().replace("_", " ")
                        for h in self._ontology_store.get_hypernyms(s_clean)
                    }
                    if o_clean.replace("_", " ") in hyps:
                        found = True
                except Exception as exc:
                    logger.debug("HCIRGateway: ontology hypernym verification error: %s", exc)

            if found:
                pos_count = 3
            return self._resolve_four_valued_verification(
                subject=subj,
                predicate="is_a",
                obj=obj,
                pos_count=pos_count,
                neg_count=neg_count,
                pos_confidence=0.98,
                neg_confidence=0.95,
            )

        if norm_pred == "has_property":
            all_ids = self._collect_is_a_ancestors(s_ids, graphs)
            for g in graphs:
                for sid in all_ids:
                    for edge in g.edges_from(sid):
                        rel = str(edge.properties.get("relation", "")).lower()
                        etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                        mods = edge.properties.get("modifiers") or {}
                        adj_mods = mods.get("adj") if isinstance(mods, dict) else []
                        exact_prop_match = (
                            rel == "has_property" or etype == "has_property"
                        ) and any(
                            self._target_matches_token(g, t, o_ids, o_clean) for t in edge.targets
                        )
                        exact_adj_match = bool(
                            adj_mods and o_clean in [str(a).lower() for a in adj_mods]
                        )
                        if (
                            getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS
                            or edge.properties.get("polarity") is False
                        ):
                            if sid not in s_ids and (exact_prop_match or exact_adj_match):
                                neg_count += 1
                            continue
                        if exact_prop_match or exact_adj_match:
                            pos_count += 1
            return self._resolve_four_valued_verification(
                subject=subj,
                predicate="has_property",
                obj=obj,
                pos_count=pos_count,
                neg_count=neg_count,
                pos_confidence=0.98,
                neg_confidence=0.94,
            )

        if norm_pred in ("causes", "enables"):
            for g in graphs:
                for sid in s_ids:
                    for edge in g.edges_from(sid):
                        if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                            continue
                        if edge.properties.get("polarity") is False:
                            continue
                        rel = str(edge.properties.get("relation", "")).lower()
                        etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                        if etype in ("causes", "enables") or rel in ("causes", "enables"):
                            if any(
                                self._target_matches_token(g, t, o_ids, o_clean)
                                for t in edge.targets
                            ):
                                pos_count += 1

            # Check for reverse causal edge (obj causes subj) as asymmetric falsification
            for g in graphs:
                for oid in o_ids:
                    for edge in g.edges_from(oid):
                        if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                            continue
                        if edge.properties.get("polarity") is False:
                            continue
                        rel = str(edge.properties.get("relation", "")).lower()
                        etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                        if etype in ("causes", "enables") or rel in ("causes", "enables"):
                            if any(
                                self._target_matches_token(g, t, s_ids, s_clean)
                                for t in edge.targets
                            ):
                                neg_count += 1

            return self._resolve_four_valued_verification(
                subject=subj,
                predicate=norm_pred,
                obj=obj,
                pos_count=pos_count,
                neg_count=neg_count,
                pos_confidence=0.98,
                neg_confidence=0.98,
            )

        if norm_pred == "requires":
            for g in graphs:
                for sid in s_ids:
                    for edge in g.edges_from(sid):
                        if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                            continue
                        if edge.properties.get("polarity") is False:
                            continue
                        rel = str(edge.properties.get("relation", "")).lower()
                        etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                        if etype == "requires" or rel == "requires":
                            if any(
                                self._target_matches_token(g, t, o_ids, o_clean)
                                for t in edge.targets
                            ):
                                pos_count += 1

            return self._resolve_four_valued_verification(
                subject=subj,
                predicate="requires",
                obj=obj,
                pos_count=pos_count,
                neg_count=neg_count,
                pos_confidence=0.98,
                neg_confidence=0.95,
            )

        # General SVO verb verification (e.g., eat, live, fly, walk, absorb, release)
        all_ids = self._collect_is_a_ancestors(s_ids, graphs)
        for g in graphs:
            for sid in all_ids:
                for edge in g.edges_from(sid):
                    rel = str(edge.properties.get("relation", "")).lower()
                    matches_verb = rel == norm_pred or rel.rstrip("s") == norm_pred.rstrip("s")
                    if not matches_verb:
                        continue
                    matches_obj = not o_clean or any(
                        self._target_matches_token(g, t, o_ids, o_clean) for t in edge.targets
                    )
                    if not matches_obj:
                        continue
                    if (
                        getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS
                        or edge.properties.get("polarity") is False
                    ):
                        if sid not in s_ids:
                            neg_count += 1
                        continue
                    pos_count += 1

        return self._resolve_four_valued_verification(
            subject=subj,
            predicate=norm_pred,
            obj=obj,
            pos_count=pos_count,
            neg_count=neg_count,
            pos_confidence=0.96,
            neg_confidence=0.94,
        )

    @staticmethod
    def _label_for_node_id(g: Any, node_id: str) -> str:
        node = g.get_node(node_id)
        label = getattr(node, "label", None) or getattr(node, "concept_name", None)
        if label:
            return str(label)
        return node_id.replace("t4_concept_", "").replace("concept_", "").replace("_", " ")

    def _process_cause_query(self, grounded: GroundedSemanticFrame) -> CognitiveEpistemicState:
        """Resolve 'What causes X?' queries by traversing upstream causal edges."""
        frame = grounded.frame
        patient_ref = frame.get_role(ThematicRole.PATIENT) or frame.get_role(ThematicRole.THEME)
        patient_name = patient_ref.concept_name if patient_ref else ""
        if not patient_name:
            return CognitiveEpistemicState(
                target_predicate="causes",
                target_subject="",
                is_known=False,
                confidence=0.0,
            )

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        graphs = [g for g in (p_graph, self._graph) if g is not None]
        pat_ids = self._find_concept_ids(patient_name)

        from hbllm.hcir.bytecode import InstructionStream, Opcode
        from hbllm.hcir.edge_projection import project_endpoints

        brain = getattr(self._tiered_workspace, "brain", None)
        skill = brain.graph.get_node("prior_query_cause") if brain is not None else None
        program = InstructionStream.model_validate(
            skill.bytecode_stream if skill is not None else _standalone_cause_program()
        )
        if len(program.instructions) != 1 or program.instructions[0].opcode != Opcode.QUERY:
            raise ValueError("A synchronous graph projection requires a single QUERY instruction")
        from hbllm.hcir.registers import RegisterFile, resolve_operands

        params = resolve_operands(
            program.instructions[0].params, RegisterFile({"$r0": sorted(pat_ids)})
        )
        cause_found = None
        for graph in graphs:
            matches = project_endpoints(graph, params["anchors"], params, self._workspace.tenant_id)
            if matches:
                cause_found = self._label_for_node_id(graph, matches[0])
                break

        if cause_found:
            return CognitiveEpistemicState(
                target_predicate="causes",
                target_subject=cause_found,
                target_object=patient_name,
                is_known=True,
                raw_belief_value=cause_found,
                confidence=0.98,
                uncertainty=0.02,
                support_count=3,
            )

        prior = self._lookup_epistemic_prior(patient_name, query_target="cause")
        if prior is not None:
            return prior

        return CognitiveEpistemicState(
            target_predicate="causes",
            target_subject=patient_name,
            is_known=False,
            confidence=0.05,
            uncertainty=0.95,
        )

    def _process_svo_object_query(self, grounded: GroundedSemanticFrame) -> CognitiveEpistemicState:
        """Resolve 'What do X <verb>?' queries over SVO edges."""
        frame = grounded.frame
        theme_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
        subj_name = theme_ref.concept_name if (theme_ref and theme_ref.concept_name) else ""
        pred = (frame.predicate or "").lower()
        if not subj_name or not pred:
            return CognitiveEpistemicState(
                target_predicate=pred,
                target_subject=subj_name,
                is_known=False,
                confidence=0.05,
                uncertainty=0.95,
            )

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        b_ws = getattr(self._tiered_workspace, "brain", None)
        b_graph = getattr(b_ws, "graph", None)
        graphs = [g for g in (p_graph, b_graph, self._graph) if g is not None]

        s_ids = self._find_concept_ids(subj_name)
        all_ids = self._collect_is_a_ancestors(s_ids, graphs)
        targets: list[str] = []
        for g in graphs:
            for sid in all_ids:
                for edge in g.edges_from(sid):
                    if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                        continue
                    if edge.properties.get("polarity") is False:
                        continue
                    rel = str(edge.properties.get("relation", "")).lower()
                    if rel == pred or rel.rstrip("s") == pred.rstrip("s"):
                        for tid in edge.targets:
                            lbl = self._label_for_node_id(g, tid)
                            if lbl and lbl not in targets:
                                targets.append(lbl)
                if targets and sid in s_ids:
                    break
            if targets:
                break

        if targets:
            ans = targets[0] if len(targets) == 1 else ", ".join(targets[:4])
            return CognitiveEpistemicState(
                target_predicate=pred,
                target_subject=subj_name,
                target_object=ans,
                is_known=True,
                raw_belief_value=ans,
                confidence=0.96,
                uncertainty=0.04,
                support_count=3,
            )

        return CognitiveEpistemicState(
            target_predicate=pred,
            target_subject=subj_name,
            is_known=False,
            confidence=0.05,
            uncertainty=0.95,
        )

    def _process_svo_location_query(
        self, grounded: GroundedSemanticFrame
    ) -> CognitiveEpistemicState:
        """Resolve 'Where do X <verb>?' queries over SVO/location edges."""
        frame = grounded.frame
        theme_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
        subj_name = theme_ref.concept_name if (theme_ref and theme_ref.concept_name) else ""
        pred = (frame.predicate or "").lower()
        if not subj_name or not pred:
            return CognitiveEpistemicState(
                target_predicate=pred,
                target_subject=subj_name,
                is_known=False,
                confidence=0.05,
                uncertainty=0.95,
            )

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        b_ws = getattr(self._tiered_workspace, "brain", None)
        b_graph = getattr(b_ws, "graph", None)
        graphs = [g for g in (p_graph, b_graph, self._graph) if g is not None]

        s_ids = self._find_concept_ids(subj_name)
        all_ids = self._collect_is_a_ancestors(s_ids, graphs)
        found_loc: str | None = None
        found_prep = "in"
        for g in graphs:
            for sid in all_ids:
                for edge in g.edges_from(sid):
                    if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                        continue
                    if edge.properties.get("polarity") is False:
                        continue
                    rel = str(edge.properties.get("relation", "")).lower()
                    mods = edge.properties.get("modifiers") or {}
                    prep = mods.get("prep", "") if isinstance(mods, dict) else ""
                    if rel == pred or rel.rstrip("s") == pred.rstrip("s"):
                        if prep and edge.targets:
                            found_loc = self._label_for_node_id(g, edge.targets[0])
                            found_prep = str(prep)
                            break
                        elif edge.targets and found_loc is None:
                            found_loc = self._label_for_node_id(g, edge.targets[0])
                if found_loc:
                    break
            if found_loc:
                break

        if found_loc:
            return CognitiveEpistemicState(
                target_predicate=pred,
                target_subject=subj_name,
                target_object=found_loc,
                is_known=True,
                raw_belief_value=found_loc,
                confidence=0.96,
                uncertainty=0.04,
                support_count=3,
                provenance=f"prep:{found_prep}",
            )

        return CognitiveEpistemicState(
            target_predicate=pred,
            target_subject=subj_name,
            is_known=False,
            confidence=0.05,
            uncertainty=0.95,
        )

    def _process_svo_subject_query(
        self, grounded: GroundedSemanticFrame
    ) -> CognitiveEpistemicState:
        """Resolve 'Who <verb/was Adj>?' and 'What <verb> <obj>?' subject-seeking queries."""
        frame = grounded.frame
        pred = (frame.predicate or "").lower()
        target_ref = (
            frame.get_role(ThematicRole.PATIENT)
            or frame.get_role(ThematicRole.LOCATION)
            or frame.get_role(ThematicRole.DESTINATION)
        )
        obj_name = target_ref.concept_name if (target_ref and target_ref.concept_name) else ""

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        b_ws = getattr(self._tiered_workspace, "brain", None)
        b_graph = getattr(b_ws, "graph", None)
        graphs = [g for g in (p_graph, b_graph, self._graph) if g is not None]

        subjects: list[str] = []
        if obj_name:
            o_ids = self._find_concept_ids(obj_name)
            for g in graphs:
                for oid in o_ids:
                    for edge in g.edges_to(oid):
                        if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                            continue
                        if edge.properties.get("polarity") is False:
                            continue
                        rel = str(edge.properties.get("relation", "")).lower()
                        if rel == pred or rel.rstrip("s") == pred.rstrip("s"):
                            for sid in edge.sources:
                                lbl = self._label_for_node_id(g, sid)
                                if lbl and lbl not in subjects:
                                    subjects.append(lbl)
                    if subjects:
                        break
                if subjects:
                    break

            # Fallback for property modifiers attached to is_a edges or PhysicalEntityNodes
            if not subjects and pred == "has_property":
                obj_low = obj_name.lower()
                for g in graphs:
                    for node in g.nodes_by_type(HCIRNodeType.PHYSICAL_ENTITY):
                        props = getattr(node, "properties", None) or {}
                        if any(str(v).lower() == obj_low for v in props.values()):
                            subjects.append(getattr(node, "entity_type", "entity"))
                    if subjects:
                        break
                    for node in g.nodes_by_type(HCIRNodeType.CONCEPT):
                        for edge in g.edges_from(node.id):
                            mods = edge.properties.get("modifiers") or {}
                            adjs = mods.get("adj") if isinstance(mods, dict) else []
                            if adjs and obj_low in [str(a).lower() for a in adjs]:
                                lbl = self._label_for_node_id(g, node.id)
                                if lbl and lbl not in subjects:
                                    subjects.append(lbl)
                        if subjects:
                            break
                    if subjects:
                        break

        if subjects:
            ans = subjects[0] if len(subjects) == 1 else ", ".join(subjects[:4])
            return CognitiveEpistemicState(
                target_predicate=pred,
                target_subject=ans,
                target_object=obj_name,
                is_known=True,
                raw_belief_value=ans,
                confidence=0.96,
                uncertainty=0.04,
                support_count=3,
            )

        return CognitiveEpistemicState(
            target_predicate=pred,
            target_subject="",
            target_object=obj_name,
            is_known=False,
            confidence=0.05,
            uncertainty=0.95,
        )

    def _process_requirement_query(
        self, grounded: GroundedSemanticFrame
    ) -> CognitiveEpistemicState:
        """Resolve 'What does X require?' queries by traversing downstream requirement edges."""
        frame = grounded.frame
        theme_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
        theme_name = theme_ref.concept_name if theme_ref else ""
        if not theme_name:
            return CognitiveEpistemicState(
                target_predicate="requires",
                target_subject="",
                is_known=False,
                confidence=0.0,
            )

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        graphs = [g for g in (p_graph, self._graph) if g is not None]
        th_ids = self._find_concept_ids(theme_name)

        req_found: str | None = None
        for g in graphs:
            for tid in th_ids:
                for edge in g.edges_from(tid):
                    rel = str(edge.properties.get("relation", "")).lower()
                    etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                    if etype == "requires" or rel == "requires":
                        if edge.targets:
                            tgt_node = g.get_node(edge.targets[0])
                            req_found = (
                                getattr(tgt_node, "label", None)
                                or getattr(tgt_node, "concept_name", None)
                                or edge.targets[0]
                                .replace("t4_concept_", "")
                                .replace("concept_", "")
                            )
                            break
                if req_found:
                    break
            if req_found:
                break

        if req_found:
            return CognitiveEpistemicState(
                target_predicate="requires",
                target_subject=theme_name,
                target_object=req_found,
                is_known=True,
                raw_belief_value=req_found,
                confidence=0.98,
                uncertainty=0.02,
                support_count=3,
            )

        prior = self._lookup_epistemic_prior(theme_name, query_target="procedure")
        if prior is not None:
            return prior

        return CognitiveEpistemicState(
            target_predicate="requires",
            target_subject=theme_name,
            is_known=False,
            confidence=0.05,
            uncertainty=0.95,
        )

    def _process_enable_query(self, grounded: GroundedSemanticFrame) -> CognitiveEpistemicState:
        """Resolve 'What does X enable?' or 'What enables Y?' queries."""
        frame = grounded.frame
        theme_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
        patient_ref = frame.get_role(ThematicRole.PATIENT)

        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        graphs = [g for g in (p_graph, self._graph) if g is not None]

        # Case 1: Downstream query - "What does X enable?"
        if theme_ref and theme_ref.concept_name and not patient_ref:
            theme_name = theme_ref.concept_name
            th_ids = self._find_concept_ids(theme_name)
            target_found: str | None = None
            for g in graphs:
                for tid in th_ids:
                    for edge in g.edges_from(tid):
                        rel = str(edge.properties.get("relation", "")).lower()
                        etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                        if etype in ("causes", "enables") or rel in ("causes", "enables"):
                            if edge.targets:
                                tgt_node = g.get_node(edge.targets[0])
                                target_found = (
                                    getattr(tgt_node, "label", None)
                                    or getattr(tgt_node, "concept_name", None)
                                    or edge.targets[0]
                                    .replace("t4_concept_", "")
                                    .replace("concept_", "")
                                )
                                break
                    if target_found:
                        break
                if target_found:
                    break

            if target_found:
                return CognitiveEpistemicState(
                    target_predicate="enables",
                    target_subject=theme_name,
                    target_object=target_found,
                    is_known=True,
                    raw_belief_value=target_found,
                    confidence=0.98,
                    uncertainty=0.02,
                    support_count=3,
                )
            return CognitiveEpistemicState(
                target_predicate="enables",
                target_subject=theme_name,
                is_known=False,
                confidence=0.05,
                uncertainty=0.95,
            )

        # Case 2: Upstream query - "What enables Y?"
        if patient_ref and patient_ref.concept_name:
            patient_name = patient_ref.concept_name
            pat_ids = self._find_concept_ids(patient_name)
            enabler_found: str | None = None
            for g in graphs:
                for pid in pat_ids:
                    for edge in g.edges_to(pid):
                        if getattr(edge, "edge_type", None) == HCIREdgeType.CONTRADICTS:
                            continue
                        rel = str(edge.properties.get("relation", "")).lower()
                        etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                        if etype in ("causes", "enables") or rel in ("causes", "enables"):
                            if edge.sources:
                                enabler_found = self._label_for_node_id(g, edge.sources[0])
                                break
                    if enabler_found:
                        break
                if enabler_found:
                    break

            if enabler_found:
                return CognitiveEpistemicState(
                    target_predicate="enables",
                    target_subject=enabler_found,
                    target_object=patient_name,
                    is_known=True,
                    raw_belief_value=enabler_found,
                    confidence=0.98,
                    uncertainty=0.02,
                    support_count=3,
                )
            return CognitiveEpistemicState(
                target_predicate="enables",
                target_subject=patient_name,
                is_known=False,
                confidence=0.05,
                uncertainty=0.95,
            )

        return CognitiveEpistemicState(
            target_predicate="enables",
            target_subject="",
            is_known=False,
            confidence=0.0,
        )

    def _process_identity_query(self, grounded: GroundedSemanticFrame) -> CognitiveEpistemicState:
        """Resolve 'Who is X?' identity queries against EvidenceNodes and ConceptNodes."""
        frame = grounded.frame
        theme_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
        theme_name = theme_ref.concept_name if theme_ref else ""
        if not theme_name:
            return CognitiveEpistemicState(
                target_predicate="identity",
                target_subject="",
                is_known=False,
                confidence=0.0,
            )

        id_clean = theme_name.lower().strip().replace(" ", "_")
        clean_space = id_clean.replace("_", " ")
        p_ws = getattr(self._tiered_workspace, "persistent", None)
        p_graph = getattr(p_ws, "graph", None)
        graphs = [g for g in (p_graph, self._graph) if g is not None]

        identity_found: str | None = None
        for g in graphs:
            for node in g.all_nodes():
                lbl = (
                    getattr(node, "label", "") or getattr(node, "concept_name", "") or ""
                ).lower()
                nid = node.id.lower()
                if lbl and (
                    clean_space in lbl
                    or lbl in clean_space
                    or id_clean in lbl
                    or lbl in id_clean
                    or id_clean in nid
                ):
                    defn = getattr(node, "definition", "")
                    if defn:
                        identity_found = defn
                        break
            if identity_found:
                break

        if not identity_found:
            for node in self._graph.all_nodes():
                tags = getattr(node, "tags", [])
                methodology = getattr(node, "methodology", "")
                if any(
                    clean_space in str(t).lower()
                    or str(t).lower() in clean_space
                    or id_clean in str(t).lower()
                    for t in tags
                ):
                    if "is_a" in methodology:
                        identity_found = methodology.split("is_a")[-1].strip()
                        break

        if identity_found:
            clean_id = identity_found
            if "(" in clean_id and ")" in clean_id:
                clean_id = clean_id.split("(")[1].split(")")[0].strip()
            return CognitiveEpistemicState(
                target_predicate="identity",
                target_subject=theme_name,
                target_object=clean_id,
                is_known=True,
                raw_belief_value=clean_id,
                confidence=0.98,
                uncertainty=0.02,
                support_count=3,
            )

        return CognitiveEpistemicState(
            target_predicate="identity",
            target_subject=theme_name,
            is_known=False,
            confidence=0.05,
            uncertainty=0.95,
        )

    # ── Epistemic Prior Lookup ────────────────────────────────────────

    def _lookup_epistemic_prior(
        self, subject_name: str, query_target: str = "definition"
    ) -> CognitiveEpistemicState | None:
        """Consult ConceptExplainer, LexicalOntologyStore, and persistent memory.

        Returns a definition/explanation CognitiveEpistemicState if found, else None.
        Multi-hop traversal synthesizes definition, taxonomy, requirements, causes, and beliefs.
        """
        try:
            from hbllm.hcir.capabilities.concept_explainer import ConceptExplainer

            explainer = ConceptExplainer(
                tiered_workspace=self._tiered_workspace,
                ontology_store=self._ontology_store,
            )
            snapshot = explainer.gather_knowledge(subject_name)
            if snapshot.has_knowledge:
                if query_target == "cause":
                    discourse = explainer.explain_why(subject_name)
                    pred_name = "causes"
                elif query_target == "procedure":
                    discourse = explainer.explain_how(subject_name)
                    pred_name = "requires"
                else:
                    discourse = explainer.synthesize_discourse(snapshot)
                    pred_name = "definition"

                return CognitiveEpistemicState(
                    target_predicate=pred_name,
                    target_subject=subject_name,
                    target_object=discourse,
                    confidence=0.90 if snapshot.definition else 0.75,
                    uncertainty=0.10 if snapshot.definition else 0.25,
                    support_count=max(1, len(snapshot.hypernyms) + len(snapshot.causes)),
                    is_known=True,
                    raw_belief_value=discourse,
                    provenance=snapshot.provenance or "concept_explainer",
                )
        except Exception as exc:
            logger.debug("HCIRGateway: concept explainer error for %r: %s", subject_name, exc)

        return None

    # ── Command: Goal & Action Proposals ──────────────────────────────

    def process_command(
        self,
        grounded: GroundedSemanticFrame,
        *,
        turn_context: Any | None = None,
    ) -> GoalNode:
        """Convert a validated grounded command frame into a typed GoalNode in HCIR."""
        from hbllm.hcir.language.core.semantic_frame import FrameType, LanguageErrorType

        frame = grounded.frame
        if frame.is_error or frame.frame_type != FrameType.COMMAND:
            raise ValueError(
                f"Cannot create command GoalNode from frame type '{frame.frame_type.value}'"
            )
        if getattr(frame.metadata, "polarity", True) is False:
            raise ValueError("Cannot create command GoalNode from negated command frame")
        if (
            not grounded.grounding_success
            and grounded.grounding_error == LanguageErrorType.AMBIGUOUS_REFERENCE
        ):
            raise ValueError(
                grounded.grounding_error_detail or "Ambiguous command target cannot execute"
            )

        action_verb = (frame.predicate or "").strip()
        if not action_verb:
            raise ValueError("Command frame missing action verb")
        patient_ref = frame.get_role(ThematicRole.PATIENT) or frame.get_role(ThematicRole.THEME)
        destination_ref = frame.get_role(ThematicRole.DESTINATION) or frame.get_role(
            ThematicRole.LOCATION
        )

        patient_name = patient_ref.concept_name if patient_ref else "object"
        dest_name = destination_ref.concept_name if destination_ref else ""

        goal_spec = f"{action_verb} {patient_name} to {dest_name}".strip()
        tenant_id = (
            (turn_context.tenant_id if turn_context is not None else None)
            or getattr(self._workspace, "tenant_id", None)
            or "default"
        )
        principal_id = turn_context.effective_principal_id() if turn_context is not None else ""
        evidentiality = str(getattr(frame.metadata, "evidentiality", "direct") or "direct")
        goal = GoalNode(
            description=goal_spec,
            priority=0.8,
            tags=["language_command", frame.metadata.language, action_verb],
            properties={
                "action": action_verb,
                "target": patient_name,
                "destination": dest_name,
                "polarity": bool(getattr(frame.metadata, "polarity", True)),
                "evidentiality": evidentiality,
                "language": frame.metadata.language,
                "tenant_id": tenant_id,
                "principal_id": principal_id,
                "grounded_entities": {
                    str(k.value if hasattr(k, "value") else k): v
                    for k, v in grounded.grounded_entities.items()
                },
            },
        )
        self._commit_node(goal, turn_context=turn_context)
        return goal

    # ── Helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _predicate_to_edge_type(predicate: str) -> HCIREdgeType | None:
        """Map a semantic predicate to an HCIREdgeType for spatial/relational edges."""
        _MAP: dict[str, HCIREdgeType] = {
            "located_on": HCIREdgeType.LOCATED_IN,
            "located_in": HCIREdgeType.LOCATED_IN,
            "located_at": HCIREdgeType.LOCATED_AT,
            "located_inside": HCIREdgeType.LOCATED_IN,
            "located_within": HCIREdgeType.LOCATED_IN,
            "located_under": HCIREdgeType.BELOW,
            "located_beneath": HCIREdgeType.BELOW,
            "below": HCIREdgeType.BELOW,
            "under": HCIREdgeType.BELOW,
            "located_above": HCIREdgeType.ABOVE,
            "above": HCIREdgeType.ABOVE,
            "located_beside": HCIREdgeType.NEAR,
            "located_near": HCIREdgeType.NEAR,
            "near": HCIREdgeType.NEAR,
            "supports": HCIREdgeType.SUPPORTS,
            "part_of": HCIREdgeType.PART_OF,
            "contains": HCIREdgeType.CONTAINS,
            "is_a": HCIREdgeType.GENERALIZES,
            "causes": HCIREdgeType.CAUSES,
            "requires": HCIREdgeType.REQUIRES,
            "enables": HCIREdgeType.CAUSES,
        }
        return _MAP.get(predicate)

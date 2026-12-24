"""Unified 4-Modality (Vision, Motion, Audio, Sensory) + Word & Book Knowledge Bridge (K2).

Connects perceptual subgraphs across Vision (Image + OCR), Motion/Video,
Audio (primitives + Speech), and Universal Sensory channels with linguistic words
(``GroundedLexicon``) and book knowledge (``ReadingCurriculumIngestor`` ``ConceptNode``s
and ``BeliefNode``s) strictly via immutable ``TransactionOperation``s.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.contracts.motion_scene import MotionOp
from hbllm.hcir.grounding.sensory.cross_modal import _modality_group, _node_modality_and_time
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    AudioObservationNode,
    BeliefNode,
    ConceptNode,
    EventNode,
    GroundedConceptNode,
    HCIREdgeType,
    HCIRNode,
    NodeLifecycle,
    ObservationNode,
    PhysicalEntityNode,
    PredictionErrorNode,
    VisualObservationNode,
    WorldVariableNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

_WORD_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_UPPER_BOUND_RE = re.compile(
    r"\b(?:above|over|exceeds?|greater than|more than|at least)\s+(-?\d+(?:\.\d+)?)(?:\s*(kpa|pa|bar|c|f|k|degrees?|kg|g|mg|m|cm|mm|km|s|ms|v|mv|a|ma|w|kw|hz|%))?\b"
    r"|(?:>=?)\s*(-?\d+(?:\.\d+)?)(?:\s*(kpa|pa|bar|c|f|k|degrees?|kg|g|mg|m|cm|mm|km|s|ms|v|mv|a|ma|w|kw|hz|%))?",
    re.IGNORECASE,
)
_LOWER_BOUND_RE = re.compile(
    r"\b(?:below|under|less than|fewer than|at most)\s+(-?\d+(?:\.\d+)?)(?:\s*(kpa|pa|bar|c|f|k|degrees?|kg|g|mg|m|cm|mm|km|s|ms|v|mv|a|ma|w|kw|hz|%))?\b"
    r"|(?:<=?)\s*(-?\d+(?:\.\d+)?)(?:\s*(kpa|pa|bar|c|f|k|degrees?|kg|g|mg|m|cm|mm|km|s|ms|v|mv|a|ma|w|kw|hz|%))?",
    re.IGNORECASE,
)
_UNIT_ALIASES = {
    "degree": "c",
    "degrees": "c",
    "kpa": "kpa",
    "pa": "pa",
    "bar": "bar",
    "c": "c",
    "f": "f",
    "k": "k",
}


def _check_unit_compatibility(
    measured_val: float, measured_unit: str, thresh_val: float, thresh_unit: str
) -> tuple[bool, float, float, str]:
    """Compare physical units via SI normalization; reject incompatible dimensions (MM-011)."""
    mu = _UNIT_ALIASES.get(measured_unit.strip().lower(), measured_unit.strip().lower())
    tu = _UNIT_ALIASES.get(thresh_unit.strip().lower(), thresh_unit.strip().lower())
    if not mu or not tu or mu == tu:
        return True, measured_val, thresh_val, ""
    from hbllm.hcir.language.core.meaning_reasoning import normalize_measurement

    nm = normalize_measurement(measured_val, mu)
    nt = normalize_measurement(thresh_val, tu)
    if nm is not None and nt is not None:
        if nm.dimension != nt.dimension:
            return False, measured_val, thresh_val, f"unit_mismatch:{mu}_vs_{tu}"
        return True, nm.si_value, nt.si_value, ""
    # Different non-empty unknown/incompatible units -> fail closed rather than blind raw compare
    return False, measured_val, thresh_val, f"unit_mismatch:{mu}_vs_{tu}"


_DISCRETE_OP_RE = re.compile(
    r"(?:==)\s*['\"]?([a-zA-Z0-9_\-]+)['\"]?"
    r"|\b(?:state|status)?\s*is\s+not\s+['\"]?([a-zA-Z0-9_\-]+)['\"]?"
    r"|\b(?:!=)\s*['\"]?([a-zA-Z0-9_\-]+)['\"]?"
    r"|\b(?:state|status)\s+(?:is|=|equals)\s+['\"]?([a-zA-Z0-9_\-]+)['\"]?"
    r"|\bis\s+(?!not\b|a\b|an\b|the\b|above\b|over\b|below\b|under\b|greater\b|less\b|more\b|fewer\b|at\b)([a-zA-Z0-9_\-]+)\b",
    re.IGNORECASE,
)
_DISCRETE_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "above",
        "over",
        "below",
        "under",
        "greater",
        "less",
        "more",
        "fewer",
        "at",
        "not",
        "equal",
        "equals",
        "measured",
        "observed",
        "found",
        "known",
        "always",
        "never",
    }
)


def _build_motion_expectation_patterns() -> tuple[tuple[str, re.Pattern[str]], ...]:
    patterns: list[tuple[str, re.Pattern[str]]] = []
    for op in MotionOp:
        if op == MotionOp.COMPOSITE:
            continue
        val = op.value
        stem = val[:-1] if val.endswith("e") and len(val) > 4 else val
        pat = re.compile(
            rf"(?P<neg>\b(?:not|never|cannot|can't|doesn't|does\s+not|is\s+not|isn't)\s+(?:\w+\s+){{0,2}})?"
            rf"\b(?:{re.escape(val)}|{re.escape(stem)}(?:s|es|ed|ing|ion|s)?)\b",
            re.IGNORECASE,
        )
        patterns.append((val, pat))
    return tuple(patterns)


_MOTION_EXPECTATION_PATTERNS = _build_motion_expectation_patterns()


@dataclass(frozen=True)
class MultimodalConceptProfile:
    """Unified view tying a book/grounded concept to words and all 4 perceptual modalities."""

    concept_id: str
    label: str
    definition: str
    words: tuple[str, ...]
    book_belief_ids: tuple[str, ...]
    book_statements: tuple[str, ...]
    visual_node_ids: tuple[str, ...]
    motion_node_ids: tuple[str, ...]
    audio_node_ids: tuple[str, ...]
    sensory_node_ids: tuple[str, ...]


@dataclass(frozen=True)
class BookEvidenceCheck:
    """Empirical comparison between a book ``BeliefNode`` and live perceptual measurements."""

    belief_id: str
    statement: str
    verdict: str  # "supports" | "contradicts" | "insufficient"
    evidence_node_ids: tuple[str, ...] = ()
    measured_value: float | str | None = None
    expected_summary: str = ""


@dataclass(frozen=True)
class PerceptKnowledgeSummary:
    """Reverse lookup from any single percept node to words, book concepts, and peer modalities."""

    node_id: str
    modality: str
    words: tuple[str, ...]
    concept_ids: tuple[str, ...]
    concept_labels: tuple[str, ...]
    belief_ids: tuple[str, ...]
    belief_statements: tuple[str, ...]
    peer_modalities: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class KnowledgeBridgeResult:
    """Pure transactional output of binding 4 modalities to words and book knowledge."""

    linked_concept_ids: tuple[str, ...]
    grounded_concept_ids: tuple[str, ...]
    linked_percept_ids: tuple[str, ...]
    bound_words: tuple[str, ...]
    evidence_checks: tuple[BookEvidenceCheck, ...] = ()
    operations: list[TransactionOperation] = field(default_factory=list)


def _norm_term(raw: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")


def _extract_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_TOKEN_RE.findall(text) if len(tok) >= 2]


def _classify_node_modality(node: HCIRNode) -> str | None:
    if isinstance(node, AcousticConceptNode):
        return "audio"
    if isinstance(node, VisualObservationNode):
        return "vision"
    if isinstance(node, AudioObservationNode):
        return "audio"
    if isinstance(node, PhysicalEntityNode):
        if node.entity_type.startswith("moving_"):
            return "motion"
        return "vision"
    if isinstance(node, WorldVariableNode):
        return "sensory"
    if isinstance(node, EventNode):
        if node.event_kind.startswith("motion_"):
            return "motion"
        if node.event_kind.startswith("acoustic_"):
            return "audio"
        if node.event_kind.startswith("sensory_"):
            return "sensory"
    if isinstance(node, ObservationNode):
        if node.modality in ("sensory", "motion", "audio", "vision"):
            return node.modality
    info = _node_modality_and_time(node)
    if info is not None:
        return _modality_group(info[0])
    return None


def _node_matches_scene(node: HCIRNode, tenant_id: str, scene_id: str) -> bool:
    if node.scope.tenant_id != tenant_id or node.lifecycle == NodeLifecycle.FORGOTTEN:
        return False
    n_scene: Any = None
    if isinstance(node, (VisualObservationNode, AudioObservationNode, ObservationNode)):
        n_scene = node.raw_payload.get("scene_id") or node.properties.get("scene_id")
    elif isinstance(node, EventNode):
        n_scene = node.event_data.get("scene_id") or node.properties.get("scene_id")
    else:
        n_scene = node.properties.get("scene_id")
    if n_scene is None:
        return scene_id == "default"
    return str(n_scene) == scene_id


def _has_public_grant(node: HCIRNode) -> bool:
    return (
        node.properties.get("visibility") == "public"
        or node.properties.get("public_grant") is True
        or getattr(node.scope, "visibility", None) == "public"
    )


def _is_readable_concept(
    node: HCIRNode,
    tenant_id: str,
    *,
    allow_public_default_curriculum: bool = False,
) -> bool:
    if not isinstance(node, ConceptNode) or isinstance(
        node, (GroundedConceptNode, AcousticConceptNode)
    ):
        return False
    if node.lifecycle == NodeLifecycle.FORGOTTEN:
        return False
    if node.scope.tenant_id == tenant_id:
        return True
    return (
        node.scope.tenant_id == "default"
        and node.domain == "t4_reading_curriculum"
        and (allow_public_default_curriculum or _has_public_grant(node))
    )


def _is_readable_belief(
    node: HCIRNode,
    tenant_id: str,
    *,
    allow_public_default_curriculum: bool = False,
) -> bool:
    if not isinstance(node, BeliefNode):
        return False
    if node.lifecycle == NodeLifecycle.FORGOTTEN:
        return False
    if node.scope.tenant_id == tenant_id:
        return True
    return (
        node.scope.tenant_id == "default"
        and "t4_reading_curriculum" in (node.tags or [])
        and (allow_public_default_curriculum or _has_public_grant(node))
    )


def _node_words(node: HCIRNode, lexicon_by_target: Mapping[str, list[str]]) -> list[str]:
    words: list[str] = []
    if isinstance(node, AcousticConceptNode):
        lbl = node.semantic_label or node.properties.get("semantic_label")
        if isinstance(lbl, str) and lbl:
            words.extend(_extract_tokens(lbl))
    elif isinstance(node, PhysicalEntityNode) and node.entity_type == "visual_text":
        ocr_d = node.properties.get("ocr")
        txt = str(
            node.properties.get("text")
            or node.name
            or (ocr_d.get("text") if isinstance(ocr_d, Mapping) else "")
            or ""
        )
        words.extend(_extract_tokens(txt))
    elif isinstance(node, EventNode) and node.event_kind == "acoustic_speech":
        txt = str(node.event_data.get("text") or node.event_data.get("transcript") or "")
        words.extend(_extract_tokens(txt))
    elif isinstance(node, PhysicalEntityNode) and node.name:
        lbl = node.properties.get("text") or node.properties.get("semantic_label")
        if isinstance(lbl, str) and lbl:
            words.extend(_extract_tokens(lbl))
    elif isinstance(node, WorldVariableNode):
        ch = str(node.variable_name or "")
        words.extend(_extract_tokens(ch))
    words.extend(lexicon_by_target.get(node.id, ()))
    return list(dict.fromkeys(w for w in words if w))


class MultimodalKnowledgeBridge:
    """Connects Vision, Motion, Audio, and Sensory subgraphs with Words and Book Knowledge."""

    def _collect_incident_neighbors(
        self, graph: CognitiveGraph, root_ids: Sequence[str], tenant_id: str, max_hops: int = 4
    ) -> set[str]:
        visited: set[str] = set(root_ids)
        frontier: list[str] = list(root_ids)
        allowed_edges = frozenset(
            {
                HCIREdgeType.CORRELATES_WITH,
                HCIREdgeType.CAUSES,
                HCIREdgeType.PART_OF,
                HCIREdgeType.IDENTIFIES,
                HCIREdgeType.CHANGES_STATE_OF,
                HCIREdgeType.LOCATED_IN,
                HCIREdgeType.BEFORE,
                HCIREdgeType.OVERLAPPING,
            }
        )
        acoustic_edges = frozenset({HCIREdgeType.INSTANCE_OF, HCIREdgeType.EXEMPLAR_OF})
        for _ in range(max_hops):
            next_frontier: list[str] = []
            for nid in frontier:
                cur_node = graph.get_node(nid)
                for edge in [*graph.edges_from(nid), *graph.edges_to(nid)]:
                    if edge.edge_type not in allowed_edges:
                        if edge.edge_type not in acoustic_edges:
                            continue
                        endpoints = [graph.get_node(pid) for pid in [*edge.sources, *edge.targets]]
                        if not isinstance(cur_node, AcousticConceptNode) and not any(
                            isinstance(ep, AcousticConceptNode) for ep in endpoints
                        ):
                            continue
                    for peer_id in [*edge.sources, *edge.targets]:
                        if peer_id in visited:
                            continue
                        pnode = graph.get_node(peer_id)
                        if pnode is None or pnode.scope.tenant_id != tenant_id:
                            continue
                        if isinstance(pnode, (ConceptNode, BeliefNode)) and not isinstance(
                            pnode, AcousticConceptNode
                        ):
                            continue
                        visited.add(peer_id)
                        next_frontier.append(peer_id)
            frontier = next_frontier
            if not frontier:
                break
        return visited

    def _related_beliefs_for_concept(
        self, graph: CognitiveGraph, concept: ConceptNode, *, tenant_id: str
    ) -> list[BeliefNode]:
        out: dict[str, BeliefNode] = {}
        norm_lbl = _norm_term(concept.label)
        prefix = f"t4_belief_{norm_lbl}_"
        tenant_prefix = f"book_{tenant_id}_t4_belief_{norm_lbl}_"
        for edge in [*graph.edges_from(concept.id), *graph.edges_to(concept.id)]:
            for nid in [*edge.sources, *edge.targets]:
                bnode = graph.get_node(nid)
                if isinstance(bnode, BeliefNode) and _is_readable_belief(bnode, tenant_id):
                    out[bnode.id] = bnode
        shared_beliefs: list[BeliefNode] = []
        for node in graph.all_nodes():
            if not _is_readable_belief(node, tenant_id) or not isinstance(node, BeliefNode):
                continue
            stmt_l = node.statement.lower()
            sent_l = str(node.properties.get("sentence") or "").lower()
            if (
                node.id.startswith(prefix)
                or node.id.startswith(tenant_prefix)
                or stmt_l.startswith(f"{concept.label.lower()} ")
                or f" {concept.label.lower()} " in f" {sent_l} "
            ):
                if node.scope.tenant_id == tenant_id:
                    out[node.id] = node
                else:
                    shared_beliefs.append(node)
        for b in shared_beliefs:
            if f"book_{tenant_id}_{b.id}" not in out:
                out[b.id] = b
        return sorted(out.values(), key=lambda b: b.id)

    def bind_scene_to_book_knowledge(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        lexicon: Any | None = None,
        ostensive_labels: Mapping[str, Sequence[str]] | None = None,
    ) -> KnowledgeBridgeResult:
        """Bind active 4-modality scene percepts to matching words, ``ConceptNode``s, and ``GroundedConceptNode``s."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="multimodal_knowledge_bridge",
            source_node="multimodal_knowledge_bridge",
        )

        # Build reverse map from target_id -> lexical tokens if GroundedLexicon is provided
        lex_by_target: dict[str, list[str]] = {}
        if lexicon is not None and hasattr(lexicon, "all_committed_senses"):
            for sense in lexicon.all_committed_senses():
                lex_by_target.setdefault(str(sense.target_id), []).append(str(sense.token).lower())
        if ostensive_labels:
            for nid, lbls in ostensive_labels.items():
                lex_by_target.setdefault(str(nid), []).extend(
                    tok for raw in lbls for tok in _extract_tokens(str(raw))
                )

        # Index readable book / semantic ConceptNodes by normalized label & token
        concepts_by_term: dict[str, list[ConceptNode]] = {}
        for node in graph.all_nodes():
            if not _is_readable_concept(node, tenant_id) or not isinstance(node, ConceptNode):
                continue
            for key in {_norm_term(node.label), *(_norm_term(t) for t in node.tags)}:
                if key:
                    concepts_by_term.setdefault(key, []).append(node)
        for lst in concepts_by_term.values():
            lst.sort(key=lambda c: c.id)

        # Gather active percepts in scene
        scene_nodes: list[HCIRNode] = [
            n
            for n in graph.all_nodes()
            if _node_matches_scene(n, tenant_id, scene_id)
            and _classify_node_modality(n) is not None
        ]

        concept_anchors: dict[str, tuple[ConceptNode, list[HCIRNode], list[str]]] = {}
        for pnode in scene_nodes:
            tokens = _node_words(pnode, lex_by_target)
            for tok in tokens:
                for cnode in concepts_by_term.get(_norm_term(tok), ()):
                    entry = concept_anchors.setdefault(cnode.id, (cnode, [], []))
                    if pnode not in entry[1]:
                        entry[1].append(pnode)
                    if tok not in entry[2]:
                        entry[2].append(tok)

        ops: list[TransactionOperation] = []
        linked_concepts: list[str] = []
        grounded_ids: list[str] = []
        linked_percepts: set[str] = set()
        bound_words: set[str] = set()

        existing_edges: set[tuple[HCIREdgeType, str, str]] = set()
        for e in graph.all_edges():
            for s in e.sources:
                for t in e.targets:
                    existing_edges.add((e.edge_type, s, t))

        for cid, (cnode, anchor_nodes, words) in sorted(concept_anchors.items()):
            # Guarantee constitutional tenant ownership for all committed edge endpoints.
            local_cid = (
                cid if cnode.scope.tenant_id == tenant_id else f"book_{tenant_id}_{cnode.id}"
            )
            if cnode.scope.tenant_id != tenant_id:
                local_cnode = ConceptNode(
                    id=local_cid,
                    scope=scope,
                    provenance=prov,
                    lifecycle=cnode.lifecycle,
                    label=cnode.label,
                    definition=cnode.definition,
                    domain=cnode.domain,
                    tags=list(cnode.tags),
                    properties={**cnode.properties, "source_concept_id": cnode.id},
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=local_cnode))

            for bnode in self._related_beliefs_for_concept(graph, cnode, tenant_id=tenant_id):
                if bnode.scope.tenant_id != tenant_id:
                    local_bid = f"book_{tenant_id}_{bnode.id}"
                    local_bnode = BeliefNode(
                        id=local_bid,
                        scope=scope,
                        provenance=prov,
                        lifecycle=bnode.lifecycle,
                        claim=bnode.claim,
                        statement=bnode.statement,
                        epistemic_confidence=bnode.epistemic_confidence,
                        belief_type=bnode.belief_type,
                        evidence_sources=list(bnode.evidence_sources),
                        tags=list(bnode.tags),
                        properties={**bnode.properties, "source_belief_id": bnode.id},
                    )
                    ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=local_bnode))

            linked_concepts.append(local_cid)
            bound_words.update(words)
            anchor_ids = [n.id for n in anchor_nodes]
            cluster_ids = self._collect_incident_neighbors(graph, anchor_ids, tenant_id, max_hops=4)
            linked_percepts.update(cluster_ids)

            vis_forms: list[str] = []
            mot_forms: list[str] = []
            aud_forms: list[str] = []
            sen_forms: list[str] = []
            for pid in sorted(cluster_ids):
                pn = graph.get_node(pid)
                if pn is None:
                    continue
                mod = _classify_node_modality(pn)
                if mod == "vision":
                    vis_forms.append(pid)
                elif mod == "motion":
                    mot_forms.append(pid)
                elif mod == "audio":
                    aud_forms.append(pid)
                elif mod == "sensory":
                    sen_forms.append(pid)

            gc_id = f"gc_{tenant_id}_{_norm_term(cnode.label)}"
            grounded_ids.append(gc_id)
            gc_node = GroundedConceptNode(
                id=gc_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED,
                concept_name=cnode.label,
                confidence=0.88,
                exemplar_count=len(cluster_ids),
                domain="multimodal_grounded",
                feature_prototype={
                    "book_concept_id": local_cid,
                    "source_concept_id": cid,
                    "words": sorted(set(words)),
                    "visual_node_ids": vis_forms,
                    "motion_node_ids": mot_forms,
                    "audio_node_ids": aud_forms,
                    "sensory_node_ids": sen_forms,
                },
                properties={
                    "scene_id": scene_id,
                    "book_concept_id": local_cid,
                    "source_concept_id": cid,
                    "words": sorted(set(words)),
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=gc_node))

            if (HCIREdgeType.SAME_AS, gc_id, local_cid) not in existing_edges:
                existing_edges.add((HCIREdgeType.SAME_AS, gc_id, local_cid))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_kb_same_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.SAME_AS,
                            sources=[gc_id],
                            targets=[local_cid],
                            weight=0.95,
                            properties={"scene_id": scene_id, "words": sorted(set(words))},
                            provenance=prov,
                        ),
                    )
                )

            for pid in sorted(cluster_ids):
                if (HCIREdgeType.INSTANCE_OF, pid, gc_id) not in existing_edges:
                    existing_edges.add((HCIREdgeType.INSTANCE_OF, pid, gc_id))
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_kb_inst_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.INSTANCE_OF,
                                sources=[pid],
                                targets=[gc_id],
                                weight=0.9,
                                properties={"scene_id": scene_id},
                                provenance=prov,
                            ),
                        )
                    )
                if (HCIREdgeType.OBSERVED_AS, pid, local_cid) not in existing_edges:
                    existing_edges.add((HCIREdgeType.OBSERVED_AS, pid, local_cid))
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_kb_obs_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.OBSERVED_AS,
                                sources=[pid],
                                targets=[local_cid],
                                weight=0.88,
                                properties={"scene_id": scene_id, "words": sorted(set(words))},
                                provenance=prov,
                            ),
                        )
                    )

            # Register words back into GroundedLexicon if provided
            if lexicon is not None and hasattr(lexicon, "commit_sense"):
                from hbllm.hcir.language.acquisition.lexical_hypothesis import LexicalTargetType

                for w in sorted(set(words)):
                    lexicon.commit_sense(
                        token=w,
                        target_type=LexicalTargetType.CONCEPT,
                        target_id=local_cid,
                        supporting_evidence_ids=sorted(cluster_ids),
                    )

        return KnowledgeBridgeResult(
            linked_concept_ids=tuple(sorted(linked_concepts)),
            grounded_concept_ids=tuple(sorted(grounded_ids)),
            linked_percept_ids=tuple(sorted(linked_percepts)),
            bound_words=tuple(sorted(bound_words)),
            operations=ops,
        )

    def commit_scene_to_book_knowledge(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str = "default",
        lexicon: Any | None = None,
        ostensive_labels: Mapping[str, Sequence[str]] | None = None,
    ) -> KnowledgeBridgeResult:
        res = self.bind_scene_to_book_knowledge(
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            lexicon=lexicon,
            ostensive_labels=ostensive_labels,
        )
        if res.operations:
            workspace.commit_operations(
                res.operations,
                author="multimodal_knowledge_bridge",
                tenant_id=tenant_id,
            )
        return res

    def verify_book_beliefs_against_perception(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
    ) -> tuple[list[BookEvidenceCheck], list[TransactionOperation]]:
        """Check numeric book ``BeliefNode`` claims against live linked measurements."""
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="multimodal_book_verifier",
            source_node="multimodal_book_verifier",
        )
        checks: list[BookEvidenceCheck] = []
        ops: list[TransactionOperation] = []
        checked_beliefs: set[str] = set()

        for node in graph.all_nodes():
            if not _is_readable_concept(node, tenant_id) or not isinstance(node, ConceptNode):
                continue
            # Collect live tenant percepts linked via OBSERVED_AS (or via GroundedConcept SAME_AS)
            linked_nodes: list[HCIRNode] = []
            for edge in graph.edges_to(node.id):
                if edge.edge_type == HCIREdgeType.OBSERVED_AS:
                    for sid in edge.sources:
                        sn = graph.get_node(sid)
                        if sn is not None and _node_matches_scene(sn, tenant_id, scene_id):
                            linked_nodes.append(sn)
            if not linked_nodes:
                continue

            # Extract numeric (with unit & recency!), discrete, and kinematic measurements
            numeric_vals: list[tuple[str, float, str, float]] = []
            discrete_vals: list[tuple[str, str]] = []
            motion_kinds: list[tuple[str, str]] = []
            for ln in linked_nodes:
                ts_val = float(getattr(getattr(ln, "provenance", None), "timestamp", 0.0) or 0.0)
                if isinstance(ln, WorldVariableNode):
                    if isinstance(ln.value, bool):
                        discrete_vals.append((ln.id, "true" if ln.value else "false"))
                    elif isinstance(ln.value, (int, float)):
                        numeric_vals.append((ln.id, float(ln.value), str(ln.unit or ""), ts_val))
                    elif isinstance(ln.value, str) and ln.value.strip():
                        discrete_vals.append((ln.id, _norm_term(ln.value)))
                elif isinstance(ln, EventNode) and ln.event_kind.startswith("sensory_"):
                    v = ln.event_data.get("value")
                    u = str(ln.event_data.get("unit") or "")
                    ev_ts = float(getattr(ln, "event_timestamp", ts_val) or ts_val)
                    if isinstance(v, bool):
                        discrete_vals.append((ln.id, "true" if v else "false"))
                    elif isinstance(v, (int, float)):
                        numeric_vals.append((ln.id, float(v), u, ev_ts))
                    elif isinstance(v, str) and v.strip():
                        discrete_vals.append((ln.id, _norm_term(v)))
                elif isinstance(ln, EventNode) and ln.event_kind.startswith("motion_"):
                    mform = ln.event_data.get("motion_form")
                    mkind = (
                        str(mform.get("op")).lower()
                        if isinstance(mform, Mapping) and mform.get("op")
                        else ln.event_kind.removeprefix("motion_").lower()
                    )
                    if mkind:
                        motion_kinds.append((ln.id, mkind))
                    if isinstance(mform, Mapping):
                        spd = float(mform.get("vx", 0.0)) ** 2 + float(mform.get("vy", 0.0)) ** 2
                        if spd > 0.0:
                            numeric_vals.append((ln.id, spd**0.5, "", ts_val))

            if not numeric_vals and not discrete_vals and not motion_kinds:
                continue

            for belief in self._related_beliefs_for_concept(graph, node, tenant_id=tenant_id):
                if belief.id in checked_beliefs:
                    continue
                checked_beliefs.add(belief.id)
                text_to_parse = str(belief.properties.get("sentence") or belief.statement or "")

                ev_id: str | None = None
                measured: float | str | None = None
                exp_sum = ""
                satisfied: bool | None = None
                delta = 1.0
                err_mag = 1.0

                up_m = _UPPER_BOUND_RE.search(text_to_parse)
                lo_m = _LOWER_BOUND_RE.search(text_to_parse)
                if numeric_vals and (up_m is not None or lo_m is not None):
                    if up_m is not None:
                        thresh = float(up_m.group(1) or up_m.group(3))
                        thresh_unit = str(up_m.group(2) or up_m.group(4) or "")
                        op_mode = "gt"
                        exp_sum = f"> {thresh}" + (f" {thresh_unit}" if thresh_unit else "")
                    else:
                        assert lo_m is not None
                        thresh = float(lo_m.group(1) or lo_m.group(3))
                        thresh_unit = str(lo_m.group(2) or lo_m.group(4) or "")
                        op_mode = "lt"
                        exp_sum = f"< {thresh}" + (f" {thresh_unit}" if thresh_unit else "")
                    # Prefer matching concept label, compatible physical unit, WorldVariableNode, and most-recent (MM-011).
                    c_norm = _norm_term(node.label)

                    def _rank_num(
                        item: tuple[str, float, str, float],
                    ) -> tuple[int, int, int, float, str]:
                        nid, mval, munit, mts = item
                        ok_u, _, _, _ = _check_unit_compatibility(mval, munit, thresh, thresh_unit)
                        name_match = 0 if (c_norm and c_norm in nid.lower()) else 1
                        return (
                            0 if ok_u else 1,
                            name_match,
                            0 if nid.startswith("var_") else 1,
                            -mts,
                            nid,
                        )

                    numeric_vals.sort(key=_rank_num)
                    ev_id, num_measured, meas_unit, _meas_ts = numeric_vals[0]
                    compat, cmp_meas, cmp_thresh, unit_err = _check_unit_compatibility(
                        num_measured, meas_unit, thresh, thresh_unit
                    )
                    if not compat:
                        checks.append(
                            BookEvidenceCheck(
                                belief_id=belief.id,
                                statement=belief.statement,
                                verdict="insufficient",
                                evidence_node_ids=(ev_id,),
                                measured_value=num_measured,
                                expected_summary=unit_err,
                            )
                        )
                        continue
                    measured = num_measured
                    satisfied = (
                        (cmp_meas >= cmp_thresh) if op_mode == "gt" else (cmp_meas <= cmp_thresh)
                    )
                    delta = abs(cmp_meas - cmp_thresh)
                    err_mag = min(1.0, delta / max(1.0, abs(cmp_thresh)))
                elif motion_kinds:
                    motion_match: tuple[str, bool] | None = None
                    for kind_val, pat in _MOTION_EXPECTATION_PATTERNS:
                        m = pat.search(text_to_parse)
                        if m is not None:
                            motion_match = (kind_val, bool(m.group("neg")))
                            break
                    if motion_match is not None:
                        expected_kind, negated = motion_match
                        ev_id, observed_kind = sorted(motion_kinds, key=lambda x: x[0])[0]
                        observed_set = {mk for _, mk in motion_kinds}
                        measured = observed_kind
                        satisfied = (
                            (expected_kind not in observed_set)
                            if negated
                            else (expected_kind in observed_set)
                        )
                        exp_sum = f"!= {expected_kind}" if negated else f"== {expected_kind}"
                elif discrete_vals:
                    disc_m = _DISCRETE_OP_RE.search(text_to_parse)
                    if disc_m is not None:
                        g_eq, g_is_not, g_neq, g_state_is, g_bare_is = disc_m.groups()
                        raw_expected = g_eq or g_is_not or g_neq or g_state_is or g_bare_is or ""
                        norm_expected = _norm_term(raw_expected)
                        if norm_expected and norm_expected not in _DISCRETE_STOP_WORDS:
                            negated = bool(g_is_not or g_neq)
                            discrete_vals.sort(
                                key=lambda item: (0 if item[0].startswith("var_") else 1, item[0])
                            )
                            ev_id, obs_disc = discrete_vals[0]
                            measured = obs_disc
                            satisfied = (
                                (obs_disc != norm_expected)
                                if negated
                                else (obs_disc == norm_expected)
                            )
                            exp_sum = f"!= {norm_expected}" if negated else f"== {norm_expected}"

                if satisfied is None or ev_id is None:
                    continue

                verdict = "supports" if satisfied else "contradicts"
                checks.append(
                    BookEvidenceCheck(
                        belief_id=belief.id,
                        statement=belief.statement,
                        verdict=verdict,
                        evidence_node_ids=(ev_id,),
                        measured_value=measured,
                        expected_summary=exp_sum,
                    )
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_bk_ver_{uuid.uuid4().hex[:10]}",
                            edge_type=(
                                HCIREdgeType.SUPPORTS if satisfied else HCIREdgeType.CONTRADICTS
                            ),
                            sources=[ev_id],
                            targets=[belief.id],
                            weight=0.92,
                            properties={
                                "scene_id": scene_id,
                                "measured_value": measured,
                                "expected": exp_sum,
                            },
                            provenance=prov,
                        ),
                    )
                )
                if not satisfied:
                    err_node = PredictionErrorNode(
                        id=f"pe_bk_{belief.id}_{uuid.uuid4().hex[:6]}",
                        scope=scope,
                        provenance=prov,
                        prediction_id=belief.id,
                        predicted_value={"expected": exp_sum, "statement": belief.statement},
                        observed_value={"measured": measured, "evidence_node_id": ev_id},
                        delta=delta,
                        error_magnitude=err_mag,
                        suspected_cause="book_claim_contradicted_by_live_perception",
                        properties={"scene_id": scene_id, "concept_id": node.id},
                    )
                    ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=err_node))

        return checks, ops

    def commit_book_verification(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str = "default",
    ) -> list[BookEvidenceCheck]:
        checks, ops = self.verify_book_beliefs_against_perception(
            workspace.graph, tenant_id=tenant_id, scene_id=scene_id
        )
        if ops:
            workspace.commit_operations(
                ops,
                author="multimodal_book_verifier",
                tenant_id=tenant_id,
            )
        return checks

    def recall_concept_modalities(
        self, graph: CognitiveGraph, concept_term: str, *, tenant_id: str
    ) -> MultimodalConceptProfile | None:
        """Look up a word or concept label and return its book knowledge + all 4 modalities."""
        norm = _norm_term(concept_term)
        candidates: list[ConceptNode] = []
        for node in graph.all_nodes():
            if not _is_readable_concept(node, tenant_id) or not isinstance(node, ConceptNode):
                continue
            if _norm_term(node.label) == norm or _norm_term(node.id) == norm:
                candidates.append(node)
        if not candidates:
            return None
        candidates.sort(key=lambda c: (0 if c.scope.tenant_id == tenant_id else 1, c.id))
        target_concept = candidates[0]

        beliefs = self._related_beliefs_for_concept(graph, target_concept, tenant_id=tenant_id)
        words: set[str] = {target_concept.label.lower()}
        vis: list[str] = []
        mot: list[str] = []
        aud: list[str] = []
        sen: list[str] = []

        for edge in graph.edges_to(target_concept.id):
            if edge.edge_type != HCIREdgeType.OBSERVED_AS:
                continue
            for w in edge.properties.get("words") or ():
                words.add(str(w).lower())
            for sid in edge.sources:
                pnode = graph.get_node(sid)
                if pnode is None or pnode.scope.tenant_id != tenant_id:
                    continue
                mod = _classify_node_modality(pnode)
                if mod == "vision":
                    vis.append(pnode.id)
                elif mod == "motion":
                    mot.append(pnode.id)
                elif mod == "audio":
                    aud.append(pnode.id)
                elif mod == "sensory":
                    sen.append(pnode.id)

        return MultimodalConceptProfile(
            concept_id=target_concept.id,
            label=target_concept.label,
            definition=target_concept.definition,
            words=tuple(sorted(words)),
            book_belief_ids=tuple(b.id for b in beliefs),
            book_statements=tuple(b.statement for b in beliefs),
            visual_node_ids=tuple(sorted(set(vis))),
            motion_node_ids=tuple(sorted(set(mot))),
            audio_node_ids=tuple(sorted(set(aud))),
            sensory_node_ids=tuple(sorted(set(sen))),
        )

    def recall_knowledge_for_percept(
        self, graph: CognitiveGraph, node_id: str, *, tenant_id: str
    ) -> PerceptKnowledgeSummary | None:
        """Reverse lookup from any visual, motion, audio, or sensory node to book knowledge & peers."""
        node = graph.get_node(node_id)
        if node is None or node.scope.tenant_id != tenant_id:
            return None
        mod = _classify_node_modality(node) or "unknown"

        concepts: dict[str, ConceptNode] = {}
        words: set[str] = set()
        for edge in graph.edges_from(node_id):
            if edge.edge_type != HCIREdgeType.OBSERVED_AS:
                continue
            for w in edge.properties.get("words") or ():
                words.add(str(w).lower())
            for tid in edge.targets:
                tn = graph.get_node(tid)
                if isinstance(tn, ConceptNode) and _is_readable_concept(tn, tenant_id):
                    concepts[tn.id] = tn
                    words.add(tn.label.lower())

        beliefs: dict[str, BeliefNode] = {}
        for c in concepts.values():
            for b in self._related_beliefs_for_concept(graph, c, tenant_id=tenant_id):
                beliefs[b.id] = b

        peers_by_mod: dict[str, list[str]] = {}
        for peer_id in sorted(
            self._collect_incident_neighbors(graph, [node_id], tenant_id, max_hops=2)
        ):
            if peer_id == node_id:
                continue
            pn = graph.get_node(peer_id)
            if pn is None:
                continue
            pmod = _classify_node_modality(pn)
            if pmod and pmod != mod:
                peers_by_mod.setdefault(pmod, []).append(peer_id)

        return PerceptKnowledgeSummary(
            node_id=node_id,
            modality=mod,
            words=tuple(sorted(words)),
            concept_ids=tuple(sorted(concepts.keys())),
            concept_labels=tuple(concepts[k].label for k in sorted(concepts.keys())),
            belief_ids=tuple(sorted(beliefs.keys())),
            belief_statements=tuple(beliefs[k].statement for k in sorted(beliefs.keys())),
            peer_modalities={k: tuple(sorted(set(v))) for k, v in sorted(peers_by_mod.items())},
        )


__all__ = [
    "BookEvidenceCheck",
    "KnowledgeBridgeResult",
    "MultimodalConceptProfile",
    "MultimodalKnowledgeBridge",
    "PerceptKnowledgeSummary",
]

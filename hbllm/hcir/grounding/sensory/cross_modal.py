"""Cross-Modal Binding Engine across Vision, Audio, and Universal Sensory subgraphs.

Finds temporally and scene-aligned nodes across modalities inside a single
``CognitiveGraph`` and emits pure ``TransactionOperation`` proposals creating
``HCIREdgeType.CORRELATES_WITH`` hyperedges (never mutating the graph directly).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.nodes import (
    AudioObservationNode,
    EventNode,
    HCIREdgeType,
    HCIRNode,
    ObservationNode,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance


@dataclass(frozen=True)
class CrossModalCorrelation:
    """Measurable cross-modal alignment between two HCIR nodes."""

    source_id: str
    target_id: str
    source_modality: str
    target_modality: str
    delta_time_s: float
    score: float
    scene_id: str


def _node_modality_and_time(node: HCIRNode) -> tuple[str, float, str] | None:
    if isinstance(node, VisualObservationNode):
        scene = str(
            node.raw_payload.get("scene_id") or node.properties.get("scene_id") or "default"
        )
        t = float(node.temporal_span.get("start_time", node.provenance.timestamp))
        return ("vision", t, scene)
    if isinstance(node, PhysicalEntityNode):
        scene = str(node.properties.get("scene_id") or "default")
        return ("vision", float(node.provenance.timestamp), scene)
    if isinstance(node, AudioObservationNode):
        scene = str(
            node.raw_payload.get("scene_id") or node.properties.get("scene_id") or "default"
        )
        return ("audio", float(node.start_time), scene)
    if isinstance(node, EventNode):
        scene = str(node.event_data.get("scene_id") or node.properties.get("scene_id") or "default")
        if node.event_kind.startswith("motion_"):
            return ("motion", float(node.event_timestamp), scene)
        if node.event_kind.startswith("acoustic_"):
            return ("audio", float(node.event_timestamp), scene)
        if node.event_kind.startswith("sensory_"):
            mod = str(node.event_data.get("modality") or "sensory")
            return (f"sensory:{mod}", float(node.event_timestamp), scene)
    if isinstance(node, ObservationNode) and node.modality in ("sensory", "motion"):
        scene = str(
            node.raw_payload.get("scene_id") or node.properties.get("scene_id") or "default"
        )
        t = float(node.temporal_span.get("start_time", node.provenance.timestamp))
        return (node.modality, t, scene)
    return None


def _modality_group(tag: str) -> str:
    if tag.startswith("sensory"):
        return "sensory"
    return tag


class CrossModalBindingEngine:
    """Computes cross-modal ``CORRELATES_WITH`` edges across Vision, Motion, Audio, and Sensory."""

    def __init__(self, max_temporal_gap_s: float = 2.0, min_score: float = 0.25) -> None:
        self._max_temporal_gap_s = max(0.01, float(max_temporal_gap_s))
        self._min_score = max(0.0, min(1.0, float(min_score)))

    def correlate_graph(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str | None = None,
        max_edges: int = 128,
    ) -> tuple[list[CrossModalCorrelation], list[TransactionOperation]]:
        """Identify cross-modal pairs in ``graph`` and return pure ``ADD_EDGE`` operations."""
        entries: list[tuple[HCIRNode, str, str, float, str]] = []
        for node in graph.all_nodes():
            if node.scope.tenant_id != tenant_id:
                continue
            info = _node_modality_and_time(node)
            if info is None:
                continue
            mod_tag, ts, n_scene = info
            if scene_id is not None and n_scene != scene_id:
                continue
            entries.append((node, mod_tag, _modality_group(mod_tag), ts, n_scene))

        # Prefer primary observation / root event anchors to avoid O(N^2) explosion.
        anchors = [
            e
            for e in entries
            if isinstance(
                e[0], (VisualObservationNode, AudioObservationNode, ObservationNode, EventNode)
            )
        ]

        existing_pairs: set[tuple[str, str]] = set()
        for edge in graph.edges.values():
            if edge.edge_type == HCIREdgeType.CORRELATES_WITH and edge.sources and edge.targets:
                existing_pairs.add((edge.sources[0], edge.targets[0]))
                existing_pairs.add((edge.targets[0], edge.sources[0]))

        prov = Provenance(
            created_by="cross_modal_binding_engine",
            source_node="cross_modal_binding_engine",
        )
        correlations: list[CrossModalCorrelation] = []
        ops: list[TransactionOperation] = []

        for i in range(len(anchors)):
            na, mod_a, grp_a, ta, scene_a = anchors[i]
            for j in range(i + 1, len(anchors)):
                nb, mod_b, grp_b, tb, scene_b = anchors[j]
                if grp_a == grp_b:
                    continue
                if scene_a != scene_b:
                    continue
                if (na.id, nb.id) in existing_pairs:
                    continue

                # Both ObservationNodes use real timestamps; EventNodes may use relative clip offsets [0..T].
                dt = abs(ta - tb)
                same_scene_obs = isinstance(na, ObservationNode) and isinstance(nb, ObservationNode)
                if dt <= self._max_temporal_gap_s:
                    score = max(0.0, 1.0 - (dt / self._max_temporal_gap_s))
                elif scene_a == scene_b and (
                    not same_scene_obs or isinstance(na, EventNode) or isinstance(nb, EventNode)
                ):
                    # Same synchronized scene snapshot across relative clip time & epoch observation time.
                    # Decay monotonically with temporal gap rather than using a fixed 0.75 constant.
                    score = max(
                        0.0, min(0.5, 1.0 / (1.0 + (dt / max(self._max_temporal_gap_s, 1e-6))))
                    )
                else:
                    continue

                if score < self._min_score:
                    continue

                corr = CrossModalCorrelation(
                    source_id=na.id,
                    target_id=nb.id,
                    source_modality=mod_a,
                    target_modality=mod_b,
                    delta_time_s=tb - ta,
                    score=score,
                    scene_id=scene_a,
                )
                correlations.append(corr)
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_xmod_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.CORRELATES_WITH,
                            sources=[na.id],
                            targets=[nb.id],
                            weight=score,
                            properties={
                                "source_modality": mod_a,
                                "target_modality": mod_b,
                                "delta_time_s": tb - ta,
                                "scene_id": scene_a,
                            },
                            provenance=prov,
                        ),
                    )
                )
                existing_pairs.add((na.id, nb.id))
                existing_pairs.add((nb.id, na.id))
                if len(ops) >= max_edges:
                    return correlations, ops

        return correlations, ops

    def commit_correlations(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str | None = None,
        max_edges: int = 128,
    ) -> list[CrossModalCorrelation]:
        """Correlate active modalities in ``workspace.graph`` and commit transactionally."""
        correlations, ops = self.correlate_graph(
            workspace.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            max_edges=max_edges,
        )
        if ops:
            workspace.commit_operations(
                ops,
                author="cross_modal_binding_engine",
                tenant_id=tenant_id,
            )
        return correlations

"""Cross-Modal Binding Engine across Vision, Audio, and Universal Sensory subgraphs.

Finds temporally and scene-aligned nodes across modalities inside a single
``CognitiveGraph`` and emits pure ``TransactionOperation`` proposals creating
``HCIREdgeType.CORRELATES_WITH`` hyperedges (never mutating the graph directly).
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.contracts.evidence import ClockDomain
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

_VALID_CLOCK_DOMAINS = frozenset(d.value for d in ClockDomain) | frozenset(
    {"epoch_utc", "monotonic_local", "media_relative", "logical_step", "external_provider"}
)


def _node_clock_domain(node: HCIRNode, timestamp: float) -> str:
    """Resolve explicit or conservatively inferred clock domain for *node*."""
    raw: Any = None
    if isinstance(node, EventNode):
        raw = node.event_data.get("clock_domain") or node.properties.get("clock_domain")
    elif isinstance(node, (VisualObservationNode, AudioObservationNode, ObservationNode)):
        raw = node.raw_payload.get("clock_domain") or node.properties.get("clock_domain")
    else:
        raw = node.properties.get("clock_domain")
    if isinstance(raw, ClockDomain):
        return raw.value
    if isinstance(raw, str) and raw.strip() in _VALID_CLOCK_DOMAINS:
        return raw.strip()
    if isinstance(node, EventNode) and timestamp < 1e8:
        return "media_relative"
    return "epoch_utc" if timestamp >= 1e8 else "media_relative"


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
    alignment_method: str = "synchronized_clock"
    confidence_kind: str = "calibrated_temporal"
    clock_domain: str = "epoch_utc"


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
        principal_id: str | None = None,
        scene_id: str | None = None,
        max_edges: int = 128,
        clock_offsets_s: dict[tuple[str, str], float] | None = None,
        allow_uncalibrated_scene_fallback: bool = False,
    ) -> tuple[list[CrossModalCorrelation], list[TransactionOperation]]:
        """Identify cross-modal pairs in ``graph`` and return pure ``ADD_EDGE`` operations."""
        entries: list[tuple[HCIRNode, str, str, float, str, str]] = []
        for node in graph.all_nodes():
            if node.scope.tenant_id != tenant_id:
                continue
            if principal_id is not None:
                owner = getattr(node.scope, "principal_id", None) or node.properties.get(
                    "owner_principal_id"
                )
                is_public = node.properties.get("visibility") == "public"
                if owner is not None and str(owner) != principal_id and not is_public:
                    continue
            info = _node_modality_and_time(node)
            if info is None:
                continue
            mod_tag, ts, n_scene = info
            if not math.isfinite(ts):
                continue
            if scene_id is not None and n_scene != scene_id:
                continue
            dom = _node_clock_domain(node, ts)
            entries.append((node, mod_tag, _modality_group(mod_tag), ts, n_scene, dom))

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
        offsets = clock_offsets_s or {}

        for i in range(len(anchors)):
            na, mod_a, grp_a, ta, scene_a, dom_a = anchors[i]
            for j in range(i + 1, len(anchors)):
                nb, mod_b, grp_b, tb, scene_b, dom_b = anchors[j]
                if grp_a == grp_b:
                    continue
                if scene_a != scene_b:
                    continue
                if (na.id, nb.id) in existing_pairs:
                    continue
                if not (math.isfinite(ta) and math.isfinite(tb)):
                    continue

                if dom_a == dom_b and dom_a != ClockDomain.UNKNOWN.value:
                    dt = abs(ta - tb)
                    if dt > self._max_temporal_gap_s:
                        continue
                    score = max(0.0, 1.0 - (dt / self._max_temporal_gap_s))
                    delta_signed = tb - ta
                    alignment_method = "synchronized_clock"
                    confidence_kind = "temporal_proximity"
                    eff_domain = dom_a
                else:
                    # Explicit calibrated offset mapping across distinct clock domains
                    offset: float | None = None
                    if (dom_a, dom_b) in offsets:
                        raw_off = offsets[(dom_a, dom_b)]
                        if (
                            isinstance(raw_off, (int, float))
                            and not isinstance(raw_off, bool)
                            and math.isfinite(float(raw_off))
                        ):
                            offset = float(raw_off)
                    elif (dom_b, dom_a) in offsets:
                        raw_off = offsets[(dom_b, dom_a)]
                        if (
                            isinstance(raw_off, (int, float))
                            and not isinstance(raw_off, bool)
                            and math.isfinite(float(raw_off))
                        ):
                            offset = -float(raw_off)

                    if offset is not None:
                        ta_mapped = ta + offset
                        dt = abs(ta_mapped - tb)
                        if dt > self._max_temporal_gap_s:
                            continue
                        score = max(0.0, 1.0 - (dt / self._max_temporal_gap_s))
                        delta_signed = tb - ta_mapped
                        alignment_method = "calibrated_clock_offset"
                        confidence_kind = "calibrated_temporal"
                        eff_domain = dom_b
                    elif allow_uncalibrated_scene_fallback:
                        dt = abs(ta - tb)
                        score = max(
                            0.0,
                            min(0.35, 1.0 / (1.0 + (dt / max(self._max_temporal_gap_s, 1e-6)))),
                        )
                        delta_signed = tb - ta
                        alignment_method = "uncalibrated_same_scene_fallback"
                        confidence_kind = "heuristic_scene_cooccurrence"
                        eff_domain = f"{dom_a}!={dom_b}"
                    else:
                        # Reject uncalibrated mixed clock domains by default (CU-011 / MM-005).
                        continue

                if score < self._min_score:
                    continue

                corr = CrossModalCorrelation(
                    source_id=na.id,
                    target_id=nb.id,
                    source_modality=mod_a,
                    target_modality=mod_b,
                    delta_time_s=delta_signed,
                    score=score,
                    scene_id=scene_a,
                    alignment_method=alignment_method,
                    confidence_kind=confidence_kind,
                    clock_domain=eff_domain,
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
                                "delta_time_s": delta_signed,
                                "scene_id": scene_a,
                                "alignment_method": alignment_method,
                                "confidence_kind": confidence_kind,
                                "source_clock_domain": dom_a,
                                "target_clock_domain": dom_b,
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
        principal_id: str | None = None,
        scene_id: str | None = None,
        max_edges: int = 128,
        clock_offsets_s: dict[tuple[str, str], float] | None = None,
        allow_uncalibrated_scene_fallback: bool = False,
    ) -> list[CrossModalCorrelation]:
        """Correlate active modalities in ``workspace.graph`` and commit transactionally."""
        correlations, ops = self.correlate_graph(
            workspace.graph,
            tenant_id=tenant_id,
            principal_id=principal_id,
            scene_id=scene_id,
            max_edges=max_edges,
            clock_offsets_s=clock_offsets_s,
            allow_uncalibrated_scene_fallback=allow_uncalibrated_scene_fallback,
        )
        if ops:
            workspace.commit_operations(
                ops,
                author="cross_modal_binding_engine",
                tenant_id=tenant_id,
            )
        return correlations

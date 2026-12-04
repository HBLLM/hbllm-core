"""Relational Structure and Object Graph Matching Engine (W038).

Implements structural correspondence between objects and relations across examples:
1. Object-Relational Scene Graph Construction:
   - Lifted object nodes with spatial, geometric, and topological attributes.
   - Directed relational edges: spatial displacement, containment, adjacency, collinearity.
2. Relational Invariant Signatures:
   - Position-invariant, color-invariant, and size-relative node representations.
   - Topological degree and relation histograms.
3. Graph Correspondence & Isomorphism Matching:
   - Resolves optimal object-to-object mapping across scene variations.
   - Handles transformations with differing positions, recoloring, or scaling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover

    def linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Greedy minimum-weight bipartite matching fallback when scipy is not installed."""
        rows, cols = cost_matrix.shape
        matched_rows: list[int] = []
        matched_cols: list[int] = []
        used_cols: set[int] = set()
        for r in range(rows):
            best_c = -1
            best_val = float("inf")
            for c in range(cols):
                if c not in used_cols and cost_matrix[r, c] < best_val:
                    best_val = cost_matrix[r, c]
                    best_c = c
            if best_c != -1:
                matched_rows.append(r)
                matched_cols.append(best_c)
                used_cols.add(best_c)
        return np.array(matched_rows, dtype=np.int64), np.array(matched_cols, dtype=np.int64)


from hbllm.hcir.nodes import FactNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.inferotemporal_segmentation import (
    InferotemporalSegmentationEngine,
    VentralObjectToken,
)

logger = logging.getLogger(__name__)


class SpatialRelation(StrEnum):
    """Categorical spatial and topological relations between object pairs."""

    CONTAINS = "CONTAINS"
    INSIDE = "INSIDE"
    ADJACENT = "ADJACENT"
    ABOVE = "ABOVE"
    BELOW = "BELOW"
    LEFT_OF = "LEFT_OF"
    RIGHT_OF = "RIGHT_OF"
    COLINEAR_H = "COLINEAR_H"
    COLINEAR_V = "COLINEAR_V"
    DISJOINT = "DISJOINT"


@dataclass
class RelationalEdge:
    """Directed edge encoding the spatial-structural relationship between two objects."""

    source_id: int
    target_id: int
    relation: SpatialRelation
    distance: float
    dx: float  # row displacement
    dy: float  # col displacement

    def to_causal_predicate(self) -> CausalPredicate:
        """Export relational edge as a declarative causal predicate."""
        return CausalPredicate(
            variable=f"relational_edge:{self.source_id}->{self.target_id}",
            operator="==",
            value=self.relation.value,
            relation=f"dist:{self.distance:.1f}",
            target_entity=f"dx:{self.dx:.1f}|dy:{self.dy:.1f}",
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction recording relational edge."""
        return [
            TransactionOperation(
                op=TransactionOp.ADD_EDGE,
                edge_id=f"rel_edge_{self.source_id}_{self.target_id}",
                edge_data={
                    "source": f"obj_{self.source_id}",
                    "target": f"obj_{self.target_id}",
                    "relation": self.relation.value,
                    "distance": self.distance,
                    "dx": self.dx,
                    "dy": self.dy,
                },
            )
        ]


@dataclass
class ObjectGraph:
    """Scene graph representing discrete objects and relational topology."""

    nodes: dict[int, VentralObjectToken] = field(default_factory=dict)
    edges: list[RelationalEdge] = field(default_factory=list)
    adjacency: dict[int, list[RelationalEdge]] = field(default_factory=dict)

    def add_node(self, token: VentralObjectToken) -> None:
        self.nodes[token.object_id] = token
        if token.object_id not in self.adjacency:
            self.adjacency[token.object_id] = []

    def add_edge(self, edge: RelationalEdge) -> None:
        self.edges.append(edge)
        self.adjacency[edge.source_id].append(edge)

    def to_causal_predicate(self) -> CausalPredicate:
        """Export object graph topology as a declarative causal predicate."""
        return CausalPredicate(
            variable="object_graph",
            operator="==",
            value=len(self.nodes),
            relation=f"edges:{len(self.edges)}",
            target_entity="scene_graph",
        )

    def export_causal_predicates(self) -> list[CausalPredicate]:
        """Export object graph summary and all directed relational edge predicates."""
        preds = [self.to_causal_predicate()]
        for edge in self.edges:
            preds.append(edge.to_causal_predicate())
        return preds

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transactions persisting object graph nodes and edges."""
        ops = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id="object_graph_summary",
                node_data=FactNode(
                    id="object_graph_summary",
                    properties={
                        "node_count": len(self.nodes),
                        "edge_count": len(self.edges),
                    },
                ).model_dump(mode="json"),
            )
        ]
        for edge in self.edges:
            ops.extend(edge.to_transaction_operations())
        return ops


@dataclass
class ObjectCorrespondence:
    """Mapped correspondence between an object in scene A and scene B."""

    src_object_id: int
    dst_object_id: int
    match_score: float
    matched_relations: int
    invariants_preserved: list[str] = field(default_factory=list)

    def to_causal_predicate(self) -> CausalPredicate:
        """Export object structural correspondence as a declarative causal predicate."""
        return CausalPredicate(
            variable=f"object_match:{self.src_object_id}->{self.dst_object_id}",
            operator="==",
            value=f"score:{self.match_score:.2f}",
            relation=f"relations:{self.matched_relations}",
            target_entity=f"invariants:{','.join(self.invariants_preserved)}",
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction recording structural object correspondence."""
        return [
            TransactionOperation(
                op=TransactionOp.ADD_EDGE,
                edge_id=f"corr_{self.src_object_id}_{self.dst_object_id}",
                edge_data={
                    "source": f"obj_{self.src_object_id}",
                    "target": f"obj_{self.dst_object_id}",
                    "relation": "STRUCTURAL_CORRESPONDENCE",
                    "match_score": self.match_score,
                    "matched_relations": self.matched_relations,
                    "invariants_preserved": list(self.invariants_preserved),
                },
            )
        ]


class RelationalGraphMatcher:
    """Constructs scene graphs and computes structural correspondences (W038)."""

    @classmethod
    def build_scene_graph(
        cls,
        grid: np.ndarray,
        bg_color: int | None = None,
        connectivity: int = 4,
    ) -> ObjectGraph:
        """Extract objects and compute all pair-wise relational edges."""
        tokens = InferotemporalSegmentationEngine.segment_objects(
            grid, background_feature=bg_color, connectivity=connectivity
        )
        graph = ObjectGraph()
        for t in tokens:
            graph.add_node(t)

        node_ids = list(graph.nodes.keys())
        for i, id_a in enumerate(node_ids):
            token_a = graph.nodes[id_a]
            ra, ca = token_a.centroid
            for id_b in node_ids[i + 1 :]:
                token_b = graph.nodes[id_b]
                rb, cb = token_b.centroid

                dr = rb - ra
                dc = cb - ca
                dist = float(np.hypot(dr, dc))

                # Compute relations from A -> B and B -> A
                rel_ab = cls._classify_relation(token_a, token_b, dr, dc)
                rel_ba = cls._classify_relation(token_b, token_a, -dr, -dc)

                graph.add_edge(
                    RelationalEdge(
                        source_id=id_a,
                        target_id=id_b,
                        relation=rel_ab,
                        distance=dist,
                        dx=dr,
                        dy=dc,
                    )
                )
                graph.add_edge(
                    RelationalEdge(
                        source_id=id_b,
                        target_id=id_a,
                        relation=rel_ba,
                        distance=dist,
                        dx=-dr,
                        dy=-dc,
                    )
                )

        return graph

    @classmethod
    def _classify_relation(
        cls,
        token_a: VentralObjectToken,
        token_b: VentralObjectToken,
        dr: float,
        dc: float,
    ) -> SpatialRelation:
        """Categorize topological and directional relationship between A and B."""
        # Containment check
        min_ra, min_ca, max_ra, max_ca = token_a.bounding_box
        min_rb, min_cb, max_rb, max_cb = token_b.bounding_box

        if min_ra <= min_rb and max_ra >= max_rb and min_ca <= min_cb and max_ca >= max_cb:
            return SpatialRelation.CONTAINS
        if min_rb <= min_ra and max_rb >= max_ra and min_cb <= min_ca and max_cb >= max_ca:
            return SpatialRelation.INSIDE

        # Adjacency check (distance between bounding boxes <= 1)
        dist_r = max(0, max(min_ra - max_rb, min_rb - max_ra))
        dist_c = max(0, max(min_ca - max_cb, min_cb - max_ca))
        if dist_r <= 1 and dist_c <= 1:
            return SpatialRelation.ADJACENT

        # Collinearity check
        if abs(dr) < 0.5:
            return SpatialRelation.COLINEAR_H
        if abs(dc) < 0.5:
            return SpatialRelation.COLINEAR_V

        # Dominant direction
        if abs(dr) >= abs(dc):
            return SpatialRelation.BELOW if dr > 0 else SpatialRelation.ABOVE
        return SpatialRelation.RIGHT_OF if dc > 0 else SpatialRelation.LEFT_OF

    @classmethod
    def match_graphs(
        cls,
        graph_a: ObjectGraph,
        graph_b: ObjectGraph,
        ignore_color: bool = True,
        ignore_scale: bool = True,
    ) -> list[ObjectCorrespondence]:
        """Find optimal bijective structural correspondence between nodes of graph_a and graph_b.

        Uses relational feature compatibility and bipartite Hungarian assignment.
        """
        nodes_a = list(graph_a.nodes.values())
        nodes_b = list(graph_b.nodes.values())

        if not nodes_a or not nodes_b:
            return []

        cost_matrix = np.zeros((len(nodes_a), len(nodes_b)), dtype=float)

        for i, na in enumerate(nodes_a):
            for j, nb in enumerate(nodes_b):
                cost = 0.0

                # 1. Color matching cost
                if not ignore_color:
                    if na.feature_id != nb.feature_id:
                        cost += 2.0

                # 2. Geometric aspect ratio and compactness cost
                cost += abs(na.aspect_ratio - nb.aspect_ratio) * 1.5
                if na.is_compact != nb.is_compact:
                    cost += 1.0

                # 3. Normalized area ratio cost
                if not ignore_scale:
                    area_diff = abs(na.area - nb.area) / max(na.area, nb.area, 1)
                    cost += area_diff * 2.0

                # 4. Relational structural degree compatibility
                deg_a = len(graph_a.adjacency.get(na.object_id, []))
                deg_b = len(graph_b.adjacency.get(nb.object_id, []))
                cost += abs(deg_a - deg_b) * 0.5

                # 5. Relational profile matching
                rels_a = {e.relation for e in graph_a.adjacency.get(na.object_id, [])}
                rels_b = {e.relation for e in graph_b.adjacency.get(nb.object_id, [])}
                jaccard = (
                    len(rels_a & rels_b) / max(len(rels_a | rels_b), 1)
                    if (rels_a or rels_b)
                    else 1.0
                )
                cost += (1.0 - jaccard) * 3.0

                cost_matrix[i, j] = cost

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        correspondences: list[ObjectCorrespondence] = []
        for r, c in zip(row_ind, col_ind):
            na = nodes_a[r]
            nb = nodes_b[c]
            match_cost = cost_matrix[r, c]
            match_score = float(max(0.0, 1.0 - (match_cost / 10.0)))

            invariants = []
            if na.feature_id == nb.feature_id:
                invariants.append("COLOR_PRESERVED")
            if abs(na.aspect_ratio - nb.aspect_ratio) < 0.2:
                invariants.append("SHAPE_PRESERVED")
            if na.is_compact == nb.is_compact:
                invariants.append("TOPOLOGY_PRESERVED")

            correspondences.append(
                ObjectCorrespondence(
                    src_object_id=na.object_id,
                    dst_object_id=nb.object_id,
                    match_score=match_score,
                    matched_relations=len(graph_a.adjacency.get(na.object_id, [])),
                    invariants_preserved=invariants,
                )
            )

        return correspondences

    @classmethod
    def detect_object_mutations(
        cls,
        graph_prev: ObjectGraph,
        graph_curr: ObjectGraph,
    ) -> dict[str, list[dict[str, Any]]]:
        """Detect dynamic object transformations (displacement, appearance, disappearance, recoloring)."""
        correspondences = cls.match_graphs(
            graph_prev, graph_curr, ignore_color=True, ignore_scale=True
        )
        matched_prev_ids = {c.src_object_id for c in correspondences if c.match_score >= 0.5}
        matched_curr_ids = {c.dst_object_id for c in correspondences if c.match_score >= 0.5}

        moved: list[dict[str, Any]] = []
        recolored: list[dict[str, Any]] = []

        for c in correspondences:
            if c.match_score < 0.5:
                continue
            prev_token = graph_prev.nodes.get(c.src_object_id)
            curr_token = graph_curr.nodes.get(c.dst_object_id)
            if prev_token is None or curr_token is None:
                continue

            dr = curr_token.centroid[0] - prev_token.centroid[0]
            dc = curr_token.centroid[1] - prev_token.centroid[1]
            if abs(dr) >= 0.5 or abs(dc) >= 0.5:
                moved.append(
                    {
                        "object_id": c.src_object_id,
                        "delta": (float(dr), float(dc)),
                        "from_pos": prev_token.centroid,
                        "to_pos": curr_token.centroid,
                        "match_score": c.match_score,
                    }
                )

            if prev_token.feature_id != curr_token.feature_id:
                recolored.append(
                    {
                        "object_id": c.src_object_id,
                        "old_feature": prev_token.feature_id,
                        "new_feature": curr_token.feature_id,
                        "match_score": c.match_score,
                    }
                )

        disappeared = [
            {"object_id": obj_id, "token": token}
            for obj_id, token in graph_prev.nodes.items()
            if obj_id not in matched_prev_ids
        ]
        appeared = [
            {"object_id": obj_id, "token": token}
            for obj_id, token in graph_curr.nodes.items()
            if obj_id not in matched_curr_ids
        ]

        return {
            "moved": moved,
            "recolored": recolored,
            "disappeared": disappeared,
            "appeared": appeared,
        }

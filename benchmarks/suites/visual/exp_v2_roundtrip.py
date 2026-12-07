"""Milestone V2 Benchmark: Epistemically Governed Visual Grounding & Round-Trip Evaluation.

Runs the end-to-end synthetic round-trip pipeline:
  GT Scene -> Render PNG -> ImageToSymbolicDeRenderer (hypothesis_only)
  -> VisualHypothesisCommitter (governed promotion + optional FrameTransform2D)
  -> SymbolicSceneProjector -> 4-Channel VisualVerificationMetrics (pixel, geometry, topology, semantic)
across 12 cases spanning geometric primitives, topological diagrams, transform invariance,
and epistemic governance/provenance integrity.
"""

from __future__ import annotations

import argparse
import io
import json
import math
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw

from hbllm.hcir.grounding.contracts.scene import (
    FrameTransform2D,
    GroundTruthVisualEntity,
    GroundTruthVisualRelation,
    OcrTextRegion,
    Transform2D,
)
from hbllm.hcir.grounding.scene import (
    ImageToSymbolicDeRenderer,
    SymbolicSceneProjector,
    VisualEvidenceBlobStore,
    VisualHypothesisCommitter,
)
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import (
    EntityLifecycle,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class VisualBenchmarkCaseResult:
    """Measured 4-channel verification & epistemic governance outcome for one V2 scene."""

    case_id: str
    family: str
    pixel_error: float
    geometry_error: float
    topology_error: float
    semantic_error: float | None
    primitive_f1: float
    mean_bbox_iou: float
    topology_f1: float
    graph_edit_distance: int
    identity_preserved_under_transform: bool
    provenance_complete: bool
    external_blob_isolated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "family": self.family,
            "pixel_error": self.pixel_error,
            "geometry_error": self.geometry_error,
            "topology_error": self.topology_error,
            "semantic_error": self.semantic_error,
            "primitive_f1": self.primitive_f1,
            "mean_bbox_iou": self.mean_bbox_iou,
            "topology_f1": self.topology_f1,
            "graph_edit_distance": self.graph_edit_distance,
            "identity_preserved_under_transform": self.identity_preserved_under_transform,
            "provenance_complete": self.provenance_complete,
            "external_blob_isolated": self.external_blob_isolated,
        }


@dataclass(frozen=True)
class VisualBenchmarkReport:
    """Aggregated V2 round-trip evaluation report across families and overall."""

    seed: int
    total_cases: int
    mean_pixel_error: float
    mean_geometry_error: float
    mean_topology_error: float
    mean_primitive_f1: float
    mean_bbox_iou: float
    mean_topology_f1: float
    mean_graph_edit_distance: float
    identity_invariance_rate: float
    provenance_completeness_rate: float
    blob_isolation_rate: float
    unlabeled_semantic_none_rate: float
    by_family: dict[str, dict[str, float]] = field(default_factory=dict)
    cases: tuple[VisualBenchmarkCaseResult, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "total_cases": self.total_cases,
            "mean_pixel_error": self.mean_pixel_error,
            "mean_geometry_error": self.mean_geometry_error,
            "mean_topology_error": self.mean_topology_error,
            "mean_primitive_f1": self.mean_primitive_f1,
            "mean_bbox_iou": self.mean_bbox_iou,
            "mean_topology_f1": self.mean_topology_f1,
            "mean_graph_edit_distance": self.mean_graph_edit_distance,
            "identity_invariance_rate": self.identity_invariance_rate,
            "provenance_completeness_rate": self.provenance_completeness_rate,
            "blob_isolation_rate": self.blob_isolation_rate,
            "unlabeled_semantic_none_rate": self.unlabeled_semantic_none_rate,
            "by_family": dict(self.by_family),
            "cases": [c.to_dict() for c in self.cases],
        }


def _render_gt_scene(
    specs: list[dict[str, Any]],
    *,
    width: int = 280,
    height: int = 200,
) -> tuple[bytes, tuple[GroundTruthVisualEntity, ...], tuple[OcrTextRegion, ...]]:
    img = Image.new("RGBA", (width, height), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    gt_ents: list[GroundTruthVisualEntity] = []
    ocrs: list[OcrTextRegion] = []
    for idx, s in enumerate(specs):
        kind = str(s["kind"])
        col = tuple(s.get("rgba", (59, 130, 246, 255)))
        if kind == "rect":
            x, y, w, h = float(s["x"]), float(s["y"]), float(s["w"]), float(s["h"])
            draw.rectangle([x, y, x + w, y + h], fill=col)
            gt_ents.append(GroundTruthVisualEntity(f"gt_{idx}", "rect", (x, y, w, h)))
        elif kind == "ellipse":
            x, y, w, h = float(s["x"]), float(s["y"]), float(s["w"]), float(s["h"])
            draw.ellipse([x, y, x + w, y + h], fill=col)
            gt_ents.append(GroundTruthVisualEntity(f"gt_{idx}", "ellipse", (x, y, w, h)))
        elif kind == "polygon":
            pts = [(float(px), float(py)) for px, py in s["points"]]
            draw.polygon(pts, fill=col)
            min_x = min(p[0] for p in pts)
            min_y = min(p[1] for p in pts)
            max_x = max(p[0] for p in pts)
            max_y = max(p[1] for p in pts)
            gt_ents.append(
                GroundTruthVisualEntity(
                    f"gt_{idx}", "polygon", (min_x, min_y, max_x - min_x, max_y - min_y)
                )
            )
        elif kind == "line":
            x1, y1, x2, y2 = float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"])
            lw = int(s.get("width", 4))
            draw.line([(x1, y1), (x2, y2)], fill=col, width=lw)
            min_x = min(x1, x2) - lw * 0.5
            min_y = min(y1, y2) - lw * 0.5
            max_x = max(x1, x2) + lw * 0.5
            max_y = max(y1, y2) + lw * 0.5
            gt_ents.append(
                GroundTruthVisualEntity(
                    f"gt_{idx}",
                    "line",
                    (min_x, min_y, max(4.0, max_x - min_x), max(4.0, max_y - min_y)),
                )
            )
        if "ocr" in s and s["ocr"]:
            txt = str(s["ocr"])
            ox, oy, ow, oh = (
                float(s["x"]) + 6.0,
                float(s["y"]) + 6.0,
                max(24.0, float(s["w"]) - 12.0),
                18.0,
            )
            ocrs.append(OcrTextRegion(text=txt, bbox=(ox, oy, ow, oh), confidence=0.96, lang="en"))
            gt_ents.append(
                GroundTruthVisualEntity(f"gt_ocr_{idx}", "text", (ox, oy, ow, oh), text=txt)
            )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), tuple(gt_ents), tuple(ocrs)


def _mean(vals: list[float]) -> float:
    return sum(vals) / float(len(vals)) if vals else 0.0


def run_v2_visual_roundtrip_benchmark(
    *, seed: int = 42, use_native: bool = True
) -> VisualBenchmarkReport:
    """Execute Milestone V2 12-case round-trip visual grounding benchmark."""
    blobs = VisualEvidenceBlobStore()
    de_renderer = ImageToSymbolicDeRenderer()
    committer = VisualHypothesisCommitter()
    projector = SymbolicSceneProjector()

    case_specs: list[
        tuple[str, str, list[dict[str, Any]], tuple[GroundTruthVisualRelation, ...], bool]
    ] = [
        # 1. geometric_primitives
        (
            "geom_rect_ellipse",
            "geometric_primitives",
            [
                {"kind": "rect", "x": 24, "y": 30, "w": 86, "h": 60, "rgba": (59, 130, 246, 255)},
                {
                    "kind": "ellipse",
                    "x": 165,
                    "y": 40,
                    "w": 76,
                    "h": 76,
                    "rgba": (244, 63, 94, 255),
                },
            ],
            (),
            False,
        ),
        (
            "geom_poly_rect",
            "geometric_primitives",
            [
                {
                    "kind": "polygon",
                    "points": [(65, 25), (115, 95), (20, 95)],
                    "rgba": (16, 185, 129, 255),
                },
                {"kind": "rect", "x": 155, "y": 45, "w": 85, "h": 70, "rgba": (245, 158, 11, 255)},
            ],
            (),
            False,
        ),
        (
            "geom_labeled_nodes",
            "geometric_primitives",
            [
                {
                    "kind": "rect",
                    "x": 25,
                    "y": 35,
                    "w": 92,
                    "h": 58,
                    "rgba": (37, 99, 235, 255),
                    "ocr": "ALPHA",
                },
                {
                    "kind": "rect",
                    "x": 162,
                    "y": 88,
                    "w": 92,
                    "h": 58,
                    "rgba": (22, 163, 74, 255),
                    "ocr": "BETA",
                },
            ],
            (
                GroundTruthVisualRelation("part_of", "gt_ocr_0", "gt_0"),
                GroundTruthVisualRelation("located_in", "gt_ocr_0", "gt_0"),
                GroundTruthVisualRelation("part_of", "gt_ocr_1", "gt_1"),
                GroundTruthVisualRelation("located_in", "gt_ocr_1", "gt_1"),
            ),
            False,
        ),
        # 2. topological_diagrams
        (
            "topo_located_in",
            "topological_diagrams",
            [
                {"kind": "rect", "x": 30, "y": 25, "w": 210, "h": 140, "rgba": (51, 65, 85, 255)},
                {
                    "kind": "ellipse",
                    "x": 95,
                    "y": 55,
                    "w": 72,
                    "h": 72,
                    "rgba": (56, 189, 248, 255),
                },
            ],
            (GroundTruthVisualRelation("located_in", "gt_1", "gt_0"),),
            False,
        ),
        (
            "topo_touching_pair",
            "topological_diagrams",
            [
                {"kind": "rect", "x": 36, "y": 52, "w": 84, "h": 80, "rgba": (59, 130, 246, 255)},
                {"kind": "rect", "x": 120, "y": 52, "w": 84, "h": 80, "rgba": (234, 88, 12, 255)},
            ],
            (GroundTruthVisualRelation("touching", "gt_0", "gt_1"),),
            False,
        ),
        (
            "topo_connected_flow",
            "topological_diagrams",
            [
                {"kind": "rect", "x": 20, "y": 60, "w": 75, "h": 54, "rgba": (37, 99, 235, 255)},
                {"kind": "rect", "x": 182, "y": 60, "w": 75, "h": 54, "rgba": (16, 185, 129, 255)},
                {
                    "kind": "line",
                    "x1": 94,
                    "y1": 87,
                    "x2": 184,
                    "y2": 87,
                    "rgba": (248, 250, 252, 255),
                    "width": 4,
                },
            ],
            (GroundTruthVisualRelation("connects", "gt_0", "gt_1"),),
            False,
        ),
        # 3. transform_invariance
        (
            "tf_shift_pair",
            "transform_invariance",
            [
                {"kind": "rect", "x": 28, "y": 28, "w": 80, "h": 56, "rgba": (99, 102, 241, 255)},
                {
                    "kind": "ellipse",
                    "x": 148,
                    "y": 40,
                    "w": 66,
                    "h": 66,
                    "rgba": (236, 72, 153, 255),
                },
            ],
            (),
            True,
        ),
        (
            "tf_contained_scale",
            "transform_invariance",
            [
                {"kind": "rect", "x": 24, "y": 22, "w": 195, "h": 135, "rgba": (71, 85, 105, 255)},
                {"kind": "rect", "x": 70, "y": 58, "w": 70, "h": 54, "rgba": (34, 197, 94, 255)},
            ],
            (GroundTruthVisualRelation("located_in", "gt_1", "gt_0"),),
            True,
        ),
        (
            "tf_connector_move",
            "transform_invariance",
            [
                {"kind": "rect", "x": 22, "y": 54, "w": 72, "h": 52, "rgba": (59, 130, 246, 255)},
                {"kind": "rect", "x": 175, "y": 54, "w": 72, "h": 52, "rgba": (249, 115, 22, 255)},
                {
                    "kind": "line",
                    "x1": 92,
                    "y1": 80,
                    "x2": 177,
                    "y2": 80,
                    "rgba": (226, 232, 240, 255),
                    "width": 4,
                },
            ],
            (GroundTruthVisualRelation("connects", "gt_0", "gt_1"),),
            True,
        ),
        # 4. epistemic_calibration
        (
            "epi_triple_shapes",
            "epistemic_calibration",
            [
                {"kind": "rect", "x": 20, "y": 24, "w": 68, "h": 50, "rgba": (59, 130, 246, 255)},
                {
                    "kind": "ellipse",
                    "x": 108,
                    "y": 30,
                    "w": 64,
                    "h": 64,
                    "rgba": (16, 185, 129, 255),
                },
                {"kind": "rect", "x": 190, "y": 110, "w": 68, "h": 50, "rgba": (244, 63, 94, 255)},
            ],
            (),
            False,
        ),
        (
            "epi_labeled_card",
            "epistemic_calibration",
            [
                {
                    "kind": "rect",
                    "x": 45,
                    "y": 40,
                    "w": 175,
                    "h": 95,
                    "rgba": (30, 64, 175, 255),
                    "ocr": "NODE_1",
                },
            ],
            (
                GroundTruthVisualRelation("part_of", "gt_ocr_0", "gt_0"),
                GroundTruthVisualRelation("located_in", "gt_ocr_0", "gt_0"),
            ),
            False,
        ),
        (
            "epi_polygon_badge",
            "epistemic_calibration",
            [
                {
                    "kind": "polygon",
                    "points": [(90, 26), (150, 96), (34, 96)],
                    "rgba": (168, 85, 247, 255),
                },
            ],
            (),
            False,
        ),
    ]

    results: list[VisualBenchmarkCaseResult] = []
    req_prov_keys = {
        "source_id",
        "source_hash",
        "extractor_id",
        "extractor_version",
        "source_region",
        "coordinate_frame_id",
        "confidence",
        "derived_from",
        "observed_at",
        "schema_version",
    }

    for case_id, family, shapes, gt_rels, test_transform in case_specs:
        tenant_id = f"vis_v2_{case_id}"
        png_bytes, gt_ents, ocr_regions = _render_gt_scene(shapes)

        ws = HCIRWorkspaceState()
        TransactionManager(ws, verification_stages=create_default_pipeline())

        # Always execute Stage 1+2 cleanly first (hypothesis_only -> ZERO premature PhysicalEntityNodes!).
        de_res = de_renderer.commit_to_workspace(
            ws,
            png_bytes,
            tenant_id=tenant_id,
            scene_id=case_id,
            ocr_regions=ocr_regions,
            commit_mode="hypothesis_only",
            evidence_store=blobs,
            use_native=use_native,
        )
        assert not [n for n in ws.graph.all_nodes() if isinstance(n, PhysicalEntityNode)], (
            "Stage 2 hypothesis_only must emit zero PhysicalEntityNodes"
        )

        # Stage 3 governed promotion.
        promo = committer.commit_promotions(
            ws, tenant_id=tenant_id, scene_id=case_id, min_confidence=0.60
        )
        assert promo.promoted_entity_ids

        # Verify provenance completeness & external blob isolation on every promoted entity.
        obs_node = ws.graph.get_node(de_res.observation_node_id)
        obs_ref = (
            str(obs_node.properties.get("evidence_ref") or "")
            if isinstance(obs_node, VisualObservationNode)
            else ""
        )
        blob_ok = (
            obs_ref.startswith(f"visual_blob://{tenant_id}/")
            and blobs.get_image(obs_ref, tenant_id=tenant_id) == png_bytes
            and blobs.get_image(obs_ref, tenant_id="unauthorized_tenant") is None
        )

        promoted_nodes = [
            ws.graph.get_node(eid)
            for eid in promo.promoted_entity_ids
            if isinstance(ws.graph.get_node(eid), PhysicalEntityNode)
        ]
        prov_ok = all(
            isinstance(n, PhysicalEntityNode)
            and req_prov_keys.issubset(set((n.properties.get("visual_provenance") or {}).keys()))
            for n in promoted_nodes
        )

        # Verify coordinate transform invariance when requested.
        id_preserved = True
        if test_transform:
            before_ids = tuple(
                sorted(n.id for n in promoted_nodes if isinstance(n, PhysicalEntityNode))
            )
            ft = FrameTransform2D(
                from_frame_id=de_res.coordinate_frame.frame_id
                if de_res.coordinate_frame
                else "img",
                to_frame_id="world_shifted",
                transform=Transform2D(tx=120.0, ty=60.0, rot=0.0, sx=1.25, sy=1.25),
            )
            committer.commit_frame_transform(
                ws, tenant_id=tenant_id, scene_id=case_id, frame_transform=ft
            )
            after_ids = tuple(
                sorted(
                    n.id
                    for n in ws.graph.all_nodes()
                    if isinstance(n, PhysicalEntityNode)
                    and n.scope.tenant_id == tenant_id
                    and n.entity_lifecycle != EntityLifecycle.FORGOTTEN
                )
            )
            id_preserved = before_ids == after_ids
            # Restore inverse transform back to image pixel frame so round-trip comparison stays in image_px!
            committer.commit_frame_transform(
                ws, tenant_id=tenant_id, scene_id=case_id, frame_transform=ft.inverse()
            )

        ver = projector.verify_analysis_by_synthesis(
            png_bytes,
            ws.graph,
            tenant_id=tenant_id,
            scene_id=case_id,
            threshold=0.25,
            ground_truth_entities=gt_ents,
            ground_truth_relations=gt_rels,
            use_native=use_native,
        )
        assert ver.metrics is not None
        m = ver.metrics
        results.append(
            VisualBenchmarkCaseResult(
                case_id=case_id,
                family=family,
                pixel_error=float(m.pixel_error),
                geometry_error=float(m.geometry_error),
                topology_error=float(m.topology_error),
                semantic_error=m.semantic_error,
                primitive_f1=float(m.primitive_f1 if m.primitive_f1 is not None else 0.0),
                mean_bbox_iou=float(m.mean_bbox_iou),
                topology_f1=float(m.topology_f1 if m.topology_f1 is not None else 0.0),
                graph_edit_distance=int(
                    m.graph_edit_distance if m.graph_edit_distance is not None else 0
                ),
                identity_preserved_under_transform=id_preserved,
                provenance_complete=prov_ok,
                external_blob_isolated=blob_ok,
            )
        )

    by_family: dict[str, dict[str, float]] = {}
    for fam in sorted({r.family for r in results}):
        sub = [r for r in results if r.family == fam]
        by_family[fam] = {
            "count": float(len(sub)),
            "mean_pixel_error": _mean([r.pixel_error for r in sub]),
            "mean_geometry_error": _mean([r.geometry_error for r in sub]),
            "mean_topology_error": _mean([r.topology_error for r in sub]),
            "mean_primitive_f1": _mean([r.primitive_f1 for r in sub]),
            "mean_bbox_iou": _mean([r.mean_bbox_iou for r in sub]),
            "mean_topology_f1": _mean([r.topology_f1 for r in sub]),
        }

    return VisualBenchmarkReport(
        seed=seed,
        total_cases=len(results),
        mean_pixel_error=_mean([r.pixel_error for r in results]),
        mean_geometry_error=_mean([r.geometry_error for r in results]),
        mean_topology_error=_mean([r.topology_error for r in results]),
        mean_primitive_f1=_mean([r.primitive_f1 for r in results]),
        mean_bbox_iou=_mean([r.mean_bbox_iou for r in results]),
        mean_topology_f1=_mean([r.topology_f1 for r in results]),
        mean_graph_edit_distance=_mean([float(r.graph_edit_distance) for r in results]),
        identity_invariance_rate=_mean(
            [1.0 if r.identity_preserved_under_transform else 0.0 for r in results]
        ),
        provenance_completeness_rate=_mean(
            [1.0 if r.provenance_complete else 0.0 for r in results]
        ),
        blob_isolation_rate=_mean([1.0 if r.external_blob_isolated else 0.0 for r in results]),
        unlabeled_semantic_none_rate=_mean(
            [1.0 if r.semantic_error is None else 0.0 for r in results]
        ),
        by_family=by_family,
        cases=tuple(results),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run V2 Visual Grounding Round-Trip Benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    # Deterministic math import guard kept intact
    _ = math.isfinite(1.0)
    report = run_v2_visual_roundtrip_benchmark(seed=args.seed, use_native=not args.python_only)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(
        f"Visual V2 Benchmark (seed={report.seed}, cases={report.total_cases}): "
        f"pixel_err={report.mean_pixel_error:.4f}, "
        f"geom_err={report.mean_geometry_error:.4f} (IoU={report.mean_bbox_iou:.4f}), "
        f"topo_err={report.mean_topology_error:.4f} (topo_F1={report.mean_topology_f1:.4f}, GED={report.mean_graph_edit_distance:.2f}), "
        f"prim_F1={report.mean_primitive_f1:.4f}, "
        f"identity={report.identity_invariance_rate:.2%}, "
        f"prov={report.provenance_completeness_rate:.2%}, "
        f"blobs={report.blob_isolation_rate:.2%}, "
        f"semantic_none={report.unlabeled_semantic_none_rate:.2%}"
    )
    for fam, stats in report.by_family.items():
        print(
            f"  [{fam}] n={int(stats['count'])} "
            f"pixel={stats['mean_pixel_error']:.4f}, IoU={stats['mean_bbox_iou']:.4f}, "
            f"prim_F1={stats['mean_primitive_f1']:.4f}, topo_F1={stats['mean_topology_f1']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

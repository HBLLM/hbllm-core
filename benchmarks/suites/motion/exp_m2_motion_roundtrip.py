"""Milestone M2 Benchmark: Epistemically Governed Video & Motion Round-Trip Evaluation.

Runs 12 deterministic cases across 6 families:
  - linear_translation
  - oscillation_and_rotation
  - ballistic_and_orbital
  - piecewise_segmentation
  - dyadic_interactions (approach, collide, recede)
  - video_frame_tracking (multi-frame PNG sequences + occlusion re-ID)
"""

from __future__ import annotations

import argparse
import io
import json
import math
from dataclasses import dataclass, field
from typing import Any

from PIL import Image, ImageDraw

from hbllm.hcir.grounding.contracts.motion_scene import (
    GroundTruthMotionEvent,
    MotionClipPacket,
    MotionTrackInput,
    TrajectoryKeyframe,
)
from hbllm.hcir.grounding.contracts.scene import FrameTransform2D, Transform2D
from hbllm.hcir.grounding.motion.committer import MotionHypothesisCommitter
from hbllm.hcir.grounding.motion.de_renderer import (
    VideoMotionToSymbolicDeRenderer,
    _extract_tracks_from_frames,
)
from hbllm.hcir.grounding.motion.evidence_store import MotionEvidenceBlobStore
from hbllm.hcir.grounding.motion.projector import SymbolicMotionProjector
from hbllm.hcir.nodes import EventNode, NodeLifecycle, ObservationNode, PhysicalEntityNode
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class MotionBenchmarkCaseResult:
    """Measured 4-channel verification & governance outcome for one M2 motion clip."""

    case_id: str
    family: str
    trajectory_error: float
    kinematic_error: float
    event_topology_error: float
    semantic_error: float | None
    event_f1: float
    identity_preserved_under_transform: bool
    provenance_complete: bool
    external_blob_isolated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "family": self.family,
            "trajectory_error": self.trajectory_error,
            "kinematic_error": self.kinematic_error,
            "event_topology_error": self.event_topology_error,
            "semantic_error": self.semantic_error,
            "event_f1": self.event_f1,
            "identity_preserved_under_transform": self.identity_preserved_under_transform,
            "provenance_complete": self.provenance_complete,
            "external_blob_isolated": self.external_blob_isolated,
        }


@dataclass(frozen=True)
class MotionBenchmarkReport:
    """Aggregated M2 round-trip evaluation report."""

    seed: int
    total_cases: int
    mean_trajectory_error: float
    mean_kinematic_error: float
    mean_event_topology_error: float
    mean_event_f1: float
    identity_invariance_rate: float
    provenance_completeness_rate: float
    blob_isolation_rate: float
    unlabeled_semantic_none_rate: float
    by_family: dict[str, dict[str, float]] = field(default_factory=dict)
    cases: tuple[MotionBenchmarkCaseResult, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "total_cases": self.total_cases,
            "mean_trajectory_error": self.mean_trajectory_error,
            "mean_kinematic_error": self.mean_kinematic_error,
            "mean_event_topology_error": self.mean_event_topology_error,
            "mean_event_f1": self.mean_event_f1,
            "identity_invariance_rate": self.identity_invariance_rate,
            "provenance_completeness_rate": self.provenance_completeness_rate,
            "blob_isolation_rate": self.blob_isolation_rate,
            "unlabeled_semantic_none_rate": self.unlabeled_semantic_none_rate,
            "by_family": dict(self.by_family),
            "cases": [c.to_dict() for c in self.cases],
        }


def _render_motion_frame(
    objects: list[tuple[float, float, float, float, tuple[int, int, int, int], str]],
    w: int = 240,
    h: int = 160,
) -> bytes:
    img = Image.new("RGBA", (w, h), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    for cx, cy, bw, bh, rgba, shape in objects:
        x0, y0, x1, y1 = cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5
        if shape == "ellipse":
            draw.ellipse([x0, y0, x1, y1], fill=rgba)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=rgba)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def run_m2_motion_roundtrip_benchmark(
    seed: int = 42, use_native: bool = True
) -> MotionBenchmarkReport:
    """Run all 12 deterministic M2 motion & video scenarios."""
    _ = seed
    t10 = [i * 0.1 for i in range(11)]
    t20 = [i * 0.1 for i in range(21)]

    # 2 multi-frame PNG video sequences
    vid_single = tuple(
        (
            ts,
            _render_motion_frame(
                [(35.0 + 130.0 * ts, 80.0, 28.0, 28.0, (37, 99, 235, 255), "rect")]
            ),
        )
        for ts in t10
    )
    vid_pair = tuple(
        (
            ts,
            _render_motion_frame(
                [
                    (30.0 + 60.0 * ts, 50.0, 26.0, 26.0, (16, 185, 129, 255), "ellipse"),
                    (200.0 - 50.0 * ts, 110.0, 28.0, 28.0, (245, 158, 11, 255), "rect"),
                ]
            ),
        )
        for ts in t10
    )
    vid_occl = tuple(
        (
            ts,
            _render_motion_frame(
                []
                if i in (4, 5)
                else [(30.0 + 140.0 * ts, 80.0, 28.0, 28.0, (37, 99, 235, 255), "rect")]
            ),
        )
        for i, ts in enumerate(t10)
    )

    specs: list[
        tuple[
            str, str, MotionClipPacket, list[MotionTrackInput] | None, list[GroundTruthMotionEvent]
        ]
    ] = [
        (
            "m2_linear_x",
            "linear_translation",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_m2_linear_x_mot_0",
                        keyframes=tuple(
                            TrajectoryKeyframe(t_s=ts, x=20.0 + 45.0 * ts, y=50.0) for ts in t10
                        ),
                    ),
                ),
                scene_id="sc_lin_x",
                timestamp_s=10.0,
            ),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_m2_linear_x_mot_0", kind="translate"
                )
            ],
        ),
        (
            "m2_linear_diag",
            "linear_translation",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_m2_linear_diag_mot_0",
                        keyframes=tuple(
                            TrajectoryKeyframe(t_s=ts, x=15.0 + 30.0 * ts, y=25.0 + 40.0 * ts)
                            for ts in t10
                        ),
                    ),
                ),
                scene_id="sc_lin_diag",
                timestamp_s=11.0,
            ),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_m2_linear_diag_mot_0", kind="translate"
                )
            ],
        ),
        (
            "m2_oscillate_x",
            "oscillation_and_rotation",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_m2_oscillate_x_mot_0",
                        keyframes=tuple(
                            TrajectoryKeyframe(
                                t_s=ts, x=100.0 + 30.0 * math.sin(2.0 * math.pi * 1.0 * ts), y=80.0
                            )
                            for ts in t20
                        ),
                    ),
                ),
                scene_id="sc_osc",
                timestamp_s=12.0,
            ),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_m2_oscillate_x_mot_0", kind="oscillate"
                )
            ],
        ),
        (
            "m2_rotate_spin",
            "oscillation_and_rotation",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_m2_rotate_spin_mot_0",
                        keyframes=tuple(
                            TrajectoryKeyframe(t_s=ts, x=100.0, y=90.0, rot=1.2 * ts) for ts in t10
                        ),
                    ),
                ),
                scene_id="sc_rot",
                timestamp_s=13.0,
            ),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_m2_rotate_spin_mot_0", kind="rotate"
                )
            ],
        ),
        (
            "m2_dyad_collide",
            "dyadic_interactions",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_a",
                        keyframes=tuple(
                            TrajectoryKeyframe(t_s=ts, x=20.0 + 80.0 * ts, y=80.0) for ts in t10
                        ),
                    ),
                    MotionTrackInput(
                        track_id="trk_1",
                        entity_id="ent_b",
                        keyframes=tuple(
                            TrajectoryKeyframe(t_s=ts, x=180.0 - 80.0 * ts, y=80.0) for ts in t10
                        ),
                    ),
                ),
                scene_id="sc_col",
                timestamp_s=14.0,
            ),
            None,
            [
                GroundTruthMotionEvent(event_id="gt1", entity_id="ent_a", kind="translate"),
                GroundTruthMotionEvent(event_id="gt2", entity_id="ent_b", kind="translate"),
                GroundTruthMotionEvent(event_id="gt3", entity_id="ent_a", kind="collide"),
            ],
        ),
        (
            "m2_dyad_recede",
            "dyadic_interactions",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_l",
                        keyframes=tuple(
                            TrajectoryKeyframe(t_s=ts, x=90.0 - 50.0 * ts, y=80.0) for ts in t10
                        ),
                    ),
                    MotionTrackInput(
                        track_id="trk_1",
                        entity_id="ent_r",
                        keyframes=tuple(
                            TrajectoryKeyframe(t_s=ts, x=110.0 + 50.0 * ts, y=80.0) for ts in t10
                        ),
                    ),
                ),
                scene_id="sc_rec",
                timestamp_s=15.0,
            ),
            None,
            [
                GroundTruthMotionEvent(event_id="gt1", entity_id="ent_l", kind="translate"),
                GroundTruthMotionEvent(event_id="gt2", entity_id="ent_r", kind="translate"),
                GroundTruthMotionEvent(event_id="gt3", entity_id="ent_l", kind="recede"),
            ],
        ),
        (
            "m2_video_single",
            "video_frame_tracking",
            MotionClipPacket(frames_png=vid_single, fps=10.0, scene_id="sc_vid1", timestamp_s=16.0),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_sc_vid1_mot_0", kind="translate"
                )
            ],
        ),
        (
            "m2_video_pair",
            "video_frame_tracking",
            MotionClipPacket(frames_png=vid_pair, fps=10.0, scene_id="sc_vid2", timestamp_s=17.0),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_sc_vid2_mot_0", kind="translate"
                ),
                GroundTruthMotionEvent(
                    event_id="gt2", entity_id="ent_sc_vid2_mot_1", kind="translate"
                ),
                GroundTruthMotionEvent(
                    event_id="gt3", entity_id="ent_sc_vid2_mot_0", kind="approach"
                ),
            ],
        ),
        (
            "m2_ballistic_parabola",
            "ballistic_and_orbital",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_sc_ballistic_mot_0",
                        keyframes=tuple(
                            TrajectoryKeyframe(
                                t_s=ts,
                                x=10.0 + 40.0 * ts,
                                y=120.0 - 60.0 * ts + 40.0 * ts * ts,
                            )
                            for ts in t10
                        ),
                    ),
                ),
                scene_id="sc_ballistic",
                timestamp_s=18.0,
            ),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_sc_ballistic_mot_0", kind="translate"
                )
            ],
        ),
        (
            "m2_circular_orbit",
            "ballistic_and_orbital",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_sc_orbit_mot_0",
                        keyframes=tuple(
                            TrajectoryKeyframe(
                                t_s=ts,
                                x=100.0 + 40.0 * math.cos(2.0 * math.pi * 0.5 * ts),
                                y=100.0 + 40.0 * math.sin(2.0 * math.pi * 0.5 * ts),
                            )
                            for ts in t20
                        ),
                    ),
                ),
                scene_id="sc_orbit",
                timestamp_s=19.0,
            ),
            None,
            [GroundTruthMotionEvent(event_id="gt1", entity_id="ent_sc_orbit_mot_0", kind="orbit")],
        ),
        (
            "m2_piecewise_stop_go",
            "piecewise_segmentation",
            MotionClipPacket(
                tracks=(
                    MotionTrackInput(
                        track_id="trk_0",
                        entity_id="ent_sc_stopgo_mot_0",
                        keyframes=tuple(
                            TrajectoryKeyframe(
                                t_s=ts,
                                x=30.0 if ts <= 1.0 else 30.0 + 60.0 * (ts - 1.0),
                                y=70.0,
                            )
                            for ts in t20
                        ),
                    ),
                ),
                scene_id="sc_stopgo",
                timestamp_s=20.0,
            ),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_sc_stopgo_mot_0", kind="rest"
                ),
                GroundTruthMotionEvent(
                    event_id="gt2", entity_id="ent_sc_stopgo_mot_0", kind="translate"
                ),
            ],
        ),
        (
            "m2_video_occluded_reid",
            "video_frame_tracking",
            MotionClipPacket(
                frames_png=vid_occl, fps=10.0, scene_id="sc_vid_occl", timestamp_s=21.0
            ),
            None,
            [
                GroundTruthMotionEvent(
                    event_id="gt1", entity_id="ent_sc_vid_occl_mot_0", kind="translate"
                )
            ],
        ),
    ]

    de_renderer = VideoMotionToSymbolicDeRenderer()
    committer = MotionHypothesisCommitter()
    projector = SymbolicMotionProjector()
    store = MotionEvidenceBlobStore()
    req_prov = {
        "source_id",
        "source_hash",
        "extractor_id",
        "extractor_version",
        "track_id",
        "coordinate_frame_id",
        "confidence",
        "derived_from",
        "observed_at",
        "schema_version",
    }

    results: list[MotionBenchmarkCaseResult] = []
    for case_id, family, clip, _, gt_events in specs:
        tenant_id = f"bench_{case_id}"
        scene_id = clip.scene_id
        ws = HCIRWorkspaceState()

        de_res = de_renderer.de_render(
            clip,
            tenant_id=tenant_id,
            scene_id=scene_id,
            commit_mode="hypothesis_only",
            evidence_store=store,
            use_native=use_native,
        )
        ws.commit_operations(de_res.operations, author="m2_bench", tenant_id=tenant_id)
        committer.commit_promotions(ws, tenant_id=tenant_id, scene_id=scene_id, min_confidence=0.50)

        obs = ws.graph.get_node(de_res.observation_node_id)
        blob_ok = (
            isinstance(obs, ObservationNode)
            and str(obs.properties.get("evidence_ref", "")).startswith(
                f"motion_blob://{tenant_id}/"
            )
            and "frames_png" not in obs.raw_payload
            and store.get_clip_bytes(de_res.evidence_ref, tenant_id="other_tenant") is None
            and store.get_clip_bytes(de_res.evidence_ref, tenant_id=tenant_id) is not None
        )

        ev_nodes = [
            n
            for n in ws.graph.all_nodes()
            if isinstance(n, EventNode)
            and n.scope.tenant_id == tenant_id
            and n.event_kind.startswith("motion_")
            and n.lifecycle != NodeLifecycle.FORGOTTEN
        ]
        prov_ok = bool(ev_nodes) and all(
            isinstance(e.properties.get("motion_provenance"), dict)
            and req_prov <= set(e.properties["motion_provenance"].keys())
            for e in ev_nodes
        )

        eval_tracks = list(clip.tracks)
        if not eval_tracks and clip.frames_png:
            eval_tracks = _extract_tracks_from_frames(
                clip.frames_png, scene_id=scene_id, use_native=use_native
            )

        ver = projector.verify_analysis_by_synthesis(
            eval_tracks,
            ws.graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            ground_truth_events=gt_events,
        )
        assert ver.metrics is not None

        # Coordinate-frame transform identity invariance check
        ids_before = tuple(
            sorted(
                n.id
                for n in ws.graph.all_nodes()
                if isinstance(n, PhysicalEntityNode) and n.scope.tenant_id == tenant_id
            )
        )
        tf = FrameTransform2D(
            from_frame_id=clip.frame_id,
            to_frame_id="world_shifted",
            transform=Transform2D(tx=15.0, ty=-10.0, rot=0.25, sx=1.0, sy=1.0),
        )
        committer.commit_frame_transform(
            ws, tenant_id=tenant_id, scene_id=scene_id, frame_transform=tf
        )
        ids_after = tuple(
            sorted(
                n.id
                for n in ws.graph.all_nodes()
                if isinstance(n, PhysicalEntityNode) and n.scope.tenant_id == tenant_id
            )
        )
        id_ok = bool(ids_before) and ids_before == ids_after

        results.append(
            MotionBenchmarkCaseResult(
                case_id=case_id,
                family=family,
                trajectory_error=ver.metrics.trajectory_error,
                kinematic_error=ver.metrics.kinematic_error,
                event_topology_error=ver.metrics.event_topology_error,
                semantic_error=ver.metrics.semantic_error,
                event_f1=ver.metrics.event_f1 if ver.metrics.event_f1 is not None else 0.0,
                identity_preserved_under_transform=id_ok,
                provenance_complete=prov_ok,
                external_blob_isolated=blob_ok,
            )
        )

    n = max(1, len(results))
    by_family: dict[str, dict[str, float]] = {}
    for fam in sorted({r.family for r in results}):
        sub = [r for r in results if r.family == fam]
        k = float(len(sub))
        by_family[fam] = {
            "count": k,
            "mean_trajectory_error": sum(r.trajectory_error for r in sub) / k,
            "mean_kinematic_error": sum(r.kinematic_error for r in sub) / k,
            "mean_event_f1": sum(r.event_f1 for r in sub) / k,
        }

    return MotionBenchmarkReport(
        seed=seed,
        total_cases=len(results),
        mean_trajectory_error=sum(r.trajectory_error for r in results) / float(n),
        mean_kinematic_error=sum(r.kinematic_error for r in results) / float(n),
        mean_event_topology_error=sum(r.event_topology_error for r in results) / float(n),
        mean_event_f1=sum(r.event_f1 for r in results) / float(n),
        identity_invariance_rate=sum(1 for r in results if r.identity_preserved_under_transform)
        / float(n),
        provenance_completeness_rate=sum(1 for r in results if r.provenance_complete) / float(n),
        blob_isolation_rate=sum(1 for r in results if r.external_blob_isolated) / float(n),
        unlabeled_semantic_none_rate=sum(1 for r in results if r.semantic_error is None) / float(n),
        by_family=by_family,
        cases=tuple(results),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HBLLM Motion/Video V2 Round-Trip Benchmark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--python-only", action="store_true")
    args = parser.parse_args()

    rep = run_m2_motion_roundtrip_benchmark(seed=args.seed, use_native=not args.python_only)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(
            f"Motion M2 Benchmark (seed={rep.seed}, cases={rep.total_cases}): "
            f"traj_err={rep.mean_trajectory_error:.4f}, kin_err={rep.mean_kinematic_error:.4f}, "
            f"topo_err={rep.mean_event_topology_error:.4f}, ev_F1={rep.mean_event_f1:.4f}, "
            f"identity={rep.identity_invariance_rate * 100:.2f}%, prov={rep.provenance_completeness_rate * 100:.2f}%, "
            f"blobs={rep.blob_isolation_rate * 100:.2f}%, semantic_none={rep.unlabeled_semantic_none_rate * 100:.2f}%"
        )


if __name__ == "__main__":
    main()

"""Motion & Video V2 (M2) unit & benchmark tests."""

from __future__ import annotations

import io
import math

from PIL import Image, ImageDraw

from benchmarks.suites.motion import run_m2_motion_roundtrip_benchmark
from hbllm.hcir.grounding.contracts.motion_scene import (
    GroundTruthMotionEvent,
    MotionClipPacket,
    MotionNode,
    MotionOp,
    MotionTrackInput,
    TrajectoryKeyframe,
)
from hbllm.hcir.grounding.contracts.scene import FrameTransform2D, Transform2D
from hbllm.hcir.grounding.motion import (
    MotionEvidenceBlobStore,
    MotionHypothesisCommitter,
    SymbolicMotionProjector,
    VideoMotionToSymbolicDeRenderer,
    evaluate_motion_verification,
)
from hbllm.hcir.nodes import EventNode, ObservationNode, PhysicalEntityNode
from hbllm.hcir.workspace import HCIRWorkspaceState


def _render_frame(x: float, y: float) -> bytes:
    img = Image.new("RGBA", (200, 140), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([x - 14, y - 14, x + 14, y + 14], fill=(16, 185, 129, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_m2_video_frame_tracking_promotion_transform_and_scene_keyframes() -> None:
    """M2: Video frames -> 3-stage promotion -> frame transform invariance -> animated ScenePatches."""
    ws = HCIRWorkspaceState()
    store = MotionEvidenceBlobStore()
    frames = tuple((i * 0.1, _render_frame(30.0 + 12.0 * i, 70.0)) for i in range(8))
    clip = MotionClipPacket(frames_png=frames, fps=10.0, scene_id="vid_1", timestamp_s=10.0)

    de_res = VideoMotionToSymbolicDeRenderer().de_render(
        clip,
        tenant_id="t_vid",
        scene_id="vid_1",
        commit_mode="hypothesis_only",
        evidence_store=store,
    )
    assert de_res.tracks_count == 1
    assert de_res.entity_ids == [] and de_res.event_ids == []
    assert de_res.evidence_ref.startswith("motion_blob://t_vid/")
    assert store.get_clip_bytes(de_res.evidence_ref, tenant_id="other") is None
    ws.commit_operations(de_res.operations, author="test_m2", tenant_id="t_vid")

    committer = MotionHypothesisCommitter()
    promo = committer.commit_promotions(ws, tenant_id="t_vid", scene_id="vid_1")
    assert promo.promoted_entity_ids == ["ent_vid_1_mot_0"]
    assert isinstance(ws.graph.get_node(de_res.observation_node_id), ObservationNode)

    # Coordinate frame transform keeps entity ID invariant while updating velocity/origin
    tf = FrameTransform2D(
        from_frame_id="world_2d",
        to_frame_id="rotated_stage",
        transform=Transform2D(tx=50.0, ty=25.0, rot=math.pi * 0.5, sx=1.0, sy=1.0),
    )
    committer.commit_frame_transform(ws, tenant_id="t_vid", scene_id="vid_1", frame_transform=tf)
    ent = ws.graph.get_node("ent_vid_1_mot_0")
    assert isinstance(ent, PhysicalEntityNode)
    assert ent.properties["coordinate_frame_id"] == "rotated_stage"

    projector = SymbolicMotionProjector()
    patch = projector.project_diff(ws.graph, tenant_id="t_vid", scene_id="vid_1", full=True)
    anim_frames = projector.project_to_scene_keyframes(patch, [0.0, 0.2, 0.4])
    assert len(anim_frames) == 3
    assert all(f.ops and f.ops[0].id == "ent_vid_1_mot_0" for f in anim_frames)


def test_m2_four_channel_metrics_and_benchmark() -> None:
    """M2: 4-channel verification (semantic_error=None when unlabeled) & full M2 benchmark."""
    ws = HCIRWorkspaceState()
    t_vals = [i * 0.1 for i in range(11)]
    trk = MotionTrackInput(
        track_id="trk_0",
        entity_id="ent_ball",
        keyframes=tuple(TrajectoryKeyframe(t_s=ts, x=10.0 + 40.0 * ts, y=30.0) for ts in t_vals),
    )
    clip = MotionClipPacket(tracks=(trk,), scene_id="m_eval", timestamp_s=1.0)
    de_res = VideoMotionToSymbolicDeRenderer().de_render(clip, tenant_id="t_m2", scene_id="m_eval")
    ws.commit_operations(de_res.operations, author="test_m2", tenant_id="t_m2")

    proj = SymbolicMotionProjector()
    ver = proj.verify_analysis_by_synthesis([trk], ws.graph, tenant_id="t_m2", scene_id="m_eval")
    assert ver.passed is True and ver.metrics is not None
    assert ver.metrics.trajectory_error < 1e-6
    assert ver.metrics.semantic_error is None

    # With labeled GT
    ev_nodes = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, EventNode) and n.event_kind.startswith("motion_")
    ]
    labeled = evaluate_motion_verification(
        [trk],
        ver.reconstructed_by_entity,
        ws.graph,
        tenant_id="t_m2",
        scene_id="m_eval",
        ground_truth_events=[
            GroundTruthMotionEvent(
                event_id="gt1", entity_id="ent_ball", kind="translate", semantic_label="gliding"
            )
        ],
        predicted_semantic_labels={ev_nodes[0].id: "gliding"},
    )
    assert labeled.semantic_error == 0.0 and labeled.event_f1 == 1.0

    # Hash check
    assert (
        MotionNode(op=MotionOp.REST, id="r", x0=-0.0).content_hash()
        == MotionNode(op=MotionOp.REST, id="r", x0=0.0).content_hash()
    )

    report = run_m2_motion_roundtrip_benchmark(seed=42, use_native=True)
    assert report.total_cases == 8
    assert report.mean_trajectory_error < 0.05
    assert report.mean_event_f1 >= 0.95
    assert report.identity_invariance_rate == 1.0
    assert report.provenance_completeness_rate == 1.0
    assert report.blob_isolation_rate == 1.0
    assert report.unlabeled_semantic_none_rate == 1.0

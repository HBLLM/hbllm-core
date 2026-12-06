"""V2 Milestone tests: Epistemically Governed Visual Grounding, 4-Channel Metrics,
Round-Trip Benchmark, and Hardened Canvas Hub / WebSocket Security.
"""

from __future__ import annotations

import io
import math
import time

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from starlette.websockets import WebSocketDisconnect

from benchmarks.suites.visual import run_v2_visual_roundtrip_benchmark
from hbllm.hcir.grounding.contracts.scene import (
    CanvasEventOrigin,
    CoordinateFrameSpec,
    FrameTransform2D,
    GroundTruthVisualEntity,
    OcrTextRegion,
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    ShapeNode,
    ShapeOp,
    ShapeStyle,
    Transform2D,
)
from hbllm.hcir.grounding.scene import (
    ImageToSymbolicDeRenderer,
    SymbolicSceneProjector,
    VisualEvidenceBlobStore,
    VisualHypothesisCommitter,
    evaluate_visual_verification,
)
from hbllm.hcir.nodes import (
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.canvas import (
    CanvasRevisionConflictError,
    CanvasSessionHub,
    get_canvas_hub,
)
from hbllm.serving.studio.canvas import (
    router as canvas_router,
)


def _make_doc_and_diagram_png() -> bytes:
    img = Image.new("RGBA", (320, 220), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 280, 90], fill=(37, 99, 235, 255))
    draw.ellipse([30, 120, 110, 200], fill=(16, 185, 129, 255))
    draw.rectangle([170, 120, 270, 200], fill=(245, 158, 11, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_v2_p0_canonical_hash_frames_ocr_and_blob_store() -> None:
    """V2-P0: Canonical ShapeNode hash, FrameTransform2D, OcrTextRegion.quad, and blob store."""
    # Canonical hash normalization
    n1 = ShapeNode(
        op=ShapeOp.ELLIPSE,
        id="c1",
        cx=-0.0,
        cy=25.00002,
        rx=12.0,
        ry=12.0,
        style=ShapeStyle(fill="#10b981"),
        metadata={"z": "na\u00efve", "a": -0.0},
    )
    n2 = ShapeNode(
        op=ShapeOp.ELLIPSE,
        id="c1",
        cx=0.0,
        cy=25.00004,
        rx=12.0,
        ry=12.0,
        style=ShapeStyle(fill="#10b981"),
        metadata={"a": 0.0, "z": "nai\u0308ve"},
    )
    assert len(n1.content_hash()) == 64
    assert n1.content_hash() == n2.content_hash()

    # CoordinateFrameSpec + FrameTransform2D round-trip (forward -> inverse)
    spec = CoordinateFrameSpec(frame_id="px_canvas", frame_type="image_px", units="px")
    assert CoordinateFrameSpec.from_dict(spec.to_dict()) == spec

    tf = FrameTransform2D(
        from_frame_id="px_canvas",
        to_frame_id="world_stage",
        transform=Transform2D(tx=30.0, ty=-12.0, rot=math.pi / 4.0, sx=2.0, sy=2.0),
    )
    pt = (14.5, 27.25)
    world_pt = tf.apply_point(pt)
    back_pt = tf.inverse().apply_point(world_pt)
    assert abs(back_pt[0] - pt[0]) < 1e-6
    assert abs(back_pt[1] - pt[1]) < 1e-6

    pose = (14.5, 27.25, 0.25, 1.0, 1.0)
    w_pose = tf.apply_pose(pose)
    b_pose = tf.inverse().apply_pose(w_pose)
    assert abs(b_pose[0] - pose[0]) < 1e-6
    assert abs(b_pose[1] - pose[1]) < 1e-6
    assert abs(b_pose[2] - pose[2]) < 1e-6

    # OcrTextRegion quad + engine provenance serialization
    ocr = OcrTextRegion(
        text="HEADER TITLE",
        bbox=(25.0, 24.0, 180.0, 28.0),
        confidence=0.96,
        lang="en",
        quad=((25.0, 24.0), (205.0, 24.0), (205.0, 52.0), (25.0, 52.0)),
        engine_id="paddle_ocr",
        engine_version="2.7.0",
        source_hash="deadbeef1234",
    )
    ocr_rt = OcrTextRegion.from_dict(ocr.to_dict())
    assert ocr_rt.quad == ocr.quad
    assert ocr_rt.engine_id == "paddle_ocr"
    assert ocr_rt.engine_version == "2.7.0"
    assert ocr_rt.source_hash == "deadbeef1234"

    # VisualEvidenceBlobStore tenant isolation + region fragment
    store = VisualEvidenceBlobStore()
    payload = _make_doc_and_diagram_png()
    blob_uri = store.put_image("tenant_a", payload)
    assert blob_uri.startswith("visual_blob://tenant_a/")
    reg_uri = VisualEvidenceBlobStore.make_region_ref(blob_uri, (20.0, 20.0, 100.0, 50.0))
    assert "#rect=20.0,20.0,100.0,50.0" in reg_uri
    assert store.get_image(reg_uri, tenant_id="tenant_a") == payload
    assert store.get_image(reg_uri, tenant_id="tenant_b") is None


def test_v2_p0_three_stage_promotion_alternatives_and_document_layout() -> None:
    """V2-P0: Stage 1 Obs -> Stage 2 Hyps -> Stage 3 Committer (confidence gate, alt override, doc layout)."""
    ws = HCIRWorkspaceState()
    store = VisualEvidenceBlobStore()
    img_bytes = _make_doc_and_diagram_png()
    ocr_regions = [
        OcrTextRegion(text="System Overview", bbox=(30.0, 26.0, 220.0, 26.0), confidence=0.97),
        OcrTextRegion(
            text="First paragraph block.", bbox=(32.0, 62.0, 210.0, 14.0), confidence=0.95
        ),
        OcrTextRegion(text="Low conf noise", bbox=(180.0, 140.0, 60.0, 14.0), confidence=0.35),
    ]

    de_renderer = ImageToSymbolicDeRenderer()
    de_res = de_renderer.de_render(
        img_bytes,
        tenant_id="t_doc",
        scene_id="doc_scene",
        ocr_regions=ocr_regions,
        commit_mode="hypothesis_only",
        evidence_store=store,
    )
    assert ws.commit_operations(de_res.operations, author="test_v2", tenant_id="t_doc").is_committed

    # Verify alternatives are populated on shape hypotheses
    shape_hyps = [h for h in de_res.hypotheses]
    assert shape_hyps
    assert len(shape_hyps[0].alternatives) >= 1

    first_hyp_id = shape_hyps[0].primitive_id
    alt_kind = shape_hyps[0].alternatives[0].kind
    committer = VisualHypothesisCommitter()

    # Low-confidence text hypothesis (< 0.60) should be rejected, others promoted
    promo = committer.commit_promotions(
        ws,
        tenant_id="t_doc",
        scene_id="doc_scene",
        min_confidence=0.60,
        select_alternative_by_hyp={first_hyp_id: alt_kind},
    )
    assert len(promo.promoted_entity_ids) >= 4
    assert any("text_2" in hid for hid in promo.rejected_hypothesis_ids)

    rejected_node = ws.graph.get_node("hyp_vis_doc_scene_text_2")
    assert isinstance(rejected_node, HypothesisNode)
    assert rejected_node.lifecycle == NodeLifecycle.ARCHIVED

    first_ent_id = ws.graph.get_node(first_hyp_id).properties["target_entity_id"]  # type: ignore[union-attr]
    promoted_first = ws.graph.get_node(first_ent_id)
    assert isinstance(promoted_first, PhysicalEntityNode)
    assert promoted_first.properties["kind"] == alt_kind

    obs_node = ws.graph.get_node(de_res.observation_node_id)
    assert isinstance(obs_node, VisualObservationNode)

    # Commit HCIR Document -> Section -> Heading/Paragraph layout graph
    layout_ops = committer.commit_document_layout(ws, tenant_id="t_doc", scene_id="doc_scene")
    assert layout_ops
    contains_edges = [
        e
        for e in ws.graph.all_edges()
        if e.edge_type == HCIREdgeType.CONTAINS
        and e.properties.get("layout_role") in ("document_contains_section", "heading", "paragraph")
    ]
    before_edges = [
        e
        for e in ws.graph.all_edges()
        if e.edge_type == HCIREdgeType.BEFORE and e.properties.get("relation") == "reading_order"
    ]
    assert len(contains_edges) >= 3
    assert len(before_edges) >= 1


def test_v2_p1_four_channel_metrics_projector_revisions_and_benchmark() -> None:
    """V2-P1: 4-channel metrics separation, projector revisions, and 12-case round-trip benchmark."""
    ws = HCIRWorkspaceState()
    img_bytes = _make_doc_and_diagram_png()
    de_res = ImageToSymbolicDeRenderer().de_render(
        img_bytes, tenant_id="t_p1", scene_id="p1_scene", commit_mode="governed"
    )
    ws.commit_operations(de_res.operations, author="test_p1", tenant_id="t_p1")

    projector = SymbolicSceneProjector()
    ver = projector.verify_analysis_by_synthesis(
        img_bytes, ws.graph, tenant_id="t_p1", scene_id="p1_scene", threshold=0.20
    )
    assert ver.passed is True
    assert ver.metrics is not None
    assert ver.metrics.semantic_error is None
    assert ver.prediction_error_op is None

    ver_fail = projector.verify_analysis_by_synthesis(
        img_bytes, ws.graph, tenant_id="t_p1", scene_id="p1_scene", threshold=0.0
    )
    assert ver_fail.passed is False
    assert ver_fail.prediction_error_op is not None
    assert ver_fail.prediction_error_op.node_data is not None
    assert ver_fail.prediction_error_op.node_data["properties"]["semantic_error"] is None

    # Compare labeled vs unlabeled evaluation directly
    ents = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, PhysicalEntityNode)
        and n.scope.tenant_id == "t_p1"
        and str(n.properties.get("scene_id")) == "p1_scene"
    ]
    gt_labeled = [
        GroundTruthVisualEntity(
            entity_id=e.id,
            kind=str(e.properties.get("kind", "rect")),
            bbox=tuple(float(v) for v in e.properties["bbox"]),  # type: ignore[arg-type]
            semantic_label="panel" if i == 0 else "node",
        )
        for i, e in enumerate(ents)
    ]
    labeled_metrics = evaluate_visual_verification(
        img_bytes,
        ver.rendered_png,
        ws.graph,
        tenant_id="t_p1",
        scene_id="p1_scene",
        ground_truth_entities=gt_labeled,
        ground_truth_relations=[],
        predicted_semantic_labels={
            e.id: ("panel" if i == 0 else "wrong_label") for i, e in enumerate(ents)
        },
    )
    assert labeled_metrics.semantic_error is not None
    assert 0.0 < labeled_metrics.semantic_error < 1.0
    assert labeled_metrics.primitive_f1 is not None

    # Projector monotonic revisions + idempotency
    p1 = projector.project_diff(ws.graph, tenant_id="t_p1", scene_id="p1_scene", full=True)
    p2 = projector.project_diff(ws.graph, tenant_id="t_p1", scene_id="p1_scene", full=False)
    assert p1.target_revision == 1
    assert p2.ops == ()
    assert p2.base_revision == 1 and p2.target_revision == 1

    # Full 12-case deterministic V2 synthetic round-trip benchmark
    report = run_v2_visual_roundtrip_benchmark(seed=42, use_native=True)
    assert report.total_cases == 12
    assert report.mean_pixel_error < 0.05
    assert report.mean_bbox_iou >= 0.85
    assert report.mean_topology_f1 >= 0.90
    assert report.identity_invariance_rate == 1.0
    assert report.provenance_completeness_rate == 1.0
    assert report.blob_isolation_rate == 1.0
    assert report.unlabeled_semantic_none_rate == 1.0


def test_v2_p2_canvas_hub_security_origin_auth_resync_and_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V2-P2: Origin allowlist, authorized_scene_ids, iss/aud, mid-session expiry, 409, resync & limits."""
    secret = "v2_canvas_security_secret_32_bytes!!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)
    monkeypatch.setenv("HBLLM_WS_ALLOWED_ORIGINS", "https://studio.hbllm.local")
    monkeypatch.setenv("HBLLM_JWT_ISSUER", "hbllm-auth")
    monkeypatch.setenv("HBLLM_JWT_AUDIENCE", "hbllm-canvas")

    hub = get_canvas_hub()
    hub.clear_all()

    test_app = FastAPI()
    test_app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    test_app.include_router(canvas_router)
    client = TestClient(test_app)

    now = int(time.time())
    valid_token = jwt.encode(
        {
            "tenant_id": "t_sec_a",
            "user_id": "u1",
            "iss": "hbllm-auth",
            "aud": "hbllm-canvas",
            "authorized_scene_ids": ["scene_ok"],
            "exp": now + 3600,
        },
        secret,
        algorithm="HS256",
    )
    wrong_iss_token = jwt.encode(
        {
            "tenant_id": "t_sec_a",
            "user_id": "u1",
            "iss": "evil-issuer",
            "aud": "hbllm-canvas",
            "authorized_scene_ids": ["scene_ok"],
            "exp": now + 3600,
        },
        secret,
        algorithm="HS256",
    )

    # 1. Origin allowlist enforcement
    with pytest.raises(WebSocketDisconnect) as exc_bad_orig:
        with client.websocket_connect(
            f"/studio/canvas/ws?scene_id=scene_ok&token={valid_token}",
            headers={"Origin": "https://evil.attacker"},
        ):
            pass
    assert exc_bad_orig.value.code == 1008

    with pytest.raises(WebSocketDisconnect) as exc_no_orig:
        with client.websocket_connect(
            f"/studio/canvas/ws?scene_id=scene_ok&token={valid_token}",
        ):
            pass
    assert exc_no_orig.value.code == 1008

    # 2. Issuer/audience claim check & authorized_scene_ids check
    with pytest.raises(WebSocketDisconnect) as exc_iss:
        with client.websocket_connect(
            f"/studio/canvas/ws?scene_id=scene_ok&token={wrong_iss_token}",
            headers={"Origin": "https://studio.hbllm.local"},
        ):
            pass
    assert exc_iss.value.code == 1008

    with pytest.raises(WebSocketDisconnect) as exc_scene:
        with client.websocket_connect(
            f"/studio/canvas/ws?scene_id=forbidden_scene&token={valid_token}",
            headers={"Origin": "https://studio.hbllm.local"},
        ):
            pass
    assert exc_scene.value.code == 1008

    # Clear iss/aud for HTTP middleware test since JWTAuthMiddleware may not configure iss/aud identically
    monkeypatch.delenv("HBLLM_JWT_ISSUER", raising=False)
    monkeypatch.delenv("HBLLM_JWT_AUDIENCE", raising=False)
    http_token = jwt.encode(
        {
            "tenant_id": "t_sec_a",
            "user_id": "u1",
            "authorized_scene_ids": ["scene_ok"],
            "exp": now + 3600,
        },
        secret,
        algorithm="HS256",
    )

    # 3. Revision tracking & HTTP 409 conflict on /studio/canvas/patch
    ok_resp = client.post(
        "/studio/canvas/patch",
        headers={"Authorization": f"Bearer {http_token}"},
        json={
            "scene_id": "scene_ok",
            "base_revision": 0,
            "ops": [
                ScenePatchOp(
                    op=ScenePatchOpType.UPSERT,
                    id="rect_1",
                    pose=(10.0, 10.0, 0.0, 1.0, 1.0),
                    node=ShapeNode(op=ShapeOp.RECT, id="rect_1", x=0, y=0, w=20, h=20).to_dict(),
                ).to_dict()
            ],
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["revision"] == 1

    conflict_resp = client.post(
        "/studio/canvas/patch",
        headers={"Authorization": f"Bearer {http_token}"},
        json={
            "scene_id": "scene_ok",
            "base_revision": 0,
            "ops": [ScenePatchOp(op=ScenePatchOpType.REMOVE, id="rect_1").to_dict()],
        },
    )
    assert conflict_resp.status_code == 409

    # 4. Authenticated WS: initial snapshot, stale revision -> resync, correlation dedup, loop prevention, payload cap, rate limit
    orig_max_bytes = hub._max_payload_bytes
    orig_max_rate = hub._max_messages_per_second
    try:
        with client.websocket_connect(
            f"/studio/canvas/ws?scene_id=scene_ok&token={http_token}",
            headers={"Origin": "https://studio.hbllm.local"},
        ) as ws_conn:
            snap = ws_conn.receive_json()
            assert snap["type"] == "canvas.patch"
            assert snap["target_revision"] == 1

            # Non-user event_origin rejected (feedback loop prevention)
            ws_conn.send_json(
                {
                    "event": "pointer_down",
                    "world_pos": [5.0, 5.0],
                    "event_origin": CanvasEventOrigin.HCIR_PROJECTION.value,
                }
            )
            err_origin = ws_conn.receive_json()
            assert err_origin["type"] == "canvas.error"
            assert err_origin["code"] == "event_rejected"

            # Stale base_revision rejected with needs_resync=True + fresh snapshot pushed
            ws_conn.send_json(
                {
                    "event": "pointer_down",
                    "world_pos": [5.0, 5.0],
                    "base_revision": 0,
                    "correlation_id": "corr_stale",
                }
            )
            err_rev = ws_conn.receive_json()
            assert err_rev["type"] == "canvas.error"
            assert err_rev["code"] == "revision_conflict"
            assert err_rev["needs_resync"] is True
            resync_snap = ws_conn.receive_json()
            assert resync_snap["type"] == "canvas.patch"

            # Explicit canvas.resync returns current snapshot
            ws_conn.send_json({"type": "canvas.resync"})
            manual_snap = ws_conn.receive_json()
            assert manual_snap["type"] == "canvas.patch"

            # Valid event even with spoofed scene_id stays bound to WS scene_id="scene_ok"
            ws_conn.send_json(
                {
                    "scene_id": "hijacked_scene",
                    "event": "pointer_down",
                    "world_pos": [15.0, 15.0],
                    "base_revision": 1,
                    "correlation_id": "corr_unique_1",
                }
            )
            ack = ws_conn.receive_json()
            assert ack["type"] == "canvas.ack"
            assert ack["scene_id"] == "scene_ok"

            # Duplicate correlation_id rejected
            ws_conn.send_json(
                {
                    "event": "pointer_down",
                    "world_pos": [15.0, 15.0],
                    "base_revision": 1,
                    "correlation_id": "corr_unique_1",
                }
            )
            err_dup = ws_conn.receive_json()
            assert err_dup["type"] == "canvas.error"
            assert err_dup["code"] == "event_rejected"

            # Payload limit check
            hub._max_payload_bytes = 64
            ws_conn.send_text('{"event":"pointer_down","pad":"' + ("a" * 128) + '"}')
            err_big = ws_conn.receive_json()
            assert err_big["type"] == "canvas.error"
            assert err_big["code"] == "payload_too_large"
            hub._max_payload_bytes = orig_max_bytes

            # Rate limit check (reset window so 1st message passes and 2nd trips limit)
            hub._ws_rate_windows.clear()
            hub._max_messages_per_second = 1
            ws_conn.send_json({"type": "ping"})
            assert ws_conn.receive_json()["type"] == "pong"
            ws_conn.send_json({"type": "ping"})
            err_rate = ws_conn.receive_json()
            assert err_rate["type"] == "canvas.error"
            assert err_rate["code"] == "rate_limited"
            hub._max_messages_per_second = orig_max_rate

        # 5. Mid-session JWT expiration closes active WS with code 1008
        short_exp = now + 10
        short_token = jwt.encode(
            {
                "tenant_id": "t_sec_a",
                "user_id": "u1",
                "authorized_scene_ids": ["scene_ok"],
                "exp": short_exp,
            },
            secret,
            algorithm="HS256",
        )
        fake_now = float(now)
        monkeypatch.setattr("hbllm.serving.studio.canvas.time.time", lambda: fake_now)
        with client.websocket_connect(
            f"/studio/canvas/ws?scene_id=scene_ok&token={short_token}",
            headers={"Origin": "https://studio.hbllm.local"},
        ) as ws_exp:
            _ = ws_exp.receive_json()  # initial snapshot
            fake_now = float(short_exp + 5)
            ws_exp.send_json({"type": "ping"})
            with pytest.raises(WebSocketDisconnect) as exc_mid:
                ws_exp.receive_text()
            assert exc_mid.value.code == 1008
    finally:
        hub._max_payload_bytes = orig_max_bytes
        hub._max_messages_per_second = orig_max_rate
        hub.clear_all()

    # 6. Direct CanvasSessionHub revision conflict exception unit check
    unit_hub = CanvasSessionHub()
    p_first = ScenePatch(
        tenant_id="t_u",
        scene_id="s_u",
        seq=1,
        base_revision=0,
        target_revision=1,
        ops=(ScenePatchOp(op=ScenePatchOpType.REMOVE, id="a"),),
    )
    unit_hub.enqueue_patch(p_first, strict_revision=True)
    with pytest.raises(CanvasRevisionConflictError):
        unit_hub.enqueue_patch(
            ScenePatch(
                tenant_id="t_u",
                scene_id="s_u",
                seq=2,
                base_revision=0,
                target_revision=1,
                ops=(ScenePatchOp(op=ScenePatchOpType.REMOVE, id="b"),),
            ),
            strict_revision=True,
        )

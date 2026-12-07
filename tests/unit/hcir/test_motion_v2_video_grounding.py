"""Motion & Video V2 (M2) unit & benchmark tests."""

from __future__ import annotations

import asyncio
import base64
import io
import math
import struct
import time
import wave

import hbllm_perception_rs as _prs
import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from starlette.websockets import WebSocketDisconnect

from benchmarks.suites.motion import run_m2_motion_roundtrip_benchmark
from hbllm.hcir.capabilities.motion_capabilities import (
    MOTION_CAPABILITIES,
    MotionCapabilityExecutor,
)
from hbllm.hcir.grounding.contracts.motion_scene import (
    GroundTruthMotionEvent,
    MotionClipPacket,
    MotionEventOrigin,
    MotionNode,
    MotionOp,
    MotionPatchOp,
    MotionPatchOpType,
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
from hbllm.hcir.grounding.motion.de_renderer import _extract_tracks_from_frames
from hbllm.hcir.kernel.event_bus import KernelEventType
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.nodes import EventNode, HCIREdgeType, ObservationNode, PhysicalEntityNode
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.state import _state
from hbllm.serving.studio.motion import get_motion_hub
from hbllm.serving.studio.motion import router as motion_router
from hbllm.serving.studio.soundscape import get_soundscape_hub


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
    assert report.total_cases == 12
    assert report.mean_trajectory_error < 0.05
    assert report.mean_event_f1 >= 0.95
    assert report.identity_invariance_rate == 1.0
    assert report.provenance_completeness_rate == 1.0
    assert report.blob_isolation_rate == 1.0
    assert report.unlabeled_semantic_none_rate == 1.0


def test_m2_rust_python_parity_ballistic_orbit_piecewise_and_occlusion_reid() -> None:
    """Verify Rust vs Python parity across parabola, orbit, piecewise BEFORE, and occlusion re-ID."""
    t10 = [i * 0.1 for i in range(11)]
    t20 = [i * 0.1 for i in range(21)]

    # 1. Ballistic quadratic parabola
    para_trk = MotionTrackInput(
        track_id="trk_para",
        entity_id="ent_para",
        keyframes=tuple(
            TrajectoryKeyframe(t_s=ts, x=10.0 + 40.0 * ts, y=120.0 - 60.0 * ts + 40.0 * ts * ts)
            for ts in t10
        ),
    )
    # 2. Circular orbit
    orbit_trk = MotionTrackInput(
        track_id="trk_orb",
        entity_id="ent_orb",
        keyframes=tuple(
            TrajectoryKeyframe(
                t_s=ts,
                x=100.0 + 40.0 * math.cos(2.0 * math.pi * 0.5 * ts),
                y=100.0 + 40.0 * math.sin(2.0 * math.pi * 0.5 * ts),
            )
            for ts in t20
        ),
    )
    # 3. Piecewise stop-and-go
    stopgo_trk = MotionTrackInput(
        track_id="trk_sg",
        entity_id="ent_sg",
        keyframes=tuple(
            TrajectoryKeyframe(
                t_s=ts,
                x=30.0 if ts <= 1.0 else 30.0 + 60.0 * (ts - 1.0),
                y=70.0,
            )
            for ts in t20
        ),
    )

    de = VideoMotionToSymbolicDeRenderer()
    proj = SymbolicMotionProjector()

    for label, trk, scene in (
        ("para", para_trk, "sc_p"),
        ("orb", orbit_trk, "sc_o"),
        ("stopgo", stopgo_trk, "sc_sg"),
    ):
        clip = MotionClipPacket(tracks=(trk,), scene_id=scene, timestamp_s=1.0)
        r_nat = de.de_render(clip, tenant_id="t_par_n", scene_id=scene, use_native=True)
        r_py = de.de_render(clip, tenant_id="t_par_p", scene_id=scene, use_native=False)

        ws_n = HCIRWorkspaceState()
        ws_p = HCIRWorkspaceState()
        ws_n.commit_operations(r_nat.operations, author="t", tenant_id="t_par_n")
        ws_p.commit_operations(r_py.operations, author="t", tenant_id="t_par_p")

        v_n = proj.verify_analysis_by_synthesis(
            [trk], ws_n.graph, tenant_id="t_par_n", scene_id=scene, use_native=True
        )
        v_p = proj.verify_analysis_by_synthesis(
            [trk], ws_p.graph, tenant_id="t_par_p", scene_id=scene, use_native=False
        )
        assert v_n.metrics is not None and v_p.metrics is not None
        assert v_n.metrics.trajectory_error < 0.05, label
        assert v_p.metrics.trajectory_error < 0.05, label

        evs_n = [
            n
            for n in ws_n.graph.all_nodes()
            if isinstance(n, EventNode) and n.scope.tenant_id == "t_par_n"
        ]
        if label == "orb":
            assert any(e.event_kind == "motion_orbit" for e in evs_n)
        elif label == "stopgo":
            kinds = {e.event_kind for e in evs_n}
            assert {"motion_rest", "motion_translate"} <= kinds
            assert any(e.edge_type == HCIREdgeType.BEFORE for e in ws_n.graph.all_edges())

    # Direct Rust vs Python residual check (4-tuple: t_s, x, y, rot -> (pos_err, rot_err))
    orig_pts = [(k.t_s, k.x, k.y, k.rot) for k in orbit_trk.keyframes]
    recon_pts = [(k.t_s, k.x + 1.0, k.y, k.rot) for k in orbit_trk.keyframes]
    pos_err, rot_err = _prs.compute_trajectory_residual(orig_pts, recon_pts, 200.0)
    assert math.isclose(pos_err, 1.0 / 200.0, rel_tol=1e-6)
    assert math.isclose(rot_err, 0.0, abs_tol=1e-9)

    # 4. Occluded PNG tracking: object absent on frames 4 and 5, re-identified seamlessly
    empty_buf = io.BytesIO()
    Image.new("RGBA", (200, 140), (15, 23, 42, 255)).save(empty_buf, format="PNG")
    empty_png = empty_buf.getvalue()
    occl_frames = tuple(
        (i * 0.1, empty_png if i in (4, 5) else _render_frame(30.0 + 13.0 * i, 70.0))
        for i in range(11)
    )
    tracks = _extract_tracks_from_frames(occl_frames, scene_id="sc_occl", use_native=True)
    assert len(tracks) == 1
    assert len(tracks[0].keyframes) == 9


def test_m2_motion_capabilities_and_kernel_event_bus() -> None:
    """KernelServices exposes motion.* capabilities bridged to MotionSessionHub."""
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(workspace=ws)
    bus = services.event_bus
    hub = get_motion_hub()
    hub.clear_all()
    hub.attach_kernel_event_bus(bus)

    async def _run() -> dict[str, object]:
        for cap in MOTION_CAPABILITIES:
            assert await services.capability_resolver.resolve(cap) is not None
        executor = MotionCapabilityExecutor(workspace=ws, event_bus=bus)
        res_emit = await executor.execute(
            {
                "capability": "motion.emit_patch",
                "tenant_id": "t_cap",
                "scene_id": "sc_cap",
                "ops": [
                    MotionPatchOp(
                        op=MotionPatchOpType.UPSERT,
                        id="m1",
                        entity_id="ent_1",
                        node=MotionNode(
                            op=MotionOp.ORBIT, id="m1", entity_id="ent_1", radius=25.0
                        ).to_dict(),
                    ).to_dict()
                ],
            }
        )
        res_clr = await executor.execute(
            {"capability": "motion.clear", "tenant_id": "t_cap", "scene_id": "sc_cap"}
        )
        return {"emit": res_emit, "clear": res_clr}

    seen_events: list[str] = []
    bus.subscribe(KernelEventType.MOTION_PATCH_EMITTED, lambda ev: seen_events.append(ev.source))
    out = asyncio.run(_run())
    assert out["emit"]["ok"] is True  # type: ignore[index]
    assert out["clear"]["ok"] is True  # type: ignore[index]
    assert seen_events == ["motion_capability", "motion_capability"]
    hub.clear_all()


def test_m2_motion_hub_and_websocket_security_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    """M2-WS: Fail-closed JWT, origin allowlist, authorized_scene_ids, iss/aud, 409, resync & limits."""
    secret = "m2_motion_security_secret_32_bytes!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)
    monkeypatch.setenv("HBLLM_WS_ALLOWED_ORIGINS", "https://studio.hbllm.local")
    monkeypatch.setenv("HBLLM_JWT_ISSUER", "hbllm-auth")
    monkeypatch.setenv("HBLLM_JWT_AUDIENCE", "hbllm-motion")

    hub = get_motion_hub()
    hub.clear_all()

    app = FastAPI()
    app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    app.include_router(motion_router)
    client = TestClient(app)

    now = int(time.time())
    good_ws_tok = jwt.encode(
        {
            "tenant_id": "t_mot_sec",
            "iss": "hbllm-auth",
            "aud": "hbllm-motion",
            "authorized_scene_ids": ["mot_ok"],
            "exp": now + 3600,
        },
        secret,
        algorithm="HS256",
    )

    with pytest.raises(WebSocketDisconnect) as exc_orig:
        with client.websocket_connect(
            f"/studio/motion/ws?scene_id=mot_ok&token={good_ws_tok}",
            headers={"Origin": "https://evil.host"},
        ):
            pass
    assert exc_orig.value.code == 1008

    with pytest.raises(WebSocketDisconnect) as exc_scene:
        with client.websocket_connect(
            f"/studio/motion/ws?scene_id=forbidden&token={good_ws_tok}",
            headers={"Origin": "https://studio.hbllm.local"},
        ):
            pass
    assert exc_scene.value.code == 1008

    monkeypatch.delenv("HBLLM_JWT_ISSUER", raising=False)
    monkeypatch.delenv("HBLLM_JWT_AUDIENCE", raising=False)
    http_tok = jwt.encode(
        {"tenant_id": "t_mot_sec", "authorized_scene_ids": ["mot_ok"], "exp": now + 3600},
        secret,
        algorithm="HS256",
    )

    r1 = client.post(
        "/studio/motion/patch",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={
            "scene_id": "mot_ok",
            "base_revision": 0,
            "ops": [
                MotionPatchOp(
                    op=MotionPatchOpType.UPSERT,
                    id="m_orb",
                    entity_id="ent_sat",
                    node=MotionNode(
                        op=MotionOp.ORBIT, id="m_orb", entity_id="ent_sat", radius=30.0, omega=1.5
                    ).to_dict(),
                ).to_dict()
            ],
        },
    )
    assert r1.status_code == 200 and r1.json()["revision"] == 1

    r_conflict = client.post(
        "/studio/motion/patch",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={
            "scene_id": "mot_ok",
            "base_revision": 0,
            "ops": [MotionPatchOp(op=MotionPatchOpType.REMOVE, id="m_orb").to_dict()],
        },
    )
    assert r_conflict.status_code == 409

    # Synthesize & UI HTML endpoints
    r_synth = client.post(
        "/studio/motion/synthesize",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={"scene_id": "mot_ok", "entity_id": "ent_sat", "timestamps": [0.0, 0.5]},
    )
    assert r_synth.status_code == 200 and len(r_synth.json()["keyframes"]) == 2
    assert client.get("/studio/motion").status_code == 401
    assert (
        client.get("/studio/motion", headers={"Authorization": f"Bearer {http_tok}"}).status_code
        == 200
    )

    orig_max_bytes = hub._max_payload_bytes
    orig_rate = hub._max_messages_per_second
    try:
        with client.websocket_connect(
            f"/studio/motion/ws?scene_id=mot_ok&token={http_tok}",
            headers={"Origin": "https://studio.hbllm.local"},
        ) as ws_conn:
            snap = ws_conn.receive_json()
            assert snap["type"] == "motion.patch" and snap["target_revision"] == 1

            # Loop prevention
            ws_conn.send_json(
                {
                    "entity_id": "ent_sat",
                    "event": "nudge",
                    "event_origin": MotionEventOrigin.HCIR_PROJECTION.value,
                }
            )
            assert ws_conn.receive_json()["code"] == "event_rejected"

            # Stale revision -> resync + snapshot
            ws_conn.send_json({"entity_id": "ent_sat", "event": "nudge", "base_revision": 0})
            err = ws_conn.receive_json()
            assert err["code"] == "revision_conflict" and err["needs_resync"] is True
            assert ws_conn.receive_json()["type"] == "motion.patch"

            # Explicit resync
            ws_conn.send_json({"type": "motion.resync"})
            assert ws_conn.receive_json()["type"] == "motion.patch"

            # Anti-spoof scene_id + dedup
            ws_conn.send_json(
                {
                    "scene_id": "evil",
                    "entity_id": "ent_sat",
                    "event": "nudge",
                    "base_revision": 1,
                    "correlation_id": "mc1",
                }
            )
            ack = ws_conn.receive_json()
            assert ack["type"] == "motion.ack" and ack["scene_id"] == "mot_ok"

            ws_conn.send_json(
                {
                    "entity_id": "ent_sat",
                    "event": "nudge",
                    "base_revision": 1,
                    "correlation_id": "mc1",
                }
            )
            assert ws_conn.receive_json()["code"] == "event_rejected"

            # Payload cap & rate limit
            hub._max_payload_bytes = 64
            ws_conn.send_text('{"entity_id":"ent_sat","pad":"' + ("a" * 128) + '"}')
            assert ws_conn.receive_json()["code"] == "payload_too_large"
            hub._max_payload_bytes = orig_max_bytes

            hub._ws_rate_windows.clear()
            hub._max_messages_per_second = 1
            ws_conn.send_json({"type": "ping"})
            assert ws_conn.receive_json()["type"] == "pong"
            ws_conn.send_json({"type": "ping"})
            assert ws_conn.receive_json()["code"] == "rate_limited"
            hub._max_messages_per_second = orig_rate

        # Mid-session expiry
        short_exp = now + 10
        short_tok = jwt.encode(
            {"tenant_id": "t_mot_sec", "authorized_scene_ids": ["mot_ok"], "exp": short_exp},
            secret,
            algorithm="HS256",
        )
        fake_now = float(now)
        monkeypatch.setattr("hbllm.serving.studio.motion.time.time", lambda: fake_now)
        with client.websocket_connect(
            f"/studio/motion/ws?scene_id=mot_ok&token={short_tok}",
            headers={"Origin": "https://studio.hbllm.local"},
        ) as ws_exp:
            _ = ws_exp.receive_json()
            fake_now = float(short_exp + 5)
            ws_exp.send_json({"type": "ping"})
            with pytest.raises(WebSocketDisconnect) as exc_mid:
                ws_exp.receive_text()
            assert exc_mid.value.code == 1008
    finally:
        hub._max_payload_bytes = orig_max_bytes
        hub._max_messages_per_second = orig_rate
        hub.clear_all()


def _make_tone_wav(freq_hz: float = 520.0, dur_s: float = 0.4, sr: int = 16000) -> bytes:
    n = int(sr * dur_s)
    pcm = bytearray()
    for i in range(n):
        pcm.extend(struct.pack("<h", int(14000 * math.sin(2.0 * math.pi * freq_hz * (i / sr)))))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(pcm))
    return buf.getvalue()


def test_motion_python_fallback_parity_frames_b64_synchronized_av_live_html_and_bus_wiring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact Python fallback F1, PNG frames_png_b64, synchronized A/V, live HTML, & auto-bus."""
    py_report = run_m2_motion_roundtrip_benchmark(seed=42, use_native=False)
    assert py_report.total_cases == 12
    assert py_report.mean_event_f1 == 1.0
    assert py_report.mean_event_topology_error == 0.0

    secret = "m2_av_live_secret_32_bytes_minimum!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)
    monkeypatch.delenv("HBLLM_WS_ALLOWED_ORIGINS", raising=False)

    # Wire mock brain with real KernelServices so WS connect auto-attaches KernelEventBus
    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(workspace=ws)

    class _DummyBrain:
        def __init__(self, svc: KernelServices) -> None:
            self.hcir_services = svc

    prev_brain = _state.get("brain")
    prev_studio_ws = _state.get("studio_workspace")
    hub = get_motion_hub()
    aud_hub = get_soundscape_hub()
    hub.clear_all()
    aud_hub.clear_all()
    _state["brain"] = _DummyBrain(services)

    app = FastAPI()
    app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    app.include_router(motion_router)
    client = TestClient(app)

    tok = jwt.encode(
        {
            "tenant_id": "t_av_live",
            "authorized_scene_ids": ["sc_av", "sc_png"],
            "exp": int(time.time()) + 3600,
        },
        secret,
        algorithm="HS256",
    )
    headers = {"Authorization": f"Bearer {tok}"}

    try:
        # 1. Live HTML renderer check
        html_resp = client.get("/studio/motion", headers=headers)
        assert html_resp.status_code == 200
        assert "ws.onmessage" in html_resp.text
        assert "requestAnimationFrame" in html_resp.text
        assert "motion.input" in html_resp.text

        # 2. Opening WS immediately attaches all 4 hubs to services.event_bus
        with client.websocket_connect(f"/studio/motion/ws?scene_id=sc_png&token={tok}"):
            assert id(services.event_bus) in hub._attached_buses

        # 3. POST /studio/motion/de-render with base64 PNG frames
        frames_b64 = [
            {
                "t_s": i * 0.1,
                "png_b64": base64.b64encode(_render_frame(30.0 + 12.0 * i, 70.0)).decode("ascii"),
            }
            for i in range(6)
        ]
        r_png = client.post(
            "/studio/motion/de-render",
            headers=headers,
            json={"scene_id": "sc_png", "frames_png_b64": frames_b64, "fps": 10.0, "verify": True},
        )
        assert r_png.status_code == 200
        body_png = r_png.json()
        assert body_png["ok"] is True and body_png["tracks_count"] == 1
        assert body_png["verification"]["passed"] is True

        # 4. POST /studio/motion/de-render-av with synchronized PNG frames + WAV + speech
        wav_b64 = base64.b64encode(_make_tone_wav()).decode("ascii")
        r_av = client.post(
            "/studio/motion/de-render-av",
            headers=headers,
            json={
                "scene_id": "sc_av",
                "frames_png_b64": frames_b64,
                "wav_b64": wav_b64,
                "speech_spans": [
                    {"text": "moving block", "start_s": 0.05, "end_s": 0.35, "confidence": 0.96}
                ],
                "fps": 10.0,
            },
        )
        assert r_av.status_code == 200
        body_av = r_av.json()
        assert body_av["ok"] is True
        assert body_av["entity_ids"] and body_av["audio_event_ids"] and body_av["speech_event_ids"]
        assert body_av["correlations_count"] >= 1
        assert body_av["motion_patch"]["ops"]
        assert body_av["audio_patch"]["ops"]
    finally:
        hub.clear_all()
        aud_hub.clear_all()
        if prev_brain is None:
            _state.pop("brain", None)
        else:
            _state["brain"] = prev_brain
        if prev_studio_ws is None:
            _state.pop("studio_workspace", None)
        else:
            _state["studio_workspace"] = prev_studio_ws

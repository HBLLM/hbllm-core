"""End-to-end Tri-Modal Cross-Testing: Vision+OCR <-> Audio+Speech <-> Universal Sensory <-> Live WebSockets."""

from __future__ import annotations

import io
import math
import time
from typing import Any

import jwt
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from hbllm.hcir.grounding.audio import AudioToSymbolicDeRenderer, SymbolicAudioProjector
from hbllm.hcir.grounding.audio.de_renderer import _encode_wav_python

try:
    import hbllm_perception_rs as _hbllm_perception_rs
except ImportError:
    _hbllm_perception_rs = None

hbllm_perception_rs: Any = _hbllm_perception_rs
from hbllm.hcir.grounding.contracts.audio_scene import SpeechSpan
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.scene import OcrTextRegion
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryChannelSpec,
    SensoryPacket,
)
from hbllm.hcir.grounding.scene import ImageToSymbolicDeRenderer, SymbolicSceneProjector
from hbllm.hcir.grounding.sensory import (
    CrossModalBindingEngine,
    SensoryToSymbolicDeRenderer,
    SymbolicSensoryProjector,
)
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.nodes import HCIREdgeType
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.canvas import get_canvas_hub
from hbllm.serving.studio.canvas import router as canvas_router
from hbllm.serving.studio.sensory import get_sensory_hub
from hbllm.serving.studio.sensory import router as sensory_router
from hbllm.serving.studio.soundscape import get_soundscape_hub
from hbllm.serving.studio.soundscape import router as soundscape_router


def _make_panel_png() -> bytes:
    img = Image.new("RGBA", (240, 140), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle([20, 30, 110, 90], fill=(37, 99, 235, 255))
    draw.ellipse([145, 35, 205, 95], fill=(34, 197, 94, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_panel_wav() -> bytes:
    if hbllm_perception_rs is not None:
        prims = [
            hbllm_perception_rs.ExtractedAudioPrimitive(
                kind="tone", start_s=0.05, duration_s=0.25, f0_hz=440.0, f1_hz=440.0, gain=0.7
            ),
            hbllm_perception_rs.ExtractedAudioPrimitive(
                kind="pulse",
                start_s=0.45,
                duration_s=0.06,
                f0_hz=200.0,
                f1_hz=200.0,
                gain=0.85,
                attack_s=0.002,
                decay_s=0.02,
                sustain=0.2,
                release_s=0.02,
            ),
        ]
        return bytes(
            hbllm_perception_rs.synthesize_audio_primitives(
                prims, sample_rate=16000, total_duration_s=0.65
            )
        )

    sr = 16000
    t = np.arange(int(sr * 0.65), dtype=np.float32) / float(sr)
    pcm = np.zeros_like(t)
    tone_mask = (t >= 0.05) & (t < 0.30)
    pcm[tone_mask] += 0.7 * np.sin(2.0 * math.pi * 440.0 * (t[tone_mask] - 0.05))
    pulse_mask = (t >= 0.45) & (t < 0.51)
    pcm[pulse_mask] += 0.85 * np.sin(2.0 * math.pi * 200.0 * (t[pulse_mask] - 0.45))
    return _encode_wav_python(pcm, sr)


def _make_panel_sensory_packet() -> SensoryPacket:
    # Thermal ramp + IMU oscillation + Olfactory spike + Tactile patch + LiDAR cluster + Discrete switch
    thermal_ramp = [22.0 + 10.0 * k / 49.0 for k in range(50)]
    imu_osc = [0.0 + 3.5 * math.sin(2.0 * math.pi * 6.0 * (k / 100.0)) for k in range(60)]
    olfactory_spike = [0.1] * 24 + [8.5, 8.2] + [0.1] * 24
    electrical_step = [0.0] * 25 + [12.0] * 25
    tactile_mat = [
        [
            15.0 * math.exp(-0.25 * (((x + 0.5) - 6.0) ** 2 + ((y + 0.5) - 6.0) ** 2))
            for x in range(12)
        ]
        for y in range(12)
    ]
    lidar_pts = [
        (1.0, 2.0, 0.5),
        (1.05, 2.0, 0.5),
        (1.0, 2.05, 0.5),
        (1.05, 2.05, 0.5),
    ]
    return SensoryPacket(
        signals_1d={
            "thermal_core": thermal_ramp,
            "imu_vib": imu_osc,
            "voc_odor": olfactory_spike,
            "rail_v": electrical_step,
        },
        fields_2d={"tactile_palm": tactile_mat},
        point_clouds={"lidar_obj": lidar_pts},
        discrete_events=[
            DiscreteSensorReading(
                channel_id="start_relay",
                state_value="engaged",
                prev_value="idle",
                timestamp_s=0.1,
                modality=ModalitySource.DISCRETE,
            )
        ],
        channels={
            "thermal_core": SensoryChannelSpec(
                channel_id="thermal_core",
                modality=ModalitySource.THERMAL,
                unit="C",
                sample_rate_hz=100.0,
            ),
            "imu_vib": SensoryChannelSpec(
                channel_id="imu_vib", modality=ModalitySource.IMU, unit="m/s2", sample_rate_hz=100.0
            ),
            "voc_odor": SensoryChannelSpec(
                channel_id="voc_odor",
                modality=ModalitySource.OLFACTORY,
                unit="ppm",
                sample_rate_hz=100.0,
            ),
            "rail_v": SensoryChannelSpec(
                channel_id="rail_v",
                modality=ModalitySource.ELECTRICAL,
                unit="V",
                sample_rate_hz=100.0,
            ),
            "tactile_palm": SensoryChannelSpec(
                channel_id="tactile_palm", modality=ModalitySource.TACTILE, unit="kPa", dimensions=2
            ),
            "lidar_obj": SensoryChannelSpec(
                channel_id="lidar_obj", modality=ModalitySource.LIDAR, unit="m", dimensions=3
            ),
        },
    )


@pytest.mark.asyncio
async def test_unified_trimodal_graph_correlation_synthesis_and_ws_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "cross_modal_secret_key_32_bytes_!!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws)

    canvas_hub = get_canvas_hub()
    audio_hub = get_soundscape_hub()
    sensory_hub = get_sensory_hub()
    canvas_hub.clear_all()
    audio_hub.clear_all()
    sensory_hub.clear_all()
    canvas_hub.attach_kernel_event_bus(services.event_bus)
    audio_hub.attach_kernel_event_bus(services.event_bus)
    sensory_hub.attach_kernel_event_bus(services.event_bus)

    tenant = "tenant_alpha"
    scene_id = "workbench"
    png_bytes = _make_panel_png()
    wav_bytes = _make_panel_wav()
    pkt = _make_panel_sensory_packet()

    # 1. De-render all three modalities into ONE unified CognitiveGraph
    vis_res = ImageToSymbolicDeRenderer().commit_to_workspace(
        ws,
        png_bytes,
        tenant_id=tenant,
        scene_id=scene_id,
        ocr_regions=[OcrTextRegion(text="START", bbox=(35.0, 48.0, 50.0, 18.0), confidence=0.98)],
    )
    aud_res = AudioToSymbolicDeRenderer().commit_to_workspace(
        ws,
        wav_bytes,
        tenant_id=tenant,
        scene_id=scene_id,
        speech_spans=[SpeechSpan(text="cycle started", start_s=0.06, end_s=0.28, confidence=0.95)],
    )
    sen_res = SensoryToSymbolicDeRenderer().commit_to_workspace(
        ws,
        pkt,
        tenant_id=tenant,
        scene_id=scene_id,
    )
    assert vis_res.primitives_count >= 2
    assert aud_res.primitives_count >= 2
    assert sen_res.signal_primitives_count >= 4
    assert sen_res.field_primitives_count >= 1
    assert sen_res.cluster_count == 1
    assert sen_res.discrete_count == 1

    # 2. Cross-modal binding -> CORRELATES_WITH across Vision <-> Audio <-> Sensory
    corrs = CrossModalBindingEngine(max_temporal_gap_s=5.0).commit_correlations(
        ws, tenant_id=tenant, scene_id=scene_id
    )
    assert len(corrs) >= 3
    corr_edges = [e for e in ws.graph.edges.values() if e.edge_type == HCIREdgeType.CORRELATES_WITH]
    assert len(corr_edges) >= 3
    mod_pairs = {
        (e.properties.get("source_modality"), e.properties.get("target_modality"))
        for e in corr_edges
    }
    assert any("vision" in pair for pair in mod_pairs)
    assert any("audio" in pair for pair in mod_pairs)
    assert any(any(m.startswith("sensory") for m in pair) for pair in mod_pairs)

    # 3. Analysis-by-synthesis round-trip verification across ALL THREE modalities simultaneously
    vis_ver = SymbolicSceneProjector().verify_analysis_by_synthesis(
        png_bytes, ws.graph, tenant_id=tenant, scene_id=scene_id, threshold=0.08
    )
    aud_ver = SymbolicAudioProjector().verify_analysis_by_synthesis(
        wav_bytes, ws.graph, tenant_id=tenant, scene_id=scene_id, threshold=0.35
    )
    sen_proj = SymbolicSensoryProjector()
    sen_ver_sig = sen_proj.verify_signal_analysis_by_synthesis(
        pkt.signals_1d["thermal_core"],
        ws.graph,
        tenant_id=tenant,
        channel_id="thermal_core",
        scene_id=scene_id,
        sample_rate_hz=100.0,
        threshold=0.25,
    )
    sen_ver_fld = sen_proj.verify_field_analysis_by_synthesis(
        pkt.fields_2d["tactile_palm"],
        ws.graph,
        tenant_id=tenant,
        channel_id="tactile_palm",
        scene_id=scene_id,
        baseline=0.0,
        threshold=0.25,
    )
    assert vis_ver.passed
    assert aud_ver.passed
    assert sen_ver_sig.passed
    assert sen_ver_fld.passed

    # 4. Project all 3 modalities via KernelServices into the 3 live hubs
    for cap in ("canvas.project_graph", "audio.project_graph", "sensory.project_graph"):
        exec_impl = await services.capability_resolver.resolve(cap)
        assert exec_impl is not None
        res = await exec_impl.execute(
            {"capability": cap, "tenant_id": tenant, "scene_id": scene_id, "full": True}
        )
        assert res["ok"] is True

    await canvas_hub.flush_now(tenant, scene_id)
    await audio_hub.flush_now(tenant, scene_id)
    await sensory_hub.flush_now(tenant, scene_id)

    # 5. Live WebSockets for tenant_alpha receive snapshots; tenant_beta receives NOTHING (isolation)
    test_app = FastAPI()
    test_app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    test_app.include_router(canvas_router)
    test_app.include_router(soundscape_router)
    test_app.include_router(sensory_router)

    token_alpha = jwt.encode(
        {"tenant_id": tenant, "user_id": "u_a", "exp": int(time.time()) + 3600},
        secret,
        algorithm="HS256",
    )
    token_beta = jwt.encode(
        {"tenant_id": "tenant_beta", "user_id": "u_b", "exp": int(time.time()) + 3600},
        secret,
        algorithm="HS256",
    )
    client = TestClient(test_app)

    with client.websocket_connect(
        f"/studio/canvas/ws?scene_id={scene_id}&token={token_alpha}"
    ) as w_vis:
        snap_v = w_vis.receive_json()
        assert snap_v["type"] == "canvas.patch"
        assert len(snap_v["ops"]) >= 2

    with client.websocket_connect(
        f"/studio/audio/ws?scene_id={scene_id}&token={token_alpha}"
    ) as w_aud:
        snap_a = w_aud.receive_json()
        assert snap_a["type"] == "audio.patch"
        assert len(snap_a["ops"]) >= 2

    with client.websocket_connect(
        f"/studio/sensory/ws?scene_id={scene_id}&token={token_alpha}"
    ) as w_sen:
        snap_s = w_sen.receive_json()
        assert snap_s["type"] == "sensory.patch"
        assert len(snap_s["ops"]) >= 5

    # Verify tenant_beta has zero materialized data leaked and receives pong (not tenant_alpha's patch)
    assert canvas_hub.snapshot_patch("tenant_beta", scene_id) is None
    assert audio_hub.snapshot_patch("tenant_beta", scene_id) is None
    assert sensory_hub.snapshot_patch("tenant_beta", scene_id) is None
    with client.websocket_connect(
        f"/studio/sensory/ws?scene_id={scene_id}&token={token_beta}"
    ) as w_beta:
        w_beta.send_json({"type": "ping"})
        pong = w_beta.receive_json()
        assert pong["type"] == "pong"

    canvas_hub.clear_all()
    audio_hub.clear_all()
    sensory_hub.clear_all()

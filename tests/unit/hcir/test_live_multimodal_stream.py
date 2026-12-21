"""Tests for Rust/Python StreamingSpeechVad, LiveMultimodalStreamSession & Studio WS Hub."""

from __future__ import annotations

import base64
import io
import time
import uuid
from typing import Any

import jwt
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from benchmarks.suites.realworld.exp_r2_openworld_multimodal import (
    _render_natural_textured_image,
    _say_to_wav16k,
)
from hbllm.hcir.grounding.audio.de_renderer import _decode_wav_python
from hbllm.hcir.grounding.audio.native_speech import NativeSpeechGroundingEngine
from hbllm.hcir.grounding.contracts.scene import OcrTextRegion
from hbllm.hcir.grounding.live_multimodal_stream import (
    LiveMultimodalStreamSession,
    LiveStreamConfig,
    StreamingSpeechVadAdapter,
)
from hbllm.hcir.grounding.scene.visual_concepts import VisualConceptGroundingEngine
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.multimodal import (
    get_multimodal_stream_hub,
)
from hbllm.serving.studio.multimodal import (
    router as multimodal_router,
)


def _wav_to_padded_pcm16_bytes(
    wav_bytes: bytes, *, pre_s: float = 0.25, post_s: float = 0.45
) -> bytes:
    sr, samples = _decode_wav_python(wav_bytes)
    assert sr == 16000
    full = np.concatenate(
        [
            np.zeros(int(pre_s * sr), dtype=np.float32),
            samples.astype(np.float32),
            np.zeros(int(post_s * sr), dtype=np.float32),
        ]
    )
    return np.round(np.clip(full, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def test_rust_python_streaming_vad_parity_and_caps() -> None:
    wav_b = _say_to_wav16k("turbine valve", voice="Daniel")
    pcm = _wav_to_padded_pcm16_bytes(wav_b, pre_s=0.30, post_s=0.50)

    vad_rs = StreamingSpeechVadAdapter(max_utterance_s=4.0, use_native=True)
    vad_py = StreamingSpeechVadAdapter(max_utterance_s=4.0, use_native=False)
    assert vad_rs.is_native

    segs_rs: list[dict[str, Any]] = []
    segs_py: list[dict[str, Any]] = []
    for off in range(0, len(pcm), 500):
        chunk = pcm[off : off + 500]
        segs_rs.extend(vad_rs.push_pcm_bytes(chunk))
        segs_py.extend(vad_py.push_pcm_bytes(chunk))
    if (last_rs := vad_rs.flush()) is not None:
        segs_rs.append(last_rs)
    if (last_py := vad_py.flush()) is not None:
        segs_py.append(last_py)

    assert len(segs_rs) == len(segs_py) >= 1
    assert abs(float(segs_rs[0]["start_s"]) - float(segs_py[0]["start_s"])) <= 0.04
    assert abs(float(segs_rs[0]["end_s"]) - float(segs_py[0]["end_s"])) <= 0.06
    assert abs(vad_rs.noise_floor_rms() - vad_py.noise_floor_rms()) < 1e-4

    # Hard max_utterance_s cap forces split on continuous signal
    sr = 16000
    t = np.arange(int(1.6 * sr), dtype=np.float32) / float(sr)
    tone = (0.3 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
    tone_pcm = np.round(np.clip(tone, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    cap_vad = StreamingSpeechVadAdapter(max_utterance_s=0.6, min_speech_frames=4, use_native=True)
    cap_segs = cap_vad.push_pcm_bytes(tone_pcm)
    if (tail := cap_vad.flush()) is not None:
        cap_segs.append(tail)
    assert len(cap_segs) >= 2


def test_live_multimodal_stream_session_end_to_end() -> None:
    rng = np.random.default_rng(101)
    ws = HCIRWorkspaceState()
    tenant = "t_live_sess"
    scene = "s_live"

    ReadingCurriculumIngestor().ingest_book(
        "The turbine temperature must stay below 80 degrees. Cobalt gear regulates valve flow.",
        ws,
        source_name="live_manual.md",
        tenant_id=tenant,
    )

    vis = VisualConceptGroundingEngine()
    spk = NativeSpeechGroundingEngine()
    for spk_voice in ("Daniel", "Eddy (English (US))"):
        spk.learn_spoken_word(
            ws,
            _say_to_wav16k("turbine", voice=spk_voice),
            word="turbine",
            tenant_id=tenant,
            speaker_id=spk_voice,
        )

    session = LiveMultimodalStreamSession(
        ws,
        tenant_id=tenant,
        scene_id=scene,
        config=LiveStreamConfig(
            max_camera_window=4,
            motion_stride_frames=3,
            max_telemetry_window=6,
            telemetry_commit_batch=4,
        ),
        visual_concepts=vis,
        speech_engine=spk,
    )

    # 1. Camera frames -> bounded window + Motion V2 + OCR self-teaching
    motion_seen: list[str] = []
    taught_seen: list[str] = []
    for idx in range(6):
        img = Image.new("RGBA", (140, 110), (242, 242, 242, 255))
        arr = np.asarray(img, dtype=np.uint8).copy()
        x0 = 18 + idx * 7
        arr[30:62, x0 : x0 + 26] = (40, 85, 200, 255)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
        upd = session.ingest_camera_frame(
            buf.getvalue(),
            timestamp_s=idx * 0.1,
            ocr_regions=[OcrTextRegion(text="cobalt gear", bbox=(float(x0), 34.0, 26.0, 20.0))],
        )
        motion_seen.extend(upd.motion_kinds)
        taught_seen.extend(upd.self_taught_labels)

    assert session.camera_window_len == 4
    assert any(m.startswith("motion_") for m in motion_seen)
    assert "cobalt_gear" in taught_seen

    # Also test unknown natural object without OCR in a clean scene creates curiosity prompt
    unk_session = LiveMultimodalStreamSession(
        ws,
        tenant_id=tenant,
        scene_id="s_curious_only",
        visual_concepts=vis,
        speech_engine=spk,
    )
    unk_img = _render_natural_textured_image("amber_ring", rng=rng)
    cur_upd = unk_session.ingest_camera_frame(unk_img, timestamp_s=0.7)
    assert len(cur_upd.curiosity_prompts) >= 1
    hyp_id = str(cur_upd.curiosity_prompts[0]["hypothesis_id"])
    res_upd = unk_session.resolve_curiosity(hyp_id, "amber_ring")
    assert "amber_ring" in res_upd.self_taught_labels

    # 2. Telemetry samples -> bounded window + contradiction verdict
    verdicts: list[str] = []
    for s_idx, temp_val in enumerate((85.0, 88.0, 91.0, 93.5, 94.0, 95.0, 96.0, 97.0)):
        t_upd = session.ingest_telemetry_sample(
            "turbine_temperature", temp_val, unit="C", timestamp_s=s_idx * 0.1
        )
        verdicts.extend(str(v.get("verdict")) for v in t_upd.verified_beliefs)

    assert session.telemetry_window_len("turbine_temperature") == 6
    assert "contradicts" in verdicts

    # 3. Streaming audio PCM (unseen speaker Albert) -> Rust VAD -> word decode + synthesized reply
    pcm = _wav_to_padded_pcm16_bytes(_say_to_wav16k("turbine", voice="Albert"))
    words: list[str] = []
    replies: list[str] = []
    for off in range(0, len(pcm), 640):
        a_upd = session.ingest_audio_pcm(pcm[off : off + 640])
        words.extend(a_upd.recognized_words)
        if a_upd.reply_wav_b64:
            replies.append(a_upd.reply_wav_b64)
    fl_upd = session.flush_audio()
    words.extend(fl_upd.recognized_words)
    if fl_upd.reply_wav_b64:
        replies.append(fl_upd.reply_wav_b64)

    assert "turbine" in words
    assert len(replies) >= 1 and len(base64.b64decode(replies[0])) > 1000
    snap = session.status_snapshot()
    assert snap["native_vad"] is True and snap["camera_frames_seen"] == 6


def test_studio_multimodal_ws_auth_isolation_and_live_loop() -> None:
    get_multimodal_stream_hub().reset()
    secret = "test_secret_stream_ws_multimodal_0123456789abcdef"
    app = FastAPI()
    app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    app.include_router(multimodal_router)
    client = TestClient(app)

    now = int(time.time())
    suf = uuid.uuid4().hex[:8]
    tenant_a = f"tenant_ws_a_{suf}"
    tenant_b = f"tenant_ws_b_{suf}"
    tok_a = jwt.encode(
        {
            "tenant_id": tenant_a,
            "sub": "user_a",
            "authorized_scene_ids": ["sc_live"],
            "exp": now + 3600,
        },
        secret,
        algorithm="HS256",
    )
    tok_b = jwt.encode(
        {"tenant_id": tenant_b, "sub": "user_b", "exp": now + 3600},
        secret,
        algorithm="HS256",
    )

    # 1. Fail closed without token & unauthorized scene
    try:
        with client.websocket_connect("/studio/multimodal/ws?scene_id=sc_live"):
            raise AssertionError("Expected unauthenticated WS to close")
    except WebSocketDisconnect as exc:
        assert exc.code == 1008

    try:
        with client.websocket_connect(f"/studio/multimodal/ws?token={tok_a}&scene_id=forbidden"):
            raise AssertionError("Expected unauthorized scene_id to close")
    except WebSocketDisconnect as exc:
        assert exc.code == 1008

    rng = np.random.default_rng(33)
    unk_img = _render_natural_textured_image("cobalt_grid", rng=rng)
    img_b64 = base64.b64encode(unk_img).decode("ascii")

    # 2. Authenticated tenant A live session
    with client.websocket_connect(f"/studio/multimodal/ws?token={tok_a}&scene_id=sc_live") as ws_a:
        init_msg = ws_a.receive_json()
        assert init_msg["type"] == "multimodal.status"
        assert init_msg["status"]["tenant_id"] == tenant_a

        ws_a.send_json({"type": "ping"})
        assert ws_a.receive_json()["type"] == "pong"

        # Telemetry stream (flush immediately after 2 samples)
        ws_a.send_json(
            {"type": "telemetry.sample", "channel": "pressure", "value": 42.0, "timestamp_s": 0.0}
        )
        msg_t0 = ws_a.receive_json()
        assert msg_t0["type"] == "multimodal.update"
        ws_a.send_json(
            {
                "type": "telemetry.sample",
                "channel": "pressure",
                "value": 45.0,
                "timestamp_s": 0.1,
                "flush": True,
            }
        )
        msg_t1 = ws_a.receive_json()
        assert msg_t1["update"]["telemetry_channels_committed"] == ["pressure"]

        # Camera frame -> curiosity discovery -> interactive resolve
        ws_a.send_json({"type": "camera.frame", "image_b64": img_b64, "timestamp_s": 0.2})
        msg_cam = ws_a.receive_json()
        prompts = msg_cam["update"]["curiosity_prompts"]
        assert len(prompts) >= 1
        hyp_id = prompts[0]["hypothesis_id"]

        ws_a.send_json(
            {"type": "curiosity.resolve", "hypothesis_id": hyp_id, "label": "cobalt_grid"}
        )
        msg_res = ws_a.receive_json()
        assert "cobalt_grid" in msg_res["update"]["self_taught_labels"]

        # Audio PCM chunk + flush
        pcm = _wav_to_padded_pcm16_bytes(_say_to_wav16k("turbine", voice="Daniel"))
        ws_a.send_json({"type": "audio.pcm", "pcm_b64": base64.b64encode(pcm).decode("ascii")})
        msg_aud = ws_a.receive_json()
        assert msg_aud["update"]["vad_segments_emitted"] >= 1
        ws_a.send_json({"type": "audio.flush"})
        assert ws_a.receive_json()["type"] == "multimodal.update"

    # 3. REST streams endpoint is strictly tenant isolated
    r_a = client.get("/studio/multimodal/streams", headers={"Authorization": f"Bearer {tok_a}"})
    r_b = client.get("/studio/multimodal/streams", headers={"Authorization": f"Bearer {tok_b}"})
    assert r_a.status_code == 200 and r_a.json()["streams_count"] == 1
    assert r_b.status_code == 200 and r_b.json()["streams_count"] == 0

"""Audio Studio Hub & WebSocket V2 security, revision consistency, and V1 compat tests."""

from __future__ import annotations

import io
import math
import struct
import time
import wave

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hbllm.hcir.grounding.audio import (
    AudioEvidenceBlobStore,
    AudioHypothesisCommitter,
    AudioToSymbolicDeRenderer,
    SymbolicAudioProjector,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioEventOrigin,
    AudioInputEvent,
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    SoundNode,
    SoundOp,
    SpeechSpan,
)
from hbllm.hcir.nodes import (
    AudioObservationNode,
    EventNode,
    HypothesisNode,
    NodeLifecycle,
)
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.soundscape import get_soundscape_hub
from hbllm.serving.studio.soundscape import router as soundscape_router


def test_audio_v2_contract_roundtrip_and_v1_compat() -> None:
    """V2 AudioPatch/AudioInputEvent serialize revision/origin/correlation with full V1 compat."""
    v1_payload = {
        "tenant_id": "t1",
        "scene_id": "s1",
        "seq": 3,
        "ops": [{"op": "clear"}],
    }
    p_v1 = AudioPatch.from_dict(v1_payload)
    assert p_v1.base_revision == 0
    assert p_v1.target_revision == 0
    assert p_v1.event_origin == AudioEventOrigin.HCIR_PROJECTION
    assert p_v1.correlation_id == ""

    v2_ev = AudioInputEvent(
        scene_id="s1",
        event="trigger",
        time_s=0.25,
        base_revision=2,
        event_origin=AudioEventOrigin.USER_INPUT,
        correlation_id="aud_c1",
    )
    rt = AudioInputEvent.from_dict(v2_ev.to_dict())
    assert rt.base_revision == 2
    assert rt.event_origin == AudioEventOrigin.USER_INPUT
    assert rt.correlation_id == "aud_c1"
    env = rt.to_observation_envelope(tenant_id="t1", sequence_number=4)
    assert env.metadata["correlation_id"] == "aud_c1"
    assert env.metadata["event_origin"] == AudioEventOrigin.USER_INPUT.value


def test_audio_v2_hub_and_websocket_security_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    """Audio WS & HTTP hub enforce fail-closed JWT, origin, iss/aud, 409, resync, dedup, limits."""
    secret = "a2_audio_security_secret_32_bytes!!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)
    monkeypatch.setenv("HBLLM_WS_ALLOWED_ORIGINS", "https://studio.hbllm.local")
    monkeypatch.setenv("HBLLM_JWT_ISSUER", "hbllm-auth")
    monkeypatch.setenv("HBLLM_JWT_AUDIENCE", "hbllm-audio")

    hub = get_soundscape_hub()
    hub.clear_all()

    app = FastAPI()
    app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    app.include_router(soundscape_router)
    client = TestClient(app)

    now = int(time.time())
    good_ws_tok = jwt.encode(
        {
            "tenant_id": "t_aud_sec",
            "iss": "hbllm-auth",
            "aud": "hbllm-audio",
            "authorized_scene_ids": ["aud_ok"],
            "exp": now + 3600,
        },
        secret,
        algorithm="HS256",
    )

    # Disallowed origin -> 1008
    with pytest.raises(WebSocketDisconnect) as exc_orig:
        with client.websocket_connect(
            f"/studio/audio/ws?scene_id=aud_ok&token={good_ws_tok}",
            headers={"Origin": "https://evil.host"},
        ):
            pass
    assert exc_orig.value.code == 1008

    # Unauthorized scene -> 1008
    with pytest.raises(WebSocketDisconnect) as exc_scene:
        with client.websocket_connect(
            f"/studio/audio/ws?scene_id=forbidden&token={good_ws_tok}",
            headers={"Origin": "https://studio.hbllm.local"},
        ):
            pass
    assert exc_scene.value.code == 1008

    monkeypatch.delenv("HBLLM_JWT_ISSUER", raising=False)
    monkeypatch.delenv("HBLLM_JWT_AUDIENCE", raising=False)
    http_tok = jwt.encode(
        {"tenant_id": "t_aud_sec", "authorized_scene_ids": ["aud_ok"], "exp": now + 3600},
        secret,
        algorithm="HS256",
    )

    # Push revision 0 -> 1
    r1 = client.post(
        "/studio/audio/patch",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={
            "scene_id": "aud_ok",
            "base_revision": 0,
            "ops": [
                AudioPatchOp(
                    op=AudioPatchOpType.UPSERT,
                    id="snd_1",
                    track=0,
                    placement=AudioPlacement(start_s=0.0, duration_s=0.5, gain=0.8).as_tuple(),
                    node=SoundNode(op=SoundOp.TONE, id="snd_1", f0_hz=440.0).to_dict(),
                ).to_dict()
            ],
        },
    )
    assert r1.status_code == 200 and r1.json()["revision"] == 1

    # Stale base_revision=0 -> HTTP 409
    r_conflict = client.post(
        "/studio/audio/patch",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={
            "scene_id": "aud_ok",
            "base_revision": 0,
            "ops": [AudioPatchOp(op=AudioPatchOpType.REMOVE, id="snd_1").to_dict()],
        },
    )
    assert r_conflict.status_code == 409

    # V1-style push omitting base_revision still succeeds cleanly and advances revision
    r_v1 = client.post(
        "/studio/audio/patch",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={
            "scene_id": "aud_ok",
            "ops": [AudioPatchOp(op=AudioPatchOpType.REMOVE, id="snd_missing").to_dict()],
        },
    )
    assert r_v1.status_code == 200 and r_v1.json()["revision"] == 2

    orig_max_bytes = hub._max_payload_bytes
    orig_rate = hub._max_messages_per_second
    try:
        with client.websocket_connect(
            f"/studio/audio/ws?scene_id=aud_ok&token={http_tok}",
            headers={"Origin": "https://studio.hbllm.local"},
        ) as ws_conn:
            snap = ws_conn.receive_json()
            assert snap["type"] == "audio.patch" and snap["target_revision"] == 2

            # Feedback loop rejection
            ws_conn.send_json(
                {
                    "event": "trigger",
                    "event_origin": AudioEventOrigin.HCIR_PROJECTION.value,
                }
            )
            assert ws_conn.receive_json()["code"] == "event_rejected"

            # Stale revision -> revision_conflict + auto snapshot
            ws_conn.send_json({"event": "trigger", "base_revision": 0})
            err = ws_conn.receive_json()
            assert err["code"] == "revision_conflict" and err["needs_resync"] is True
            assert ws_conn.receive_json()["type"] == "audio.patch"

            # Explicit audio.resync
            ws_conn.send_json({"type": "audio.resync"})
            assert ws_conn.receive_json()["type"] == "audio.patch"

            # Scene spoofing prevented + correlation_id dedup
            ws_conn.send_json(
                {
                    "scene_id": "evil_scene",
                    "event": "trigger",
                    "base_revision": 2,
                    "correlation_id": "ac_1",
                }
            )
            ack = ws_conn.receive_json()
            assert ack["type"] == "audio.ack" and ack["scene_id"] == "aud_ok"

            ws_conn.send_json({"event": "trigger", "base_revision": 2, "correlation_id": "ac_1"})
            assert ws_conn.receive_json()["code"] == "event_rejected"

            # Payload cap + rate limit
            hub._max_payload_bytes = 64
            ws_conn.send_text('{"event":"trigger","pad":"' + ("a" * 128) + '"}')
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
            {"tenant_id": "t_aud_sec", "authorized_scene_ids": ["aud_ok"], "exp": short_exp},
            secret,
            algorithm="HS256",
        )
        fake_now = float(now)
        monkeypatch.setattr("hbllm.serving.studio.soundscape.time.time", lambda: fake_now)
        with client.websocket_connect(
            f"/studio/audio/ws?scene_id=aud_ok&token={short_tok}",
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


def _make_wav_bytes(freq_hz: float = 520.0, dur_s: float = 0.35, sr: int = 16000) -> bytes:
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


def test_audio_three_stage_committer_and_idempotent_projector() -> None:
    """Audio supports hypothesis_only staging, AudioHypothesisCommitter gating, and idempotent revs."""
    ws = HCIRWorkspaceState()
    store = AudioEvidenceBlobStore()
    wav_bytes = _make_wav_bytes()

    de_res = AudioToSymbolicDeRenderer().de_render(
        wav_bytes,
        tenant_id="t_aud_3s",
        scene_id="sc_3s",
        speech_spans=[SpeechSpan(text="alert tone", start_s=0.05, end_s=0.30, confidence=0.95)],
        commit_mode="hypothesis_only",
        evidence_store=store,
    )
    assert de_res.event_ids == [] and de_res.speech_event_ids == []
    assert len(de_res.hypothesis_ids) >= 2
    assert de_res.evidence_ref.startswith("audio_blob://t_aud_3s/")
    assert store.get_wav(de_res.evidence_ref, tenant_id="other") is None
    assert store.get_wav(de_res.evidence_ref, tenant_id="t_aud_3s") == wav_bytes

    ws.commit_operations(de_res.operations, author="test_a3s", tenant_id="t_aud_3s")
    assert [n for n in ws.graph.all_nodes() if isinstance(n, EventNode)] == []
    obs_before = ws.graph.get_node(de_res.observation_node_id)
    assert isinstance(obs_before, AudioObservationNode)

    # Inject one low-confidence hypothesis that must be archived (rejected)
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Provenance, Scope

    low_hyp = HypothesisNode(
        id="hyp_aud_sc_3s_low_0",
        scope=Scope(tenant_id="t_aud_3s"),
        provenance=Provenance(created_by="test", source_node="test"),
        lifecycle=NodeLifecycle.OBSERVED,
        statement="Low confidence murmur",
        confidence=0.25,
        properties={
            "scene_id": "sc_3s",
            "observation_id": de_res.observation_node_id,
            "audio_hypothesis": {
                "target_event_id": "snd_sc_3s_low_0",
                "event_kind": "acoustic_noise",
                "event_data": {"scene_id": "sc_3s"},
                "event_timestamp": 0.1,
                "confidence": 0.25,
                "is_speech": False,
                "start_s": 0.1,
                "end_s": 0.2,
            },
        },
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=low_hyp)],
        author="test_low",
        tenant_id="t_aud_3s",
    )

    promo = AudioHypothesisCommitter().commit_promotions(
        ws, tenant_id="t_aud_3s", scene_id="sc_3s", min_confidence=0.55
    )
    assert promo.promoted_event_ids
    assert promo.promoted_speech_event_ids
    assert "hyp_aud_sc_3s_low_0" in promo.rejected_hypothesis_ids
    rej = ws.graph.get_node("hyp_aud_sc_3s_low_0")
    assert isinstance(rej, HypothesisNode) and rej.lifecycle == NodeLifecycle.ARCHIVED
    assert ws.graph.get_node(de_res.observation_node_id) == obs_before

    proj = SymbolicAudioProjector()
    p1 = proj.project_diff(ws.graph, tenant_id="t_aud_3s", scene_id="sc_3s", full=True)
    p2 = proj.project_diff(ws.graph, tenant_id="t_aud_3s", scene_id="sc_3s", full=False)
    assert p1.base_revision == 0 and p1.target_revision == 1 and p1.ops
    assert p2.ops == () and p2.base_revision == 1 and p2.target_revision == 1

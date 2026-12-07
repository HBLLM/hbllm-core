"""Audio Studio Hub & WebSocket V2 security, revision consistency, and V1 compat tests."""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioEventOrigin,
    AudioInputEvent,
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    SoundNode,
    SoundOp,
)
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

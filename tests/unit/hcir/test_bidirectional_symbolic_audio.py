"""Unit and integration tests for Bidirectional Symbolic Audio & Real-Time Soundscape."""

from __future__ import annotations

import base64
import time
from typing import Any

import hbllm_perception_rs
import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hbllm.hcir.capabilities.audio_capabilities import AUDIO_CAPABILITIES
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.audio import (
    AudioToSymbolicDeRenderer,
    SymbolicAudioProjector,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    SoundNode,
    SoundOp,
    SpeechSpan,
)
from hbllm.hcir.grounding.contracts.enums import ModalitySource, TrafficClass
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.features.feature_extractor import StructuredAudioFeatureExtractor
from hbllm.hcir.kernel.event_bus import KernelEventType
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    EventNode,
    HCIREdgeType,
)
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.perception.audio_in_node import AudioInputNode
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.soundscape import (
    SoundscapeSessionHub,
    get_soundscape_hub,
)
from hbllm.serving.studio.soundscape import (
    router as soundscape_router,
)


def _make_synthetic_soundscape_wav() -> bytes:
    """Synthesize a 1.7s PCM16 WAV containing tone, harmonic, chirp, pulse, and noise."""
    prims = [
        hbllm_perception_rs.ExtractedAudioPrimitive(
            kind="tone",
            start_s=0.05,
            duration_s=0.25,
            f0_hz=440.0,
            f1_hz=440.0,
            gain=0.7,
        ),
        hbllm_perception_rs.ExtractedAudioPrimitive(
            kind="harmonic",
            start_s=0.40,
            duration_s=0.25,
            f0_hz=220.0,
            f1_hz=220.0,
            harmonics=[1.0, 0.6, 0.4, 0.25],
            gain=0.7,
        ),
        hbllm_perception_rs.ExtractedAudioPrimitive(
            kind="chirp",
            start_s=0.75,
            duration_s=0.30,
            f0_hz=300.0,
            f1_hz=900.0,
            gain=0.7,
        ),
        hbllm_perception_rs.ExtractedAudioPrimitive(
            kind="pulse",
            start_s=1.15,
            duration_s=0.06,
            f0_hz=180.0,
            f1_hz=180.0,
            gain=0.85,
            attack_s=0.002,
            decay_s=0.02,
            sustain=0.2,
            release_s=0.02,
        ),
        hbllm_perception_rs.ExtractedAudioPrimitive(
            kind="noise",
            start_s=1.35,
            duration_s=0.25,
            f0_hz=0.0,
            f1_hz=0.0,
            spectral_centroid_hz=2400.0,
            bandwidth_hz=1200.0,
            gain=0.65,
        ),
    ]
    return bytes(
        hbllm_perception_rs.synthesize_audio_primitives(
            prims, sample_rate=16000, total_duration_s=1.70
        )
    )


def _make_verified_workspace() -> tuple[HCIRWorkspaceState, TransactionManager]:
    ws = HCIRWorkspaceState()
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    return ws, tm


def test_rust_vs_python_audio_primitive_extraction_parity() -> None:
    wav_bytes = _make_synthetic_soundscape_wav()
    de_renderer = AudioToSymbolicDeRenderer()

    rust_res = de_renderer.de_render(
        wav_bytes, tenant_id="t_aud_par", scene_id="s1", use_native=True
    )
    py_res = de_renderer.de_render(
        wav_bytes, tenant_id="t_aud_par", scene_id="s1", use_native=False
    )

    assert rust_res.primitives_count == py_res.primitives_count
    assert rust_res.primitives_count >= 5

    rust_kinds = sorted(
        str(op.node_data.get("event_kind"))
        for op in rust_res.operations
        if op.op == TransactionOp.UPSERT_NODE
        and isinstance(op.node_data, dict)
        and op.node_data.get("node_type") == "event"
    )
    py_kinds = sorted(
        str(op.node_data.get("event_kind"))
        for op in py_res.operations
        if op.op == TransactionOp.UPSERT_NODE
        and isinstance(op.node_data, dict)
        and op.node_data.get("node_type") == "event"
    )
    assert rust_kinds == py_kinds
    for expected in (
        "acoustic_tone",
        "acoustic_harmonic",
        "acoustic_chirp",
        "acoustic_pulse",
        "acoustic_noise",
    ):
        assert expected in rust_kinds


def test_rust_audio_synthesis_and_residual() -> None:
    wav_a = _make_synthetic_soundscape_wav()
    assert hbllm_perception_rs.compute_audio_residual(wav_a, wav_a) == pytest.approx(0.0, abs=1e-6)

    wav_sil = bytes(
        hbllm_perception_rs.synthesize_audio_primitives(
            [{"kind": "tone", "start_s": 0.0, "duration_s": 0.5, "f0_hz": 440.0, "gain": 0.0}],
            sample_rate=16000,
            total_duration_s=1.70,
        )
    )
    assert hbllm_perception_rs.compute_audio_residual(wav_a, wav_sil) > 0.7


def test_audio_derender_temporal_edges_and_speech_binding() -> None:
    wav_bytes = _make_synthetic_soundscape_wav()
    speech_spans = [
        SpeechSpan(text="alert tone", start_s=0.06, end_s=0.28, confidence=0.95, lang="en")
    ]
    ws, tm = _make_verified_workspace()
    de_renderer = AudioToSymbolicDeRenderer()
    res = de_renderer.de_render(
        wav_bytes,
        tenant_id="t_aud_rel",
        scene_id="env",
        speech_spans=speech_spans,
    )
    assert tm.commit(
        HCIRTransaction(author="test_aud_rel", tenant_id="t_aud_rel", operations=res.operations)
    ).is_committed

    assert res.speech_count == 1
    before_edges = [e for e in ws.graph.edges.values() if e.edge_type == HCIREdgeType.BEFORE]
    during_edges = [e for e in ws.graph.edges.values() if e.edge_type == HCIREdgeType.DURING]
    part_edges = [e for e in ws.graph.edges.values() if e.edge_type == HCIREdgeType.PART_OF]

    assert len(before_edges) >= 3
    assert len(during_edges) == 1
    assert during_edges[0].sources[0] == res.speech_event_ids[0]
    assert len(part_edges) == 1
    assert part_edges[0].targets[0] == res.event_ids[0]


def test_audio_projector_delta_modulate_remove_and_concept_slots() -> None:
    ws, tm = _make_verified_workspace()
    scope = Scope(tenant_id="t_aud_proj")

    concept = AcousticConceptNode(
        id="ac_chime",
        scope=scope,
        label="Door Chime",
        sound_type="event",
        properties={
            "sound_ast": SoundNode(
                op=SoundOp.HARMONIC,
                id="chime_proto",
                f0_hz=440.0,
                harmonics=(1.0, 0.5, 0.25),
            ).to_dict()
        },
    )
    ev = EventNode(
        id="snd_chime_1",
        scope=scope,
        event_kind="acoustic_harmonic",
        event_timestamp=0.1,
        event_data={
            "scene_id": "home",
            "placement": [0.1, 0.3, 0.7, 0.0, 0.0],
            "slots": {"f0_hz": 523.25},
        },
    )
    edge = HCIREdge(
        id="e_inst_chime",
        edge_type=HCIREdgeType.INSTANCE_OF,
        sources=["snd_chime_1"],
        targets=["ac_chime"],
    )
    assert tm.commit(
        HCIRTransaction(
            author="test_aud_proj",
            tenant_id="t_aud_proj",
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=concept),
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev),
                TransactionOperation(op=TransactionOp.ADD_EDGE, edge=edge),
            ],
        )
    ).is_committed

    projector = SymbolicAudioProjector()
    p1 = projector.project_diff(ws.graph, tenant_id="t_aud_proj", scene_id="home")
    assert len(p1.ops) == 1
    assert p1.ops[0].op == AudioPatchOpType.UPSERT
    assert p1.ops[0].node is not None
    assert p1.ops[0].node["f0_hz"] == pytest.approx(523.25)

    # Placement-only update -> lightweight MODULATE
    moved = ev.model_copy(
        update={
            "event_data": {
                **ev.event_data,
                "placement": [0.4, 0.3, 0.8, 0.0, 0.0],
            }
        }
    )
    assert tm.commit(
        HCIRTransaction(
            author="test_aud_proj",
            tenant_id="t_aud_proj",
            operations=[TransactionOperation(op=TransactionOp.UPSERT_NODE, node=moved)],
        )
    ).is_committed
    p2 = projector.project_diff(ws.graph, tenant_id="t_aud_proj", scene_id="home")
    assert len(p2.ops) == 1
    assert p2.ops[0].op == AudioPatchOpType.MODULATE
    assert p2.ops[0].placement == (0.4, 0.3, 0.8, 0.0, 0.0)

    # Remove event -> REMOVE
    assert tm.commit(
        HCIRTransaction(
            author="test_aud_proj",
            tenant_id="t_aud_proj",
            operations=[TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="snd_chime_1")],
        )
    ).is_committed
    p3 = projector.project_diff(ws.graph, tenant_id="t_aud_proj", scene_id="home")
    assert len(p3.ops) == 1
    assert p3.ops[0].op == AudioPatchOpType.REMOVE
    assert p3.ops[0].id == "snd_chime_1"


def test_audio_analysis_by_synthesis_round_trip_and_mismatch() -> None:
    wav_bytes = _make_synthetic_soundscape_wav()
    ws, tm = _make_verified_workspace()
    de_renderer = AudioToSymbolicDeRenderer()
    res = de_renderer.de_render(wav_bytes, tenant_id="t_aud_syn", scene_id="rt")
    assert tm.commit(
        HCIRTransaction(author="test_aud_syn", tenant_id="t_aud_syn", operations=res.operations)
    ).is_committed

    projector = SymbolicAudioProjector()
    ok_ver = projector.verify_analysis_by_synthesis(
        wav_bytes, ws.graph, tenant_id="t_aud_syn", scene_id="rt", threshold=0.35
    )
    assert ok_ver.passed
    assert ok_ver.residual <= 0.35
    assert ok_ver.prediction_error_op is None

    empty_ws, _ = _make_verified_workspace()
    bad_ver = projector.verify_analysis_by_synthesis(
        wav_bytes, empty_ws.graph, tenant_id="t_aud_syn", scene_id="rt", threshold=0.25
    )
    assert not bad_ver.passed
    assert bad_ver.residual > 0.25
    assert bad_ver.prediction_error_op is not None
    assert isinstance(bad_ver.prediction_error_op.node_data, dict)
    assert bad_ver.prediction_error_op.node_data.get("node_type") == "prediction_error"


@pytest.mark.asyncio
async def test_structured_audio_feature_extractor_and_speech_spans() -> None:
    env = ObservationEnvelope.create(
        observation_id="obs_aud_1",
        source_modality=ModalitySource.AUDIO,
        source_channel_id="mic_0",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=1,
        raw_payload_ref="audio://clip_1",
        metadata={
            "audio_primitives": [
                {
                    "kind": "chirp",
                    "start_s": 0.1,
                    "duration_s": 0.3,
                    "f0_hz": 300.0,
                    "f1_hz": 900.0,
                    "spectral_centroid_hz": 600.0,
                    "bandwidth_hz": 200.0,
                    "spectral_flatness": 0.1,
                    "zcr": 0.1,
                    "gain": 0.7,
                    "confidence": 0.92,
                }
            ],
            "speech_spans": [
                {"text": "warning beep", "start_s": 0.1, "end_s": 0.4, "confidence": 0.95}
            ],
        },
    )
    ext = StructuredAudioFeatureExtractor()
    assert ext.can_extract(env)
    vecs = ext.extract(env)
    assert len(vecs) == 2
    assert vecs[0].feature_metadata["kind"] == "chirp"
    assert vecs[1].feature_metadata["text"] == "warning beep"

    # Also test AudioInputNode._transcribe_file_spans with mocked Whisper model
    node = AudioInputNode(node_id="aud_test")

    class _FakeWhisper:
        def transcribe(self, file_path: str, fp16: bool = False) -> dict[str, Any]:
            return {
                "language": "en",
                "segments": [{"text": "door open", "start": 0.2, "end": 0.9, "avg_logprob": -0.1}],
            }

    node._whisper_model = _FakeWhisper()
    spans = await node._transcribe_file_spans("dummy.wav")
    assert len(spans) == 1
    assert spans[0]["text"] == "door open"
    assert spans[0]["start_s"] == pytest.approx(0.2)
    assert spans[0]["end_s"] == pytest.approx(0.9)


@pytest.mark.asyncio
async def test_kernel_audio_capabilities_and_event_bus() -> None:
    ws, _ = _make_verified_workspace()
    services = KernelServices.create_default(ws)

    for cap in AUDIO_CAPABILITIES:
        assert await services.capability_resolver.resolve(cap) is not None

    emitted_events: list[Any] = []
    services.event_bus.subscribe(KernelEventType.AUDIO_PATCH_EMITTED, emitted_events.append)

    emit_exec = await services.capability_resolver.resolve("audio.emit_patch")
    assert emit_exec is not None
    out = await emit_exec.execute(
        {
            "capability": "audio.emit_patch",
            "tenant_id": "t_ac",
            "scene_id": "s_ac",
            "duration_s": 0.5,
            "ops": [
                {
                    "op": "upsert",
                    "id": "a1",
                    "placement": [0.0, 0.25, 0.7, 0.0, 0.0],
                    "node": {"op": "tone", "f0_hz": 440.0},
                }
            ],
        }
    )
    assert out["ok"] is True
    assert out["op_count"] == 1
    assert len(emitted_events) == 1

    ev = EventNode(
        id="snd_proj_1",
        scope=Scope(tenant_id="t_ac"),
        event_kind="acoustic_tone",
        event_data={
            "scene_id": "s_ac",
            "sound_form": SoundNode(op=SoundOp.TONE, f0_hz=660.0).to_dict(),
            "placement": [0.1, 0.2, 0.6, 0.0, 0.0],
        },
    )
    services.transaction_manager.commit(
        HCIRTransaction(
            author="test_ac",
            tenant_id="t_ac",
            operations=[TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev)],
        )
    )
    proj_exec = await services.capability_resolver.resolve("audio.project_graph")
    assert proj_exec is not None
    proj_out = await proj_exec.execute(
        {"capability": "audio.project_graph", "tenant_id": "t_ac", "scene_id": "s_ac"}
    )
    assert proj_out["ok"] is True
    assert proj_out["op_count"] == 1
    assert len(emitted_events) == 2

    clear_exec = await services.capability_resolver.resolve("audio.clear")
    assert clear_exec is not None
    clr_out = await clear_exec.execute(
        {"capability": "audio.clear", "tenant_id": "t_ac", "scene_id": "s_ac"}
    )
    assert clr_out["ok"] is True
    assert clr_out["patch"]["ops"][0]["op"] == "clear"


@pytest.mark.asyncio
async def test_soundscape_hub_coalescing_and_tenant_isolation() -> None:
    hub = SoundscapeSessionHub(flush_interval_s=0.05)

    p1 = AudioPatch(
        tenant_id="t_a",
        scene_id="s1",
        seq=1,
        ops=(
            AudioPatchOp(
                op=AudioPatchOpType.UPSERT,
                id="tone1",
                placement=AudioPlacement(start_s=0.0, duration_s=0.2, gain=0.5).as_tuple(),
                node=SoundNode(op=SoundOp.TONE, f0_hz=440.0).to_dict(),
            ),
        ),
    )
    p2 = AudioPatch(
        tenant_id="t_a",
        scene_id="s1",
        seq=2,
        ops=(
            AudioPatchOp(
                op=AudioPatchOpType.MODULATE,
                id="tone1",
                placement=(0.5, 0.2, 0.9, 0.0, 0.0),
            ),
        ),
    )
    p_other = AudioPatch(
        tenant_id="t_b",
        scene_id="s1",
        seq=1,
        ops=(AudioPatchOp(op=AudioPatchOpType.REMOVE, id="ghost"),),
    )
    hub.enqueue_patch(p1)
    hub.enqueue_patch(p2)
    hub.enqueue_patch(p_other)

    flushed_a = await hub.flush_now("t_a", "s1")
    assert len(flushed_a) == 1
    assert len(flushed_a[0].ops) == 1
    assert flushed_a[0].ops[0].op == AudioPatchOpType.UPSERT
    assert flushed_a[0].ops[0].placement == (0.5, 0.2, 0.9, 0.0, 0.0)

    flushed_b = await hub.flush_now("t_b", "s1")
    assert len(flushed_b) == 1
    assert flushed_b[0].tenant_id == "t_b"


def test_studio_soundscape_ws_http_derender_and_synthesize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "audio_test_jwt_secret_key_32_bytes!!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    hub = get_soundscape_hub()
    hub.clear_all()

    test_app = FastAPI()
    test_app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    test_app.include_router(soundscape_router)

    token_a = jwt.encode(
        {"tenant_id": "tenant_audio_a", "user_id": "u1", "exp": int(time.time()) + 3600},
        secret,
        algorithm="HS256",
    )
    client = TestClient(test_app)

    # Fail-closed unauthenticated WS & POST
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/studio/audio/ws"):
            pass
    assert exc_info.value.code == 1008

    assert (
        client.post("/studio/audio/patch", json={"scene_id": "demo", "ops": []}).status_code == 401
    )

    html_resp = client.get("/studio/audio", headers={"Authorization": f"Bearer {token_a}"})
    assert html_resp.status_code == 200
    assert "HBLLM Real-Time Symbolic Soundscape" in html_resp.text

    wav_b64 = base64.b64encode(_make_synthetic_soundscape_wav()).decode("ascii")
    der_resp = client.post(
        "/studio/audio/de-render",
        headers={"Authorization": f"Bearer {token_a}"},
        json={
            "wav_b64": wav_b64,
            "scene_id": "demo",
            "speech_spans": [{"text": "tone ping", "start_s": 0.06, "end_s": 0.28}],
            "verify": True,
        },
    )
    assert der_resp.status_code == 200
    der_data = der_resp.json()
    assert der_data["ok"] is True
    assert der_data["primitives_count"] >= 5
    assert der_data["speech_count"] == 1
    assert der_data["verification"]["passed"] is True

    # Synthesize from stored snapshot
    syn_resp = client.post(
        "/studio/audio/synthesize",
        headers={"Authorization": f"Bearer {token_a}"},
        json={"scene_id": "demo"},
    )
    assert syn_resp.status_code == 200
    syn_data = syn_resp.json()
    assert syn_data["ok"] is True
    assert syn_data["byte_length"] > 44

    # Bidirectional WS round-trip
    with client.websocket_connect(f"/studio/audio/ws?scene_id=demo&token={token_a}") as ws_conn:
        snap = ws_conn.receive_json()
        assert snap["type"] == "audio.patch"
        assert snap["tenant_id"] == "tenant_audio_a"
        assert len(snap["ops"]) >= 4

        ws_conn.send_json(
            {
                "event": "trigger",
                "time_s": 0.12,
                "hit_event_id": der_data["event_ids"][0],
            }
        )
        ack = ws_conn.receive_json()
        assert ack["type"] == "audio.ack"
        assert ack["event"] == "trigger"
        assert ack["observation_id"].startswith("obs_audio_")

    hub.clear_all()

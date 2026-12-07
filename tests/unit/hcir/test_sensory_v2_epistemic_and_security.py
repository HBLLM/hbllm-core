"""Sensory V2 (S2) epistemic grounding, 4-channel metrics, benchmark, and Hub security tests."""

from __future__ import annotations

import math
import time

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from benchmarks.suites.sensory import run_s2_sensory_roundtrip_benchmark
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    GroundTruthSensoryEvent,
    SensoryChannelSpec,
    SensoryEventOrigin,
    SensoryNode,
    SensoryOp,
    SensoryPacket,
    SensoryPatch,
    SensoryPatchOp,
    SensoryPatchOpType,
)
from hbllm.hcir.grounding.sensory import (
    SensoryEvidenceBlobStore,
    SensoryHypothesisCommitter,
    SensoryToSymbolicDeRenderer,
    SymbolicSensoryProjector,
    evaluate_sensory_verification,
)
from hbllm.hcir.nodes import EventNode, HypothesisNode, NodeLifecycle, ObservationNode
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.sensory import (
    SensoryRevisionConflictError,
    SensorySessionHub,
    get_sensory_hub,
)
from hbllm.serving.studio.sensory import router as sensory_router


def test_s2_three_stage_promotion_blob_store_and_four_channel_metrics() -> None:
    """S2: Stage 1 Obs -> Stage 2 Hyps -> Stage 3 Committer + 4-channel metrics & S2 benchmark."""
    ws = HCIRWorkspaceState()
    store = SensoryEvidenceBlobStore()
    sr = 100.0
    sig = [10.0 + 4.0 * math.sin(2.0 * math.pi * 5.0 * (i / sr)) for i in range(100)]
    pkt = SensoryPacket(
        signals_1d={"vib": sig},
        discrete_events=[
            DiscreteSensorReading(
                channel_id="low_conf_sw",
                state_value="tripped",
                timestamp_s=0.5,
                confidence=0.35,
            )
        ],
        channels={
            "vib": SensoryChannelSpec(
                channel_id="vib", modality=ModalitySource.IMU, unit="m/s^2", sample_rate_hz=sr
            )
        },
        timestamp_s=50.0,
    )

    de_res = SensoryToSymbolicDeRenderer().de_render(
        pkt,
        tenant_id="t_s2",
        scene_id="sc_s2",
        commit_mode="hypothesis_only",
        evidence_store=store,
    )
    assert de_res.event_ids == []
    assert len(de_res.hypothesis_ids) >= 2
    assert de_res.evidence_ref.startswith("sensory_blob://t_s2/")
    assert store.get_packet(de_res.evidence_ref, tenant_id="t_other") is None
    assert store.get_packet(de_res.evidence_ref, tenant_id="t_s2") is not None

    ws.commit_operations(de_res.operations, author="test_s2", tenant_id="t_s2")
    committer = SensoryHypothesisCommitter()
    promo = committer.commit_promotions(ws, tenant_id="t_s2", scene_id="sc_s2", min_confidence=0.60)
    assert promo.promoted_event_ids
    assert any("low_conf_sw" in hid for hid in promo.rejected_hypothesis_ids)

    rej = ws.graph.get_node("hyp_sen_sc_s2_low_conf_sw_disc_0")
    assert isinstance(rej, HypothesisNode) and rej.lifecycle == NodeLifecycle.ARCHIVED
    assert isinstance(ws.graph.get_node(de_res.observation_node_id), ObservationNode)

    # 4-channel verification: unlabeled -> semantic_error is None
    proj = SymbolicSensoryProjector()
    ver = proj.verify_signal_analysis_by_synthesis(
        sig,
        ws.graph,
        tenant_id="t_s2",
        channel_id="vib",
        scene_id="sc_s2",
        sample_rate_hz=sr,
        threshold=0.30,
    )
    assert ver.metrics is not None
    assert ver.metrics.semantic_error is None

    # Idempotent empty diff keeps target_revision == base_revision
    p1 = proj.project_diff(ws.graph, tenant_id="t_s2", scene_id="sc_s2", full=True)
    p2 = proj.project_diff(ws.graph, tenant_id="t_s2", scene_id="sc_s2", full=False)
    assert p1.target_revision == 1
    assert p2.ops == ()
    assert p2.base_revision == 1 and p2.target_revision == 1

    # Labeled ground-truth check computes explicit semantic_error
    vib_evs = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, EventNode)
        and n.scope.tenant_id == "t_s2"
        and n.event_data.get("channel_id") == "vib"
    ]
    labeled = evaluate_sensory_verification(
        sig,
        ver.reconstructed,
        ws.graph,
        tenant_id="t_s2",
        channel_id="vib",
        scene_id="sc_s2",
        sample_rate_hz=sr,
        ground_truth_events=[
            GroundTruthSensoryEvent(
                event_id="gt1",
                channel_id="vib",
                kind="oscillation",
                start_s=0.0,
                semantic_label="bearing_hum",
            )
        ],
        predicted_semantic_labels={vib_evs[0].id: "bearing_hum"},
    )
    assert labeled.semantic_error == 0.0

    # S2 Benchmark
    report = run_s2_sensory_roundtrip_benchmark(seed=42, use_native=True)
    assert report.total_cases == 8
    assert report.mean_signal_error < 0.15
    assert report.provenance_completeness_rate == 1.0
    assert report.blob_isolation_rate == 1.0
    assert report.unlabeled_semantic_none_rate == 1.0


def test_s2_sensory_hub_and_websocket_security_hardening(monkeypatch: pytest.MonkeyPatch) -> None:
    """S2-WS: Origin allowlist, authorized_scene_ids, iss/aud, mid-session exp, 409, resync & limits."""
    secret = "s2_sensory_security_secret_32_bytes!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)
    monkeypatch.setenv("HBLLM_WS_ALLOWED_ORIGINS", "https://studio.hbllm.local")
    monkeypatch.setenv("HBLLM_JWT_ISSUER", "hbllm-auth")
    monkeypatch.setenv("HBLLM_JWT_AUDIENCE", "hbllm-sensory")

    hub = get_sensory_hub()
    hub.clear_all()

    test_app = FastAPI()
    test_app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    test_app.include_router(sensory_router)
    client = TestClient(test_app)

    now = int(time.time())
    good_ws_tok = jwt.encode(
        {
            "tenant_id": "t_sen_sec",
            "iss": "hbllm-auth",
            "aud": "hbllm-sensory",
            "authorized_scene_ids": ["sen_ok"],
            "exp": now + 3600,
        },
        secret,
        algorithm="HS256",
    )

    with pytest.raises(WebSocketDisconnect) as exc_orig:
        with client.websocket_connect(
            f"/studio/sensory/ws?scene_id=sen_ok&token={good_ws_tok}",
            headers={"Origin": "https://evil.host"},
        ):
            pass
    assert exc_orig.value.code == 1008

    with pytest.raises(WebSocketDisconnect) as exc_scene:
        with client.websocket_connect(
            f"/studio/sensory/ws?scene_id=forbidden&token={good_ws_tok}",
            headers={"Origin": "https://studio.hbllm.local"},
        ):
            pass
    assert exc_scene.value.code == 1008

    monkeypatch.delenv("HBLLM_JWT_ISSUER", raising=False)
    monkeypatch.delenv("HBLLM_JWT_AUDIENCE", raising=False)
    http_tok = jwt.encode(
        {"tenant_id": "t_sen_sec", "authorized_scene_ids": ["sen_ok"], "exp": now + 3600},
        secret,
        algorithm="HS256",
    )

    r1 = client.post(
        "/studio/sensory/patch",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={
            "scene_id": "sen_ok",
            "base_revision": 0,
            "ops": [
                SensoryPatchOp(
                    op=SensoryPatchOpType.UPSERT,
                    id="ch1",
                    channel_id="temp",
                    node=SensoryNode(
                        op=SensoryOp.CONSTANT, id="ch1", channel_id="temp", mean=42.0
                    ).to_dict(),
                ).to_dict()
            ],
        },
    )
    assert r1.status_code == 200 and r1.json()["revision"] == 1

    r_conflict = client.post(
        "/studio/sensory/patch",
        headers={"Authorization": f"Bearer {http_tok}"},
        json={
            "scene_id": "sen_ok",
            "base_revision": 0,
            "ops": [SensoryPatchOp(op=SensoryPatchOpType.REMOVE, id="ch1").to_dict()],
        },
    )
    assert r_conflict.status_code == 409

    orig_max_bytes = hub._max_payload_bytes
    orig_rate = hub._max_messages_per_second
    try:
        with client.websocket_connect(
            f"/studio/sensory/ws?scene_id=sen_ok&token={http_tok}",
            headers={"Origin": "https://studio.hbllm.local"},
        ) as ws_conn:
            snap = ws_conn.receive_json()
            assert snap["type"] == "sensory.patch"
            assert snap["target_revision"] == 1

            # Loop prevention
            ws_conn.send_json(
                {
                    "channel_id": "temp",
                    "event_origin": SensoryEventOrigin.HCIR_PROJECTION.value,
                }
            )
            assert ws_conn.receive_json()["code"] == "event_rejected"

            # Stale revision -> resync
            ws_conn.send_json({"channel_id": "temp", "base_revision": 0})
            err = ws_conn.receive_json()
            assert err["code"] == "revision_conflict" and err["needs_resync"] is True
            assert ws_conn.receive_json()["type"] == "sensory.patch"

            # Explicit resync
            ws_conn.send_json({"type": "sensory.resync"})
            assert ws_conn.receive_json()["type"] == "sensory.patch"

            # Scene spoofing prevented + correlation dedup
            ws_conn.send_json(
                {
                    "scene_id": "evil",
                    "channel_id": "temp",
                    "base_revision": 1,
                    "correlation_id": "c1",
                }
            )
            ack = ws_conn.receive_json()
            assert ack["type"] == "sensory.ack" and ack["scene_id"] == "sen_ok"

            ws_conn.send_json({"channel_id": "temp", "base_revision": 1, "correlation_id": "c1"})
            assert ws_conn.receive_json()["code"] == "event_rejected"

            # Payload cap + rate limit
            hub._max_payload_bytes = 64
            ws_conn.send_text('{"channel_id":"temp","pad":"' + ("a" * 128) + '"}')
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
            {"tenant_id": "t_sen_sec", "authorized_scene_ids": ["sen_ok"], "exp": short_exp},
            secret,
            algorithm="HS256",
        )
        fake_now = float(now)
        monkeypatch.setattr("hbllm.serving.studio.sensory.time.time", lambda: fake_now)
        with client.websocket_connect(
            f"/studio/sensory/ws?scene_id=sen_ok&token={short_tok}",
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

    unit_hub = SensorySessionHub()
    unit_hub.enqueue_patch(
        SensoryPatch(
            tenant_id="t",
            scene_id="s",
            seq=1,
            base_revision=0,
            target_revision=1,
            ops=(SensoryPatchOp(op=SensoryPatchOpType.REMOVE, id="a"),),
        ),
        strict_revision=True,
    )
    with pytest.raises(SensoryRevisionConflictError):
        unit_hub.enqueue_patch(
            SensoryPatch(
                tenant_id="t",
                scene_id="s",
                seq=2,
                base_revision=0,
                target_revision=1,
                ops=(SensoryPatchOp(op=SensoryPatchOpType.REMOVE, id="b"),),
            ),
            strict_revision=True,
        )

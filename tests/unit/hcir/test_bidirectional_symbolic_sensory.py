"""Unit and integration tests for Universal Bidirectional Sensory Substrate."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hbllm.hcir.capabilities.sensory_capabilities import SENSORY_CAPABILITIES
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.contracts.enums import ModalitySource, TrafficClass
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryChannelSpec,
    SensoryNode,
    SensoryOp,
    SensoryPacket,
    SensoryPatch,
    SensoryPatchOp,
    SensoryPatchOpType,
)
from hbllm.hcir.grounding.features.feature_extractor import StructuredSensoryFeatureExtractor
from hbllm.hcir.grounding.sensory import (
    SensoryToSymbolicDeRenderer,
    SymbolicSensoryProjector,
)
from hbllm.hcir.kernel.event_bus import KernelEventType
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import (
    EventNode,
    GroundedConceptNode,
    HCIREdgeType,
)
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.sensory import SensorySessionHub, get_sensory_hub
from hbllm.serving.studio.sensory import router as sensory_router


def _make_multi_regime_1d_signal() -> list[float]:
    sr = 100.0
    samples: list[float] = []
    samples.extend([20.0] * 50)
    for k in range(50):
        samples.append(20.0 + 15.0 * k / 49.0)
    samples.extend([50.0] * 50)
    for k in range(80):
        t = k / sr
        samples.append(50.0 + 4.0 * math.sin(2.0 * math.pi * 5.0 * t))
    for k in range(50):
        samples.append(75.0 if k in (25, 26) else 20.0)
    rng = random.Random(42)
    for _ in range(60):
        samples.append(30.0 + rng.uniform(-6.0, 6.0))
    return samples


def _make_2d_field() -> list[list[float]]:
    w, h = 16, 16
    field: list[list[float]] = []
    for y in range(h):
        row: list[float] = []
        for x in range(w):
            base = 20.0 + 0.5 * x + 0.3 * y
            dx = (x + 0.5) - 9.0
            dy = (y + 0.5) - 10.0
            patch = 18.0 * math.exp(-0.2 * (dx * dx + dy * dy))
            row.append(base + patch)
        field.append(row)
    return field


def _make_verified_workspace() -> tuple[HCIRWorkspaceState, TransactionManager]:
    ws = HCIRWorkspaceState()
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    return ws, tm


def test_rust_vs_python_sensory_parity_1d_2d_3d() -> None:
    sig = _make_multi_regime_1d_signal()
    field = _make_2d_field()
    pts = [
        (1.0, 1.0, 0.5),
        (1.1, 1.0, 0.5),
        (1.0, 1.1, 0.5),
        (1.1, 1.1, 0.5),
        (8.0, 8.0, 2.0),
        (8.1, 8.0, 2.0),
        (8.0, 8.1, 2.0),
    ]
    pkt = SensoryPacket(
        signals_1d={"temp_multi": sig},
        fields_2d={"tactile_pad": field},
        point_clouds={"lidar_front": pts},
        discrete_events=[
            DiscreteSensorReading(
                channel_id="door_switch",
                state_value="open",
                prev_value="closed",
                timestamp_s=1.2,
                modality=ModalitySource.DISCRETE,
            )
        ],
        channels={
            "temp_multi": SensoryChannelSpec(
                channel_id="temp_multi",
                modality=ModalitySource.THERMAL,
                unit="C",
                sample_rate_hz=100.0,
            ),
            "tactile_pad": SensoryChannelSpec(
                channel_id="tactile_pad", modality=ModalitySource.TACTILE, unit="kPa", dimensions=2
            ),
            "lidar_front": SensoryChannelSpec(
                channel_id="lidar_front", modality=ModalitySource.LIDAR, unit="m", dimensions=3
            ),
        },
    )

    de_renderer = SensoryToSymbolicDeRenderer()
    rust_res = de_renderer.de_render(pkt, tenant_id="t_sen_par", scene_id="s1", use_native=True)
    py_res = de_renderer.de_render(pkt, tenant_id="t_sen_par", scene_id="s1", use_native=False)

    assert rust_res.signal_primitives_count == py_res.signal_primitives_count
    assert rust_res.field_primitives_count == py_res.field_primitives_count
    assert rust_res.cluster_count == py_res.cluster_count == 2
    assert rust_res.discrete_count == py_res.discrete_count == 1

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
        "sensory_constant",
        "sensory_ramp",
        "sensory_step",
        "sensory_oscillation",
        "sensory_spike",
        "sensory_noisy_band",
        "sensory_gradient",
        "sensory_contact_patch",
        "sensory_point_cluster",
        "sensory_discrete_state",
    ):
        assert expected in rust_kinds


def test_sensory_projector_and_analysis_by_synthesis() -> None:
    sig = _make_multi_regime_1d_signal()
    field = _make_2d_field()
    pkt = SensoryPacket(
        signals_1d={"imu_z": sig},
        fields_2d={"thermal_mat": field},
        channels={
            "imu_z": SensoryChannelSpec(
                channel_id="imu_z", modality=ModalitySource.IMU, sample_rate_hz=100.0
            ),
            "thermal_mat": SensoryChannelSpec(
                channel_id="thermal_mat", modality=ModalitySource.THERMAL, dimensions=2
            ),
        },
    )

    ws, tm = _make_verified_workspace()
    de_renderer = SensoryToSymbolicDeRenderer()
    res = de_renderer.de_render(pkt, tenant_id="t_sen_syn", scene_id="lab")
    assert tm.commit(
        HCIRTransaction(author="test_sen_syn", tenant_id="t_sen_syn", operations=res.operations)
    ).is_committed

    projector = SymbolicSensoryProjector()
    ver_1d = projector.verify_signal_analysis_by_synthesis(
        sig,
        ws.graph,
        tenant_id="t_sen_syn",
        channel_id="imu_z",
        scene_id="lab",
        sample_rate_hz=100.0,
        threshold=0.25,
    )
    assert ver_1d.passed
    assert ver_1d.residual <= 0.25
    assert ver_1d.prediction_error_op is None

    ver_2d = projector.verify_field_analysis_by_synthesis(
        field,
        ws.graph,
        tenant_id="t_sen_syn",
        channel_id="thermal_mat",
        scene_id="lab",
        baseline=20.0,
        threshold=0.25,
    )
    assert ver_2d.passed
    assert ver_2d.residual <= 0.25
    assert ver_2d.prediction_error_op is None

    # Empty graph fails verification and emits PredictionErrorNode
    empty_ws, _ = _make_verified_workspace()
    bad_ver = projector.verify_signal_analysis_by_synthesis(
        sig,
        empty_ws.graph,
        tenant_id="t_sen_syn",
        channel_id="imu_z",
        scene_id="lab",
        threshold=0.1,
    )
    assert not bad_ver.passed
    assert bad_ver.prediction_error_op is not None
    assert isinstance(bad_ver.prediction_error_op.node_data, dict)
    assert bad_ver.prediction_error_op.node_data.get("node_type") == "prediction_error"


def test_sensory_projector_concept_slots_update_and_remove() -> None:
    ws, tm = _make_verified_workspace()
    scope = Scope(tenant_id="t_sp")
    concept = GroundedConceptNode(
        id="c_vib",
        scope=scope,
        concept_name="C-VIB",
        feature_prototype={
            "sensory_ast": SensoryNode(
                op=SensoryOp.OSCILLATION,
                id="vib_proto",
                channel_id="imu_x",
                modality="imu",
                mean=0.0,
                amplitude=2.5,
                freq_hz=12.0,
            ).to_dict()
        },
    )
    ev = EventNode(
        id="sen_vib_1",
        scope=scope,
        event_kind="sensory_oscillation",
        event_timestamp=0.0,
        event_data={
            "scene_id": "rig",
            "channel_id": "imu_x",
            "modality": "imu",
            "value": 0.0,
            "slots": {"freq_hz": 24.0},
        },
    )
    edge = HCIREdge(
        id="e_inst_vib",
        edge_type=HCIREdgeType.INSTANCE_OF,
        sources=["sen_vib_1"],
        targets=["c_vib"],
    )
    assert tm.commit(
        HCIRTransaction(
            author="test_sp",
            tenant_id="t_sp",
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=concept),
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev),
                TransactionOperation(op=TransactionOp.ADD_EDGE, edge=edge),
            ],
        )
    ).is_committed

    projector = SymbolicSensoryProjector()
    p1 = projector.project_diff(ws.graph, tenant_id="t_sp", scene_id="rig")
    assert len(p1.ops) == 1
    assert p1.ops[0].op == SensoryPatchOpType.UPSERT
    assert p1.ops[0].node is not None
    assert p1.ops[0].node["freq_hz"] == pytest.approx(24.0)

    ev_upd = ev.model_copy(update={"event_data": {**ev.event_data, "value": 1.25}})
    assert tm.commit(
        HCIRTransaction(
            author="test_sp",
            tenant_id="t_sp",
            operations=[TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev_upd)],
        )
    ).is_committed
    p2 = projector.project_diff(ws.graph, tenant_id="t_sp", scene_id="rig")
    assert len(p2.ops) == 1
    assert p2.ops[0].op == SensoryPatchOpType.UPDATE
    assert p2.ops[0].value == pytest.approx(1.25)

    assert tm.commit(
        HCIRTransaction(
            author="test_sp",
            tenant_id="t_sp",
            operations=[TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="sen_vib_1")],
        )
    ).is_committed
    p3 = projector.project_diff(ws.graph, tenant_id="t_sp", scene_id="rig")
    assert len(p3.ops) == 1
    assert p3.ops[0].op == SensoryPatchOpType.REMOVE


def test_structured_sensory_feature_extractor() -> None:
    env = ObservationEnvelope.create(
        observation_id="obs_sen_1",
        source_modality=ModalitySource.TACTILE,
        source_channel_id="palm_0",
        traffic_class=TrafficClass.CLASS_TELEMETRY,
        sequence_number=1,
        raw_payload_ref="sensory://palm_0",
        metadata={
            "sensory_primitives": [
                {
                    "kind": "spike",
                    "channel": "palm_0",
                    "start_s": 0.2,
                    "duration_s": 0.03,
                    "mean": 12.0,
                }
            ],
            "field_primitives": [
                {
                    "kind": "contact_patch",
                    "cx": 4.0,
                    "cy": 5.0,
                    "w": 3.0,
                    "h": 3.0,
                    "peak_value": 45.0,
                }
            ],
            "point_clusters": [{"cx": 1.0, "cy": 2.0, "cz": 0.5, "count": 12}],
            "discrete_events": [
                {"channel_id": "bumper", "state_value": "pressed", "timestamp_s": 0.2}
            ],
        },
    )
    ext = StructuredSensoryFeatureExtractor()
    assert ext.can_extract(env)
    vecs = ext.extract(env)
    assert len(vecs) == 4


@pytest.mark.asyncio
async def test_kernel_sensory_capabilities_and_hub() -> None:
    ws, _ = _make_verified_workspace()
    services = KernelServices.create_default(ws)
    for cap in SENSORY_CAPABILITIES:
        assert await services.capability_resolver.resolve(cap) is not None

    emitted: list[Any] = []
    services.event_bus.subscribe(KernelEventType.SENSORY_PATCH_EMITTED, emitted.append)
    hub = SensorySessionHub(flush_interval_s=0.05)
    hub.attach_kernel_event_bus(services.event_bus)

    emit_exec = await services.capability_resolver.resolve("sensory.emit_patch")
    assert emit_exec is not None
    out = await emit_exec.execute(
        {
            "capability": "sensory.emit_patch",
            "tenant_id": "t_sen_cap",
            "scene_id": "s_sen",
            "ops": [
                {
                    "op": "upsert",
                    "id": "s1",
                    "channel_id": "temp",
                    "modality": "thermal",
                    "node": {"op": "constant", "mean": 22.5},
                    "value": 22.5,
                }
            ],
        }
    )
    assert out["ok"] is True
    assert len(emitted) == 1

    hub.enqueue_patch(
        SensoryPatch(
            tenant_id="t_sen_cap",
            scene_id="s_sen",
            seq=2,
            ops=(
                SensoryPatchOp(
                    op=SensoryPatchOpType.UPDATE,
                    id="s1",
                    channel_id="temp",
                    value=24.0,
                ),
            ),
        )
    )
    flushed = await hub.flush_now("t_sen_cap", "s_sen")
    assert len(flushed) == 1
    assert len(flushed[0].ops) == 1
    assert flushed[0].ops[0].op == SensoryPatchOpType.UPSERT
    assert flushed[0].ops[0].value == pytest.approx(24.0)


def test_studio_sensory_ws_http_derender_and_synthesize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sensory_test_jwt_secret_key_32_bytes!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    hub = get_sensory_hub()
    hub.clear_all()

    test_app = FastAPI()
    test_app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    test_app.include_router(sensory_router)

    token_a = jwt.encode(
        {"tenant_id": "tenant_sen_a", "user_id": "u1", "exp": int(time.time()) + 3600},
        secret,
        algorithm="HS256",
    )
    client = TestClient(test_app)

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/studio/sensory/ws"):
            pass
    assert exc_info.value.code == 1008
    assert (
        client.post("/studio/sensory/patch", json={"scene_id": "demo", "ops": []}).status_code
        == 401
    )

    html_resp = client.get("/studio/sensory", headers={"Authorization": f"Bearer {token_a}"})
    assert html_resp.status_code == 200
    assert "HBLLM Universal Sensory Telemetry" in html_resp.text

    pkt = SensoryPacket(
        signals_1d={"imu_z": _make_multi_regime_1d_signal()},
        fields_2d={"tactile_mat": _make_2d_field()},
        discrete_events=[
            DiscreteSensorReading(
                channel_id="valve",
                state_value="open",
                timestamp_s=0.5,
                modality=ModalitySource.DISCRETE,
            )
        ],
    )
    der_resp = client.post(
        "/studio/sensory/de-render",
        headers={"Authorization": f"Bearer {token_a}"},
        json={"packet": pkt.to_dict(), "scene_id": "demo", "verify": True},
    )
    assert der_resp.status_code == 200
    der_data = der_resp.json()
    assert der_data["ok"] is True
    assert der_data["signal_primitives_count"] >= 5
    assert der_data["field_primitives_count"] >= 2
    assert der_data["discrete_count"] == 1
    assert der_data["verification"]["imu_z"]["passed"] is True
    assert der_data["verification"]["tactile_mat"]["passed"] is True

    syn_resp = client.post(
        "/studio/sensory/synthesize",
        headers={"Authorization": f"Bearer {token_a}"},
        json={"scene_id": "demo", "channel_id": "imu_z", "mode": "signal", "total_duration_s": 3.4},
    )
    assert syn_resp.status_code == 200
    assert len(syn_resp.json()["samples"]) == 340

    with client.websocket_connect(f"/studio/sensory/ws?scene_id=demo&token={token_a}") as ws_conn:
        snap = ws_conn.receive_json()
        assert snap["type"] == "sensory.patch"
        assert snap["tenant_id"] == "tenant_sen_a"
        assert len(snap["ops"]) >= 6

        ws_conn.send_json(
            {
                "channel_id": "valve",
                "event": "override",
                "modality": "discrete",
                "value": "closed",
            }
        )
        ack = ws_conn.receive_json()
        assert ack["type"] == "sensory.ack"
        assert ack["channel_id"] == "valve"
        assert ack["observation_id"].startswith("obs_sen_")

    hub.clear_all()

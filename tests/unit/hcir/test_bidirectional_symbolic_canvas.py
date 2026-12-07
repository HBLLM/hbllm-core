"""Unit and integration tests for Bidirectional Symbolic Object Representation & Real-Time Canvas."""

from __future__ import annotations

import base64
import io
import time
from typing import Any

import hbllm_perception_rs
import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from starlette.websockets import WebSocketDisconnect

from hbllm.hcir.capabilities.canvas_capabilities import CANVAS_CAPABILITIES
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.contracts.scene import (
    OcrTextRegion,
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    ShapeNode,
    ShapeOp,
    ShapeStyle,
)
from hbllm.hcir.grounding.features.feature_extractor import StructuredOCRFeatureExtractor
from hbllm.hcir.grounding.scene import (
    ImageToSymbolicDeRenderer,
    SymbolicSceneProjector,
)
from hbllm.hcir.kernel.event_bus import KernelEventType
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import (
    GroundedConceptNode,
    HCIREdgeType,
    PhysicalEntityNode,
)
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.perception.vision_node import VisionNode
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.canvas import CanvasSessionHub, get_canvas_hub
from hbllm.serving.studio.canvas import router as canvas_router


def _make_synthetic_scene_png() -> bytes:
    """Render a clean 280x180 RGBA PNG with a rect, ellipse, line, and triangle polygon."""
    img = Image.new("RGBA", (280, 180), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    # 1. Blue box (left)
    draw.rectangle([20, 25, 95, 70], fill=(37, 99, 235, 255))
    # 2. Connector line between left box and right box
    draw.rectangle([96, 46, 169, 49], fill=(248, 250, 252, 255))
    # 3. Green box (right)
    draw.rectangle([170, 25, 250, 70], fill=(34, 197, 94, 255))
    # 4. Circle / ellipse (bottom left)
    draw.ellipse([30, 100, 86, 156], fill=(239, 68, 68, 255))
    # 5. Triangle polygon (bottom right)
    draw.polygon([(205, 98), (170, 158), (242, 158)], fill=(245, 158, 11, 255))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_verified_workspace() -> tuple[HCIRWorkspaceState, TransactionManager]:
    ws = HCIRWorkspaceState()
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    return ws, tm


def test_rust_vs_python_primitive_extraction_parity() -> None:
    png_bytes = _make_synthetic_scene_png()
    de_renderer = ImageToSymbolicDeRenderer()

    rust_res = de_renderer.de_render(
        png_bytes, tenant_id="t_parity", scene_id="s1", use_native=True
    )
    py_res = de_renderer.de_render(png_bytes, tenant_id="t_parity", scene_id="s1", use_native=False)

    assert rust_res.primitives_count == py_res.primitives_count
    assert rust_res.primitives_count >= 5

    rust_kinds = sorted(
        str(op.node_data.get("entity_type"))
        for op in rust_res.operations
        if op.op == TransactionOp.UPSERT_NODE
        and isinstance(op.node_data, dict)
        and op.node_data.get("node_type") == "physical_entity"
    )
    py_kinds = sorted(
        str(op.node_data.get("entity_type"))
        for op in py_res.operations
        if op.op == TransactionOp.UPSERT_NODE
        and isinstance(op.node_data, dict)
        and op.node_data.get("node_type") == "physical_entity"
    )
    assert rust_kinds == py_kinds
    assert "visual_rect" in rust_kinds
    assert "visual_ellipse" in rust_kinds
    assert "visual_line" in rust_kinds
    assert "visual_polygon" in rust_kinds


def test_rust_image_residual_exact_and_modified() -> None:
    png_a = _make_synthetic_scene_png()
    assert hbllm_perception_rs.compute_image_residual(png_a, png_a) == pytest.approx(0.0, abs=1e-6)

    img_b = Image.new("RGBA", (280, 180), (255, 255, 255, 255))
    buf_b = io.BytesIO()
    img_b.save(buf_b, format="PNG")
    res = hbllm_perception_rs.compute_image_residual(png_a, buf_b.getvalue())
    assert res > 0.3


def test_derender_with_ocr_containment_and_connector_edges() -> None:
    png_bytes = _make_synthetic_scene_png()
    ocr_regions = [
        OcrTextRegion(text="START", bbox=(35.0, 38.0, 45.0, 18.0), confidence=0.98, lang="en"),
        OcrTextRegion(text="DONE", bbox=(185.0, 38.0, 45.0, 18.0), confidence=0.96, lang="en"),
    ]

    ws, tm = _make_verified_workspace()
    de_renderer = ImageToSymbolicDeRenderer()
    res = de_renderer.de_render(
        png_bytes,
        tenant_id="t_ocr",
        scene_id="flow",
        ocr_regions=ocr_regions,
    )
    commit_res = tm.commit(
        HCIRTransaction(author="test_derender", operations=res.operations, tenant_id="t_ocr")
    )
    assert commit_res.is_committed
    assert len(res.text_entity_ids) == 2

    part_of_edges = [e for e in ws.graph.edges.values() if e.edge_type == HCIREdgeType.PART_OF]
    located_edges = [e for e in ws.graph.edges.values() if e.edge_type == HCIREdgeType.LOCATED_IN]
    connects_edges = [e for e in ws.graph.edges.values() if e.edge_type == HCIREdgeType.CONNECTS]
    assert len(part_of_edges) >= 2
    assert len(located_edges) >= 2
    assert len(connects_edges) >= 1

    # Verify each OCR text entity is bound to a distinct rect entity via PART_OF
    parent_map = {
        e.sources[0]: e.targets[0] for e in part_of_edges if e.sources[0] in res.text_entity_ids
    }
    assert len(parent_map) == 2
    assert len(set(parent_map.values())) == 2


def test_scene_projector_delta_transform_remove_and_concept_slots() -> None:
    ws, tm = _make_verified_workspace()
    scope = Scope(tenant_id="t_proj")

    concept = GroundedConceptNode(
        id="concept_btn",
        scope=scope,
        concept_name="C-BTN",
        feature_prototype={
            "form_ast": ShapeNode(
                op=ShapeOp.GROUP,
                id="btn_proto",
                children=(
                    ShapeNode(
                        op=ShapeOp.RECT,
                        id="bg",
                        x=-50.0,
                        y=-20.0,
                        w=100.0,
                        h=40.0,
                        style=ShapeStyle(fill="{{bg_color}}"),
                    ),
                    ShapeNode(
                        op=ShapeOp.TEXT,
                        id="lbl",
                        content="{{label}}",
                        x=0.0,
                        y=0.0,
                        font_size=14.0,
                        style=ShapeStyle(fill="#ffffff"),
                    ),
                ),
            ).to_dict()
        },
    )
    ent = PhysicalEntityNode(
        id="ent_btn_1",
        scope=scope,
        entity_type="ui_button",
        properties={
            "scene_id": "ui",
            "world_pose": [100.0, 120.0, 0.0, 1.0, 1.0],
            "slots": {"bg_color": "#2563eb", "label": "RUN"},
        },
    )
    from hbllm.hcir.graph import HCIREdge

    edge = HCIREdge(
        id="e_inst_btn",
        edge_type=HCIREdgeType.INSTANCE_OF,
        sources=["ent_btn_1"],
        targets=["concept_btn"],
    )
    assert tm.commit(
        HCIRTransaction(
            author="test_proj",
            tenant_id="t_proj",
            operations=[
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=concept),
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent),
                TransactionOperation(op=TransactionOp.ADD_EDGE, edge=edge),
            ],
        )
    ).is_committed

    projector = SymbolicSceneProjector()
    patch1 = projector.project_diff(ws.graph, tenant_id="t_proj", scene_id="ui")
    assert len(patch1.ops) == 1
    assert patch1.ops[0].op == ScenePatchOpType.UPSERT
    assert patch1.ops[0].node is not None
    assert patch1.ops[0].node["children"][0]["style"]["fill"] == "#2563eb"
    assert patch1.ops[0].node["children"][1]["content"] == "RUN"

    # Pose-only update -> must emit lightweight TRANSFORM rather than UPSERT
    moved = ent.model_copy(
        update={
            "properties": {
                **ent.properties,
                "world_pose": [240.0, 180.0, 0.0, 1.0, 1.0],
            }
        }
    )
    assert tm.commit(
        HCIRTransaction(
            author="test_proj",
            tenant_id="t_proj",
            operations=[TransactionOperation(op=TransactionOp.UPSERT_NODE, node=moved)],
        )
    ).is_committed
    patch2 = projector.project_diff(ws.graph, tenant_id="t_proj", scene_id="ui")
    assert len(patch2.ops) == 1
    assert patch2.ops[0].op == ScenePatchOpType.TRANSFORM
    assert patch2.ops[0].pose == (240.0, 180.0, 0.0, 1.0, 1.0)

    # Remove entity -> must emit REMOVE
    assert tm.commit(
        HCIRTransaction(
            author="test_proj",
            tenant_id="t_proj",
            operations=[TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="ent_btn_1")],
        )
    ).is_committed
    patch3 = projector.project_diff(ws.graph, tenant_id="t_proj", scene_id="ui")
    assert len(patch3.ops) == 1
    assert patch3.ops[0].op == ScenePatchOpType.REMOVE
    assert patch3.ops[0].id == "ent_btn_1"


def test_analysis_by_synthesis_round_trip_and_mismatch() -> None:
    png_bytes = _make_synthetic_scene_png()
    ws, tm = _make_verified_workspace()
    de_renderer = ImageToSymbolicDeRenderer()
    res = de_renderer.de_render(png_bytes, tenant_id="t_syn", scene_id="roundtrip")
    assert tm.commit(
        HCIRTransaction(author="test_syn", tenant_id="t_syn", operations=res.operations)
    ).is_committed

    projector = SymbolicSceneProjector()
    ok_ver = projector.verify_analysis_by_synthesis(
        png_bytes, ws.graph, tenant_id="t_syn", scene_id="roundtrip", threshold=0.08
    )
    assert ok_ver.passed
    assert ok_ver.residual <= 0.08
    assert ok_ver.prediction_error_op is None

    # Compare against an empty graph -> high residual + PredictionErrorNode op
    empty_ws, _ = _make_verified_workspace()
    bad_ver = projector.verify_analysis_by_synthesis(
        png_bytes, empty_ws.graph, tenant_id="t_syn", scene_id="roundtrip", threshold=0.05
    )
    assert not bad_ver.passed
    assert bad_ver.residual > 0.05
    assert bad_ver.prediction_error_op is not None
    assert isinstance(bad_ver.prediction_error_op.node_data, dict)
    assert bad_ver.prediction_error_op.node_data.get("node_type") == "prediction_error"


def test_structured_ocr_vision_node_and_feature_extractor(monkeypatch: pytest.MonkeyPatch) -> None:
    node = VisionNode(node_id="vis_test")

    class _FakeEasyOcr:
        def readtext(self, data: Any, detail: int = 0) -> list[Any]:
            assert detail == 1
            return [
                ([[10, 20], [90, 20], [90, 45], [10, 45]], "START", 0.95),
                ([[120, 20], [190, 20], [190, 45], [120, 45]], "DONE", 0.92),
            ]

    node._ocr_reader = _FakeEasyOcr()
    regions = node._extract_text_ocr_regions("dummy.png")
    assert len(regions) == 2
    assert regions[0]["text"] == "START"
    assert regions[0]["bbox"] == [10.0, 20.0, 80.0, 25.0]
    assert node._extract_text_ocr("dummy.png") == "START\nDONE"

    # Also test StructuredOCRFeatureExtractor
    from hbllm.hcir.grounding.contracts.enums import ModalitySource, TrafficClass

    env = ObservationEnvelope.create(
        observation_id="obs_ocr_1",
        source_modality=ModalitySource.VISION,
        source_channel_id="cam_0",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=1,
        raw_payload_ref="ocr://frame_1",
        metadata={"ocr_regions": regions},
    )
    ext = StructuredOCRFeatureExtractor()
    assert ext.can_extract(env)
    vecs = ext.extract(env)
    assert len(vecs) == 2
    assert vecs[0].spatial_extent == (10.0, 20.0, 80.0, 25.0)
    assert vecs[0].feature_metadata["text"] == "START"


@pytest.mark.asyncio
async def test_kernel_canvas_capabilities_and_event_bus() -> None:
    ws, _ = _make_verified_workspace()
    services = KernelServices.create_default(ws)

    for cap in CANVAS_CAPABILITIES:
        assert await services.capability_resolver.resolve(cap) is not None

    emitted_events: list[Any] = []
    services.event_bus.subscribe(KernelEventType.CANVAS_PATCH_EMITTED, emitted_events.append)

    emit_exec = await services.capability_resolver.resolve("canvas.emit_patch")
    assert emit_exec is not None
    out = await emit_exec.execute(
        {
            "capability": "canvas.emit_patch",
            "tenant_id": "t_cap",
            "scene_id": "s_cap",
            "ops": [
                {
                    "op": "upsert",
                    "id": "e1",
                    "pose": [50, 60, 0, 1, 1],
                    "node": {"op": "rect", "x": -10, "y": -10, "w": 20, "h": 20},
                }
            ],
        }
    )
    assert out["ok"] is True
    assert out["op_count"] == 1
    assert len(emitted_events) == 1
    assert emitted_events[0].data["tenant_id"] == "t_cap"

    # Project graph capability
    ws_ent = PhysicalEntityNode(
        id="e_proj",
        scope=Scope(tenant_id="t_cap"),
        properties={"scene_id": "s_cap", "world_pose": [10.0, 20.0, 0.0, 1.0, 1.0]},
    )
    services.transaction_manager.commit(
        HCIRTransaction(
            author="test_cap",
            tenant_id="t_cap",
            operations=[TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ws_ent)],
        )
    )
    proj_exec = await services.capability_resolver.resolve("canvas.project_graph")
    assert proj_exec is not None
    proj_out = await proj_exec.execute(
        {"capability": "canvas.project_graph", "tenant_id": "t_cap", "scene_id": "s_cap"}
    )
    assert proj_out["ok"] is True
    assert proj_out["op_count"] == 1
    assert len(emitted_events) == 2

    clear_exec = await services.capability_resolver.resolve("canvas.clear")
    assert clear_exec is not None
    clr_out = await clear_exec.execute(
        {"capability": "canvas.clear", "tenant_id": "t_cap", "scene_id": "s_cap"}
    )
    assert clr_out["ok"] is True
    assert clr_out["patch"]["ops"][0]["op"] == "clear"


@pytest.mark.asyncio
async def test_canvas_hub_coalescing_and_tenant_isolation() -> None:
    hub = CanvasSessionHub(flush_interval_s=0.05)

    p1 = ScenePatch(
        tenant_id="t_a",
        scene_id="s1",
        seq=1,
        ops=(
            ScenePatchOp(
                op=ScenePatchOpType.UPSERT,
                id="box1",
                pose=(10.0, 10.0, 0.0, 1.0, 1.0),
                node=ShapeNode(op=ShapeOp.RECT, x=-5.0, y=-5.0, w=10.0, h=10.0).to_dict(),
            ),
        ),
    )
    p2 = ScenePatch(
        tenant_id="t_a",
        scene_id="s1",
        seq=2,
        ops=(
            ScenePatchOp(
                op=ScenePatchOpType.TRANSFORM, id="box1", pose=(99.0, 88.0, 0.0, 1.0, 1.0)
            ),
        ),
    )
    p_other = ScenePatch(
        tenant_id="t_b",
        scene_id="s1",
        seq=1,
        ops=(ScenePatchOp(op=ScenePatchOpType.REMOVE, id="ghost"),),
    )
    hub.enqueue_patch(p1)
    hub.enqueue_patch(p2)
    hub.enqueue_patch(p_other)

    flushed_a = await hub.flush_now("t_a", "s1")
    assert len(flushed_a) == 1
    # TRANSFORM merged directly into pending UPSERT!
    assert len(flushed_a[0].ops) == 1
    assert flushed_a[0].ops[0].op == ScenePatchOpType.UPSERT
    assert flushed_a[0].ops[0].pose == (99.0, 88.0, 0.0, 1.0, 1.0)

    # Tenant B remains isolated
    flushed_b = await hub.flush_now("t_b", "s1")
    assert len(flushed_b) == 1
    assert flushed_b[0].tenant_id == "t_b"


def test_studio_canvas_ws_http_and_derender_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "canvas_test_jwt_secret_key_32_bytes!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    hub = get_canvas_hub()
    hub.clear_all()

    test_app = FastAPI()
    test_app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    test_app.include_router(canvas_router)

    token_a = jwt.encode(
        {"tenant_id": "tenant_canvas_a", "user_id": "u1", "exp": int(time.time()) + 3600},
        secret,
        algorithm="HS256",
    )
    client = TestClient(test_app)

    # 1. Fail-closed unauthenticated WS and POST
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/studio/canvas/ws"):
            pass
    assert exc_info.value.code == 1008

    assert (
        client.post("/studio/canvas/patch", json={"scene_id": "demo", "ops": []}).status_code == 401
    )

    # 2. Authenticated HTML page & de-render + live WS bidirectional round-trip
    html_resp = client.get("/studio/canvas", headers={"Authorization": f"Bearer {token_a}"})
    assert html_resp.status_code == 200
    assert "HBLLM Real-Time Symbolic Canvas" in html_resp.text

    png_b64 = base64.b64encode(_make_synthetic_scene_png()).decode("ascii")
    der_resp = client.post(
        "/studio/canvas/de-render",
        headers={"Authorization": f"Bearer {token_a}"},
        json={
            "image_b64": png_b64,
            "scene_id": "demo",
            "ocr_regions": [
                {"text": "START", "bbox": [35, 38, 45, 18], "confidence": 0.99, "lang": "en"}
            ],
            "verify": True,
        },
    )
    assert der_resp.status_code == 200
    der_data = der_resp.json()
    assert der_data["ok"] is True
    assert der_data["primitives_count"] >= 5
    assert der_data["ocr_count"] == 1
    assert der_data["verification"]["passed"] is True

    # Connect WS -> immediately receives materialized snapshot, then sends canvas.input -> receives ack
    with client.websocket_connect(f"/studio/canvas/ws?scene_id=demo&token={token_a}") as ws_conn:
        snap = ws_conn.receive_json()
        assert snap["type"] == "canvas.patch"
        assert snap["tenant_id"] == "tenant_canvas_a"
        assert len(snap["ops"]) >= 4

        ws_conn.send_json(
            {
                "event": "pointer_down",
                "world_pos": [55.0, 48.0],
                "hit_entity_id": der_data["entity_ids"][0],
            }
        )
        ack = ws_conn.receive_json()
        assert ack["type"] == "canvas.ack"
        assert ack["event"] == "pointer_down"
        assert ack["observation_id"].startswith("obs_canvas_")

    hub.clear_all()

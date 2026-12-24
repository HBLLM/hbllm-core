"""End-to-end integration: 4 Modalities (Image, Video/Motion, Audio, Sensory) + Words + Book Knowledge."""

from __future__ import annotations

import io
import math
import struct
import wave

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from hbllm.hcir.capabilities.multimodal_capabilities import MULTIMODAL_CAPABILITIES
from hbllm.hcir.grounding.audio import AudioToSymbolicDeRenderer
from hbllm.hcir.grounding.contracts.audio_scene import SpeechSpan
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.motion_scene import (
    MotionClipPacket,
    MotionTrackInput,
    TrajectoryKeyframe,
)
from hbllm.hcir.grounding.contracts.scene import OcrTextRegion
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryChannelSpec,
    SensoryPacket,
)
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.motion import SymbolicMotionProjector, VideoMotionToSymbolicDeRenderer
from hbllm.hcir.grounding.scene import ImageToSymbolicDeRenderer
from hbllm.hcir.grounding.sensory import CrossModalBindingEngine, SensoryToSymbolicDeRenderer
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.language.acquisition.grounded_lexicon import GroundedLexicon
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    BeliefNode,
    ConceptNode,
    EventNode,
    HCIREdgeType,
    NodeLifecycle,
    PredictionErrorNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.state import _state
from hbllm.serving.studio import router as studio_router
from hbllm.serving.studio.motion import get_motion_hub


def _make_tone_wav_bytes(
    freq_hz: float = 660.0, duration_s: float = 0.45, sr: int = 16000
) -> bytes:
    n_samples = int(sr * duration_s)
    pcm = bytearray()
    for i in range(n_samples):
        val = int(12000 * math.sin(2.0 * math.pi * freq_hz * (i / sr)))
        pcm.extend(struct.pack("<h", val))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(pcm))
    return buf.getvalue()


def _make_panel_png() -> bytes:
    img = Image.new("RGBA", (220, 140), (15, 23, 42, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 170, 110], fill=(37, 99, 235, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_quad_modal_percepts_map_to_words_and_book_knowledge_with_empirical_verification() -> None:
    """Ingest book prose -> ground Image, Motion, Audio, Sensory -> cross-correlate -> recall & verify claims."""
    ws = HCIRWorkspaceState()
    tenant = "tenant_k2"
    scene = "lab_demo"

    # 1. Read book knowledge into HCIR (explicitly granted public shared curriculum, MM-012)
    book_text = (
        "A beacon is a device. "
        "A beacon is above 80 degrees. "
        "A beacon causes alert. "
        "A pump is above 150 kpa."
    )
    ingestor = ReadingCurriculumIngestor()
    stats = ingestor.ingest_book(book_text, ws, source_name="engineering_manual.txt")
    assert stats.nodes_committed >= 2
    grant_ops = []
    for n in list(ws.graph.all_nodes()):
        if n.scope.tenant_id == "default" and (
            getattr(n, "domain", None) == "t4_reading_curriculum"
            or "t4_reading_curriculum" in (getattr(n, "tags", None) or [])
        ):
            nd = n.model_dump()
            props = dict(nd.get("properties") or {})
            props["visibility"] = "public"
            nd["properties"] = props
            grant_ops.append(
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=nd)
            )
    if grant_ops:
        assert ws.commit_operations(
            grant_ops, author="test_k2_grant", tenant_id="default"
        ).is_committed

    # 2. Ground Image + OCR ("BEACON" label inside shape)
    vis_res = ImageToSymbolicDeRenderer().de_render(
        _make_panel_png(),
        tenant_id=tenant,
        scene_id=scene,
        ocr_regions=[OcrTextRegion(text="BEACON", bbox=(50.0, 50.0, 90.0, 22.0), confidence=0.98)],
    )
    assert ws.commit_operations(
        vis_res.operations, author="test_k2_vis", tenant_id=tenant
    ).is_committed

    # 3. Ground Video / Motion trajectory anchored at t=100.0
    mot_res = VideoMotionToSymbolicDeRenderer().de_render(
        MotionClipPacket(
            tracks=(
                MotionTrackInput(
                    track_id="trk_b",
                    entity_id=vis_res.entity_ids[0],
                    keyframes=tuple(
                        TrajectoryKeyframe(t_s=100.0 + i * 0.1, x=80.0 + 15.0 * i, y=70.0)
                        for i in range(6)
                    ),
                ),
            ),
            scene_id=scene,
            timestamp_s=100.0,
        ),
        tenant_id=tenant,
        scene_id=scene,
    )
    assert ws.commit_operations(
        mot_res.operations, author="test_k2_mot", tenant_id=tenant
    ).is_committed

    # 4. Ground Audio + Speech ("beacon active")
    wav_bytes = _make_tone_wav_bytes(freq_hz=660.0, duration_s=0.45)
    aud_res = AudioToSymbolicDeRenderer().de_render(
        wav_bytes,
        tenant_id=tenant,
        scene_id=scene,
        speech_spans=[SpeechSpan(text="beacon active", start_s=0.05, end_s=0.35, confidence=0.96)],
    )
    assert ws.commit_operations(
        aud_res.operations, author="test_k2_aud", tenant_id=tenant
    ).is_committed

    # 5. Ground Sensory readings: beacon=95.0 (supports > 80) and pump=90.0 (contradicts > 150)
    sen_res = SensoryToSymbolicDeRenderer().de_render(
        SensoryPacket(
            signals_1d={"beacon": [95.0] * 30, "pump": [90.0] * 30},
            discrete_events=[
                DiscreteSensorReading(
                    channel_id="beacon",
                    state_value="active",
                    timestamp_s=100.1,
                    modality=ModalitySource.THERMAL,
                )
            ],
            channels={
                "beacon": SensoryChannelSpec(
                    channel_id="beacon",
                    modality=ModalitySource.THERMAL,
                    unit="C",
                    sample_rate_hz=10.0,
                ),
                "pump": SensoryChannelSpec(
                    channel_id="pump",
                    modality=ModalitySource.TACTILE,
                    unit="kPa",
                    sample_rate_hz=10.0,
                ),
            },
            timestamp_s=100.1,
        ),
        tenant_id=tenant,
        scene_id=scene,
    )
    assert ws.commit_operations(
        sen_res.operations, author="test_k2_sen", tenant_id=tenant
    ).is_committed

    # Align visual observation temporal span close to audio/motion/sensory clip timestamp
    vis_obs = ws.graph.get_node(vis_res.observation_node_id)
    assert vis_obs is not None

    # 6. Cross-correlate all 4 modalities
    xmod = CrossModalBindingEngine(max_temporal_gap_s=2.0)
    corrs = xmod.commit_correlations(ws, tenant_id=tenant, scene_id=scene)
    assert any(c.source_modality == "motion" or c.target_modality == "motion" for c in corrs)
    assert any(
        {c.source_modality.split(":")[0], c.target_modality.split(":")[0]} == {"audio", "sensory"}
        for c in corrs
    )

    # 7. Bind 4 modalities to Words (GroundedLexicon) & Book ConceptNodes
    lexicon = GroundedLexicon(ws.graph)
    bridge = MultimodalKnowledgeBridge()
    kb_res = bridge.commit_scene_to_book_knowledge(
        ws,
        tenant_id=tenant,
        scene_id=scene,
        lexicon=lexicon,
        ostensive_labels={mot_res.event_ids[0]: ["beacon"]},
    )
    assert any("t4_concept_beacon" in cid for cid in kb_res.linked_concept_ids)
    assert any("t4_concept_pump" in cid for cid in kb_res.linked_concept_ids)
    assert "beacon" in kb_res.bound_words
    assert lexicon.all_committed_senses()

    # Recall word -> unified book + all 4 modalities
    profile = bridge.recall_concept_modalities(ws.graph, "beacon", tenant_id=tenant)
    assert profile is not None
    assert profile.label == "beacon"
    assert profile.book_belief_ids
    assert profile.visual_node_ids
    assert profile.motion_node_ids
    assert profile.audio_node_ids
    assert profile.sensory_node_ids

    # Reverse recall from a single audio event -> word + book concept + peer modalities
    audio_summary = bridge.recall_knowledge_for_percept(
        ws.graph, aud_res.event_ids[0], tenant_id=tenant
    )
    assert audio_summary is not None
    assert "beacon" in audio_summary.words
    assert any("t4_concept_beacon" in cid for cid in audio_summary.concept_ids)
    assert audio_summary.belief_ids

    # Tenant isolation on recall
    assert (
        bridge.recall_concept_modalities(
            ws.graph, "beacon", tenant_id="other_tenant"
        ).audio_node_ids
        == ()
    )  # type: ignore[union-attr]

    # 8. Verify book claims against live perception: beacon (95 >= 80 -> SUPPORTS), pump (90 < 150 -> CONTRADICTS + PredictionErrorNode)
    checks = bridge.commit_book_verification(ws, tenant_id=tenant, scene_id=scene)
    verdicts_by_stmt = {c.statement: c.verdict for c in checks}
    assert any("beacon" in s and v == "supports" for s, v in verdicts_by_stmt.items())
    assert any("pump" in s and v == "contradicts" for s, v in verdicts_by_stmt.items())

    pred_errors = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, PredictionErrorNode) and n.scope.tenant_id == tenant
    ]
    assert pred_errors
    assert any(e.edge_type == HCIREdgeType.CONTRADICTS for e in ws.graph.all_edges())


def test_acoustic_concept_discrete_state_kinematic_beliefs_and_motion_hub() -> None:
    """Verify AcousticConceptNode label binding, discrete/kinematic book checks, and MotionHub."""
    ws = HCIRWorkspaceState()
    tenant = "tenant_k2_ext"
    scene = "ext_scene"
    scope = Scope(tenant_id=tenant)
    prov = Provenance(created_by="test", source_node="test")

    # Book concepts + structured kinematic & discrete beliefs
    c_chime = ConceptNode(
        id="t4_concept_chime",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        label="chime",
        definition="Acoustic chime alert.",
    )
    c_sat = ConceptNode(
        id="t4_concept_satellite",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        label="satellite",
        definition="Orbital body.",
    )
    b_sat_orbit = BeliefNode(
        id="t4_belief_satellite_orbit",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        claim="satellite orbits planet",
        statement="A satellite orbits around its primary body.",
    )
    c_valve = ConceptNode(
        id="t4_concept_valve",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        label="valve",
        definition="Fluid valve.",
    )
    b_valve_closed = BeliefNode(
        id="t4_belief_valve_closed",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        claim="valve state is closed",
        statement="valve state is closed",
    )

    # AcousticConceptNodes: one labeled 'chime', one unlabeled emergent (must remain unbound)
    ac_labeled = AcousticConceptNode(
        id="ac_chime_0",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        label="emergent_0",
        semantic_label="chime",
        properties={"scene_id": scene},
    )
    ac_unlabeled = AcousticConceptNode(
        id="ac_unknown_0",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        label="emergent_1",
        semantic_label=None,
        properties={"scene_id": scene},
    )
    assert ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=n)
            for n in (
                c_chime,
                c_sat,
                b_sat_orbit,
                c_valve,
                b_valve_closed,
                ac_labeled,
                ac_unlabeled,
            )
        ],
        author="test_ext",
        tenant_id=tenant,
    ).is_committed

    # Commit circular orbit trajectory for satellite
    t20 = [i * 0.1 for i in range(21)]
    mot_res = VideoMotionToSymbolicDeRenderer().de_render(
        MotionClipPacket(
            tracks=(
                MotionTrackInput(
                    track_id="trk_sat",
                    entity_id="ent_sat",
                    keyframes=tuple(
                        TrajectoryKeyframe(
                            t_s=ts,
                            x=100.0 + 40.0 * math.cos(2.0 * math.pi * 0.5 * ts),
                            y=100.0 + 40.0 * math.sin(2.0 * math.pi * 0.5 * ts),
                        )
                        for ts in t20
                    ),
                ),
            ),
            scene_id=scene,
            timestamp_s=10.0,
        ),
        tenant_id=tenant,
        scene_id=scene,
    )
    assert ws.commit_operations(
        mot_res.operations, author="test_ext_mot", tenant_id=tenant
    ).is_committed

    # Commit discrete sensory state valve="open" (contradicts "valve state is closed")
    sen_res = SensoryToSymbolicDeRenderer().de_render(
        SensoryPacket(
            discrete_events=[
                DiscreteSensorReading(
                    channel_id="valve",
                    state_value="open",
                    timestamp_s=10.0,
                    modality=ModalitySource.TACTILE,
                )
            ],
            channels={
                "valve": SensoryChannelSpec(
                    channel_id="valve", modality=ModalitySource.TACTILE, unit="state"
                )
            },
            timestamp_s=10.0,
        ),
        tenant_id=tenant,
        scene_id=scene,
    )
    assert ws.commit_operations(
        sen_res.operations, author="test_ext_sen", tenant_id=tenant
    ).is_committed

    sat_ev_id = next(
        n.id
        for n in ws.graph.all_nodes()
        if isinstance(n, EventNode)
        and n.scope.tenant_id == tenant
        and n.event_kind.startswith("motion_")
    )
    bridge = MultimodalKnowledgeBridge()
    kb_res = bridge.commit_scene_to_book_knowledge(
        ws,
        tenant_id=tenant,
        scene_id=scene,
        ostensive_labels={sat_ev_id: ["satellite"]},
    )
    assert "ac_chime_0" in kb_res.linked_percept_ids
    assert "ac_unknown_0" not in kb_res.linked_percept_ids

    chime_prof = bridge.recall_concept_modalities(ws.graph, "chime", tenant_id=tenant)
    assert chime_prof is not None and "ac_chime_0" in chime_prof.audio_node_ids

    checks = bridge.commit_book_verification(ws, tenant_id=tenant, scene_id=scene)
    by_id = {c.belief_id: c.verdict for c in checks}
    assert by_id["t4_belief_satellite_orbit"] == "supports"
    assert by_id["t4_belief_valve_closed"] == "contradicts"
    assert any(
        isinstance(n, PredictionErrorNode) and n.prediction_id == "t4_belief_valve_closed"
        for n in ws.graph.all_nodes()
    )

    # Project live scene into MotionSessionHub
    hub = get_motion_hub()
    hub.clear_all()
    patch = SymbolicMotionProjector().project_diff(ws.graph, tenant_id=tenant, scene_id=scene)
    hub.enqueue_patch(patch)
    snap = hub.snapshot_patch(tenant, scene)
    assert snap is not None and len(snap.ops) >= 1
    hub.clear_all()


def test_multimodal_capabilities_and_studio_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multimodal.* kernel capabilities and /studio/multimodal/* HTTP endpoints."""
    import asyncio
    import time

    ws = HCIRWorkspaceState()
    tenant = "t_mm_ep"
    scene = "sc_mm"
    scope = Scope(tenant_id=tenant)
    prov = Provenance(created_by="test", source_node="test")

    c_pump = ConceptNode(
        id="t4_concept_pump_ep",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        label="pump",
        definition="Fluid actuator.",
    )
    b_pump = BeliefNode(
        id="t4_belief_pump_low",
        scope=scope,
        provenance=prov,
        lifecycle=NodeLifecycle.VALIDATED,
        claim="pump is above 100",
        statement="A pump is above 100 kpa.",
    )
    ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=c_pump),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=b_pump),
        ],
        author="test_mm",
        tenant_id=tenant,
    )
    sen_res = SensoryToSymbolicDeRenderer().de_render(
        SensoryPacket(
            signals_1d={"pump": [60.0] * 12},
            channels={
                "pump": SensoryChannelSpec(
                    channel_id="pump",
                    modality=ModalitySource.TACTILE,
                    unit="kPa",
                    sample_rate_hz=10.0,
                )
            },
            timestamp_s=10.0,
        ),
        tenant_id=tenant,
        scene_id=scene,
    )
    aud_res = AudioToSymbolicDeRenderer().de_render(
        _make_tone_wav_bytes(freq_hz=500.0, duration_s=0.3),
        tenant_id=tenant,
        scene_id=scene,
        speech_spans=[SpeechSpan(text="pump alert", start_s=0.02, end_s=0.25, confidence=0.95)],
    )
    ws.commit_operations(
        sen_res.operations + aud_res.operations, author="test_mm", tenant_id=tenant
    )

    # 1. Verify KernelServices registration of multimodal.* capabilities
    services = KernelServices.create_default(workspace=ws)

    async def _check_caps() -> None:
        for cap in MULTIMODAL_CAPABILITIES:
            impl = await services.capability_resolver.resolve(cap)
            assert impl is not None

    asyncio.run(_check_caps())

    # 2. Verify Studio /studio/multimodal/* endpoints with JWT + tenant isolation
    secret = "mm_studio_secret_32_bytes_minimum!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")

    class _DummyBrain:
        def __init__(self, svc: KernelServices) -> None:
            self.hcir_services = svc
            self.tenant_id = tenant

    prev_brain = _state.get("brain")
    prev_studio_ws = _state.get("studio_workspace")
    _state["brain"] = _DummyBrain(services)

    app = FastAPI()
    app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    app.include_router(studio_router)
    client = TestClient(app)
    tok = jwt.encode(
        {"tenant_id": tenant, "exp": int(time.time()) + 3600}, secret, algorithm="HS256"
    )
    other_tok = jwt.encode(
        {"tenant_id": "other_mm_tenant", "exp": int(time.time()) + 3600}, secret, algorithm="HS256"
    )
    hdrs = {"Authorization": f"Bearer {tok}"}

    try:
        assert (
            client.post("/studio/multimodal/correlate", json={"scene_id": scene}).status_code == 401
        )
        r_corr = client.post(
            "/studio/multimodal/correlate",
            headers=hdrs,
            json={"scene_id": scene, "max_temporal_gap_s": 12.0},
        )
        assert r_corr.status_code == 200 and r_corr.json()["correlations_count"] >= 1

        r_bind = client.post(
            "/studio/multimodal/bind-knowledge", headers=hdrs, json={"scene_id": scene}
        )
        assert (
            r_bind.status_code == 200
            and "t4_concept_pump_ep" in r_bind.json()["linked_concept_ids"]
        )

        r_ver = client.post(
            "/studio/multimodal/verify-beliefs", headers=hdrs, json={"scene_id": scene}
        )
        assert r_ver.status_code == 200
        assert any(c["verdict"] == "contradicts" for c in r_ver.json()["checks"])

        r_rec = client.get("/studio/multimodal/recall/concept/pump", headers=hdrs)
        assert r_rec.status_code == 200 and r_rec.json()["profile"]["audio_node_ids"]

        r_p = client.get(f"/studio/multimodal/recall/percept/{aud_res.event_ids[0]}", headers=hdrs)
        assert r_p.status_code == 200 and "pump" in r_p.json()["summary"]["concept_labels"]

        # Cross-tenant recall returns 404
        assert (
            client.get(
                f"/studio/multimodal/recall/percept/{aud_res.event_ids[0]}",
                headers={"Authorization": f"Bearer {other_tok}"},
            ).status_code
            == 404
        )
    finally:
        if prev_brain is None:
            _state.pop("brain", None)
        else:
            _state["brain"] = prev_brain
        if prev_studio_ws is None:
            _state.pop("studio_workspace", None)
        else:
            _state["studio_workspace"] = prev_studio_ws

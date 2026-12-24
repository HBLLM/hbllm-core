"""Integrated runtime acceptance suite closing CU-R02..R12 and MM-006..047 residuals.

Exercises real FastAPI routes, real WebSocket endpoints, real CognitiveSystemRegistry,
real HCIRWorkspaceState multi-batch consolidation, real CapabilityResolver,
real ServingTaskScheduler persistence + DST, real CalibrationFitArtifact,
real IndependentExecutionVerifier, real KernelEventBus grants, and all 16 MM
RE_AUDIT invariants.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import math
import struct
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jwt as pyjwt
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hbllm.hcir.capabilities.world_capabilities import execute_world_capability
from hbllm.hcir.grounding.actions.renderers import (
    DialogueRenderer,
    GuiRenderer,
    KinematicRenderer,
)
from hbllm.hcir.grounding.active_multimodal_learner import ActiveMultimodalLearner
from hbllm.hcir.grounding.audio.native_speech import (
    FULL_LANGUAGE_SYNTHESIS,
    SYNTHESIS_CAPABILITY_SCOPE,
)
from hbllm.hcir.grounding.audio.projector import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    SymbolicAudioProjector,
    _compute_audio_residual_python,
    _resolve_base_sound,
)
from hbllm.hcir.grounding.contracts.actions import SymbolicActionIntent
from hbllm.hcir.grounding.contracts.enums import ModalitySource, TrafficClass
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.contracts.references import GroundedRef
from hbllm.hcir.grounding.live_multimodal_stream import LiveMultimodalStreamSession
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.grounding.scene.projector import (
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    SceneViewport,
    SymbolicSceneProjector,
)
from hbllm.hcir.grounding.sensory.de_renderer import SensoryToSymbolicDeRenderer
from hbllm.hcir.kernel.capability_resolver import (
    CapabilityExecutionContext,
    CapabilityImplementation,
    CapabilityResolver,
)
from hbllm.hcir.kernel.cognitive_abi import CapabilityCall, CapabilityStatus
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.language.reading_curriculum import commit_propositions
from hbllm.hcir.nodes import (
    ConceptNode,
    EventNode,
    HypothesisNode,
    NodeLifecycle,
    WorldVariableNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.messages import Message, MessageType
from hbllm.perception.perception_fuser import PerceptionFuser
from hbllm.perception.providers.moonshine_speech_provider import MoonshineSpeechProvider
from hbllm.perception.voice_stream_bridge import VoiceStreamBridge
from hbllm.runtime.dialogue_service import DialogueService
from hbllm.serving.auth import JWTAuthMiddleware, PrincipalContext, TrustTier
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.cognitive_scheduler import ServingTaskScheduler, TaskState
from hbllm.serving.large_io_service import LargeIOService
from hbllm.serving.routers import audio_router
from hbllm.serving.state import _state
from hbllm.serving.studio import multimodal as studio_mm
from hbllm.serving.studio.helpers import (
    detach_studio_hubs_for_tenant,
    ensure_studio_hubs_attached,
    read_studio_snapshot_on_tenant,
    run_studio_on_tenant,
)

_JWT_SECRET = "cu_integrated_acceptance_secret_key_32b"


def _make_jwt(tenant_id: str, principal_id: str | None = "alice", exp_delta: int = 300) -> str:
    payload: dict[str, Any] = {
        "tenant_id": tenant_id,
        "exp": int(time.time()) + exp_delta,
    }
    if principal_id is not None:
        payload["sub"] = principal_id
        payload["user_id"] = principal_id
        payload["principal_id"] = principal_id
    return pyjwt.encode(payload, _JWT_SECRET, algorithm="HS256")


def _make_wav(freq_hz: float = 440.0, duration_s: float = 0.25, sr: int = 16000) -> bytes:
    n = int(sr * duration_s)
    pcm = [int(14000 * math.sin(2.0 * math.pi * freq_hz * i / sr)) for i in range(n)]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *pcm))
    return buf.getvalue()


@pytest.mark.asyncio
async def test_cu_r02_owner_thread_snapshot_and_bus_detach() -> None:
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    prev_reg = _state.get("cognitive_registry")
    prev_ov = _state.get("cognitive_system")
    _state["cognitive_registry"] = reg
    _state.pop("cognitive_system", None)
    try:
        threads: list[int] = []
        await run_studio_on_tenant("t_r02_int", lambda _sys: threads.append(threading.get_ident()))
        snap = await read_studio_snapshot_on_tenant(
            "t_r02_int",
            None,
            lambda _sys, frozen, _p: (threading.get_ident(), len(frozen.all_node_ids())),
        )
        assert snap[0] == threads[0]
        assert snap[0] != threading.get_ident()

        bus_a = KernelEventBus()
        assert ensure_studio_hubs_attached(bus_a, tenant_id="t_r02_int") is True
        detach_studio_hubs_for_tenant("t_r02_int")
    finally:
        reg.close_all()
        if prev_reg is None:
            _state.pop("cognitive_registry", None)
        else:
            _state["cognitive_registry"] = prev_reg
        if prev_ov is not None:
            _state["cognitive_system"] = prev_ov


def test_cu_r03_multimodal_dialogue_acl_and_canonical_convergence() -> None:
    ws = HCIRWorkspaceState(tenant_id="t_r03")
    priv_var = WorldVariableNode(
        id="var_secret_temp",
        variable_name="secret_boiler_temp",
        value=999.0,
        unit="C",
        scope=Scope(tenant_id="t_r03"),
        properties={"owner_principal_id": "alice", "scene_id": "default"},
    )
    pub_var = WorldVariableNode(
        id="var_public_temp",
        variable_name="public_room_temp",
        value=22.0,
        unit="C",
        scope=Scope(tenant_id="t_r03"),
        properties={"scene_id": "default"},
    )
    ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=priv_var),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=pub_var),
        ],
        author="test_r03",
        tenant_id="t_r03",
    )
    rt = MultimodalDialogueRuntime(workspace=ws)

    # Bob and anonymous MUST NOT see Alice's private sensor node.
    t_bob = rt.process_text(
        "What is secret_boiler_temp?",
        tenant_id="t_r03",
        read_only=True,
        principal_id="bob",
    )
    assert "999" not in t_bob.answer
    assert "var_secret_temp" not in t_bob.cited_node_ids

    t_alice = rt.process_text(
        "What is secret_boiler_temp?",
        tenant_id="t_r03",
        read_only=True,
        principal_id="alice",
    )
    assert "999" in t_alice.answer
    assert "var_secret_temp" in t_alice.cited_node_ids

    # Converged endpoint uses canonical system.process_dialogue when grounding has no hit.
    class _FakeCanonicalSys:
        tenant_id = "t_r03"
        workspace = ws

        def process_dialogue(self, text: str, **_kw: Any) -> Any:
            return SimpleNamespace(
                is_success=True,
                response_text=f"CANONICAL:{text}",
                turn_status="read_only_evaluated",
                confidence_kind="canonical_hcir",
            )

    prev_ov = _state.get("cognitive_system")
    _state["cognitive_system"] = _FakeCanonicalSys()
    try:
        app = FastAPI()
        app.add_middleware(JWTAuthMiddleware, secret_key=_JWT_SECRET)
        app.include_router(studio_mm.router)
        client = TestClient(app)
        hdrs = {"Authorization": f"Bearer {_make_jwt('t_r03', 'bob')}"}
        resp = client.post(
            "/studio/multimodal/dialogue",
            json={"text": "Compute 2 + 2", "scene_id": "default"},
            headers=hdrs,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["turn"]["canonical_engine"] is True
        assert "CANONICAL:Compute 2 + 2" in data["turn"]["answer"]
    finally:
        if prev_ov is None:
            _state.pop("cognitive_system", None)
        else:
            _state["cognitive_system"] = prev_ov


@pytest.mark.asyncio
async def test_cu_r04_large_io_consumes_history_and_idempotency_409() -> None:
    svc = LargeIOService()
    res = await svc.process_large_turn(
        tenant_id="t_r04",
        text="Summarize the turbine reading requested above.",
        session_id="s_r04",
        principal_id="alice",
        read_only=True,
        attributed_history=[
            {"role": "user", "content": "turbine_alpha measured 420 kelvin in bay 7"},
        ],
    )
    assert res["attributed_history_count"] == 1
    assert res["attributed_history_trust"] == "user_supplied_untrusted"
    assert res["ingest"]["principal_id"] == "alice"
    assert "status" in res

    # Real idempotency check helper in api.py
    from fastapi import HTTPException

    from hbllm.serving import api as serving_api

    serving_api._IDEMPOTENCY_CACHE.clear()
    payload = {"id": "c1", "answer": "ok"}
    serving_api._check_or_record_idempotency(
        tenant_id="t_r04",
        principal_id="alice",
        session_id="s1",
        idempotency_key="k1",
        request_digest="dig_a",
        response_payload=payload,
    )
    replay = serving_api._check_or_record_idempotency(
        tenant_id="t_r04",
        principal_id="alice",
        session_id="s1",
        idempotency_key="k1",
        request_digest="dig_a",
    )
    assert replay == payload
    with pytest.raises(HTTPException) as exc:
        serving_api._check_or_record_idempotency(
            tenant_id="t_r04",
            principal_id="alice",
            session_id="s1",
            idempotency_key="k1",
            request_digest="dig_CONFLICT",
        )
    assert exc.value.status_code == 409


def test_cu_r05_observation_content_hash_and_unified_admission() -> None:
    raw_bytes = b"sensor:temp=41.5C"
    obs = ObservationEnvelope.create(
        observation_id="obs_r05_1",
        source_modality=ModalitySource.VISION,
        source_channel_id="cam_1",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=1,
        payload_ref="mem://blob1",
        payload_bytes=raw_bytes,
        metadata={"tenant_id": "t_r05", "owner_principal_id": "alice", "value": 41.5, "unit": "C"},
    )
    assert obs.payload_hash == hashlib.sha256(raw_bytes).hexdigest()
    assert obs.metadata["payload_hash_kind"] == "content_bytes"

    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    sys_r05 = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="t_r05",
            tenant_id="t_r05",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            enable_autonomous_curiosity=False,
        )
    )
    ds = DialogueService(
        workspace=sys_r05.workspace,
        services=sys_r05.services,
        tiered_workspace=sys_r05.tiered_workspace,
        config=sys_r05.config,
    )

    # Missing principal MUST be denied when owner_principal_id is set (text & non-text!)
    denied_no_pid = ds.process_dialogue(obs, read_only=True, principal=None)
    assert denied_no_pid.turn_status == "denied"

    obs_text = ObservationEnvelope.create(
        observation_id="obs_r05_txt",
        source_modality=ModalitySource.VISION,
        source_channel_id="ocr_1",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=2,
        payload_ref="mem://blob2",
        metadata={"tenant_id": "t_r05", "owner_principal_id": "alice", "text": "secret note"},
    )
    denied_text = ds.process_dialogue(obs_text, read_only=True, principal=None)
    assert denied_text.turn_status == "denied"

    # String numeric value MUST be rejected as invalid
    obs_bad_val = ObservationEnvelope.create(
        observation_id="obs_r05_bad",
        source_modality=ModalitySource.VISION,
        source_channel_id="cam_1",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=3,
        payload_ref="mem://blob3",
        metadata={"tenant_id": "t_r05", "value": "not-a-number"},
    )
    inv_res = ds.process_dialogue(obs_bad_val, read_only=True, principal=None)
    assert inv_res.turn_status == "invalid"

    # Authorized evaluation returns evidence_ids and mutations_applied=0
    alice = PrincipalContext(principal_id="alice", trust_tier=TrustTier.MEMBER)
    ok_obs = ObservationEnvelope.create(
        observation_id="obs_r05_ok",
        source_modality=ModalitySource.VISION,
        source_channel_id="cam_1",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=4,
        payload_ref="mem://blob4",
        metadata={
            "tenant_id": "t_r05",
            "owner_principal_id": "alice",
            "value": 41.5,
            "unit": "C",
            "query": "check cam_1",
        },
    )
    ev_res = ds.process_dialogue(ok_obs, read_only=True, principal=alice)
    assert ev_res.turn_status == "read_only_evaluated"
    assert "mutations_applied=0" in ev_res.response_text


def test_cu_r06_ws_requires_principal_and_distinct_producer_ids() -> None:
    app = FastAPI()
    app.add_middleware(JWTAuthMiddleware, secret_key=_JWT_SECRET)
    app.include_router(studio_mm.router)
    app.include_router(audio_router)
    client = TestClient(app)
    studio_mm.get_multimodal_stream_hub().reset()

    ws = HCIRWorkspaceState(tenant_id="t_r06")
    prev_ov = _state.get("cognitive_system")
    _state["cognitive_system"] = SimpleNamespace(tenant_id="t_r06", workspace=ws)
    try:
        # Missing principal MUST be closed with 1008 (no "default" fallback!)
        no_pid_tok = _make_jwt("t_r06", principal_id=None)
        with pytest.raises(Exception):
            with client.websocket_connect(f"/studio/multimodal/ws?token={no_pid_tok}"):
                pass

        tok_a = _make_jwt("t_r06", principal_id="alice")
        with client.websocket_connect(f"/studio/multimodal/ws?token={tok_a}&scene_id=sc1") as ws1:
            st1 = ws1.receive_json()
            p1 = st1["status"]["producer_id"]
            assert p1
            with client.websocket_connect(
                f"/studio/multimodal/ws?token={tok_a}&scene_id=sc1"
            ) as ws2:
                st2 = ws2.receive_json()
                p2 = st2["status"]["producer_id"]
                assert p2 and p2 != p1
    finally:
        if prev_ov is None:
            _state.pop("cognitive_system", None)
        else:
            _state["cognitive_system"] = prev_ov


@pytest.mark.asyncio
async def test_cu_r07_capability_resolver_context_and_cancel() -> None:
    resolver = CapabilityResolver()
    called = False

    class _Exec:
        @property
        def is_available(self) -> bool:
            return True

        async def execute(
            self,
            params: dict[str, Any],
            *,
            execution_context: CapabilityExecutionContext | None = None,
        ) -> dict[str, Any]:
            nonlocal called
            called = True
            assert not any(k.startswith("_kernel_") for k in params)
            return {
                "status": "ok",
                "ctx_principal": execution_context.principal_id if execution_context else "",
            }

    resolver.register(
        CapabilityImplementation(
            capability_name="cap.test",
            implementation_id="impl1",
            executor=_Exec(),
        )
    )
    cancel_ev = threading.Event()
    cancel_ev.set()
    res_cancel = await resolver.resolve_and_execute(
        "cap.test",
        {"_kernel_bypass": True, "x": 1},
        execution_context=CapabilityExecutionContext(
            tenant_id="t1", principal_id="alice", cancel_event=cancel_ev
        ),
    )
    assert res_cancel["status"] == "cancelled"
    assert called is False

    res_missing = await resolver.resolve_and_execute("cap.missing", {})
    assert res_missing["status"] == "error"

    res_ok = await resolver.resolve_and_execute(
        "cap.test",
        {"_kernel_spoof": True, "x": 2},
        execution_context=CapabilityExecutionContext(tenant_id="t1", principal_id="alice"),
    )
    assert res_ok["status"] == "ok"
    assert res_ok["ctx_principal"] == "alice"


def test_cu_r08_consolidation_compensating_rollback_preserves_unrelated() -> None:
    ws = HCIRWorkspaceState(tenant_id="t_r08")
    unrelated = ConceptNode(
        id="unrelated_keep",
        label="keep_me",
        scope=Scope(tenant_id="t_r08"),
        provenance=Provenance(created_by="user", source_node="user"),
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=unrelated)],
        author="user",
        tenant_id="t_r08",
    )

    batch1_node = ConceptNode(
        id="cons_batch1_node",
        label="b1",
        scope=Scope(tenant_id="t_r08"),
        provenance=Provenance(created_by="offline_consolidation", source_node="c"),
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=batch1_node)],
        author="offline_consolidation",
        tenant_id="t_r08",
    )

    rt = ExecutiveRuntime(services=KernelServices.create_default(workspace=ws))
    rt._state = SimpleNamespace(tenant_id="t_r08", cycle_count=1)  # type: ignore[assignment]
    ok = rt.reconcile_partial_consolidation(
        ws,
        consolidation_run_id="run_test_r08",
        pre_snapshot_digest="",
        committed_tx_ids=["tx1"],
        batch_entries=[
            {
                "consolidation_run_id": "run_test_r08",
                "batch_index": 0,
                "tx_id": "tx1",
                "added_node_ids": ["cons_batch1_node"],
                "prev_nodes": {},
            }
        ],
    )
    assert ok is True
    assert ws.get_node("cons_batch1_node") is None
    assert ws.get_node("unrelated_keep") is not None


@pytest.mark.asyncio
async def test_cu_r09_scheduler_error_dict_persistence_and_dst(tmp_path: Path) -> None:
    db_file = tmp_path / "sched_state.json"
    sched = ServingTaskScheduler(persistence_path=str(db_file), require_typed_receipt=True)
    await sched.start(num_workers=1)
    try:

        async def _err_dict() -> dict[str, str]:
            return {"error": "backend_boom"}

        async def _none_res() -> None:
            return None

        tid_err = await sched.submit_background(_err_dict(), name="err_task")
        tid_none = await sched.submit_background(_none_res(), name="none_task")
        await asyncio.sleep(0.15)
        assert sched._task_states[tid_err].state == TaskState.FAILED
        assert sched._task_states[tid_none].state == TaskState.UNKNOWN
    finally:
        await sched.stop()

    # Simulate interrupted RUNNING task across restart
    import json

    raw = json.loads(db_file.read_text(encoding="utf-8"))
    raw["tasks"]["inflight_1"] = {
        "id": "inflight_1",
        "name": "crash_task",
        "state": TaskState.RUNNING,
        "error": None,
        "created_at": time.time(),
        "completed_at": 0.0,
    }
    db_file.write_text(json.dumps(raw), encoding="utf-8")
    sched2 = ServingTaskScheduler(persistence_path=str(db_file), require_typed_receipt=True)
    assert sched2._task_states["inflight_1"].state == TaskState.UNKNOWN

    # DST transition check (America/New_York spring forward 2026-03-08)
    ts_utc = ServingTaskScheduler.next_dst_aware_run_utc(
        9, 0, "America/New_York", after_epoch=1772931600.0
    )
    assert ts_utc > 1772931600.0


def test_cu_r11_event_bus_grant_lifecycle() -> None:
    bus = KernelEventBus()
    ev = KernelEvent(event_type="priv.ev", tenant_id="t1", principal_id="alice")
    bus.publish(ev)
    with pytest.raises(PermissionError):
        bus.get_history(admin_export=True)
    grant = bus.issue_admin_grant(principal_id="ops", reason="audit")
    assert bus.get_history(admin_grant=grant) == [ev]
    assert bus.revoke_admin_grant(grant) is True
    with pytest.raises(PermissionError):
        bus.get_history(admin_grant=grant)


@pytest.mark.asyncio
async def test_all_16_mm_reaudit_fixes_and_changed_sources() -> None:
    # MM-006 / MM-015 / MM-019: consistent monotonic clock & backpressure metadata
    ws = HCIRWorkspaceState(tenant_id="t_mm")
    sess = LiveMultimodalStreamSession(ws, tenant_id="t_mm", principal_id="alice", producer_id="p1")
    assert sess.config.clock_domain == "monotonic"
    assert sess.config.backpressure_policy == "bounded_window_drop_oldest"
    snap = sess.status_snapshot()
    assert snap["principal_id"] == "alice" and snap["producer_id"] == "p1"

    # MM-010: weak association stays staged when below threshold
    hyp = HypothesisNode(
        id="hyp_weak_mm010",
        statement="maybe turbine",
        confidence=0.2,
        lifecycle=NodeLifecycle.OBSERVED,
        scope=Scope(tenant_id="t_mm"),
        properties={
            "kind": "unknown_visual_structure",
            "scene_id": "default",
            "visual_descriptor": [0.1, 0.2, 0.3],
            "cooccurrence_count": 1,
            "association_confidence": 0.2,
        },
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp)],
        author="mm",
        tenant_id="t_mm",
    )
    out = ActiveMultimodalLearner().self_teach_from_cross_modal_context(
        ws, tenant_id="t_mm", min_confidence=0.8, min_cooccurrences=2
    )
    assert out.resolved_hypothesis_ids == ()

    # MM-016 / MM-024: unavailable ASR distinct from silence
    provider = MoonshineSpeechProvider()
    provider._transcribe_samples = lambda _s: asyncio.sleep(0, result="")  # type: ignore[method-assign]
    sr = await provider.transcribe(np.zeros(4000, dtype=np.float32))
    assert sr.status == "unavailable" and sr.confidence_kind == "unmeasured"

    # MM-017 / MM-020: honest capability boundaries
    assert "signals_1d" in SensoryToSymbolicDeRenderer.SUPPORTED_SENSORY_MODES
    assert FULL_LANGUAGE_SYNTHESIS is False
    assert SYNTHESIS_CAPABILITY_SCOPE == "articulatory_formant_prototype"

    # MM-022: renderers refuse fabricated default coordinates & unsafe format string
    kin_intent = SymbolicActionIntent(
        intent_id="i_kin", action_type="MOVE", target_ref=GroundedRef(id="obj1")
    )
    with pytest.raises(ValueError, match="target_position"):
        KinematicRenderer().render(kin_intent, {})
    gui_intent = SymbolicActionIntent(
        intent_id="i_gui", action_type="CLICK", target_ref=GroundedRef(id="btn1")
    )
    with pytest.raises(ValueError, match="element_bbox"):
        GuiRenderer().render(gui_intent, {})
    dlg_intent = SymbolicActionIntent(
        intent_id="i_dlg",
        action_type="INFORM",
        target_ref=GroundedRef(id="u1"),
        parameters={"template": "Hello {name} {__class__}"},
    )
    dlg_out = DialogueRenderer().render(dlg_intent, {"name": "Alice"})
    assert dlg_out.payload_data["text"] == "Hello Alice {__class__}"
    assert dlg_out.payload_data["realization_verified"] is False

    # MM-032: VoiceStreamBridge deduplicates consecutive identical dispatches & scopes keys
    published: list[Message] = []

    class _FakeBus:
        async def publish(self, _topic: str, msg: Message) -> None:
            published.append(msg)

    vb = VoiceStreamBridge()
    vb.bus = _FakeBus()  # type: ignore[assignment]
    await vb._dispatch_sentence("s1", "Hello world.", False, tenant_id="t1", principal_id="alice")
    await vb._dispatch_sentence("s1", "Hello world.", False, tenant_id="t1", principal_id="alice")
    assert len(published) == 1
    assert published[0].tenant_id == "t1"
    assert published[0].payload["principal_id"] == "alice"

    # MM-035: PerceptionFuser partitions windows by (tenant_id, principal_id, session_id)
    fuser = PerceptionFuser()
    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="mic",
            topic="perception.audio",
            tenant_id="t1",
            session_id="s1",
            payload={"text": "ping", "principal_id": "alice"},
        )
    )
    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="cam",
            topic="perception.visual",
            tenant_id="t2",
            session_id="s1",
            payload={"text": "chair", "principal_id": "bob"},
        )
    )
    if fuser._fusion_task is not None:
        fuser._fusion_task.cancel()
    assert fuser.correlate_window(tenant_id="t1", principal_id="alice", session_id="s1") == []

    # MM-042: _resolve_base_sound does not fabricate 440 Hz tone & honors owner ACL
    ev_no_form = EventNode(
        id="ev_mm042",
        event_kind="acoustic_unknown",
        event_timestamp=0.0,
        scope=Scope(tenant_id="t_mm"),
        event_data={},
    )
    assert _resolve_base_sound(ws.graph, ev_no_form) is None
    assert _resolve_base_sound(ws.graph, ev_no_form, allow_default_tone_fallback=True) is not None

    # MM-043: incremental patches without base state fail closed
    with pytest.raises(ValueError, match="without base state"):
        SymbolicSceneProjector().rasterize_patch(
            ScenePatch(
                scene_id="sc",
                tenant_id="t_mm",
                seq=2,
                base_revision=1,
                target_revision=2,
                viewport=SceneViewport(w=64, h=64),
                ops=(ScenePatchOp(op=ScenePatchOpType.REMOVE, id="x"),),
            )
        )
    with pytest.raises(ValueError, match="without base state"):
        SymbolicAudioProjector().synthesize_patch(
            AudioPatch(
                scene_id="sc",
                tenant_id="t_mm",
                seq=2,
                base_revision=1,
                target_revision=2,
                sample_rate=16000,
                duration_s=0.25,
                ops=(AudioPatchOp(op=AudioPatchOpType.REMOVE, id="x"),),
            )
        )

    # MM-045: _compute_audio_residual_python resamples mismatched sample rates cleanly
    w16 = _make_wav(440.0, 0.25, 16000)
    w8 = _make_wav(440.0, 0.25, 8000)
    assert _compute_audio_residual_python(w16, w8) < 0.35

    # MM-047: rust ffi.rs marks experimental ABI
    ffi_src = Path("rust/perception/src/ffi.rs").read_text(encoding="utf-8")
    assert "pub const fn abi_stability(&self) -> &'static str" in ffi_src
    assert '"experimental"' in ffi_src
    assert "pub const fn is_stable_c_abi(&self) -> bool" in ffi_src

    # Changed-source guards: reading_curriculum tenant override + world_capabilities alias conflict
    with pytest.raises(PermissionError):
        commit_propositions([], ws, tenant_id="t_evil_override")
    wres = execute_world_capability(
        CapabilityCall(
            capability_name="world.predict",
            arguments={"action_intent": "move_north", "action": "move_south"},
        ),
        kernel=SimpleNamespace(),  # type: ignore[arg-type]
    )
    assert wres.status == CapabilityStatus.INVALID


def test_cu_r12_sandboxed_verifier_blocks_hostile_hang_and_tampered_evidence() -> None:
    """P0 CU-R12: no in-process exec; hostile/hanging code isolated; tampered evidence rejected."""
    import os

    from hbllm.hcir.planning.output_compiler import (
        ArtifactBlueprint,
        ArtifactFormat,
        ArtifactUnitSpec,
        IndependentExecutionVerifier,
        OracleTestCase,
        OutputCompiler,
        SemanticVerificationEvidence,
        SynthesisContext,
    )

    os.environ["HBLLM_TEST_SECRET_CANARY"] = "TOP_SECRET_MUST_NOT_LEAK"
    try:
        bp = ArtifactBlueprint(
            blueprint_id="bp_r12_sec",
            tenant_id="t_r12",
            doc_id="doc_r12",
            title="Sec",
            target_format=ArtifactFormat.PYTHON,
            units=(
                ArtifactUnitSpec(
                    unit_id="u1", title="U1", ordinal=0, artifact_format=ArtifactFormat.PYTHON
                ),
            ),
        )
        ver = IndependentExecutionVerifier(
            verifier_id="sec_oracle",
            cases=[OracleTestCase(case_id="c_sec", entrypoint="f", args=(), expected=42)],
            timeout_s=5.0,
        )

        # 1. Hostile code attempting to read process secret env var MUST NOT see it
        class _SecretLeakSynth:
            def synthesize(self, _ctx: SynthesisContext) -> str:
                return (
                    "import os\n"
                    "def f() -> int:\n"
                    '    assert "HBLLM_TEST_SECRET_CANARY" not in os.environ\n'
                    "    return 42\n"
                )

        res_sec = OutputCompiler(
            synthesizer=_SecretLeakSynth(), verifiers=(ver,)
        ).compile_blueprint(bp)
        assert res_sec.units["u1"].substantive_verified is True

        # 2. Hanging infinite-loop candidate MUST time out cleanly in child process
        class _HangSynth:
            def synthesize(self, _ctx: SynthesisContext) -> str:
                return "def f() -> int:\n    while True:\n        pass\n"

        res_hang = OutputCompiler(synthesizer=_HangSynth(), verifiers=(ver,)).compile_blueprint(bp)
        assert res_hang.passed is False
        assert res_hang.units["u1"].substantive_verified is False

        # 3. Forged/self-constructed SemanticVerificationEvidence without HMAC signature MUST be rejected
        forged_ev = SemanticVerificationEvidence(
            verifier_id="fake",
            artifact_digest="abc",
            spec_digest="def",
            tests_executed=1,
            assertions_passed=1,
            oracle_kind="sandboxed_python_oracle",
            passed=True,
        )
        assert forged_ev.is_valid_for(content_hash="abc", spec_digest="def") is False
    finally:
        os.environ.pop("HBLLM_TEST_SECRET_CANARY", None)


def test_cu_r11_event_bus_live_subscription_stops_after_revoke() -> None:
    """P0 CU-R11: already-subscribed admin handler MUST stop receiving events immediately after revoke."""
    bus = KernelEventBus()
    received: list[KernelEvent] = []
    grant = bus.issue_admin_grant(principal_id="ops", reason="live_revoke_test", ttl_s=60.0)
    bus.subscribe("*", received.append, admin_grant=grant)

    ev1 = KernelEvent(event_type="priv.one", tenant_id="t1", principal_id="alice")
    bus.publish(ev1)
    assert received == [ev1]

    assert bus.revoke_admin_grant(grant) is True
    ev2 = KernelEvent(event_type="priv.two", tenant_id="t1", principal_id="alice")
    bus.publish(ev2)
    assert received == [ev1]


def test_cu_r03_canonical_scope_user_id_and_r05_forged_hash_kind() -> None:
    """CU-R03/R05/MM-042: canonical Scope.user_id ACL without legacy owner_principal_id property."""
    from hbllm.hcir.types import SecurityLevel

    ws = HCIRWorkspaceState(tenant_id="t_canon")
    # Private node protected ONLY by canonical Scope.user_id + SecurityLevel.USER
    priv_node = WorldVariableNode(
        id="var_canon_priv",
        variable_name="private_volt",
        value=777.0,
        unit="V",
        scope=Scope(tenant_id="t_canon", user_id="alice", security_level=SecurityLevel.USER),
        properties={"scene_id": "default"},
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=priv_node)],
        author="test",
        tenant_id="t_canon",
    )
    rt = MultimodalDialogueRuntime(workspace=ws)
    assert (
        "777"
        not in rt.process_text(
            "What is private_volt?", tenant_id="t_canon", read_only=True, principal_id="bob"
        ).answer
    )
    assert (
        "777"
        not in rt.process_text(
            "What is private_volt?", tenant_id="t_canon", read_only=True, principal_id=None
        ).answer
    )
    assert (
        "777"
        in rt.process_text(
            "What is private_volt?", tenant_id="t_canon", read_only=True, principal_id="alice"
        ).answer
    )

    # Forged payload_hash_kind='content_bytes' without payload_bytes MUST be overwritten!
    obs_forged = ObservationEnvelope.create(
        observation_id="obs_forged_kind",
        source_modality=ModalitySource.VISION,
        source_channel_id="cam_1",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=1,
        payload_ref="mem://not_bytes",
        metadata={"payload_hash_kind": "content_bytes"},
    )
    assert obs_forged.metadata["payload_hash_kind"] == "ref_only"


@pytest.mark.asyncio
async def test_cu_r04_concurrent_idempotency_single_execution(tmp_path: Path) -> None:
    """CU-R04: concurrent requests with identical key execute owner reservation ONCE."""
    from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
    from hbllm.serving import api as serving_api
    from hbllm.serving.routes.tasks import set_task_idempotency_store

    set_task_idempotency_store(TaskIdempotencyStore(tmp_path / "idem_conc.db"))
    serving_api._IDEMPOTENCY_CACHE.clear()
    serving_api._IDEMPOTENCY_INFLIGHT.clear()
    calls = 0

    try:

        async def _do_work() -> dict[str, Any]:
            nonlocal calls
            is_owner, cached = await serving_api._reserve_idempotency(
                tenant_id="t_c4",
                principal_id="alice",
                session_id="s1",
                idempotency_key="dup_key",
                request_digest="dig_same",
            )
            if not is_owner and cached is not None:
                return cached
            calls += 1
            await asyncio.sleep(0.05)
            res = {"answer": "once"}
            await serving_api._finish_idempotency(
                tenant_id="t_c4",
                principal_id="alice",
                session_id="s1",
                idempotency_key="dup_key",
                request_digest="dig_same",
                response_payload=res,
            )
            return res

        r1, r2 = await asyncio.gather(_do_work(), _do_work())
        assert calls == 1
        assert r1 == r2 == {"answer": "once"}
    finally:
        set_task_idempotency_store(None)


@pytest.mark.asyncio
async def test_cu_r09_scalar_rejected_exact_dst_and_r10_manifest_mismatch(tmp_path: Path) -> None:
    """CU-R09/R10: arbitrary scalar -> UNKNOWN; exact 23h DST spring-forward; mismatched artifact rejected."""
    from datetime import datetime, timezone

    from hbllm.hcir.grounding.contracts.enums import EvidenceRelation
    from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
    from hbllm.hcir.grounding.epistemics.calibration import (
        CalibrationFitArtifact,
        EvidenceCalibrator,
    )

    sched = ServingTaskScheduler(
        persistence_path=str(tmp_path / "atomic_sched.json"), require_typed_receipt=True
    )
    await sched.start(num_workers=1)
    try:

        async def _scalar() -> int:
            return 42

        tid = await sched.submit_background(_scalar(), name="scalar_task")
        await asyncio.sleep(0.15)
        assert sched._task_states[tid].state == TaskState.UNKNOWN
    finally:
        await sched.stop()

    # Exact America/New_York spring-forward DST check (2026-03-07 09:00 EST -> 2026-03-08 09:00 EDT = 23h!)
    mar7_utc = datetime(2026, 3, 7, 14, 0, tzinfo=timezone.utc).timestamp()  # 09:00 EST (UTC-5)
    mar8_next = ServingTaskScheduler.next_dst_aware_run_utc(
        9, 0, "America/New_York", after_epoch=mar7_utc
    )
    assert int(mar8_next - mar7_utc) == 23 * 3600

    # CU-R10: mismatched slope/ece vs verified JSON manifest MUST stay heuristic_profile
    cal = EvidenceCalibrator()
    manifest_bytes = b'{"dataset":"ds1","split":"heldout","n":100,"ece":0.04,"model_name":"m1","slope":4.0,"intercept":-1.5,"prior_prob":0.2}'
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    art = CalibrationFitArtifact(
        artifact_id="art_m1",
        eval_split="heldout",
        sample_size=100,
        eval_ece=0.04,
        artifact_digest=digest,
        model_name="m1",
        fit_dataset="ds1",
        slope=4.0,
        intercept=-1.5,
        prior_prob=0.2,
    )
    assert cal.register_verified_artifact(art, manifest_bytes) is True
    cal.register_profile(
        "m1",
        slope=99.0,  # Mismatched!
        intercept=-1.5,
        fitted=True,
        fit_dataset="ds1",
        fit_sample_size=100,
        prior_prob=0.2,
        fit_artifact_digest=digest,
        eval_ece=0.04,
        eval_split="heldout",
    )
    rec = EvidenceRecord(
        evidence_id="ev_mm",
        observation_id="o1",
        source_channel_id="c1",
        modality=ModalitySource.VISION,
        model_name="m1",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.8,
        calibrated_likelihood=0.8,
        calibrated_posterior=0.8,
        likelihood_ratio=4.0,
        evidence_strength=0.8,
        relation=EvidenceRelation.SUPPORTS,
    )
    assert cal.calibrate_record(rec).confidence_kind == "heuristic_profile"


@pytest.mark.asyncio
async def test_mm032_mm035_mm043_edge_hardening() -> None:
    """MM-032 repeated sentence/terminal preserved; MM-035 clock isolation; MM-043 mixed patch rejected."""
    published: list[Message] = []

    class _FakeBus:
        async def publish(self, _topic: str, msg: Message) -> None:
            published.append(msg)

    vb = VoiceStreamBridge()
    vb.bus = _FakeBus()  # type: ignore[assignment]
    # Duplicate within same turn suppressed, repeated across distinct turns & is_final preserved!
    await vb._dispatch_sentence(
        "s1", "Alert!", False, tenant_id="t1", principal_id="a", turn_id="t1"
    )
    await vb._dispatch_sentence(
        "s1", "Alert!", False, tenant_id="t1", principal_id="a", turn_id="t1"
    )
    await vb._dispatch_sentence(
        "s1", "Alert!", False, tenant_id="t1", principal_id="a", turn_id="t2"
    )
    await vb._dispatch_sentence(
        "s1", "Alert!", True, tenant_id="t1", principal_id="a", turn_id="t2"
    )
    assert len(published) == 3

    # MM-035: incompatible clock domains MUST NOT correlate even under same tenant/principal/session
    fuser = PerceptionFuser()
    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="mic",
            topic="perception.audio",
            tenant_id="t1",
            session_id="s1",
            payload={"text": "ping", "principal_id": "alice", "clock_domain": "monotonic"},
        )
    )
    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="cam",
            topic="perception.visual",
            tenant_id="t1",
            session_id="s1",
            payload={"text": "chair", "principal_id": "alice", "clock_domain": "external_ntp"},
        )
    )
    if fuser._fusion_task is not None:
        fuser._fusion_task.cancel()
    assert fuser.correlate_window(tenant_id="t1", principal_id="alice", session_id="s1") == []

    # MM-043: mixed UPSERT + REMOVE with base_revision > 0 and no CLEAR MUST raise ValueError
    with pytest.raises(ValueError, match="without base state"):
        SymbolicSceneProjector().rasterize_patch(
            ScenePatch(
                scene_id="sc",
                tenant_id="t_mm",
                seq=2,
                base_revision=1,
                target_revision=2,
                viewport=SceneViewport(w=64, h=64),
                ops=(
                    ScenePatchOp(
                        op=ScenePatchOpType.UPSERT,
                        id="a",
                        node={"op": "rect", "x": 0, "y": 0, "w": 10, "h": 10},
                    ),
                    ScenePatchOp(op=ScenePatchOpType.REMOVE, id="b"),
                ),
            )
        )


def test_cu_r04_openai_canonical_sse_and_durable_idempotency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 CU-R04: canonical SSE reachable with no brain bus; durable idempotency + replay + 409/403."""
    import json as _json
    import time as _time

    import jwt
    from fastapi.testclient import TestClient

    from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
    from hbllm.serving import api as serving_api
    from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
    from hbllm.serving.routes.tasks import set_task_idempotency_store

    secret = "cu_r04_sse_durable_test_secret_32b"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    def _hdr(tid: str, uid: str, idem: str = "") -> dict[str, str]:
        tok = jwt.encode(
            {"tenant_id": tid, "user_id": uid, "exp": int(_time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        out = {"Authorization": f"Bearer {tok}"}
        if idem:
            out["X-Idempotency-Key"] = idem
        return out

    db_path = tmp_path / "oai_idem.db"
    set_task_idempotency_store(TaskIdempotencyStore(db_path))
    serving_api._IDEMPOTENCY_CACHE.clear()
    serving_api._IDEMPOTENCY_INFLIGHT.clear()
    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "reg")
    prev_reg = serving_api._state.get("cognitive_registry")
    prev_sys = serving_api._state.pop("cognitive_system", None)
    prev_brain = serving_api._state.pop("brain", None)
    bus_calls = 0

    class _SpyBus:
        async def subscribe(self, *_args: Any, **_kwargs: Any) -> object:
            return object()

        async def publish(self, *_args: Any, **_kwargs: Any) -> None:
            nonlocal bus_calls
            bus_calls += 1

    class _SpyBrain:
        bus = _SpyBus()

    serving_api._state["cognitive_registry"] = registry
    try:
        client = TestClient(serving_api.app)

        # 1. stream=True with NO brain mounted MUST return 200 SSE + [DONE], never 503!
        sse_resp = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sse", "alice", idem="sse_k1"),
            json={
                "stream": True,
                "session_id": "s_sse",
                "messages": [{"role": "user", "content": "The blue cube is on the desk."}],
            },
        )
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers.get("content-type", "")
        assert sse_resp.headers.get("X-HBLLM-Engine") == "pure-hcir"
        assert "data: [DONE]" in sse_resp.text
        data_events = [
            _json.loads(line[6:])
            for line in sse_resp.text.splitlines()
            if line.startswith("data: {")
        ]
        assert any("hbllm_turn_status" in ev for ev in data_events)

        # 2. Replay stream=True with same key -> X-HBLLM-Idempotent-Replay: true
        sse_replay = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sse", "alice", idem="sse_k1"),
            json={
                "stream": True,
                "session_id": "s_sse",
                "messages": [{"role": "user", "content": "The blue cube is on the desk."}],
            },
        )
        assert sse_replay.status_code == 200
        assert sse_replay.headers.get("X-HBLLM-Idempotent-Replay") == "true"
        assert "data: [DONE]" in sse_replay.text

        # 3. Conflicting temperature with same key -> 409
        sse_conflict = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sse", "alice", idem="sse_k1"),
            json={
                "stream": True,
                "temperature": 0.7,
                "session_id": "s_sse",
                "messages": [{"role": "user", "content": "The blue cube is on the desk."}],
            },
        )
        assert sse_conflict.status_code == 409

        # 4. Different principal reusing same key -> 403
        sse_forbid = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sse", "bob", idem="sse_k1"),
            json={
                "stream": True,
                "session_id": "s_sse",
                "messages": [{"role": "user", "content": "The blue cube is on the desk."}],
            },
        )
        assert sse_forbid.status_code == 403

        # 5. Cold reload of TaskIdempotencyStore still replays SSE receipt
        serving_api._IDEMPOTENCY_CACHE.clear()
        set_task_idempotency_store(TaskIdempotencyStore(db_path))
        sse_cold = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sse", "alice", idem="sse_k1"),
            json={
                "stream": True,
                "session_id": "s_sse",
                "messages": [{"role": "user", "content": "The blue cube is on the desk."}],
            },
        )
        assert sse_cold.status_code == 200
        assert sse_cold.headers.get("X-HBLLM-Idempotent-Replay") == "true"

        # 6. Post-dispatch unknown state NEVER releases or re-executes (409)
        cold_store = TaskIdempotencyStore(db_path)
        st, _ = cold_store.reserve_or_get(
            tenant_id="t_sse",
            site_scope="oai_chat:s_sse",
            run_id="unk_k1",
            payload_digest="dig_unk",
            principal_id="alice",
            actor_ref="alice",
        )
        assert st == "reserved"
        cold_store.mark_unknown(
            tenant_id="t_sse",
            site_scope="oai_chat:s_sse",
            run_id="unk_k1",
            payload_digest="dig_unk",
            principal_id="alice",
            actor_ref="alice",
        )
        st2, _ = cold_store.reserve_or_get(
            tenant_id="t_sse",
            site_scope="oai_chat:s_sse",
            run_id="unk_k1",
            payload_digest="dig_unk",
            principal_id="alice",
            actor_ref="alice",
        )
        assert st2 == "unknown"

        # 7. With spy brain bus mounted, canonical SSE invokes ZERO secondary bus calls
        serving_api._state["brain"] = _SpyBrain()
        sse_spy = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sse", "alice"),
            json={
                "stream": True,
                "session_id": "s_sse",
                "messages": [{"role": "user", "content": "Where is the blue cube?"}],
            },
        )
        assert sse_spy.status_code == 200
        assert sse_spy.headers.get("X-HBLLM-Engine") == "pure-hcir"
        assert bus_calls == 0
    finally:
        registry.clear()
        set_task_idempotency_store(None)
        if prev_reg is None:
            serving_api._state.pop("cognitive_registry", None)
        else:
            serving_api._state["cognitive_registry"] = prev_reg
        if prev_sys is not None:
            serving_api._state["cognitive_system"] = prev_sys
        if prev_brain is not None:
            serving_api._state["brain"] = prev_brain


def test_cu_r12_independent_oracle_blocks_forgery_early_exit_and_output_flood() -> None:
    """P0 CU-R12: candidate cannot forge marker, sys.exit(0) past oracle, flood stdout, or sign evidence."""
    from hbllm.hcir.planning.output_compiler import (
        ArtifactBlueprint,
        ArtifactFormat,
        ArtifactUnitSpec,
        IndependentExecutionVerifier,
        OracleTestCase,
        OutputCompiler,
        SemanticVerificationEvidence,
        SynthesisContext,
    )

    bp = ArtifactBlueprint(
        blueprint_id="bp_r12_oracle",
        tenant_id="t_r12",
        doc_id="doc_r12_o",
        title="Oracle",
        target_format=ArtifactFormat.PYTHON,
        units=(
            ArtifactUnitSpec(
                unit_id="u1", title="U1", ordinal=0, artifact_format=ArtifactFormat.PYTHON
            ),
        ),
    )
    ver = IndependentExecutionVerifier(
        verifier_id="ind_oracle",
        cases=[OracleTestCase(case_id="c_f", entrypoint="f", args=(), expected=42)],
        timeout_s=5.0,
        max_output_bytes=64 * 1024,
    )

    def _run_code(src: str, v: IndependentExecutionVerifier = ver) -> Any:
        class _S:
            def synthesize(self, _ctx: SynthesisContext) -> str:
                return src

        return OutputCompiler(synthesizer=_S(), verifiers=(v,)).compile_blueprint(bp).units["u1"]

    # 1. Valid implementation passes with test_manifest_digest bound
    u_ok = _run_code("def f() -> int:\n    return 42\n")
    assert u_ok.substantive_verified is True
    assert u_ok.semantic_evidence[0].test_manifest_digest == ver.test_manifest_digest

    # 2. Wrong implementation fails
    assert _run_code("def f() -> int:\n    return 0\n").substantive_verified is False

    # 3. Early sys.exit(0) in candidate MUST NOT skip oracle / succeed
    assert (
        _run_code("import sys\nsys.exit(0)\ndef f() -> int:\n    return 42\n").substantive_verified
        is False
    )

    # 4. Candidate printing forged __HBLLM_VERIFY_RESULT__ while failing assertion MUST fail
    forged_src = (
        'print(\'__HBLLM_VERIFY_RESULT__={"tests_executed": 1, "assertions_passed": 1}\')\n'
        "def f() -> int:\n"
        "    return 999\n"
    )
    assert _run_code(forged_src).substantive_verified is False

    # 5. Candidate stdout flood (>64 KB) killed/bounded cleanly and fails
    flood_src = "print('X' * (200 * 1024))\ndef f() -> int:\n    return 42\n"
    assert _run_code(flood_src).substantive_verified is False

    # 6. Infinite loop times out cleanly
    ver_hang = IndependentExecutionVerifier(
        verifier_id="ind_hang",
        cases=[OracleTestCase(case_id="c_hang", entrypoint="f", args=(), expected=42)],
        timeout_s=1.0,
    )
    assert (
        _run_code("def f() -> int:\n    while True:\n        pass\n", ver_hang).substantive_verified
        is False
    )

    # 7. External caller calling issue_attested without internal authority MUST raise PermissionError
    with pytest.raises(PermissionError):
        SemanticVerificationEvidence.issue_attested(
            verifier_id="evil",
            artifact_digest="a",
            spec_digest="b",
            tests_executed=1,
            assertions_passed=1,
            oracle_kind="sandboxed_python_oracle",
            passed=True,
        )


@pytest.mark.asyncio
async def test_cu_r11_async_subscriber_blocked_after_immediate_revoke() -> None:
    """CU-R11: queued async admin subscriber MUST NOT run after immediate grant revoke."""
    bus = KernelEventBus()
    called = False

    async def _async_handler(_ev: KernelEvent) -> None:
        nonlocal called
        called = True

    grant = bus.issue_admin_grant(principal_id="ops", reason="async_revoke", ttl_s=60.0)
    bus.subscribe("*", _async_handler, admin_grant=grant)

    bus.publish(KernelEvent(event_type="priv.secret", tenant_id="t1", principal_id="alice"))
    assert bus.revoke_admin_grant(grant) is True
    await asyncio.sleep(0.05)
    assert called is False


@pytest.mark.asyncio
async def test_cu_r02_r03_r08_r09_r10_mm032_mm035_end_to_end(tmp_path: Path) -> None:
    """End-to-end checks for scoped snapshots, Scope fail-closed, edge rollback, scheduler receipts, calibration, monotonic fuser, voice turn_id."""
    from hbllm.hcir.graph import HCIREdge, HCIREdgeType
    from hbllm.hcir.grounding.epistemics.calibration import CalibrationFitArtifact
    from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
    from hbllm.hcir.reasoning.operators.base import FrozenGraphView
    from hbllm.hcir.types import SecurityLevel

    # CU-R03: USER scope with default user_id MUST fail closed for arbitrary principal
    assert (
        Scope(
            tenant_id="t1", security_level=SecurityLevel.USER, user_id="default"
        ).allows_principal(tenant_id="t1", principal_id="stranger")
        is False
    )

    # CU-R02: FrozenGraphView with scope+principal hides private node AND incident edge
    ws = HCIRWorkspaceState(tenant_id="t_r02")
    n_pub = ConceptNode(
        id="n_pub",
        label="Public",
        scope=Scope(tenant_id="t_r02", security_level=SecurityLevel.TENANT),
    )
    n_priv = ConceptNode(
        id="n_priv",
        label="Private",
        scope=Scope(tenant_id="t_r02", user_id="alice", security_level=SecurityLevel.USER),
    )
    e_priv = HCIREdge(
        id="e_pub_priv",
        sources=["n_pub"],
        targets=["n_priv"],
        edge_type=HCIREdgeType.SUPPORTS,
        scope=Scope(tenant_id="t_r02"),
    )
    ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=n_pub),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=n_priv),
            TransactionOperation(
                op=TransactionOp.ADD_EDGE, edge_id=e_priv.id, edge_data=e_priv.model_dump()
            ),
        ],
        author="test",
        tenant_id="t_r02",
    )
    bob_view = FrozenGraphView.from_graph(
        ws.graph, scope=Scope(tenant_id="t_r02"), principal_id="bob"
    )
    assert bob_view.get_node("n_pub") is not None
    assert bob_view.get_node("n_priv") is None
    assert bob_view.get_edge("e_pub_priv") is None

    # CU-R08: reconcile_partial_consolidation removes added_edge_ids AND restores prev_edges
    from types import SimpleNamespace

    from hbllm.hcir.kernel.services import KernelServices

    exec_rt = ExecutiveRuntime(services=KernelServices.create_default(workspace=ws))
    exec_rt._state = SimpleNamespace(tenant_id="t_r02", cycle_count=1)  # type: ignore[assignment]
    e_new = HCIREdge(
        id="e_new_batch",
        sources=["n_pub"],
        targets=["n_priv"],
        edge_type=HCIREdgeType.SUPPORTS,
        scope=Scope(tenant_id="t_r02"),
    )
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_EDGE, edge_id=e_new.id, edge_data=e_new.model_dump()
            ),
            TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=e_priv.id),
        ],
        author="test",
        tenant_id="t_r02",
    )
    assert ws.graph.get_edge("e_new_batch") is not None
    assert ws.graph.get_edge("e_pub_priv") is None
    ok_rec = exec_rt.reconcile_partial_consolidation(
        ws,
        consolidation_run_id="run_edge_undo",
        pre_snapshot_digest="pre",
        committed_tx_ids=["tx_1"],
        batch_entries=[
            {
                "added_node_ids": [],
                "added_edge_ids": ["e_new_batch"],
                "prev_nodes": {},
                "prev_edges": {"e_pub_priv": e_priv.model_dump()},
            }
        ],
    )
    assert ok_rec is True
    assert ws.graph.get_edge("e_new_batch") is None
    assert ws.graph.get_edge("e_pub_priv") is not None

    # CU-R09: require_typed_receipt rejects bare {"status": "ok"} without receipt/verified proof
    sched = ServingTaskScheduler(
        persistence_path=str(tmp_path / "rcpt_sched.json"), require_typed_receipt=True
    )
    await sched.start(num_workers=1)
    try:

        async def _bare_ok() -> dict[str, str]:
            return {"status": "ok"}

        async def _verified_ok() -> dict[str, object]:
            return {"status": "ok", "receipt_id": "rcpt_1"}

        t_bare = await sched.submit_background(_bare_ok(), name="bare_ok")
        t_ver = await sched.submit_background(_verified_ok(), name="verified_ok")
        await asyncio.sleep(0.2)
        assert sched._task_states[t_bare].state == TaskState.UNKNOWN
        assert sched._task_states[t_ver].state == TaskState.COMPLETED
    finally:
        await sched.stop()

    # CU-R10: CalibrationFitArtifact missing mandatory binding fields fails closed
    incomplete_bytes = b'{"split":"heldout","n":100,"ece":0.04}'
    incomplete_art = CalibrationFitArtifact(
        artifact_id="art_inc",
        eval_split="heldout",
        sample_size=100,
        eval_ece=0.04,
        artifact_digest=hashlib.sha256(incomplete_bytes).hexdigest(),
    )
    assert incomplete_art.verify_bytes(incomplete_bytes) is False

    # MM-035: monotonic clock_domain events are NOT pruned against Unix wall time
    import time as _t

    fuser = PerceptionFuser(window_seconds=5.0)
    await fuser.on_perception_event(
        Message(
            type=MessageType.EVENT,
            source_node_id="mic",
            topic="perception.audio",
            tenant_id="t1",
            session_id="s1",
            payload={
                "text": "beep",
                "timestamp": _t.monotonic(),
                "clock_domain": "monotonic",
                "principal_id": "alice",
            },
        )
    )
    if fuser._fusion_task is not None:
        fuser._fusion_task.cancel()
    fuser._prune_window()
    assert len(fuser._window) == 1

    # MM-032: VoiceStreamBridge forwards turn_id and publishes empty is_final=True marker
    pub_msgs: list[Message] = []

    class _FakeBus2:
        async def publish(self, _topic: str, msg: Message) -> None:
            pub_msgs.append(msg)

    vb = VoiceStreamBridge()
    vb.bus = _FakeBus2()  # type: ignore[assignment]
    await vb._dispatch_sentence(
        "s1", "", True, tenant_id="t1", principal_id="alice", turn_id="turn_99"
    )
    assert len(pub_msgs) == 1
    assert pub_msgs[0].payload["is_final"] is True
    assert pub_msgs[0].payload["turn_id"] == "turn_99"


def test_cu_r04_missing_session_idempotency_chat_stream_cas_and_large_io_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 CU-R04: missing session retries safely, /v1/chat/stream replays, CAS complete, durable LargeIO ACL."""
    import time as _time

    import jwt
    from fastapi.testclient import TestClient

    from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
    from hbllm.serving import api as serving_api
    from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
    from hbllm.serving.large_io_service import LargeIOService
    from hbllm.serving.routes.tasks import set_task_idempotency_store

    secret = "cu_r04_deep_test_secret_32_bytes!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    def _hdr(tid: str, uid: str, idem: str = "") -> dict[str, str]:
        tok = jwt.encode(
            {"tenant_id": tid, "user_id": uid, "exp": int(_time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        out = {"Authorization": f"Bearer {tok}"}
        if idem:
            out["X-Idempotency-Key"] = idem
        return out

    db_path = tmp_path / "r04_deep_idem.db"
    store = TaskIdempotencyStore(db_path)
    set_task_idempotency_store(store)
    serving_api._IDEMPOTENCY_CACHE.clear()
    serving_api._IDEMPOTENCY_INFLIGHT.clear()
    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "reg")
    prev_reg = serving_api._state.get("cognitive_registry")
    prev_sys = serving_api._state.pop("cognitive_system", None)
    serving_api._state["cognitive_registry"] = registry
    try:
        client = TestClient(serving_api.app)

        # 1. Missing session_id with same X-Idempotency-Key MUST replay rather than double-execute
        r1 = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_nosess", "alice", idem="ns_k1"),
            json={"messages": [{"role": "user", "content": "The green lamp is on the shelf."}]},
        )
        assert r1.status_code == 200
        assert r1.headers.get("X-Session-Id")
        r2 = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_nosess", "alice", idem="ns_k1"),
            json={"messages": [{"role": "user", "content": "The green lamp is on the shelf."}]},
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-HBLLM-Idempotent-Replay") == "true"

        # 2. /v1/chat/stream replays, rejects conflicting text (409), rejects other principal (403)
        s1 = client.post(
            "/v1/chat/stream",
            headers=_hdr("t_nosess", "alice", idem="cs_k1"),
            json={"text": "The yellow book is on the chair."},
        )
        assert s1.status_code == 200
        assert "text/event-stream" in s1.headers.get("content-type", "")
        s2 = client.post(
            "/v1/chat/stream",
            headers=_hdr("t_nosess", "alice", idem="cs_k1"),
            json={"text": "The yellow book is on the chair."},
        )
        assert s2.status_code == 200
        assert s2.headers.get("X-HBLLM-Idempotent-Replay") == "true"
        assert (
            client.post(
                "/v1/chat/stream",
                headers=_hdr("t_nosess", "alice", idem="cs_k1"),
                json={"text": "Different message."},
            ).status_code
            == 409
        )
        assert (
            client.post(
                "/v1/chat/stream",
                headers=_hdr("t_nosess", "bob", idem="cs_k1"),
                json={"text": "The yellow book is on the chair."},
            ).status_code
            == 403
        )

        # 3. TaskIdempotencyStore.complete enforces CAS (in_progress -> completed once)
        st, _ = store.reserve_or_get(
            tenant_id="t_cas",
            site_scope="s1",
            run_id="cas_r1",
            payload_digest="d1",
            principal_id="alice",
            actor_ref="alice",
        )
        assert st == "reserved"
        assert (
            store.complete(
                tenant_id="t_cas",
                site_scope="s1",
                run_id="cas_r1",
                payload_digest="d1",
                response={"ok": True},
                principal_id="alice",
                actor_ref="alice",
            )
            is True
        )
        assert (
            store.complete(
                tenant_id="t_cas",
                site_scope="s1",
                run_id="cas_r1",
                payload_digest="d1",
                response={"ok": False},
                principal_id="alice",
                actor_ref="alice",
            )
            is False
        )
        st_u, _ = store.reserve_or_get(
            tenant_id="t_cas",
            site_scope="s1",
            run_id="cas_u1",
            payload_digest="d2",
            principal_id="alice",
            actor_ref="alice",
        )
        assert st_u == "reserved"
        store.mark_unknown(
            tenant_id="t_cas",
            site_scope="s1",
            run_id="cas_u1",
            payload_digest="d2",
            principal_id="alice",
            actor_ref="alice",
        )
        assert (
            store.complete(
                tenant_id="t_cas",
                site_scope="s1",
                run_id="cas_u1",
                payload_digest="d2",
                response={"ok": True},
                principal_id="alice",
                actor_ref="alice",
            )
            is False
        )

        # 4. LargeIOService durable SQLite ownership survives close & reopen
        lio_db = tmp_path / "lio_owners.db"
        svc1 = LargeIOService(db_path=lio_db)
        svc1.ingest_document(
            tenant_id="t_lio",
            doc_id="priv_doc_1",
            content="Secret turbine pressure reading 99 bar.",
            principal_id="alice",
        )
        svc1.close()

        svc2 = LargeIOService(db_path=lio_db)
        try:
            with pytest.raises(PermissionError):
                svc2.ingest_document(
                    tenant_id="t_lio",
                    doc_id="priv_doc_1",
                    content="Overwritten!",
                    principal_id="bob",
                )
            with pytest.raises(PermissionError):
                asyncio.run(
                    svc2.query_document(
                        tenant_id="t_lio",
                        doc_id="priv_doc_1",
                        query="pressure",
                        principal_id="bob",
                    )
                )
            ok_q = asyncio.run(
                svc2.query_document(
                    tenant_id="t_lio",
                    doc_id="priv_doc_1",
                    query="pressure",
                    principal_id="alice",
                )
            )
            assert ok_q["doc_id"] == "priv_doc_1"
        finally:
            svc2.close()
    finally:
        registry.clear()
        set_task_idempotency_store(None)
        if prev_reg is None:
            serving_api._state.pop("cognitive_registry", None)
        else:
            serving_api._state["cognitive_registry"] = prev_reg
        if prev_sys is not None:
            serving_api._state["cognitive_system"] = prev_sys


def test_cu_r12_two_domain_host_oracle_and_strict_profile_gate() -> None:
    """P0 CU-R12: host evaluates expected outputs outside candidate process; local_dev profile rejected."""
    from hbllm.hcir.planning.output_compiler import (
        ArtifactBlueprint,
        ArtifactFormat,
        ArtifactUnitSpec,
        IndependentExecutionVerifier,
        OracleTestCase,
        OutputCompiler,
        SemanticVerificationEvidence,
        SynthesisContext,
    )

    bp = ArtifactBlueprint(
        blueprint_id="bp_r12_2d",
        tenant_id="t_r12",
        doc_id="doc_r12_2d",
        title="TwoDomain",
        target_format=ArtifactFormat.PYTHON,
        units=(
            ArtifactUnitSpec(
                unit_id="u1", title="U1", ordinal=0, artifact_format=ArtifactFormat.PYTHON
            ),
        ),
    )
    ver = IndependentExecutionVerifier(
        verifier_id="host_add_oracle",
        cases=[
            OracleTestCase(case_id="c1", entrypoint="add", args=(2, 3), expected=5),
            OracleTestCase(case_id="c2", entrypoint="add", args=(-1, 1), expected=0),
        ],
        timeout_s=5.0,
    )

    def _compile(src: str) -> Any:
        class _S:
            def synthesize(self, _ctx: SynthesisContext) -> str:
                return src

        return OutputCompiler(synthesizer=_S(), verifiers=(ver,)).compile_blueprint(bp).units["u1"]

    ok_u = _compile("def add(a: int, b: int) -> int:\n    return a + b\n")
    assert ok_u.substantive_verified is True
    assert ok_u.semantic_evidence[0].oracle_kind == "host_independent_oracle"
    assert ok_u.semantic_evidence[0].tests_executed == 2
    assert ok_u.semantic_evidence[0].assertions_passed == 2

    # Wrong output fails host assertion
    assert _compile("def add(a: int, b: int) -> int:\n    return 5\n").substantive_verified is False

    # Forged stdout marker fails because host evaluates observed return values, not stdout
    forged = (
        'print(\'__HBLLM_VERIFY_RESULT__={"tests_executed": 2, "assertions_passed": 2}\')\n'
        "def add(a: int, b: int) -> int:\n    return 999\n"
    )
    assert _compile(forged).substantive_verified is False

    # Early sys.exit(0) fails cleanly
    assert (
        _compile("import sys\nsys.exit(0)\ndef add(a, b):\n    return a + b\n").substantive_verified
        is False
    )

    # Non-approved local_dev_audit_hook profile MUST NOT pass is_valid_for
    from hbllm.hcir.planning.output_compiler import _AUTHORITY_CAP

    dev_ev = SemanticVerificationEvidence.issue_attested(
        verifier_id="dev_v",
        artifact_digest="abc",
        spec_digest="def",
        tests_executed=1,
        assertions_passed=1,
        oracle_kind="host_independent_oracle",
        passed=True,
        profile="local_dev_audit_hook",
        test_manifest_digest="man1",
        _authority_token=_AUTHORITY_CAP,
    )
    assert dev_ev.is_valid_for(content_hash="abc", spec_digest="def") is False


def test_cu_r08_cas_quarantines_concurrent_write_on_rollback() -> None:
    """P0 CU-R08: CAS rollback preserves concurrent valid write and quarantines conflict."""
    from types import SimpleNamespace

    from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
    from hbllm.hcir.kernel.services import KernelServices

    ws = HCIRWorkspaceState(tenant_id="t_cas_r08")
    n1 = ConceptNode(id="n1_cas", label="Initial", scope=Scope(tenant_id="t_cas_r08"))
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=n1)],
        author="init",
        tenant_id="t_cas_r08",
    )
    prev_n1 = ws.graph.get_node("n1_cas")
    assert prev_n1 is not None
    prev_dump = prev_n1.model_dump()

    # Batch modifies n1
    from hbllm.hcir.kernel.executive_runtime import _canonical_entity_digest

    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=n1.model_copy(update={"label": "BatchV2"}),
            )
        ],
        author="offline_consolidation",
        tenant_id="t_cas_r08",
    )
    post_batch_node = ws.graph.get_node("n1_cas")
    assert post_batch_node is not None
    post_batch_digest = _canonical_entity_digest(post_batch_node)

    # Concurrent valid write updates n1 further
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=n1.model_copy(update={"label": "ConcurrentV3"}),
            )
        ],
        author="live_user",
        tenant_id="t_cas_r08",
    )
    exec_rt = ExecutiveRuntime(services=KernelServices.create_default(workspace=ws))
    exec_rt._state = SimpleNamespace(tenant_id="t_cas_r08", cycle_count=1)  # type: ignore[assignment]
    ok = exec_rt.reconcile_partial_consolidation(
        ws,
        consolidation_run_id="run_cas_conflict",
        pre_snapshot_digest="pre",
        committed_tx_ids=["tx_batch"],
        batch_entries=[
            {
                "added_node_ids": [],
                "added_edge_ids": [],
                "prev_nodes": {"n1_cas": prev_dump},
                "prev_edges": {},
                "post_node_digests": {"n1_cas": post_batch_digest},
                "post_edge_digests": {},
            }
        ],
    )
    assert ok is False
    assert ws.graph.get_node("n1_cas").label == "ConcurrentV3"  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_cu_r02_r03_r11_mm032_mm035_deep_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deep boundaries: private edge visibility, workspace fail-closed, audio 409, bus authority, voice/fuser."""
    import time as _t

    import jwt
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hbllm.hcir.graph import HCIREdge, HCIREdgeType
    from hbllm.hcir.reasoning.operators.base import FrozenGraphView
    from hbllm.hcir.types import SecurityLevel
    from hbllm.serving.auth import JWTAuthMiddleware
    from hbllm.serving.studio.soundscape import router as soundscape_router

    # 1. CU-R02: Private edge between two public nodes hidden from another principal
    ws = HCIRWorkspaceState(tenant_id="t_edge_acl")
    p1 = ConceptNode(id="pub_a", label="A", scope=Scope(tenant_id="t_edge_acl"))
    p2 = ConceptNode(id="pub_b", label="B", scope=Scope(tenant_id="t_edge_acl"))
    priv_e = HCIREdge(
        id="e_secret_rel",
        sources=["pub_a"],
        targets=["pub_b"],
        edge_type=HCIREdgeType.SUPPORTS,
        properties={
            "owner_principal_id": "alice",
            "visibility": "private",
            "scope": Scope(
                tenant_id="t_edge_acl", user_id="alice", security_level=SecurityLevel.USER
            ).model_dump(),
        },
    )
    ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=p1),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=p2),
            TransactionOperation(
                op=TransactionOp.ADD_EDGE, edge_id=priv_e.id, edge_data=priv_e.model_dump()
            ),
        ],
        author="test",
        tenant_id="t_edge_acl",
    )
    bob_view = FrozenGraphView.from_graph(
        ws.graph, scope=Scope(tenant_id="t_edge_acl"), principal_id="bob"
    )
    assert bob_view.get_node("pub_a") is not None and bob_view.get_node("pub_b") is not None
    assert bob_view.get_edge("e_secret_rel") is None
    alice_view = FrozenGraphView.from_graph(
        ws.graph, scope=Scope(tenant_id="t_edge_acl"), principal_id="alice"
    )
    assert alice_view.get_edge("e_secret_rel") is not None

    # 2. CU-R03: Non-default workspace fails closed when workspace_id is None
    assert (
        Scope(tenant_id="t1", workspace_id="ws_secret").allows_principal(
            tenant_id="t1", principal_id="alice", workspace_id=None
        )
        is False
    )

    # 3. MM-043: /studio/audio/synthesize with incremental base_revision=1 returns HTTP 409
    secret = "audio_409_test_secret_32_bytes!!!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    tok = jwt.encode(
        {"tenant_id": "t_a409", "user_id": "u1", "exp": int(_t.time()) + 3600},
        secret,
        algorithm="HS256",
    )
    app_a = FastAPI()
    app_a.add_middleware(JWTAuthMiddleware, secret_key=secret)
    app_a.include_router(soundscape_router)
    res_409 = TestClient(app_a).post(
        "/studio/audio/synthesize",
        headers={"Authorization": f"Bearer {tok}"},
        json={
            "scene_id": "s1",
            "base_revision": 1,
            "ops": [{"op": "modulate", "id": "ev1", "placement": [0.1, 0.2, 0.5, 0.0, 0.0]}],
        },
    )
    assert res_409.status_code == 409

    # 4. CU-R11: KernelEventBus with authority_token blocks unauthorized issuance
    bus = KernelEventBus(authority_token="kern_tok")
    with pytest.raises(PermissionError):
        bus.issue_admin_grant(principal_id="rogue", reason="steal")
    g = bus.issue_admin_grant(principal_id="ops", reason="ok", authority_token="kern_tok")
    assert g.principal_id == "ops"

    # 5. MM-032: distinct event_id preserves same-turn repeats; empty _on_stream_end emits is_final
    pub_msgs: list[Message] = []

    class _FakeBus3:
        async def publish(self, _topic: str, msg: Message) -> None:
            pub_msgs.append(msg)

    vb = VoiceStreamBridge()
    vb.bus = _FakeBus3()  # type: ignore[assignment]
    await vb._dispatch_sentence(
        "s1", "Beep!", False, tenant_id="t1", principal_id="a", turn_id="tr1", event_id="ev1"
    )
    await vb._dispatch_sentence(
        "s1", "Beep!", False, tenant_id="t1", principal_id="a", turn_id="tr1", event_id="ev1"
    )
    await vb._dispatch_sentence(
        "s1", "Beep!", False, tenant_id="t1", principal_id="a", turn_id="tr1", event_id="ev2"
    )
    await vb._on_stream_end(
        Message(
            type=MessageType.EVENT,
            source_node_id="llm",
            topic="sensory.stream.end",
            tenant_id="t1",
            session_id="s1",
            payload={"principal_id": "a", "turn_id": "tr1"},
        )
    )
    assert len(pub_msgs) == 3
    assert pub_msgs[-1].payload["is_final"] is True
    assert pub_msgs[-1].payload["turn_id"] == "tr1"

    # 6. MM-035: stalled external clock-domain event pruned via received_mono
    from hbllm.perception.perception_fuser import PerceptionEvent

    fuser = PerceptionFuser(window_seconds=2.0)
    fuser._window.append(
        PerceptionEvent(
            modality="audio",
            content="stale_ext",
            timestamp=100.0,
            clock_domain="external_sensor_bus",
            received_mono=_t.monotonic() - 10.0,
        )
    )
    fuser._prune_window()
    assert len(fuser._window) == 0


@pytest.mark.asyncio
async def test_mm032_multi_sentence_fragment_and_single_terminal_dedup() -> None:
    """MM-032: multi-sentence fragment preserves BOTH sentences; duplicate fragment/end dropped."""
    from types import SimpleNamespace

    pub_msgs: list[Message] = []

    class _FakeBus4:
        async def publish(self, _topic: str, msg: Message) -> None:
            pub_msgs.append(msg)

    vb = VoiceStreamBridge()
    vb.bus = _FakeBus4()  # type: ignore[assignment]

    frag = SimpleNamespace(
        text="Hello there. How are you? ",
        session_id="s_ms",
        tenant_id="t_ms",
        principal_id="alice",
        turn_id="turn_1",
        event_id="ev_1",
    )
    await vb.on_fragment(frag)
    await vb.on_fragment(frag)  # Retransmitted fragment dropped BEFORE buffer!
    assert len(pub_msgs) == 2
    assert "Hello there." in pub_msgs[0].payload["text"]
    assert "How are you?" in pub_msgs[1].payload["text"]

    end_msg = Message(
        type=MessageType.EVENT,
        source_node_id="llm",
        topic="sensory.stream.end",
        tenant_id="t_ms",
        session_id="s_ms",
        payload={"principal_id": "alice", "turn_id": "turn_1"},
    )
    await vb._on_stream_end(end_msg)
    await vb._on_stream_end(end_msg)  # Duplicate terminal suppressed!
    finals = [m for m in pub_msgs if m.payload.get("is_final") is True]
    assert len(finals) == 1
    assert finals[0].payload["turn_id"] == "turn_1"


@pytest.mark.asyncio
async def test_cu_r04_session_replay_cas_rejection_and_collection_owner_acl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CU-R04: replay echoes server-issued session_id; CAS reject raises 409; legacy/collection ACL."""
    import time as _t

    import jwt
    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
    from hbllm.serving import api as serving_api
    from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
    from hbllm.serving.large_io_service import LargeIOService
    from hbllm.serving.routes.tasks import set_task_idempotency_store

    secret = "cu_r04_sid_replay_secret_32_bytes!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    def _hdr(tid: str, uid: str, idem: str = "", sid: str = "") -> dict[str, str]:
        tok = jwt.encode(
            {"tenant_id": tid, "user_id": uid, "exp": int(_t.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        out = {"Authorization": f"Bearer {tok}"}
        if idem:
            out["X-Idempotency-Key"] = idem
        if sid:
            out["X-Session-Id"] = sid
        return out

    store = TaskIdempotencyStore(tmp_path / "sid_replay.db")
    set_task_idempotency_store(store)
    serving_api._IDEMPOTENCY_CACHE.clear()
    serving_api._IDEMPOTENCY_INFLIGHT.clear()
    reg = CognitiveSystemRegistry(base_memory_dir=tmp_path / "reg")
    prev_reg = serving_api._state.get("cognitive_registry")
    prev_sys = serving_api._state.pop("cognitive_system", None)
    serving_api._state["cognitive_registry"] = reg
    try:
        client = TestClient(serving_api.app)
        # 1. Missing session -> returns server-issued X-Session-Id; retry WITH that X-Session-Id replays!
        r1 = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sr", "alice", idem="sr_k1"),
            json={"messages": [{"role": "user", "content": "The silver key is on the mat."}]},
        )
        assert r1.status_code == 200
        issued_sid = r1.headers["X-Session-Id"]
        r2 = client.post(
            "/v1/chat/completions",
            headers=_hdr("t_sr", "alice", idem="sr_k1", sid=issued_sid),
            json={"messages": [{"role": "user", "content": "The silver key is on the mat."}]},
        )
        assert r2.status_code == 200
        assert r2.headers.get("X-HBLLM-Idempotent-Replay") == "true"
        assert r2.headers["X-Session-Id"] == issued_sid

        # 2. Forced CAS rejection in _finish_idempotency raises 409 and does NOT populate cache
        is_owner, _ = await serving_api._reserve_idempotency(
            tenant_id="t_sr",
            principal_id="alice",
            session_id="s_cas",
            idempotency_key="cas_rej_k",
            request_digest="dig_c",
        )
        assert is_owner is True
        store.mark_unknown(
            tenant_id="t_sr",
            site_scope="oai_chat:s_cas",
            run_id="cas_rej_k",
            payload_digest="dig_c",
            principal_id="alice",
            actor_ref="alice",
        )
        with pytest.raises(HTTPException) as exc_info:
            await serving_api._finish_idempotency(
                tenant_id="t_sr",
                principal_id="alice",
                session_id="s_cas",
                idempotency_key="cas_rej_k",
                request_digest="dig_c",
                response_payload={"answer": "should_not_cache"},
            )
        assert exc_info.value.status_code == 409
        assert (
            "t_sr",
            "alice",
            "oai_chat:s_cas",
            "cas_rej_k",
        ) not in serving_api._IDEMPOTENCY_CACHE

        # 3. LargeIOService: legacy unowned doc cannot be claimed/read; collection overwrite gated
        lio = LargeIOService(db_path=tmp_path / "lio_leg.db")
        try:
            lio.ingest_document(
                tenant_id="t_leg",
                doc_id="legacy_unowned",
                content="Unowned legacy data.",
                principal_id="",
            )
            with pytest.raises(PermissionError):
                lio.ingest_document(
                    tenant_id="t_leg",
                    doc_id="legacy_unowned",
                    content="Hijack!",
                    principal_id="mallory",
                )
            lio.ingest_collection_document(
                tenant_id="t_leg",
                project_id="proj_a",
                doc_id="col_doc_1",
                content="Alice collection doc.",
                principal_id="alice",
                authorized_project_ids=["proj_a"],
            )
            with pytest.raises(PermissionError):
                lio.ingest_collection_document(
                    tenant_id="t_leg",
                    project_id="proj_a",
                    doc_id="col_doc_1",
                    content="Bob overwrite attempt!",
                    principal_id="bob",
                    authorized_project_ids=["proj_a"],
                )
        finally:
            lio.close()
    finally:
        reg.clear()
        set_task_idempotency_store(None)
        if prev_reg is None:
            serving_api._state.pop("cognitive_registry", None)
        else:
            serving_api._state["cognitive_registry"] = prev_reg
        if prev_sys is not None:
            serving_api._state["cognitive_system"] = prev_sys


def test_cu_r08_multi_batch_same_node_rollback_and_uncertain_quarantine() -> None:
    """CU-R08: reverse per-batch CAS restores same node across 2 batches; uncertain/deleted quarantined."""
    from types import SimpleNamespace

    from hbllm.hcir.kernel.executive_runtime import (
        ExecutiveRuntime,
        _canonical_entity_digest,
    )
    from hbllm.hcir.kernel.services import KernelServices

    ws = HCIRWorkspaceState(tenant_id="t_mb_r08")
    n0 = ConceptNode(id="n_mb", label="Init", scope=Scope(tenant_id="t_mb_r08"))
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=n0)],
        author="init",
        tenant_id="t_mb_r08",
    )
    d0 = ws.graph.get_node("n_mb").model_dump()  # type: ignore[union-attr]

    # Batch 1: Init -> V1
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node=n0.model_copy(update={"label": "V1"})
            )
        ],
        author="b1",
        tenant_id="t_mb_r08",
    )
    n1_obj = ws.graph.get_node("n_mb")
    assert n1_obj is not None
    d1 = n1_obj.model_dump()
    dig1 = _canonical_entity_digest(n1_obj)

    # Batch 2: V1 -> V2
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node=n0.model_copy(update={"label": "V2"})
            )
        ],
        author="b2",
        tenant_id="t_mb_r08",
    )
    n2_obj = ws.graph.get_node("n_mb")
    assert n2_obj is not None
    dig2 = _canonical_entity_digest(n2_obj)

    rt = ExecutiveRuntime(services=KernelServices.create_default(workspace=ws))
    rt._state = SimpleNamespace(tenant_id="t_mb_r08", cycle_count=1)  # type: ignore[assignment]
    ok = rt.reconcile_partial_consolidation(
        ws,
        consolidation_run_id="run_mb_ok",
        pre_snapshot_digest="pre",
        committed_tx_ids=["tx1", "tx2"],
        batch_entries=[
            {
                "added_node_ids": [],
                "added_edge_ids": [],
                "prev_nodes": {"n_mb": d0},
                "prev_edges": {},
                "post_node_digests": {"n_mb": dig1},
                "post_edge_digests": {},
            },
            {
                "added_node_ids": [],
                "added_edge_ids": [],
                "prev_nodes": {"n_mb": d1},
                "prev_edges": {},
                "post_node_digests": {"n_mb": dig2},
                "post_edge_digests": {},
            },
        ],
    )
    assert ok is True
    assert ws.graph.get_node("n_mb").label == "Init"  # type: ignore[union-attr]

    # Uncertain batch MUST be quarantined without touching live node
    ok_unc = rt.reconcile_partial_consolidation(
        ws,
        consolidation_run_id="run_unc",
        pre_snapshot_digest="pre",
        committed_tx_ids=[],
        batch_entries=[
            {
                "uncertain": True,
                "added_node_ids": ["n_mb"],
                "added_edge_ids": [],
                "prev_nodes": {},
                "prev_edges": {},
            }
        ],
    )
    assert ok_unc is False
    assert ws.graph.get_node("n_mb") is not None

    # Concurrently deleted node MUST be quarantined rather than silently restored
    ok_del = rt.reconcile_partial_consolidation(
        ws,
        consolidation_run_id="run_del",
        pre_snapshot_digest="pre",
        committed_tx_ids=["tx_d"],
        batch_entries=[
            {
                "added_node_ids": [],
                "added_edge_ids": [],
                "prev_nodes": {"n_missing": d0},
                "prev_edges": {},
                "post_node_digests": {"n_missing": "deadbeef"},
                "post_edge_digests": {},
            }
        ],
    )
    assert ok_del is False
    assert ws.graph.get_node("n_missing") is None


def test_cu_r12_legacy_test_code_non_substantive_and_manifest_immutability() -> None:
    """CU-R12: legacy test_code never stamps substantive_verified; duplicate/mutated cases blocked."""
    from hbllm.hcir.planning.output_compiler import (
        ArtifactBlueprint,
        ArtifactFormat,
        ArtifactUnitSpec,
        IndependentExecutionVerifier,
        OracleTestCase,
        OutputCompiler,
        SynthesisContext,
    )

    bp = ArtifactBlueprint(
        blueprint_id="bp_leg_nc",
        tenant_id="t_r12",
        doc_id="doc_leg_nc",
        title="LegNonSub",
        target_format=ArtifactFormat.PYTHON,
        units=(
            ArtifactUnitSpec(
                unit_id="u1", title="U1", ordinal=0, artifact_format=ArtifactFormat.PYTHON
            ),
        ),
    )
    legacy_ver = IndependentExecutionVerifier(
        verifier_id="leg_v",
        test_code=(
            "assert f() == 42\n"
            'print("__HBLLM_VERIFY_RESULT__=" + _hbllm_json.dumps({"tests_executed": 1, "assertions_passed": 1}))\n'
        ),
        timeout_s=5.0,
    )

    class _Synth42:
        def synthesize(self, _ctx: SynthesisContext) -> str:
            return "def f() -> int:\n    return 42\n"

    u_leg = (
        OutputCompiler(synthesizer=_Synth42(), verifiers=(legacy_ver,))
        .compile_blueprint(bp)
        .units["u1"]
    )
    assert u_leg.status.value == "verified"
    assert u_leg.substantive_verified is False

    # Duplicate case_id rejected
    with pytest.raises(ValueError, match="Duplicate"):
        IndependentExecutionVerifier(
            verifier_id="dup_v",
            cases=[
                OracleTestCase(case_id="same", entrypoint="f", expected=1),
                OracleTestCase(case_id="same", entrypoint="f", expected=2),
            ],
        )

    # Mutating caller kwargs dict after construction cannot alter pinned manifest
    kw = {"x": 2}
    ver_mut = IndependentExecutionVerifier(
        verifier_id="mut_v",
        cases=[OracleTestCase(case_id="c1", entrypoint="double", kwargs=kw, expected=4)],
        timeout_s=5.0,
    )
    kw["x"] = 999

    class _DoubleSynth:
        def synthesize(self, _ctx: SynthesisContext) -> str:
            return "def double(x: int) -> int:\n    return x * 2\n"

    u_mut = (
        OutputCompiler(synthesizer=_DoubleSynth(), verifiers=(ver_mut,))
        .compile_blueprint(bp)
        .units["u1"]
    )
    assert u_mut.substantive_verified is True


@pytest.mark.asyncio
async def test_cu_r02_r11_mm035_production_wiring() -> None:
    """CU-R02/R11/MM-035: owner-only edge & malformed scope fail closed; KernelServices binds bus; future wall event pruned."""
    import time as _t

    from hbllm.hcir.graph import HCIREdge, HCIREdgeType
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.reasoning.operators.base import is_edge_visible
    from hbllm.perception.perception_fuser import PerceptionEvent

    e_owner = HCIREdge(
        id="e_own",
        sources=["a"],
        targets=["b"],
        edge_type=HCIREdgeType.SUPPORTS,
        properties={"owner_principal_id": "alice"},
    )
    assert is_edge_visible(e_owner, Scope(tenant_id="t1"), principal_id="bob") is False
    assert is_edge_visible(e_owner, Scope(tenant_id="t1"), principal_id="alice") is True

    e_bad_scope = HCIREdge(
        id="e_bad",
        sources=["a"],
        targets=["b"],
        edge_type=HCIREdgeType.SUPPORTS,
        properties={"scope": "not-a-dict"},
    )
    assert is_edge_visible(e_bad_scope, Scope(tenant_id="t1"), principal_id="alice") is False

    ws = HCIRWorkspaceState(tenant_id="t_kbus")
    eb_secret = "cu_r11_test_event_bus_secret"
    services = KernelServices.create_default(workspace=ws, event_bus_authority_token=eb_secret)
    with pytest.raises(PermissionError):
        services.event_bus.issue_admin_grant(principal_id="rogue", reason="bypass")
    with pytest.raises(PermissionError):
        services.issue_event_bus_admin_grant(principal_id="rogue", reason="missing_token")
    with pytest.raises(PermissionError):
        services.issue_event_bus_admin_grant(
            principal_id="rogue", reason="bad_token", authority_token="wrong"
        )
    g = services.issue_event_bus_admin_grant(
        principal_id="kernel_ops", reason="audit", authority_token=eb_secret
    )
    assert g.principal_id == "kernel_ops"

    fuser = PerceptionFuser(window_seconds=2.0)
    fuser._window.append(
        PerceptionEvent(
            modality="audio",
            content="future_pin",
            timestamp=_t.time() + 999999.0,
            clock_domain="wall_utc",
            received_mono=_t.monotonic() - 10.0,
        )
    )
    fuser._prune_window()
    assert len(fuser._window) == 0


def test_eb3f9f46_section3_residuals_oracle_idempotency_acl_voice_and_kbus(
    tmp_path: Path,
) -> None:
    """Guard all five Section 3 residuals from the eb3f9f46 re-audit."""
    import asyncio
    from types import SimpleNamespace

    from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
    from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.kernel.transaction_manager import TransactionManager
    from hbllm.hcir.planning.output_compiler import IndependentExecutionVerifier
    from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
    from hbllm.network.messages import Message, MessageType
    from hbllm.perception.voice_stream_bridge import VoiceStreamBridge
    from hbllm.serving.large_io_service import LargeIOService

    # 1. CU-R12: legacy test_code= cannot spoof host_independent_oracle
    with pytest.raises(ValueError, match="approved substantive"):
        IndependentExecutionVerifier(
            verifier_id="cu_r12_spoof_test",
            test_code="def test_x(): pass\n",
            oracle_kind="host_independent_oracle",
        )
    legacy_v = IndependentExecutionVerifier(
        verifier_id="cu_r12_legacy_test",
        test_code="def test_x(): pass\n",
        oracle_kind="custom_spoof_label",
    )
    assert legacy_v._oracle_kind == "legacy_single_interpreter_structural"

    # 2. CU-R04: upgrade-safe lookup finds legacy oai_chat:<session> completed/unknown rows
    idem_store = TaskIdempotencyStore(tmp_path / "idem_upgrade.db")
    st, _ = idem_store.reserve_or_get(
        tenant_id="t_upg",
        site_scope="oai_chat:sess_old",
        run_id="idem-1",
        payload_digest="dig-1",
        principal_id="alice",
        actor_ref="alice",
    )
    assert st == "reserved"
    assert idem_store.complete(
        tenant_id="t_upg",
        site_scope="oai_chat:sess_old",
        run_id="idem-1",
        payload_digest="dig-1",
        response={"ok": True, "source": "legacy"},
        principal_id="alice",
        actor_ref="alice",
    )
    st_replay, cached = idem_store.reserve_or_get(
        tenant_id="t_upg",
        site_scope="oai_chat",
        run_id="idem-1",
        payload_digest="dig-1",
        principal_id="alice",
        actor_ref="alice",
        legacy_scope_prefix="oai_chat",
    )
    assert st_replay == "completed"
    assert cached == {"ok": True, "source": "legacy"}
    st_forb, _ = idem_store.reserve_or_get(
        tenant_id="t_upg",
        site_scope="oai_chat",
        run_id="idem-1",
        payload_digest="dig-1",
        principal_id="bob",
        actor_ref="bob",
        legacy_scope_prefix="oai_chat",
    )
    assert st_forb == "forbidden"
    st_conf, _ = idem_store.reserve_or_get(
        tenant_id="t_upg",
        site_scope="oai_chat",
        run_id="idem-1",
        payload_digest="dig-different",
        principal_id="alice",
        actor_ref="alice",
        legacy_scope_prefix="oai_chat",
    )
    assert st_conf == "conflict"

    # 3. CU-R04 / CU-005: query_collection & list_collection_documents enforce principal ACL
    lio = LargeIOService(
        rehydrate_on_boot=False,
        db_path=str(tmp_path / "doc_owners.db"),
    )
    try:
        lio.ingest_collection_document(
            tenant_id="t_acl",
            project_id="p_shared",
            collection_id="c_shared",
            doc_id="alice_secret",
            content="# Secret\nAlice API launch code is ORION-9988.\n",
            principal_id="alice",
            approval_status="approved",
        )
        alice_docs = lio.list_collection_documents(
            tenant_id="t_acl",
            project_id="p_shared",
            collection_id="c_shared",
            principal_id="alice",
        )
        bob_docs = lio.list_collection_documents(
            tenant_id="t_acl",
            project_id="p_shared",
            collection_id="c_shared",
            principal_id="bob",
        )
        assert [d["doc_id"] for d in alice_docs] == ["alice_secret"]
        assert bob_docs == []

        bob_res = asyncio.run(
            lio.query_collection(
                tenant_id="t_acl",
                project_id="p_shared",
                collection_id="c_shared",
                query="ORION-9988",
                principal_id="bob",
            )
        )
        assert bob_res["abstained"] is True
        assert bob_res["evidence"] == []
        assert "ORION-9988" not in bob_res["answer"]

        alice_res = asyncio.run(
            lio.query_collection(
                tenant_id="t_acl",
                project_id="p_shared",
                collection_id="c_shared",
                query="ORION-9988",
                principal_id="alice",
            )
        )
        assert alice_res["abstained"] is False
        assert len(alice_res["evidence"]) >= 1
    finally:
        lio.close()

    # 4. MM-032: VoiceStreamBridge late-fragment rejection, concurrent-end race & per-turn state
    published: list[tuple[str, Message]] = []

    class _FakeBus:
        async def subscribe(self, topic: str, handler: Any) -> None:
            del topic, handler

        async def publish(self, topic: str, msg: Message) -> None:
            await asyncio.sleep(0)
            published.append((topic, msg))

    bridge = VoiceStreamBridge()
    bridge.bus = _FakeBus()  # type: ignore[assignment]

    async def _run_voice() -> None:
        await bridge.on_fragment(
            SimpleNamespace(
                text="Turn one starts now. ",
                session_id="s1",
                tenant_id="t1",
                principal_id="u1",
                turn_id="turn_1",
                event_id="e1",
            )
        )
        await bridge.on_fragment(
            SimpleNamespace(
                text="Turn two stays active here. ",
                session_id="s1",
                tenant_id="t1",
                principal_id="u1",
                turn_id="turn_2",
                event_id="e2",
            )
        )
        end_msg = Message(
            type=MessageType.EVENT,
            source_node_id="expr",
            tenant_id="t1",
            session_id="s1",
            topic="sensory.stream.end",
            payload={"principal_id": "u1", "turn_id": "turn_1"},
        )
        await asyncio.gather(bridge._on_stream_end(end_msg), bridge._on_stream_end(end_msg))
        finals_t1 = [
            m
            for t, m in published
            if t == "sensory.audio.out.stream"
            and m.payload.get("turn_id") == "turn_1"
            and m.payload.get("is_final")
        ]
        assert len(finals_t1) == 1
        # Turn 2 must still be active after turn 1 ended
        assert bridge.is_active("s1", tenant_id="t1", principal_id="u1") is True
        # Late fragment for terminated turn_1 must be dropped
        before = len(published)
        await bridge.on_fragment(
            SimpleNamespace(
                text="This late fragment must be ignored completely.",
                session_id="s1",
                tenant_id="t1",
                principal_id="u1",
                turn_id="turn_1",
                event_id="e_late",
            )
        )
        assert len(published) == before

    asyncio.run(_run_voice())

    # 5. CU-R11: direct KernelServices(...) binds default event_bus fail-closed
    ws_direct = HCIRWorkspaceState(tenant_id="t_direct")
    tx_direct = TransactionManager(ws_direct)
    svc_direct = KernelServices(
        workspace=ws_direct,
        transaction_manager=tx_direct,
        capability_resolver=CapabilityResolver(),
        scheduler=KernelInstructionScheduler(),
    )
    with pytest.raises(PermissionError):
        svc_direct.event_bus.issue_admin_grant(principal_id="rogue", reason="unbound")
    with pytest.raises(PermissionError):
        svc_direct.issue_event_bus_admin_grant(principal_id="rogue", reason="no_proof")


def test_dc1f77d4_pillow_guard_prereasoning_acl_wholepath_and_ambiguous_legacy(
    tmp_path: Path,
) -> None:
    """Verify Pillow CVE-2026-137940 mitigation, pre-reasoning ACL invariance, whole-path safety & ambiguous legacy idempotency."""
    import asyncio
    import io

    from PIL import Image

    from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
    from hbllm.hcir.grounding.actions.renderers import KinematicRenderer
    from hbllm.hcir.grounding.contracts.actions import SymbolicActionIntent
    from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
    from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
    from hbllm.perception.safe_image import safe_open_image_bytes
    from hbllm.serving.large_io_service import LargeIOService

    # 1. Pillow CVE-2026-137940: zero ImageMath usage + reject untrusted TIFF/mode-'I'
    root = Path(__file__).resolve().parents[3]
    for folder in (root / "hbllm", root / "plugins"):
        if not folder.exists():
            continue
        for py in folder.rglob("*.py"):
            txt = py.read_text(encoding="utf-8", errors="ignore")
            assert "ImageMath" not in txt, f"Unexpected ImageMath usage in {py}"
    png_buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(png_buf, format="PNG")
    ok_img = safe_open_image_bytes(png_buf.getvalue(), convert_mode="RGB")
    assert ok_img.size == (8, 8)
    tiff_buf = io.BytesIO()
    timg = Image.new("I", (2, 2))
    timg.putpixel((0, 0), -2147483648)
    timg.save(tiff_buf, format="TIFF")
    with pytest.raises(ValueError, match="TIFF"):
        safe_open_image_bytes(tiff_buf.getvalue())
    with pytest.raises(ValueError, match="max_pixels"):
        safe_open_image_bytes(png_buf.getvalue(), max_pixels=16)

    # 2. Whole-path forbidden_regions + bounded trajectory waypoints
    kin = KinematicRenderer()
    kin_intent = SymbolicActionIntent(
        intent_id="intent_wp_1",
        action_type="MOVE",
        target_ref=GroundedEntityRef("e_goal"),
        parameters={"speed": 1.0},
    )
    with pytest.raises(ValueError, match="MAX_STEP_DISTANCE"):
        kin.render(kin_intent, {"current_position": (0.0, 0.0), "target_position": (50_000.0, 0.0)})
    with pytest.raises(ValueError, match="positive"):
        kin.render(
            SymbolicActionIntent(
                intent_id="intent_neg",
                action_type="MOVE",
                target_ref=GroundedEntityRef("e_goal"),
                parameters={"speed": -1.0},
            ),
            {"current_position": (0.0, 0.0), "target_position": (2.0, 0.0)},
        )
    payload_cross = kin.render(
        kin_intent,
        {"current_position": (0.0, 0.0), "target_position": (10.0, 0.0)},
    )
    assert len(payload_cross.payload_data["trajectory_waypoints"]) <= 256
    gw = ActionValidationGateway(max_velocity=5.0)
    val_cross = gw.validate_action(
        kin_intent,
        payload_cross,
        {
            "tracked_entities": {"e_goal": {"confidence": 0.95, "position": (10.0, 0.0)}},
            "forbidden_regions": [{"x": (4.0, 6.0), "y": (-1.0, 1.0)}],
        },
    )
    assert val_cross.is_authorized is False
    assert any("forbidden" in r.lower() for r in val_cross.rejection_reasons)

    # 3. Pre-reasoning Evidence Collection ACL invariance (overlap + conflicting private docs)
    lio = LargeIOService(rehydrate_on_boot=False, db_path=str(tmp_path / "acl_pre.db"))
    try:
        lio.ingest_collection_document(
            tenant_id="t_pre",
            project_id="p1",
            collection_id="c1",
            doc_id="alice_policy",
            content="# Auth Policy\nJWT token TTL MUST be 15 minutes.\n",
            principal_id="alice",
            approval_status="approved",
        )
        alice_before = asyncio.run(
            lio.query_collection(
                tenant_id="t_pre",
                project_id="p1",
                collection_id="c1",
                query="JWT token TTL minutes",
                mode="global_audit",
                principal_id="alice",
                require_principal=True,
            )
        )
        # Bob ingests overlapping conflicting private doc
        lio.ingest_collection_document(
            tenant_id="t_pre",
            project_id="p1",
            collection_id="c1",
            doc_id="bob_secret_a",
            content="# Auth Policy\nJWT token TTL MUST be 60 minutes. Secret BOBSKEY-1.\n",
            principal_id="bob",
            approval_status="approved",
        )
        lio.ingest_collection_document(
            tenant_id="t_pre",
            project_id="p1",
            collection_id="c1",
            doc_id="bob_secret_b",
            content="# Gateway Config\nJWT token TTL MUST be 120 minutes. Secret BOBSKEY-2.\n",
            principal_id="bob",
            approval_status="approved",
        )
        alice_after = asyncio.run(
            lio.query_collection(
                tenant_id="t_pre",
                project_id="p1",
                collection_id="c1",
                query="JWT token TTL minutes",
                mode="global_audit",
                principal_id="alice",
                require_principal=True,
            )
        )
        assert alice_after["evidence"] == alice_before["evidence"]
        assert alice_after["conflicts"] == alice_before["conflicts"]
        assert alice_after["confidence"] == alice_before["confidence"]
        assert (
            alice_after["metrics"]["total_partitions"]
            == alice_before["metrics"]["total_partitions"]
        )
        assert "BOBSKEY" not in alice_after["answer"]

        bob_conflicts = lio.list_collection_conflicts(
            tenant_id="t_pre",
            project_id="p1",
            collection_id="c1",
            principal_id="bob",
            require_principal=True,
        )
        assert len(bob_conflicts) >= 1
        with pytest.raises(PermissionError):
            lio.get_known_conflict(
                tenant_id="t_pre",
                conflict_id=bob_conflicts[0]["conflict_id"],
                principal_id="alice",
                require_principal=True,
            )
        with pytest.raises(PermissionError):
            lio.get_execution_record(
                tenant_id="t_pre",
                execution_id=alice_before["execution_id"],
                principal_id="bob",
                require_principal=True,
            )
        with pytest.raises(PermissionError):
            asyncio.run(
                lio.query_collection(
                    tenant_id="t_pre",
                    project_id="p1",
                    collection_id="c1",
                    query="JWT",
                    principal_id="",
                    require_principal=True,
                )
            )
        # Intentional public share readable by alice, then purged by forget
        lio.ingest_collection_document(
            tenant_id="t_pre",
            project_id="p1",
            collection_id="c1",
            doc_id="shared_handbook",
            content="# Shared\nShared calibration factor is 42 ohms.\n",
            principal_id="bob",
            visibility="public",
            approval_status="approved",
        )
        alice_pub = asyncio.run(
            lio.query_collection(
                tenant_id="t_pre",
                project_id="p1",
                collection_id="c1",
                query="calibration factor ohms",
                principal_id="alice",
                require_principal=True,
            )
        )
        assert "42 ohms" in alice_pub["answer"]
        assert lio.forget_collection_document(
            tenant_id="t_pre", doc_id="shared_handbook", principal_id="bob", require_principal=True
        )
        with pytest.raises(PermissionError):
            lio.get_execution_record(
                tenant_id="t_pre",
                execution_id=alice_pub["execution_id"],
                principal_id="alice",
                require_principal=True,
            )
    finally:
        lio.close()

    # 4. CU-R04: ambiguous multiple legacy oai_chat:<session> rows fail closed with conflict
    idem = TaskIdempotencyStore(tmp_path / "ambig_legacy.db")
    for s_id in ("sess_1", "sess_2"):
        st, _ = idem.reserve_or_get(
            tenant_id="t_amb",
            site_scope=f"oai_chat:{s_id}",
            run_id="dup-key",
            payload_digest="dig-a",
            principal_id="alice",
            actor_ref="alice",
        )
        assert st == "reserved"
    ambig_state, ambig_payload = idem.reserve_or_get(
        tenant_id="t_amb",
        site_scope="oai_chat",
        run_id="dup-key",
        payload_digest="dig-a",
        principal_id="alice",
        actor_ref="alice",
        legacy_scope_prefix="oai_chat",
    )
    assert ambig_state == "conflict" and ambig_payload is None


def test_e479e6b4_safe_image_concurrency_and_evidence_lifecycle_atomicity(
    tmp_path: Path,
) -> None:
    """Verify safe_image thread-safety/symlink/multiframe guards & evidence immutability/revocation/tombstone replay."""
    import asyncio
    import concurrent.futures
    import io

    from PIL import Image

    from hbllm.perception.safe_image import safe_open_image_bytes, safe_open_image_path
    from hbllm.serving.large_io_service import LargeIOService

    # 1. safe_image: concurrent decodes preserve global MAX_IMAGE_PIXELS, block symlinks & animated GIF
    orig_limit = Image.MAX_IMAGE_PIXELS
    png_buf = io.BytesIO()
    Image.new("RGB", (6, 6), color=(1, 2, 3)).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(safe_open_image_bytes, png_bytes, max_pixels=100 + i) for i in range(8)]
        for f in futs:
            assert f.result().size == (6, 6)
    assert Image.MAX_IMAGE_PIXELS == orig_limit

    real_img = tmp_path / "real.png"
    real_img.write_bytes(png_bytes)
    link_img = tmp_path / "link.png"
    link_img.symlink_to(real_img)
    with pytest.raises(ValueError, match="symlink"):
        safe_open_image_path(link_img)
    with pytest.raises(ValueError, match="max_bytes"):
        safe_open_image_path(real_img, max_bytes=4)

    gif_buf = io.BytesIO()
    f1 = Image.new("RGB", (4, 4), color=(255, 0, 0))
    f2 = Image.new("RGB", (4, 4), color=(0, 255, 0))
    f1.save(gif_buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    with pytest.raises(ValueError, match="max_frames"):
        safe_open_image_bytes(gif_buf.getvalue(), max_frames=1)

    # 2. Evidence lifecycle atomicity: rejected immutable ingest leaves visibility private; revoke & legacy fail closed
    lio = LargeIOService(rehydrate_on_boot=False, db_path=str(tmp_path / "ev_atomic.db"))
    try:
        lio.ingest_collection_document(
            tenant_id="t_ev",
            project_id="p1",
            collection_id="c1",
            doc_id="imm_priv",
            content="# Policy\nPrivate key TTL is 10 minutes.\n",
            principal_id="alice",
            visibility="private",
            approval_status="approved",
        )
        # Attempt overwrite of immutable doc with visibility="public" -> MUST reject with ZERO visibility side effect!
        with pytest.raises(ValueError, match="immutable"):
            lio.ingest_collection_document(
                tenant_id="t_ev",
                project_id="p1",
                collection_id="c1",
                doc_id="imm_priv",
                content="# Policy\nChanged TTL.\n",
                principal_id="alice",
                visibility="public",
                approval_status="approved",
            )
        bob_after_rej = asyncio.run(
            lio.query_collection(
                tenant_id="t_ev",
                project_id="p1",
                collection_id="c1",
                query="Private key TTL",
                principal_id="bob",
                require_principal=True,
            )
        )
        assert bob_after_rej["abstained"] is True

        # Public share -> Bob reads -> Alice revokes -> Bob denied both query AND replay!
        lio.ingest_collection_document(
            tenant_id="t_ev",
            project_id="p1",
            collection_id="c1",
            doc_id="shared_rev",
            content="# Shared\nShared voltage limit is 24 volts.\n",
            principal_id="alice",
            visibility="public",
            approval_status="approved",
        )
        bob_pub = asyncio.run(
            lio.query_collection(
                tenant_id="t_ev",
                project_id="p1",
                collection_id="c1",
                query="voltage limit volts",
                principal_id="bob",
                require_principal=True,
            )
        )
        assert "24 volts" in bob_pub["answer"]
        assert lio.revoke_public_visibility(
            tenant_id="t_ev", doc_id="shared_rev", principal_id="alice"
        )
        with pytest.raises(PermissionError):
            lio.get_execution_record(
                tenant_id="t_ev",
                execution_id=bob_pub["execution_id"],
                principal_id="bob",
                require_principal=True,
            )

        # Legacy ownerless execution record denied when replayed by a principal
        lio.audit_store.save_execution(
            "t_ev",
            "exec_legacy_ownerless",
            "p1",
            "c1",
            "legacy query",
            "local",
            1.0,
            {"execution_id": "exec_legacy_ownerless", "project_id": "p1", "evidence": []},
        )
        with pytest.raises(PermissionError, match="Legacy unowned"):
            lio.get_execution_record(
                tenant_id="t_ev",
                execution_id="exec_legacy_ownerless",
                principal_id="alice",
                require_principal=True,
            )

        # Delete + re-ingest draft doc with new content invalidates old execution replay
        lio.ingest_collection_document(
            tenant_id="t_ev",
            project_id="p1",
            collection_id="c1",
            doc_id="draft_rev",
            content="# Draft\nInitial draft setpoint is 50 psi.\n",
            principal_id="alice",
            approval_status="draft",
        )
        alice_old = asyncio.run(
            lio.query_collection(
                tenant_id="t_ev",
                project_id="p1",
                collection_id="c1",
                query="draft setpoint psi",
                principal_id="alice",
                require_principal=True,
            )
        )
        lio.ingest_collection_document(
            tenant_id="t_ev",
            project_id="p1",
            collection_id="c1",
            doc_id="draft_rev",
            content="# Draft\nUpdated draft setpoint is 75 psi.\n",
            principal_id="alice",
            approval_status="draft",
        )
        with pytest.raises(PermissionError, match="revision/content changed"):
            lio.get_execution_record(
                tenant_id="t_ev",
                execution_id=alice_old["execution_id"],
                principal_id="alice",
                require_principal=True,
            )
    finally:
        lio.close()


def test_safe_image_no_raw_pil_open_outside_guard() -> None:
    """Static AST invariant: zero direct Image.open calls outside hbllm/perception/safe_image.py."""
    import ast

    repo_root = Path(__file__).resolve().parents[3]
    allowed = repo_root / "hbllm" / "perception" / "safe_image.py"
    violations: list[str] = []
    for base in (repo_root / "hbllm", repo_root / "plugins"):
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            if py_file == allowed:
                continue
            src = py_file.read_text(encoding="utf-8")
            if ".open(" not in src or ("Image" not in src and "PILImage" not in src):
                continue
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "open"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ("Image", "PILImage")
                ):
                    violations.append(f"{py_file.relative_to(repo_root)}:{node.lineno}")
    assert violations == [], f"Raw Image.open call(s) outside safe_image.py: {violations}"


def test_bridge_interleaved_ambiguity_and_motor_outcome_guards() -> None:
    """Interleaved DISPATCHED records refuse ambiguous fallback; unknown/denied feedback fails closed."""
    from hbllm.drivers.base import DriverAction, DriverFeedback
    from hbllm.drivers.motor_authorization import report_motor_execution_outcome
    from hbllm.hcir.grounding.contracts.actions import (
        ActionExecutionRecord,
        SymbolicActionIntent,
    )
    from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState
    from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
    from hbllm.hcir.world.grounding.bridge import CorticalGroundingBridge

    bridge = CorticalGroundingBridge()
    i1 = SymbolicActionIntent(
        intent_id="int_1", action_type="noop", target_ref=GroundedEntityRef("e_a")
    )
    i2 = SymbolicActionIntent(
        intent_id="int_2", action_type="noop", target_ref=GroundedEntityRef("e_b")
    )
    r1 = ActionExecutionRecord(
        intent_id="int_1",
        payload_id="p_1",
        state=ActionLifecycleState.DISPATCHED,
        validation_id="v_1",
        execution_channel="noop_channel",
    )
    r2 = ActionExecutionRecord(
        intent_id="int_2",
        payload_id="p_2",
        state=ActionLifecycleState.DISPATCHED,
        validation_id="v_2",
        execution_channel="noop_channel",
    )
    bridge.state.pending_intents = {"int_1": i1, "int_2": i2}
    bridge.state.pending_execution_records = {"int_1": r1, "int_2": r2}
    bridge.state.last_dispatched_intent = i2
    bridge.state.last_execution_record = r2

    # Ambiguous without intent_id -> refuses fallback to last_execution_record
    assert bridge.verify_post_action_outcome({"success": True}) is None

    # Explicit unknown/denied driver_feedback forces FAILED even if success=True
    denied_fb = DriverFeedback(
        success=True, info={"driver_dispatched": False, "operation_state": "denied"}
    )
    res_denied = bridge.verify_post_action_outcome(
        {"success": True}, driver_feedback=denied_fb, intent_id="int_1"
    )
    assert res_denied is not None and res_denied.state == ActionLifecycleState.FAILED

    # report_motor_execution_outcome rejects unknown/denied and returns typed record on valid dispatch
    act2 = DriverAction(
        action_id="noop", semantic_intent="noop", parameters={}, authorization_token=r2
    )
    assert (
        report_motor_execution_outcome(
            act2,
            DriverFeedback(
                success=True, info={"driver_dispatched": True, "operation_state": "unknown"}
            ),
            bridge=bridge,
        )
        is None
    )
    reported = report_motor_execution_outcome(
        act2,
        DriverFeedback(
            success=True, info={"driver_dispatched": True, "operation_state": "reported"}
        ),
        bridge=bridge,
    )
    assert reported is not None and reported.state == ActionLifecycleState.EXECUTION_REPORTED


def test_large_io_forget_tombstone_survives_reload(tmp_path: Path) -> None:
    """Atomic forget tombstone persists across LargeIOService reload and blocks replay/conflict."""
    import asyncio

    from hbllm.serving.large_io_service import LargeIOService

    db_path = str(tmp_path / "tombstone_reload.db")
    lio1 = LargeIOService(rehydrate_on_boot=False, db_path=db_path)
    try:
        lio1.ingest_collection_document(
            tenant_id="t_tb",
            project_id="p1",
            collection_id="c1",
            doc_id="doc_a",
            content="# Alpha\nCooling valve setpoint is 12 bar.\n",
            principal_id="alice",
            approval_status="approved",
        )
        lio1.ingest_collection_document(
            tenant_id="t_tb",
            project_id="p1",
            collection_id="c1",
            doc_id="doc_b",
            content="# Beta\nCooling valve setpoint is 18 bar.\n",
            principal_id="alice",
            approval_status="approved",
        )
        q_res = asyncio.run(
            lio1.query_collection(
                tenant_id="t_tb",
                project_id="p1",
                collection_id="c1",
                query="Cooling valve setpoint bar",
                principal_id="alice",
                require_principal=True,
            )
        )
        conflicts = lio1.list_collection_conflicts(
            tenant_id="t_tb",
            project_id="p1",
            collection_id="c1",
            principal_id="alice",
            require_principal=True,
        )
        assert lio1.forget_collection_document(
            tenant_id="t_tb", doc_id="doc_a", principal_id="alice", require_principal=True
        )
    finally:
        lio1.close()

    lio2 = LargeIOService(rehydrate_on_boot=False, db_path=db_path)
    try:
        assert ("t_tb", "doc_a") in lio2._doc_tombstones
        with pytest.raises(PermissionError):
            lio2.get_execution_record(
                tenant_id="t_tb",
                execution_id=q_res["execution_id"],
                principal_id="alice",
                require_principal=True,
            )
        if conflicts:
            with pytest.raises(PermissionError):
                lio2.get_known_conflict(
                    tenant_id="t_tb",
                    conflict_id=conflicts[0]["conflict_id"],
                    principal_id="alice",
                    require_principal=True,
                )
    finally:
        lio2.close()


def test_executive_runtime_recover_incomplete_consolidations() -> None:
    """ExecutiveRuntime.recover_incomplete_consolidations rolls back orphan intent batches."""
    from hbllm.hcir.cognitive_journal import CognitiveEvent, CognitiveJournal
    from hbllm.hcir.kernel.executive_runtime import (
        ExecutiveRuntime,
        _canonical_entity_digest,
    )
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.nodes import ConceptNode
    from hbllm.hcir.semantic_normalizer import CognitiveEventKind
    from hbllm.hcir.stores import InMemoryEventStore
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.hcir.workspace import HCIRWorkspaceState

    ws = HCIRWorkspaceState(tenant_id="default")
    journal = CognitiveJournal(InMemoryEventStore())
    services = KernelServices.create_default(workspace=ws)
    services.cognitive_journal = journal
    runtime = ExecutiveRuntime(services)

    added = ConceptNode(
        id="orphan_cons_node_1",
        label="orphan",
        definition="left behind by crashed consolidation",
        domain="cognitive_maintenance",
        scope=Scope(tenant_id="default"),
    )
    tx = ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=added.id,
                node_data=added.model_dump(),
            )
        ],
        author="offline_consolidation",
    )
    assert tx.is_committed

    journal.record(
        CognitiveEvent(
            kind=CognitiveEventKind.COGNITIVE_STATE_CHANGED,
            author="offline_consolidation",
            data={
                "event": "offline_consolidation_intent",
                "consolidation_run_id": "cons_crash_01",
                "pre_snapshot_digest": "",
                "batches_total": 1,
                "op_count": 1,
            },
        )
    )
    journal.record(
        CognitiveEvent(
            kind=CognitiveEventKind.COGNITIVE_STATE_CHANGED,
            author="offline_consolidation",
            data={
                "event": "offline_consolidation_batch_committed",
                "consolidation_run_id": "cons_crash_01",
                "tx_id": tx.id,
                "added_node_ids": [added.id],
                "added_edge_ids": [],
                "prev_nodes": {},
                "prev_edges": {},
                "post_node_digests": {added.id: _canonical_entity_digest(added)},
                "post_edge_digests": {},
            },
        )
    )

    recovered = runtime.recover_incomplete_consolidations()
    assert recovered == ["cons_crash_01"]
    assert ws.get_node(added.id) is None
    events = [ev.data.get("event") for ev in journal.replay(from_seq=0)]
    assert "offline_consolidation_recovered" in events
    # Idempotent on subsequent calls
    assert runtime.recover_incomplete_consolidations() == []


def test_d4fe5dc5_failed_mutable_doc_replacement_preserves_old_doc_and_tombstone_blocks_reingest(
    tmp_path: Path,
) -> None:
    """P0 #2 (d4fe5dc5): invalid replacement leaves prior doc/visibility/index untouched; tombstone blocks reuse."""
    import asyncio

    from hbllm.serving.large_io_service import LargeIOService

    lio = LargeIOService(rehydrate_on_boot=False, db_path=str(tmp_path / "mut_replace.db"))
    try:
        orig = lio.ingest_collection_document(
            tenant_id="t_rep",
            project_id="p1",
            collection_id="c1",
            doc_id="mut_doc",
            content="# Draft\nInitial setpoint is 10 bar.\n",
            revision_id="rev-1",
            principal_id="alice",
            visibility="private",
            approval_status="draft",
        )
        orig_hash = orig["content_hash"]

        # 1. Invalid approval_status with visibility="public" MUST fail before any mutation
        with pytest.raises(ValueError):
            lio.ingest_collection_document(
                tenant_id="t_rep",
                project_id="p1",
                collection_id="c1",
                doc_id="mut_doc",
                content="# Draft\nChanged setpoint is 99 bar.\n",
                revision_id="rev-2",
                principal_id="alice",
                visibility="public",
                approval_status="bogus_status",
            )
        # 2. Invalid visibility MUST fail before any mutation
        with pytest.raises(ValueError, match="Unsupported visibility"):
            lio.ingest_collection_document(
                tenant_id="t_rep",
                project_id="p1",
                collection_id="c1",
                doc_id="mut_doc",
                content="# Draft\nChanged setpoint is 99 bar.\n",
                revision_id="rev-2",
                principal_id="alice",
                visibility="world",
                approval_status="draft",
            )
        # 3. Empty content with visibility="public" MUST fail before any mutation
        with pytest.raises(ValueError, match="non-empty"):
            lio.ingest_collection_document(
                tenant_id="t_rep",
                project_id="p1",
                collection_id="c1",
                doc_id="mut_doc",
                content="   ",
                revision_id="rev-2",
                principal_id="alice",
                visibility="public",
                approval_status="draft",
            )

        # Verify old manifest, content hash, revision, index search, and private visibility intact
        manifest = lio.span_store.get_document_manifest("t_rep", "mut_doc")
        assert manifest is not None
        assert manifest.revision_id == "rev-1"
        assert manifest.content_hash == orig_hash
        alice_q = asyncio.run(
            lio.query_collection(
                tenant_id="t_rep",
                project_id="p1",
                collection_id="c1",
                query="setpoint bar",
                principal_id="alice",
                require_principal=True,
            )
        )
        assert "10 bar" in alice_q["answer"]
        bob_q = asyncio.run(
            lio.query_collection(
                tenant_id="t_rep",
                project_id="p1",
                collection_id="c1",
                query="setpoint bar",
                principal_id="bob",
                require_principal=True,
            )
        )
        assert bob_q["abstained"] is True

        # 4. Forgotten doc_id cannot be silently reused
        assert lio.forget_collection_document(
            tenant_id="t_rep", doc_id="mut_doc", principal_id="alice", require_principal=True
        )
        with pytest.raises(ValueError, match="previously forgotten"):
            lio.ingest_collection_document(
                tenant_id="t_rep",
                project_id="p1",
                collection_id="c1",
                doc_id="mut_doc",
                content="# New\nFresh setpoint 50 bar.\n",
                principal_id="alice",
                approval_status="draft",
            )
    finally:
        lio.close()


def test_d4fe5dc5_recovery_quarantines_uncertain_consolidation_without_losing_run() -> None:
    """P0 #3 (d4fe5dc5): uncertain/intent-only run is quarantined, never dropped or global-rolled back."""
    from hbllm.hcir.cognitive_journal import CognitiveEvent, CognitiveJournal
    from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.semantic_normalizer import CognitiveEventKind
    from hbllm.hcir.stores import InMemoryEventStore
    from hbllm.hcir.workspace import HCIRWorkspaceState

    ws = HCIRWorkspaceState(tenant_id="default")
    rollback_calls: list[str] = []

    def _fake_rollback(digest: str) -> bool:
        rollback_calls.append(digest)
        return False

    ws.rollback_to_snapshot = _fake_rollback  # type: ignore[method-assign]

    journal = CognitiveJournal(InMemoryEventStore())
    services = KernelServices.create_default(workspace=ws)
    services.cognitive_journal = journal
    runtime = ExecutiveRuntime(services)

    journal.record(
        CognitiveEvent(
            kind=CognitiveEventKind.COGNITIVE_STATE_CHANGED,
            author="offline_consolidation",
            data={
                "event": "offline_consolidation_intent",
                "consolidation_run_id": "cons_uncertain_01",
                "pre_snapshot_digest": "snap_abc",
                "batches_total": 1,
                "op_count": 2,
            },
        )
    )
    journal.record(
        CognitiveEvent(
            kind=CognitiveEventKind.COGNITIVE_STATE_CHANGED,
            author="offline_consolidation",
            data={
                "event": "offline_consolidation_batch_intent",
                "consolidation_run_id": "cons_uncertain_01",
                "batch_index": 0,
                "added_node_ids": ["n_maybe"],
                "added_edge_ids": [],
                "prev_nodes": {},
                "prev_edges": {},
            },
        )
    )
    journal.record(
        CognitiveEvent(
            kind=CognitiveEventKind.COGNITIVE_STATE_CHANGED,
            author="offline_consolidation",
            data={
                "event": "offline_consolidation_batch_uncertain",
                "consolidation_run_id": "cons_uncertain_01",
                "batch_index": 0,
                "added_node_ids": ["n_maybe"],
                "added_edge_ids": [],
                "prev_nodes": {},
                "prev_edges": {},
                "uncertain": True,
            },
        )
    )

    # First scan: NOT returned as recovered, NO global rollback, quarantined event emitted
    assert runtime.recover_incomplete_consolidations() == []
    assert rollback_calls == []
    evs1 = [
        ev.data
        for ev in journal.replay(from_seq=0)
        if ev.data.get("consolidation_run_id") == "cons_uncertain_01"
    ]
    assert not any(d.get("event") == "offline_consolidation_recovered" for d in evs1)
    q1 = [d for d in evs1 if d.get("event") == "offline_consolidation_quarantined"]
    assert (
        len(q1) == 1 and q1[0]["reconciled"] is False and q1[0]["requires_reconciliation"] is True
    )

    # Second scan: STILL unresolved (not recovered), and quarantine event is idempotent (no dup log growth)
    assert runtime.recover_incomplete_consolidations() == []
    evs2 = [
        ev.data
        for ev in journal.replay(from_seq=0)
        if ev.data.get("event") == "offline_consolidation_quarantined"
        and ev.data.get("consolidation_run_id") == "cons_uncertain_01"
    ]
    assert len(evs2) == 1


def test_6134c865_late_replace_rollback_full_replay_reauth_and_zero_effect_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0 #1/#2 + recovery follow-up (6134c865): restore on late failure, block revoked reasoning_paths, no quarantine on zero-effect rejection."""
    import asyncio

    import hbllm.serving.large_io_service as lio_mod
    from hbllm.hcir.cognitive_journal import CognitiveEvent, CognitiveJournal
    from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.semantic_normalizer import CognitiveEventKind
    from hbllm.hcir.stores import InMemoryEventStore
    from hbllm.hcir.workspace import HCIRWorkspaceState

    # 1. Late replacement failure restores prior live revision, content, and private visibility
    lio = lio_mod.LargeIOService(rehydrate_on_boot=False, db_path=str(tmp_path / "late_rep.db"))
    try:
        orig = lio.ingest_collection_document(
            tenant_id="t_late",
            project_id="p1",
            collection_id="c1",
            doc_id="draft_late",
            content="# Alpha\nOriginal pressure limit is 14 bar.\n",
            revision_id="rev-1",
            principal_id="alice",
            visibility="private",
            approval_status="draft",
        )
        orig_hash = orig["content_hash"]
        real_ingest_text = lio_mod.ingest_text
        fail_once = {"armed": True}

        # 1. Late replacement failure during atomic swap leaves prior revision, content, spans & visibility untouched
        def _flaky_ingest_text(store: Any, content: Any, **kw: Any) -> Any:
            if str(kw.get("doc_id", "")).startswith("__stage_") and fail_once["armed"]:
                fail_once["armed"] = False
                raise OSError("injected late publication failure")
            return real_ingest_text(store, content, **kw)

        monkeypatch.setattr(lio_mod, "ingest_text", _flaky_ingest_text)
        with pytest.raises(OSError, match="injected late publication failure"):
            lio.ingest_collection_document(
                tenant_id="t_late",
                project_id="p1",
                collection_id="c1",
                doc_id="draft_late",
                content="# Alpha\nBroken replacement 99 bar.\n",
                revision_id="rev-2",
                principal_id="alice",
                visibility="public",
                approval_status="draft",
            )
        restored = lio.span_store.get_document_manifest("t_late", "draft_late")
        assert restored is not None
        assert restored.revision_id == "rev-1"
        assert restored.content_hash == orig_hash
        alice_q = asyncio.run(
            lio.query_collection(
                tenant_id="t_late",
                project_id="p1",
                collection_id="c1",
                query="pressure limit bar",
                principal_id="alice",
                require_principal=True,
            )
        )
        assert "14 bar" in alice_q["answer"]
        bob_q = asyncio.run(
            lio.query_collection(
                tenant_id="t_late",
                project_id="p1",
                collection_id="c1",
                query="pressure limit bar",
                principal_id="bob",
                require_principal=True,
            )
        )
        assert bob_q["abstained"] is True

        # 2. Replay rejects revoked graph-only dependency in reasoning_paths & doc_revisions
        lio.audit_store.save_execution(
            "t_late",
            "exec_path_revoked",
            "p1",
            "c1",
            "linked query",
            "local",
            1.0,
            {
                "execution_id": "exec_path_revoked",
                "project_id": "p1",
                "principal_id": "alice",
                "evidence": [{"doc_id": "draft_late"}],
                "reasoning_paths": [
                    [["doc::t_late::draft_late", "link", "doc::t_late::revoked_x"]]
                ],
                "doc_revisions": {
                    "draft_late": {"revision_id": "rev-1", "content_hash": orig_hash},
                    "revoked_x": {"revision_id": "rev-1", "content_hash": "old"},
                },
            },
        )
        with pytest.raises(PermissionError, match="revoked or unauthorized"):
            lio.get_execution_record(
                tenant_id="t_late",
                execution_id="exec_path_revoked",
                principal_id="alice",
                require_principal=True,
            )

        # 2b. Path-only revoked dependency (NOT listed in doc_revisions) MUST also be rejected
        lio.audit_store.save_execution(
            "t_late",
            "exec_path_only_revoked",
            "p1",
            "c1",
            "path only query",
            "local",
            1.0,
            {
                "execution_id": "exec_path_only_revoked",
                "project_id": "p1",
                "principal_id": "alice",
                "evidence": [{"doc_id": "draft_late"}],
                "reasoning_paths": [
                    [["doc::t_late::draft_late", "link", "doc::t_late::revoked_only_path"]]
                ],
                "doc_revisions": {
                    "draft_late": {"revision_id": "rev-1", "content_hash": orig_hash},
                },
            },
        )
        with pytest.raises(PermissionError, match="revoked or unauthorized"):
            lio.get_execution_record(
                tenant_id="t_late",
                execution_id="exec_path_only_revoked",
                principal_id="alice",
                require_principal=True,
            )

        # 2c. Missing doc_revisions snapshot for owned doc fails closed
        lio.audit_store.save_execution(
            "t_late",
            "exec_missing_snap",
            "p1",
            "c1",
            "missing snap query",
            "local",
            1.0,
            {
                "execution_id": "exec_missing_snap",
                "project_id": "p1",
                "principal_id": "alice",
                "evidence": [{"doc_id": "draft_late"}],
                "doc_revisions": {},
            },
        )
        with pytest.raises(PermissionError, match="missing document revision snapshot"):
            lio.get_execution_record(
                tenant_id="t_late",
                execution_id="exec_missing_snap",
                principal_id="alice",
                require_principal=True,
            )

        # 2d. c4c59c00/9fb7bc3f: swap succeeds atomically before claim cleanup; interrupted stream preserves live doc.
        real_del_claims = lio.claim_store.delete_document_claims
        claim_fail = {"armed": True}

        def _flaky_del_claims(*args: Any, **kwargs: Any) -> Any:
            if claim_fail["armed"]:
                claim_fail["armed"] = False
                raise OSError("claim store failure")
            return real_del_claims(*args, **kwargs)

        monkeypatch.setattr(lio.claim_store, "delete_document_claims", _flaky_del_claims)
        with pytest.raises(OSError, match="claim store failure"):
            lio.ingest_collection_document(
                tenant_id="t_late",
                project_id="p1",
                collection_id="c1",
                doc_id="draft_late",
                content="# Alpha\nShould preserve exact layout on claim failure.\n",
                revision_id="rev-4",
                principal_id="alice",
                approval_status="draft",
                target_span_bytes=512,
                min_span_bytes=128,
            )
        after_claim_fail = lio.span_store.get_document_manifest("t_late", "draft_late")
        assert after_claim_fail is not None
        assert after_claim_fail.revision_id == "rev-4"

        # 2e. Standalone ingest_document interrupted stream never deletes live doc
        rev4_hash = after_claim_fail.content_hash

        def _broken_stream() -> Any:
            yield b"partial input chunk"
            raise OSError("stream interrupted")

        with pytest.raises(OSError, match="stream interrupted"):
            lio.ingest_document(
                tenant_id="t_late",
                doc_id="draft_late",
                content=_broken_stream(),
                principal_id="alice",
            )
        after_stream = lio.span_store.get_document_manifest("t_late", "draft_late")
        assert after_stream is not None
        assert after_stream.revision_id == "rev-4"
        assert after_stream.content_hash == rev4_hash
    finally:
        lio.close()

    # 3. Confirmed zero-effect partial_or_failed is terminal (not quarantined repeatedly)
    ws = HCIRWorkspaceState(tenant_id="default")
    journal = CognitiveJournal(InMemoryEventStore())
    services = KernelServices.create_default(workspace=ws)
    services.cognitive_journal = journal
    runtime = ExecutiveRuntime(services)
    for ev_data in (
        {"event": "offline_consolidation_intent", "consolidation_run_id": "cons_clean_reject"},
        {
            "event": "offline_consolidation_batch_intent",
            "consolidation_run_id": "cons_clean_reject",
            "batch_index": 0,
        },
        {
            "event": "offline_consolidation_partial_or_failed",
            "consolidation_run_id": "cons_clean_reject",
            "partial_writes_occurred": False,
            "reconciled": False,
            "requires_reconciliation": False,
        },
    ):
        journal.record(
            CognitiveEvent(
                kind=CognitiveEventKind.COGNITIVE_STATE_CHANGED,
                author="offline_consolidation",
                data=ev_data,
            )
        )
    assert runtime.recover_incomplete_consolidations() == []
    assert not any(
        ev.data.get("event") == "offline_consolidation_quarantined"
        for ev in journal.replay(from_seq=0)
    )


def test_9fb7bc3f_swap_prevents_approval_and_create_races_and_hides_stage(tmp_path: Path) -> None:
    """9fb7bc3f P0/P1: block create/approve races, hide orphan __stage_ rows & guard same-ID swap."""
    from dataclasses import replace as dc_replace

    from hbllm.hcir.stores.span_store import ApprovalStatus, SQLiteSpanStore, ingest_text
    from hbllm.serving.large_io_service import LargeIOService

    # 1. Stale create race: doc absent at start, approved r1 created mid-stream -> MUST reject
    db_create = str(tmp_path / "race_create.db")
    lio_c = LargeIOService(rehydrate_on_boot=False, db_path=db_create)
    try:

        def _create_stream() -> Any:
            other = SQLiteSpanStore(db_create)
            try:
                ingest_text(
                    other,
                    "approved original",
                    tenant_id="t_r",
                    doc_id="d_c",
                    approval_status=ApprovalStatus.APPROVED,
                    revision_id="r1",
                )
            finally:
                other.close()
            yield b"stale draft overwrite"

        with pytest.raises(ValueError, match="already exists"):
            lio_c.ingest_document(
                tenant_id="t_r",
                doc_id="d_c",
                content=_create_stream(),
                principal_id="alice",
            )
        m_c = lio_c.span_store.get_document_manifest("t_r", "d_c")
        assert m_c is not None and m_c.approval_status == ApprovalStatus.APPROVED
        sp_c = lio_c.span_store.list_document_spans("t_r", "d_c")
        assert (
            lio_c.span_store.read_span_bytes("t_r", sp_c[0].span_id, include_overlap=False)
            == b"approved original"
        )
    finally:
        lio_c.close()

    # 2. Stale approve race: draft r1 approved mid-stream with SAME revision/digest -> MUST reject
    db_app = str(tmp_path / "race_approve.db")
    lio_a = LargeIOService(rehydrate_on_boot=False, db_path=db_app)
    try:
        lio_a.ingest_collection_document(
            tenant_id="t_r",
            project_id="p1",
            collection_id="c1",
            doc_id="d_a",
            content="draft original",
            approval_status=ApprovalStatus.DRAFT,
            revision_id="r1",
            principal_id="alice",
        )

        def _approve_stream() -> Any:
            other = SQLiteSpanStore(db_app)
            try:
                old = other.get_document_manifest("t_r", "d_a")
                assert old is not None
                other.put_document_header(dc_replace(old, approval_status=ApprovalStatus.APPROVED))
            finally:
                other.close()
            yield b"stale draft overwrite"

        with pytest.raises(ValueError, match="immutable"):
            lio_a.ingest_document(
                tenant_id="t_r",
                doc_id="d_a",
                content=_approve_stream(),
                principal_id="alice",
            )
        m_a = lio_a.span_store.get_document_manifest("t_r", "d_a")
        assert m_a is not None and m_a.approval_status == ApprovalStatus.APPROVED
        sp_a = lio_a.span_store.list_document_spans("t_r", "d_a")
        assert (
            lio_a.span_store.read_span_bytes("t_r", sp_a[0].span_id, include_overlap=False)
            == b"draft original"
        )

        # 3. Orphan __stage_* docs are hidden from BOTH list_documents & list_all_documents,
        # while lookalike user IDs (e.g. abstageX1) remain visible in SQLite & InMemory!
        from hbllm.hcir.stores.span_store import InMemorySpanStore

        for st_obj in (SQLiteSpanStore(str(tmp_path / "lookalike.db")), InMemorySpanStore()):
            for key in ("abstageX1", "__stage_test", "normal"):
                ingest_text(st_obj, "test", tenant_id="t_l", doc_id=key)
            assert sorted(m.doc_id for m in st_obj.list_documents("t_l")) == [
                "abstageX1",
                "normal",
            ]
            assert sorted(d for _, d in st_obj.list_all_documents()) == [
                "abstageX1",
                "normal",
            ]
            if isinstance(st_obj, SQLiteSpanStore):
                st_obj.close()

        # 4. 2e1b4c2c P0: public r1 -> private r2 with post-swap claim cleanup failure
        # MUST NOT expose private r2 to principal bob in collection listing after reload!
        db_vis = str(tmp_path / "vis_atomic.db")
        lio_v1 = LargeIOService(rehydrate_on_boot=False, db_path=db_vis)
        try:
            lio_v1.ingest_collection_document(
                tenant_id="t_v",
                project_id="p1",
                collection_id="c1",
                doc_id="shared_to_priv",
                content="# Public\nOld public revision.\n",
                revision_id="r1",
                principal_id="alice",
                visibility="public",
                approval_status="draft",
            )
            assert any(
                d["doc_id"] == "shared_to_priv"
                for d in lio_v1.list_collection_documents(
                    tenant_id="t_v",
                    project_id="p1",
                    collection_id="c1",
                    principal_id="bob",
                    require_principal=True,
                )
            )
            real_dc = lio_v1.claim_store.delete_document_claims

            def _boom_dc(*args: Any, **kwargs: Any) -> Any:
                raise OSError("claim cleanup crash after swap")

            lio_v1.claim_store.delete_document_claims = _boom_dc  # type: ignore[method-assign]
            with pytest.raises(OSError, match="claim cleanup crash"):
                lio_v1.ingest_collection_document(
                    tenant_id="t_v",
                    project_id="p1",
                    collection_id="c1",
                    doc_id="shared_to_priv",
                    content="# Private\nNew private secret revision.\n",
                    revision_id="r2",
                    principal_id="alice",
                    visibility="private",
                    approval_status="draft",
                )
            lio_v1.claim_store.delete_document_claims = real_dc  # type: ignore[method-assign]
        finally:
            lio_v1.close()

        lio_v2 = LargeIOService(rehydrate_on_boot=False, db_path=db_vis)
        try:
            bob_docs = lio_v2.list_collection_documents(
                tenant_id="t_v",
                project_id="p1",
                collection_id="c1",
                principal_id="bob",
                require_principal=True,
            )
            assert bob_docs == []
            alice_docs = lio_v2.list_collection_documents(
                tenant_id="t_v",
                project_id="p1",
                collection_id="c1",
                principal_id="alice",
                require_principal=True,
            )
            assert [d["revision_id"] for d in alice_docs] == ["r2"]

            # 5. 812cba82 P0: single joined SQLite snapshot prevents reader TOCTOU leak
            # even when a writer commits public->private concurrently with listing.
            lio_v2.ingest_collection_document(
                tenant_id="t_v",
                project_id="p1",
                collection_id="c1",
                doc_id="race_list_doc",
                content="# Public\nPublic r1.\n",
                doc_metadata={"label": "public-r1"},
                revision_id="r1",
                principal_id="alice",
                visibility="public",
                approval_status="draft",
            )
            # Calling list_collection_documents MUST NOT call _get_owned_doc_ids separately
            # when sharing the SQLite DB with span_store (single atomic joined statement).
            orig_get_owned = lio_v2._get_owned_doc_ids
            lio_v2._get_owned_doc_ids = lambda *a, **kw: (_ for _ in ()).throw(  # type: ignore[method-assign]
                AssertionError("list_collection_documents must use joined snapshot, not two reads")
            )
            bob_joined = lio_v2.list_collection_documents(
                tenant_id="t_v",
                project_id="p1",
                collection_id="c1",
                principal_id="bob",
                require_principal=True,
            )
            assert [(d["doc_id"], d["revision_id"]) for d in bob_joined] == [
                ("race_list_doc", "r1")
            ]
            # Writer commits private r2 -> bob sees [] on joined snapshot, alice sees r2
            lio_v2.ingest_collection_document(
                tenant_id="t_v",
                project_id="p1",
                collection_id="c1",
                doc_id="race_list_doc",
                content="# Private\nPrivate r2 secret.\n",
                doc_metadata={"label": "private-r2"},
                revision_id="r2",
                principal_id="alice",
                visibility="private",
                approval_status="draft",
            )
            assert (
                lio_v2.list_collection_documents(
                    tenant_id="t_v",
                    project_id="p1",
                    collection_id="c1",
                    principal_id="bob",
                    require_principal=True,
                )
                == []
            )
            # Unowned manifest fails closed (excluded by INNER JOIN)
            ingest_text(
                lio_v2.span_store,
                "unowned row",
                tenant_id="t_v",
                doc_id="unowned_doc",
                project_id="p1",
                collection_id="c1",
                approval_status=ApprovalStatus.DRAFT,
            )
            assert (
                lio_v2.list_collection_documents(
                    tenant_id="t_v",
                    project_id="p1",
                    collection_id="c1",
                    principal_id="bob",
                    require_principal=True,
                )
                == []
            )
            lio_v2._get_owned_doc_ids = orig_get_owned  # type: ignore[method-assign]

            # 6. 11e4465a P0: concurrent public->private swap during query_collection
            # navigation MUST discard stale/private results before answer, provider, or audit save.
            import asyncio

            lio_v2.ingest_collection_document(
                tenant_id="t_v",
                project_id="p1",
                collection_id="c1",
                doc_id="query_race_doc",
                content="A complete line of public data.\n",
                revision_id="r1",
                principal_id="alice",
                visibility="public",
                approval_status="draft",
            )
            orig_nav = lio_v2.navigator.navigate_collection

            def _interleaved_nav(**kw: Any) -> Any:
                writer = LargeIOService(rehydrate_on_boot=False, db_path=db_vis)
                try:
                    writer.ingest_collection_document(
                        tenant_id="t_v",
                        project_id="p1",
                        collection_id="c1",
                        doc_id="query_race_doc",
                        content="PRIVATE_R2_SECRET_LINE\n",
                        revision_id="r2",
                        principal_id="alice",
                        visibility="private",
                        approval_status="draft",
                    )
                finally:
                    writer.close()
                return orig_nav(**kw)

            lio_v2.navigator.navigate_collection = _interleaved_nav  # type: ignore[method-assign]
            try:
                q_bob = asyncio.run(
                    lio_v2.query_collection(
                        tenant_id="t_v",
                        project_id="p1",
                        collection_id="c1",
                        query="list lines",
                        mode="global_enumeration",
                        enum_pattern=".+",
                        principal_id="bob",
                        require_principal=True,
                    )
                )
            finally:
                lio_v2.navigator.navigate_collection = orig_nav  # type: ignore[method-assign]
            assert "PRIVATE_R2_SECRET_LINE" not in q_bob["answer"]
            assert q_bob["abstained"] is True
            assert q_bob["evidence"] == []
            assert q_bob["enumerated_records"] == []
            saved_bob = lio_v2.audit_store.get_execution("t_v", q_bob["execution_id"])
            assert saved_bob is not None
            assert "PRIVATE_R2_SECRET_LINE" not in str(saved_bob)
        finally:
            lio_v2.close()

        with pytest.raises(ValueError, match="must differ"):
            lio_a.span_store.swap_document_from_stage("t_r", "d_a", "d_a")
    finally:
        lio_a.close()


def test_194726dd_query_collection_defers_conflict_writes_until_validated(
    tmp_path: Path,
) -> None:
    """194726dd P1: query_collection must NOT call upsert_conflict when validation fails."""
    import asyncio
    from types import SimpleNamespace as _NS

    from hbllm.hcir.stores.evidence_audit_store import SQLiteEvidenceAuditStore
    from hbllm.serving.large_io_service import LargeIOService

    cf_fixture = {
        "conflict_id": "cf_194726dd_stale",
        "conflict_class": "contradiction",
        "doc_a": "doc_a",
        "doc_b": "doc_b",
        "span_a": "sp_a",
        "span_b": "sp_b",
        "claim_a_text": "val is 10",
        "claim_b_text": "val is 20",
        "canonical_unit": "unit",
        "lineage_explanation": "fixture conflict",
        "requires_human_review": False,
    }
    bundle_fixture = _NS(
        items=[],
        provenance_summary={"classified_conflicts": [cf_fixture]},
        enumerated_records=[],
        graph_paths=[],
        abstained=False,
        abstention_reason="",
        confidence=0.9,
        partitions_scanned=1,
        total_partitions=1,
        coverage_score=1.0,
        completeness_satisfied=True,
    )

    # 1. Stale revision change with real SQLiteEvidenceAuditStore + spy wrapper -> 0 writes
    db_path = tmp_path / "conflict_defer.db"
    lio = LargeIOService(rehydrate_on_boot=False, db_path=db_path)
    try:
        lio.ingest_collection_document(
            tenant_id="t_cf",
            project_id="p1",
            collection_id="c1",
            doc_id="doc_a",
            content="Claim A: 10 units.\n",
            revision_id="r1",
            principal_id="alice",
            visibility="public",
            approval_status="draft",
        )
        lio.ingest_collection_document(
            tenant_id="t_cf",
            project_id="p1",
            collection_id="c1",
            doc_id="doc_b",
            content="Claim B: 20 units.\n",
            revision_id="r1",
            principal_id="alice",
            visibility="public",
            approval_status="draft",
        )

        upsert_calls: list[dict[str, Any]] = []
        orig_upsert = lio.audit_store.upsert_conflict
        orig_commit = lio.audit_store.commit_execution_and_conflicts
        atomic_calls: list[int] = []

        def _spy_upsert(tenant_id: str, rec: dict[str, Any]) -> None:
            upsert_calls.append(dict(rec))
            orig_upsert(tenant_id, rec)

        def _spy_commit(*args: Any, **kwargs: Any) -> Any:
            res = orig_commit(*args, **kwargs)
            if res[0]:
                atomic_calls.append(len(res[1]))
            return res

        lio.audit_store.upsert_conflict = _spy_upsert  # type: ignore[method-assign]
        lio.audit_store.commit_execution_and_conflicts = _spy_commit  # type: ignore[method-assign]
        orig_nav = lio.navigator.navigate_collection

        def _nav_with_revision_change(**_kw: Any) -> Any:
            writer = LargeIOService(rehydrate_on_boot=False, db_path=db_path)
            try:
                writer.ingest_collection_document(
                    tenant_id="t_cf",
                    project_id="p1",
                    collection_id="c1",
                    doc_id="doc_b",
                    content="Claim B: 99 units.\n",
                    revision_id="r2",
                    principal_id="alice",
                    visibility="public",
                    approval_status="draft",
                )
            finally:
                writer.close()
            return (bundle_fixture, False)

        lio.navigator.navigate_collection = _nav_with_revision_change  # type: ignore[method-assign]
        stale_res = asyncio.run(
            lio.query_collection(
                tenant_id="t_cf",
                project_id="p1",
                collection_id="c1",
                query="audit conflicts",
                mode="global_audit",
                principal_id="bob",
                require_principal=True,
            )
        )
        assert stale_res["abstained"] is True
        assert stale_res["conflicts"] == []
        assert len(upsert_calls) == 0

        # 2. Public-to-private swap on doc_a during navigation -> 0 writes
        def _nav_with_acl_swap(**_kw: Any) -> Any:
            writer = LargeIOService(rehydrate_on_boot=False, db_path=db_path)
            try:
                writer.ingest_collection_document(
                    tenant_id="t_cf",
                    project_id="p1",
                    collection_id="c1",
                    doc_id="doc_a",
                    content="Private Claim A.\n",
                    revision_id="r2",
                    principal_id="alice",
                    visibility="private",
                    approval_status="draft",
                )
            finally:
                writer.close()
            return (bundle_fixture, False)

        lio.navigator.navigate_collection = _nav_with_acl_swap  # type: ignore[method-assign]
        priv_res = asyncio.run(
            lio.query_collection(
                tenant_id="t_cf",
                project_id="p1",
                collection_id="c1",
                query="audit conflicts",
                mode="global_audit",
                principal_id="bob",
                require_principal=True,
            )
        )
        assert priv_res["abstained"] is True
        assert priv_res["conflicts"] == []
        assert len(upsert_calls) == 0

        # Reopen SQLite audit store and confirm zero persisted conflicts
        reopen = SQLiteEvidenceAuditStore(db_path)
        try:
            assert reopen.get_conflict("t_cf", "cf_194726dd_stale") is None
        finally:
            reopen.close()

        # 3. Positive control: unchanged snapshot for owner persists 1 conflict with source_revisions
        lio.navigator.navigate_collection = lambda **_kw: (bundle_fixture, False)  # type: ignore[method-assign]
        ok_res = asyncio.run(
            lio.query_collection(
                tenant_id="t_cf",
                project_id="p1",
                collection_id="c1",
                query="audit conflicts",
                mode="global_audit",
                principal_id="alice",
                require_principal=True,
            )
        )
        assert ok_res["abstained"] is False
        assert len(ok_res["conflicts"]) == 1
        assert len(upsert_calls) == 0
        assert atomic_calls == [1]
        assert ok_res["conflicts"][0]["execution_id"] == ok_res["execution_id"]
        assert ok_res["conflicts"][0]["source_revisions"]["doc_a"]["revision_id"] == "r2"
        assert ok_res["conflicts"][0]["source_revisions"]["doc_b"]["revision_id"] == "r2"
        lio.navigator.navigate_collection = orig_nav  # type: ignore[method-assign]
        lio.audit_store.upsert_conflict = orig_upsert  # type: ignore[method-assign]
        lio.audit_store.commit_execution_and_conflicts = orig_commit  # type: ignore[method-assign]
    finally:
        lio.close()

    reopen_final = SQLiteEvidenceAuditStore(db_path)
    try:
        stored_cf = reopen_final.get_conflict("t_cf", "cf_194726dd_stale")
        assert stored_cf is not None
        assert stored_cf["conflict_id"] == "cf_194726dd_stale"
        assert stored_cf["source_revisions"]["doc_a"]["revision_id"] == "r2"
        assert stored_cf["source_revisions"]["doc_b"]["revision_id"] == "r2"
    finally:
        reopen_final.close()


def test_194726dd_durable_post_commit_derived_work_recovery(tmp_path: Path) -> None:
    """194726dd P1 Item 2: atomic pending derived-work row + idempotent, generation-aware recovery."""
    import sqlite3
    import time as _time

    from hbllm.serving.large_io_service import LargeIOService

    db_path = tmp_path / "derived_work_recovery.db"

    # 1. Seed r1 (public) in collection
    svc1 = LargeIOService(rehydrate_on_boot=False, db_path=db_path)
    try:
        svc1.ingest_collection_document(
            tenant_id="t_rec",
            project_id="p1",
            collection_id="c1",
            doc_id="doc_rec",
            content="Boiler temperature is 100 C.\n",
            revision_id="r1",
            principal_id="alice",
            visibility="public",
            approval_status="draft",
            rebuild_collection_graph=True,
        )
        assert svc1.get_pending_derived_work("t_rec") == []

        # 2. Inject failure in post-commit claim cleanup during r2 (private) swap
        orig_del = svc1.claim_store.delete_document_claims

        def _boom_claims(*_a: Any, **_kw: Any) -> None:
            raise OSError("injected claim cleanup failure")

        svc1.claim_store.delete_document_claims = _boom_claims  # type: ignore[method-assign]
        with pytest.raises(OSError, match="injected claim cleanup failure"):
            svc1.ingest_collection_document(
                tenant_id="t_rec",
                project_id="p1",
                collection_id="c1",
                doc_id="doc_rec",
                content="PRIVATE_BOILER_R2 temperature is 250 C.\n",
                revision_id="r2",
                principal_id="alice",
                visibility="private",
                approval_status="draft",
                rebuild_collection_graph=True,
            )
        svc1.claim_store.delete_document_claims = orig_del  # type: ignore[method-assign]

        # r2 committed with private visibility AND durable pending derived-work row + error
        m_live = svc1.span_store.get_document_manifest("t_rec", "doc_rec")
        assert m_live is not None and m_live.revision_id == "r2"
        assert (
            svc1.list_collection_documents(
                tenant_id="t_rec",
                project_id="p1",
                collection_id="c1",
                principal_id="bob",
                require_principal=True,
            )
            == []
        )
        pending = svc1.get_pending_derived_work("t_rec")
        assert len(pending) == 1
        assert pending[0]["revision_id"] == "r2"
        assert pending[0]["kind"] == "collection"
        assert "injected claim cleanup failure" in pending[0]["last_error"]
    finally:
        svc1.close()

    # 3. Restart 1: recovers pending work, clears queue, real search/claims/visibility reflect r2
    svc2 = LargeIOService(rehydrate_on_boot=True, db_path=db_path)
    try:
        assert svc2.get_pending_derived_work("t_rec") == []
        hits = svc2.hybrid_index.query(tenant_id="t_rec", query_text="PRIVATE_BOILER_R2", top_k=5)
        assert any(h.doc_id == "doc_rec" for h in hits)
        old_hits = svc2.hybrid_index.query(tenant_id="t_rec", query_text="100 C", top_k=5)
        assert all(
            "100 C" not in (svc2.span_store.read_span_text("t_rec", h.span_id) or "")
            for h in old_hits
        )
        assert (
            svc2.list_collection_documents(
                tenant_id="t_rec",
                project_id="p1",
                collection_id="c1",
                principal_id="bob",
                require_principal=True,
            )
            == []
        )
    finally:
        svc2.close()

    # 4. Restart 2: idempotent, queue stays empty, standalone ingest failure also queues durably
    svc3 = LargeIOService(rehydrate_on_boot=True, db_path=db_path)
    try:
        assert svc3.get_pending_derived_work("t_rec") == []
        orig_rm = svc3.hybrid_index.remove_document

        def _boom_idx(*_a: Any, **_kw: Any) -> None:
            raise OSError("injected standalone index failure")

        svc3.hybrid_index.remove_document = _boom_idx  # type: ignore[method-assign]
        with pytest.raises(OSError, match="injected standalone index failure"):
            svc3.ingest_document(
                tenant_id="t_rec",
                doc_id="doc_std",
                content="Standalone v1 content.\n",
                principal_id="alice",
            )
        svc3.hybrid_index.remove_document = orig_rm  # type: ignore[method-assign]
        pend_std = svc3.get_pending_derived_work("t_rec")
        assert len(pend_std) == 1
        assert pend_std[0]["doc_id"] == "doc_std"
        assert pend_std[0]["kind"] == "standalone"
        assert "injected standalone index failure" in pend_std[0]["last_error"]
        rec_res = svc3.recover_pending_derived_work("t_rec")
        assert rec_res["recovered"] == 1
        assert svc3.get_pending_derived_work("t_rec") == []

        # 5. Subsequent replacement r3 + stale r1 pending row MUST be superseded, not replayed
        svc3.ingest_collection_document(
            tenant_id="t_rec",
            project_id="p1",
            collection_id="c1",
            doc_id="doc_rec",
            content="FINAL_BOILER_R3 temperature is 300 C.\n",
            revision_id="r3",
            principal_id="alice",
            visibility="private",
            approval_status="draft",
            rebuild_collection_graph=True,
        )
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO large_io_derived_work "
                "(tenant_id, doc_id, revision_id, content_hash, project_id, collection_id, "
                "rebuild_collection_graph, kind, status, last_error, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', '', ?)",
                ("t_rec", "doc_rec", "r1", "stale_hash", "p1", "c1", 0, "collection", _time.time()),
            )
        sup_res = svc3.recover_pending_derived_work("t_rec")
        assert sup_res == {"recovered": 0, "superseded": 1, "failed": 0}
        assert svc3.get_pending_derived_work("t_rec") == []
        r3_hits = svc3.hybrid_index.query(tenant_id="t_rec", query_text="FINAL_BOILER_R3", top_k=5)
        assert any(h.doc_id == "doc_rec" for h in r3_hits)
    finally:
        svc3.close()


def test_5409a4b6_atomic_execution_and_conflicts_prevents_stale_overwrite(
    tmp_path: Path,
) -> None:
    """5409a4b6 P1: atomic conflict+execution commit + inside-tx generation/ACL CAS."""
    import asyncio
    import sqlite3
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace as _NS

    from hbllm.hcir.stores.evidence_audit_store import SQLiteEvidenceAuditStore
    from hbllm.serving.large_io_service import LargeIOService

    cf_fixture = {
        "conflict_id": "cf_5409a4b6_stable_id",
        "conflict_class": "contradiction",
        "doc_a": "doc_a",
        "doc_b": "doc_b",
        "span_a": "s1",
        "span_b": "s2",
        "claim_a_text": "val is 10",
        "claim_b_text": "val is 20",
        "canonical_unit": "unit",
        "lineage_explanation": "fixture conflict",
        "requires_human_review": False,
    }
    bundle_fixture = _NS(
        items=[],
        provenance_summary={"classified_conflicts": [cf_fixture]},
        enumerated_records=[],
        graph_paths=[],
        abstained=False,
        abstention_reason="",
        confidence=0.9,
        partitions_scanned=1,
        total_partitions=1,
        coverage_score=1.0,
        completeness_satisfied=True,
    )

    def _publish(db_path: Path, rev: str, vis: str = "private") -> None:
        w = LargeIOService(rehydrate_on_boot=False, db_path=db_path)
        try:
            for k in ("doc_a", "doc_b"):
                w.ingest_collection_document(
                    tenant_id="t_5409",
                    project_id="p1",
                    collection_id="c1",
                    doc_id=k,
                    content=f"{k} content {rev}\n",
                    revision_id=rev,
                    principal_id="owner",
                    visibility=vis,
                    approval_status="draft",
                )
        finally:
            w.close()

    # 1. Late writer barrier: r1 validates & pauses, r2 commits first, r1 resumes -> MUST retain r2
    db_late = tmp_path / "late_writer.db"
    _publish(db_late, "r1")
    svc = LargeIOService(rehydrate_on_boot=False, db_path=db_late)
    try:
        svc.navigator.navigate_collection = lambda **_kw: (bundle_fixture, False)  # type: ignore[method-assign]
        orig_commit = svc.audit_store.commit_execution_and_conflicts
        paused_once = False

        def _interleaved_commit(*args: Any, **kwargs: Any) -> Any:
            nonlocal paused_once
            if not paused_once:
                paused_once = True
                _publish(db_late, "r2")
                with ThreadPoolExecutor(1) as pool:
                    r2_res = pool.submit(
                        lambda: asyncio.run(
                            svc.query_collection(
                                tenant_id="t_5409",
                                project_id="p1",
                                collection_id="c1",
                                query="audit",
                                mode="global_audit",
                                principal_id="owner",
                                require_principal=True,
                            )
                        )
                    ).result(timeout=10)
                assert r2_res["abstained"] is False
                assert r2_res["conflicts"][0]["source_revisions"]["doc_a"]["revision_id"] == "r2"
                assert svc.audit_store.attach_conflict_intervention(
                    "t_5409", "cf_5409a4b6_stable_id", "intv_keep_me"
                )
            return orig_commit(*args, **kwargs)

        svc.audit_store.commit_execution_and_conflicts = _interleaved_commit  # type: ignore[method-assign]
        r1_res = asyncio.run(
            svc.query_collection(
                tenant_id="t_5409",
                project_id="p1",
                collection_id="c1",
                query="audit",
                mode="global_audit",
                principal_id="owner",
                require_principal=True,
            )
        )
        assert r1_res["abstained"] is True
        assert r1_res["conflicts"] == []
        svc.audit_store.commit_execution_and_conflicts = orig_commit  # type: ignore[method-assign]
    finally:
        svc.close()

    for _ in range(2):
        reopen = SQLiteEvidenceAuditStore(db_late)
        try:
            row = reopen.get_conflict("t_5409", "cf_5409a4b6_stable_id")
            assert row is not None
            assert row["source_revisions"]["doc_a"]["revision_id"] == "r2"
            assert row["intervention_id"] == "intv_keep_me"
            assert reopen.get_execution("t_5409", row["execution_id"]) is not None
        finally:
            reopen.close()

    # 2. Execution insert failure rolls back conflict write atomically (zero orphan conflicts)
    db_err = tmp_path / "exec_rollback.db"
    _publish(db_err, "r1")
    svc_err = LargeIOService(rehydrate_on_boot=False, db_path=db_err)
    try:
        svc_err.navigator.navigate_collection = lambda **_kw: (bundle_fixture, False)  # type: ignore[method-assign]
        with sqlite3.connect(db_err) as conn:
            conn.execute(
                "CREATE TRIGGER fail_exec_insert BEFORE INSERT ON hcir_evidence_executions "
                "BEGIN SELECT RAISE(ABORT, 'simulated execution insert failure'); END"
            )
        with pytest.raises(sqlite3.IntegrityError, match="simulated execution insert failure"):
            asyncio.run(
                svc_err.query_collection(
                    tenant_id="t_5409",
                    project_id="p1",
                    collection_id="c1",
                    query="audit",
                    mode="global_audit",
                    principal_id="owner",
                    require_principal=True,
                )
            )
    finally:
        svc_err.close()

    reopen_err = SQLiteEvidenceAuditStore(db_err)
    try:
        assert reopen_err.get_conflict("t_5409", "cf_5409a4b6_stable_id") is None
    finally:
        reopen_err.close()


def test_88842481_stale_recovery_cannot_overwrite_newer_search_index(tmp_path: Path) -> None:
    """88842481 P1: monotonic generation guards prevent stale r2 recovery from clobbering r3 index."""
    from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
    from hbllm.serving.large_io_service import LargeIOService

    db_path = tmp_path / "gen_guard.db"
    idx_path = tmp_path / "gen_guard.idx"

    # 1. Seed r1, then publish r2 ("replacement") with injected claim cleanup failure -> pending r2
    idx = HybridSpanIndex(use_native=False, disk_index_path=idx_path)
    svc1 = LargeIOService(rehydrate_on_boot=False, db_path=db_path, hybrid_index=idx)
    try:
        svc1.ingest_collection_document(
            tenant_id="t_gen",
            project_id="p1",
            collection_id="c1",
            doc_id="shared_doc",
            content="initial baseline text",
            revision_id="r1",
            principal_id="alice",
            visibility="private",
            approval_status="draft",
            rebuild_collection_graph=False,
        )
        # Same doc_id in another tenant must remain strictly isolated
        svc1.ingest_collection_document(
            tenant_id="t_other",
            project_id="p1",
            collection_id="c1",
            doc_id="shared_doc",
            content="other tenant sunflower",
            revision_id="r1",
            principal_id="carol",
            visibility="private",
            approval_status="draft",
            rebuild_collection_graph=False,
        )
        orig_del = svc1.claim_store.delete_document_claims

        def _fail_claims(*_a: Any, **_kw: Any) -> None:
            raise OSError("injected claim cleanup failure")

        svc1.claim_store.delete_document_claims = _fail_claims  # type: ignore[method-assign]
        with pytest.raises(OSError, match="injected claim cleanup failure"):
            svc1.ingest_collection_document(
                tenant_id="t_gen",
                project_id="p1",
                collection_id="c1",
                doc_id="shared_doc",
                content="replacement",
                revision_id="r2",
                principal_id="alice",
                visibility="private",
                approval_status="draft",
                rebuild_collection_graph=False,
            )
        svc1.claim_store.delete_document_claims = orig_del  # type: ignore[method-assign]
        assert len(svc1.get_pending_derived_work("t_gen")) == 1
    finally:
        svc1.close()

    # 2. Recover r2; pause right before writing r2 span to index, publish r3 ("sunflower")
    # through a second handle sharing the disk index, then resume the stale r2 write.
    svc_rec = LargeIOService(rehydrate_on_boot=False, db_path=db_path, hybrid_index=idx)
    try:
        orig_put = idx.upsert_span

        def _pause_and_publish_r3(**kw: Any) -> None:
            idx.upsert_span = orig_put  # type: ignore[method-assign]
            svc_r3 = LargeIOService(rehydrate_on_boot=False, db_path=db_path, hybrid_index=idx)
            try:
                res_r3 = svc_r3.ingest_collection_document(
                    tenant_id="t_gen",
                    project_id="p1",
                    collection_id="c1",
                    doc_id="shared_doc",
                    content="sunflower",
                    revision_id="r3",
                    principal_id="alice",
                    visibility="private",
                    approval_status="draft",
                    rebuild_collection_graph=False,
                )
                assert res_r3["revision_id"] == "r3"
                assert len(idx.query(tenant_id="t_gen", query_text="sunflower")) == 1
            finally:
                svc_r3.close()
            # Resume the delayed stale r2 write (MUST be rejected by monotonic doc_generation!)
            orig_put(**kw)

        idx.upsert_span = _pause_and_publish_r3  # type: ignore[method-assign]
        outcome = svc_rec.recover_pending_derived_work("t_gen")
        assert outcome == {"recovered": 0, "superseded": 1, "failed": 0}
        assert svc_rec.get_pending_derived_work("t_gen") == []
        live_m = svc_rec.span_store.get_document_manifest("t_gen", "shared_doc")
        assert live_m is not None and live_m.revision_id == "r3"
    finally:
        svc_rec.close()
    idx.close()

    # 3. Verify across two independent reopens of the disk-backed HybridSpanIndex
    for _ in range(2):
        idx_reopen = HybridSpanIndex(use_native=False, disk_index_path=idx_path)
        try:
            assert len(idx_reopen.query(tenant_id="t_gen", query_text="replacement")) == 0
            assert len(idx_reopen.query(tenant_id="t_gen", query_text="sunflower")) == 1
            assert len(idx_reopen.query(tenant_id="t_other", query_text="sunflower")) == 1
        finally:
            idx_reopen.close()


def test_732d454b_two_connection_tokenization_race_retains_newer_generation(
    tmp_path: Path,
) -> None:
    """732d454b P1: two separate SQLite HybridSpanIndex handles racing during tokenization."""
    from concurrent.futures import ThreadPoolExecutor

    import hbllm.hcir.stores.hybrid_span_index as hsi_mod
    from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
    from hbllm.serving.large_io_service import LargeIOService

    db_path = tmp_path / "two_conn.db"
    idx_path = tmp_path / "two_conn.idx"

    # 1. Seed r1, then leave r2 ("replacement") pending via injected claim cleanup error
    idx1 = HybridSpanIndex(use_native=False, disk_index_path=idx_path)
    svc1 = LargeIOService(rehydrate_on_boot=False, db_path=db_path, hybrid_index=idx1)
    try:
        svc1.ingest_collection_document(
            tenant_id="t_2c",
            project_id="p1",
            collection_id="c1",
            doc_id="d_2c",
            content="original",
            revision_id="r1",
            principal_id="alice",
            visibility="private",
            approval_status="draft",
            rebuild_collection_graph=False,
        )
        orig_del = svc1.claim_store.delete_document_claims

        def _fail_claims(*_a: Any, **_kw: Any) -> None:
            raise OSError("injected claim cleanup failure")

        svc1.claim_store.delete_document_claims = _fail_claims  # type: ignore[method-assign]
        with pytest.raises(OSError, match="injected claim cleanup failure"):
            svc1.ingest_collection_document(
                tenant_id="t_2c",
                project_id="p1",
                collection_id="c1",
                doc_id="d_2c",
                content="replacement",
                revision_id="r2",
                principal_id="alice",
                visibility="private",
                approval_status="draft",
                rebuild_collection_graph=False,
            )
        svc1.claim_store.delete_document_claims = orig_del  # type: ignore[method-assign]
        assert len(svc1.get_pending_derived_work("t_2c")) == 1
    finally:
        svc1.close()

    # 2. Recover r2 on handle 1; pause inside _tokenize_lower while thread 2 publishes r3
    # ("sunflower") on handle 2. Because generation check runs inside BEGIN IMMEDIATE AFTER
    # tokenization, handle 1 MUST reject the stale r2 write.
    idx2 = HybridSpanIndex(use_native=False, disk_index_path=idx_path)
    svc_rec = LargeIOService(rehydrate_on_boot=False, db_path=db_path, hybrid_index=idx1)
    orig_tokenize = hsi_mod._tokenize_lower
    seen: list[bool] = []

    def _barrier_tokenize(text: str) -> list[str]:
        if text == "replacement" and not seen:
            seen.append(True)

            def _publish_r3() -> None:
                svc_r3 = LargeIOService(rehydrate_on_boot=False, db_path=db_path, hybrid_index=idx2)
                try:
                    res = svc_r3.ingest_collection_document(
                        tenant_id="t_2c",
                        project_id="p1",
                        collection_id="c1",
                        doc_id="d_2c",
                        content="sunflower",
                        revision_id="r3",
                        principal_id="alice",
                        visibility="private",
                        approval_status="draft",
                        rebuild_collection_graph=False,
                    )
                    assert res["revision_id"] == "r3"
                    assert len(idx2.query(tenant_id="t_2c", query_text="sunflower")) == 1
                finally:
                    svc_r3.close()

            with ThreadPoolExecutor(1) as pool:
                pool.submit(_publish_r3).result(timeout=10)
            seen.append(True)
        return orig_tokenize(text)

    hsi_mod._tokenize_lower = _barrier_tokenize  # type: ignore[assignment]
    try:
        outcome = svc_rec.recover_pending_derived_work("t_2c")
    finally:
        hsi_mod._tokenize_lower = orig_tokenize  # type: ignore[assignment]
        idx2.close()
        live_m = svc_rec.span_store.get_document_manifest("t_2c", "d_2c")
        pend = svc_rec.get_pending_derived_work("t_2c")
        svc_rec.close()
    idx1.close()

    assert len(seen) == 2
    assert outcome == {"recovered": 0, "superseded": 1, "failed": 0}
    assert live_m is not None and live_m.revision_id == "r3"
    assert pend == []

    # 3. Verify across two independent reopens + stale remove_document rejection
    for _ in range(2):
        idx_r = HybridSpanIndex(use_native=False, disk_index_path=idx_path)
        try:
            assert len(idx_r.query(tenant_id="t_2c", query_text="replacement")) == 0
            assert len(idx_r.query(tenant_id="t_2c", query_text="sunflower")) == 1
            assert idx_r.remove_document("t_2c", "d_2c", doc_generation=1) == 0
            assert len(idx_r.query(tenant_id="t_2c", query_text="sunflower")) == 1
        finally:
            idx_r.close()


def test_d2184e11_batch_rollback_and_cache_invalidation(tmp_path: Path) -> None:
    """d2184e11 P1s: batch rollback leaves clean tx; local & cross-conn cache invalidation."""
    import sqlite3

    from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex

    # 1. Batch rollback followed by next_batch, next_single, and standalone_failure
    for case in ("next_batch", "next_single", "standalone_failure"):
        db_file = tmp_path / f"batch_{case}.idx"
        idx = HybridSpanIndex(use_native=False, disk_index_path=db_file)
        try:
            idx.upsert_span(
                tenant_id="t",
                doc_id="d",
                span_id="d::s000000",
                ordinal=0,
                text="original",
                doc_generation=1,
            )
            conn = idx._backend._conn
            assert conn is not None
            conn.execute(
                "CREATE TEMP TRIGGER sim_fail BEFORE INSERT ON hybrid_spans "
                "WHEN NEW.doc_id='stop' BEGIN SELECT RAISE(ABORT,'simulated failure'); END"
            )
            with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
                if case == "standalone_failure":
                    idx.upsert_span(
                        tenant_id="t",
                        doc_id="stop",
                        span_id="stop::s000000",
                        ordinal=0,
                        text="other",
                        doc_generation=1,
                    )
                else:
                    with idx.batch_writes():
                        idx.upsert_span(
                            tenant_id="t",
                            doc_id="d",
                            span_id="d::s000000",
                            ordinal=0,
                            text="aborted",
                            doc_generation=2,
                        )
                        idx.upsert_span(
                            tenant_id="t",
                            doc_id="stop",
                            span_id="stop::s000000",
                            ordinal=0,
                            text="other",
                            doc_generation=1,
                        )
            assert conn.in_transaction is False
            if case == "next_batch":
                with idx.batch_writes():
                    idx.upsert_span(
                        tenant_id="t",
                        doc_id="ok",
                        span_id="ok::s000000",
                        ordinal=0,
                        text="accepted",
                        doc_generation=1,
                    )
            else:
                idx.upsert_span(
                    tenant_id="t",
                    doc_id="ok",
                    span_id="ok::s000000",
                    ordinal=0,
                    text="accepted",
                    doc_generation=1,
                )
        finally:
            idx.close()

        reopen = HybridSpanIndex(use_native=False, disk_index_path=db_file)
        try:
            assert len(reopen.query(tenant_id="t", query_text="original")) == 1
            assert len(reopen.query(tenant_id="t", query_text="aborted")) == 0
            assert len(reopen.query(tenant_id="t", query_text="accepted")) == 1
        finally:
            reopen.close()

    # 2. Cache invalidation on same handle AND second open reader without reopening
    vis_file = tmp_path / "cache_vis.idx"
    writer = HybridSpanIndex(use_native=False, disk_index_path=vis_file)
    reader = HybridSpanIndex(use_native=False, disk_index_path=vis_file)
    try:
        assert len(writer.query(tenant_id="t_vis", query_text="sunflower")) == 0
        assert len(reader.query(tenant_id="t_vis", query_text="sunflower")) == 0
        writer.upsert_span(
            tenant_id="t_vis",
            doc_id="d1",
            span_id="d1::s000000",
            ordinal=0,
            text="sunflower",
            doc_generation=1,
        )
        assert len(writer.query(tenant_id="t_vis", query_text="sunflower")) == 1
        assert len(reader.query(tenant_id="t_vis", query_text="sunflower")) == 1
        assert len(reader.query(tenant_id="t_other", query_text="sunflower")) == 0
        writer.remove_document("t_vis", "d1", doc_generation=2)
        assert len(writer.query(tenant_id="t_vis", query_text="sunflower")) == 0
        assert len(reader.query(tenant_id="t_vis", query_text="sunflower")) == 0
        writer.upsert_span(
            tenant_id="t_vis",
            doc_id="d1",
            span_id="d1::s000000",
            ordinal=0,
            text="lavender",
            doc_generation=3,
        )
        assert len(writer.query(tenant_id="t_vis", query_text="lavender")) == 1
        assert len(reader.query(tenant_id="t_vis", query_text="lavender")) == 1
    finally:
        reader.close()
        writer.close()


def test_c0f0a2af_batch_busy_entry_and_thread_isolation(tmp_path: Path) -> None:
    """c0f0a2af P1s: exception-safe batch entry + exclusive thread ownership on shared handle."""
    import sqlite3
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex

    for case in ("busy_entry", "thread_rollback", "nested", "outer"):
        idx_file = tmp_path / f"c0f0_{case}.idx"
        idx = HybridSpanIndex(use_native=False, disk_index_path=idx_file)
        conn = idx._backend._conn
        assert conn is not None

        def _put(doc_id: str, gen: int, word: str, _idx: HybridSpanIndex = idx) -> None:
            _idx.upsert_span(
                tenant_id="t",
                doc_id=doc_id,
                span_id=f"{doc_id}::s000000",
                ordinal=0,
                text=word,
                doc_generation=gen,
            )

        try:
            if case == "busy_entry":
                conn.execute("PRAGMA busy_timeout=50")
                blocker = sqlite3.connect(idx_file)
                try:
                    blocker.execute("BEGIN IMMEDIATE")
                    with pytest.raises(sqlite3.OperationalError, match="locked"):
                        with idx.batch_writes():
                            raise AssertionError("unexpected batch entry")
                finally:
                    blocker.rollback()
                    blocker.close()
                assert idx._backend._batch_depth == 0
                assert conn.in_transaction is False
                _put("ok", 1, "accepted")
            elif case == "thread_rollback":
                started = threading.Event()
                finished = threading.Event()

                def _independent_write() -> None:
                    started.set()
                    _put("ok", 1, "accepted")
                    finished.set()

                with ThreadPoolExecutor(1) as pool:
                    with pytest.raises(ValueError, match="cancel first batch"):
                        with idx.batch_writes():
                            _put("bad", 1, "aborted")
                            fut = pool.submit(_independent_write)
                            assert started.wait(2.0)
                            # Must NOT complete inside the first thread's uncommitted batch.
                            assert finished.wait(0.2) is False
                            raise ValueError("cancel first batch")
                    fut.result(timeout=5.0)
            elif case == "nested":
                with idx.batch_writes():
                    _put("ok", 1, "accepted")
                    try:
                        with idx.batch_writes():
                            _put("bad", 1, "aborted")
                            raise ValueError("inner abort")
                    except ValueError:
                        pass
            else:
                conn.execute("BEGIN IMMEDIATE")
                with idx.batch_writes():
                    _put("bad", 1, "aborted")
                assert conn.in_transaction is True
                conn.rollback()
                _put("ok", 1, "accepted")

            assert conn.in_transaction is False
            assert idx._backend._batch_depth == 0
        finally:
            idx.close()

        for _ in range(2):
            reopen = HybridSpanIndex(use_native=False, disk_index_path=idx_file)
            try:
                assert len(reopen.query(tenant_id="t", query_text="accepted")) == 1
                assert len(reopen.query(tenant_id="t", query_text="aborted")) == 0
            finally:
                reopen.close()

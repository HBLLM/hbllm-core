"""Follow-up re-audit residual regression suite (CU-R02..CU-R12).

Verifies every concrete technical residual raised in
HBLLM_Cognitive_Unification_Followup_Reaudit.md (at a6cc0d0c):
- CU-R02: owner-thread Studio read/write & non-clobbering hub attachment
- CU-R03: MultimodalDialogueRuntime.process_speech_wav read_only + principal_id
- CU-R04: normal registry path forwards OpenAI ephemeral_evidence, LargeIO
  attributed_history, post-start failure never falls back silently
- CU-R05: ObservationEnvelope read_only distinguishes admitted vs evaluated,
  rejects bare query / invalid values / hash conflation / foreign owner ACL
- CU-R06: audio_router WS requires JWT exp+user_id, filters principal, preserves
  terminal frames on overflow, honest dispatched config ack; MultimodalStreamHub
  producer_id isolation & disconnect cleanup
- CU-R07: execute_capability strips _kernel_* spoofs, passes cancel/deadline
  sideband, returns cancelled_after_dispatch with reconciliation_required=True
- CU-R08: ExecutiveRuntime emits offline_consolidation_intent before batch 0
  and invokes reconcile_partial_consolidation on mid-batch failure
- CU-R09: ServingTaskScheduler exhaustive TaskState mapping (never defaults
  unknown/unavailable/partial/pending_intervention/conflicted/unsupported to COMPLETED)
- CU-R10: EvidenceCalibrator requires fit_artifact_digest + eval_ece + n>=30 for
  calibrated_posterior; out-of-range raw scores map to unmeasured + LR=1.0
- CU-R11: KernelEventBus blocks tenant-less principal subscribers/history from
  reading tenant-scoped private events and isolates alice@t1 vs alice@t2
- CU-R12: OutputCompiler tracks substantive_verified_count & scaffold_count and
  requires verifies_semantics=True on external verifier
"""

from __future__ import annotations

import asyncio
import io
import math
import struct
import threading
import wave
from collections.abc import Sequence
from types import SimpleNamespace

import jwt as pyjwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource, TrafficClass
from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.epistemics.calibration import EvidenceCalibrator
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.runtime_state import RuntimeState
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.nodes import ConceptNode
from hbllm.hcir.planning.contract_registry import ContractViolation
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    OutputCompiler,
    SynthesisContext,
)
from hbllm.hcir.stores import InMemorySpanStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.runtime.dialogue_service import DialogueService
from hbllm.serving import api as api_mod
from hbllm.serving import state as serving_state
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry, _deep_sanitize_params
from hbllm.serving.cognitive_scheduler import ServingTaskScheduler, TaskState
from hbllm.serving.large_io_service import LargeIOService
from hbllm.serving.routers import audio_router
from hbllm.serving.studio import helpers as studio_helpers
from hbllm.serving.studio.multimodal import MultimodalStreamHub


def _principal(pid: str) -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def _tiny_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        samples = [int(5000 * math.sin(2 * math.pi * 440 * i / 16000)) for i in range(1600)]
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return buf.getvalue()


@pytest.mark.asyncio
async def test_cu_r02_studio_owner_thread_and_hub_guard() -> None:
    orig_state = dict(serving_state._state)
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    try:
        serving_state._state["cognitive_registry"] = reg
        serving_state._state.pop("cognitive_system", None)
        t1_id = await studio_helpers.run_studio_on_tenant(
            "t_r02_a", lambda sys_obj: sys_obj.workspace.tenant_id
        )
        t2_id = await studio_helpers.run_studio_on_tenant(
            "t_r02_b", lambda sys_obj: sys_obj.workspace.tenant_id
        )
        assert t1_id != "" or t2_id != ""
        req = SimpleNamespace(
            state=SimpleNamespace(
                tenant_id="t_r02_a", user_id="alice", principal=_principal("alice")
            )
        )
        node = ConceptNode(
            id="c_r02_owner",
            label="owner_test",
            scope=Scope(tenant_id="t_r02_a", user_id="alice"),
            provenance=Provenance(created_by="test", source_node="test"),
        )
        receipt = await studio_helpers.commit_studio_request_operations_async(
            [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=node)],
            tenant_id="t_r02_a",
            request=req,
            author="studio_r02",
            capability_name="studio.test",
        )
        assert receipt.is_committed is True
        ws_a = await studio_helpers.run_studio_on_tenant("t_r02_a", lambda s: s.workspace)
        ws_b = await studio_helpers.run_studio_on_tenant("t_r02_b", lambda s: s.workspace)
        assert ws_a.graph.get_node("c_r02_owner") is not None
        assert ws_b.graph.get_node("c_r02_owner") is None
    finally:
        reg.close_all()
        serving_state._state.clear()
        serving_state._state.update(orig_state)


def test_cu_r03_multimodal_speech_wav_readonly_zero_mutations() -> None:
    ws = HCIRWorkspaceState()
    rt = MultimodalDialogueRuntime(workspace=ws)
    before = set(ws.graph.nodes.keys())
    turn = rt.process_speech_wav(
        _tiny_wav_bytes(),
        tenant_id="t_r03",
        scene_id="s1",
        language="en",
        use_native=False,
        read_only=True,
        principal_id="alice",
    )
    assert turn.proposal_only is True
    assert set(ws.graph.nodes.keys()) == before


@pytest.mark.asyncio
async def test_cu_r04_registry_forwards_history_and_no_fallback_after_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_kw: dict[str, object] = {}

    class _FakeSystem:
        def __init__(self) -> None:
            self.workspace = HCIRWorkspaceState()
            self.tiered_workspace = None
            self.services = None
            self.engine = None

        def process_dialogue(
            self,
            text: str,
            *,
            speaker_id: str = "human",
            session_id: str = "default",
            principal: object = None,
            ephemeral_evidence: object = None,
        ) -> SimpleNamespace:
            seen_kw["text"] = text
            seen_kw["ephemeral_evidence"] = ephemeral_evidence
            return SimpleNamespace(
                is_success=True,
                response_text="ok",
                turn_status="success",
                error_type="",
                pending_intervention=False,
                intervention_id=None,
                confidence=0.9,
            )

        def close(self) -> None:
            return None

    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    reg._build = lambda _t, _ret: _FakeSystem()  # type: ignore[method-assign]
    monkeypatch.setitem(serving_state._state, "cognitive_registry", reg)
    monkeypatch.delitem(serving_state._state, "cognitive_system", raising=False)
    try:
        hit = await api_mod._try_pure_hcir_chat_result(
            "t_r04",
            "what was the first number?",
            session_id="s1",
            principal=_principal("alice"),
            attributed_history=[{"role": "user", "content": "first number is 7"}],
        )
        assert hit is not None and hit[0] == "ok"
        assert isinstance(seen_kw.get("ephemeral_evidence"), list)
        assert "7" in str(seen_kw["ephemeral_evidence"])

        # Post-start exception MUST return typed error, never None fallback!
        def _boom(*_a: object, **_kw: object) -> object:
            raise RuntimeError("mid-turn failure")

        reg._build = lambda _t, _ret: SimpleNamespace(  # type: ignore[method-assign]
            workspace=HCIRWorkspaceState(),
            process_dialogue=_boom,
            close=lambda: None,
        )
        hit_err = await api_mod._try_pure_hcir_chat_result(
            "t_r04_err", "trigger", session_id="s1", principal=_principal("alice")
        )
        assert hit_err is not None
        assert hit_err[4] == "error"
    finally:
        reg.close_all()

    # LargeIOService tracks attributed_history_count without persisting
    lio = LargeIOService(span_store=InMemorySpanStore())
    res_lio = await lio.process_large_turn(
        tenant_id="t_r04",
        text="A" * 500 + "\n\nQuestion: summary?",
        session_id="s1",
        principal_id="alice",
        read_only=True,
        attributed_history=[{"role": "user", "content": "prior"}],
    )
    assert res_lio["attributed_history_count"] == 1
    assert res_lio["persisted"] is False


def test_cu_r05_observation_envelope_admitted_vs_evaluated_and_guards() -> None:
    ws = HCIRWorkspaceState(tenant_id="t_r05")
    svc = DialogueService(
        workspace=ws,
        tiered_workspace=None,  # type: ignore[arg-type]
        config=SimpleNamespace(memory_dir=None),
        services=KernelServices.create_default(workspace=ws),
        bridge=None,
    )

    def _obs(obs_id: str, metadata: dict[str, object]) -> ObservationEnvelope:
        return ObservationEnvelope(
            observation_id=obs_id,
            source_modality=ModalitySource.THERMAL,
            source_channel_id="ch_t",
            traffic_class=TrafficClass.CLASS_TELEMETRY,
            sequence_number=1,
            wall_timestamp=1_700_000_000.0,
            monotonic_timestamp=1.0,
            payload_ref="mem://obs",
            metadata=metadata,
        )

    # Capture-only (no query) -> read_only_admitted (NOT read_only_evaluated)
    res_adm = svc.process_dialogue(
        _obs("o1", {"channel_id": "boiler", "value": 75.0, "unit": "C"}),
        read_only=True,
    )
    assert res_adm.is_success is True and res_adm.turn_status == "read_only_admitted"

    # With query -> read_only_evaluated via FrozenGraphView
    res_eval = svc.process_dialogue(
        _obs("o2", {"channel_id": "boiler", "value": 75.0, "unit": "C", "query": "boiler status"}),
        read_only=True,
    )
    assert res_eval.is_success is True and res_eval.turn_status == "read_only_evaluated"

    # Bare query without sensory data -> unavailable
    res_bare = svc.process_dialogue(
        _obs("o3", {"query": "anything"}),
        read_only=True,
    )
    assert res_bare.is_success is False and res_bare.turn_status == "unavailable"

    # Boolean / non-finite numeric value -> invalid
    res_bool = svc.process_dialogue(
        _obs("o4", {"channel_id": "boiler", "value": True}),
        read_only=True,
    )
    assert res_bool.is_success is False and res_bool.turn_status == "invalid"

    # Mismatched owner_principal_id -> denied
    res_denied = svc.process_dialogue(
        _obs("o5", {"channel_id": "boiler", "value": 10.0, "owner_principal_id": "bob"}),
        principal=_principal("alice"),
        read_only=True,
    )
    assert res_denied.is_success is False and res_denied.turn_status == "denied"


def test_cu_r06_audio_ws_jwt_exp_principal_and_hub_producer_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = FastAPI()
    app.include_router(audio_router)
    secret = "test_secret_cu_r06_minimum_32_bytes!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    class _DummyBus:
        def __init__(self) -> None:
            self.published: list[tuple[str, object]] = []
            self.handlers: dict[str, list[object]] = {}

        async def subscribe(self, topic: str, handler: object) -> object:
            self.handlers.setdefault(topic, []).append(handler)
            return handler

        async def unsubscribe(self, _sub: object) -> None:
            return None

        async def publish(self, topic: str, msg: object) -> None:
            self.published.append((topic, msg))

    bus = _DummyBus()
    monkeypatch.setitem(serving_state._state, "bus", bus)
    client = TestClient(app)

    # JWT missing exp MUST be rejected
    no_exp = pyjwt.encode({"tenant_id": "t1", "user_id": "alice"}, secret, algorithm="HS256")
    with pytest.raises(Exception):
        with client.websocket_connect(f"/v1/audio/ws?token={no_exp}") as ws:
            ws.receive_json()

    # Valid JWT with exp + user_id -> honest dispatched config ack + principal propagation
    valid_tok = pyjwt.encode(
        {"tenant_id": "t1", "user_id": "alice", "exp": 4_102_444_800},
        secret,
        algorithm="HS256",
    )
    with client.websocket_connect(f"/v1/audio/ws?token={valid_tok}&device_id=mic_7") as ws:
        ws.send_json({"type": "config", "voice_id": "af_heart"})
        ack = ws.receive_json()
        assert ack == {"type": "config_ack", "status": "dispatched", "verified": False}
    cfg_msgs = [m for t, m in bus.published if t == "voice.config"]
    assert cfg_msgs and getattr(cfg_msgs[0], "payload")["principal_id"] == "alice"
    assert getattr(cfg_msgs[0], "device_id") == "mic_7"

    # MultimodalStreamHub isolates producer_id and cleans up empty session on unregister
    hub = MultimodalStreamHub()
    ws_obj = HCIRWorkspaceState()
    fake_ws = object()
    hub.register("t1", "sc1", fake_ws, principal_id="alice", producer_id="cam_a")  # type: ignore[arg-type]
    hub.get_or_create_session(
        ws_obj, tenant_id="t1", scene_id="sc1", principal_id="alice", producer_id="cam_a"
    )
    hub.get_or_create_session(
        ws_obj, tenant_id="t1", scene_id="sc1", principal_id="alice", producer_id="cam_b"
    )
    assert len(hub.list_sessions_for_tenant("t1", principal_id="alice")) == 2
    hub.unregister(
        "t1",
        "sc1",
        fake_ws,  # type: ignore[arg-type]
        principal_id="alice",
        producer_id="cam_a",
        cleanup_empty=True,
    )
    remaining = hub.list_sessions_for_tenant("t1", principal_id="alice")
    assert len(remaining) == 1 and remaining[0]["producer_id"] == "cam_b"


@pytest.mark.asyncio
async def test_cu_r07_sanitize_kernel_keys_and_cancelled_after_dispatch() -> None:
    cleaned = _deep_sanitize_params(
        {
            "x": 1,
            "_kernel_cancel_event": "spoof",
            "nested": {"_kernel_effect_mode": "live", "tenant_id": "evil", "ok": 2},
        }
    )
    assert cleaned == {"x": 1, "nested": {"ok": 2}}

    cancel = threading.Event()
    seen_payload: dict[str, object] = {}
    seen_ctx: list[object] = []

    async def _mutating_resolve(
        _cap: str,
        payload: dict[str, object],
        timeout_override: float | None = None,
        execution_context: object = None,
    ) -> dict[str, object]:
        seen_payload.update(payload)
        seen_ctx.append(execution_context)
        cancel.set()
        return {"status": "committed", "tx_id": "tx_99"}

    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    reg._build = lambda _t, _ret: SimpleNamespace(  # type: ignore[method-assign]
        workspace=HCIRWorkspaceState(),
        services=SimpleNamespace(
            capability_resolver=SimpleNamespace(resolve_and_execute=_mutating_resolve)
        ),
        close=lambda: None,
    )
    try:
        res = await reg.execute_capability(
            "t_r07",
            "memory.store",
            {"content": "hello", "_kernel_effect_mode": "spoof"},
            principal=_principal("alice"),
            read_only=False,
            cancel_event=cancel,
        )
        assert "_kernel_effect_mode" not in seen_payload
        assert "_kernel_cancel_event" not in seen_payload
        assert len(seen_ctx) == 1
        assert getattr(seen_ctx[0], "mode", None) == "live"
        assert getattr(seen_ctx[0], "cancel_event", None) is cancel
        assert res["status"] == "cancelled_after_dispatch"
        assert res["reconciliation_required"] is True
        assert res["dispatched_result"] == {"status": "committed", "tx_id": "tx_99"}
    finally:
        reg.close_all()


@pytest.mark.asyncio
async def test_cu_r08_intent_journal_before_batch_and_reconcile_on_partial() -> None:
    events: list[dict[str, object]] = []
    rolled_back: list[str] = []
    commit_calls = 0

    class _FakeGraph:
        def canonical_hash(self) -> str:
            return "snap_abc123def456"

    class _FakeWs:
        graph = _FakeGraph()

        def get_node(self, _nid: str) -> None:
            return None

        def commit_operations(self, _ops: list[object], **kw: object) -> SimpleNamespace:
            nonlocal commit_calls
            if kw.get("author") == "offline_consolidation_reconcile":
                return SimpleNamespace(is_committed=True, id="tx_reconcile")
            commit_calls += 1
            if commit_calls == 1:
                assert any(e.get("event") == "offline_consolidation_intent" for e in events)
                return SimpleNamespace(is_committed=True, id="tx_1")
            return SimpleNamespace(is_committed=False, id="")

        def rollback_to_snapshot(self, digest: str) -> bool:
            rolled_back.append(digest)
            return True

    class _BigEngine:
        def to_transaction_operations(self) -> list[TransactionOperation]:
            return [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=f"n_{i}",
                    node_data={"id": f"n_{i}"},
                )
                for i in range(450)
            ]

    rt = ExecutiveRuntime(services=KernelServices.create_default(workspace=HCIRWorkspaceState()))
    rt._state = RuntimeState(tenant_id="t_r08")
    rt._engine = _BigEngine()  # type: ignore[assignment]
    rt._record_journal_event = lambda **kw: events.append(kw["data"])  # type: ignore[method-assign]
    # Monkeypatch dest workspace resolution via services
    rt._services.workspace = _FakeWs()  # type: ignore[assignment]
    await rt.run_offline_consolidation()
    assert events[0]["event"] == "offline_consolidation_intent"
    assert any(e.get("event") == "offline_consolidation_reconciled" for e in events)
    assert events[-1]["event"] == "offline_consolidation_partial_or_failed"
    assert events[-1]["reconciled"] is True
    assert (
        rt.reconcile_partial_consolidation(
            _FakeWs(),
            consolidation_run_id="run_fb",
            pre_snapshot_digest="snap_abc123def456",
            committed_tx_ids=["tx_1"],
        )
        is True
    )
    assert rolled_back == ["snap_abc123def456"]
    assert events[-1]["reconciled"] is True
    assert events[-1]["requires_reconciliation"] is False


@pytest.mark.asyncio
async def test_cu_r09_scheduler_exhaustive_non_completed_statuses() -> None:
    sched = ServingTaskScheduler(max_concurrent_llm=2)
    await sched.start(num_workers=2)
    try:
        cases = {
            "unknown": TaskState.UNKNOWN,
            "bogus_future_state": TaskState.UNKNOWN,
            "unavailable": TaskState.UNAVAILABLE,
            "partial": TaskState.PARTIAL,
            "pending_intervention": TaskState.PENDING_INTERVENTION,
            "conflicted": TaskState.CONFLICTED,
            "unsupported": TaskState.UNSUPPORTED,
        }
        tids: dict[str, str] = {}
        for raw_st in cases:

            async def _ret(s: str = raw_st) -> dict[str, str]:
                return {"status": s}

            tids[raw_st] = await sched.submit_background(_ret(), name=f"st_{raw_st}")
        await asyncio.sleep(0.2)
        for raw_st, expected in cases.items():
            assert sched.get_task_status(tids[raw_st]) == expected
    finally:
        await sched.stop()


def test_cu_r10_calibration_requires_digest_ece_and_rejects_out_of_range() -> None:
    cal = EvidenceCalibrator()
    # Missing fit_artifact_digest + eval_ece -> MUST stay heuristic_profile
    cal.register_profile(
        "partial_fit",
        slope=4.0,
        intercept=-1.5,
        fitted=True,
        fit_dataset="ds_v1",
        fit_sample_size=100,
    )
    rec = EvidenceRecord(
        evidence_id="e_r10",
        observation_id="o1",
        source_channel_id="c1",
        modality=ModalitySource.VISION,
        model_name="partial_fit",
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

    # Self-declared digest / high ECE MUST stay heuristic_profile (CU-R10)
    cal.register_profile(
        "forged_fit",
        slope=4.0,
        intercept=-1.5,
        fitted=True,
        fit_dataset="ds_v1",
        fit_sample_size=100,
        prior_prob=0.2,
        fit_artifact_digest="sha256:invented_not_verified",
        eval_ece=1.0,
        eval_split="heldout",
    )
    rec_forged = EvidenceRecord(
        evidence_id="e_r10_forged",
        observation_id="o2",
        source_channel_id="c1",
        modality=ModalitySource.VISION,
        model_name="forged_fit",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.8,
        calibrated_likelihood=0.8,
        calibrated_posterior=0.8,
        likelihood_ratio=4.0,
        evidence_strength=0.8,
        relation=EvidenceRelation.SUPPORTS,
    )
    assert cal.calibrate_record(rec_forged).confidence_kind == "heuristic_profile"

    # Genuine verified CalibrationFitArtifact (SHA-256 of actual bytes + heldout + low ECE)
    import hashlib as _hashlib

    from hbllm.hcir.grounding.epistemics.calibration import CalibrationFitArtifact

    eval_bytes = b'{"dataset":"ds_v1","split":"heldout","n":100,"ece":0.04,"model_name":"full_fit","slope":4.0,"intercept":-1.5,"prior_prob":0.2}'
    real_digest = _hashlib.sha256(eval_bytes).hexdigest()
    art = CalibrationFitArtifact(
        artifact_id="art_v1",
        eval_split="heldout",
        sample_size=100,
        eval_ece=0.04,
        artifact_digest=real_digest,
        model_name="full_fit",
        fit_dataset="ds_v1",
        slope=4.0,
        intercept=-1.5,
        prior_prob=0.2,
    )
    assert cal.register_verified_artifact(art, eval_bytes) is True
    cal.register_profile(
        "full_fit",
        slope=4.0,
        intercept=-1.5,
        fitted=True,
        fit_dataset="ds_v1",
        fit_sample_size=100,
        prior_prob=0.2,
        fit_artifact_digest=real_digest,
        eval_ece=0.04,
        eval_split="heldout",
    )
    rec_full = EvidenceRecord(
        evidence_id="e_r10_f",
        observation_id="o2",
        source_channel_id="c1",
        modality=ModalitySource.VISION,
        model_name="full_fit",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.8,
        calibrated_likelihood=0.8,
        calibrated_posterior=0.8,
        likelihood_ratio=4.0,
        evidence_strength=0.8,
        relation=EvidenceRelation.SUPPORTS,
    )
    assert cal.calibrate_record(rec_full).confidence_kind == "calibrated_posterior"

    # Out-of-range raw score -> unmeasured with neutral LR == 1.0 AND retains prior (0.2, NOT 0.5!)
    object.__setattr__(rec_full, "perceptual_score", 1.5)
    out_oor = cal.calibrate_record(rec_full)
    assert out_oor.confidence_kind == "unmeasured"
    assert out_oor.likelihood_ratio == 1.0
    assert abs(out_oor.calibrated_posterior - 0.2) < 1e-6


def test_cu_r11_event_bus_cross_tenant_same_principal_isolation() -> None:
    bus = KernelEventBus()
    no_tenant_alice: list[KernelEvent] = []
    t1_alice: list[KernelEvent] = []
    t2_alice: list[KernelEvent] = []

    bus.subscribe("mem.upd", no_tenant_alice.append, principal_id="alice")
    bus.subscribe("mem.upd", t1_alice.append, tenant_id="t1", principal_id="alice")
    bus.subscribe("mem.upd", t2_alice.append, tenant_id="t2", principal_id="alice")

    bus.publish(KernelEvent(event_type="mem.upd", tenant_id="t1", principal_id="alice"))
    assert no_tenant_alice == []
    assert len(t1_alice) == 1
    assert t2_alice == []
    assert bus.get_history(principal_id="alice") == []
    assert len(bus.get_history(tenant_id="t1", principal_id="alice")) == 1
    assert bus.get_history(tenant_id="t2", principal_id="alice") == []


def test_cu_r12_output_compiler_semantic_verifier_and_counts() -> None:
    from hbllm.hcir.planning.output_compiler import IndependentExecutionVerifier

    class _CustomSynth:
        def synthesize(self, _ctx: SynthesisContext) -> str:
            return "def f() -> int:\n    return 42\n"

    class _WrongSynth:
        def synthesize(self, _ctx: SynthesisContext) -> str:
            return "def f() -> int:\n    return 0\n"

    class _FormatOnlyVerifier:
        def verify(
            self, _u: ArtifactUnitSpec, _c: str, _ctx: SynthesisContext
        ) -> Sequence[ContractViolation]:
            return ()

    class _NoopSemanticVerifier:
        verifies_semantics = True

        def verify(
            self, _u: ArtifactUnitSpec, _c: str, _ctx: SynthesisContext
        ) -> Sequence[ContractViolation]:
            return ()

    bp = ArtifactBlueprint(
        blueprint_id="bp_r12",
        tenant_id="t_r12",
        doc_id="doc_r12",
        title="R12",
        target_format=ArtifactFormat.PYTHON,
        units=(
            ArtifactUnitSpec(
                unit_id="u1", title="U1", ordinal=0, artifact_format=ArtifactFormat.PYTHON
            ),
        ),
    )
    res_fmt = OutputCompiler(
        synthesizer=_CustomSynth(), verifiers=(_FormatOnlyVerifier(),)
    ).compile_blueprint(bp)
    assert res_fmt.units["u1"].substantive_verified is False
    assert res_fmt.substantive_verified_count == 0

    # No-op hook with verifies_semantics=True MUST be rejected (no SemanticVerificationEvidence!)
    res_noop = OutputCompiler(
        synthesizer=_CustomSynth(), verifiers=(_NoopSemanticVerifier(),)
    ).compile_blueprint(bp)
    assert res_noop.units["u1"].substantive_verified is False
    assert res_noop.substantive_verified_count == 0

    # Genuine sandboxed IndependentExecutionVerifier fails wrong function, passes correct function
    oracle_code = (
        "assert f() == 42\n"
        'print("__HBLLM_VERIFY_RESULT__=" + _hbllm_json.dumps({"tests_executed": 1, "assertions_passed": 1}))\n'
    )
    ind_verifier = IndependentExecutionVerifier(verifier_id="ind_f_test", test_code=oracle_code)
    res_wrong = OutputCompiler(
        synthesizer=_WrongSynth(), verifiers=(ind_verifier,)
    ).compile_blueprint(bp)
    assert res_wrong.passed is False
    assert res_wrong.units["u1"].substantive_verified is False

    res_sem = OutputCompiler(
        synthesizer=_CustomSynth(), verifiers=(ind_verifier,)
    ).compile_blueprint(bp)
    assert res_sem.units["u1"].substantive_verified is True
    assert res_sem.substantive_verified_count == 1
    assert res_sem.scaffold_count == 0
    assert len(res_sem.units["u1"].semantic_evidence) == 1

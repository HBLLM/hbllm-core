"""Full 41-case behavioral acceptance suite (E01-E41) for HBLLM Cognitive Unification.

Replaces signature/grep checks with 41 distinct runtime behavioral tests (E01-E41).
E01-E23 and E25-E41 exercise real runtime execution paths across authority, scope,
math, world, planning, perception, sensory bounds, large I/O, consolidation,
scheduler, event bus, multi-agent coordination, artifacts, and full cognitive cycles.
E24 is explicitly skipped as BLOCKED_ENV (live PostgreSQL, Docker Linux sandbox,
GitHub remote CI auth, and offline ASR/VLM unavailable locally).
"""

from __future__ import annotations

import ast
import asyncio
import io
import math
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from PIL import Image

from hbllm.hcir.capabilities.math_capabilities import (
    PURE_MATH_CAPABILITIES,
    compute_math_eval,
)
from hbllm.hcir.capabilities.planning_capabilities import execute_planning_capability
from hbllm.hcir.capabilities.world_capabilities import execute_world_capability
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.concepts.registry import GroundedConceptRegistry
from hbllm.hcir.grounding.contracts.enums import (
    EvidenceRelation,
    ModalitySource,
    TrafficClass,
)
from hbllm.hcir.grounding.contracts.evidence import ClockDomain, EvidenceRecord, TemporalSpan
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.contracts.sensory_scene import SensoryPacket
from hbllm.hcir.grounding.epistemics.calibration import EvidenceCalibrator
from hbllm.hcir.grounding.knowledge_bridge import _check_unit_compatibility
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.hcir.grounding.sensory.de_renderer import SensoryToSymbolicDeRenderer
from hbllm.hcir.grounding.sensory.projector import _resolve_sensory_node
from hbllm.hcir.kernel.attention_graph import AttentionManager
from hbllm.hcir.kernel.autonomy_tracker import EpistemicCalibrator
from hbllm.hcir.kernel.cognitive_abi import (
    CapabilityCall,
    CapabilityResult,
    CapabilityStatus,
    normalize_capability_status,
)
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.runtime_state import RuntimeState
from hbllm.hcir.kernel.safety_corrigibility import ValueUncertaintyArbiter
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.language.core.response_planner import typed_conclusions_to_response_plan
from hbllm.hcir.nodes import (
    ConceptNode,
    EventNode,
    GoalNode,
    GroundedConceptNode,
    HCIREdgeType,
    PredictionErrorNode,
    VisualObservationNode,
)
from hbllm.hcir.personalization import PersonalizationProfile, PersonalizationService, _slug
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    DeterministicArtifactSynthesizer,
    OutputCompiler,
    SynthesisContext,
    UnitStatus,
)
from hbllm.hcir.reasoning.mathematical_corpus_bridge import MathematicalCorpusEngine
from hbllm.hcir.reasoning.operators.base import (
    CanonicalConclusionIdentity,
    ConclusionKind,
    EpistemicTruthValue,
    TypedConclusion,
)
from hbllm.hcir.reasoning.unified_runtime import _SpeculativeCapabilityResolver
from hbllm.hcir.stores import InMemorySpanStore, ingest_text
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Attention, Provenance, Scope, SecurityLevel, TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.messages import Message, MessageType
from hbllm.network.multi_agent.coordinator import (
    AgentIdentity,
    AgentMessage,
    AgentMessageType,
    DelegationTask,
    MultiAgentCoordinator,
)
from hbllm.perception.audio_in_node import AudioInputNode
from hbllm.perception.conversation_turn import ConversationTurnManager, TurnState
from hbllm.perception.providers.siglip_provider import SigLIPVisionProvider
from hbllm.perception.vision_node import VisionNode
from hbllm.runtime.dialogue_service import DialogueService, _format_capability_result
from hbllm.serving import api as api_mod
from hbllm.serving import state as serving_state
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.cognitive_scheduler import (
    ScheduledTask,
    ServingTaskScheduler,
    TaskState,
)
from hbllm.serving.document_extractors import (
    extract_docx_bytes,
    extract_epub_bytes,
    extract_xlsx_bytes,
)
from hbllm.serving.large_io_service import LargeIOService
from hbllm.serving.proactive import ProactiveEvent, SSEChannel
from hbllm.serving.studio import emotion as emotion_mod
from hbllm.serving.studio import helpers as studio_helpers
from hbllm.serving.studio import knowledge_graph as kg_mod
from hbllm.serving.studio.multimodal import (
    MultimodalDialogueRequest,
    MultimodalStreamHub,
    multimodal_dialogue_endpoint,
)


def _principal(pid: str) -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def _make_png_hex(color: tuple[int, int, int] = (20, 40, 80)) -> str:
    img = Image.new("RGB", (8, 8), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue().hex()


def _build_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_e01_pure_math_exact_volume_no_persistence() -> None:
    ws = HCIRWorkspaceState()
    before = set(ws.graph.nodes.keys())
    res = compute_math_eval(
        "pumps * rate * minutes",
        quantities={
            "pumps": {"value": 3, "unit": ""},
            "rate": {"value": 2.5, "unit": "L/min"},
            "minutes": {"value": 8, "unit": "min"},
        },
        exact=True,
    )
    assert res["ok"] is True
    assert res["status"] == "SUCCESS"
    assert res["value"] == 60
    assert set(ws.graph.nodes.keys()) == before


def test_e02_math_variant_unavailable_unknown_and_unit_mismatch() -> None:
    two_pumps = compute_math_eval(
        "pumps * rate * minutes",
        quantities={
            "pumps": {"value": 2, "unit": ""},
            "rate": {"value": 2.5, "unit": "L/min"},
            "minutes": {"value": 8, "unit": "min"},
        },
        exact=True,
    )
    assert two_pumps["ok"] is True and two_pumps["value"] == 40

    missing = compute_math_eval("pumps * rate * minutes", variables={"pumps": 2})
    assert missing["ok"] is False

    mismatch = compute_math_eval(
        "dist + dur",
        quantities={"dist": {"value": 5, "unit": "m"}, "dur": {"value": 2, "unit": "s"}},
    )
    assert mismatch["ok"] is False and mismatch["status"] == "INVALID"

    bad_num = compute_math_eval("x + 1", variables={"x": float("nan")})
    assert bad_num["ok"] is False and bad_num["status"] == "INVALID"


@pytest.mark.asyncio
async def test_e03_vision_embedding_guard_and_unit_checked_grounding() -> None:
    node = VisionNode(node_id="v_e03")
    node.pipeline = lambda _img: [{"generated_text": "gauge panel"}]
    msg = Message(
        type=MessageType.QUERY,
        source_node_id="client",
        topic="vision.process",
        tenant_id="t_e03",
        session_id="s1",
        payload={"image_data": _make_png_hex(), "principal_id": "alice"},
    )
    res = await node.handle_message(msg)
    assert res is not None and res.payload["embedding"] == []
    assert res.payload["embedding_kind"] == "unavailable"

    compat, _, _, err = _check_unit_compatibility(100.0, "kg", 80.0, "C")
    assert compat is False and "unit_mismatch" in err

    with pytest.raises(ValueError, match="max_channels"):
        SensoryToSymbolicDeRenderer().de_render(
            SensoryPacket(signals_1d={f"c{i}": [1.0, 2.0] for i in range(5)}),
            tenant_id="t_e03",
            max_channels=4,
            use_native=False,
        )


def test_e04_planning_validate_dag_cycle_and_missing_preconditions() -> None:
    cyclic = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.validate",
            arguments={"dependencies": {"a": ["b"], "b": ["a"]}},
        )
    )
    assert cyclic.status == CapabilityStatus.VALIDATION_FAILED
    assert cyclic.output["valid"] is False

    missing_energy = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.validate",
            arguments={"preconditions": {"energy_required": 10}},
        )
    )
    assert missing_energy.status == CapabilityStatus.UNKNOWN
    assert missing_energy.output["valid"] is False

    feasible = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.validate",
            arguments={
                "dependencies": {"b": ["a"]},
                "preconditions": {"energy_required": 5},
                "energy_available": 10,
            },
        )
    )
    assert feasible.status == CapabilityStatus.SUCCESS
    assert feasible.output["valid"] is True


def test_e05_world_capability_fails_closed_without_kernel() -> None:
    pred = execute_world_capability(
        CapabilityCall(capability_name="world.predict", arguments={"action": "move"})
    )
    assert pred.status == CapabilityStatus.UNAVAILABLE
    assert pred.output.get("utility") != 0.85

    sync = execute_world_capability(
        CapabilityCall(capability_name="world.sync", arguments={"state": {}})
    )
    assert sync.status in (CapabilityStatus.UNAVAILABLE, CapabilityStatus.FAILED)
    assert sync.output.get("synced") is not True


def test_e06_planning_generate_candidates_fails_closed_on_solver_error() -> None:
    empty = execute_planning_capability(
        CapabilityCall(capability_name="planning.generate_candidates", arguments={})
    )
    assert empty.status == CapabilityStatus.NO_RESULT
    assert empty.output["selected_plan"] is None

    failing = MagicMock()
    failing.evaluate_and_select_sync.side_effect = RuntimeError("solver boom")
    err = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.generate_candidates",
            arguments={"goal": {"id": "g1", "description": "d"}, "candidate_actions": ["A"]},
        ),
        planner=failing,
    )
    assert err.status == CapabilityStatus.FAILED
    assert err.output["selected_plan"] is None


def test_e07_calibration_provenance_bayes_separation_and_unmeasured() -> None:
    cal = EvidenceCalibrator()
    rec_builtin = EvidenceRecord(
        evidence_id="e07_1",
        observation_id="o1",
        source_channel_id="c1",
        modality=ModalitySource.VISION,
        model_name="overconfident_vision",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.9,
        calibrated_likelihood=0.9,
        calibrated_posterior=0.9,
        likelihood_ratio=9.0,
        evidence_strength=0.9,
        relation=EvidenceRelation.SUPPORTS,
    )
    assert cal.calibrate_record(rec_builtin).confidence_kind == "heuristic_profile"

    # Self-declared digest without verified artifact MUST remain heuristic_profile (CU-R10)
    import hashlib as _hashlib

    from hbllm.hcir.grounding.epistemics.calibration import CalibrationFitArtifact

    eval_bytes = b'{"dataset":"calib_e07","split":"heldout","n":200,"ece":0.03,"model_name":"e07_emp","slope":4.0,"intercept":-1.5,"prior_prob":0.2}'
    real_digest = _hashlib.sha256(eval_bytes).hexdigest()
    cal.register_verified_artifact(
        CalibrationFitArtifact(
            artifact_id="art_e07",
            eval_split="heldout",
            sample_size=200,
            eval_ece=0.03,
            artifact_digest=real_digest,
            model_name="e07_emp",
            fit_dataset="calib_e07",
            slope=4.0,
            intercept=-1.5,
            prior_prob=0.2,
        ),
        eval_bytes,
    )
    cal.register_profile(
        "e07_emp",
        slope=4.0,
        intercept=-1.5,
        fitted=True,
        fit_dataset="calib_e07",
        fit_sample_size=200,
        prior_prob=0.2,
        fit_artifact_digest=real_digest,
        eval_ece=0.03,
        eval_split="heldout",
    )
    rec_emp = EvidenceRecord(
        evidence_id="e07_2",
        observation_id="o2",
        source_channel_id="c1",
        modality=ModalitySource.VISION,
        model_name="e07_emp",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.85,
        calibrated_likelihood=0.85,
        calibrated_posterior=0.85,
        likelihood_ratio=5.0,
        evidence_strength=0.85,
        relation=EvidenceRelation.SUPPORTS,
    )
    out_emp = cal.calibrate_record(rec_emp)
    assert out_emp.confidence_kind == "calibrated_posterior"
    assert abs(out_emp.calibrated_likelihood - out_emp.calibrated_posterior) > 0.05

    rec_nan = EvidenceRecord(
        evidence_id="e07_3",
        observation_id="o3",
        source_channel_id="c1",
        modality=ModalitySource.VISION,
        model_name="e07_emp",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.5,
        calibrated_likelihood=0.5,
        calibrated_posterior=0.5,
        likelihood_ratio=1.0,
        evidence_strength=0.5,
        relation=EvidenceRelation.SUPPORTS,
    )
    object.__setattr__(rec_nan, "perceptual_score", float("nan"))
    out_nan = cal.calibrate_record(rec_nan)
    assert out_nan.confidence_kind == "unmeasured"
    assert out_nan.likelihood_ratio == 1.0


def test_e08_readonly_sensory_envelope_and_unavailable_payload() -> None:
    ws = HCIRWorkspaceState()
    svc = DialogueService(
        workspace=ws,
        tiered_workspace=None,  # type: ignore[arg-type]
        config=SimpleNamespace(memory_dir=None),
        services=KernelServices.create_default(workspace=ws),
        bridge=None,
    )
    before = set(ws.graph.nodes.keys())
    env = ObservationEnvelope(
        observation_id="obs_e08",
        source_modality=ModalitySource.THERMAL,
        source_channel_id="ch_e08",
        traffic_class=TrafficClass.CLASS_TELEMETRY,
        sequence_number=1,
        wall_timestamp=1_700_000_000.0,
        monotonic_timestamp=1.0,
        payload_ref="mem://obs_e08",
        metadata={"channel_id": "boiler", "value": 88.0, "unit": "C"},
    )
    ok = svc.process_dialogue(env, read_only=True)
    assert ok.is_success is True
    assert ok.turn_status == "read_only_admitted"
    assert ok.memory_commit_status == "read_only_skipped"
    assert set(ws.graph.nodes.keys()) == before

    empty_env = ObservationEnvelope(
        observation_id="obs_e08_empty",
        source_modality=ModalitySource.TACTILE,
        source_channel_id="ch_e08",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=2,
        wall_timestamp=1_700_000_001.0,
        monotonic_timestamp=2.0,
        payload_ref="mem://obs_e08_empty",
        metadata={},
    )
    bad = svc.process_dialogue(empty_env, read_only=True)
    assert bad.is_success is False and bad.turn_status == "unavailable"


def test_e09_chat_empty_text_terminal_status_and_session_scoping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sys = SimpleNamespace(
        process_dialogue=lambda text, **kw: SimpleNamespace(
            is_success=False,
            response_text="",
            turn_status="denied",
            error_type="denied",
            pending_intervention=False,
            intervention_id=None,
            confidence=None,
        )
    )
    monkeypatch.setitem(api_mod._state, "cognitive_system", fake_sys)
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    monkeypatch.setitem(api_mod._state, "cognitive_registry", reg)
    try:
        res = asyncio.run(api_mod._try_pure_hcir_chat_result("t_e09", "forbidden"))
        assert res is not None and res[4] == "denied"

        alice = _principal("alice")
        bob = _principal("bob")
        reg.record_session_turn("t_e09", "s1", "user", "alice msg", principal=alice)
        reg.record_session_turn("t_e09", "s1", "user", "bob msg", principal=bob)
        assert [t["content"] for t in reg.get_session_turns("t_e09", "s1", principal=alice)] == [
            "alice msg"
        ]
        assert [t["content"] for t in reg.get_session_turns("t_e09", "s1", principal=bob)] == [
            "bob msg"
        ]
    finally:
        reg.close_all()


@pytest.mark.asyncio
async def test_e10_multimodal_dual_input_rejected_and_readonly_attributed() -> None:
    req = SimpleNamespace(state=SimpleNamespace(tenant_id="t_e10", user_id="alice"))
    body = MultimodalDialogueRequest(text="hello", wav_b64="UklGRg==", scene_id="s1", language="si")
    with pytest.raises(HTTPException) as exc:
        await multimodal_dialogue_endpoint(req, body)  # type: ignore[arg-type]
    assert exc.value.status_code == 400

    ws = HCIRWorkspaceState()
    rt = MultimodalDialogueRuntime(workspace=ws)
    turn = rt.process_text(
        "The valve pressure is 12 bar.",
        tenant_id="t_e10",
        scene_id="s1",
        language="en",
        read_only=True,
    )
    assert turn.epistemic_status == "attributed"
    assert turn.is_known is False
    assert len(ws.graph.nodes) == 0


def test_e11_cross_modal_clock_domains_and_distinct_hashes() -> None:
    ws = HCIRWorkspaceState()
    prov = Provenance(created_by="e11", source_node="e11")
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=VisualObservationNode(
                    id="vis_e11",
                    raw_payload={"scene_id": "s1", "clock_domain": "epoch_utc"},
                    temporal_span={"start_time": 1_700_000_010.0},
                    scope=Scope(tenant_id="t_e11"),
                    provenance=prov,
                ),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=EventNode(
                    id="evt_e11",
                    event_kind="acoustic_clap",
                    event_timestamp=10.2,
                    event_data={"scene_id": "s1", "clock_domain": "media_relative"},
                    scope=Scope(tenant_id="t_e11"),
                    provenance=prov,
                ),
            ),
        ],
        author="e11",
        tenant_id="t_e11",
    )
    corrs, ops = CrossModalBindingEngine().correlate_graph(
        ws.graph, tenant_id="t_e11", principal_id="alice"
    )
    assert corrs == [] and ops == []

    env = ObservationEnvelope(
        observation_id="obs_e11",
        source_modality=ModalitySource.TEXT,
        source_channel_id="c1",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=1,
        wall_timestamp=1_700_000_000.0,
        monotonic_timestamp=1.0,
        payload_ref="mem://same",
    )
    assert env.payload_hash != env.provenance_hash
    with pytest.raises(ValueError):
        ObservationEnvelope(
            observation_id="obs_e11_nan",
            source_modality=ModalitySource.TEXT,
            source_channel_id="c1",
            traffic_class=TrafficClass.CLASS_DISCRETE,
            sequence_number=2,
            wall_timestamp=float("nan"),
            monotonic_timestamp=2.0,
            payload_ref="mem://same",
        )


@pytest.mark.asyncio
async def test_e12_large_io_full_sha_and_readonly_ephemeral() -> None:
    store = InMemorySpanStore()
    lio = LargeIOService(span_store=store)
    shared = "Alpha fact. " * 220
    a = await lio.process_large_turn(
        tenant_id="t_e12",
        text=shared + "Suffix ONE value=11.\n\nQuestion: suffix value?",
        session_id="s1",
        principal_id="alice",
        read_only=True,
    )
    b = await lio.process_large_turn(
        tenant_id="t_e12",
        text=shared + "Suffix TWO value=22.\n\nQuestion: suffix value?",
        session_id="s1",
        principal_id="alice",
        read_only=True,
    )
    assert a["doc_id"] != b["doc_id"]
    assert a["content_sha256"] != b["content_sha256"]
    assert a["persisted"] is False
    assert store.list_documents("t_e12") == []


@pytest.mark.asyncio
async def test_e13_principal_isolation_studio_registry_and_turns() -> None:
    orig_state = dict(serving_state._state)
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    try:
        serving_state._state["cognitive_registry"] = reg
        serving_state._state.pop("brain", None)
        serving_state._state.pop("cognitive_system", None)
        serving_state._state.pop("studio_workspaces", None)
        with pytest.raises(HTTPException) as exc:
            studio_helpers.resolve_studio_workspace(None)
        assert exc.value.status_code == 401
        ws_studio = studio_helpers.resolve_studio_workspace("t_e13")
        assert ws_studio is reg.get_or_create("t_e13").workspace
    finally:
        reg.close_all()
        serving_state._state.clear()
        serving_state._state.update(orig_state)

    mgr = ConversationTurnManager()
    mgr.bus = SimpleNamespace(publish=AsyncMock())
    await mgr._on_wake_word(
        Message(
            type=MessageType.EVENT,
            source_node_id="mic",
            tenant_id="t_e13",
            session_id="s1",
            device_id="dev_a",
            topic="sensory.wake_word",
            payload={"principal_id": "alice"},
        )
    )
    assert (
        mgr.get_session_state("t_e13", "s1", principal_id="alice", device_id="dev_a")
        == TurnState.LISTENING
    )
    assert (
        mgr.get_session_state("t_e13", "s1", principal_id="bob", device_id="dev_a")
        == TurnState.IDLE
    )
    await mgr.on_stop()


@pytest.mark.asyncio
async def test_e14_budget_cancel_and_oversized_math_rejection() -> None:
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    try:
        res_anon = await reg.execute_capability(
            "t_e14", "memory.store", {"content": "x", "nested": {"principal_id": "admin"}}
        )
        assert res_anon["status"] == "denied"

        cancel = threading.Event()
        cancel.set()
        res_cancel = await reg.execute_capability(
            "t_e14",
            "math.eval",
            {"expression": "1+1"},
            principal=_principal("alice"),
            read_only=True,
            cancel_event=cancel,
        )
        assert res_cancel["status"] == "cancelled"

        res_exp = await reg.execute_capability(
            "t_e14",
            "math.eval",
            {"expression": "1+1"},
            principal=_principal("alice"),
            deadline_mono=time.monotonic() - 1.0,
        )
        assert res_exp["status"] == "budget_exceeded"
    finally:
        reg.close_all()

    oversized = compute_math_eval("1+" * 2500 + "1")
    assert oversized["ok"] is False and oversized["status"] == "INVALID"


@pytest.mark.asyncio
async def test_e15_unavailable_solver_kernel_and_pure_allowlist() -> None:
    assert "math.discover" not in PURE_MATH_CAPABILITIES
    base_res = MagicMock()
    base_res.resolve_implementation.return_value = SimpleNamespace(
        required_permissions=("db_write",), tags=()
    )
    spec = _SpeculativeCapabilityResolver(base_res)
    denied = await spec.resolve_and_execute("math.eval", {"expression": "1+1"})
    assert denied["status"] == "DENIED"

    no_decomp = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.expand",
            arguments={"primary_goal": {"id": "g1", "description": "d"}},
        ),
        decomposer=None,
    )
    assert no_decomp.status == CapabilityStatus.UNAVAILABLE


def test_e16_abi_no_optimistic_defaults_and_honest_result_formatting() -> None:
    c1 = CapabilityCall(capability_name="math.eval")
    c2 = CapabilityCall(capability_name="math.eval")
    r1 = CapabilityResult(capability_name="math.eval")
    r2 = CapabilityResult(capability_name="math.eval")
    assert c1.context_id != c2.context_id and c1.context_id != "default_ctx"
    assert r1.receipt_id != r2.receipt_id and r1.receipt_id != "rcpt_abi_0"
    assert r1.status == CapabilityStatus.UNKNOWN
    assert normalize_capability_status("bogus_state") == CapabilityStatus.UNKNOWN
    denied_msg = _format_capability_result(
        SimpleNamespace(verb="math.discover", result={"status": "DENIED", "error": "read_only"})
    )
    assert "Executed" not in denied_msg and "denied" in denied_msg.lower()


def test_e17_grounded_concept_registry_dedup_and_commit_guard() -> None:
    ws = HCIRWorkspaceState()
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=ConceptNode(
                    id="m_e17",
                    label="member",
                    scope=Scope(tenant_id="default"),
                    provenance=Provenance(created_by="e17", source_node="e17"),
                ),
            )
        ],
        author="e17",
    )
    reg = GroundedConceptRegistry(ws)
    cid = reg.register({"k": 1.0}, ["m_e17"], concept_name="c_e17")
    assert cid
    reg.record_prediction(cid, True, event_id="ev_e17_dup")
    reg.record_prediction(cid, True, event_id="ev_e17_dup")
    node = reg.get_concept(cid)
    assert node is not None and node.prediction_count == 1


def test_e18_atomic_math_corpus_rollback_on_commit_failure() -> None:
    ws = HCIRWorkspaceState()
    store = InMemorySpanStore()
    ingest_text(
        store,
        "MATH_EXAMPLE: add(0, 1) = 1\nMATH_AXIOM: add(0, x) = x\nMATH_CONJECTURE: add(x, 0) = x\n",
        tenant_id="t_e18",
        doc_id="doc_e18",
    )
    orig_commit = ws.commit_operations
    ws.commit_operations = lambda ops, *a, **kw: SimpleNamespace(  # type: ignore[method-assign]
        is_committed=False, rejection_reason="injected_failure"
    )
    try:
        res = MathematicalCorpusEngine().discover_from_corpus(
            store, tenant_id="t_e18", doc_id="doc_e18", workspace=ws
        )
    finally:
        ws.commit_operations = orig_commit  # type: ignore[method-assign]
    assert res.nodes_committed == 0
    assert len(ws.graph.nodes) == 0


def test_e19_sensory_native_vs_python_parity() -> None:
    pkt = SensoryPacket(signals_1d={"temp": [20.0 + float(i) * 0.2 for i in range(24)]})
    r_py = SensoryToSymbolicDeRenderer().de_render(pkt, tenant_id="t_e19", use_native=False)
    r_nat = SensoryToSymbolicDeRenderer().de_render(pkt, tenant_id="t_e19", use_native=True)
    assert r_py.observation_node_id == r_nat.observation_node_id
    assert r_py.signal_primitives_count >= 1
    assert r_nat.signal_primitives_count >= 1


def test_e20_response_plan_preserves_proofs_and_hypothesis_ungrounded() -> None:
    plan = typed_conclusions_to_response_plan(
        [
            TypedConclusion(
                identity=CanonicalConclusionIdentity(
                    subject="pump", predicate="rate", object_value="2.5 L/min"
                ),
                kind=ConclusionKind.INFERENCE,
                truth_value=EpistemicTruthValue.TRUE,
                evidence_ids=("ev_1",),
                derivation_ids=("proof_e20",),
                confidence=0.95,
            ),
            TypedConclusion(
                identity=CanonicalConclusionIdentity(
                    subject="pump", predicate="will_fail", object_value="soon"
                ),
                kind=ConclusionKind.HYPOTHESIS,
                truth_value=EpistemicTruthValue.TRUE,
                evidence_ids=("ev_2",),
                derivation_ids=("deriv_e20",),
                confidence=0.7,
            ),
        ]
    )
    assert "proof_e20" in plan.proof_ids
    assert plan.required_claims[0].grounded is True
    assert plan.required_claims[1].grounded is False


def test_e21_multi_domain_math_and_cross_unit_contradiction() -> None:
    math_res = compute_math_eval("4 * 15", exact=True)
    assert math_res["ok"] is True and math_res["value"] == 60
    bp = ArtifactBlueprint(
        blueprint_id="bp_e21",
        tenant_id="t_e21",
        doc_id="doc_e21",
        title="Contradiction Check",
        target_format=ArtifactFormat.MARKDOWN,
        units=(
            ArtifactUnitSpec(
                unit_id="u0",
                title="Early",
                ordinal=0,
                required_claims=("strict_isolation is enabled across tenants.",),
            ),
            ArtifactUnitSpec(
                unit_id="u1",
                title="Late",
                ordinal=1,
                dependencies=("u0",),
                required_claims=("strict_isolation is not enabled across tenants.",),
            ),
        ),
    )
    comp = OutputCompiler(max_repairs_per_unit=0).compile_blueprint(bp)
    assert comp.passed is False
    assert comp.units["u0"].status == UnitStatus.VERIFIED
    assert comp.units["u1"].status == UnitStatus.FAILED


def test_e22_coverage_verifier_integrity_and_iiec_confidence_kind() -> None:
    from benchmarks.iiec.adapters.native import NativeHCIRAdapter
    from benchmarks.iiec.contracts import ObservationRef, TaskInput, sha256_hex

    proc = subprocess.run(
        [sys.executable, "scripts/verify_cu_coverage.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    fake_turn = SimpleNamespace(
        epistemic_state=SimpleNamespace(confidence=0.81, confidence_kind="calibrated_empirical"),
        confidence_kind="calibrated_empirical",
        response_text="42",
        is_success=True,
        pending_intervention=False,
        turn_status="committed",
        provenance_kind="exact",
        derivation=("d1",),
        cited_source_ids=("src_1",),
        steps_executed=1,
        memory_commit_status="read_only_skipped",
    )
    adapter = NativeHCIRAdapter.__new__(NativeHCIRAdapter)
    adapter._system = SimpleNamespace(
        process_dialogue=lambda *a, **kw: fake_turn,
        workspace=SimpleNamespace(graph=SimpleNamespace(nodes={})),
    )
    adapter._adaptive = False
    adapter._world_id = "w1"
    adapter._tenant_id = "t_e22"
    task = TaskInput(
        episode_id="ep_e22",
        family_id="fam_1",
        goal="Answer",
        observations=[
            ObservationRef(
                source_id="src_1", kind="fact", digest=sha256_hex({"v": 42}), content={"v": 42}
            )
        ],
    )
    cand = adapter.run_episode(
        task,
        SimpleNamespace(public_observations=lambda: task.observations),  # type: ignore[arg-type]
    )
    assert cand.confidence_kind == "calibrated_empirical"


@pytest.mark.asyncio
async def test_e23_audio_stream_preserves_session_id_and_hub_isolation() -> None:
    node = AudioInputNode("aud_e23")
    published: list[Message] = []

    async def _pub(_topic: str, msg: Message) -> None:
        published.append(msg)

    async def _req(_topic: str, msg: Message, timeout: float = 3.0) -> Message:
        published.append(msg)
        return msg.create_response({"speaker_id": "s1", "speaker_name": "Alice", "confidence": 0.9})

    node.bus = SimpleNamespace(publish=_pub, request=_req)
    node._transcribe_pcm = AsyncMock(return_value="status check")  # type: ignore[method-assign]
    await node.handle_stream(
        Message(
            type=MessageType.EVENT,
            source_node_id="mic",
            tenant_id="t:e23",
            session_id="sess:orig",
            device_id="d1",
            topic="sensory.audio.stream",
            payload={
                "chunk": (b"\x01\x00" * 16000).hex(),
                "is_final": True,
                "principal_id": "alice",
            },
        )
    )
    assert published and all(m.session_id == "sess:orig" for m in published)

    hub = MultimodalStreamHub()
    ws = HCIRWorkspaceState()
    hub.get_or_create_session(ws, tenant_id="t_e23", scene_id="sc1", principal_id="alice")
    assert len(hub.list_sessions_for_tenant("t_e23", principal_id="alice")) == 1
    assert len(hub.list_sessions_for_tenant("t_e23", principal_id="bob")) == 0


def test_e24_local_sqlite_reopen_and_isolation(tmp_path: Path) -> None:
    """Local single-writer SQLite persistence, reopen & tenant isolation (E24 local profile)."""
    from hbllm.hcir.stores import SQLiteSpanStore

    db_path = tmp_path / "e24_local.db"
    st = SQLiteSpanStore(db_path)
    ingest_text(st, b"local sqlite persistence check", tenant_id="t_e24", doc_id="d_e24")
    st.close()
    st2 = SQLiteSpanStore(db_path)
    assert len(st2.list_documents("t_e24")) == 1
    assert len(st2.list_documents("t_other")) == 0
    st2.close()


def test_e24_target_postgres_docker_multiworker() -> None:
    """Target profile E24: requires live reachable Postgres + Docker (never vacuously passes)."""
    import os
    import shutil
    import subprocess

    missing = [
        name
        for name, present in (
            ("docker", shutil.which("docker") is not None),
            ("psql", shutil.which("psql") is not None),
            ("pg_isready", shutil.which("pg_isready") is not None),
        )
        if not present
    ]
    if missing:
        pytest.skip(
            f"BLOCKED_ENV (LOCAL_SINGLE_WRITER_ONLY): missing target tools: {', '.join(missing)}"
        )
    dsn = os.environ.get("HBLLM_DATABASE_URL", "").strip()
    if not dsn.startswith(("postgres://", "postgresql://")):
        pytest.skip("BLOCKED_ENV (LOCAL_SINGLE_WRITER_ONLY): HBLLM_DATABASE_URL not configured")
    probe = subprocess.run(["pg_isready", "-d", dsn], capture_output=True, text=True, timeout=5)
    if probe.returncode != 0:
        pytest.skip(
            f"BLOCKED_ENV (LOCAL_SINGLE_WRITER_ONLY): Postgres unreachable ({probe.stdout.strip()})"
        )
    pytest.skip(
        "BLOCKED_ENV: live Postgres multi-worker harness must be run via integration profile"
    )


@pytest.mark.parametrize("bad_var", [float("nan"), float("inf"), -0.1, "bad", True, None])
def test_e25_safety_arbiter_rejects_invalid_uncertainty(bad_var: object) -> None:
    ok, req = ValueUncertaintyArbiter().evaluate_action_safety(
        action_id="a_e25",
        action_type="motor.act",
        expected_value=1.0,
        epistemic_variance=bad_var,  # type: ignore[arg-type]
        is_hazard_cone=True,
    )
    assert ok is False and req is not None


def test_e26_personalization_slug_collision_and_style_safety_floor() -> None:
    assert _slug("a-b") != _slug("a_b")
    prof = PersonalizationProfile(
        tenant_id="t_e26", user_id="alice", device_id="default", verbosity=0.1
    )
    out = PersonalizationService.apply_response_style(
        "Flow steady. Warning: action cannot proceed without approval.\n\n[Grounded in: doc_1]",
        prof,
    )
    assert "Warning: action cannot proceed without approval." in out
    assert "[Grounded in: doc_1]" in out


@pytest.mark.asyncio
async def test_e27_executive_runtime_consolidation_requires_explicit_bool_flags() -> None:
    class _Cortex:
        def __init__(self) -> None:
            self.successful_trajectories = [
                SimpleNamespace(terminal_reward=1.5, verified=True),
                SimpleNamespace(terminal_reward=1.5, verified=True, outcome_verified="true"),
                SimpleNamespace(terminal_reward=1.5, verified=True, outcome_verified=True),
            ]
            self.replayed: list[float] = []

        def replay_forward_and_reverse(self, _traj: object, terminal_reward: float = 0.0) -> None:
            self.replayed.append(terminal_reward)

    ws = HCIRWorkspaceState()
    rt = ExecutiveRuntime(services=KernelServices.create_default(workspace=ws))
    rt._state = RuntimeState(tenant_id="t_e27")
    cortex = _Cortex()
    rt.attach_episodic_cortex(cortex)
    journal: list[dict[str, object]] = []
    rt._record_journal_event = lambda **kw: journal.append(kw["data"])  # type: ignore[method-assign]
    await rt.run_offline_consolidation()
    assert cortex.replayed == [1.5]
    assert journal[-1]["stages"]["hippocampal_replay"]["rejected_unverified"] == 2  # type: ignore[index]


@pytest.mark.asyncio
async def test_e28_scheduler_dict_outcome_and_deadline_expiry() -> None:
    sched = ServingTaskScheduler(max_concurrent_llm=1)
    await sched.start(num_workers=1)
    try:

        async def _fail_dict() -> dict[str, str]:
            return {"status": "failed", "error": "boom"}

        tid_fail = await sched.submit_background(_fail_dict(), name="e28_fail")
        await asyncio.sleep(0.1)
        assert sched.get_task_status(tid_fail) == TaskState.FAILED

        async def _blocker() -> str:
            await asyncio.sleep(0.25)
            return "ok"

        async def _late() -> str:
            raise AssertionError("Expired task must not run")

        await sched.submit_background(_blocker(), name="e28_blk")
        tid_exp = await sched.submit_background(
            _late(), name="e28_exp", deadline_mono=time.monotonic() + 0.05
        )
        await asyncio.sleep(0.45)
        assert sched.get_task_status(tid_exp) == TaskState.EXPIRED
    finally:
        await sched.stop()


@pytest.mark.asyncio
async def test_e29_proactive_event_audience_isolation() -> None:
    sse = SSEChannel()
    _, q_alice = sse.subscribe("t_e29", principal_id="alice")
    _, q_bob = sse.subscribe("t_e29", principal_id="bob")
    await sse.push(
        ProactiveEvent(
            tenant_id="t_e29",
            principal_id="alice",
            audience="principal",
            title="Private Alert",
            body="secret",
        )
    )
    assert q_alice.qsize() == 1
    assert q_bob.qsize() == 0
    sse.remove_tenant("t_e29")


def test_e30_autonomy_tracker_rejects_string_false_outcome() -> None:
    with pytest.raises((TypeError, ValueError)):
        EpistemicCalibrator().evaluate_calibration("e30", [0.9], ["false"])  # type: ignore[list-item]


def test_e31_attention_bounded_conflict_reserved_readonly() -> None:
    ws = HCIRWorkspaceState()
    ops: list[TransactionOperation] = []
    for i in range(6):
        g = GoalNode(
            id=f"g_e31_{i}",
            description=f"G{i}",
            priority=0.9,
            scope=Scope(tenant_id="t_e31", user_id="alice", security_level=SecurityLevel.USER),
        )
        ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=g.id, node_data=g.model_dump(mode="json")
            )
        )
    err = PredictionErrorNode(
        id="err_e31",
        predicted_value="ok",
        observed_value="fault",
        error_magnitude=0.3,
        scope=Scope(tenant_id="t_e31", user_id="alice", security_level=SecurityLevel.USER),
    )
    ops.append(
        TransactionOperation(
            op=TransactionOp.UPSERT_NODE, node_id=err.id, node_data=err.model_dump(mode="json")
        )
    )
    ws.commit_operations(ops, author="e31")
    ws.attention = Attention(salience=0.42)
    ag = AttentionManager(ws).recompute_attention(
        tenant_id="t_e31",
        principal_id="alice",
        max_focus_nodes=3,
        conflict_reserve=1,
        read_only=True,
    )
    assert len(ag.focus_nodes) == 3
    assert "err_e31" in ag.focus_nodes
    assert ws.attention.salience == 0.42


@pytest.mark.asyncio
async def test_e32_emotion_endpoint_scoped_and_honest_unloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(emotion_mod, "get_brain", lambda: SimpleNamespace(tenant_id="other"))
    monkeypatch.setattr(
        "hbllm.serving.state._state",
        {"plugin_manager": SimpleNamespace(_loaded_nodes=[])},
    )
    req = SimpleNamespace(state=SimpleNamespace(tenant_id="t_e32", principal_id="alice"))
    out = await emotion_mod.get_emotion_state(req, agent_name="assistant")  # type: ignore[arg-type]
    assert out["status"] == "not_loaded"
    assert out["measured"] is False
    assert out["valence"] is None
    assert out["emotion_label"] == "unavailable"


def test_e33_siglip_offline_default_and_projector_read_grant() -> None:
    assert SigLIPVisionProvider()._local_files_only is True
    ws = HCIRWorkspaceState()
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=EventNode(
                    id="ev_e33",
                    event_kind="sensory_temp",
                    event_data={"value": 5.0},
                    scope=Scope(tenant_id="t_e33"),
                ),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=GroundedConceptNode(
                    id="gc_e33",
                    concept_name="priv",
                    feature_prototype={
                        "sensory_ast": {
                            "op": "constant",
                            "id": "p1",
                            "channel_id": "c",
                            "modality": "thermal",
                            "mean": 99.0,
                        }
                    },
                    scope=Scope(tenant_id="t_e33"),
                    properties={"owner_principal_id": "bob"},
                ),
            ),
            TransactionOperation(
                op=TransactionOp.ADD_EDGE,
                edge=HCIREdge(
                    id="e_e33",
                    edge_type=HCIREdgeType.INSTANCE_OF,
                    sources=["ev_e33"],
                    targets=["gc_e33"],
                ),
            ),
        ],
        author="e33",
        tenant_id="t_e33",
    )
    ev = ws.graph.get_node("ev_e33")
    assert isinstance(ev, EventNode)
    assert _resolve_sensory_node(ws.graph, ev, tenant_id="t_e33", principal_id="alice").mean != 99.0
    assert _resolve_sensory_node(ws.graph, ev, tenant_id="t_e33", principal_id="bob").mean == 99.0


@pytest.mark.asyncio
async def test_e34_event_bus_blocks_private_events_from_unscoped_subscribers() -> None:
    bus = KernelEventBus()
    unscoped: list[KernelEvent] = []
    tenant_wc: list[KernelEvent] = []
    alice: list[KernelEvent] = []
    bus.subscribe("memory.updated", unscoped.append)
    bus.subscribe("memory.*", tenant_wc.append, tenant_id="t_e34")
    bus.subscribe("memory.updated", alice.append, tenant_id="t_e34", principal_id="alice")
    bus.publish(KernelEvent(event_type="memory.updated", tenant_id="t_e34", principal_id="alice"))
    assert unscoped == [] and tenant_wc == [] and len(alice) == 1
    assert bus.get_history(tenant_id="t_e34") == []


@pytest.mark.asyncio
async def test_e35_multi_agent_coordinator_rejects_forged_result_and_missing_transport() -> None:
    coord = MultiAgentCoordinator(AgentIdentity(agent_id="c_e35", name="c"))
    coord.register_peer(AgentIdentity(agent_id="peer_ok", name="ok", capabilities=["cap"]))
    task = DelegationTask(task_id="t_e35", description="work", required_capabilities=["cap"])
    with pytest.raises(RuntimeError, match="transport"):
        await coord.delegate_task(task, timeout_s=0.1)

    fut: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
    task.delegated_to = "peer_ok"
    coord._delegations["t_forged"] = task
    coord._delegation_futures["t_forged"] = fut
    await coord._handle_result(
        AgentMessage(
            message_type=AgentMessageType.RESULT,
            sender_id="peer_evil",
            recipient_id="c_e35",
            payload={"task_id": "t_forged", "result": {"ok": True}},
        )
    )
    assert not fut.done()


def test_e36_output_compiler_scaffold_separation_html_escape_and_zero_llm() -> None:
    bp = ArtifactBlueprint(
        blueprint_id="bp_e36",
        tenant_id="t_e36",
        doc_id="doc_e36",
        title="E36",
        target_format=ArtifactFormat.PYTHON,
        units=(
            ArtifactUnitSpec(
                unit_id="u_py",
                title="Mod",
                ordinal=0,
                artifact_format=ArtifactFormat.PYTHON,
                target_tokens_est=4096,
                exported_symbols=("run_it",),
            ),
        ),
    )
    res = OutputCompiler().compile_blueprint(bp)
    u = res.units["u_py"]
    assert u.is_scaffold is True and u.substantive_verified is False
    assert u.in_memory_content is not None
    assert "Specification trace [" not in u.in_memory_content
    assert "ARTIFACT_STATUS: SCAFFOLD" in u.in_memory_content
    ast.parse(u.in_memory_content)

    html_ctx = SynthesisContext(
        blueprint_id="bp_e36",
        tenant_id="t_e36",
        unit=ArtifactUnitSpec(
            unit_id="u_h",
            title="<script>x</script>",
            ordinal=1,
            artifact_format=ArtifactFormat.HTML,
        ),
        contract_slice="",
        upstream_exports={},
        seam_tail="",
        evidence_brief="",
    )
    rendered = DeterministicArtifactSynthesizer()._synth_html(html_ctx)
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered

    forbidden = ("import openai", "from openai", "import anthropic", "import litellm")
    hits = [
        str(p)
        for p in Path("hbllm/hcir").rglob("*.py")
        if any(f in p.read_text(encoding="utf-8") for f in forbidden)
    ]
    assert hits == []


def test_e37_document_extractors_content_hash_xxe_and_traversal() -> None:
    d1 = extract_epub_bytes(_build_zip({"a.xhtml": b"<p>One</p>"}), source_name="s.epub")
    d2 = extract_epub_bytes(_build_zip({"a.xhtml": b"<p>Two</p>"}), source_name="s.epub")
    assert d1.doc_id != d2.doc_id

    xxe = _build_zip({"word/document.xml": b'<!DOCTYPE foo [<!ENTITY x "1">]><w/>'})
    with pytest.raises(ValueError, match="DTD/entity"):
        extract_docx_bytes(xxe, source_name="bad.docx")

    with pytest.raises(ValueError, match="traversal"):
        extract_epub_bytes(_build_zip({"../x.xhtml": b"<p>x</p>"}), source_name="bad.epub")

    xlsx = _build_zip(
        {
            "xl/worksheets/sheet1.xml": (
                b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                b'<sheetData><row r="1"><c r="A1"><f>1+2</f><v>3</v></c></row></sheetData>'
                b"</worksheet>"
            )
        }
    )
    dx = extract_xlsx_bytes(xlsx, source_name="calc.xlsx")
    assert dx.metadata["formula_provenance"] == "cached_values_only"


@pytest.mark.asyncio
async def test_e38_studio_kg_surfaces_backend_error_instead_of_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = SimpleNamespace(state=SimpleNamespace(tenant_id="t_e38", user_id="alice"))
    monkeypatch.setattr(kg_mod, "get_brain", lambda: None)
    with pytest.raises(HTTPException) as exc:
        await kg_mod.get_knowledge_graph_entities(req)  # type: ignore[arg-type]
    assert exc.value.status_code == 503


def test_e39_temporal_span_validation_and_scheduler_generation() -> None:
    s_wall = TemporalSpan(10.0, 12.0, ClockDomain.WALL_UTC)
    s_mono = TemporalSpan(10.0, 12.0, ClockDomain.MONOTONIC)
    assert s_wall.comparable_with(s_mono) is False
    with pytest.raises(ValueError):
        TemporalSpan(5.0, 4.0, ClockDomain.WALL_UTC)

    t = ScheduledTask(
        id="t_e39",
        name="gen",
        tenant_id="t_e39",
        principal_id="alice",
        generation=2,
    )
    assert t.tenant_id == "t_e39" and t.principal_id == "alice" and t.generation == 2


def test_e40_math_units_document_constraints_and_planning_infeasibility() -> None:
    need = compute_math_eval(
        "units * per_unit",
        quantities={"units": {"value": 4, "unit": ""}, "per_unit": {"value": 25, "unit": "kg"}},
        exact=True,
    )
    assert need["ok"] is True and need["value"] == 100 and need["unit"] == "kg"

    store = InMemorySpanStore()
    ingest_text(store, b"Max payload capacity is 80 kg.", tenant_id="t_e40", doc_id="spec_e40")
    assert len(store.list_documents("t_e40")) == 1

    infeasible = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.validate",
            arguments={"preconditions": {"energy_required": 100}, "energy_available": 80},
        )
    )
    assert infeasible.status == CapabilityStatus.VALIDATION_FAILED
    assert infeasible.output["valid"] is False

    plan = typed_conclusions_to_response_plan(
        [
            TypedConclusion(
                identity=CanonicalConclusionIdentity(
                    subject="load", predicate="mass", object_value="100 kg"
                ),
                kind=ConclusionKind.INFERENCE,
                truth_value=EpistemicTruthValue.TRUE,
                evidence_ids=("spec_e40",),
                derivation_ids=("math_e40",),
                confidence=1.0,
            )
        ]
    )
    assert "math_e40" in plan.proof_ids


@pytest.mark.asyncio
async def test_e41_full_cognitive_cycle_authority_chain_and_isolation() -> None:
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    bus = KernelEventBus()
    alice_events: list[KernelEvent] = []
    bob_events: list[KernelEvent] = []
    bus.subscribe("turn.*", alice_events.append, tenant_id="t_e41", principal_id="alice")
    bus.subscribe("turn.*", bob_events.append, tenant_id="t_e41", principal_id="bob")
    try:
        sys_t = reg.get_or_create("t_e41")
        ws = sys_t.workspace

        # 0. Real CognitiveSystem same-turn dialogue execution
        turn_res = await reg.process_dialogue(
            "t_e41", "What is 2 + 3?", session_id="s_shared", principal=_principal("alice")
        )
        assert turn_res is not None

        # 1. Read-only math + plan validation (zero mutation)
        math_res = compute_math_eval("2 + 3", exact=True)
        assert math_res["value"] == 5
        plan_res = execute_planning_capability(
            CapabilityCall(
                capability_name="planning.validate",
                arguments={"preconditions": {"energy_required": 2}, "energy_available": 5},
            )
        )
        assert plan_res.status == CapabilityStatus.SUCCESS

        # 2. Authorized transactional commit + scoped event notification
        alice = _principal("alice")
        bob = _principal("bob")
        node = ConceptNode(
            id="c_e41_alice",
            label="verified_step",
            scope=Scope(tenant_id="t_e41", user_id="alice"),
            provenance=Provenance(created_by="e41", source_node="e41"),
        )
        receipt = ws.commit_operations(
            [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=node)],
            author="e41",
            tenant_id="t_e41",
        )
        assert receipt.is_committed is True
        bus.publish(
            KernelEvent(event_type="turn.committed", tenant_id="t_e41", principal_id="alice")
        )
        reg.record_session_turn("t_e41", "s_shared", "assistant", "step ok", principal=alice)

        # 3. Consolidation rejects unverified trajectory
        rt = ExecutiveRuntime(services=KernelServices.create_default(workspace=ws))
        rt._state = RuntimeState(tenant_id="t_e41")
        replayed: list[object] = []
        rt.attach_episodic_cortex(
            SimpleNamespace(
                successful_trajectories=[SimpleNamespace(terminal_reward=1.0, verified=True)],
                replay_forward_and_reverse=lambda tr, terminal_reward=0.0: replayed.append(tr),
            )
        )
        await rt.run_offline_consolidation()
        assert replayed == []

        # 4. Concurrent principal isolation verified
        assert len(alice_events) == 1
        assert bob_events == []
        assert reg.get_session_turns("t_e41", "s_shared", principal=bob) == []
        assert math.isfinite(float(math_res["value"]))
    finally:
        reg.close_all()

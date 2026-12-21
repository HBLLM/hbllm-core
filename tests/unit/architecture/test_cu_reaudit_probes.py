"""Behavioral regression probes for CU-R02..CU-R12 post-implementation re-audit residuals.

Q1 probes run without xfail once Phase Q1 fixes are applied.
Q2/Q3 probes remain strict xfail until Phases Q2/Q3 close them.
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource
from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
from hbllm.hcir.grounding.epistemics.calibration import EvidenceCalibrator
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.types import TrustTier
from hbllm.network.messages import Message, MessageType
from hbllm.perception.audio_in_node import AudioInputNode
from hbllm.perception.conversation_turn import ConversationTurnManager, TurnState
from hbllm.serving import state as serving_state
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.studio import helpers as studio_helpers
from hbllm.serving.studio.multimodal import MultimodalStreamHub


def test_cu_r02_studio_shares_canonical_registry_workspace() -> None:
    """CU-R02: resolve_studio_workspace must return the canonical CognitiveSystem workspace."""
    orig_state = dict(serving_state._state)
    reg = CognitiveSystemRegistry(base_memory_dir=None)
    try:
        serving_state._state["cognitive_registry"] = reg
        serving_state._state.pop("brain", None)
        serving_state._state.pop("cognitive_system", None)
        serving_state._state.pop("studio_workspaces", None)
        ws_studio = studio_helpers.resolve_studio_workspace("tenant_cu_r02")
        sys_chat = reg.get_or_create("tenant_cu_r02")
        assert ws_studio is sys_chat.workspace
    finally:
        reg.close_all()
        serving_state._state.clear()
        serving_state._state.update(orig_state)


def test_cu_r06_conversation_turn_isolates_principal_and_device() -> None:
    """CU-R06: same (tenant, session) with different principals/devices stay isolated."""

    async def _run() -> None:
        mgr = ConversationTurnManager()
        mgr.bus = SimpleNamespace(publish=AsyncMock())
        await mgr._on_wake_word(
            Message(
                type=MessageType.EVENT,
                source_node_id="mic",
                tenant_id="t1",
                session_id="s1",
                device_id="dev_a",
                topic="sensory.wake_word",
                payload={"principal_id": "alice"},
            )
        )
        assert (
            mgr.get_session_state("t1", "s1", principal_id="alice", device_id="dev_a")
            == TurnState.LISTENING
        )
        assert (
            mgr.get_session_state("t1", "s1", principal_id="bob", device_id="dev_a")
            == TurnState.IDLE
        )
        assert (
            mgr.get_session_state("t1", "s1", principal_id="alice", device_id="dev_b")
            == TurnState.IDLE
        )
        await mgr.on_stop()

    asyncio.run(_run())


def test_cu_r06_audio_stream_preserves_original_session_id() -> None:
    """CU-R06: audio_in_node internal buffer key must not leak into outbound session_id."""

    async def _run() -> None:
        node = AudioInputNode("aud_r06")
        published: list[Message] = []

        async def _pub(topic: str, msg: Message) -> None:
            published.append(msg)

        async def _req(topic: str, msg: Message, timeout: float = 3.0) -> Message:
            published.append(msg)
            return msg.create_response(
                {"speaker_id": "s1", "speaker_name": "Alice", "confidence": 0.9}
            )

        node.bus = SimpleNamespace(publish=_pub, request=_req)
        node._transcribe_pcm = AsyncMock(return_value="hello secret")  # type: ignore[method-assign]
        msg = Message(
            type=MessageType.EVENT,
            source_node_id="mic",
            tenant_id="t:1",
            session_id="sess:orig",
            device_id="d1",
            topic="sensory.audio.stream",
            payload={
                "chunk": (b"\x01\x00" * 16000).hex(),
                "is_final": True,
                "principal_id": "alice",
            },
        )
        await node.handle_stream(msg)
        assert published
        assert all(m.session_id == "sess:orig" for m in published)
        assert all(m.tenant_id == "t:1" for m in published)

    asyncio.run(_run())


def test_cu_r06_multimodal_hub_scopes_by_principal() -> None:
    """CU-R06: MultimodalStreamHub must not enumerate or broadcast another principal's scene."""
    from hbllm.hcir.workspace import HCIRWorkspaceState

    hub = MultimodalStreamHub()
    ws = HCIRWorkspaceState()
    hub.get_or_create_session(ws, tenant_id="t1", scene_id="s1", principal_id="alice")
    bob_sessions = hub.list_sessions_for_tenant("t1", principal_id="bob")
    alice_sessions = hub.list_sessions_for_tenant("t1", principal_id="alice")
    assert len(alice_sessions) == 1
    assert len(bob_sessions) == 0


def test_cu_r04_empty_text_terminal_status_not_dropped() -> None:
    """CU-R04: empty-text terminal status must return tuple, never fall through to brain."""
    from hbllm.serving import api as api_mod

    orig_state = dict(serving_state._state)
    try:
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
        serving_state._state["cognitive_system"] = fake_sys
        serving_state._state["cognitive_registry"] = CognitiveSystemRegistry(base_memory_dir=None)
        res = asyncio.run(api_mod._try_pure_hcir_chat_result("t1", "forbidden"))
        assert res is not None
        assert res[4] == "denied"
    finally:
        serving_state._state.clear()
        serving_state._state.update(orig_state)


def test_mm039_mm044_siglip_offline_and_projector_read_grant() -> None:
    """MM-039 & MM-044: SigLIP defaults offline-only; projector checks prototype read grants."""
    from hbllm.hcir.grounding.sensory.projector import _resolve_sensory_node
    from hbllm.hcir.nodes import EventNode, GroundedConceptNode, HCIREdgeType
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.hcir.workspace import HCIRWorkspaceState
    from hbllm.perception.providers.siglip_provider import SigLIPVisionProvider

    provider = SigLIPVisionProvider()
    assert provider._local_files_only is True

    ws = HCIRWorkspaceState()
    ev = EventNode(
        id="ev1",
        event_kind="sensory_temp",
        event_data={"value": 5.0},
        scope=Scope(tenant_id="t1"),
    )
    proto = GroundedConceptNode(
        id="gc_priv",
        concept_name="secret",
        feature_prototype={
            "sensory_ast": {
                "op": "constant",
                "id": "p1",
                "channel_id": "c",
                "modality": "thermal",
                "mean": 99.0,
            }
        },
        scope=Scope(tenant_id="t1"),
        properties={"owner_principal_id": "bob"},
    )
    from hbllm.hcir.graph import HCIREdge

    ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=proto),
            TransactionOperation(
                op=TransactionOp.ADD_EDGE,
                edge=HCIREdge(
                    id="e1",
                    edge_type=HCIREdgeType.INSTANCE_OF,
                    sources=["ev1"],
                    targets=["gc_priv"],
                ),
            ),
        ],
        author="test_mm044",
        tenant_id="t1",
    )
    stored_ev = ws.graph.get_node("ev1")
    assert isinstance(stored_ev, EventNode)
    # Alice must NOT read Bob's private prototype AST; Bob CAN read it.
    resolved_alice = _resolve_sensory_node(
        ws.graph, stored_ev, tenant_id="t1", principal_id="alice"
    )
    resolved_bob = _resolve_sensory_node(ws.graph, stored_ev, tenant_id="t1", principal_id="bob")
    assert resolved_alice.mean != 99.0
    assert resolved_bob.mean == 99.0


@pytest.mark.asyncio
async def test_cu_r07_registry_rejects_anonymous_mutation_and_nested_spoof() -> None:
    """CU-R07: mutating capability requires non-anonymous principal; cancel_event stops execution."""
    reg = CognitiveSystemRegistry(base_memory_dir=None)
    try:
        res_anon = await reg.execute_capability(
            "t1", "memory.store", {"content": "x", "nested": {"principal_id": "admin"}}
        )
        assert res_anon["status"] == "denied"

        cancel = threading.Event()
        cancel.set()
        member = PrincipalContext(
            principal_id="alice",
            role_tag="member",
            trust_tier=TrustTier.MEMBER,
            auth_method="jwt",
            auth_confidence=1.0,
        )
        res_cancel = await reg.execute_capability(
            "t1",
            "math.eval",
            {"expression": "1+1"},
            principal=member,
            read_only=True,
            cancel_event=cancel,
        )
        assert res_cancel["status"] == "cancelled"
    finally:
        reg.close_all()


@pytest.mark.asyncio
async def test_cu_r11_event_bus_blocks_private_events_from_unscoped_exact_wait_and_history() -> (
    None
):
    """CU-R11: unscoped exact subscribers, wait_for, and tenant-only history must not leak private events."""
    bus = KernelEventBus()
    unscoped_exact: list[KernelEvent] = []
    tenant_only_wc: list[KernelEvent] = []
    alice_exact: list[KernelEvent] = []

    bus.subscribe("memory.updated", unscoped_exact.append)
    bus.subscribe("memory.*", tenant_only_wc.append, tenant_id="t1")
    bus.subscribe("memory.updated", alice_exact.append, tenant_id="t1", principal_id="alice")

    private_ev = KernelEvent(event_type="memory.updated", tenant_id="t1", principal_id="alice")
    bus.publish(private_ev)

    assert unscoped_exact == []
    assert tenant_only_wc == []
    assert len(alice_exact) == 1
    # Tenant-only history MUST exclude private principal events
    assert bus.get_history(tenant_id="t1") == []
    assert len(bus.get_history(tenant_id="t1", principal_id="alice")) == 1
    # Unscoped wait_for MUST NOT receive private principal event
    waiter = asyncio.create_task(bus.wait_for("memory.updated", timeout_ms=50))
    await asyncio.sleep(0.01)
    bus.publish(private_ev)
    with pytest.raises((TimeoutError, asyncio.TimeoutError)):
        await waiter


@pytest.mark.xfail(strict=True, reason="CU-R10 residual — remediate in Phase Q2")
def test_cu_r10_builtin_platt_profile_must_not_claim_calibrated_posterior() -> None:
    cal = EvidenceCalibrator()
    rec = EvidenceRecord(
        evidence_id="e1",
        observation_id="o1",
        source_channel_id="ch1",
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
    out = cal.calibrate_record(rec)
    assert out.confidence_kind != "calibrated_posterior"


@pytest.mark.xfail(strict=True, reason="CU-R08 residual — remediate in Phase Q2")
def test_cu_r08_executive_runtime_requires_explicit_verified_flags() -> None:
    import inspect
    from pathlib import Path

    from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime

    src = Path(inspect.getfile(ExecutiveRuntime)).read_text(encoding="utf-8")
    assert 'getattr(traj, "verified", True)' not in src
    assert 'getattr(traj, "outcome_verified", True)' not in src

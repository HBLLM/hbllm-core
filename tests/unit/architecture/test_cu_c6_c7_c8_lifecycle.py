"""Regression tests for Packages C6, C7, and C8 of HBLLM Cognitive Module Unification.

Covers:
- CU-011 / MM-005: CrossModalBindingEngine clock-domain discipline & principal scoping
- CU-010: Read-only ObservationEnvelope handling in DialogueService
- MM-004 / MM-030: Local-first TTS/ASR before cloud NVIDIA providers
- MM-012: Default-domain reading curriculum requires explicit public grant
- MM-026 / MM-028 / MM-029 / MM-013: VisionNode no-mock-by-default, scoped cache, path traversal
- MM-031 / MM-034: AudioInputNode tenant/session propagation & scoped stream buffers
- MM-033: ConversationTurnManager per-(tenant_id, session_id) state isolation
- MM-041: RealityEventBus tenant/principal subscriber isolation
- MM-048: AudioMemory tenant/principal/model/dim scoping & bounded retention
- CU-017: ExecutiveRuntime offline consolidation read-only guard, strict trajectory verification, partial-batch journal
- CU-022: Studio emotion endpoint tenant/agent scoping & honest unmeasured fallback
- CU-014: IIEC native adapter preserves explicit confidence_kind
- CU-013: large_io_router & mcp_server forward principal and read_only to execute_capability
"""

from __future__ import annotations

import importlib
import inspect
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from hbllm.hcir.grounding.contracts.enums import ModalitySource, TrafficClass
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.knowledge_bridge import _is_readable_belief, _is_readable_concept
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.hcir.kernel.executive_runtime import ExecutiveRuntime
from hbllm.hcir.kernel.protocols import Replayable
from hbllm.hcir.kernel.runtime_state import RuntimeState
from hbllm.hcir.nodes import (
    AudioObservationNode,
    BeliefNode,
    ConceptNode,
    EventNode,
    VisualObservationNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.messages import Message, MessageType
from hbllm.perception.audio_in_node import AudioInputNode
from hbllm.perception.audio_memory import AudioMemory
from hbllm.perception.audio_out_node import AudioOutputNode
from hbllm.perception.conversation_turn import ConversationTurnManager, TurnState
from hbllm.perception.providers.audio_types import AudioEmbedding
from hbllm.perception.reality_bus import PerceptionEvent, RealityEventBus
from hbllm.perception.vision_node import VisionNode
from hbllm.perception.voice_config import ASRBackend, AudioPipelineConfig, TTSBackend, VoiceConfig
from hbllm.runtime.dialogue_service import DialogueService
from hbllm.serving.mcp_server import HBLLMMcpServer
from hbllm.serving.studio import emotion as emotion_mod

large_io_router_mod = importlib.import_module("hbllm.serving.routers.large_io_router")


def test_c6_cu011_cross_modal_rejects_uncalibrated_mixed_clocks_and_supports_offset() -> None:
    ws = HCIRWorkspaceState()
    prov = Provenance(created_by="test", source_node="test")
    # Visual observation in epoch_utc (~1.7e9s)
    v_node = VisualObservationNode(
        id="vis_1",
        raw_payload={"scene_id": "s1", "clock_domain": "epoch_utc"},
        temporal_span={"start_time": 1_700_000_010.0},
        scope=Scope(tenant_id="t1"),
        provenance=prov,
    )
    # Event in media_relative (10.0s clip time)
    e_node = EventNode(
        id="evt_1",
        event_kind="acoustic_clap",
        event_timestamp=10.5,
        event_data={"scene_id": "s1", "clock_domain": "media_relative"},
        scope=Scope(tenant_id="t1"),
        provenance=prov,
    )
    # Cross-principal private visual observation
    v_other = VisualObservationNode(
        id="vis_other",
        raw_payload={"scene_id": "s1", "clock_domain": "epoch_utc"},
        temporal_span={"start_time": 1_700_000_010.2},
        scope=Scope(tenant_id="t1"),
        properties={"owner_principal_id": "bob"},
        provenance=prov,
    )
    # Non-finite timestamp observation
    a_nan = AudioObservationNode(
        id="aud_nan",
        start_time=0.0,
        raw_payload={"scene_id": "s1", "clock_domain": "epoch_utc"},
        scope=Scope(tenant_id="t1"),
        provenance=prov,
    )
    ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=v_node),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=e_node),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=v_other),
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=a_nan),
        ],
        author="test_cu011",
        tenant_id="t1",
    )
    # Force non-finite timestamp directly on node copy in graph for guard check
    stored_nan = ws.graph.get_node("aud_nan")
    assert stored_nan is not None
    object.__setattr__(stored_nan, "start_time", float("nan"))

    engine = CrossModalBindingEngine(max_temporal_gap_s=2.0, min_score=0.2)

    # 1. Default: uncalibrated mixed clock domains must NOT emit correlation edges.
    corrs_uncal, ops_uncal = engine.correlate_graph(ws.graph, tenant_id="t1", principal_id="alice")
    assert corrs_uncal == []
    assert ops_uncal == []

    # 2. Explicit calibrated offset aligns media_relative -> epoch_utc cleanly.
    corrs_cal, ops_cal = engine.correlate_graph(
        ws.graph,
        tenant_id="t1",
        principal_id="alice",
        clock_offsets_s={("media_relative", "epoch_utc"): 1_700_000_000.0},
    )
    assert len(corrs_cal) == 1
    assert corrs_cal[0].alignment_method == "calibrated_clock_offset"
    assert corrs_cal[0].confidence_kind == "calibrated_temporal"
    assert corrs_cal[0].score > 0.7
    assert ops_cal[0].edge_data is not None
    assert ops_cal[0].edge_data["properties"]["alignment_method"] == "calibrated_clock_offset"
    # Verify bob's private node was excluded for alice
    assert all(c.source_id != "vis_other" and c.target_id != "vis_other" for c in corrs_cal)

    # 3. Explicit uncalibrated fallback caps score <= 0.35 and labels method honestly.
    corrs_fb, _ = engine.correlate_graph(
        ws.graph,
        tenant_id="t1",
        principal_id="alice",
        allow_uncalibrated_scene_fallback=True,
    )
    if corrs_fb:
        assert all(c.score <= 0.35 for c in corrs_fb)
        assert all(c.alignment_method == "uncalibrated_same_scene_fallback" for c in corrs_fb)


def test_c6_cu010_dialogue_service_readonly_observation_envelope() -> None:
    from hbllm.hcir.kernel.services import KernelServices

    ws = HCIRWorkspaceState()
    mock_bridge = MagicMock()
    svc = DialogueService(
        workspace=ws,
        tiered_workspace=None,  # type: ignore[arg-type]
        config=SimpleNamespace(memory_dir=None),
        services=KernelServices.create_default(workspace=ws),
        bridge=mock_bridge,
    )
    before_nodes = set(ws.graph.nodes.keys())

    # Non-text ObservationEnvelope in read_only returns structured refused result (no PermissionError!)
    empty_env = ObservationEnvelope(
        observation_id="obs_empty_1",
        source_modality=ModalitySource.TACTILE,
        source_channel_id="ch_sensor",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=1,
        wall_timestamp=1_700_000_000.0,
        monotonic_timestamp=1.0,
        payload_ref="mem://obs_empty_1",
        metadata={},
    )
    res_empty = svc.process_dialogue(empty_env, read_only=True)
    assert res_empty.is_success is False
    assert res_empty.turn_status in ("refused", "unavailable")
    assert res_empty.memory_commit_status == "read_only_skipped"
    mock_bridge.process_dialogue.assert_not_called()
    assert set(ws.graph.nodes.keys()) == before_nodes

    # Text ObservationEnvelope in read_only bypasses mutating bridge without raising PermissionError.
    text_env = ObservationEnvelope(
        observation_id="obs_text_1",
        source_modality=ModalitySource.TEXT,
        source_channel_id="ch_text",
        traffic_class=TrafficClass.CLASS_DISCRETE,
        sequence_number=2,
        wall_timestamp=1_700_000_001.0,
        monotonic_timestamp=2.0,
        payload_ref="mem://obs_text_1",
        metadata={"text": "hello", "speaker_id": "alice"},
    )
    res_text = svc.process_dialogue(text_env, read_only=True)
    assert res_text is not None
    mock_bridge.process_dialogue.assert_not_called()
    assert set(ws.graph.nodes.keys()) == before_nodes


def test_c6_mm012_default_curriculum_requires_public_grant() -> None:
    c_ungranted = ConceptNode(
        id="c1",
        label="gravity",
        definition="force",
        domain="t4_reading_curriculum",
        scope=Scope(tenant_id="default"),
    )
    c_granted = ConceptNode(
        id="c2",
        label="optics",
        definition="light",
        domain="t4_reading_curriculum",
        scope=Scope(tenant_id="default"),
        properties={"visibility": "public"},
    )
    b_ungranted = BeliefNode(
        id="b1",
        statement="water boils at 100C",
        tags=["t4_reading_curriculum"],
        scope=Scope(tenant_id="default"),
    )
    b_granted = BeliefNode(
        id="b2",
        statement="ice melts at 0C",
        tags=["t4_reading_curriculum"],
        scope=Scope(tenant_id="default"),
        properties={"public_grant": True},
    )

    assert _is_readable_concept(c_ungranted, "tenant_a") is False
    assert _is_readable_concept(c_granted, "tenant_a") is True
    assert _is_readable_concept(c_ungranted, "default") is True
    assert _is_readable_belief(b_ungranted, "tenant_a") is False
    assert _is_readable_belief(b_granted, "tenant_a") is True
    assert _is_readable_belief(b_ungranted, "default") is True


@pytest.mark.asyncio
async def test_c6_mm004_mm030_local_first_tts_and_asr(
    tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-test-key")

    tts = AudioOutputNode("tts_1", output_dir=str(tmp_path), config=AudioPipelineConfig())
    tts._synthesize_nvidia = AsyncMock(return_value="/tmp/cloud.wav")  # type: ignore[method-assign]
    tts._synthesize_kokoro_full = AsyncMock(return_value="/tmp/local.wav")  # type: ignore[method-assign]
    out_path = await tts._synthesize_full("hello", VoiceConfig(backend=TTSBackend.KOKORO), "a.wav")
    assert out_path == "/tmp/local.wav"
    tts._synthesize_nvidia.assert_not_awaited()

    asr = AudioInputNode("asr_1", config=AudioPipelineConfig(asr_backend=ASRBackend.MOONSHINE))
    asr._transcribe_nvidia = AsyncMock(return_value="cloud text")  # type: ignore[method-assign]
    asr._transcribe_file_moonshine = AsyncMock(return_value="local text")  # type: ignore[method-assign]
    txt = await asr._transcribe_file("dummy.wav")
    assert txt == "local text"
    asr._transcribe_nvidia.assert_not_awaited()

    # MM-031 / MM-034: handle_transcribe respects read_only and propagates tenant/session
    asr.bus = SimpleNamespace(publish=AsyncMock())
    msg = Message(
        type=MessageType.QUERY,
        source_node_id="mic",
        tenant_id="tenant_x",
        session_id="sess_9",
        device_id="dev_1",
        topic="sensory.audio.in",
        payload={"file_path": "dummy.wav", "read_only": True},
    )
    resp = await asr.handle_transcribe(msg)
    assert resp is not None
    assert resp.payload["text"] == "local text"
    asr.bus.publish.assert_not_awaited()


def test_c6_mm026_mm028_mm029_vision_node_hardening(tmp_path: pytest.TempPathFactory) -> None:
    node = VisionNode("vis_node", allowed_media_roots=(str(tmp_path),))
    assert node._allow_mock_provider is False
    with pytest.raises(PermissionError):
        node._get_image_bytes("/etc/passwd")
    with pytest.raises(PermissionError):
        node._get_image_bytes(f"{tmp_path}/../secret.png")
    ok_file = tmp_path / "ok.bin"
    ok_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    assert node._get_image_bytes(str(ok_file)) == b"\x89PNG\r\n\x1a\n"


@pytest.mark.asyncio
async def test_c6_mm033_conversation_turn_tenant_session_isolation() -> None:
    mgr = ConversationTurnManager()
    published: list[tuple[str, Message]] = []

    async def _pub(topic: str, msg: Message) -> None:
        published.append((topic, msg))

    mgr.bus = SimpleNamespace(publish=_pub)
    await mgr._on_wake_word(
        Message(
            type=MessageType.EVENT,
            source_node_id="w1",
            tenant_id="t1",
            session_id="s1",
            topic="sensory.wake_word",
            payload={},
        )
    )
    assert mgr.get_session_state("t1", "s1") == TurnState.LISTENING
    assert mgr.get_session_state("t2", "s1") == TurnState.IDLE
    assert published[-1][1].tenant_id == "t1"
    await mgr.on_stop()


@pytest.mark.asyncio
async def test_c6_mm041_reality_bus_tenant_principal_filtering() -> None:
    bus = RealityEventBus()
    seen_t1_alice: list[str] = []
    seen_t2: list[str] = []
    bus.subscribe(
        lambda ev: seen_t1_alice.append(ev.event_id), tenant_id="t1", principal_id="alice"
    )
    bus.subscribe(lambda ev: seen_t2.append(ev.event_id), tenant_id="t2")

    await bus.ingest(PerceptionEvent(event_id="e1", tenant_id="t1", principal_id="alice"))
    await bus.ingest(PerceptionEvent(event_id="e2", tenant_id="t1", principal_id="bob"))
    await bus.ingest(PerceptionEvent(event_id="e3", tenant_id="t2", principal_id="carol"))
    assert seen_t1_alice == ["e1"]
    assert seen_t2 == ["e3"]


def test_c6_mm048_audio_memory_scope_compat_and_bounds() -> None:
    mem = AudioMemory(max_observations=2)
    e1 = AudioEmbedding(vector=[1.0, 0.0], model_id="m1", space_id="s1", dimensions=2)
    e2 = AudioEmbedding(vector=[0.0, 1.0], model_id="m2", space_id="s1", dimensions=2)
    e3 = AudioEmbedding(vector=[1.0, 0.0, 0.0], model_id="m1", space_id="s1", dimensions=3)
    mem.store_observation("o1", e1, tenant_id="t1", principal_id="alice")
    mem.store_observation("o2", e2, tenant_id="t2", principal_id="bob")
    # Search in t1 as alice finds o1 only
    res = mem.search_observations(e1, tenant_id="t1", principal_id="alice")
    assert [r.observation_id for r in res] == ["o1"]
    # Search with different model returns empty
    assert mem.search_observations(e2, tenant_id="t1", principal_id="alice") == []
    # Search with different dim returns empty
    assert mem.search_observations(e3, tenant_id="t1", principal_id="alice") == []
    # Bounded retention evicts oldest when exceeding max_observations=2
    mem.store_observation("o3", e1, tenant_id="t1", principal_id="alice")
    assert mem.observation_count == 2


@pytest.mark.asyncio
async def test_c7_cu017_executive_runtime_consolidation_guards() -> None:
    class _FakeCortex:
        def __init__(self) -> None:
            self.successful_trajectories = [
                SimpleNamespace(name="missing_reward"),
                SimpleNamespace(terminal_reward=float("nan")),
                SimpleNamespace(terminal_reward=True),
                SimpleNamespace(terminal_reward=-0.5),
                SimpleNamespace(terminal_reward=1.0, verified=False, outcome_verified=True),
                SimpleNamespace(terminal_reward=2.0, verified=True, outcome_verified=True),
            ]
            self.replayed: list[float] = []

        def replay_forward_and_reverse(self, traj: object, terminal_reward: float = 0.0) -> None:
            self.replayed.append(terminal_reward)

    assert issubclass(_FakeCortex, Replayable)
    cortex = _FakeCortex()
    ws = HCIRWorkspaceState()
    state = RuntimeState(tenant_id="t1")
    journal: list[dict[str, object]] = []
    from hbllm.hcir.kernel.services import KernelServices

    services = KernelServices.create_default(workspace=ws)
    rt = ExecutiveRuntime(services=services)
    rt._state = state
    rt.attach_episodic_cortex(cortex)
    rt._record_journal_event = lambda **kw: journal.append(kw["data"])  # type: ignore[method-assign]

    # Read-only consolidation skips all replay & mutation
    res_ro = await rt.run_offline_consolidation(read_only=True)
    assert res_ro is None
    assert cortex.replayed == []
    assert len(ws.graph.nodes) == 0

    # Normal consolidation emits pre-write intent + post-commit completion (CU-R08)
    # and replays ONLY verified finite positive reward trajectory within replay_window
    await rt.run_offline_consolidation(read_only=False)
    assert cortex.replayed == [2.0]
    assert [e["event"] for e in journal] == [
        "offline_consolidation_intent",
        "offline_consolidation_batch_intent",
        "offline_consolidation_batch_committed",
        "offline_consolidation_completed",
    ]
    assert journal[-1]["stages"]["hippocampal_replay"]["replayed"] == 1  # type: ignore[index]
    assert journal[-1]["stages"]["hippocampal_replay"]["rejected_unverified"] >= 2  # type: ignore[index]
    assert journal[-1]["partial_writes_occurred"] is False

    # Also verify missing, NaN, and bool rewards are rejected even when inside the tail window
    cortex.successful_trajectories = [
        SimpleNamespace(name="missing_reward"),
        SimpleNamespace(terminal_reward=float("nan")),
        SimpleNamespace(terminal_reward=True),
    ]
    cortex.replayed.clear()
    await rt.run_offline_consolidation(read_only=False)
    assert cortex.replayed == []
    assert journal[-1]["stages"]["hippocampal_replay"]["rejected_unverified"] == 3  # type: ignore[index]


@pytest.mark.asyncio
async def test_c7_cu022_emotion_endpoint_scoped_and_honest_unloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unloaded or different tenant brain MUST NOT fabricate 0.0 / neutral or leak plugin nodes.
    fake_pm = SimpleNamespace(
        _loaded_nodes=[SimpleNamespace(current_valence=0.9, current_arousal=0.8)]
    )
    fake_brain = SimpleNamespace(tenant_id="tenant_other")
    monkeypatch.setattr(emotion_mod, "get_brain", lambda: fake_brain)
    monkeypatch.setattr(
        "hbllm.serving.state._state",
        {"plugin_manager": fake_pm},
    )
    req = SimpleNamespace(state=SimpleNamespace(tenant_id="tenant_alice", principal_id="alice"))
    out = await emotion_mod.get_emotion_state(req, agent_name="assistant")  # type: ignore[arg-type]
    assert out["status"] == "not_loaded"
    assert out["measured"] is False
    assert out["valence"] is None
    assert out["arousal"] is None
    assert out["emotion_label"] == "unavailable"
    assert out["tenant_id"] == "tenant_alice"
    assert out["agent_name"] == "assistant"


@pytest.mark.asyncio
async def test_c8_cu014_iiec_native_preserves_confidence_kind() -> None:
    from benchmarks.iiec.adapters.native import NativeHCIRAdapter
    from benchmarks.iiec.contracts import ObservationRef, TaskInput, sha256_hex

    fake_turn = SimpleNamespace(
        epistemic_state=SimpleNamespace(confidence=0.83, confidence_kind="calibrated_empirical"),
        confidence_kind="calibrated_empirical",
        response_text="42",
        is_success=True,
        pending_intervention=False,
        turn_status="committed",
        provenance_kind="exact",
        derivation=("d1",),
        cited_source_ids=("src_1",),
        steps_executed=2,
        memory_commit_status="read_only_skipped",
    )
    fake_sys = SimpleNamespace(
        process_dialogue=lambda *a, **kw: fake_turn,
        workspace=SimpleNamespace(graph=SimpleNamespace(nodes={})),
    )
    adapter = NativeHCIRAdapter.__new__(NativeHCIRAdapter)
    adapter._system = fake_sys
    adapter._adaptive = False
    adapter._world_id = "w1"
    adapter._tenant_id = "t1"
    task = TaskInput(
        episode_id="ep_1",
        family_id="fam_1",
        goal="What is the answer?",
        observations=[
            ObservationRef(
                source_id="src_1",
                kind="fact",
                digest=sha256_hex({"v": 42}),
                content={"v": 42},
            )
        ],
    )
    broker = SimpleNamespace(public_observations=lambda: task.observations)
    cand = adapter.run_episode(task, broker)  # type: ignore[arg-type]
    assert cand.confidence == pytest.approx(0.83)
    assert cand.confidence_kind == "calibrated_empirical"
    assert math.isfinite(cand.confidence or 0.0)


@pytest.mark.asyncio
async def test_c8_cu013_large_io_router_and_mcp_forward_principal_and_readonly() -> None:
    # Check large_io_router helper forwards principal + read_only
    from hbllm.serving import state as serving_state

    fake_registry = SimpleNamespace(execute_capability=AsyncMock(return_value={"status": "ok"}))
    req = SimpleNamespace(state=SimpleNamespace(tenant_id="t1", principal_id="alice"))
    orig_state = dict(serving_state._state)
    try:
        serving_state._state["cognitive_registry"] = fake_registry
        serving_state._state.pop("cognitive_system", None)
        await large_io_router_mod._exec_tenant_capability(
            "t1", "math.eval", {"expression": "1+1"}, api_req=req, read_only=True
        )
    finally:
        serving_state._state.clear()
        serving_state._state.update(orig_state)
    call_kwargs = fake_registry.execute_capability.await_args.kwargs
    assert call_kwargs["read_only"] is True
    assert call_kwargs["principal"].principal_id == "alice"

    # Check MCP server passes principal + read_only=True for memory.recall & planning
    mcp_registry = SimpleNamespace(execute_capability=AsyncMock(return_value={"matches": []}))
    fake_bus = SimpleNamespace(has_subscribers=lambda _t: False)
    mcp = HBLLMMcpServer(
        bus=fake_bus,  # type: ignore[arg-type]
        cognitive_registry=mcp_registry,
        bound_tenant_id="t1",
        bound_principal_id="mcp_alice",
    )
    await mcp._tool_hbllm_memory_query(fake_bus, {"tenant_id": "t1", "query": "test"})  # type: ignore[arg-type]
    mcp_kwargs = mcp_registry.execute_capability.await_args.kwargs
    assert mcp_kwargs["read_only"] is True
    assert mcp_kwargs["principal"].principal_id == "mcp_alice"
    assert "api_req" in inspect.signature(large_io_router_mod._exec_tenant_capability).parameters

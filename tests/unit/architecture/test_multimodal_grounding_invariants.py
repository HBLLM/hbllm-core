"""Architecture invariants across Sensory V2 (S2), Motion/Video V2 (M2), and Book Bridge (K2)."""

from __future__ import annotations

import ast
from pathlib import Path

from hbllm.hcir.grounding.contracts.audio_scene import AudioEventOrigin, AudioInputEvent
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.motion_scene import (
    MotionClipPacket,
    MotionEventOrigin,
    MotionInputEvent,
    MotionNode,
    MotionOp,
    MotionTrackInput,
    TrajectoryKeyframe,
)
from hbllm.hcir.grounding.contracts.scene import FrameTransform2D, Transform2D
from hbllm.hcir.grounding.contracts.sensory_scene import (
    SensoryChannelSpec,
    SensoryEventOrigin,
    SensoryInputEvent,
    SensoryNode,
    SensoryOp,
    SensoryPacket,
)
from hbllm.hcir.grounding.motion import (
    MotionEvidenceBlobStore,
    MotionHypothesisCommitter,
    VideoMotionToSymbolicDeRenderer,
)
from hbllm.hcir.grounding.sensory import (
    SensoryEvidenceBlobStore,
    SensoryHypothesisCommitter,
    SensoryToSymbolicDeRenderer,
)
from hbllm.hcir.nodes import (
    EventNode,
    HypothesisNode,
    ObservationNode,
    PhysicalEntityNode,
    WorldVariableNode,
)
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.studio.motion import MotionSessionHub
from hbllm.serving.studio.sensory import SensorySessionHub
from hbllm.serving.studio.soundscape import SoundscapeSessionHub

ROOT_DIR = Path(__file__).resolve().parents[3]
TARGET_DIRS = (
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "sensory",
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "motion",
    ROOT_DIR / "benchmarks" / "suites" / "sensory",
    ROOT_DIR / "benchmarks" / "suites" / "motion",
    ROOT_DIR / "benchmarks" / "suites" / "realworld",
)
KNOWLEDGE_BRIDGE = ROOT_DIR / "hbllm" / "hcir" / "grounding" / "knowledge_bridge.py"
EXTRA_FILES = (
    KNOWLEDGE_BRIDGE,
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "active_multimodal_learner.py",
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "live_multimodal_stream.py",
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "multimodal_dialogue.py",
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "audio" / "committer.py",
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "audio" / "native_speech.py",
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "scene" / "ocr.py",
    ROOT_DIR / "hbllm" / "hcir" / "grounding" / "scene" / "visual_concepts.py",
    ROOT_DIR / "hbllm" / "hcir" / "capabilities" / "motion_capabilities.py",
    ROOT_DIR / "hbllm" / "hcir" / "capabilities" / "multimodal_capabilities.py",
    ROOT_DIR / "hbllm" / "serving" / "studio" / "motion.py",
    ROOT_DIR / "hbllm" / "serving" / "studio" / "multimodal.py",
    ROOT_DIR / "hbllm" / "serving" / "studio" / "soundscape.py",
    ROOT_DIR / "hbllm" / "serving" / "studio" / "sensory.py",
)

_RAW_MUTATION_METHODS = frozenset(
    {"add_node", "upsert_node", "add_edge", "remove_node", "remove_edge"}
)
_FORBIDDEN_LLM_IMPORTS = frozenset(
    {
        "openai",
        "anthropic",
        "litellm",
        "transformers",
        "plugins.llm_scaffold",
        "moonshine_onnx",
        "whisper",
        "faster_whisper",
    }
)


def test_multimodal_modules_never_mutate_graph_raw_or_import_llms() -> None:
    """Zero raw graph mutations and zero external LLM imports in S2/M2/K2 modules."""
    files = list(EXTRA_FILES)
    for folder in TARGET_DIRS:
        files.extend(sorted(folder.glob("*.py")))

    for py_file in files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in _RAW_MUTATION_METHODS, (
                    f"Direct graph mutation '{node.func.attr}' forbidden in {py_file}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in _FORBIDDEN_LLM_IMPORTS, py_file
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[
                    0
                ] not in _FORBIDDEN_LLM_IMPORTS and not node.module.startswith(
                    "plugins.llm_scaffold"
                ), py_file


def test_sensory_and_motion_observation_not_knowledge_and_blob_isolation() -> None:
    """Hypothesis-only mode emits Obs+Hyp ONLY; external blobs stay tenant-isolated."""
    # Sensory
    ws_s = HCIRWorkspaceState()
    s_store = SensoryEvidenceBlobStore()
    pkt = SensoryPacket(
        signals_1d={"t1": [20.0 + 0.3 * i for i in range(40)]},
        channels={
            "t1": SensoryChannelSpec(
                channel_id="t1", modality=ModalitySource.THERMAL, unit="C", sample_rate_hz=20.0
            )
        },
        timestamp_s=10.0,
    )
    s_res = SensoryToSymbolicDeRenderer().de_render(
        pkt,
        tenant_id="t_inv_s",
        scene_id="inv_s",
        commit_mode="hypothesis_only",
        evidence_store=s_store,
    )
    assert s_res.event_ids == [] and s_res.variable_ids == []
    assert s_store.get_packet(s_res.evidence_ref, tenant_id="other") is None
    assert s_store.get_packet(s_res.evidence_ref, tenant_id="t_inv_s") is not None
    ws_s.commit_operations(s_res.operations, author="inv_test", tenant_id="t_inv_s")
    assert [
        n for n in ws_s.graph.all_nodes() if isinstance(n, (EventNode, WorldVariableNode))
    ] == []
    obs_s = ws_s.graph.get_node(s_res.observation_node_id)
    assert isinstance(obs_s, ObservationNode)
    assert "packet" not in obs_s.raw_payload

    promo_s = SensoryHypothesisCommitter().commit_promotions(
        ws_s, tenant_id="t_inv_s", scene_id="inv_s"
    )
    assert promo_s.promoted_event_ids and promo_s.promoted_variable_ids
    assert ws_s.graph.get_node(s_res.observation_node_id) == obs_s

    # Motion
    ws_m = HCIRWorkspaceState()
    m_store = MotionEvidenceBlobStore()
    clip = MotionClipPacket(
        tracks=(
            MotionTrackInput(
                track_id="trk_0",
                entity_id="ent_m_0",
                keyframes=tuple(
                    TrajectoryKeyframe(t_s=i * 0.1, x=10.0 + 5.0 * i, y=20.0) for i in range(6)
                ),
            ),
        ),
        scene_id="inv_m",
        timestamp_s=20.0,
    )
    m_res = VideoMotionToSymbolicDeRenderer().de_render(
        clip,
        tenant_id="t_inv_m",
        scene_id="inv_m",
        commit_mode="hypothesis_only",
        evidence_store=m_store,
    )
    assert m_res.event_ids == [] and m_res.entity_ids == []
    assert m_store.get_clip_bytes(m_res.evidence_ref, tenant_id="other") is None
    assert m_store.get_clip_bytes(m_res.evidence_ref, tenant_id="t_inv_m") is not None
    ws_m.commit_operations(m_res.operations, author="inv_test", tenant_id="t_inv_m")
    assert [
        n for n in ws_m.graph.all_nodes() if isinstance(n, (PhysicalEntityNode, EventNode))
    ] == []
    assert any(isinstance(n, HypothesisNode) for n in ws_m.graph.all_nodes())

    mc = MotionHypothesisCommitter()
    promo_m = mc.commit_promotions(ws_m, tenant_id="t_inv_m", scene_id="inv_m")
    assert promo_m.promoted_entity_ids == ["ent_m_0"]
    mc.commit_frame_transform(
        ws_m,
        tenant_id="t_inv_m",
        scene_id="inv_m",
        frame_transform=FrameTransform2D(
            from_frame_id="world_2d",
            to_frame_id="cam_shifted",
            transform=Transform2D(tx=10.0, ty=5.0, rot=0.2),
        ),
    )
    ids_after = [n.id for n in ws_m.graph.all_nodes() if isinstance(n, PhysicalEntityNode)]
    assert ids_after == ["ent_m_0"]


def test_canonical_hashes_and_sensory_feedback_loop_prevention() -> None:
    """SensoryNode and MotionNode hashes canonicalize Unicode/floats; hub blocks projection loops."""
    sn1 = SensoryNode(
        op=SensoryOp.CONSTANT,
        id="s1",
        channel_id="c1",
        mean=-0.0,
        unit="caf\u00e9",
        metadata={"b": 1, "a": 10.00001},
    )
    sn2 = SensoryNode(
        op=SensoryOp.CONSTANT,
        id="s1",
        channel_id="c1",
        mean=0.0,
        unit="cafe\u0301",
        metadata={"a": 10.00004, "b": 1},
    )
    assert sn1.content_hash() == sn2.content_hash()

    mn1 = MotionNode(
        op=MotionOp.TRANSLATE,
        id="m1",
        entity_id="e1",
        x0=-0.0,
        vx=12.00001,
        metadata={"z": "na\u00efve"},
    )
    mn2 = MotionNode(
        op=MotionOp.TRANSLATE,
        id="m1",
        entity_id="e1",
        x0=0.0,
        vx=12.00004,
        metadata={"z": "nai\u0308ve"},
    )
    assert mn1.content_hash() == mn2.content_hash()

    hub = SensorySessionHub()
    for bad in (SensoryEventOrigin.HCIR_PROJECTION, SensoryEventOrigin.SYSTEM_REPLAY):
        ok, _, _ = hub.accept_input_event(
            "t1",
            "s1",
            SensoryInputEvent(scene_id="s1", channel_id="ch", event_origin=bad),
        )
        assert ok is False

    m_hub = MotionSessionHub()
    for bad_m in (MotionEventOrigin.HCIR_PROJECTION, MotionEventOrigin.SYSTEM_REPLAY):
        ok_m, _, _ = m_hub.accept_input_event(
            "t1",
            "s1",
            MotionInputEvent(scene_id="s1", entity_id="e1", event="nudge", event_origin=bad_m),
        )
        assert ok_m is False

    a_hub = SoundscapeSessionHub()
    for bad_a in (AudioEventOrigin.HCIR_PROJECTION, AudioEventOrigin.SYSTEM_RESYNC):
        ok_a, _, _ = a_hub.accept_input_event(
            "t1",
            "s1",
            AudioInputEvent(scene_id="s1", event="trigger", event_origin=bad_a),
        )
        assert ok_a is False

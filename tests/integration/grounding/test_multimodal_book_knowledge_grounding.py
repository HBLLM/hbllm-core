"""End-to-end integration: 4 Modalities (Image, Video/Motion, Audio, Sensory) + Words + Book Knowledge."""

from __future__ import annotations

import io
import math
import struct
import wave

from PIL import Image, ImageDraw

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
from hbllm.hcir.grounding.motion import VideoMotionToSymbolicDeRenderer
from hbllm.hcir.grounding.scene import ImageToSymbolicDeRenderer
from hbllm.hcir.grounding.sensory import CrossModalBindingEngine, SensoryToSymbolicDeRenderer
from hbllm.hcir.language.acquisition.grounded_lexicon import GroundedLexicon
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.nodes import HCIREdgeType, PredictionErrorNode
from hbllm.hcir.workspace import HCIRWorkspaceState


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

    # 1. Read book knowledge into HCIR (default shared curriculum scope)
    book_text = (
        "A beacon is a device. "
        "A beacon is above 80 degrees. "
        "A beacon causes alert. "
        "A pump is above 150 kpa."
    )
    ingestor = ReadingCurriculumIngestor()
    stats = ingestor.ingest_book(book_text, ws, source_name="engineering_manual.txt")
    assert stats.nodes_committed >= 2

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

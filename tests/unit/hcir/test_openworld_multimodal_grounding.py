"""Open-world pure-native multimodal unit & integration tests (zero LLMs, zero Moonshine)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.suites.realworld.exp_r1_realworld_stress import (
    evaluate_external_directory,
)
from benchmarks.suites.realworld.exp_r2_openworld_multimodal import (
    _render_natural_textured_image,
    _say_to_wav16k,
)
from hbllm.hcir.grounding.audio.de_renderer import (
    AudioToSymbolicDeRenderer,
    _encode_wav_python,
)
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    dtw_speech_distance,
    extract_speech_frames,
    subsequence_dtw_best_match,
)
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import SensoryChannelSpec, SensoryPacket
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.grounding.scene.de_renderer import ImageToSymbolicDeRenderer
from hbllm.hcir.grounding.scene.visual_concepts import (
    VisualConceptGroundingEngine,
    extract_natural_visual_regions,
    extract_visual_descriptor,
)
from hbllm.hcir.grounding.sensory import SensoryToSymbolicDeRenderer
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.nodes import AcousticConceptNode, ConceptNode, GroundedConceptNode
from hbllm.hcir.workspace import HCIRWorkspaceState


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(1e-9, na * nb)


def test_rust_vs_python_visual_and_speech_alu_parity() -> None:
    rng = np.random.default_rng(7)
    img_b = _render_natural_textured_image("coral_stripes", rng=rng)
    d_rs = extract_visual_descriptor(img_b, use_native=True)
    d_py = extract_visual_descriptor(img_b, use_native=False)
    assert len(d_rs) == 64 and len(d_py) == 64
    assert _cosine(d_rs, d_py) > 0.999

    r_rs = extract_natural_visual_regions(img_b, use_native=True)
    r_py = extract_natural_visual_regions(img_b, use_native=False)
    assert len(r_rs) >= 1 and len(r_py) >= 1
    assert _cosine(r_rs[0].descriptor, r_py[0].descriptor) > 0.99

    wav_b = _say_to_wav16k("turbine", voice="Daniel")
    f_rs = extract_speech_frames(wav_b, use_native=True)
    f_py = extract_speech_frames(wav_b, use_native=False)
    assert len(f_rs) == len(f_py) and len(f_rs) > 15
    mid = len(f_rs) // 2
    assert _cosine(f_rs[mid].mfcc_cmvn, f_py[mid].mfcc_cmvn) > 0.995

    seq_a = [f.mfcc_cmvn for f in f_rs[4:20]]
    seq_b = [f.mfcc_cmvn for f in f_rs[8:26]]
    assert (
        abs(
            dtw_speech_distance(seq_a, seq_b, use_native=True)
            - dtw_speech_distance(seq_a, seq_b, use_native=False)
        )
        < 1e-4
    )
    sub_rs = subsequence_dtw_best_match([f.mfcc_cmvn for f in f_rs], seq_a, use_native=True)
    sub_py = subsequence_dtw_best_match([f.mfcc_cmvn for f in f_py], seq_a, use_native=False)
    assert abs(sub_rs[0] - sub_py[0]) < 1e-4


def test_visual_concept_learning_ood_and_tenant_isolation() -> None:
    rng = np.random.default_rng(11)
    ws = HCIRWorkspaceState()
    eng = VisualConceptGroundingEngine()

    for br in (-8.0, 14.0):
        eng.learn_concept_from_image(
            ws,
            _render_natural_textured_image("coral_stripes", rng=rng, brightness=br),
            concept_label="turbine",
            tenant_id="tenant_a",
        )
        eng.learn_concept_from_image(
            ws,
            _render_natural_textured_image("cobalt_grid", rng=rng, brightness=br),
            concept_label="panel",
            tenant_id="tenant_a",
        )

    probe = _render_natural_textured_image(
        "coral_stripes", rng=rng, brightness=-16.0, dx=10, blur_r=0.7, jpeg_q=50
    )
    res_a = eng.recognize_and_ground(ws, probe, tenant_id="tenant_a", scene_id="s_a")
    assert any(m.concept_label == "turbine" and not m.is_unknown for m in res_a.matches)

    # Unseen OOD class emitted as UnknownVisualStructure
    ood = _render_natural_textured_image("violet_spiral", rng=rng)
    res_ood = eng.recognize_and_ground(
        ws, ood, tenant_id="tenant_a", scene_id="s_ood", similarity_threshold=0.90
    )
    assert res_ood.unknown_structures and any(m.is_unknown for m in res_ood.matches)

    # Tenant isolation: tenant_b sees zero learned concepts from tenant_a
    res_b = eng.recognize_and_ground(ws, probe, tenant_id="tenant_b", scene_id="s_b")
    assert res_b.entity_ids == () and res_b.unknown_structures

    # Opt-in natural region extraction in ImageToSymbolicDeRenderer
    vis_res = ImageToSymbolicDeRenderer().commit_to_workspace(
        ws, probe, tenant_id="tenant_a", scene_id="s_comb", extract_natural_regions=True
    )
    obs = ws.graph.get_node(vis_res.observation_node_id)
    assert obs is not None and "natural_regions" in obs.raw_payload


def test_native_speech_seed_cross_speaker_continuous_and_dialogue() -> None:
    rng = np.random.default_rng(19)
    ws = HCIRWorkspaceState()
    tenant = "tenant_spk"
    scene = "plant_spk"

    ReadingCurriculumIngestor().ingest_book(
        "The turbine is a rotary machine. Turbine temperature must stay below 80 degrees. "
        "A siphon cools the manifold.",
        ws,
        source_name="manual.md",
        tenant_id=tenant,
    )

    spk = NativeSpeechGroundingEngine()
    seeded = spk.seed_phonetic_priors(ws, tenant_id=tenant)
    assert seeded >= 9
    assert any(
        isinstance(n, ConceptNode) and n.domain == "phonetic_priors" for n in ws.graph.all_nodes()
    )

    for w in ("turbine", "valve"):
        for v in ("Daniel", "Eddy (English (US))"):
            spk.learn_spoken_word(
                ws, _say_to_wav16k(w, voice=v), word=w, tenant_id=tenant, speaker_id=v
            )
    assert any(
        isinstance(n, AcousticConceptNode) and n.semantic_label == "turbine"
        for n in ws.graph.all_nodes()
    )

    # Unseen voice recognition + auto_native_speech in AudioToSymbolicDeRenderer
    unseen_wav = _say_to_wav16k("turbine", voice="Albert")
    aud_res = AudioToSymbolicDeRenderer().commit_to_workspace(
        ws,
        unseen_wav,
        tenant_id=tenant,
        scene_id=scene,
        auto_native_speech=True,
    )
    assert aud_res.speech_count >= 1

    # Continuous phrase spotting
    phrase_res = spk.recognize_speech_wav(
        ws,
        _say_to_wav16k("turbine. valve", voice="Daniel"),
        tenant_id=tenant,
        scene_id="phrase",
        continuous=True,
    )
    assert phrase_res.hits and phrase_res.articulatory_sequence

    # Natural image + contradictory sensor
    vis_eng = VisualConceptGroundingEngine()
    vis_eng.learn_concept_from_image(
        ws,
        _render_natural_textured_image("coral_stripes", rng=rng),
        concept_label="turbine",
        tenant_id=tenant,
    )
    vis_eng.recognize_and_ground(
        ws,
        _render_natural_textured_image("coral_stripes", rng=rng, brightness=10.0),
        tenant_id=tenant,
        scene_id=scene,
    )
    assert any(
        isinstance(n, GroundedConceptNode) and n.scope.tenant_id == tenant
        for n in ws.graph.all_nodes()
    )

    pkt = SensoryPacket(
        signals_1d={"turbine_temperature": [95.0] * 20},
        channels={
            "turbine_temperature": SensoryChannelSpec(
                channel_id="turbine_temperature",
                modality=ModalitySource.THERMAL,
                unit="C",
                sample_rate_hz=20.0,
            )
        },
    )
    SensoryToSymbolicDeRenderer().commit_to_workspace(ws, pkt, tenant_id=tenant, scene_id=scene)

    bridge = MultimodalKnowledgeBridge()
    bridge.commit_scene_to_book_knowledge(ws, tenant_id=tenant, scene_id=scene)
    bridge.commit_book_verification(ws, tenant_id=tenant, scene_id=scene)

    dlg = MultimodalDialogueRuntime(workspace=ws, bridge=bridge)
    q_turb = dlg.process_text(
        "What do the sensors say about turbine?", tenant_id=tenant, scene_id=scene
    )
    assert q_turb.is_known and ("95.0" in q_turb.answer or "contradict" in q_turb.answer.lower())

    q_unk = dlg.process_text("Tell me about xylophone?", tenant_id=tenant, scene_id=scene)
    assert not q_unk.is_known and q_unk.uncertainty >= 0.75

    q_voice = dlg.process_speech_wav(unseen_wav, tenant_id=tenant, scene_id=scene)
    assert q_voice.is_known and "turbine" in q_voice.query.lower()

    # Tenant isolation on spoken words
    iso_res = spk.recognize_speech_wav(ws, unseen_wav, tenant_id="other_tenant", scene_id="x")
    assert iso_res.hits == () and iso_res.unknown_structures


def test_evaluate_external_directory_multiformat(tmp_path: Path) -> None:
    rng = np.random.default_rng(29)
    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"

    (tmp_path / "manual.md").write_text(
        "Turbine temperature must stay below 80 degrees.", encoding="utf-8"
    )
    vc = tmp_path / "visual_concepts" / "turbine"
    vc.mkdir(parents=True)
    (vc / "shot.jpg").write_bytes(_render_natural_textured_image("coral_stripes", rng=rng))
    (tmp_path / "scene.jpg").write_bytes(
        _render_natural_textured_image("coral_stripes", rng=rng, brightness=10.0)
    )

    sc = tmp_path / "speech_concepts" / "turbine"
    sc.mkdir(parents=True)
    speech_wav = _say_to_wav16k("turbine", voice="Daniel")
    (sc / "daniel.wav").write_bytes(speech_wav)

    if Path(ffmpeg_bin).exists():
        tmp_wav = tmp_path / "_tmp.wav"
        tmp_wav.write_bytes(speech_wav)
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(tmp_wav),
                "-c:a",
                "libmp3lame",
                str(tmp_path / "speech.mp3"),
            ],
            check=True,
        )
        tmp_wav.unlink()
    else:
        (tmp_path / "speech.wav").write_bytes(speech_wav)

    (tmp_path / "telemetry.csv").write_text(
        "t_s,turbine_temperature\n0.0,92.0\n0.1,93.0\n", encoding="utf-8"
    )
    # Minimal wav for tone check fallback not needed since mp3 is tested
    rep = evaluate_external_directory(tmp_path)
    assert rep.books_ingested == 1
    assert rep.images_grounded == 1
    assert rep.audios_grounded == 1
    assert rep.sensory_files_grounded == 1
    assert rep.natural_visual_matches >= 1
    assert rep.speech_utterances >= 1
    assert len(rep.linked_concepts) >= 1
    assert any(v.get("verdict") == "contradicts" for v in rep.verified_beliefs)
    t_arr = np.arange(1600, dtype=np.float32) / 16000.0
    assert len(_encode_wav_python(0.5 * np.sin(2.0 * math.pi * 440.0 * t_arr), 16000)) > 44

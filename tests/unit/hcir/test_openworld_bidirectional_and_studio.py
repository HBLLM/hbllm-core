"""Tests for Pure-Rust speech synthesis, active curiosity self-teaching, ISA v2 capabilities & Studio REST API."""

from __future__ import annotations

import asyncio
import base64
import time
import uuid

import jwt
import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from benchmarks.suites.realworld.exp_r2_openworld_multimodal import (
    _render_natural_textured_image,
    _say_to_wav16k,
)
from hbllm.hcir.capabilities.multimodal_capabilities import (
    MULTIMODAL_CAPABILITIES,
    MultimodalCapabilityExecutor,
)
from hbllm.hcir.grounding.active_multimodal_learner import ActiveMultimodalLearner
from hbllm.hcir.grounding.audio.de_renderer import _decode_wav_python
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    dtw_speech_distance,
    extract_speech_frames,
    synthesize_articulatory_speech,
    synthesize_text_speech,
)
from hbllm.hcir.grounding.audio.projector import SymbolicAudioProjector
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    SoundNode,
    SoundOp,
)
from hbllm.hcir.grounding.contracts.scene import OcrTextRegion
from hbllm.hcir.grounding.scene.de_renderer import ImageToSymbolicDeRenderer
from hbllm.hcir.grounding.scene.visual_concepts import VisualConceptGroundingEngine
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.nodes import GoalNode, NodeLifecycle, SkillNode
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.auth import JWTAuthMiddleware
from hbllm.serving.studio.multimodal import router as multimodal_router


def test_bidirectional_speech_synthesis_parity_and_verification() -> None:
    ws = HCIRWorkspaceState()
    eng = NativeSpeechGroundingEngine()
    eng.seed_phonetic_priors(ws, tenant_id="t_syn")

    tokens = ("plosive_burst", "vowel_open", "nasal", "fricative_sibilant")
    w_rs = synthesize_articulatory_speech(tokens, sample_rate=16000, f0_hz=135.0, use_native=True)
    w_py = synthesize_articulatory_speech(tokens, sample_rate=16000, f0_hz=135.0, use_native=False)

    f_rs = extract_speech_frames(w_rs, use_native=True)
    f_py = extract_speech_frames(w_py, use_native=False)
    dtw = dtw_speech_distance(
        [f.mfcc_cmvn for f in f_rs], [f.mfcc_cmvn for f in f_py], use_native=True
    )
    assert dtw < 0.08

    # High-band contrast check: sibilant > back vowel
    sib = synthesize_articulatory_speech(
        ("fricative_sibilant", "fricative_sibilant"), use_native=True
    )
    vow = synthesize_articulatory_speech(("vowel_back", "vowel_back"), use_native=True)
    f_sib = extract_speech_frames(sib, use_native=True)
    f_vow = extract_speech_frames(vow, use_native=True)
    assert (sum(f.high_ratio for f in f_sib) / len(f_sib)) > (
        sum(f.high_ratio for f in f_vow) / len(f_vow) + 0.25
    )

    # SymbolicAudioProjector SoundOp.SPEECH rendering
    patch = AudioPatch(
        tenant_id="t_syn",
        scene_id="sp",
        seq=1,
        ops=(
            AudioPatchOp(
                op=AudioPatchOpType.UPSERT,
                id="ev_sp",
                node=SoundNode(op=SoundOp.SPEECH, id="sp1", text="turbine").to_dict(),
                placement=(0.05, 0.7, 0.8, 0.0, 0.0),
            ),
        ),
        sample_rate=16000,
        duration_s=0.9,
    )
    mixed = SymbolicAudioProjector().synthesize_patch(
        patch, use_native=True, synthesize_speech=True
    )
    _, pcm = _decode_wav_python(mixed)
    assert float(np.sqrt(np.mean(pcm * pcm))) > 0.02

    real_wav = _say_to_wav16k("turbine valve", voice="Daniel")
    v_res = eng.verify_speech_analysis_by_synthesis(real_wav, ws, tenant_id="t_syn")
    assert v_res.passed and len(v_res.synthesized_wav_bytes) > 1000
    assert len(synthesize_text_speech("alert", use_native=True)) > 1000


def test_active_curiosity_self_teaching_and_skill_consolidation() -> None:
    rng = np.random.default_rng(77)
    ws = HCIRWorkspaceState()
    tenant = "t_curious"
    scene = "s_curious"

    ReadingCurriculumIngestor().ingest_book(
        "The cobalt gear turns smoothly.", ws, source_name="curious.md"
    )

    vis = VisualConceptGroundingEngine()
    img = _render_natural_textured_image("cobalt_grid", rng=rng)
    vis.recognize_and_ground(ws, img, tenant_id=tenant, scene_id=scene)
    ImageToSymbolicDeRenderer().commit_to_workspace(
        ws,
        img,
        tenant_id=tenant,
        scene_id=scene,
        ocr_regions=[OcrTextRegion(text="cobalt gear", bbox=(50.0, 40.0, 60.0, 24.0))],
    )

    learner = ActiveMultimodalLearner(visual_concepts=vis)
    prompts = learner.discover_curiosity_prompts(
        ws, tenant_id=tenant, scene_id=scene, commit_goals=True
    )
    assert len(prompts) == 1 and prompts[0].modality == "vision"
    assert any(
        isinstance(n, GoalNode) and n.scope.tenant_id == tenant for n in ws.graph.all_nodes()
    )

    outcome = learner.self_teach_from_cross_modal_context(ws, tenant_id=tenant, scene_id=scene)
    assert len(outcome.resolved_hypothesis_ids) == 1
    assert len(outcome.learned_concept_ids) == 1

    rec2 = vis.recognize_and_ground(
        ws,
        _render_natural_textured_image("cobalt_grid", rng=rng, brightness=14.0, dx=8),
        tenant_id=tenant,
        scene_id=f"{scene}_2",
    )
    assert any(m.concept_label == "cobalt_gear" and not m.is_unknown for m in rec2.matches)

    # Interactive spoken curiosity resolution using stored template (no wav_bytes supplied)
    spk = NativeSpeechGroundingEngine()
    spk.seed_phonetic_priors(ws, tenant_id=tenant)
    wav_valve = _say_to_wav16k("valve", voice="Daniel")
    spk_pre = spk.recognize_speech_wav(ws, wav_valve, tenant_id=tenant, scene_id=scene)
    hyp_id = spk_pre.unknown_structures[0].structure_id

    res_spk = learner.resolve_curiosity_with_label(
        ws, hypothesis_id=hyp_id, label="valve", tenant_id=tenant
    )
    assert res_spk.learned_concept_ids == (f"spk_word_{tenant}_valve",)
    hyp_node = ws.graph.get_node(hyp_id)
    assert hyp_node is not None and hyp_node.lifecycle == NodeLifecycle.VALIDATED

    spk_post = spk.recognize_speech_wav(
        ws, wav_valve, tenant_id=tenant, scene_id=f"{scene}_post", commit_unknowns=False
    )
    assert spk_post.hits and spk_post.hits[0].word == "valve"

    # Consolidate ISA v2 SkillNode with executable bytecode
    sk = learner.consolidate_multimodal_skill(
        ws,
        skill_name="check_cobalt_gear",
        tenant_id=tenant,
        scene_id=scene,
        target_concept="cobalt_gear",
    )
    assert isinstance(sk, SkillNode) and sk.bytecode_stream is not None
    assert len(sk.bytecode_stream["instructions"]) >= 5


def test_multimodal_capabilities_and_studio_rest_endpoints(monkeypatch: object) -> None:
    rng = np.random.default_rng(91)
    mp: object = monkeypatch
    secret = "openworld_studio_test_secret_32_bytes!!"
    mp.setenv("HBLLM_JWT_SECRET", secret)  # type: ignore[attr-defined]
    mp.setenv("HBLLM_ENV", "production")  # type: ignore[attr-defined]
    mp.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)  # type: ignore[attr-defined]

    # Capability Executor check across all new capabilities
    ws_cap = HCIRWorkspaceState()
    exec_obj = MultimodalCapabilityExecutor(workspace=ws_cap)
    assert "multimodal.learn_visual" in MULTIMODAL_CAPABILITIES
    assert "multimodal.synthesize_speech" in MULTIMODAL_CAPABILITIES

    img_b = _render_natural_textured_image("coral_stripes", rng=rng)
    wav_b = _say_to_wav16k("turbine", voice="Daniel")

    out_v = asyncio.run(
        exec_obj.execute(
            {
                "capability": "multimodal.learn_visual",
                "tenant_id": "t_cap",
                "concept_label": "turbine",
                "image_bytes": img_b,
            }
        )
    )
    assert out_v["ok"] and out_v["concept_label"] == "turbine"

    out_s = asyncio.run(
        exec_obj.execute(
            {
                "capability": "multimodal.learn_speech",
                "tenant_id": "t_cap",
                "word": "turbine",
                "wav_bytes": wav_b,
            }
        )
    )
    assert out_s["ok"] and out_s["word"] == "turbine"

    out_syn = asyncio.run(
        exec_obj.execute(
            {"capability": "multimodal.synthesize_speech", "tenant_id": "t_cap", "text": "turbine"}
        )
    )
    assert out_syn["ok"] and len(base64.b64decode(out_syn["audio_wav_b64"])) > 1000

    out_dlg = asyncio.run(
        exec_obj.execute(
            {
                "capability": "multimodal.dialogue",
                "tenant_id": "t_cap",
                "text": "What does turbine show?",
                "synthesize_voice": True,
            }
        )
    )
    assert out_dlg["ok"] and out_dlg["turn"]["is_known"] and "audio_wav_b64" in out_dlg

    # FastAPI Studio endpoint + tenant isolation check
    app = FastAPI()
    app.add_middleware(JWTAuthMiddleware, secret_key=secret)
    app.include_router(multimodal_router)
    client = TestClient(app)

    now = int(time.time())
    suf = uuid.uuid4().hex[:8]
    tok_a = jwt.encode(
        {"tenant_id": f"tenant_studio_a_{suf}", "exp": now + 3600}, secret, algorithm="HS256"
    )
    tok_b = jwt.encode(
        {"tenant_id": f"tenant_studio_b_{suf}", "exp": now + 3600}, secret, algorithm="HS256"
    )
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    r_vis = client.post(
        "/studio/multimodal/learn-visual",
        headers=hdr_a,
        json={
            "concept_label": "turbine",
            "image_b64": base64.b64encode(img_b).decode("ascii"),
            "recognize_scene": True,
            "scene_id": "sc_a",
        },
    )
    assert r_vis.status_code == 200 and r_vis.json()["concept_label"] == "turbine"

    r_spk = client.post(
        "/studio/multimodal/learn-speech",
        headers=hdr_a,
        json={"word": "turbine", "wav_b64": base64.b64encode(wav_b).decode("ascii")},
    )
    assert r_spk.status_code == 200 and r_spk.json()["word"] == "turbine"

    # Tenant A dialogue knows 'turbine' + synthesizes speech
    r_dlg_a = client.post(
        "/studio/multimodal/dialogue",
        headers=hdr_a,
        json={
            "wav_b64": base64.b64encode(wav_b).decode("ascii"),
            "scene_id": "sc_a",
            "synthesize_voice": True,
        },
    )
    assert r_dlg_a.status_code == 200
    body_a = r_dlg_a.json()
    assert body_a["turn"]["is_known"] and body_a["audio_wav_b64"]

    # Tenant B is isolated: knows nothing about tenant A's turbine
    r_dlg_b = client.post(
        "/studio/multimodal/dialogue",
        headers=hdr_b,
        json={"text": "What do sensors show about turbine?", "scene_id": "sc_a"},
    )
    assert r_dlg_b.status_code == 200 and not r_dlg_b.json()["turn"]["is_known"]

    # Curiosity endpoint + speech synth endpoint
    r_cur = client.get("/studio/multimodal/curiosity", headers=hdr_b)
    assert r_cur.status_code == 200

    r_syn = client.post(
        "/studio/multimodal/synthesize-speech",
        headers=hdr_a,
        json={"text": "system nominal"},
    )
    assert r_syn.status_code == 200 and r_syn.json()["wav_size_bytes"] > 1000

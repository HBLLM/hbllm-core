"""Studio Multimodal Correlation, Open-World Concept Learning, Dialogue & Verification Endpoints."""

from __future__ import annotations

import base64
from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from hbllm.hcir.grounding.active_multimodal_learner import ActiveMultimodalLearner
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    synthesize_articulatory_speech,
    synthesize_text_speech,
)
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.grounding.scene.visual_concepts import VisualConceptGroundingEngine
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.serving.studio.helpers import get_tenant_id, resolve_studio_workspace

router = APIRouter()
_bridge = MultimodalKnowledgeBridge()
_vis_concepts = VisualConceptGroundingEngine()
_speech_engine = NativeSpeechGroundingEngine()
_active_learner = ActiveMultimodalLearner(
    visual_concepts=_vis_concepts,
    speech_engine=_speech_engine,
    bridge=_bridge,
)


def _decode_b64_bytes(b64_payload: str, *, field_name: str) -> bytes:
    try:
        return base64.b64decode(b64_payload.strip(), validate=True)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid base64 payload in {field_name!r}"
        ) from exc


class CorrelateSceneRequest(BaseModel):
    """Request body for temporal cross-modal correlation across the 4 perceptual streams."""

    scene_id: str = "default"
    max_temporal_gap_s: float = 2.0
    max_edges: int = 128


class BindKnowledgeRequest(BaseModel):
    """Request body for binding active scene percepts & words to book ``ConceptNode``s."""

    scene_id: str = "default"
    ostensive_labels: dict[str, list[str]] = Field(default_factory=dict)


class VerifyBeliefsRequest(BaseModel):
    """Request body for empirically verifying book ``BeliefNode``s against live percepts."""

    scene_id: str = "default"


class LearnVisualConceptRequest(BaseModel):
    """Few-shot visual concept learning from an encoded image exemplar."""

    concept_label: str
    image_b64: str
    scene_id: str = "default"
    bbox: list[float] | None = None
    recognize_scene: bool = False
    use_native: bool = True


class LearnSpokenWordRequest(BaseModel):
    """Few-shot speaker-normalized spoken-word learning from PCM16 WAV audio."""

    word: str
    wav_b64: str
    speaker_id: str = ""
    lang: str = "en"
    use_native: bool = True


class MultimodalDialogueRequest(BaseModel):
    """Typed or spoken-WAV multimodal dialogue turn (100% LLM-free)."""

    text: str | None = None
    wav_b64: str | None = None
    scene_id: str = "default"
    language: str = "en"
    synthesize_voice: bool = False
    use_native: bool = True


class SelfTeachRequest(BaseModel):
    """Autonomous cross-modal curiosity resolution for a scene."""

    scene_id: str = "default"
    max_spatial_dist_px: float = 160.0


class ResolveCuriosityRequest(BaseModel):
    """Interactive resolution of a visual or spoken-word novelty hypothesis."""

    hypothesis_id: str
    label: str
    image_b64: str | None = None
    wav_b64: str | None = None
    speaker_id: str = "interactive_user"
    lang: str = "en"
    use_native: bool = True


class SynthesizeSpeechRequest(BaseModel):
    """Pure-Rust articulatory speech synthesis from text or phonetic manner tokens."""

    text: str | None = None
    articulatory_tokens: list[str] | None = None
    sample_rate: int = 16000
    f0_hz: float = 135.0
    phone_duration_s: float = 0.075
    use_native: bool = True


@router.post("/studio/multimodal/correlate")
async def correlate_multimodal_scene(
    request: Request, body: CorrelateSceneRequest
) -> dict[str, Any]:
    """Correlate Vision, Motion, Audio, and Sensory nodes via ``CORRELATES_WITH`` edges."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    corrs = CrossModalBindingEngine(max_temporal_gap_s=body.max_temporal_gap_s).commit_correlations(
        ws,
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        max_edges=body.max_edges,
    )
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "correlations_count": len(corrs),
        "correlations": [
            {
                "source_id": c.source_id,
                "target_id": c.target_id,
                "source_modality": c.source_modality,
                "target_modality": c.target_modality,
                "delta_time_s": c.delta_time_s,
                "score": c.score,
                "scene_id": c.scene_id,
            }
            for c in corrs
        ],
    }


@router.post("/studio/multimodal/bind-knowledge")
async def bind_scene_knowledge(request: Request, body: BindKnowledgeRequest) -> dict[str, Any]:
    """Bind 4-modality scene percepts and words to book ``ConceptNode``s & ``GroundedConceptNode``s."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    res = _bridge.commit_scene_to_book_knowledge(
        ws,
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        ostensive_labels=body.ostensive_labels or None,
    )
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "linked_concept_ids": list(res.linked_concept_ids),
        "grounded_concept_ids": list(res.grounded_concept_ids),
        "linked_percept_ids": list(res.linked_percept_ids),
        "bound_words": list(res.bound_words),
    }


@router.post("/studio/multimodal/verify-beliefs")
async def verify_scene_beliefs(request: Request, body: VerifyBeliefsRequest) -> dict[str, Any]:
    """Verify book ``BeliefNode`` claims against live linked measurements & emit ``PredictionErrorNode``s."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    checks = _bridge.commit_book_verification(
        ws,
        tenant_id=tenant_id,
        scene_id=body.scene_id,
    )
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "checks": [asdict(c) for c in checks],
    }


@router.get("/studio/multimodal/recall/concept/{term}")
async def recall_concept_modalities_endpoint(request: Request, term: str) -> dict[str, Any]:
    """Recall book beliefs + Vision/Motion/Audio/Sensory node IDs linked to ``term``."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    profile = _bridge.recall_concept_modalities(ws.graph, term, tenant_id=tenant_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Concept {term!r} not found for tenant")
    return {"ok": True, "tenant_id": tenant_id, "profile": asdict(profile)}


@router.get("/studio/multimodal/recall/percept/{node_id}")
async def recall_percept_knowledge_endpoint(
    request: Request, node_id: str, scene_id: str = Query(default="default")
) -> dict[str, Any]:
    """Reverse-lookup words, book concepts/beliefs, and peer modalities for ``node_id``."""
    _ = scene_id
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    summary = _bridge.recall_knowledge_for_percept(ws.graph, node_id, tenant_id=tenant_id)
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Percept {node_id!r} not found for tenant")
    return {"ok": True, "tenant_id": tenant_id, "summary": asdict(summary)}


@router.post("/studio/multimodal/learn-visual")
async def learn_visual_concept_endpoint(
    request: Request, body: LearnVisualConceptRequest
) -> dict[str, Any]:
    """Learn or refine a ``GroundedConceptNode`` visual prototype from an uploaded image."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    img_bytes = _decode_b64_bytes(body.image_b64, field_name="image_b64")
    bbox = (
        (float(body.bbox[0]), float(body.bbox[1]), float(body.bbox[2]), float(body.bbox[3]))
        if body.bbox is not None and len(body.bbox) >= 4
        else None
    )
    try:
        node = _vis_concepts.learn_concept_from_image(
            ws,
            img_bytes,
            concept_label=body.concept_label,
            tenant_id=tenant_id,
            bbox=bbox,
            use_native=body.use_native,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rec_payload: dict[str, Any] | None = None
    if body.recognize_scene:
        rec = _vis_concepts.recognize_and_ground(
            ws, img_bytes, tenant_id=tenant_id, scene_id=body.scene_id, use_native=body.use_native
        )
        rec_payload = {
            "observation_id": rec.observation_id,
            "entity_ids": list(rec.entity_ids),
            "matches": [asdict(m) for m in rec.matches],
        }
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "concept_id": node.id,
        "concept_label": node.concept_name,
        "exemplar_count": node.exemplar_count,
        "recognition": rec_payload,
    }


@router.post("/studio/multimodal/learn-speech")
async def learn_speech_concept_endpoint(
    request: Request, body: LearnSpokenWordRequest
) -> dict[str, Any]:
    """Learn or refine a speaker-normalized ``AcousticConceptNode`` spoken-word prototype."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    wav_bytes = _decode_b64_bytes(body.wav_b64, field_name="wav_b64")
    _speech_engine.seed_phonetic_priors(ws, tenant_id=tenant_id)
    try:
        node = _speech_engine.learn_spoken_word(
            ws,
            wav_bytes,
            word=body.word,
            tenant_id=tenant_id,
            speaker_id=body.speaker_id,
            lang=body.lang,
            use_native=body.use_native,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "concept_id": node.id,
        "word": node.semantic_label or node.label,
        "observation_count": node.observation_count,
    }


@router.post("/studio/multimodal/dialogue")
async def multimodal_dialogue_endpoint(
    request: Request, body: MultimodalDialogueRequest
) -> dict[str, Any]:
    """Run an LLM-free typed or spoken-WAV multimodal dialogue turn (optional voice output)."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    rt = MultimodalDialogueRuntime(workspace=ws, bridge=_bridge)

    if body.wav_b64:
        wav_bytes = _decode_b64_bytes(body.wav_b64, field_name="wav_b64")
        turn = rt.process_speech_wav(
            wav_bytes,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            language=body.language,
            use_native=body.use_native,
        )
    elif body.text and body.text.strip():
        turn = rt.process_text(
            body.text,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            language=body.language,
        )
    else:
        raise HTTPException(status_code=400, detail="Either 'text' or 'wav_b64' must be provided")

    audio_b64: str | None = None
    if body.synthesize_voice and turn.answer.strip():
        try:
            sp_wav = synthesize_text_speech(turn.answer, use_native=body.use_native)
            audio_b64 = base64.b64encode(sp_wav).decode("ascii")
        except ValueError:
            audio_b64 = None

    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "turn": asdict(turn),
        "audio_wav_b64": audio_b64,
    }


@router.get("/studio/multimodal/curiosity")
async def list_multimodal_curiosity_endpoint(
    request: Request,
    scene_id: str | None = Query(default=None),
    commit_goals: bool = Query(default=False),
) -> dict[str, Any]:
    """List active epistemic inquiry prompts for unknown visual/speech observations."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    prompts = _active_learner.discover_curiosity_prompts(
        ws, tenant_id=tenant_id, scene_id=scene_id, commit_goals=commit_goals
    )
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "prompts_count": len(prompts),
        "prompts": [asdict(p) for p in prompts],
    }


@router.post("/studio/multimodal/curiosity/self-teach")
async def self_teach_multimodal_endpoint(
    request: Request, body: SelfTeachRequest
) -> dict[str, Any]:
    """Autonomously resolve visual/speech unknowns using co-occurring OCR & book context."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    out = _active_learner.self_teach_from_cross_modal_context(
        ws,
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        max_spatial_dist_px=body.max_spatial_dist_px,
    )
    return {"ok": True, "tenant_id": tenant_id, "outcome": asdict(out)}


@router.post("/studio/multimodal/curiosity/resolve")
async def resolve_multimodal_curiosity_endpoint(
    request: Request, body: ResolveCuriosityRequest
) -> dict[str, Any]:
    """Interactively teach an unresolved novelty hypothesis via user label."""
    tenant_id = get_tenant_id(request)
    ws = resolve_studio_workspace(tenant_id)
    img_opt = _decode_b64_bytes(body.image_b64, field_name="image_b64") if body.image_b64 else None
    wav_opt = _decode_b64_bytes(body.wav_b64, field_name="wav_b64") if body.wav_b64 else None
    try:
        out = _active_learner.resolve_curiosity_with_label(
            ws,
            hypothesis_id=body.hypothesis_id,
            label=body.label,
            tenant_id=tenant_id,
            image_bytes=img_opt,
            wav_bytes=wav_opt,
            speaker_id=body.speaker_id,
            lang=body.lang,
            use_native=body.use_native,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "tenant_id": tenant_id, "outcome": asdict(out)}


@router.post("/studio/multimodal/synthesize-speech")
async def synthesize_speech_endpoint(
    request: Request, body: SynthesizeSpeechRequest
) -> dict[str, Any]:
    """Synthesize PCM16 WAV audio natively using HBLLM's pure-Rust formant synthesizer."""
    tenant_id = get_tenant_id(request)
    try:
        if body.articulatory_tokens:
            wav_b = synthesize_articulatory_speech(
                body.articulatory_tokens,
                sample_rate=body.sample_rate,
                f0_hz=body.f0_hz,
                phone_duration_s=body.phone_duration_s,
                use_native=body.use_native,
            )
        elif body.text and body.text.strip():
            wav_b = synthesize_text_speech(
                body.text,
                sample_rate=body.sample_rate,
                f0_hz=body.f0_hz,
                phone_duration_s=body.phone_duration_s,
                use_native=body.use_native,
            )
        else:
            raise ValueError("Either 'text' or 'articulatory_tokens' must be provided")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "sample_rate": body.sample_rate,
        "wav_size_bytes": len(wav_b),
        "audio_wav_b64": base64.b64encode(wav_b).decode("ascii"),
    }

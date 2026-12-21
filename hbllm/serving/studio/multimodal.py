"""Studio Multimodal Correlation, Open-World Concept Learning, Dialogue & Verification Endpoints."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from dataclasses import asdict
from typing import Any

import jwt as pyjwt
from fastapi import APIRouter, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from hbllm.hcir.grounding.active_multimodal_learner import ActiveMultimodalLearner
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    synthesize_articulatory_speech,
    synthesize_text_speech,
)
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.live_multimodal_stream import LiveMultimodalStreamSession
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.grounding.scene.visual_concepts import VisualConceptGroundingEngine
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.network.messages import Message, MessageType
from hbllm.serving.studio.helpers import (
    get_bus,
    get_tenant_id,
    read_studio_snapshot_on_tenant,
    resolve_studio_seed_grant,
    resolve_studio_workspace,
    run_studio_on_tenant,
)

logger = logging.getLogger(__name__)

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

    def _op(system: Any) -> Any:
        ws = system.workspace
        return CrossModalBindingEngine(
            max_temporal_gap_s=body.max_temporal_gap_s
        ).commit_correlations(
            ws,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            max_edges=body.max_edges,
        )

    corrs = await run_studio_on_tenant(tenant_id, _op)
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
    res = await run_studio_on_tenant(
        tenant_id,
        lambda system: _bridge.commit_scene_to_book_knowledge(
            system.workspace,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            ostensive_labels=body.ostensive_labels or None,
        ),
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
    checks = await run_studio_on_tenant(
        tenant_id,
        lambda system: _bridge.commit_book_verification(
            system.workspace,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
        ),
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
    from hbllm.serving.auth import resolve_authenticated_principal

    principal_id = resolve_authenticated_principal(request, tenant_id)
    profile = await read_studio_snapshot_on_tenant(
        tenant_id,
        principal_id,
        lambda _sys, frozen, _p: _bridge.recall_concept_modalities(
            frozen, term, tenant_id=tenant_id
        ),
    )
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
    from hbllm.serving.auth import resolve_authenticated_principal

    principal_id = resolve_authenticated_principal(request, tenant_id)
    summary = await read_studio_snapshot_on_tenant(
        tenant_id,
        principal_id,
        lambda _sys, frozen, _p: _bridge.recall_knowledge_for_percept(
            frozen, node_id, tenant_id=tenant_id
        ),
    )
    if summary is None:
        raise HTTPException(status_code=404, detail=f"Percept {node_id!r} not found for tenant")
    return {"ok": True, "tenant_id": tenant_id, "summary": asdict(summary)}


@router.post("/studio/multimodal/learn-visual")
async def learn_visual_concept_endpoint(
    request: Request, body: LearnVisualConceptRequest
) -> dict[str, Any]:
    """Learn or refine a ``GroundedConceptNode`` visual prototype on the tenant owner thread."""
    tenant_id = get_tenant_id(request)
    img_bytes = _decode_b64_bytes(body.image_b64, field_name="image_b64")
    bbox = (
        (float(body.bbox[0]), float(body.bbox[1]), float(body.bbox[2]), float(body.bbox[3]))
        if body.bbox is not None and len(body.bbox) >= 4
        else None
    )

    def _op(system: Any) -> tuple[Any, dict[str, Any] | None]:
        ws = getattr(system, "workspace", None)
        if ws is None:
            raise HTTPException(status_code=503, detail="Canonical tenant workspace unavailable")
        node_out = _vis_concepts.learn_concept_from_image(
            ws,
            img_bytes,
            concept_label=body.concept_label,
            tenant_id=tenant_id,
            bbox=bbox,
            use_native=body.use_native,
        )
        rec_out: dict[str, Any] | None = None
        if body.recognize_scene:
            rec = _vis_concepts.recognize_and_ground(
                ws,
                img_bytes,
                tenant_id=tenant_id,
                scene_id=body.scene_id,
                use_native=body.use_native,
            )
            rec_out = {
                "observation_id": rec.observation_id,
                "entity_ids": list(rec.entity_ids),
                "matches": [asdict(m) for m in rec.matches],
            }
        return node_out, rec_out

    try:
        node, rec_payload = await run_studio_on_tenant(tenant_id, _op)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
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
    """Learn or refine a speaker-normalized ``AcousticConceptNode`` on the tenant owner thread."""
    tenant_id = get_tenant_id(request)
    wav_bytes = _decode_b64_bytes(body.wav_b64, field_name="wav_b64")

    def _op(system: Any) -> Any:
        ws = getattr(system, "workspace", None)
        if ws is None:
            raise HTTPException(status_code=503, detail="Canonical tenant workspace unavailable")
        _speech_engine.seed_phonetic_priors(
            ws, tenant_id=tenant_id, grant=resolve_studio_seed_grant(ws)
        )
        return _speech_engine.learn_spoken_word(
            ws,
            wav_bytes,
            word=body.word,
            tenant_id=tenant_id,
            speaker_id=body.speaker_id,
            lang=body.lang,
            use_native=body.use_native,
        )

    try:
        node = await run_studio_on_tenant(tenant_id, _op)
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
    """Run an LLM-free typed or spoken-WAV multimodal dialogue turn converged on canonical HCIR (CU-R02/CU-R03)."""
    from hbllm.serving.auth import extract_principal_context, resolve_authenticated_principal

    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)
    principal_id = resolve_authenticated_principal(request, tenant_id)

    if body.wav_b64 and body.text and body.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Ambiguous dual input: provide either 'text' or 'wav_b64', not both",
        )
    if not body.wav_b64 and not (body.text and body.text.strip()):
        raise HTTPException(status_code=400, detail="Either 'text' or 'wav_b64' must be provided")

    wav_bytes = _decode_b64_bytes(body.wav_b64, field_name="wav_b64") if body.wav_b64 else None

    def _run_turn(system: Any) -> tuple[Any, bool, str, bool]:
        ws = getattr(system, "workspace", None)
        if ws is None:
            raise HTTPException(status_code=503, detail="Canonical tenant workspace unavailable")
        rt = MultimodalDialogueRuntime(workspace=ws, bridge=_bridge)
        if wav_bytes is not None:
            mm_turn = rt.process_speech_wav(
                wav_bytes,
                tenant_id=tenant_id,
                scene_id=body.scene_id,
                language=body.language,
                use_native=body.use_native,
                read_only=True,
                principal_id=principal_id,
            )
            used_wav_canon = False
            decoded_q = str(getattr(mm_turn, "query", "") or "").strip()
            canon_fn = getattr(system, "process_dialogue", None)
            if decoded_q and callable(canon_fn):
                try:
                    c_res = canon_fn(
                        decoded_q,
                        principal=principal,
                        read_only=True,
                        language=body.language,
                    )
                except TypeError:
                    try:
                        c_res = canon_fn(decoded_q, principal=principal, read_only=True)
                    except TypeError:
                        c_res = None
                if c_res is not None:
                    c_status = str(getattr(c_res, "turn_status", "") or "").lower()
                    if c_status in ("denied", "refused", "invalid"):
                        from hbllm.hcir.grounding.multimodal_dialogue import (
                            MultimodalDialogueTurn,
                        )

                        denied_wav = MultimodalDialogueTurn(
                            query=decoded_q,
                            language=body.language,
                            intent="query",
                            answer=str(
                                getattr(c_res, "response_text", "")
                                or "Request denied by canonical authority."
                            ),
                            confidence=0.0,
                            uncertainty=1.0,
                            is_known=False,
                            source_language=body.language,
                            epistemic_status=c_status,
                            confidence_kind="canonical_denied",
                            proposal_only=True,
                        )
                        return denied_wav, False, c_status, True
                    c_ok = bool(getattr(c_res, "is_success", False))
                    c_text = str(getattr(c_res, "response_text", "") or "").strip()
                    if c_ok and c_text:
                        from dataclasses import replace as _dc_replace

                        mm_turn = _dc_replace(
                            mm_turn,
                            answer=c_text,
                            is_known=True,
                            epistemic_status=c_status or "read_only_evaluated",
                            confidence_kind=str(
                                getattr(c_res, "confidence_kind", "") or "canonical_hcir"
                            ),
                        )
                        used_wav_canon = True
            mm_status = getattr(mm_turn, "epistemic_status", "read_only") or "read_only"
            mm_ok = bool(mm_turn.answer.strip()) and mm_status not in ("error", "refused", "denied")
            return mm_turn, mm_ok, mm_status, used_wav_canon

        assert body.text is not None
        # CU-R03: Single canonical owner authority — never overlay canonical result with a second engine.
        canon_fn = getattr(system, "process_dialogue", None)
        canon_res = None
        if callable(canon_fn):
            try:
                canon_res = canon_fn(
                    body.text,
                    principal=principal,
                    read_only=True,
                    language=body.language,
                )
            except TypeError:
                canon_res = canon_fn(body.text, principal=principal, read_only=True)

        if canon_res is not None:
            c_status = str(getattr(canon_res, "turn_status", "") or "").lower()
            if c_status in ("denied", "refused", "invalid"):
                from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueTurn

                denied_turn = MultimodalDialogueTurn(
                    query=body.text,
                    language=body.language,
                    intent="query",
                    answer=str(
                        getattr(canon_res, "response_text", "")
                        or "Request denied by canonical authority."
                    ),
                    confidence=0.0,
                    uncertainty=1.0,
                    is_known=False,
                    source_language=body.language,
                    epistemic_status=c_status,
                    confidence_kind="canonical_denied",
                    proposal_only=True,
                )
                return denied_turn, False, c_status, True
            c_ok = bool(getattr(canon_res, "is_success", False))
            c_text = str(getattr(canon_res, "response_text", "") or "").strip()
            if c_ok and c_text:
                from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueTurn

                canon_turn = MultimodalDialogueTurn(
                    query=body.text,
                    language=body.language,
                    intent="query",
                    answer=c_text,
                    confidence=float(getattr(canon_res, "confidence", 1.0) or 1.0),
                    uncertainty=max(0.0, 1.0 - float(getattr(canon_res, "confidence", 1.0) or 1.0)),
                    is_known=True,
                    source_language=body.language,
                    epistemic_status=c_status or "read_only_evaluated",
                    confidence_kind=str(
                        getattr(canon_res, "confidence_kind", "") or "canonical_hcir"
                    ),
                    proposal_only=True,
                )
                return canon_turn, True, canon_turn.epistemic_status, True

        mm_turn = rt.process_text(
            body.text,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            language=body.language,
            read_only=True,
            principal_id=principal_id,
        )
        turn_status = getattr(mm_turn, "epistemic_status", "read_only") or "read_only"
        turn_ok = bool(mm_turn.answer.strip()) and turn_status not in ("error", "refused", "denied")
        return mm_turn, turn_ok, turn_status, False

    turn, turn_ok, turn_status, used_canonical = await run_studio_on_tenant(tenant_id, _run_turn)

    audio_b64: str | None = None
    tts_error: str | None = None
    if body.synthesize_voice and turn.answer.strip():
        try:
            sp_wav = synthesize_text_speech(turn.answer, use_native=body.use_native)
            audio_b64 = base64.b64encode(sp_wav).decode("ascii")
        except ValueError as exc:
            tts_error = str(exc)

    turn_dict = asdict(turn)
    turn_dict["principal_id"] = principal_id
    turn_dict["trust_tier"] = str(principal.trust_tier.value)
    turn_dict["canonical_engine"] = used_canonical
    return {
        "ok": turn_ok and tts_error is None,
        "tenant_id": tenant_id,
        "principal_id": principal_id,
        "scene_id": body.scene_id,
        "language": body.language,
        "turn_status": turn_status,
        "turn": turn_dict,
        "audio_wav_b64": audio_b64,
        "tts_error": tts_error,
    }


@router.get("/studio/multimodal/curiosity")
async def list_multimodal_curiosity_endpoint(
    request: Request,
    scene_id: str | None = Query(default=None),
    commit_goals: bool = Query(default=False),
) -> dict[str, Any]:
    """List active epistemic inquiry prompts for unknown visual/speech observations."""
    tenant_id = get_tenant_id(request)
    prompts = await run_studio_on_tenant(
        tenant_id,
        lambda system: _active_learner.discover_curiosity_prompts(
            system.workspace, tenant_id=tenant_id, scene_id=scene_id, commit_goals=commit_goals
        ),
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
    out = await run_studio_on_tenant(
        tenant_id,
        lambda system: _active_learner.self_teach_from_cross_modal_context(
            system.workspace,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            max_spatial_dist_px=body.max_spatial_dist_px,
        ),
    )
    return {"ok": True, "tenant_id": tenant_id, "outcome": asdict(out)}


@router.post("/studio/multimodal/curiosity/resolve")
async def resolve_multimodal_curiosity_endpoint(
    request: Request, body: ResolveCuriosityRequest
) -> dict[str, Any]:
    """Interactively teach an unresolved novelty hypothesis via user label."""
    tenant_id = get_tenant_id(request)
    img_opt = _decode_b64_bytes(body.image_b64, field_name="image_b64") if body.image_b64 else None
    wav_opt = _decode_b64_bytes(body.wav_b64, field_name="wav_b64") if body.wav_b64 else None
    try:
        out = await run_studio_on_tenant(
            tenant_id,
            lambda system: _active_learner.resolve_curiosity_with_label(
                system.workspace,
                hypothesis_id=body.hypothesis_id,
                label=body.label,
                tenant_id=tenant_id,
                image_bytes=img_opt,
                wav_bytes=wav_opt,
                speaker_id=body.speaker_id,
                lang=body.lang,
                use_native=body.use_native,
            ),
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


def _resolve_ws_secret(ws: WebSocket) -> str:
    app = getattr(ws, "app", None)
    for mw in getattr(app, "user_middleware", ()):
        kwargs = getattr(mw, "kwargs", {})
        if isinstance(kwargs, dict) and kwargs.get("secret_key"):
            return str(kwargs["secret_key"])
    return os.environ.get("HBLLM_JWT_SECRET", "")


class MultimodalStreamHub:
    """Tenant- and scene-isolated WebSocket hub driving live multimodal perception loops."""

    def __init__(
        self,
        *,
        max_payload_bytes: int = 2_097_152,
        max_messages_per_second: int = 60,
        max_sessions: int = 256,
        session_idle_ttl_s: float = 3600.0,
    ) -> None:
        self._max_payload_bytes = max(1024, int(max_payload_bytes))
        self._max_messages_per_second = max(1, int(max_messages_per_second))
        self._max_sessions = max(1, int(max_sessions))
        self._session_idle_ttl_s = max(1.0, float(session_idle_ttl_s))
        self._subscribers: dict[tuple[str, str, str, str], set[WebSocket]] = defaultdict(set)
        self._subscriber_exp: dict[int, float | None] = {}
        self._sessions: dict[tuple[str, str, str, str], LiveMultimodalStreamSession] = {}
        self._session_last_active: dict[tuple[str, str, str, str], float] = {}
        self._rate_windows: dict[int, deque[float]] = defaultdict(deque)

    @property
    def max_payload_bytes(self) -> int:
        return self._max_payload_bytes

    def is_origin_allowed(self, origin: str | None) -> bool:
        raw_allow = os.environ.get("HBLLM_WS_ALLOWED_ORIGINS", "").strip()
        if not raw_allow:
            return True
        allowed = {item.strip().rstrip("/") for item in raw_allow.split(",") if item.strip()}
        if not origin:
            return False
        return origin.strip().rstrip("/") in allowed

    def check_rate_limit(self, ws: WebSocket, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        win = self._rate_windows[id(ws)]
        cutoff = t - 1.0
        while win and win[0] <= cutoff:
            win.popleft()
        if len(win) >= self._max_messages_per_second:
            return False
        win.append(t)
        return True

    def register(
        self,
        tenant_id: str,
        scene_id: str,
        ws: WebSocket,
        *,
        principal_id: str = "",
        producer_id: str = "",
        token_exp: float | None = None,
    ) -> None:
        key = (tenant_id, principal_id, scene_id, producer_id)
        self._subscribers[key].add(ws)
        self._subscriber_exp[id(ws)] = token_exp
        self._session_last_active[key] = time.monotonic()

    def unregister(
        self,
        tenant_id: str,
        scene_id: str,
        ws: WebSocket,
        *,
        principal_id: str = "",
        producer_id: str = "",
        cleanup_empty: bool = False,
    ) -> None:
        key = (tenant_id, principal_id, scene_id, producer_id)
        subs = self._subscribers.get(key)
        if subs is not None:
            subs.discard(ws)
            if not subs:
                self._subscribers.pop(key, None)
                if cleanup_empty:
                    self._sessions.pop(key, None)
                    self._session_last_active.pop(key, None)
        self._rate_windows.pop(id(ws), None)
        self._subscriber_exp.pop(id(ws), None)

    def _evict_expired_sessions(self) -> None:
        now = time.monotonic()
        stale = [
            k
            for k, last_t in self._session_last_active.items()
            if (now - last_t) > self._session_idle_ttl_s and not self._subscribers.get(k)
        ]
        for k in stale:
            self._sessions.pop(k, None)
            self._session_last_active.pop(k, None)

    def get_or_create_session(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_id: str,
        principal_id: str = "",
        producer_id: str = "",
    ) -> LiveMultimodalStreamSession:
        self._evict_expired_sessions()
        key = (tenant_id, principal_id, scene_id, producer_id)
        sess = self._sessions.get(key)
        if sess is None:
            if len(self._sessions) >= self._max_sessions:
                oldest_key = next(iter(self._sessions))
                self._sessions.pop(oldest_key, None)
                self._session_last_active.pop(oldest_key, None)
            sess = LiveMultimodalStreamSession(
                workspace,
                tenant_id=tenant_id,
                scene_id=scene_id,
                principal_id=principal_id,
                producer_id=producer_id,
                visual_concepts=_vis_concepts,
                speech_engine=_speech_engine,
                bridge=_bridge,
            )
            self._sessions[key] = sess
        self._session_last_active[key] = time.monotonic()
        return sess

    def list_sessions_for_tenant(
        self, tenant_id: str, *, principal_id: str | None = None
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for (t_id, p_id, s_id, prod_id), sess in sorted(self._sessions.items()):
            if t_id != tenant_id:
                continue
            if principal_id is not None and p_id != principal_id:
                continue
            snap = sess.status_snapshot()
            snap["principal_id"] = p_id
            snap["producer_id"] = prod_id
            snap["subscriber_count"] = len(self._subscribers.get((t_id, p_id, s_id, prod_id), ()))
            out.append(snap)
        return out

    async def broadcast_update(
        self,
        tenant_id: str,
        scene_id: str,
        payload: dict[str, Any],
        *,
        principal_id: str = "",
        producer_id: str = "",
    ) -> None:
        key = (tenant_id, principal_id, scene_id, producer_id)
        subs = list(self._subscribers.get(key, ()))
        if subs:
            text_payload = json.dumps(payload)
            now_wall = time.time()
            dead: list[WebSocket] = []
            for sub_ws in subs:
                sub_exp = self._subscriber_exp.get(id(sub_ws))
                if sub_exp is not None and now_wall >= sub_exp:
                    try:
                        await sub_ws.close(code=1008, reason="Token expired before outbound send")
                    except Exception as exc:
                        logger.debug("Multimodal WS expired close failed: %s", exc)
                    dead.append(sub_ws)
                    continue
                try:
                    await sub_ws.send_text(text_payload)
                except Exception as exc:
                    logger.debug("Multimodal WS send failed (%s:%s): %s", tenant_id, scene_id, exc)
                    dead.append(sub_ws)
            for dead_ws in dead:
                self.unregister(
                    tenant_id,
                    scene_id,
                    dead_ws,
                    principal_id=principal_id,
                    producer_id=producer_id,
                )

        bus = get_bus()
        if bus is not None and hasattr(bus, "publish"):
            try:
                await bus.publish(
                    "multimodal.stream.update",
                    Message(
                        type=MessageType.EVENT,
                        source_node_id="studio_multimodal_hub",
                        topic="multimodal.stream.update",
                        tenant_id=tenant_id,
                        session_id=scene_id,
                        payload={
                            **payload,
                            "principal_id": principal_id,
                            "producer_id": producer_id,
                        },
                    ),
                )
            except Exception as exc:
                logger.debug("MessageBus multimodal stream publish skipped: %s", exc)

    def reset(self) -> None:
        self._subscribers.clear()
        self._subscriber_exp.clear()
        self._sessions.clear()
        self._session_last_active.clear()
        self._rate_windows.clear()


_multimodal_stream_hub = MultimodalStreamHub()


def get_multimodal_stream_hub() -> MultimodalStreamHub:
    """Return the shared Studio ``MultimodalStreamHub`` singleton."""
    return _multimodal_stream_hub


@router.get("/studio/multimodal/streams")
async def list_multimodal_streams_endpoint(request: Request) -> dict[str, Any]:
    """List live multimodal streaming sessions scoped strictly to caller's tenant & principal."""
    from hbllm.serving.auth import resolve_authenticated_principal

    tenant_id = get_tenant_id(request)
    principal_id = resolve_authenticated_principal(request, tenant_id)
    streams = _multimodal_stream_hub.list_sessions_for_tenant(tenant_id, principal_id=principal_id)
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "principal_id": principal_id,
        "streams_count": len(streams),
        "streams": streams,
    }


def _ws_error(code: str, error: str) -> str:
    return json.dumps({"type": "multimodal.error", "code": code, "error": error})


@router.websocket("/studio/multimodal/ws")
async def multimodal_stream_websocket(ws: WebSocket) -> None:
    """Fail-closed JWT WebSocket for live streaming audio PCM, camera frames & telemetry."""
    origin = ws.headers.get("origin")
    if not _multimodal_stream_hub.is_origin_allowed(origin):
        await ws.close(code=1008, reason="Disallowed origin")
        return

    token = ws.query_params.get("token", "")
    scene_id = str(ws.query_params.get("scene_id") or "default").strip() or "default"
    unsafe_dev_auth = os.environ.get("HBLLM_UNSAFE_DEV_AUTH", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    token_exp: float | None = None

    if not token and os.environ.get("HBLLM_ENV", "").lower() != "production" and unsafe_dev_auth:
        from hbllm.security.identity_resolver import resolve_sovereign_identity

        tenant_id, _ = resolve_sovereign_identity()
        principal_id = tenant_id
    else:
        if not token:
            await ws.close(code=1008, reason="Missing authentication token")
            return
        secret_key = _resolve_ws_secret(ws)
        if not secret_key:
            await ws.close(code=1011, reason="Server auth not configured")
            return
        decode_kwargs: dict[str, Any] = {
            "algorithms": ["HS256"],
            "options": {"require": ["exp", "tenant_id"]},
        }
        expected_iss = os.environ.get("HBLLM_JWT_ISSUER", "").strip()
        expected_aud = os.environ.get("HBLLM_JWT_AUDIENCE", "").strip()
        if expected_iss:
            decode_kwargs["issuer"] = expected_iss
        if expected_aud:
            decode_kwargs["audience"] = expected_aud
        try:
            payload = pyjwt.decode(token, secret_key, **decode_kwargs)
            tenant_id_raw = payload.get("tenant_id")
            if not tenant_id_raw or not isinstance(tenant_id_raw, str):
                await ws.close(code=1008, reason="Token missing tenant_id")
                return
            tenant_id = tenant_id_raw
            raw_pid = str(
                payload.get("principal_id") or payload.get("user_id") or payload.get("sub") or ""
            ).strip()
            if not raw_pid:
                await ws.close(code=1008, reason="Token missing principal_id/sub/user_id")
                return
            principal_id = raw_pid
            # CU-R06: Bind producer_id to verified JWT claim or server-generated ID (never client query param).
            producer_id = str(
                payload.get("producer_id")
                or payload.get("device_id")
                or f"ws_{uuid.uuid4().hex[:12]}"
            ).strip()
            raw_exp = payload.get("exp")
            if raw_exp is not None:
                token_exp = float(raw_exp)
            authorized_scenes = payload.get("authorized_scene_ids")
            if authorized_scenes is None:
                authorized_scenes = payload.get("scene_ids")
            if authorized_scenes is not None:
                if not isinstance(authorized_scenes, (list, tuple)) or scene_id not in [
                    str(s) for s in authorized_scenes
                ]:
                    await ws.close(code=1008, reason="Unauthorized scene_id")
                    return
        except pyjwt.ExpiredSignatureError:
            await ws.close(code=1008, reason="Token expired")
            return
        except pyjwt.InvalidTokenError:
            await ws.close(code=1008, reason="Invalid token")
            return

    if "producer_id" not in locals():
        producer_id = f"ws_{uuid.uuid4().hex[:12]}"

    await ws.accept()
    ws_state = resolve_studio_workspace(tenant_id)
    session = _multimodal_stream_hub.get_or_create_session(
        ws_state,
        tenant_id=tenant_id,
        scene_id=scene_id,
        principal_id=principal_id,
        producer_id=producer_id,
    )
    _multimodal_stream_hub.register(
        tenant_id,
        scene_id,
        ws,
        principal_id=principal_id,
        producer_id=producer_id,
        token_exp=token_exp,
    )

    try:
        await ws.send_text(
            json.dumps({"type": "multimodal.status", "status": session.status_snapshot()})
        )
        while True:
            if token_exp is not None and time.time() >= token_exp:
                await ws.close(code=1008, reason="Token expired mid-session")
                break
            idle_timeout = (
                max(0.1, min(30.0, token_exp - time.time())) if token_exp is not None else 30.0
            )
            try:
                raw_msg = await asyncio.wait_for(ws.receive_text(), timeout=idle_timeout)
            except asyncio.TimeoutError:
                if token_exp is not None and time.time() >= token_exp:
                    await ws.close(code=1008, reason="Token expired while idle")
                    break
                continue
            if token_exp is not None and time.time() >= token_exp:
                await ws.close(code=1008, reason="Token expired mid-session")
                break

            if len(raw_msg.encode("utf-8")) > _multimodal_stream_hub.max_payload_bytes:
                await ws.send_text(
                    _ws_error(
                        "payload_too_large",
                        f"Payload exceeds max_payload_bytes={_multimodal_stream_hub.max_payload_bytes}",
                    )
                )
                continue

            if not _multimodal_stream_hub.check_rate_limit(ws):
                await ws.send_text(
                    _ws_error("rate_limited", "WebSocket message rate limit exceeded")
                )
                continue

            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                await ws.send_text(_ws_error("invalid_json", "Invalid JSON"))
                continue
            if not isinstance(data, dict):
                continue

            msg_type = str(data.get("type") or "").strip()
            if msg_type == "ping":
                await ws.send_text(json.dumps({"type": "pong", "timestamp": time.time()}))
                continue
            if msg_type == "status":
                await ws.send_text(
                    json.dumps({"type": "multimodal.status", "status": session.status_snapshot()})
                )
                continue

            try:
                if msg_type == "audio.pcm":
                    pcm_b = base64.b64decode(str(data.get("pcm_b64") or ""), validate=True)
                    ts_opt = (
                        float(data["timestamp_s"]) if data.get("timestamp_s") is not None else None
                    )
                    upd = session.ingest_audio_pcm(pcm_b, timestamp_s=ts_opt)
                elif msg_type == "audio.flush":
                    ts_opt = (
                        float(data["timestamp_s"]) if data.get("timestamp_s") is not None else None
                    )
                    upd = session.flush_audio(timestamp_s=ts_opt)
                elif msg_type == "camera.frame":
                    img_b = base64.b64decode(str(data.get("image_b64") or ""), validate=True)
                    ts_opt = (
                        float(data["timestamp_s"]) if data.get("timestamp_s") is not None else None
                    )
                    ocr_regions = data.get("ocr_regions") or ()
                    auto_ocr = bool(data.get("auto_ocr", False))
                    upd = session.ingest_camera_frame(
                        img_b,
                        timestamp_s=ts_opt,
                        ocr_regions=ocr_regions,
                        auto_ocr=auto_ocr,
                    )
                elif msg_type == "telemetry.sample":
                    ch = str(data.get("channel") or "").strip()
                    val = float(data["value"])
                    unit = str(data.get("unit") or "")
                    ts_opt = (
                        float(data["timestamp_s"]) if data.get("timestamp_s") is not None else None
                    )
                    flush_flag = bool(data.get("flush", False))
                    upd = session.ingest_telemetry_sample(
                        ch, val, unit=unit, timestamp_s=ts_opt, flush=flush_flag
                    )
                elif msg_type == "curiosity.resolve":
                    hyp_id = str(data.get("hypothesis_id") or "").strip()
                    lbl = str(data.get("label") or "").strip()
                    img_opt = (
                        base64.b64decode(str(data["image_b64"]), validate=True)
                        if data.get("image_b64")
                        else None
                    )
                    wav_opt = (
                        base64.b64decode(str(data["wav_b64"]), validate=True)
                        if data.get("wav_b64")
                        else None
                    )
                    upd = session.resolve_curiosity(
                        hyp_id, lbl, image_bytes=img_opt, wav_bytes=wav_opt
                    )
                else:
                    await ws.send_text(
                        _ws_error("unsupported_type", f"Unsupported message type {msg_type!r}")
                    )
                    continue
            except (KeyError, TypeError, ValueError) as exc:
                await ws.send_text(_ws_error("invalid_message", str(exc)))
                continue

            await _multimodal_stream_hub.broadcast_update(
                tenant_id,
                scene_id,
                {"type": "multimodal.update", "update": upd.to_dict()},
                principal_id=principal_id,
                producer_id=producer_id,
            )
    except WebSocketDisconnect:
        pass
    finally:
        _multimodal_stream_hub.unregister(
            tenant_id,
            scene_id,
            ws,
            principal_id=principal_id,
            producer_id=producer_id,
            cleanup_empty=False,
        )

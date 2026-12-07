"""Studio Multimodal Correlation, Word-Book Grounding, and Belief Verification Endpoints."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.serving.studio.helpers import get_tenant_id, resolve_studio_workspace

router = APIRouter()
_bridge = MultimodalKnowledgeBridge()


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

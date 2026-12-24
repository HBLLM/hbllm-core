"""
Studio Emotion Endpoint — Tenant/agent-scoped EmotionEngine lookup (CU-022).

Never scans unscoped global plugin nodes across tenants and never fabricates
neutral 0.0 valence/arousal when no emotion engine is loaded.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from fastapi import APIRouter, Request

from hbllm.serving.studio.helpers import get_brain, get_node_map, get_tenant_id

logger = logging.getLogger(__name__)

router = APIRouter()


def _node_matches_scope(node: Any, tenant_id: str, agent_name: str) -> bool:
    """Return True only when *node* explicitly matches tenant_id (and agent_name if set)."""
    node_tenant = getattr(node, "tenant_id", None)
    if node_tenant is not None and str(node_tenant) != tenant_id:
        return False
    node_agent = getattr(node, "agent_name", None)
    if node_agent is not None and agent_name and str(node_agent) != agent_name:
        return False
    return True


@router.get("/api/emotion/state")
async def get_emotion_state(request: Request, agent_name: str = "assistant"):
    """Get current tenant- and agent-scoped emotional state without synthetic neutral fallback."""
    tenant_id = get_tenant_id(request)
    req_state = getattr(request, "state", None)
    principal_id = getattr(req_state, "principal_id", None) if req_state is not None else None
    clean_agent = (agent_name or "assistant").strip()

    brain = get_brain()
    brain_tenant = getattr(brain, "tenant_id", None) if brain is not None else None
    # Only query brain's node_map when the brain is explicitly scoped to this tenant.
    node_map = get_node_map() if (brain is not None and brain_tenant == tenant_id) else {}
    emotion_engine = node_map.get("EmotionEngine")

    if (
        emotion_engine
        and hasattr(emotion_engine, "get_state")
        and _node_matches_scope(emotion_engine, tenant_id, clean_agent)
    ):
        get_state_fn = emotion_engine.get_state
        sig = inspect.signature(get_state_fn)
        kwargs: dict[str, Any] = {}
        if "tenant_id" in sig.parameters:
            kwargs["tenant_id"] = tenant_id
        if "agent_name" in sig.parameters:
            kwargs["agent_name"] = clean_agent
        if "principal_id" in sig.parameters and principal_id is not None:
            kwargs["principal_id"] = principal_id
        state = get_state_fn(**kwargs)
        if isinstance(state, dict):
            return {
                "tenant_id": tenant_id,
                "agent_name": clean_agent,
                "valence": state.get("valence"),
                "arousal": state.get("arousal"),
                "emotion_label": state.get("label", "unavailable"),
                "dominant_emotion": state.get("dominant"),
                "status": "active",
                "measured": state.get("valence") is not None and state.get("arousal") is not None,
                "source": "core_engine",
            }

    emotion_node = node_map.get("EmotionNode")
    if emotion_node and _node_matches_scope(emotion_node, tenant_id, clean_agent):
        valence = getattr(emotion_node, "current_valence", None)
        arousal = getattr(emotion_node, "current_arousal", None)
        if valence is not None and arousal is not None:
            label = "neutral"
            if valence > 0.3:
                label = "happy"
            elif valence > 0.0:
                label = "content"
            elif valence < -0.3:
                label = "sad"
            elif valence < 0.0:
                label = "uneasy"
            return {
                "tenant_id": tenant_id,
                "agent_name": clean_agent,
                "valence": valence,
                "arousal": arousal,
                "emotion_label": label,
                "dominant_emotion": label,
                "status": "active",
                "measured": True,
                "source": "legacy_node",
            }

    return {
        "tenant_id": tenant_id,
        "agent_name": clean_agent,
        "valence": None,
        "arousal": None,
        "emotion_label": "unavailable",
        "dominant_emotion": None,
        "status": "not_loaded",
        "measured": False,
        "source": "none",
    }

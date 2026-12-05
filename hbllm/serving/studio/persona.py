"""Studio Persona Endpoints — Pure-HCIR PersonalizationService (with optional PersonaEngine)."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from hbllm.hcir.personalization import PersonalizationService
from hbllm.hcir.types import SecurityLevel
from hbllm.serving.auth import extract_principal_context
from hbllm.serving.routes.memory import _run_on_tenant_system
from hbllm.serving.studio.helpers import get_node, get_tenant_id

logger = logging.getLogger(__name__)

router = APIRouter()

_PERSONA_DEFAULTS: dict[str, Any] = {
    "verbosity": "balanced",
    "tone": "neutral",
    "emoji_preference": "minimal",
    "interaction_count": 5,
    "topics_of_interest": ["AI", "cognitive architecture"],
}

_VERBOSITY_LABEL_TO_WEIGHT: dict[str, float] = {
    "concise": 0.2,
    "short": 0.2,
    "brief": 0.2,
    "balanced": 0.5,
    "detailed": 0.85,
    "verbose": 0.85,
}


def _get_persona_from_engine(tenant_id: str) -> dict[str, Any] | None:
    """Try to get persona traits from legacy PersonaEngine node when mounted."""
    node = get_node("PersonaEngine")
    if not node:
        return None
    try:
        if hasattr(node, "get_traits"):
            traits = node.get_traits(tenant_id)
            if traits:
                return traits if isinstance(traits, dict) else traits.to_dict()
    except Exception as exc:
        logger.debug("PersonaEngine query failed: %s", exc)
    return None


def _get_personalization_service(system: Any) -> PersonalizationService:
    svc = getattr(getattr(system, "services", None), "personalization_service", None)
    if isinstance(svc, PersonalizationService):
        return svc
    svc = PersonalizationService(
        workspace=system.workspace,
        tiered_workspace=getattr(system, "tiered_workspace", None),
        event_bus=getattr(getattr(system, "services", None), "event_bus", None),
    )
    if getattr(system, "services", None) is not None:
        system.services.personalization_service = svc
    return svc


async def _get_hcir_personalization(request: Request, tenant_id: str) -> dict[str, Any] | None:
    """Resolve Pure-HCIR PersonalizationService profile for the authenticated principal."""
    principal = extract_principal_context(request)
    device_id = str(getattr(request.state, "device_id", None) or "default")

    def _extract(system: Any) -> dict[str, Any] | None:
        svc = _get_personalization_service(system)
        profile = svc.resolve_profile(
            tenant_id=tenant_id,
            principal=principal,
            device_id=device_id,
        )
        has_persisted = any(
            pref.source_scope != "default" for pref in profile.preferences.values()
        ) or bool(profile.fuzzy_thresholds)
        if not has_persisted:
            return None
        v = profile.verbosity
        verb_label = "concise" if v <= 0.3 else ("detailed" if v >= 0.7 else "balanced")
        out: dict[str, Any] = {
            "verbosity": verb_label,
            "verbosity_weight": v,
            "confirmation_caution": profile.confirmation_caution,
            "preferred_language": profile.preferred_language,
            "personalization": profile.to_dict(),
        }
        for dim, pref in profile.preferences.items():
            if pref.source_scope != "default" and pref.value is not None and dim != "verbosity":
                out[dim] = pref.value
        return out

    return await _run_on_tenant_system(tenant_id, _extract)


@router.get("/api/persona/profile")
async def get_persona_profile(request: Request) -> dict[str, Any]:
    """Get persona profile — tries PersonaEngine, Pure-HCIR PersonalizationService, then defaults."""
    tenant_id = get_tenant_id(request)

    traits = _get_persona_from_engine(tenant_id)
    if traits:
        merged = {**_PERSONA_DEFAULTS, **traits}
        merged["source"] = "engine"
        return merged

    hcir_traits = await _get_hcir_personalization(request, tenant_id)
    if hcir_traits:
        merged = {**_PERSONA_DEFAULTS, **hcir_traits}
        merged["source"] = "hcir"
        return merged

    return {**_PERSONA_DEFAULTS, "source": "defaults"}


@router.put("/api/persona/override")
async def override_persona(request: Request) -> dict[str, Any]:
    """Override persona traits via PersonaEngine or Pure-HCIR PersonalizationService."""
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Persona override payload must be an object")
    tenant_id = get_tenant_id(request)

    node = get_node("PersonaEngine")
    if node and hasattr(node, "update_traits"):
        try:
            node.update_traits(tenant_id, body)
            return {"status": "ok", "source": "engine"}
        except Exception as exc:
            logger.debug("PersonaEngine update failed: %s", exc)

    principal = extract_principal_context(request)
    device_id = str(getattr(request.state, "device_id", None) or "default")
    raw_scope = str(body.get("scope") or "user").strip().lower()
    scope_level = SecurityLevel.TENANT if raw_scope == "tenant" else SecurityLevel.USER

    def _apply(system: Any) -> tuple[bool, int, str, list[str]]:
        svc = _get_personalization_service(system)
        updated_ids: list[str] = []
        for key, raw_val in body.items():
            if key == "scope":
                continue
            dim = str(key).strip()
            if not dim:
                continue
            meta: dict[str, Any] | None = None
            if dim == "verbosity":
                if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                    weight = float(raw_val)
                else:
                    weight = _VERBOSITY_LABEL_TO_WEIGHT.get(str(raw_val).strip().lower(), 0.5)
            elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                weight = float(raw_val)
            else:
                weight = 1.0
                meta = {"value": raw_val}
            ok, code, msg, node_id = svc.set_preference(
                tenant_id=tenant_id,
                dimension=dim,
                weight=weight,
                principal=principal,
                scope_level=scope_level,
                device_id=device_id,
                value_metadata=meta,
                reason=f"Studio persona override ({dim})",
            )
            if not ok:
                return False, code, msg, updated_ids
            if node_id:
                updated_ids.append(node_id)
        return True, 200, "OK", updated_ids

    ok, code, msg, updated_ids = await _run_on_tenant_system(tenant_id, _apply)
    if not ok:
        raise HTTPException(status_code=code, detail=msg)
    return {"status": "ok", "source": "hcir", "updated_node_ids": updated_ids}


@router.post("/api/persona/reset")
async def reset_persona(request: Request) -> dict[str, Any]:
    """Reset persona traits to defaults via PersonaEngine or Pure-HCIR PersonalizationService."""
    tenant_id = get_tenant_id(request)

    node = get_node("PersonaEngine")
    if node and hasattr(node, "reset_traits"):
        try:
            node.reset_traits(tenant_id)
            return {"status": "ok", "source": "engine"}
        except Exception as exc:
            logger.debug("PersonaEngine reset failed: %s", exc)

    principal = extract_principal_context(request)
    device_id = str(getattr(request.state, "device_id", None) or "default")

    def _reset(system: Any) -> tuple[bool, int, int, str]:
        svc = _get_personalization_service(system)
        return svc.reset_preferences(
            tenant_id=tenant_id,
            principal=principal,
            scope_level=SecurityLevel.USER,
            device_id=device_id,
        )

    ok, code, removed_count, msg = await _run_on_tenant_system(tenant_id, _reset)
    if not ok:
        raise HTTPException(status_code=code, detail=msg)
    return {"status": "ok", "source": "hcir", "removed_count": removed_count}


@router.delete("/api/persona/override")
async def clear_persona_overrides(request: Request) -> dict[str, Any]:
    """Clear all persona overrides."""
    return await reset_persona(request)

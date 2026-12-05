"""Layered Personalization Profile & Preference Routes (ADR 010 Extension).

Endpoints:
  GET    /v1/personalization/profile  — Resolve effective personalization profile
  PATCH  /v1/personalization/profile  — Update user/device/tenant preferences & thresholds
  DELETE /v1/personalization/profile  — Reset scoped preferences or fuzzy thresholds
"""

from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from hbllm.hcir.personalization import PersonalizationService
from hbllm.hcir.types import SecurityLevel
from hbllm.serving.auth import extract_principal_context
from hbllm.serving.deps import get_tenant_id
from hbllm.serving.routes.memory import _run_on_tenant_system

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["personalization"])

_SCOPE_MAP: dict[str, SecurityLevel] = {
    "user": SecurityLevel.USER,
    "tenant": SecurityLevel.TENANT,
    "device": SecurityLevel.DEVICE,
}


class PreferencePatchRequest(BaseModel):
    """Payload to update scoped preferences, language, or personal fuzzy thresholds."""

    preferences: dict[str, float] = Field(
        default_factory=dict, description="Mapping of dimension -> weight [0.0, 1.0]"
    )
    scope: Literal["user", "tenant", "device"] = Field(
        default="user", description="Target scope level (tenant requires ADMIN/owner)"
    )
    preferred_language: str | None = Field(
        default=None, description="Optional ISO language preference (e.g., en, si, ta)"
    )
    fuzzy_thresholds: list[dict[str, Any]] = Field(
        default_factory=list,
        description="List of {target_id, value, contextual_scope?} adaptive thresholds",
    )
    reason: str = Field(default="", description="Optional audit rationale")


def _get_personalization_service(system: Any) -> PersonalizationService:
    svc = getattr(system.services, "personalization_service", None)
    if isinstance(svc, PersonalizationService):
        return svc
    svc = PersonalizationService(
        workspace=system.workspace,
        tiered_workspace=getattr(system, "tiered_workspace", None),
        event_bus=getattr(system.services, "event_bus", None),
    )
    system.services.personalization_service = svc
    return svc


@router.get("/personalization/profile")
async def get_personalization_profile(request: Request) -> Any:
    """Resolve the caller's layered personalization profile (device > user > tenant > default)."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)
    device_id = str(getattr(request.state, "device_id", None) or "default")

    def _op(system: Any) -> dict[str, Any]:
        svc = _get_personalization_service(system)
        profile = svc.resolve_profile(
            tenant_id=tenant_id,
            principal=principal,
            device_id=device_id,
        )
        return profile.to_dict()

    return await _run_on_tenant_system(tenant_id, _op)


@router.patch("/personalization/profile")
async def patch_personalization_profile(
    request: Request,
    body: PreferencePatchRequest,
) -> Any:
    """Update scoped preferences, language, or personal fuzzy thresholds."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)
    device_id = str(getattr(request.state, "device_id", None) or "default")
    scope_level = _SCOPE_MAP[body.scope]

    def _op(system: Any) -> tuple[bool, int, str, list[str], dict[str, Any] | None]:
        svc = _get_personalization_service(system)
        updated_ids: list[str] = []

        for dim, weight in body.preferences.items():
            ok, code, msg, node_id = svc.set_preference(
                tenant_id=tenant_id,
                dimension=dim,
                weight=float(weight),
                principal=principal,
                scope_level=scope_level,
                device_id=device_id,
                reason=body.reason,
            )
            if not ok:
                return False, code, msg, updated_ids, None
            if node_id:
                updated_ids.append(node_id)

        if body.preferred_language is not None:
            lang = body.preferred_language.strip()
            if lang:
                ok, code, msg, node_id = svc.set_preference(
                    tenant_id=tenant_id,
                    dimension="language",
                    weight=1.0,
                    principal=principal,
                    scope_level=scope_level,
                    device_id=device_id,
                    value_metadata={"value": lang},
                    reason=body.reason or f"Preferred language set to '{lang}'",
                )
                if not ok:
                    return False, code, msg, updated_ids, None
                if node_id:
                    updated_ids.append(node_id)

        for entry in body.fuzzy_thresholds:
            target_id = str(entry.get("target_id") or "").strip()
            val = entry.get("value")
            if not target_id or not isinstance(val, (int, float)) or isinstance(val, bool):
                return (
                    False,
                    400,
                    "Each fuzzy threshold requires target_id and numeric value.",
                    updated_ids,
                    None,
                )
            ctx_scope = str(entry.get("contextual_scope") or "default")
            ok, code, msg, node_id = svc.update_fuzzy_threshold(
                tenant_id=tenant_id,
                target_id=target_id,
                observed_value=float(val),
                principal=principal,
                contextual_scope=ctx_scope,
                scope_level=scope_level,
                device_id=device_id,
                reason=body.reason,
            )
            if not ok:
                return False, code, msg, updated_ids, None
            if node_id:
                updated_ids.append(node_id)

        profile = svc.resolve_profile(
            tenant_id=tenant_id,
            principal=principal,
            device_id=device_id,
        )
        return True, 200, "Personalization updated.", updated_ids, profile.to_dict()

    ok, code, msg, updated_ids, profile_dict = await _run_on_tenant_system(tenant_id, _op)
    if not ok:
        raise HTTPException(status_code=code, detail=msg)
    return {
        "status": "updated",
        "updated_node_ids": updated_ids,
        "profile": profile_dict,
    }


@router.delete("/personalization/profile")
async def reset_personalization_profile(
    request: Request,
    dimension: str | None = Query(default=None),
    scope: Literal["user", "tenant", "device"] = Query(default="user"),
) -> Any:
    """Reset scoped preferences or personal fuzzy thresholds."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)
    device_id = str(getattr(request.state, "device_id", None) or "default")
    scope_level = _SCOPE_MAP[scope]

    def _op(system: Any) -> tuple[bool, int, int, str, dict[str, Any] | None]:
        svc = _get_personalization_service(system)
        ok, code, removed_count, msg = svc.reset_preferences(
            tenant_id=tenant_id,
            principal=principal,
            dimension=dimension,
            scope_level=scope_level,
            device_id=device_id,
        )
        if not ok:
            return False, code, 0, msg, None
        profile = svc.resolve_profile(
            tenant_id=tenant_id,
            principal=principal,
            device_id=device_id,
        )
        return True, 200, removed_count, msg, profile.to_dict()

    ok, code, removed_count, msg, profile_dict = await _run_on_tenant_system(tenant_id, _op)
    if not ok:
        raise HTTPException(status_code=code, detail=msg)
    return {
        "status": "reset",
        "removed_count": removed_count,
        "detail": msg,
        "profile": profile_dict,
    }


__all__ = ["PreferencePatchRequest", "router"]

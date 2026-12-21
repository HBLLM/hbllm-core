"""
Shared helpers for Studio sub-routers.

Eliminates the repeated ``_state.get("brain"); _get_node_map(brain)``
boilerplate from every endpoint.
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import HTTPException

from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.state import _get_node_map, _state


def get_brain() -> Any:
    """Return the brain instance or None."""
    return _state.get("brain")


def get_bus() -> Any:
    """Return the message bus from the brain, or None."""
    brain = get_brain()
    return getattr(brain, "bus", None)


def require_bus() -> Any:
    """Return the message bus or raise 503."""
    bus = get_bus()
    if not bus:
        raise HTTPException(status_code=503, detail="Brain pipeline not initialized")
    return bus


def get_node_map() -> dict[str, Any]:
    """Return the node map from the current brain."""
    brain = get_brain()
    return _get_node_map(brain)


def get_node(class_name: str) -> Any | None:
    """Lookup a node by class name from the brain."""
    return get_node_map().get(class_name)


def require_node(class_name: str) -> Any:
    """Lookup a node by class name or raise 503."""
    node = get_node(class_name)
    if not node:
        raise HTTPException(
            status_code=503,
            detail=f"{class_name} not loaded",
        )
    return node


def get_data_dir() -> str:
    """Return HBLLM_DATA_DIR (default: 'data')."""
    return os.environ.get("HBLLM_DATA_DIR", "data")


def get_tenant_id(request: Any) -> str:
    """Extract authenticated tenant_id from request state (fail closed with 401)."""
    state = getattr(request, "state", None)
    tenant_id = getattr(state, "tenant_id", None) if state is not None else None
    if not tenant_id or not isinstance(tenant_id, str):
        raise HTTPException(status_code=401, detail="Authenticated tenant_id required")
    return tenant_id


def get_user_id(request: Any) -> str:
    """Extract user_id from request state (falls back to authenticated tenant_id)."""
    state = getattr(request, "state", None)
    user_id = getattr(state, "user_id", None) if state is not None else None
    if user_id and isinstance(user_id, str):
        return user_id
    return get_tenant_id(request)


def ensure_studio_hubs_attached(event_bus: Any | None = None) -> bool:
    """Attach all 4 Studio WS hubs (canvas, audio, sensory, motion) to the active KernelEventBus."""
    bus = event_bus
    if bus is None:
        brain = get_brain()
        services = getattr(brain, "hcir_services", None) if brain is not None else None
        bus = getattr(services, "event_bus", None) if services is not None else None
    if bus is None:
        return False

    from hbllm.serving.studio.canvas import get_canvas_hub
    from hbllm.serving.studio.motion import get_motion_hub
    from hbllm.serving.studio.sensory import get_sensory_hub
    from hbllm.serving.studio.soundscape import get_soundscape_hub

    for hub in (get_canvas_hub(), get_soundscape_hub(), get_sensory_hub(), get_motion_hub()):
        hub.attach_kernel_event_bus(bus)
    return True


def resolve_studio_workspace(tenant_id: str | None = None) -> HCIRWorkspaceState:
    """Return a strictly tenant-scoped HCIR workspace (fail closed with 401 if unauthenticated)."""
    clean_tenant = tenant_id.strip() if isinstance(tenant_id, str) else ""
    if not clean_tenant:
        raise HTTPException(status_code=401, detail="Authenticated tenant_id required")

    brain = get_brain()
    services = getattr(brain, "hcir_services", None) if brain is not None else None
    brain_tenant = getattr(brain, "tenant_id", None) if brain is not None else None
    if services is not None and brain_tenant == clean_tenant:
        bus = getattr(services, "event_bus", None)
        if bus is not None:
            ensure_studio_hubs_attached(bus)
        ws = getattr(services, "workspace", None)
        if isinstance(ws, HCIRWorkspaceState):
            return ws

    workspaces = _state.setdefault("studio_workspaces", {})
    if not isinstance(workspaces, dict):
        workspaces = {}
        _state["studio_workspaces"] = workspaces
    existing = workspaces.get(clean_tenant)
    if isinstance(existing, HCIRWorkspaceState):
        return existing

    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.tier_types import WorkspaceTier

    created = HCIRWorkspaceState()
    svc = KernelServices.create_default(created)
    workspaces[clean_tenant] = created
    services_map = _state.setdefault("studio_services_map", {})
    if not isinstance(services_map, dict):
        services_map = {}
        _state["studio_services_map"] = services_map
    services_map[clean_tenant] = svc

    grants_map = _state.setdefault("studio_seed_grants", {})
    if not isinstance(grants_map, dict):
        grants_map = {}
        _state["studio_seed_grants"] = grants_map
    if svc.commit_authority_registry is not None:
        grants_map[clean_tenant] = svc.commit_authority_registry.issue(
            f"studio_seed:{clean_tenant}",
            {WorkspaceTier.WORKING, WorkspaceTier.BRAIN, WorkspaceTier.PERSISTENT},
            system_scope=True,
        )
    return created


def resolve_studio_seed_grant(ws: HCIRWorkspaceState) -> Any:
    """Return kernel-issued system seed grant for Studio Layer-1 hydration if provisioned."""
    workspaces = _state.get("studio_workspaces")
    grants_map = _state.get("studio_seed_grants")
    if isinstance(workspaces, dict) and isinstance(grants_map, dict):
        for tid, candidate_ws in workspaces.items():
            if candidate_ws is ws:
                return grants_map.get(tid)
    if ws is _state.get("studio_workspace"):
        return _state.get("studio_seed_grant")
    brain = get_brain()
    tw = getattr(brain, "tiered_workspace", None) if brain is not None else None
    return getattr(tw, "system_grant", None) if tw is not None else None


def commit_studio_request_operations(
    ws: HCIRWorkspaceState,
    operations: Any,
    *,
    tenant_id: str,
    request: Any,
    author: str,
    capability_name: str,
) -> Any:
    """Commit Studio ingress operations using a signed single-use transaction envelope."""
    from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations
    from hbllm.serving.auth import resolve_authenticated_principal

    principal_id = resolve_authenticated_principal(request, tenant_id)
    return commit_authenticated_operations(
        ws,
        operations,
        tenant_id=tenant_id,
        principal_id=principal_id,
        author=author,
        capability_name=capability_name,
    )

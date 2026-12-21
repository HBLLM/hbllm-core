"""
Shared helpers for Studio sub-routers.

Eliminates the repeated ``_state.get("brain"); _get_node_map(brain)``
boilerplate from every endpoint.
"""

from __future__ import annotations

import os
from collections.abc import Callable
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
    """Extract authenticated user/principal ID from request state (fail closed with 401)."""
    state = getattr(request, "state", None)
    if state is not None:
        user_id = getattr(state, "user_id", None)
        if user_id and isinstance(user_id, str) and user_id.strip():
            return user_id.strip()
        principal = getattr(state, "principal", None)
        pid = getattr(principal, "principal_id", None) if principal is not None else None
        if pid and isinstance(pid, str) and pid.strip():
            return pid.strip()
        principal_id = getattr(state, "principal_id", None)
        if principal_id and isinstance(principal_id, str) and principal_id.strip():
            return principal_id.strip()
    tenant_id = get_tenant_id(request)
    from hbllm.serving.auth import resolve_authenticated_principal

    return resolve_authenticated_principal(request, tenant_id)


def ensure_studio_hubs_attached(event_bus: Any | None = None, *, force: bool = False) -> bool:
    """Attach all 4 Studio WS hubs (canvas, audio, sensory, motion) to the active KernelEventBus.

    Guards against silently clobbering an already-attached bus from a different tenant
    unless ``force=True`` is explicitly passed (CU-R02).
    """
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

    attached_any = False
    for hub in (get_canvas_hub(), get_soundscape_hub(), get_sensory_hub(), get_motion_hub()):
        current_bus = getattr(hub, "_kernel_event_bus", None)
        if not force and current_bus is not None and current_bus is not bus:
            continue
        hub.attach_kernel_event_bus(bus)
        attached_any = True
    return attached_any


def resolve_studio_workspace(tenant_id: str | None = None) -> HCIRWorkspaceState:
    """Return the single authoritative tenant workspace shared with Chat/Registry (CU-R02).

    Never creates a parallel Studio-only CognitiveSystem silo. Resolves in order:
    1. Mounted `brain.hcir_services.workspace` when `brain.tenant_id == tenant_id`.
    2. Explicit test/override `_state["cognitive_system"]` when its tenant matches.
    3. Canonical `CognitiveSystemRegistry.get_or_create(tenant_id)` workspace.
    """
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

    override_sys = _state.get("cognitive_system")
    if override_sys is not None:
        sys_ws = getattr(override_sys, "workspace", None)
        sys_tenant = getattr(override_sys, "tenant_id", None) or getattr(sys_ws, "tenant_id", None)
        if sys_tenant == clean_tenant and isinstance(sys_ws, HCIRWorkspaceState):
            sys_svc = getattr(override_sys, "services", None)
            bus = getattr(sys_svc, "event_bus", None) if sys_svc is not None else None
            if bus is not None:
                ensure_studio_hubs_attached(bus)
            return sys_ws

    from hbllm.serving.cognitive_registry import get_cognitive_registry

    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    _state.setdefault("cognitive_registry", registry)
    system = registry.get_or_create(clean_tenant)
    sys_svc = getattr(system, "services", None)
    bus = getattr(sys_svc, "event_bus", None) if sys_svc is not None else None
    if bus is not None:
        ensure_studio_hubs_attached(bus)
    ws = getattr(system, "workspace", None)
    if not isinstance(ws, HCIRWorkspaceState):
        raise HTTPException(status_code=503, detail="Canonical tenant workspace unavailable")
    return ws


def resolve_studio_seed_grant(ws: HCIRWorkspaceState) -> Any:
    """Return canonical tiered_workspace.system_grant only if explicitly provisioned (CU-R02)."""
    if ws is _state.get("studio_workspace"):
        return _state.get("studio_seed_grant")
    brain = get_brain()
    tw = getattr(brain, "tiered_workspace", None) if brain is not None else None
    if tw is not None and getattr(brain, "workspace", None) is ws:
        return getattr(tw, "system_grant", None)
    registry = _state.get("cognitive_registry")
    if registry is not None:
        systems = getattr(registry, "_systems", {})
        for rt in list(systems.values()):
            ready = getattr(rt, "ready", None)
            if ready is not None and ready.done() and ready.exception() is None:
                sys_obj = ready.result()
                if getattr(sys_obj, "workspace", None) is ws:
                    sys_tw = getattr(sys_obj, "tiered_workspace", None)
                    return getattr(sys_tw, "system_grant", None) if sys_tw is not None else None
    return None


async def run_studio_on_tenant(
    tenant_id: str,
    operation: Callable[[Any], Any],
) -> Any:
    """Serialize Studio read/write work on the canonical tenant owner thread (CU-R02)."""
    clean_tenant = tenant_id.strip() if isinstance(tenant_id, str) else ""
    if not clean_tenant:
        raise HTTPException(status_code=401, detail="Authenticated tenant_id required")

    override_sys = _state.get("cognitive_system")
    if override_sys is not None:
        sys_ws = getattr(override_sys, "workspace", None)
        sys_tenant = getattr(override_sys, "tenant_id", None) or getattr(sys_ws, "tenant_id", None)
        if sys_tenant == clean_tenant:
            return operation(override_sys)

    from hbllm.serving.cognitive_registry import get_cognitive_registry

    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    _state.setdefault("cognitive_registry", registry)
    return await registry.run_on_tenant(clean_tenant, operation)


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


async def commit_studio_request_operations_async(
    operations: Any,
    *,
    tenant_id: str,
    request: Any,
    author: str,
    capability_name: str,
) -> Any:
    """Execute a signed Studio commit strictly on the tenant's owner thread (CU-R02)."""
    from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations
    from hbllm.serving.auth import resolve_authenticated_principal

    principal_id = resolve_authenticated_principal(request, tenant_id)

    def _commit(system: Any) -> Any:
        ws = getattr(system, "workspace", None)
        if not isinstance(ws, HCIRWorkspaceState):
            raise HTTPException(status_code=503, detail="Canonical tenant workspace unavailable")
        return commit_authenticated_operations(
            ws,
            operations,
            tenant_id=tenant_id,
            principal_id=principal_id,
            author=author,
            capability_name=capability_name,
        )

    return await run_studio_on_tenant(tenant_id, _commit)

"""Benchmarking, cognitive telemetry, device/presence management, and Synapse WebSocket routes."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from hbllm.serving.auth import require_authenticated_tenant
from hbllm.serving.schemas import WebRTCOfferRequest
from hbllm.serving.state import _state

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/v1/benchmarks/run")
async def run_benchmarks(api_req: Request, request: dict | None = None) -> Any:
    """Run specified benchmark suites (latency, memory, specialization, multi_tenant, all) and return reports."""
    from fastapi import HTTPException

    from hbllm.benchmarks.runner import SUITES, run_all, run_suite

    suite_name = "all"
    if request:
        suite_name = request.get("suite", "all")

    try:
        if suite_name == "all":
            reports = await run_all()
            return {"benchmarks": [r.to_dict() for r in reports]}
        elif suite_name in SUITES:
            report = await run_suite(suite_name)
            return {"benchmarks": [report.to_dict()]}
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown benchmark suite: {suite_name}. Available: {list(SUITES.keys())} or 'all'",
            )
    except Exception as e:
        logger.error("Failed to run benchmark suite %s: %s", suite_name, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v1/cognitive/telemetry")
async def get_cognitive_telemetry(api_req: Request) -> dict[str, Any]:
    """Get active HCIR cognitive telemetry: Goal nodes, skills, and workspace metrics."""
    tenant_id = require_authenticated_tenant(api_req)
    try:
        from hbllm.hcir.graph import HCIRNodeType
        from hbllm.runtime.bootstrap import count_consolidated_skills
        from hbllm.serving.cognitive_registry import get_cognitive_registry

        def collect(cog_sys: Any) -> dict[str, Any]:
            goals_data: list[dict[str, Any]] = []
            traces_data: list[dict[str, Any]] = []
            if cog_sys is not None and hasattr(cog_sys, "tiered_workspace"):
                tw = cog_sys.tiered_workspace
                for ws in (tw.working_state, tw.brain, tw.persistent):
                    for node in ws.graph.nodes_by_type(HCIRNodeType.GOAL):
                        goals_data.append(
                            {
                                "goal_id": node.id,
                                "name": getattr(node, "goal_name", "") or node.id,
                                "description": getattr(node, "description", ""),
                                "goal_type": "hcir",
                                "priority": getattr(node, "priority", 0.5),
                                "status": getattr(node, "status", "active"),
                                "progress": getattr(node, "progress", 0.0),
                            }
                        )

            budget_data = {
                "max_tokens": 8192,
                "max_time_ms": 15000.0,
                "max_branches": 20,
                "tokens_spent": 0,
                "branches_spent": 0,
                "elapsed_time_ms": 0.0,
                "is_exhausted": False,
            }
            skills_count = count_consolidated_skills(cog_sys) if cog_sys is not None else 0

            return {
                "goals": goals_data,
                "decision_traces": traces_data,
                "active_budget": budget_data,
                "consolidated_skills": skills_count,
                "snn_activations": [],
                "average_error": 0.0,
            }

        cog_sys = _state.get("cognitive_system")
        if cog_sys is not None:
            return collect(cog_sys)
        registry = _state.get("cognitive_registry") or get_cognitive_registry()
        return await registry.run_on_tenant(tenant_id, collect)
    except Exception as e:
        logger.error("Failed to fetch cognitive telemetry: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


# ── Device & Driver Management Endpoints ──────────────────────────────


@router.get("/v1/devices")
async def list_devices(request: Request) -> dict[str, Any]:
    """List all registered and active devices connected to the Brain's DriverManager and DeviceBridge."""
    brain = _state.get("brain")
    dm = getattr(brain, "driver_manager", None) if brain else None
    bridge = _state.get("device_bridge") or (
        getattr(brain, "device_bridge", None) if brain else None
    )
    tenant_id = require_authenticated_tenant(request)

    client_devices = []
    if bridge is not None:
        for c in bridge.get_active_devices(tenant_id):
            client_devices.append(
                {
                    "device_id": c.device_id,
                    "device_type": c.device_type,
                    "capabilities": c.capabilities,
                    "is_active": c.is_active,
                    "age_seconds": round(c.age_seconds, 1),
                    "current_session_id": c.current_session_id,
                }
            )

    if dm is None:
        return {
            "devices": [],
            "client_devices": client_devices,
            "active_count": 0,
            "total_count": 0,
            "client_count": len(client_devices),
            "streaming_active": False,
        }

    active_drivers = dm.get_active_drivers()
    all_names = dm.list_drivers()
    devices = []
    for name in all_names:
        driver = dm.get_driver(name) if name in dm._drivers else None
        is_active = name in active_drivers
        desc = driver.descriptor.to_dict() if driver and driver.descriptor else {"device_id": name}
        devices.append(
            {
                "name": name,
                "is_active": is_active,
                "is_connected": driver.is_connected if driver else False,
                "descriptor": desc,
            }
        )
    return {
        "devices": devices,
        "client_devices": client_devices,
        "active_count": len(active_drivers),
        "total_count": len(all_names),
        "client_count": len(client_devices),
        "streaming_active": getattr(dm, "is_streaming", False),
    }


@router.get("/v1/devices/{device_id}")
async def get_device(device_id: str, request: Request) -> dict[str, Any]:
    """Retrieve details and descriptor for a specific connected device."""
    brain = _state.get("brain")
    dm = getattr(brain, "driver_manager", None) if brain else None
    if dm is None:
        raise HTTPException(status_code=503, detail="DriverManager not initialized")

    try:
        driver = dm.get_driver(device_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Device '{device_id}' not found")

    desc = driver.descriptor.to_dict() if driver.descriptor else {"device_id": device_id}
    return {
        "device_id": device_id,
        "is_connected": driver.is_connected,
        "is_active": dm.is_driver_active(device_id),
        "descriptor": desc,
        "capabilities": [str(c) for c in driver.capabilities],
    }


@router.post("/v1/devices/{device_id}/action")
async def dispatch_device_action(
    device_id: str,
    payload: dict[str, Any],
    request: Request,
) -> dict[str, Any]:
    """Dispatch an action to a connected device via DriverManager."""
    from hbllm.drivers.base import DriverAction
    from hbllm.serving.auth import extract_principal_context, require_authenticated_tenant

    tenant_id = require_authenticated_tenant(request)
    principal = extract_principal_context(request)
    brain = _state.get("brain")
    dm = getattr(brain, "driver_manager", None) if brain else None
    if dm is None:
        raise HTTPException(status_code=503, detail="DriverManager not initialized")

    action_id = payload.get("action_id")
    if action_id is None:
        raise HTTPException(status_code=400, detail="Missing required 'action_id'")

    # Enforce device ownership ACL before dispatching any action (MM-022 / CU-R07)
    scope = dm.get_device_scope(device_id) if hasattr(dm, "get_device_scope") else None
    if scope is None:
        raise HTTPException(
            status_code=403,
            detail=f"Device '{device_id}' has no registered tenant/principal scope",
        )
    owner_tenant, owner_principal = scope
    if owner_tenant != tenant_id or (owner_principal and owner_principal != principal.principal_id):
        raise HTTPException(
            status_code=403,
            detail=f"Principal not authorized for device '{device_id}'",
        )

    client_op_id = str(
        payload.get("client_operation_id") or request.headers.get("Idempotency-Key") or ""
    ).strip()
    action = DriverAction(
        action_id=action_id,
        semantic_intent=payload.get("semantic_intent", ""),
        parameters=payload.get("parameters", {}),
        confidence=float(payload.get("confidence", 1.0)),
    )
    try:
        feedback = await dm.dispatch_action_async(
            device_id,
            action,
            tenant_id=tenant_id,
            principal_id=principal.principal_id,
            client_operation_id=client_op_id,
        )
        return {
            "device_id": device_id,
            "action_id": action_id,
            "success": feedback.success,
            "reward": feedback.reward,
            "terminated": feedback.terminated,
            "truncated": feedback.truncated,
            "causal_delta": feedback.causal_delta,
            "info": feedback.info,
        }
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Device '{device_id}' not found")
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error("Error executing device action on '%s': %s", device_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/v1/devices/{device_id}")
async def detach_device(device_id: str, request: Request) -> dict[str, Any]:
    """Detach / disconnect an active device."""
    brain = _state.get("brain")
    dm = getattr(brain, "driver_manager", None) if brain else None
    if dm is None:
        raise HTTPException(status_code=503, detail="DriverManager not initialized")

    success = await dm.detach_driver(device_id)
    return {"device_id": device_id, "detached": success}


@router.post("/v1/devices/presence/register")
async def register_client_device(
    payload: dict[str, Any],
    request: Request,
) -> dict[str, Any]:
    """Register a client device (mobile, desktop, browser) for presence tracking and session handoff."""
    from hbllm.serving.device_bridge import DeviceInfo

    brain = _state.get("brain")
    bridge = _state.get("device_bridge") or (
        getattr(brain, "device_bridge", None) if brain else None
    )
    if bridge is None:
        raise HTTPException(status_code=503, detail="DeviceBridge not initialized")

    device_id = payload.get("device_id")
    if not device_id:
        raise HTTPException(status_code=400, detail="Missing required 'device_id'")

    tenant_id = require_authenticated_tenant(request)
    device = DeviceInfo(
        device_id=str(device_id),
        tenant_id=str(tenant_id),
        device_type=payload.get("device_type", "unknown"),
        capabilities=payload.get("capabilities", []),
        current_session_id=payload.get("current_session_id"),
        push_token=payload.get("push_token"),
        metadata=payload.get("metadata", {}),
    )
    bridge.register_device(device)
    return {"status": "registered", "device_id": device.device_id, "tenant_id": device.tenant_id}


@router.post("/v1/devices/presence/{device_id}/heartbeat")
async def client_device_heartbeat(
    device_id: str,
    request: Request,
) -> dict[str, Any]:
    """Keepalive heartbeat for a registered client device."""
    brain = _state.get("brain")
    bridge = _state.get("device_bridge") or (
        getattr(brain, "device_bridge", None) if brain else None
    )
    if bridge is None:
        raise HTTPException(status_code=503, detail="DeviceBridge not initialized")

    tenant_id = require_authenticated_tenant(request)
    ok = bridge.heartbeat(device_id, tenant_id=str(tenant_id))
    if ok is False:
        raise HTTPException(status_code=404, detail="Device not found")
    return {"status": "ok", "device_id": device_id}


@router.post("/v1/devices/presence/handoff")
async def handoff_client_session(
    payload: dict[str, Any],
    request: Request,
) -> dict[str, Any]:
    """Transfer an active session from one device to another for cross-device continuity."""
    brain = _state.get("brain")
    bridge = _state.get("device_bridge") or (
        getattr(brain, "device_bridge", None) if brain else None
    )
    if bridge is None:
        raise HTTPException(status_code=503, detail="DeviceBridge not initialized")

    session_id = payload.get("session_id")
    from_device = payload.get("from_device")
    to_device = payload.get("to_device")
    if not session_id or not from_device or not to_device:
        raise HTTPException(
            status_code=400, detail="Missing required 'session_id', 'from_device', or 'to_device'"
        )

    tenant_id = require_authenticated_tenant(request)
    success = await bridge.handoff_session(
        session_id=str(session_id),
        from_device=str(from_device),
        to_device=str(to_device),
        tenant_id=str(tenant_id),
    )
    if not success:
        raise HTTPException(
            status_code=400,
            detail="Session handoff failed (device not found or cross-tenant transfer denied)",
        )

    return {
        "status": "handed_off",
        "session_id": session_id,
        "from_device": from_device,
        "to_device": to_device,
    }


@router.get("/v1/devices/presence/active")
async def get_active_client_devices(
    request: Request,
) -> dict[str, Any]:
    """Retrieve all active client devices for the authenticated tenant."""
    brain = _state.get("brain")
    bridge = _state.get("device_bridge") or (
        getattr(brain, "device_bridge", None) if brain else None
    )
    if bridge is None:
        return {"devices": [], "count": 0}

    tenant_id = require_authenticated_tenant(request)
    active = bridge.get_active_devices(tenant_id)
    return {
        "devices": [
            {
                "device_id": d.device_id,
                "device_type": d.device_type,
                "capabilities": d.capabilities,
                "age_seconds": round(d.age_seconds, 1),
                "is_active": d.is_active,
                "current_session_id": d.current_session_id,
            }
            for d in active
        ],
        "count": len(active),
    }


@router.get("/v1/devices/presence/best")
async def get_best_client_device(
    request: Request,
    capabilities: str | None = None,
) -> dict[str, Any]:
    """Select the best active device for the authenticated tenant given required capabilities."""
    brain = _state.get("brain")
    bridge = _state.get("device_bridge") or (
        getattr(brain, "device_bridge", None) if brain else None
    )
    if bridge is None:
        raise HTTPException(status_code=503, detail="DeviceBridge not initialized")

    tenant_id = require_authenticated_tenant(request)
    req_caps = [c.strip() for c in capabilities.split(",") if c.strip()] if capabilities else None
    best = bridge.get_best_device(tenant_id, required_capabilities=req_caps)
    if not best:
        raise HTTPException(status_code=404, detail="No matching active device found for tenant")

    return {
        "device_id": best.device_id,
        "device_type": best.device_type,
        "capabilities": best.capabilities,
        "current_session_id": best.current_session_id,
    }


@router.websocket("/v1/synapse/ws")
async def synapse_websocket(websocket: WebSocket) -> Any:
    """
    WebSocket endpoint for Synapse Edge Devices.

    Authentication: Pass a JWT token as a query parameter:
        ws://host/v1/synapse/ws?token=<jwt>

    The token must contain `tenant_id`, `user_id`, and `device_id` claims.
    Identity is extracted from the verified JWT — not from untrusted params.
    """
    import os

    import jwt as pyjwt

    # ── 1. Extract and verify JWT ──
    token = websocket.query_params.get("token", "")
    if not token:
        await websocket.close(code=1008, reason="Missing authentication token")
        return

    secret_key = os.environ.get("HBLLM_JWT_SECRET", "")
    if not secret_key:
        # In dev mode, accept the token from _state if the auth middleware generated one
        auth_mw = next(
            (
                m
                for m in getattr(websocket.app, "user_middleware", [])
                if hasattr(m, "kwargs") and "secret_key" in m.kwargs
            ),
            None,
        )
        if auth_mw:
            secret_key = auth_mw.kwargs.get("secret_key", "")

    if not secret_key:
        logger.warning("Synapse WS: No JWT secret configured — rejecting connection")
        await websocket.close(code=1011, reason="Server auth not configured")
        return

    try:
        payload = pyjwt.decode(token, secret_key, algorithms=["HS256"])
    except pyjwt.ExpiredSignatureError:
        await websocket.close(code=1008, reason="Token expired")
        return
    except pyjwt.InvalidTokenError:
        await websocket.close(code=1008, reason="Invalid token")
        return

    tenant_id = payload.get("tenant_id")
    if not tenant_id:
        await websocket.close(code=1008, reason="Token missing tenant_id")
        return

    user_id = payload.get("user_id", "default")
    device_id = payload.get("device_id", "default")

    # ── 2. Connect to SynapseGateway ──
    gateway = _state.get("synapse_gateway")
    if not gateway:
        await websocket.close(code=1011, reason="Synapse Gateway not initialized")
        return

    await gateway.connect(websocket, tenant_id, user_id, device_id)

    from hbllm.security.tenant_guard import TenantContext

    try:
        async with TenantContext(tenant_id, user_id=user_id, device_id=device_id):
            while True:
                data = await websocket.receive_text()
                await gateway.handle_inbound_message(tenant_id, user_id, device_id, data)
    except WebSocketDisconnect:
        gateway.disconnect(tenant_id, user_id, device_id)
    except Exception as e:
        logger.error("Synapse WebSocket error: %s", e)
        gateway.disconnect(tenant_id, user_id, device_id)


@router.post("/v1/synapse/webrtc/offer")
async def webrtc_offer(api_req: Request, request: WebRTCOfferRequest) -> Any:
    """Negotiate a WebRTC P2P connection for high-bandwidth perception streams."""
    tenant_id = require_authenticated_tenant(api_req)
    user_id = getattr(api_req.state, "user_id", None) or tenant_id
    device_id = getattr(api_req.state, "device_id", None) or "unknown"

    webrtc_gateway = _state.get("webrtc_gateway")
    if not webrtc_gateway:
        raise HTTPException(
            status_code=501, detail="WebRTC perception plane is disabled on this Core"
        )

    try:
        answer = await webrtc_gateway.handle_offer(
            tenant_id, user_id, device_id, request.sdp, request.type
        )
        return answer
    except Exception as e:
        logger.error("WebRTC negotiation failed for %s: %s", device_id, e)
        raise HTTPException(status_code=500, detail="WebRTC negotiation failed")

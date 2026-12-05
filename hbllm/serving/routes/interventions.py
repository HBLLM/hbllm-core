"""Human-in-the-Loop (HITL) Interventions & Delegation Routes (ADR 010).

Endpoints:
  GET  /v1/interventions               — List interventions for authenticated tenant
  GET  /v1/interventions/delegations   — List active scoped DelegationGrants
  GET  /v1/interventions/stream        — SSE stream of intervention lifecycle events
  GET  /v1/interventions/{id}          — Fetch a single intervention ticket
  POST /v1/interventions/{id}/resolve  — Approve, deny, modify, or clarify an intervention
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from hbllm.hcir.kernel.command_dispatcher import CommandDispatcher
from hbllm.hcir.kernel.interventions import (
    InterventionService,
    InterventionStatus,
    ResolutionDecision,
    parse_required_trust_tier,
)
from hbllm.hcir.types import TrustTier
from hbllm.serving.auth import extract_principal_context
from hbllm.serving.deps import get_tenant_id
from hbllm.serving.routes.memory import _run_on_tenant_system

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["interventions"])


class InterventionResolveRequest(BaseModel):
    """Payload to resolve a pending HITL intervention."""

    decision: ResolutionDecision = Field(..., description="approve | deny | modify | clarify")
    comment: str = Field(default="", description="Optional human rationale")
    modified_params: dict[str, Any] | None = Field(
        default=None, description="Updated capability parameters when decision='modify'"
    )
    clarification: dict[str, Any] | None = Field(
        default=None, description="Clarification payload when decision='clarify'"
    )
    grant_ttl_seconds: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional TTL (seconds) to mint a scoped DelegationGrant on approval",
    )


def _get_intervention_service(system: Any) -> InterventionService:
    svc = getattr(system.services, "intervention_service", None)
    if isinstance(svc, InterventionService):
        return svc
    svc = InterventionService(
        workspace=system.workspace,
        event_bus=system.services.event_bus,
        tiered_workspace=getattr(system, "tiered_workspace", None),
    )
    system.services.intervention_service = svc
    return svc


@router.get("/interventions")
async def list_interventions(
    request: Request,
    status: str = Query(default="pending"),
    limit: int = Query(default=50, ge=1, le=200),
) -> Any:
    """List HITL interventions scoped to the authenticated tenant & principal."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)

    parsed_status: InterventionStatus | None = None
    if status.strip().lower() != "all":
        try:
            parsed_status = InterventionStatus(status.strip().lower())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid status '{status}'") from exc

    def _op(system: Any) -> dict[str, Any]:
        svc = _get_intervention_service(system)
        items = svc.list_interventions(
            tenant_id=tenant_id,
            status=parsed_status,
            principal=principal,
            limit=limit,
        )
        pending_count = (
            len(items)
            if parsed_status == InterventionStatus.PENDING
            else len(
                svc.list_interventions(
                    tenant_id=tenant_id,
                    status=InterventionStatus.PENDING,
                    principal=principal,
                    limit=200,
                )
            )
        )
        return {
            "interventions": [item.to_dict() for item in items],
            "pending_count": pending_count,
        }

    return await _run_on_tenant_system(tenant_id, _op)


@router.get("/interventions/delegations")
async def list_active_delegations(request: Request) -> Any:
    """List active, non-expired ADR 009 ``DelegationGrant``s visible to the caller."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)

    def _op(system: Any) -> dict[str, Any]:
        svc = _get_intervention_service(system)
        grants = svc.list_active_delegations(tenant_id=tenant_id, principal=principal)
        return {
            "delegations": [
                {
                    "grant_id": g.grant_id,
                    "granted_by": g.granted_by,
                    "granter_trust_tier": int(g.granter_trust_tier),
                    "grantee_id": g.grantee_id,
                    "allowed_capabilities": list(g.allowed_capabilities),
                    "resource_scope": g.resource_scope,
                    "expires_at": g.expires_at,
                    "granted_trust_tier": int(g.granted_trust_tier),
                }
                for g in grants
            ]
        }

    return await _run_on_tenant_system(tenant_id, _op)


@router.delete("/interventions/delegations/{grant_id}")
async def revoke_delegation(request: Request, grant_id: str, reason: str = "") -> Any:
    """Revoke an active ``DelegationGrant`` (ADMIN/owner only)."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)

    def _op(system: Any) -> tuple[bool, int, str]:
        svc = _get_intervention_service(system)
        return svc.revoke_delegation(
            grant_id,
            revoker=principal,
            tenant_id=tenant_id,
            reason=reason,
        )

    ok, code, msg = await _run_on_tenant_system(tenant_id, _op)
    if not ok:
        raise HTTPException(status_code=code, detail=msg)
    return {"status": "revoked", "grant_id": grant_id, "detail": msg}


@router.get("/interventions/stream")
async def stream_interventions(request: Request) -> StreamingResponse:
    """SSE stream pushing real-time HITL intervention events for the tenant."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)
    eff_tier = principal.effective_trust_tier()
    if eff_tier <= TrustTier.UNTRUSTED:
        raise HTTPException(
            status_code=403, detail="Insufficient trust tier for intervention stream"
        )

    event_bus = await _run_on_tenant_system(tenant_id, lambda sys: sys.services.event_bus)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=128)

    def _on_event(evt: Any) -> None:
        data = getattr(evt, "data", None) or {}
        if str(data.get("tenant_id") or "default") != tenant_id:
            return
        if eff_tier < TrustTier.ADMIN:
            req_id = str(data.get("requester_principal_id") or "")
            req_tier = parse_required_trust_tier(data.get("required_trust_tier"))
            if req_id != principal.principal_id and eff_tier < req_tier:
                return
        payload = {"event_type": getattr(evt, "event_type", ""), **data}
        loop.call_soon_threadsafe(_enqueue_nonblocking, queue, payload)

    def _enqueue_nonblocking(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                return
        q.put_nowait(item)

    event_bus.subscribe("hitl.intervention.*", _on_event)

    async def _event_gen() -> Any:
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=30.0)
                    yield f"event: intervention\ndata: {json.dumps(item)}\n\n"
                except TimeoutError:
                    yield ": keepalive\n\n"
                except asyncio.CancelledError:
                    break
        finally:
            event_bus.unsubscribe("hitl.intervention.*", _on_event)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/interventions/{intervention_id}")
async def get_intervention(request: Request, intervention_id: str) -> Any:
    """Fetch a single HITL intervention scoped to the authenticated tenant & principal."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)

    def _op(system: Any) -> tuple[str, dict[str, Any] | None]:
        svc = _get_intervention_service(system)
        rec = svc.get_intervention(intervention_id, tenant_id=tenant_id)
        if rec is None:
            return "not_found", None
        if not svc.can_view_record(rec, principal):
            return "forbidden", None
        return "ok", rec.to_dict()

    status_tag, result = await _run_on_tenant_system(tenant_id, _op)
    if status_tag == "forbidden":
        raise HTTPException(status_code=403, detail="Insufficient clearance for this intervention")
    if status_tag == "not_found" or result is None:
        raise HTTPException(status_code=404, detail=f"Intervention '{intervention_id}' not found")
    return result


@router.post("/interventions/{intervention_id}/resolve")
async def resolve_intervention(
    request: Request,
    intervention_id: str,
    body: InterventionResolveRequest,
) -> Any:
    """Resolve a pending HITL intervention and resume checkpointed commands if approved."""
    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)

    def _op(system: Any) -> Any:
        svc = _get_intervention_service(system)
        dispatcher = getattr(system.services, "command_dispatcher", None)
        if dispatcher is None:
            dispatcher = CommandDispatcher(
                system.services.capability_resolver,
                workspace=system.workspace,
                intervention_service=svc,
            )
            system.services.command_dispatcher = dispatcher
        elif getattr(dispatcher, "_intervention_service", None) is None:
            dispatcher._intervention_service = svc

        rec = svc.get_intervention(intervention_id, tenant_id=tenant_id)
        if rec is not None and rec.checkpoint_payload.get("verb"):
            return asyncio.run(
                dispatcher.resume_intervention(
                    intervention_id,
                    tenant_id=tenant_id,
                    resolver=principal,
                    decision=body.decision,
                    modified_params=body.modified_params,
                    clarification=body.clarification,
                    comment=body.comment,
                    grant_ttl_seconds=body.grant_ttl_seconds,
                )
            )
        return svc.resolve_intervention(
            intervention_id,
            decision=body.decision,
            resolver=principal,
            tenant_id=tenant_id,
            modified_params=body.modified_params,
            clarification=body.clarification,
            comment=body.comment,
            grant_ttl_seconds=body.grant_ttl_seconds,
        )

    res = await _run_on_tenant_system(tenant_id, _op)
    if not res.accepted:
        raise HTTPException(status_code=res.status_code, detail=res.reason)

    receipt_dict: dict[str, Any] | None = None
    if res.execution_receipt is not None:
        receipt_dict = {
            "command_id": res.execution_receipt.command_id,
            "capability": res.execution_receipt.capability,
            "target": res.execution_receipt.target,
            "success": res.execution_receipt.success,
            "result": res.execution_receipt.result,
            "error": res.execution_receipt.error,
            "evidence_node_id": res.execution_receipt.evidence_node_id,
        }

    return {
        "status": "resolved",
        "intervention": res.record.to_dict() if res.record is not None else None,
        "evidence_node_id": res.evidence_node_id,
        "delegation_grant_id": (
            res.delegation_grant.grant_id if res.delegation_grant is not None else None
        ),
        "execution_receipt": receipt_dict,
    }


__all__ = ["InterventionResolveRequest", "router"]

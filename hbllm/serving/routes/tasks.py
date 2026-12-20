"""Domain-neutral, strictly proposal-only task endpoint (HBWEB-001 / HBWEB-002 / HBWEB-003).

Exposes ``POST /v1/tasks/propose`` for external control planes (e.g. Agentic Web SaaS)
to request structured, Pure-HCIR cognitive proposals without exposing arbitrary tool
execution, untrusted durable mutations, or external LLM egress.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import uuid
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from hbllm.serving.auth import require_authenticated_tenant

router = APIRouter()

_RUN_CACHE_LOCK = threading.Lock()
_RUN_CACHE: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
_MAX_RUN_CACHE = 4096


def _clear_task_run_cache() -> None:
    """Clear idempotency cache (intended for isolated unit tests)."""
    with _RUN_CACHE_LOCK:
        _RUN_CACHE.clear()


def _safe_confidence(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None
    return val


class FactEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_id: str = Field(..., min_length=1, max_length=128)
    entity_id: str = Field(..., min_length=1, max_length=128)
    field: str = Field(..., min_length=1, max_length=128)
    value: Any = None
    unit: str = Field(default="", max_length=64)
    source_ref: str = Field(default="", max_length=256)
    revision: str = Field(default="", max_length=128)
    observed_at: str = Field(default="", max_length=64)
    expires_at: str = Field(default="", max_length=64)
    visibility: Literal["buyer_visible", "owner_only", "internal"] = "buyer_visible"


class TaskSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mapping_version: str = Field(default="", max_length=128)
    policy_version: str = Field(default="", max_length=128)
    workflow_version: str = Field(default="", max_length=128)
    workflow_state: str = Field(default="", max_length=128)
    facts: list[FactEnvelope] = Field(default_factory=list, max_length=64)


class AllowedCapabilityRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=128)
    version: str = Field(default="1", max_length=32)
    schema_ref: str = Field(default="", max_length=128)


class TaskBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wall_ms: int = Field(default=1500, ge=50, le=5000)
    max_steps: int = Field(default=150, ge=1, le=500)
    max_output_bytes: int = Field(default=8192, ge=256, le=32768)


class TaskProposalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["1.0"] = "1.0"
    run_id: str = Field(..., min_length=1, max_length=128)
    tenant_id: str | None = Field(default=None, max_length=128)
    agent_id: str = Field(..., min_length=1, max_length=128)
    conversation_id: str = Field(..., min_length=1, max_length=128)
    site_scope: str = Field(..., min_length=1, max_length=128)
    actor_ref: str = Field(default="", max_length=128)
    mode: Literal["proposal_only"] = "proposal_only"
    provider: Literal["hcir", "pure-hcir"] = "pure-hcir"
    goal: str = Field(..., min_length=1, max_length=256)
    message: str = Field(..., min_length=1, max_length=8192)
    snapshot: TaskSnapshot = Field(default_factory=TaskSnapshot)
    allowed_capabilities: list[AllowedCapabilityRef] = Field(default_factory=list, max_length=32)
    budget: TaskBudget = Field(default_factory=TaskBudget)


class ProposedAction(BaseModel):
    capability_id: str
    capability_version: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class TaskUsage(BaseModel):
    wall_ms: int
    steps: int
    external_model_tokens: Literal[0] = 0


class TaskProposalResponse(BaseModel):
    contract_version: Literal["1.0"] = "1.0"
    run_id: str
    status: Literal[
        "proposed",
        "clarify",
        "unsupported",
        "needs_review",
        "budget_exceeded",
        "stale_evidence",
        "error",
    ]
    provider_used: Literal["pure-hcir"] = "pure-hcir"
    confidence: float | None = None
    proposal: ProposedAction | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    requires_review: bool = False
    side_effects_executed: Literal[False] = False
    observed_versions: dict[str, str] = Field(default_factory=dict)
    trace_id: str
    usage: TaskUsage


@router.post("/v1/tasks/propose", response_model=TaskProposalResponse)
async def propose_task(api_req: Request, req: TaskProposalRequest) -> TaskProposalResponse:
    """Return a strictly proposal-only Pure-HCIR structured response (zero side effects)."""
    t0 = time.monotonic()
    auth_tenant = require_authenticated_tenant(api_req)

    # HBWEB-004: Reject body tenant mismatch rather than silently overriding forged identity.
    if req.tenant_id is not None and req.tenant_id.strip() and req.tenant_id.strip() != auth_tenant:
        raise HTTPException(
            status_code=403,
            detail="tenant_scope_mismatch",
        )

    payload_digest = hashlib.sha256(
        json.dumps(req.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    cache_key = (auth_tenant, req.site_scope, req.run_id)
    with _RUN_CACHE_LOCK:
        cached = _RUN_CACHE.get(cache_key)
        if cached is not None:
            prev_digest, prev_resp = cached
            if prev_digest != payload_digest:
                raise HTTPException(status_code=409, detail="run_id_payload_conflict")
            return TaskProposalResponse.model_validate(prev_resp)

    # Filter to buyer-visible / authorized facts only; never echo owner_only facts back.
    visible_fact_ids = [f.fact_id for f in req.snapshot.facts if f.visibility == "buyer_visible"]
    observed_versions = {
        "mapping_version": req.snapshot.mapping_version,
        "policy_version": req.snapshot.policy_version,
        "workflow_version": req.snapshot.workflow_version,
    }
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"

    # Pure proposal-only interpretation: never invoke CapabilityResolver or execute writes.
    status: Literal[
        "proposed",
        "clarify",
        "unsupported",
        "needs_review",
        "budget_exceeded",
        "stale_evidence",
        "error",
    ] = "clarify"
    proposal: ProposedAction | None = None
    reason_codes: list[str] = ["proposal_only_boundary"]
    confidence: float | None = None
    requires_review = True

    if not req.allowed_capabilities:
        status = "unsupported"
        reason_codes.append("no_allowed_capabilities")
    else:
        # Attempt read-only Pure-HCIR confidence/context evaluation without mutating state.
        from hbllm.serving.cognitive_registry import get_cognitive_registry
        from hbllm.serving.state import _state

        registry = _state.get("cognitive_registry") or get_cognitive_registry()
        try:
            res = await registry.process_dialogue(
                auth_tenant,
                req.message,
                session_id=f"{req.site_scope}:{req.conversation_id}",
                principal=None,
            )
            confidence = _safe_confidence(getattr(res, "confidence", None))
            if bool(getattr(res, "pending_intervention", False)):
                status = "needs_review"
                reason_codes.append("cognitive_intervention_requested")
                requires_review = True
            elif bool(getattr(res, "is_success", False)):
                cap = req.allowed_capabilities[0]
                proposal = ProposedAction(
                    capability_id=cap.id,
                    capability_version=cap.version,
                    arguments={},
                )
                status = "proposed"
                reason_codes.append("pure_hcir_proposal_generated")
                requires_review = confidence is None or confidence < 0.8
            else:
                status = "clarify"
                reason_codes.append("unresolved_requires_clarification")
                requires_review = True
        except Exception:
            status = "error"
            reason_codes.append("native_runtime_unavailable")
            confidence = None
            requires_review = True

    wall_ms = max(0, int((time.monotonic() - t0) * 1000))
    resp = TaskProposalResponse(
        contract_version="1.0",
        run_id=req.run_id,
        status=status,
        provider_used="pure-hcir",
        confidence=confidence,
        proposal=proposal,
        evidence_refs=visible_fact_ids,
        reason_codes=reason_codes,
        missing_fields=[],
        requires_review=requires_review,
        side_effects_executed=False,
        observed_versions=observed_versions,
        trace_id=trace_id,
        usage=TaskUsage(wall_ms=wall_ms, steps=1, external_model_tokens=0),
    )
    with _RUN_CACHE_LOCK:
        if len(_RUN_CACHE) >= _MAX_RUN_CACHE:
            _RUN_CACHE.pop(next(iter(_RUN_CACHE)))
        _RUN_CACHE[cache_key] = (payload_digest, resp.model_dump(mode="json"))
    return resp

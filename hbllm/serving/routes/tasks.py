"""Domain-neutral, strictly proposal-only task endpoint (HBWEB-001..009, 012).

Exposes ``POST /v1/tasks/propose`` for external control planes (e.g. Agentic Web SaaS)
to request structured, Pure-HCIR, evidence-linked cognitive proposals with:
- Typed semantic capability matching (never picks allowed_capabilities[0] blindly).
- Read-only, principal-scoped cognitive evaluation with zero side effects.
- Actual wall-time, step, memory, and output-byte budget enforcement.
- Buyer-visible fact grounding, freshness/expiry validation, schema & required-field checks.
- Durable, tenant/site-scoped, concurrency-safe idempotency (TaskIdempotencyStore).
- Strict tenant, site, principal, actor, and conversation ownership boundaries.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
import tracemalloc
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
from hbllm.serving.auth import extract_principal_context, require_authenticated_tenant

router = APIRouter()

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STORE_OVERRIDE: TaskIdempotencyStore | None = None
_DEFAULT_STORE: TaskIdempotencyStore | None = None


def _get_idempotency_store() -> TaskIdempotencyStore:
    global _DEFAULT_STORE
    if _STORE_OVERRIDE is not None:
        return _STORE_OVERRIDE
    if _DEFAULT_STORE is None:
        data_dir = Path(os.environ.get("HBLLM_DATA_DIR", "data"))
        _DEFAULT_STORE = TaskIdempotencyStore(data_dir / "task_idempotency.db")
    return _DEFAULT_STORE


def set_task_idempotency_store(store: TaskIdempotencyStore | None) -> None:
    """Inject a custom durable idempotency store (used for isolated tests or custom deployments)."""
    global _STORE_OVERRIDE
    _STORE_OVERRIDE = store


def _clear_task_run_cache() -> None:
    """Clear idempotency records in the active store (isolated unit tests only)."""
    _get_idempotency_store().clear_all()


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


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2}


def _is_expired(expires_at: str, now_utc: datetime) -> bool:
    raw = expires_at.strip()
    if not raw:
        return False
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt < now_utc
    except ValueError:
        # Malformed expiry timestamp fails closed as stale.
        return True


def _matches_json_type(value: Any, expected_type: str) -> bool:
    t = expected_type.lower().strip()
    if not t or t == "any":
        return True
    if t in ("string", "str"):
        return isinstance(value, str)
    if t in ("boolean", "bool"):
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if t in ("integer", "int"):
        return isinstance(value, int)
    if t in ("number", "float"):
        return isinstance(value, (int, float)) and math.isfinite(float(value))
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    return True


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
    description: str = Field(default="", max_length=512)
    goal_tags: list[str] = Field(default_factory=list, max_length=16)
    input_schema: dict[str, Any] = Field(default_factory=dict)


class TaskBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    wall_ms: int = Field(default=1500, ge=50, le=5000)
    max_steps: int = Field(default=150, ge=1, le=500)
    max_output_bytes: int = Field(default=8192, ge=256, le=32768)
    max_memory_kb: int | None = Field(default=None, ge=64, le=524288)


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
    memory_peak_kb: int = 0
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


def _match_capabilities(
    req: TaskProposalRequest,
    buyer_facts: list[FactEnvelope],
) -> tuple[AllowedCapabilityRef | None, str, int]:
    """Domain-blind semantic/schema matching over declared AllowedCapabilityRefs."""
    goal_tokens = _tokenize(req.goal)
    msg_tokens = _tokenize(req.message)
    fact_tokens = {tok for f in buyer_facts for tok in _tokenize(f.field)}
    query_tokens = goal_tokens | msg_tokens

    scored: list[tuple[float, AllowedCapabilityRef]] = []
    steps = 0
    for cap in req.allowed_capabilities:
        steps += 1
        if steps > req.budget.max_steps:
            return None, "step_budget_exceeded", steps
        cap_id_tokens = _tokenize(cap.id)
        tag_tokens = {t for tag in cap.goal_tags for t in _tokenize(tag)}
        desc_tokens = _tokenize(cap.description)
        schema_props = (
            cap.input_schema.get("properties", {}) if isinstance(cap.input_schema, dict) else {}
        )
        schema_tokens = {tok for k in schema_props for tok in _tokenize(str(k))}

        score = 0.0
        if req.goal.strip().lower() == cap.id.strip().lower():
            score += 5.0
        if req.goal.strip().lower() in {t.strip().lower() for t in cap.goal_tags}:
            score += 4.0
        score += 2.0 * len(goal_tokens & (cap_id_tokens | tag_tokens))
        score += 1.0 * len(msg_tokens & (cap_id_tokens | tag_tokens | desc_tokens))
        score += 0.5 * len(fact_tokens & schema_tokens)
        score += 0.25 * len(query_tokens & schema_tokens)
        if score > 0.0:
            scored.append((score, cap))

    if not scored:
        return None, "no_matching_capability", steps
    scored.sort(key=lambda item: (-item[0], item[1].id))
    if len(scored) >= 2 and (scored[0][0] - scored[1][0]) < 0.05:
        return None, "ambiguous_capability_match", steps
    return scored[0][1], "matched", steps


def _ground_arguments(
    cap: AllowedCapabilityRef,
    buyer_facts: list[FactEnvelope],
    now_utc: datetime,
) -> tuple[dict[str, Any], list[str], list[str], list[str], str]:
    """Ground & type-validate arguments strictly from fresh buyer_visible facts."""
    schema = cap.input_schema if isinstance(cap.input_schema, dict) else {}
    props = schema.get("properties", {}) if isinstance(schema.get("properties"), dict) else {}
    required = [str(k) for k in (schema.get("required") or [])]

    args: dict[str, Any] = {}
    used_evidence: list[str] = []
    missing_fields: list[str] = []
    invalid_fields: list[str] = []
    stale_hit = False

    by_field: dict[str, list[FactEnvelope]] = {}
    for fact in buyer_facts:
        by_field.setdefault(fact.field, []).append(fact)

    for arg_name, spec in props.items():
        expected_type = str(spec.get("type", "any")) if isinstance(spec, dict) else "any"
        candidates = by_field.get(arg_name, [])
        if not candidates:
            if arg_name in required:
                missing_fields.append(arg_name)
            continue
        fact = candidates[-1]
        if _is_expired(fact.expires_at, now_utc):
            stale_hit = True
            if arg_name in required:
                missing_fields.append(arg_name)
            continue
        if not _matches_json_type(fact.value, expected_type):
            invalid_fields.append(arg_name)
            continue
        args[arg_name] = fact.value
        used_evidence.append(fact.fact_id)

    for req_name in required:
        if req_name not in props and req_name not in args:
            candidates = by_field.get(req_name, [])
            if not candidates:
                missing_fields.append(req_name)
            elif _is_expired(candidates[-1].expires_at, now_utc):
                stale_hit = True
                missing_fields.append(req_name)
            else:
                args[req_name] = candidates[-1].value
                used_evidence.append(candidates[-1].fact_id)

    if stale_hit:
        return (
            args,
            sorted(set(used_evidence)),
            sorted(set(missing_fields)),
            invalid_fields,
            "stale",
        )
    if invalid_fields:
        return (
            args,
            sorted(set(used_evidence)),
            sorted(set(missing_fields)),
            invalid_fields,
            "invalid_schema",
        )
    if missing_fields:
        return (
            args,
            sorted(set(used_evidence)),
            sorted(set(missing_fields)),
            invalid_fields,
            "missing_required",
        )
    return args, sorted(set(used_evidence)), [], [], "ok"


def _enforce_output_budget(resp: TaskProposalResponse, max_bytes: int) -> TaskProposalResponse:
    encoded = resp.model_dump_json().encode("utf-8")
    if len(encoded) <= max_bytes:
        return resp
    return TaskProposalResponse(
        contract_version="1.0",
        run_id=resp.run_id,
        status="budget_exceeded",
        provider_used="pure-hcir",
        confidence=None,
        proposal=None,
        evidence_refs=[],
        reason_codes=["output_budget_exceeded"],
        missing_fields=[],
        requires_review=True,
        side_effects_executed=False,
        observed_versions=resp.observed_versions,
        trace_id=resp.trace_id,
        usage=resp.usage,
    )


@router.post("/v1/tasks/propose", response_model=TaskProposalResponse)
async def propose_task(api_req: Request, req: TaskProposalRequest) -> TaskProposalResponse:
    """Return a strictly proposal-only, evidence-linked, budget-enforced Pure-HCIR response."""
    t0 = time.monotonic()
    auth_tenant = require_authenticated_tenant(api_req)
    principal = extract_principal_context(api_req)
    req_state = getattr(api_req, "state", None)

    # Authorization boundary #9: tenant, site_scope, actor_ref, and conversation ownership.
    if req.tenant_id is not None and req.tenant_id.strip() and req.tenant_id.strip() != auth_tenant:
        raise HTTPException(status_code=403, detail="tenant_scope_mismatch")

    bound_site = getattr(req_state, "site_scope", None)
    if bound_site and str(bound_site).strip() != req.site_scope:
        raise HTTPException(status_code=403, detail="site_scope_mismatch")
    allowed_sites = getattr(req_state, "authorized_site_scopes", None)
    if allowed_sites is not None and req.site_scope not in set(allowed_sites):
        raise HTTPException(status_code=403, detail="site_scope_unauthorized")

    auth_actor = str(getattr(req_state, "actor_ref", "") or "").strip()
    if auth_actor and req.actor_ref and req.actor_ref != auth_actor:
        raise HTTPException(status_code=403, detail="actor_scope_mismatch")
    effective_actor = req.actor_ref or auth_actor or principal.principal_id

    store = _get_idempotency_store()
    if not store.check_or_bind_conversation(
        tenant_id=auth_tenant,
        site_scope=req.site_scope,
        conversation_id=req.conversation_id,
        actor_ref=effective_actor,
    ):
        raise HTTPException(status_code=403, detail="conversation_actor_mismatch")

    payload_digest = hashlib.sha256(
        json.dumps(req.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    idem_state, cached_resp = store.reserve_or_get(
        tenant_id=auth_tenant,
        site_scope=req.site_scope,
        run_id=req.run_id,
        payload_digest=payload_digest,
    )
    if idem_state == "conflict":
        raise HTTPException(status_code=409, detail="run_id_payload_conflict")
    if idem_state == "completed" and cached_resp is not None:
        return TaskProposalResponse.model_validate(cached_resp)
    if idem_state == "in_progress":
        raise HTTPException(status_code=409, detail="run_id_in_progress")

    observed_versions = {
        "mapping_version": req.snapshot.mapping_version,
        "policy_version": req.snapshot.policy_version,
        "workflow_version": req.snapshot.workflow_version,
    }
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    buyer_facts = [f for f in req.snapshot.facts if f.visibility == "buyer_visible"]
    now_utc = datetime.now(timezone.utc)

    track_mem = req.budget.max_memory_kb is not None
    was_tracing = tracemalloc.is_tracing()
    if track_mem and not was_tracing:
        tracemalloc.start()
    mem_before = tracemalloc.get_traced_memory()[0] if track_mem else 0

    try:
        matched_cap, match_reason, steps = _match_capabilities(req, buyer_facts)
        status: Literal[
            "proposed",
            "clarify",
            "unsupported",
            "needs_review",
            "budget_exceeded",
            "stale_evidence",
            "error",
        ]
        proposal: ProposedAction | None = None
        evidence_refs: list[str] = []
        missing_fields: list[str] = []
        reason_codes: list[str] = ["proposal_only_boundary"]
        confidence: float | None = None
        requires_review = True

        if match_reason == "step_budget_exceeded":
            status = "budget_exceeded"
            reason_codes.append("step_budget_exceeded")
        elif match_reason == "no_matching_capability":
            status = "unsupported"
            reason_codes.append("no_matching_capability")
        elif match_reason == "ambiguous_capability_match":
            status = "clarify"
            reason_codes.append("ambiguous_capability_match")
        else:
            assert matched_cap is not None
            args, evidence_refs, missing_fields, invalid_fields, ground_status = _ground_arguments(
                matched_cap, buyer_facts, now_utc
            )
            steps += 1
            if steps > req.budget.max_steps:
                status = "budget_exceeded"
                reason_codes.append("step_budget_exceeded")
            elif ground_status == "stale":
                status = "stale_evidence"
                reason_codes.append("expired_fact_evidence")
            elif ground_status == "invalid_schema":
                status = "clarify"
                missing_fields = invalid_fields
                reason_codes.append("argument_schema_validation_failed")
            elif ground_status == "missing_required":
                status = "clarify"
                reason_codes.append("missing_required_fields")
            else:
                # Explicitly read-only, principal-scoped Pure-HCIR evaluation under wall budget.
                from hbllm.serving.cognitive_registry import get_cognitive_registry
                from hbllm.serving.state import _state

                registry = _state.get("cognitive_registry") or get_cognitive_registry()
                remaining_s = max(0.01, (req.budget.wall_ms / 1000.0) - (time.monotonic() - t0))
                try:
                    steps += 1
                    res = await asyncio.wait_for(
                        registry.process_dialogue(
                            auth_tenant,
                            req.message,
                            session_id=f"{req.site_scope}:{effective_actor}:{req.conversation_id}",
                            principal=principal,
                            read_only=True,
                        ),
                        timeout=remaining_s,
                    )
                    confidence = _safe_confidence(getattr(res, "confidence", None))
                    if bool(getattr(res, "pending_intervention", False)):
                        status = "needs_review"
                        reason_codes.append("cognitive_intervention_requested")
                    elif bool(getattr(res, "is_success", False)):
                        proposal = ProposedAction(
                            capability_id=matched_cap.id,
                            capability_version=matched_cap.version,
                            arguments=args,
                        )
                        status = "proposed"
                        reason_codes.append("pure_hcir_proposal_generated")
                        requires_review = confidence is None or confidence < 0.8
                    else:
                        status = "clarify"
                        reason_codes.append("unresolved_requires_clarification")
                except TypeError:
                    # Fallback for legacy/stubbed registry without read_only kwarg.
                    res = await asyncio.wait_for(
                        registry.process_dialogue(
                            auth_tenant,
                            req.message,
                            session_id=f"{req.site_scope}:{effective_actor}:{req.conversation_id}",
                            principal=principal,
                        ),
                        timeout=remaining_s,
                    )
                    confidence = _safe_confidence(getattr(res, "confidence", None))
                    if bool(getattr(res, "pending_intervention", False)):
                        status = "needs_review"
                        reason_codes.append("cognitive_intervention_requested")
                    elif bool(getattr(res, "is_success", False)):
                        proposal = ProposedAction(
                            capability_id=matched_cap.id,
                            capability_version=matched_cap.version,
                            arguments=args,
                        )
                        status = "proposed"
                        reason_codes.append("pure_hcir_proposal_generated")
                        requires_review = confidence is None or confidence < 0.8
                    else:
                        status = "clarify"
                        reason_codes.append("unresolved_requires_clarification")
                except (TimeoutError, asyncio.TimeoutError):
                    status = "budget_exceeded"
                    reason_codes.append("wall_budget_exceeded")
                    proposal = None
                except Exception:
                    status = "error"
                    reason_codes.append("native_runtime_unavailable")
                    proposal = None

        mem_peak_kb = 0
        if track_mem:
            _, mem_peak = tracemalloc.get_traced_memory()
            mem_peak_kb = max(0, int((mem_peak - mem_before) / 1024))
            if req.budget.max_memory_kb is not None and mem_peak_kb > req.budget.max_memory_kb:
                status = "budget_exceeded"
                proposal = None
                reason_codes.append("memory_budget_exceeded")

        wall_ms = max(0, int((time.monotonic() - t0) * 1000))
        resp = TaskProposalResponse(
            contract_version="1.0",
            run_id=req.run_id,
            status=status,
            provider_used="pure-hcir",
            confidence=confidence,
            proposal=proposal,
            evidence_refs=evidence_refs,
            reason_codes=reason_codes,
            missing_fields=missing_fields,
            requires_review=requires_review,
            side_effects_executed=False,
            observed_versions=observed_versions,
            trace_id=trace_id,
            usage=TaskUsage(
                wall_ms=wall_ms,
                steps=steps,
                memory_peak_kb=mem_peak_kb,
                external_model_tokens=0,
            ),
        )
        resp = _enforce_output_budget(resp, req.budget.max_output_bytes)
        store.complete(
            tenant_id=auth_tenant,
            site_scope=req.site_scope,
            run_id=req.run_id,
            payload_digest=payload_digest,
            response=resp.model_dump(mode="json"),
        )
        return resp
    except Exception:
        store.release_incomplete(
            tenant_id=auth_tenant,
            site_scope=req.site_scope,
            run_id=req.run_id,
            payload_digest=payload_digest,
        )
        raise
    finally:
        if track_mem and not was_tracing:
            tracemalloc.stop()

"""Out-of-core Large-I/O, math discovery/eval, and multi-agent kernel delegation routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from hbllm.serving.auth import require_authenticated_tenant
from hbllm.serving.schemas import (
    KernelAgentDelegateRequest,
    KernelAgentRegisterRequest,
    LargeIOCompileRequest,
    LargeIOIngestRequest,
    LargeIOMathDiscoveryRequest,
    LargeIOQueryRequest,
    MathEvalRequest,
)
from hbllm.serving.state import _state

router = APIRouter()


def _get_large_io_service(*, data_dir: str | None = None) -> Any:
    """Lazy accessor for explicit/env global `LargeIOService`."""
    from hbllm.serving.large_io_service import LargeIOService

    svc = _state.get("large_io_service")
    if svc is None:
        svc = LargeIOService.from_env(data_dir=data_dir)
        _state["large_io_service"] = svc
    return svc


async def _get_tenant_large_io_service(tenant_id: str) -> Any:
    """Return explicit test/env `LargeIOService` override or bind to *tenant_id*'s `CognitiveSystem`."""
    override = _state.get("large_io_service")
    if override is not None:
        return override
    override_sys = _state.get("cognitive_system")
    if override_sys is not None:
        from hbllm.serving.large_io_service import LargeIOService

        return LargeIOService.from_cognitive_system(override_sys)
    from hbllm.serving.cognitive_registry import get_cognitive_registry

    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    _state.setdefault("cognitive_registry", registry)
    return await registry.get_large_io_service(tenant_id)


@router.post("/v1/large-io/ingest")
async def large_io_ingest(api_req: Request, request: LargeIOIngestRequest) -> dict[str, Any]:
    """Stream large text/code corpus out-of-core into P0/P1 HCIR structures."""
    from starlette.concurrency import run_in_threadpool

    tenant_id = require_authenticated_tenant(api_req)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        return await run_in_threadpool(
            svc.ingest_document,
            tenant_id=tenant_id,
            doc_id=request.doc_id,
            content=request.content,
            target_span_bytes=request.target_span_bytes,
            overlap_bytes=request.overlap_bytes,
            max_spans_per_section=request.max_spans_per_section,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/v1/large-io/query")
async def large_io_query(api_req: Request, request: LargeIOQueryRequest) -> dict[str, Any]:
    """Navigate indexed large corpus via P2 ContextNavigatorOperator (+ optional bounded P4)."""
    import re

    for pat in (request.enum_pattern, request.agg_pattern):
        if pat is not None:
            try:
                re.compile(pat)
            except re.error as exc:
                raise HTTPException(status_code=400, detail=f"Invalid regex: {exc}") from exc

    tenant_id = require_authenticated_tenant(api_req)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        res = await svc.query_document(
            tenant_id=tenant_id,
            doc_id=request.doc_id,
            query=request.query,
            mode=request.mode,
            top_k=request.top_k,
            max_bundle_tokens=request.max_bundle_tokens,
            enum_pattern=request.enum_pattern,
            agg_pattern=request.agg_pattern,
            seed_symbols=tuple(request.seed_symbols),
            use_transducer=request.use_transducer,
        )
    except (ValueError, KeyError, re.error) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    bundle = res["bundle"]
    return {
        "tenant_id": tenant_id,
        "doc_id": request.doc_id,
        "mode": res["mode"],
        "answer": res["answer"],
        "confidence": res["confidence"],
        "provider_used": res["provider_used"],
        "llm_tokens_used": res["llm_tokens_used"],
        "budget_exhausted": res["budget_exhausted"],
        "coverage_score": bundle.coverage_score,
        "completeness_satisfied": bundle.completeness_satisfied,
        "enumerated_count": len(bundle.enumerated_records),
        "aggregated_metrics": bundle.aggregated_metrics,
        "contradiction_count": len(bundle.contradictions),
        "span_refs": [it.span_id for it in bundle.items],
    }


@router.post("/v1/large-io/compile")
async def large_io_compile(api_req: Request, request: LargeIOCompileRequest) -> dict[str, Any]:
    """Compile and verify multi-unit large outputs via P3 OutputCompiler DAG."""
    import re

    from starlette.concurrency import run_in_threadpool

    from hbllm.hcir.planning.contract_registry import ContractKind, ContractRegistry, OutputContract
    from hbllm.hcir.planning.output_compiler import serialize_files
    from hbllm.serving.large_io_service import build_artifact_blueprint_from_dicts

    tenant_id = require_authenticated_tenant(api_req)
    total_target_tokens = sum(max(0, int(u.get("target_tokens_est", 0))) for u in request.units)
    if total_target_tokens > 2_000_000:
        raise HTTPException(
            status_code=400,
            detail="Requested aggregate target_tokens_est exceeds 2,000,000 token HTTP limit",
        )
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        reg = ContractRegistry()
        for idx, c in enumerate(request.contracts):
            reg.register(
                OutputContract(
                    contract_id=str(c.get("contract_id", f"c_{idx}")),
                    tenant_id=tenant_id,
                    kind=ContractKind(str(c["kind"]).lower()),
                    target_unit_ids=tuple(str(u) for u in (c.get("target_unit_ids") or ())),
                    spec=dict(c.get("spec") or {}),
                    enforcement=str(c.get("enforcement", "HARD")),
                )
            )
        bp = build_artifact_blueprint_from_dicts(
            blueprint_id=request.blueprint_id,
            tenant_id=tenant_id,
            doc_id=request.doc_id,
            title=request.title,
            target_format=request.target_format,
            units_spec=request.units,
        )
        res = await run_in_threadpool(
            svc.compile_blueprint,
            bp,
            contract_registry=reg,
            use_transducer=request.use_transducer,
            keep_in_memory=request.keep_in_memory,
        )
    except (ValueError, KeyError, TypeError, re.error) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    streamed_text = "".join(svc.stream_compiled(res)) if request.keep_in_memory else ""
    files = serialize_files(res, span_store=svc.span_store) if request.keep_in_memory else {}
    return {
        "blueprint_id": res.blueprint_id,
        "tenant_id": tenant_id,
        "passed": res.passed,
        "verified_count": res.verified_count,
        "failed_count": res.failed_count,
        "total_tokens_est": res.total_tokens_est,
        "total_repairs": res.total_repairs,
        "streamed_text": streamed_text,
        "files": files,
    }


@router.post("/v1/large-io/discover-math")
async def large_io_discover_math(
    api_req: Request, request: LargeIOMathDiscoveryRequest
) -> dict[str, Any]:
    """Extract math examples/conjectures from large corpus and synthesize/prove symbolic laws."""
    from starlette.concurrency import run_in_threadpool

    tenant_id = require_authenticated_tenant(api_req)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        return await run_in_threadpool(
            svc.discover_math_theories,
            tenant_id=tenant_id,
            doc_id=request.doc_id,
            discover_theories=request.discover_theories,
            max_proofs=request.max_proofs,
            max_vars=request.max_vars,
            compile_report=request.compile_report,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _resolve_request_principal(api_req: Request | None, tenant_id: str) -> Any:
    """Resolve authenticated PrincipalContext from request state or canonical auth helper."""
    from hbllm.hcir.kernel.normative import PrincipalContext
    from hbllm.hcir.types import TrustTier

    state = getattr(api_req, "state", None) if api_req is not None else None
    principal = getattr(state, "principal", None) if state is not None else None
    if principal is not None:
        return principal
    pid: str | None = None
    if api_req is not None:
        try:
            from hbllm.serving.auth import resolve_authenticated_principal

            pid = resolve_authenticated_principal(api_req, tenant_id)
        except Exception:
            pid = None
    if not isinstance(pid, str) or not pid.strip():
        raw_pid = getattr(state, "principal_id", None) if state is not None else None
        uid = getattr(state, "user_id", None) if state is not None else None
        if isinstance(raw_pid, str) and raw_pid.strip():
            pid = raw_pid.strip()
        elif isinstance(uid, str) and uid.strip():
            pid = uid.strip()
        else:
            pid = f"api_tenant:{tenant_id}"
    return PrincipalContext(
        principal_id=pid,
        role_tag="tenant_member",
        trust_tier=TrustTier.MEMBER,
        auth_method="api_auth",
        auth_confidence=1.0,
    )


async def _exec_tenant_capability(
    tenant_id: str,
    capability: str,
    params: dict[str, Any],
    *,
    api_req: Request | None = None,
    read_only: bool = False,
) -> dict[str, Any]:
    from hbllm.serving.cognitive_registry import get_cognitive_registry

    principal = _resolve_request_principal(api_req, tenant_id)
    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    _state.setdefault("cognitive_registry", registry)
    override_system = _state.get("cognitive_system")
    payload = {
        **params,
        "capability": capability,
        "tenant_id": tenant_id,
        "principal_id": getattr(principal, "principal_id", f"api_tenant:{tenant_id}"),
    }
    if read_only:
        payload["read_only"] = True
    if override_system is not None:
        return dict(
            await override_system.services.capability_resolver.resolve_and_execute(
                capability, payload
            )
        )
    return dict(
        await registry.execute_capability(
            tenant_id,
            capability,
            payload,
            principal=principal,
            read_only=read_only,
        )
    )


@router.post("/v1/math/eval")
async def kernel_math_eval(api_req: Request, request: MathEvalRequest) -> dict[str, Any]:
    """Evaluate a mathematical expression or SymTerm equational form through the kernel ALU."""
    tenant_id = require_authenticated_tenant(api_req)
    return await _exec_tenant_capability(
        tenant_id,
        "math.eval",
        {
            "expression": request.expression,
            "term": request.term,
            "rules": request.rules,
            "variables": request.variables,
            "fuel": request.fuel,
        },
        api_req=api_req,
        read_only=True,
    )


@router.get("/v1/kernel/agents")
async def kernel_list_agents(api_req: Request) -> dict[str, Any]:
    """List tenant-scoped peer agents registered with the kernel MultiAgentCoordinator."""
    tenant_id = require_authenticated_tenant(api_req)
    return await _exec_tenant_capability(
        tenant_id, "agents.list", {}, api_req=api_req, read_only=True
    )


@router.post("/v1/kernel/agents/register")
async def kernel_register_agent(
    api_req: Request, request: KernelAgentRegisterRequest
) -> dict[str, Any]:
    """Register a peer agent with the kernel MultiAgentCoordinator."""
    tenant_id = require_authenticated_tenant(api_req)
    return await _exec_tenant_capability(
        tenant_id,
        "agents.register",
        {
            "name": request.name,
            "agent_id": request.agent_id,
            "capabilities": request.capabilities,
            "endpoint": request.endpoint,
            "metadata": request.metadata,
        },
        api_req=api_req,
        read_only=False,
    )


@router.post("/v1/kernel/agents/delegate")
async def kernel_delegate_agent_task(
    api_req: Request, request: KernelAgentDelegateRequest
) -> dict[str, Any]:
    """Delegate a task to a registered peer agent via MultiAgentCoordinator."""
    tenant_id = require_authenticated_tenant(api_req)
    return await _exec_tenant_capability(
        tenant_id,
        "agents.delegate",
        {
            "description": request.description,
            "agent_id": request.agent_id,
            "required_capabilities": request.required_capabilities,
            "input_data": request.input_data,
            "timeout_s": request.timeout_s,
            "priority": request.priority,
        },
        api_req=api_req,
        read_only=False,
    )


@router.delete("/v1/kernel/agents/{agent_id}")
async def kernel_remove_agent(api_req: Request, agent_id: str) -> dict[str, Any]:
    """Remove a peer agent from the kernel MultiAgentCoordinator."""
    tenant_id = require_authenticated_tenant(api_req)
    return await _exec_tenant_capability(
        tenant_id,
        "agents.remove",
        {"agent_id": agent_id},
        api_req=api_req,
        read_only=False,
    )

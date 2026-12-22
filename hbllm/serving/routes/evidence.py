"""First-class Hydrated Evidence API Routes (HBLLM Evidence Phase 3B).

Endpoints:
  POST /v1/evidence/collections
  GET  /v1/evidence/collections
  POST /v1/evidence/collections/{collection_id}/documents
  POST /v1/evidence/collections/{collection_id}/documents/upload
  GET  /v1/evidence/collections/{collection_id}/documents
  POST /v1/evidence/collections/{collection_id}/query
  GET  /v1/evidence/collections/{collection_id}/conflicts
  POST /v1/evidence/conflicts/{conflict_id}/escalate
  GET  /v1/evidence/executions/{execution_id}
"""

from __future__ import annotations

import base64
import binascii
import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hbllm.hcir.kernel.interventions import (
    InterventionKind,
    parse_required_trust_tier,
)
from hbllm.hcir.reasoning.quantitative_conflicts import AcceptanceTolerancePolicy
from hbllm.hcir.types import TrustTier
from hbllm.serving.auth import (
    enforce_project_access,
    extract_authorized_project_ids,
    extract_principal_context,
    require_authenticated_tenant,
)
from hbllm.serving.document_extractors import extract_bytes_document
from hbllm.serving.routers.large_io_router import _get_tenant_large_io_service
from hbllm.serving.routes.interventions import _get_intervention_service
from hbllm.serving.routes.memory import _run_on_tenant_system

router = APIRouter(prefix="/v1/evidence", tags=["evidence"])

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


class EvidenceCollectionCreateRequest(BaseModel):
    """Register or update a multi-document project evidence collection."""

    project_id: str = Field(default="default", min_length=1, max_length=128)
    collection_id: str = Field(..., min_length=1, max_length=128)
    name: str = Field(default="", max_length=256)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceDocumentIngestRequest(BaseModel):
    """Ingest JSON or base64-encoded document content with immutable revision metadata."""

    project_id: str = Field(default="default", min_length=1, max_length=128)
    doc_id: str = Field(..., min_length=1, max_length=128)
    content: str | None = Field(default=None, description="Plain UTF-8/Markdown content")
    content_base64: str | None = Field(
        default=None, description="Optional base64-encoded binary document (.pdf/.docx/.xlsx/.csv)"
    )
    filename: str = Field(default="", max_length=256)
    content_type: str = Field(default="", max_length=128)
    revision_id: str = Field(default="rev-1", min_length=1, max_length=128)
    doc_lineage_id: str = Field(default="", max_length=128)
    effective_from: str | None = Field(default=None)
    effective_until: str | None = Field(default=None)
    approval_status: str = Field(default="approved")
    approved_at: str | None = Field(default=None)
    supersedes_doc_id: str | None = Field(default=None)
    amends_doc_id: str | None = Field(default=None)
    amended_clauses: list[str] = Field(default_factory=list)
    doc_metadata: dict[str, Any] = Field(default_factory=dict)
    target_span_bytes: int = Field(default=6144, ge=512, le=65536)
    overlap_bytes: int = Field(default=256, ge=0, le=8192)
    rebuild_collection_graph: bool = Field(default=True)


class TolerancePolicyPayload(BaseModel):
    """Optional domain-supplied comparison tolerance policy for ``/query``."""

    default_rel_tol: float = Field(default=1e-6, ge=0.0, le=1.0)
    default_abs_tol: float = Field(default=0.0, ge=0.0)
    per_unit_rel_tol: dict[str, float] = Field(default_factory=dict)
    per_unit_abs_tol: dict[str, float] = Field(default_factory=dict)

    def to_policy(self) -> AcceptanceTolerancePolicy:
        return AcceptanceTolerancePolicy(
            default_rel_tol=self.default_rel_tol,
            default_abs_tol=self.default_abs_tol,
            per_unit_rel_tol=dict(self.per_unit_rel_tol),
            per_unit_abs_tol=dict(self.per_unit_abs_tol),
        )


class EvidenceQueryRequest(BaseModel):
    """Multi-document hydrated evidence & conflict audit query."""

    project_id: str = Field(default="default", min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=4096)
    mode: str = Field(default="local")
    as_of_date: str | None = Field(default=None)
    include_superseded: bool = Field(default=True)
    top_k: int = Field(default=8, ge=1, le=50)
    max_hops: int = Field(default=3, ge=1, le=8)
    max_items: int = Field(default=16, ge=1, le=64)
    max_bundle_tokens: int = Field(default=4096, ge=256, le=32768)
    enum_pattern: str | None = Field(default=None)
    tolerance_policy: TolerancePolicyPayload | None = Field(default=None)
    use_transducer: bool = Field(default=False)


class ConflictEscalateRequest(BaseModel):
    """Escalate a classified conflict into an ADR 010 HITL intervention ticket."""

    reason: str = Field(default="", max_length=1024)
    required_trust_tier: str = Field(default="admin", max_length=32)


def _map_domain_error(exc: Exception) -> HTTPException:
    if isinstance(exc, PermissionError):
        return HTTPException(status_code=403, detail=str(exc))
    msg = str(exc)
    if "immutable" in msg.lower():
        return HTTPException(status_code=409, detail=msg)
    return HTTPException(status_code=400, detail=msg)


@router.post("/collections")
async def create_evidence_collection(
    request: Request, payload: EvidenceCollectionCreateRequest
) -> dict[str, Any]:
    """Register or update metadata for a tenant/project evidence collection."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = enforce_project_access(request, payload.project_id)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        return await run_in_threadpool(
            svc.register_collection,
            tenant_id=tenant_id,
            project_id=payload.project_id,
            collection_id=payload.collection_id,
            name=payload.name,
            metadata=payload.metadata,
            authorized_project_ids=allowed_projects,
        )
    except (PermissionError, ValueError, KeyError) as exc:
        raise _map_domain_error(exc) from exc


@router.get("/collections")
async def list_evidence_collections(
    request: Request,
    project_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """List authorized evidence collections visible to the authenticated token."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = (
        enforce_project_access(request, project_id)
        if project_id is not None
        else extract_authorized_project_ids(request)
    )
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        cols = await run_in_threadpool(
            svc.list_collections,
            tenant_id=tenant_id,
            project_id=project_id,
            authorized_project_ids=allowed_projects,
        )
    except (PermissionError, ValueError) as exc:
        raise _map_domain_error(exc) from exc
    return {"collections": cols, "count": len(cols)}


@router.post("/collections/{collection_id}/documents")
async def ingest_evidence_document(
    request: Request,
    collection_id: str,
    payload: EvidenceDocumentIngestRequest,
) -> dict[str, Any]:
    """Ingest JSON/Markdown or base64 binary document into an authorized collection."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = enforce_project_access(request, payload.project_id)
    svc = await _get_tenant_large_io_service(tenant_id)

    doc_meta = dict(payload.doc_metadata)
    text_body: str
    if payload.content is not None:
        text_body = payload.content
    elif payload.content_base64 is not None:
        try:
            raw_bytes = base64.b64decode(payload.content_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 content") from exc
        if len(raw_bytes) > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded payload exceeds 50 MiB limit")
        try:
            extracted = await run_in_threadpool(
                extract_bytes_document,
                raw_bytes,
                filename=payload.filename or f"{payload.doc_id}.txt",
                content_type=payload.content_type,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        text_body = extracted.markdown_text
        doc_meta = {**extracted.metadata, "source_format": extracted.format, **doc_meta}
    else:
        raise HTTPException(
            status_code=400, detail="Either 'content' or 'content_base64' must be supplied"
        )

    try:
        return await run_in_threadpool(
            svc.ingest_collection_document,
            tenant_id=tenant_id,
            project_id=payload.project_id,
            collection_id=collection_id,
            doc_id=payload.doc_id,
            content=text_body,
            revision_id=payload.revision_id,
            doc_lineage_id=payload.doc_lineage_id,
            effective_from=payload.effective_from,
            effective_until=payload.effective_until,
            approval_status=payload.approval_status,
            approved_at=payload.approved_at,
            supersedes_doc_id=payload.supersedes_doc_id,
            amends_doc_id=payload.amends_doc_id,
            amended_clauses=tuple(payload.amended_clauses),
            doc_metadata=doc_meta,
            target_span_bytes=payload.target_span_bytes,
            overlap_bytes=payload.overlap_bytes,
            authorized_project_ids=allowed_projects,
            rebuild_collection_graph=payload.rebuild_collection_graph,
            principal_id=extract_principal_context(request).principal_id,
        )
    except (PermissionError, ValueError, KeyError) as exc:
        raise _map_domain_error(exc) from exc


@router.post("/collections/{collection_id}/documents/upload")
async def upload_evidence_document(
    request: Request,
    collection_id: str,
    file: UploadFile = File(...),
    doc_id: str = Form(...),
    project_id: str = Form(default="default"),
    revision_id: str = Form(default="rev-1"),
    doc_lineage_id: str = Form(default=""),
    effective_from: str | None = Form(default=None),
    effective_until: str | None = Form(default=None),
    approval_status: str = Form(default="approved"),
    approved_at: str | None = Form(default=None),
    supersedes_doc_id: str | None = Form(default=None),
    amends_doc_id: str | None = Form(default=None),
    amended_clauses_json: str = Form(default="[]"),
    doc_metadata_json: str = Form(default="{}"),
    rebuild_collection_graph: bool = Form(default=True),
) -> dict[str, Any]:
    """Multipart enterprise file upload (`.md/.txt/.html/.csv/.tsv/.docx/.xlsx/.epub/.pdf`)."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = enforce_project_access(request, project_id)
    try:
        parsed_clauses = json.loads(amended_clauses_json or "[]")
        parsed_meta = json.loads(doc_metadata_json or "{}")
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid form JSON: {exc}") from exc
    if not isinstance(parsed_clauses, list) or not isinstance(parsed_meta, dict):
        raise HTTPException(
            status_code=400,
            detail="amended_clauses_json must be a JSON array and doc_metadata_json a JSON object",
        )

    raw_bytes = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 50 MiB limit")

    try:
        extracted = await run_in_threadpool(
            extract_bytes_document,
            raw_bytes,
            filename=file.filename or f"{doc_id}.txt",
            content_type=file.content_type or "",
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    merged_meta = {
        **extracted.metadata,
        "source_format": extracted.format,
        "source_filename": file.filename or "",
        **parsed_meta,
    }
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        return await run_in_threadpool(
            svc.ingest_collection_document,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            doc_id=doc_id,
            content=extracted.markdown_text,
            revision_id=revision_id,
            doc_lineage_id=doc_lineage_id,
            effective_from=effective_from or None,
            effective_until=effective_until or None,
            approval_status=approval_status,
            approved_at=approved_at or None,
            supersedes_doc_id=supersedes_doc_id or None,
            amends_doc_id=amends_doc_id or None,
            amended_clauses=tuple(str(c) for c in parsed_clauses),
            doc_metadata=merged_meta,
            authorized_project_ids=allowed_projects,
            rebuild_collection_graph=rebuild_collection_graph,
            principal_id=extract_principal_context(request).principal_id,
        )
    except (PermissionError, ValueError, KeyError) as exc:
        raise _map_domain_error(exc) from exc


@router.get("/collections/{collection_id}/documents")
async def list_evidence_documents(
    request: Request,
    collection_id: str,
    project_id: str = Query(default="default"),
    as_of_date: str | None = Query(default=None),
    include_superseded: bool = Query(default=True),
) -> dict[str, Any]:
    """List authoritative document manifests in a project collection."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = enforce_project_access(request, project_id)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        docs = await run_in_threadpool(
            svc.list_collection_documents,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
            authorized_project_ids=allowed_projects,
            principal_id=extract_principal_context(request).principal_id,
            require_principal=True,
        )
    except (PermissionError, ValueError) as exc:
        raise _map_domain_error(exc) from exc
    return {"documents": docs, "count": len(docs)}


@router.post("/collections/{collection_id}/query")
async def query_evidence_collection(
    request: Request,
    collection_id: str,
    payload: EvidenceQueryRequest,
) -> dict[str, Any]:
    """Execute a multi-document hydrated evidence query & return traceable provenance."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = enforce_project_access(request, payload.project_id)
    svc = await _get_tenant_large_io_service(tenant_id)
    policy = payload.tolerance_policy.to_policy() if payload.tolerance_policy is not None else None
    try:
        return await svc.query_collection(
            tenant_id=tenant_id,
            project_id=payload.project_id,
            collection_id=collection_id,
            query=payload.query,
            mode=payload.mode,
            as_of_date=payload.as_of_date,
            include_superseded=payload.include_superseded,
            top_k=payload.top_k,
            max_hops=payload.max_hops,
            max_items=payload.max_items,
            max_bundle_tokens=payload.max_bundle_tokens,
            enum_pattern=payload.enum_pattern,
            authorized_project_ids=allowed_projects,
            tolerance_policy=policy,
            use_transducer=payload.use_transducer,
            principal_id=extract_principal_context(request).principal_id,
            require_principal=True,
        )
    except (PermissionError, ValueError, KeyError) as exc:
        raise _map_domain_error(exc) from exc


@router.get("/collections/{collection_id}/conflicts")
async def list_evidence_conflicts(
    request: Request,
    collection_id: str,
    project_id: str = Query(default="default"),
    conflict_class: str | None = Query(default=None),
    doc_id: str | None = Query(default=None),
    requires_human_review: bool | None = Query(default=None),
    as_of_date: str | None = Query(default=None),
    include_superseded: bool = Query(default=True),
) -> dict[str, Any]:
    """List and filter classified cross-document conflicts across an authorized collection."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = enforce_project_access(request, project_id)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        conflicts = await run_in_threadpool(
            svc.list_collection_conflicts,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
            conflict_class=conflict_class,
            doc_id=doc_id,
            requires_human_review=requires_human_review,
            authorized_project_ids=allowed_projects,
            principal_id=extract_principal_context(request).principal_id,
            require_principal=True,
        )
    except (PermissionError, ValueError) as exc:
        raise _map_domain_error(exc) from exc
    return {"conflicts": conflicts, "count": len(conflicts)}


@router.post("/conflicts/{conflict_id}/escalate")
async def escalate_evidence_conflict(
    request: Request,
    conflict_id: str,
    payload: ConflictEscalateRequest,
) -> dict[str, Any]:
    """Escalate a classified conflict into an ADR 010 HITL intervention ticket."""
    tenant_id = require_authenticated_tenant(request)
    principal = extract_principal_context(request)
    if principal.trust_tier < TrustTier.MEMBER:
        raise HTTPException(
            status_code=403,
            detail="Insufficient trust tier to escalate evidence conflicts",
        )
    allowed_projects = extract_authorized_project_ids(request)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        conflict = await run_in_threadpool(
            svc.get_known_conflict,
            tenant_id=tenant_id,
            conflict_id=conflict_id,
            authorized_project_ids=allowed_projects,
            principal_id=principal.principal_id,
            require_principal=True,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if conflict is None:
        raise HTTPException(status_code=404, detail=f"Conflict '{conflict_id}' not found")

    req_tier = parse_required_trust_tier(payload.required_trust_tier)
    rationale = payload.reason.strip() or (
        f"[{conflict['conflict_class']}] {conflict['doc_a']} vs {conflict['doc_b']}: "
        f"{conflict['lineage_explanation']}"
    )

    def _create_ticket(system: Any) -> dict[str, Any]:
        intv_svc = _get_intervention_service(system)
        rec = intv_svc.request_intervention(
            kind=InterventionKind.AUTHORITY_ESCALATION,
            tenant_id=tenant_id,
            capability="evidence.conflict_resolution",
            target=conflict_id,
            params={
                "conflict_id": conflict_id,
                "conflict_class": conflict["conflict_class"],
                "project_id": conflict["project_id"],
                "collection_id": conflict["collection_id"],
                "doc_a": conflict["doc_a"],
                "doc_b": conflict["doc_b"],
                "span_a": conflict["span_a"],
                "span_b": conflict["span_b"],
                "canonical_unit": conflict["canonical_unit"],
            },
            reason=rationale,
            required_trust_tier=req_tier,
            principal=principal,
            goal_provenance=f"evidence:{conflict['project_id']}:{conflict['collection_id']}",
            execution_id=conflict.get("execution_id"),
        )
        return rec.to_dict()

    ticket = await _run_on_tenant_system(tenant_id, _create_ticket)
    await run_in_threadpool(
        svc.attach_conflict_intervention,
        tenant_id=tenant_id,
        conflict_id=conflict_id,
        intervention_id=str(ticket["intervention_id"]),
        authorized_project_ids=allowed_projects,
        principal_id=principal.principal_id,
        require_principal=True,
    )
    return {
        "conflict_id": conflict_id,
        "intervention_id": ticket["intervention_id"],
        "status": ticket["status"],
        "intervention": ticket,
    }


@router.get("/executions/{execution_id}")
async def get_evidence_execution(
    request: Request,
    execution_id: str,
) -> dict[str, Any]:
    """Fetch deterministic execution audit and replay record for *execution_id*."""
    tenant_id = require_authenticated_tenant(request)
    allowed_projects = extract_authorized_project_ids(request)
    svc = await _get_tenant_large_io_service(tenant_id)
    try:
        rec = await run_in_threadpool(
            svc.get_execution_record,
            tenant_id=tenant_id,
            execution_id=execution_id,
            authorized_project_ids=allowed_projects,
            principal_id=extract_principal_context(request).principal_id,
            require_principal=True,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Execution '{execution_id}' not found")
    return rec

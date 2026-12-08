"""Software Architecture & Compliance starter pack (artifact classification, SLO tolerances & audit reports)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.reasoning.quantitative_conflicts import AcceptanceTolerancePolicy
from hbllm.serving.large_io_service import LargeIOService

SW_PRECEDENCE_ORDER: tuple[str, ...] = (
    "security_compliance",
    "adr",
    "service_spec",
    "infra_config",
    "runbook",
    "ops_policy",
)


def sw_tolerance_policy(*, strict: bool = False) -> AcceptanceTolerancePolicy:
    """Return exact (``strict=True``) or operational SLO acceptance tolerances."""
    if strict:
        return AcceptanceTolerancePolicy(default_rel_tol=1e-6, default_abs_tol=0.0)
    return AcceptanceTolerancePolicy(
        default_rel_tol=1e-6,
        default_abs_tol=0.0,
        per_unit_rel_tol={
            "s": 0.05,
            "rate_hz": 0.05,
        },
    )


def classify_sw_artifact(doc_id: str, text: str = "") -> dict[str, str]:
    """Classify software docs (``SEC-*``, ``ADR-*``, ``SVC-*``, ``INFRA-*``, ``RUNBOOK-*``, ``OPS-*``)."""
    did_up = doc_id.upper()
    blob_low = f"{doc_id} {text[:1200]}".lower()

    if did_up.startswith("SEC-") or "compliance" in blob_low or "retention" in blob_low:
        kind, owner = "security_compliance", "Security Governance"
    elif did_up.startswith("ADR-") or "architecture decision" in blob_low:
        kind, owner = "adr", "Architecture Board"
    elif did_up.startswith("SVC-") or "service spec" in blob_low:
        kind, owner = "service_spec", "Service Engineering"
    elif did_up.startswith("INFRA-") or "load balancer" in blob_low or "gateway" in blob_low:
        kind, owner = "infra_config", "Platform Infrastructure"
    elif did_up.startswith("RUNBOOK-") or "runbook" in blob_low:
        kind, owner = "runbook", "Release Engineering"
    elif did_up.startswith("OPS-") or "storage lifecycle" in blob_low:
        kind, owner = "ops_policy", "Operations"
    else:
        kind, owner = "service_spec", "Engineering"

    return {
        "artifact_type": kind,
        "owner_domain": owner,
        "precedence_rank": str(SW_PRECEDENCE_ORDER.index(kind)),
    }


def recommend_governing_policy(
    doc_a: str,
    doc_b: str,
    *,
    text_a: str = "",
    text_b: str = "",
) -> str:
    """Return the higher-precedence software governance artifact per ``SW_PRECEDENCE_ORDER``."""
    info_a = classify_sw_artifact(doc_a, text_a)
    info_b = classify_sw_artifact(doc_b, text_b)
    rank_a = int(info_a["precedence_rank"])
    rank_b = int(info_b["precedence_rank"])
    if rank_a < rank_b:
        return doc_a
    if rank_b < rank_a:
        return doc_b
    return min(doc_a, doc_b)


def render_sw_audit_report(
    query_response: Mapping[str, Any],
    conflicts: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render a Software Architecture Drift & Compliance Audit Report in Markdown."""
    cf_list = list(conflicts if conflicts is not None else (query_response.get("conflicts") or ()))
    actionable = [c for c in cf_list if bool(c.get("requires_human_review"))]
    non_conflicts = [c for c in cf_list if not bool(c.get("requires_human_review"))]
    ev_list = list(query_response.get("evidence") or ())

    lines: list[str] = [
        "# Software Architecture Drift & Compliance Audit Report",
        "",
        f"- **Project:** `{query_response.get('project_id', 'default')}`",
        f"- **Collection:** `{query_response.get('collection_id', 'default')}`",
        f"- **Execution Audit ID:** `{query_response.get('execution_id', 'N/A')}`",
        f"- **As-Of Date:** `{query_response.get('as_of_date') or 'latest active'}`",
        f"- **Actionable Policy / ADR Conflicts:** {len(actionable)}",
        f"- **Legitimate Revisions / Scoped Environments:** {len(non_conflicts)}",
        "",
    ]

    if query_response.get("abstained"):
        lines.extend(
            [
                "## Verification Status: Abstained (Insufficient Evidence)",
                "",
                str(
                    query_response.get("abstention_reason")
                    or "Insufficient relevant evidence found."
                ),
                "",
            ]
        )
    else:
        lines.extend(["## Verified Summary", "", str(query_response.get("answer") or ""), ""])

    lines.append("## Actionable Drift & Compliance Findings")
    lines.append("")
    if actionable:
        lines.append(
            "| Conflict ID | Class | Artifact A | Artifact B | Governing Artifact | Explanation |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for cf in actionable:
            da = str(cf.get("doc_a", ""))
            db = str(cf.get("doc_b", ""))
            gov = recommend_governing_policy(
                da,
                db,
                text_a=str(cf.get("claim_a_text", "")),
                text_b=str(cf.get("claim_b_text", "")),
            )
            lines.append(
                f"| `{cf.get('conflict_id', '')}` | `{cf.get('conflict_class', '')}` | "
                f"`{da}` | `{db}` | **`{gov}`** | {str(cf.get('lineage_explanation', '')).replace('|', '/')} |"
            )
    else:
        lines.append("_No actionable drift or compliance conflicts detected._")
    lines.append("")

    lines.append("## Verified Citations")
    lines.append("")
    if ev_list:
        for ev in ev_list:
            clause = f" (Clause {ev['clause_ref']})" if ev.get("clause_ref") else ""
            lines.append(
                f"- **`{ev.get('doc_id', '')}`** @ `{ev.get('revision_id', 'rev-1')}`{clause}:"
            )
            lines.append(f"  > {str(ev.get('excerpt', '')).strip().replace(chr(10), ' ')}")
    else:
        lines.append("_No citations returned._")
    lines.append("")
    return "\n".join(lines)


def load_sw_pilot_into_service(
    service: LargeIOService,
    *,
    tenant_id: str,
    project_id: str = "sw_platform",
    collection_id: str = "sw_arch_pilot_v1",
) -> dict[str, Any]:
    """Load the 8-document Software Architecture pilot pack into *service*."""
    from benchmarks.evidence.datasets import build_sw_arch_pilot_v1

    col = build_sw_arch_pilot_v1()
    service.register_collection(
        tenant_id=tenant_id,
        project_id=project_id,
        collection_id=collection_id,
        name=col.name,
        metadata={"pack": "hbllm-evidence-sw", "description": col.description},
    )
    ingested_docs: list[dict[str, Any]] = []
    for idx, doc in enumerate(col.documents):
        meta = classify_sw_artifact(doc.doc_id, doc.content)
        res = service.ingest_collection_document(
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            doc_id=doc.doc_id,
            content=doc.content,
            revision_id=doc.revision_id,
            doc_lineage_id=doc.doc_lineage_id,
            effective_from=doc.effective_from,
            effective_until=doc.effective_until,
            approval_status=("superseded" if doc.status.lower() == "superseded" else "approved"),
            supersedes_doc_id=doc.supersedes_doc_id,
            doc_metadata={"doc_type": doc.doc_type, "title": doc.title, **meta},
            rebuild_collection_graph=(idx == len(col.documents) - 1),
        )
        ingested_docs.append(res)
    return {
        "tenant_id": tenant_id,
        "project_id": project_id,
        "collection_id": collection_id,
        "documents_loaded": len(ingested_docs),
        "doc_ids": [d["doc_id"] for d in ingested_docs],
    }

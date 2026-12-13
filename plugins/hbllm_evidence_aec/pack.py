"""Engineering & Construction domain starter pack (CSI classification, tolerances & audit reports)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.reasoning.quantitative_conflicts import AcceptanceTolerancePolicy
from hbllm.serving.large_io_service import LargeIOService

AEC_PRECEDENCE_ORDER: tuple[str, ...] = (
    "contract",
    "change_request",
    "rfi",
    "specification",
    "qa_plan",
    "drawing",
    "calculation",
)

_CSI_DIVISIONS: dict[str, tuple[str, str, str]] = {
    "03": ("03 - Concrete", "Structural", "specification"),
    "07": ("07 - Thermal & Moisture Protection", "Envelope", "specification"),
    "23": ("23 - HVAC / Mechanical", "MEP", "specification"),
}
_CSI_HEADER_RE = re.compile(r"\bDivision\s+(\d{2})\b", re.IGNORECASE)
_SPEC_CODE_RE = re.compile(r"\bSPEC[-_ ]?(\d{2})\d{2,4}\b", re.IGNORECASE)


def aec_tolerance_policy(*, strict: bool = False) -> AcceptanceTolerancePolicy:
    """Return exact (``strict=True``) or field construction acceptance tolerances."""
    if strict:
        return AcceptanceTolerancePolicy(default_rel_tol=1e-6, default_abs_tol=0.0)
    return AcceptanceTolerancePolicy(
        default_rel_tol=1e-6,
        default_abs_tol=0.0,
        per_unit_abs_tol={
            "m": 0.002,
            "Pa": 500_000.0,
        },
    )


def classify_csi_division(doc_id: str, text: str = "") -> dict[str, str]:
    """Classify an AEC artifact by CSI division, discipline, and contractual precedence."""
    did_up = doc_id.upper()
    blob = f"{doc_id} {text[:1200]}"
    blob_low = blob.lower()

    m_spec = _SPEC_CODE_RE.search(did_up) or _CSI_HEADER_RE.search(blob)
    if m_spec:
        div_code = m_spec.group(1)
        if div_code in _CSI_DIVISIONS:
            div_name, disc, doc_kind = _CSI_DIVISIONS[div_code]
            return {
                "division": div_name,
                "discipline": disc,
                "doc_kind": doc_kind,
                "precedence_rank": str(AEC_PRECEDENCE_ORDER.index(doc_kind)),
            }

    if "CONTRACT" in did_up or did_up.startswith("GC-") or "general conditions" in blob_low:
        kind, div_name, disc = (
            "contract",
            "00 - Contract / General Conditions",
            "Commercial & Legal",
        )
    elif did_up.startswith(("CR-", "CO-")) or "change request" in blob_low:
        kind, div_name, disc = (
            "change_request",
            "00 - Approved Change Request",
            "Structural / Change Control",
        )
    elif did_up.startswith("RFI-") or "request for information" in blob_low:
        kind, div_name, disc = "rfi", "00 - Approved RFI", "Engineering Clarification"
    elif "QA" in did_up or "INSPECTION" in did_up or "hold point" in blob_low:
        kind, div_name, disc = "qa_plan", "01 - Quality Assurance / Inspection", "Field QA/QC"
    elif did_up.startswith(("DWG-", "S-")) or "drawing" in blob_low or "schedule" in blob_low:
        kind, div_name, disc = "drawing", "Drawings & Schedules", "Structural Drawings"
    elif did_up.startswith("MEP-") or "load calculation" in blob_low or "mep" in blob_low:
        kind, div_name, disc = "calculation", "23 - MEP Load Calculation", "Mechanical / Envelope"
    elif "concrete" in blob_low:
        kind, div_name, disc = "specification", "03 - Concrete", "Structural"
    elif "insulation" in blob_low or "r-value" in blob_low:
        kind, div_name, disc = "specification", "07 - Thermal & Moisture Protection", "Envelope"
    else:
        kind, div_name, disc = (
            "specification",
            "01 - General Technical Specification",
            "General Engineering",
        )

    return {
        "division": div_name,
        "discipline": disc,
        "doc_kind": kind,
        "precedence_rank": str(AEC_PRECEDENCE_ORDER.index(kind)),
    }


def recommend_governing_document(
    doc_a: str,
    doc_b: str,
    *,
    text_a: str = "",
    text_b: str = "",
) -> str:
    """Return the higher-precedence AEC document per contract order of precedence."""
    info_a = classify_csi_division(doc_a, text_a)
    info_b = classify_csi_division(doc_b, text_b)
    rank_a = int(info_a["precedence_rank"])
    rank_b = int(info_b["precedence_rank"])
    if rank_a < rank_b:
        return doc_a
    if rank_b < rank_a:
        return doc_b
    return min(doc_a, doc_b)


def render_aec_audit_report(
    query_response: Mapping[str, Any],
    conflicts: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render an Engineering & Construction Conflict & RFI Triage Report in Markdown."""
    cf_list = list(conflicts if conflicts is not None else (query_response.get("conflicts") or ()))
    actionable = [c for c in cf_list if bool(c.get("requires_human_review"))]
    non_conflicts = [c for c in cf_list if not bool(c.get("requires_human_review"))]
    ev_list = list(query_response.get("evidence") or ())

    lines: list[str] = [
        "# Engineering & Construction Evidence Audit Report",
        "",
        f"- **Project:** `{query_response.get('project_id', 'default')}`",
        f"- **Collection:** `{query_response.get('collection_id', 'default')}`",
        f"- **Execution Audit ID:** `{query_response.get('execution_id', 'N/A')}`",
        f"- **As-Of Date:** `{query_response.get('as_of_date') or 'latest active'}`",
        f"- **Actionable Conflicts Requiring Review:** {len(actionable)}",
        f"- **Non-Contradiction Revisions / Scoped Differences:** {len(non_conflicts)}",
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

    lines.append("## Actionable Conflicts & Governing Precedence")
    lines.append("")
    if actionable:
        lines.append(
            "| Conflict ID | Class | Document A | Document B | Recommended Governing | Summary |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for cf in actionable:
            da = str(cf.get("doc_a", ""))
            db = str(cf.get("doc_b", ""))
            gov = recommend_governing_document(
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
        lines.append("_No unresolved actionable conflicts detected._")
    lines.append("")

    lines.append("## Verified Citations")
    lines.append("")
    if ev_list:
        for ev in ev_list:
            meta_tag = []
            if ev.get("page_number"):
                meta_tag.append(f"Page {ev['page_number']}")
            if ev.get("clause_ref"):
                meta_tag.append(f"Clause {ev['clause_ref']}")
            suffix = f" ({', '.join(meta_tag)})" if meta_tag else ""
            lines.append(
                f"- **`{ev.get('doc_id', '')}`** @ `{ev.get('revision_id', 'rev-1')}`{suffix}:"
            )
            lines.append(f"  > {str(ev.get('excerpt', '')).strip().replace(chr(10), ' ')}")
    else:
        lines.append("_No citations returned._")
    lines.append("")
    return "\n".join(lines)


def load_aec_pilot_into_service(
    service: LargeIOService,
    *,
    tenant_id: str,
    project_id: str = "aec_alpha",
    collection_id: str = "aec_project_pilot_v1",
) -> dict[str, Any]:
    """Load the 8-document AEC pilot pack into *service* with CSI metadata."""
    from benchmarks.evidence.datasets import build_aec_project_pilot_v1

    col = build_aec_project_pilot_v1()
    service.register_collection(
        tenant_id=tenant_id,
        project_id=project_id,
        collection_id=collection_id,
        name=col.name,
        metadata={"pack": "hbllm-evidence-aec", "description": col.description},
    )
    ingested_docs: list[dict[str, Any]] = []
    for idx, doc in enumerate(col.documents):
        csi = classify_csi_division(doc.doc_id, doc.content)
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
            doc_metadata={"doc_type": doc.doc_type, "title": doc.title, **csi},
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

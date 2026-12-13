"""End-to-end serving API tests for Phase 3B /v1/evidence/* routes, extractors & auth."""

from __future__ import annotations

import io
import time
import zipfile
import zlib
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.serving.api import app
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.state import _state


def _jwt_headers(
    secret: str,
    tenant_id: str,
    *,
    user_id: str = "u_1",
    role: str = "member",
    project_ids: list[str] | object = None,
    include_project_claim: bool = False,
) -> dict[str, str]:
    payload: dict[str, object] = {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "role": role,
        "exp": int(time.time()) + 3600,
    }
    if include_project_claim:
        payload["project_ids"] = project_ids
    token = jwt.encode(payload, secret, algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}


def _docx_spec_bytes() -> bytes:
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>'
        "<w:r><w:t>Section 3.1 Foundation Concrete</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Exterior foundation footings require minimum compressive strength of 35 MPa.</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _xlsx_revision_bytes() -> bytes:
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="CR014" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>'
    )
    ss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<si><t>Structural Scope</t></si>"
        "<si><t>Exterior foundation footings minimum strength MPa</t></si>"
        "<si><t>Value</t></si>"
        "</sst>"
    )
    s1_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>2</v></c></row>'
        '<row r="2"><c r="A2" t="s"><v>1</v></c><c r="B2"><v>40</v></c></row>'
        "</sheetData></worksheet>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", ss_xml)
        zf.writestr("xl/worksheets/sheet1.xml", s1_xml)
    return buf.getvalue()


def _multipage_pdf_insulation_bytes() -> bytes:
    p1 = zlib.compress(b"BT (General project notes and cover schedule.) Tj ET")
    p2 = zlib.compress(b"BT (Section 4.2 Roof thermal insulation thickness is 120 mm.) Tj ET")
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Length "
        + str(len(p1)).encode()
        + b" /Filter /FlateDecode >>\nstream\n"
        + p1
        + b"\nendstream endobj\n"
        b"2 0 obj << /Length "
        + str(len(p2)).encode()
        + b" /Filter /FlateDecode >>\nstream\n"
        + p2
        + b"\nendstream endobj\n%%EOF"
    )


def test_evidence_api_end_to_end_uploads_conflicts_escalation_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full Phase 3B /v1/evidence/* API flow with real JWT auth, uploads, replay & ADR 010 HITL."""
    secret = "evidence_api_phase3b_test_secret_32b"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "tenants", enable_grounding=False)
    prev_reg = _state.get("cognitive_registry")
    prev_sys = _state.pop("cognitive_system", None)
    prev_lio = _state.pop("large_io_service", None)
    _state["cognitive_registry"] = registry

    try:
        client = TestClient(app)
        tenant_a = "tenant_ev_a"
        tenant_b = "tenant_ev_b"
        hdr_a_member = _jwt_headers(
            secret,
            tenant_a,
            user_id="eng_1",
            role="member",
            project_ids=["proj_alpha"],
            include_project_claim=True,
        )
        hdr_a_admin = _jwt_headers(secret, tenant_a, user_id="lead_1", role="admin")
        hdr_a_guest = _jwt_headers(secret, tenant_a, user_id="guest_1", role="guest")
        hdr_b_admin = _jwt_headers(secret, tenant_b, user_id="other_lead", role="admin")
        hdr_malformed_proj = _jwt_headers(
            secret,
            tenant_a,
            user_id="bad_tok",
            role="member",
            project_ids="proj_alpha",
            include_project_claim=True,
        )

        # 1. Fail-closed project auth checks (401 malformed claim, 403 unauthorized project)
        bad_proj_res = client.get("/v1/evidence/collections", headers=hdr_malformed_proj)
        assert bad_proj_res.status_code == 401

        forbidden_col = client.post(
            "/v1/evidence/collections",
            headers=hdr_a_member,
            json={"project_id": "proj_secret", "collection_id": "col_x"},
        )
        assert forbidden_col.status_code == 403

        # 2. Register collection & upload real DOCX, XLSX, multi-page PDF, and conflicting JSON specs
        col_res = client.post(
            "/v1/evidence/collections",
            headers=hdr_a_member,
            json={"project_id": "proj_alpha", "collection_id": "pack_2026", "name": "Pack 2026"},
        )
        assert col_res.status_code == 200
        assert col_res.json()["collection_id"] == "pack_2026"

        # Superseded DOCX spec
        up_docx = client.post(
            "/v1/evidence/collections/pack_2026/documents/upload",
            headers=hdr_a_member,
            data={
                "project_id": "proj_alpha",
                "doc_id": "SPEC-033",
                "revision_id": "rev-A",
                "doc_lineage_id": "lin-concrete",
                "effective_from": "2026-01-10",
                "approval_status": "superseded",
            },
            files={
                "file": (
                    "spec033.docx",
                    _docx_spec_bytes(),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                )
            },
        )
        assert up_docx.status_code == 200
        assert up_docx.json()["doc_metadata"]["source_format"] == "docx"

        # Immutability check: overwriting approved/superseded doc_id must return 409 Conflict
        immut_res = client.post(
            "/v1/evidence/collections/pack_2026/documents",
            headers=hdr_a_member,
            json={
                "project_id": "proj_alpha",
                "doc_id": "SPEC-033",
                "content": "Attempted overwrite",
                "approval_status": "approved",
            },
        )
        assert immut_res.status_code == 409

        # Superseding XLSX change request
        up_xlsx = client.post(
            "/v1/evidence/collections/pack_2026/documents/upload",
            headers=hdr_a_member,
            data={
                "project_id": "proj_alpha",
                "doc_id": "CR-014",
                "revision_id": "rev-B",
                "doc_lineage_id": "lin-concrete",
                "effective_from": "2026-04-01",
                "approval_status": "approved",
                "supersedes_doc_id": "SPEC-033",
            },
            files={
                "file": (
                    "cr014.xlsx",
                    _xlsx_revision_bytes(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert up_xlsx.status_code == 200
        assert up_xlsx.json()["doc_metadata"]["source_format"] == "xlsx"

        # Multi-page PDF (120 mm insulation on page 2)
        up_pdf = client.post(
            "/v1/evidence/collections/pack_2026/documents/upload",
            headers=hdr_a_member,
            data={
                "project_id": "proj_alpha",
                "doc_id": "SPEC-072-PDF",
                "revision_id": "rev-1",
                "effective_from": "2026-02-01",
                "approval_status": "approved",
            },
            files={"file": ("roof.pdf", _multipage_pdf_insulation_bytes(), "application/pdf")},
        )
        assert up_pdf.status_code == 200
        assert up_pdf.json()["doc_metadata"]["pages"] == 2

        # Conflicting active spec (0.10 m vs 120 mm -> GENUINE_CONTRADICTION)
        conf_doc = client.post(
            "/v1/evidence/collections/pack_2026/documents",
            headers=hdr_a_member,
            json={
                "project_id": "proj_alpha",
                "doc_id": "MEP-401",
                "revision_id": "rev-1",
                "effective_from": "2026-02-15",
                "approval_status": "approved",
                "content": (
                    "# Mechanical Load Calculation\n"
                    "## Roof Insulation Assembly\n"
                    "Roof thermal insulation thickness is 0.10 m.\n"
                ),
            },
        )
        assert conf_doc.status_code == 200

        # List collections & documents
        cols_list = client.get("/v1/evidence/collections", headers=hdr_a_member)
        assert cols_list.status_code == 200
        assert any(
            c["collection_id"] == "pack_2026" and c["document_count"] == 4
            for c in cols_list.json()["collections"]
        )

        docs_list = client.get(
            "/v1/evidence/collections/pack_2026/documents?project_id=proj_alpha&include_superseded=false",
            headers=hdr_a_member,
        )
        assert docs_list.status_code == 200
        listed_ids = {d["doc_id"] for d in docs_list.json()["documents"]}
        assert listed_ids == {"CR-014", "SPEC-072-PDF", "MEP-401"}

        # 3. Hydrated LOCAL query on multi-page PDF checks exact page_number == 2 & clause_ref == "4.2"
        q_pdf = client.post(
            "/v1/evidence/collections/pack_2026/query",
            headers=hdr_a_member,
            json={
                "project_id": "proj_alpha",
                "query": "What is roof thermal insulation thickness in SPEC-072-PDF?",
                "mode": "local",
                "use_transducer": False,
            },
        )
        assert q_pdf.status_code == 200
        pdf_payload = q_pdf.json()
        assert pdf_payload["abstained"] is False
        assert pdf_payload["metrics"]["llm_tokens_used"] == 0
        assert pdf_payload["provider_used"] == "pure-hcir"
        pdf_items = [it for it in pdf_payload["evidence"] if it["doc_id"] == "SPEC-072-PDF"]
        assert pdf_items
        assert pdf_items[0]["page_number"] == 2
        assert pdf_items[0]["clause_ref"] == "4.2"
        assert "120 mm" in pdf_items[0]["excerpt"]

        # 4. Abstention on off-topic query
        q_abs = client.post(
            "/v1/evidence/collections/pack_2026/query",
            headers=hdr_a_member,
            json={
                "project_id": "proj_alpha",
                "query": "What is the Jupiter orbital eccentricity measurement?",
                "mode": "local",
            },
        )
        assert q_abs.status_code == 200
        assert q_abs.json()["abstained"] is True
        assert q_abs.json()["evidence"] == []
        assert q_abs.json()["confidence"] == 0.0

        # 5. GLOBAL_AUDIT detects 120 mm vs 0.10 m GENUINE_CONTRADICTION, and AcceptanceTolerancePolicy
        #    with abs_tol >= 0.025 m reconciles it cleanly when requested
        q_audit = client.post(
            "/v1/evidence/collections/pack_2026/query",
            headers=hdr_a_member,
            json={
                "project_id": "proj_alpha",
                "query": "Audit roof thermal insulation thickness conflicts",
                "mode": "global_audit",
            },
        )
        assert q_audit.status_code == 200
        audit_data = q_audit.json()
        genuine = [
            c for c in audit_data["conflicts"] if c["conflict_class"] == "genuine_contradiction"
        ]
        assert len(genuine) == 1
        target_cf = genuine[0]
        assert {target_cf["doc_a"], target_cf["doc_b"]} == {"SPEC-072-PDF", "MEP-401"}

        q_audit_tol = client.post(
            "/v1/evidence/collections/pack_2026/query",
            headers=hdr_a_member,
            json={
                "project_id": "proj_alpha",
                "query": "Audit roof thermal insulation thickness conflicts",
                "mode": "global_audit",
                "tolerance_policy": {"per_unit_abs_tol": {"m": 0.025}},
            },
        )
        assert q_audit_tol.status_code == 200
        assert not [
            c
            for c in q_audit_tol.json()["conflicts"]
            if c["conflict_class"] == "genuine_contradiction"
        ]

        # GET /conflicts filter endpoint
        cf_res = client.get(
            "/v1/evidence/collections/pack_2026/conflicts?project_id=proj_alpha&conflict_class=genuine_contradiction",
            headers=hdr_a_member,
        )
        assert cf_res.status_code == 200
        assert cf_res.json()["count"] == 1

        # 6. Conflict escalation -> ADR 010 /v1/interventions flow + RBAC check
        cf_id = target_cf["conflict_id"]
        guest_esc = client.post(
            f"/v1/evidence/conflicts/{cf_id}/escalate",
            headers=hdr_a_guest,
            json={"reason": "Guest cannot escalate"},
        )
        assert guest_esc.status_code == 403

        esc_res = client.post(
            f"/v1/evidence/conflicts/{cf_id}/escalate",
            headers=hdr_a_member,
            json={"reason": "Structural vs MEP roof insulation mismatch needs sign-off"},
        )
        assert esc_res.status_code == 200
        intv_id = esc_res.json()["intervention_id"]
        assert esc_res.json()["status"] == "pending"

        # Visible in /v1/interventions and resolvable by admin
        intv_list = client.get("/v1/interventions?status=pending", headers=hdr_a_admin)
        assert intv_list.status_code == 200
        assert any(it["intervention_id"] == intv_id for it in intv_list.json()["interventions"])

        res_intv = client.post(
            f"/v1/interventions/{intv_id}/resolve",
            headers=hdr_a_admin,
            json={"decision": "approve", "comment": "Standardize on 120 mm"},
        )
        assert res_intv.status_code == 200
        assert res_intv.json()["intervention"]["status"] == "approved"

        # 7. Deterministic execution replay & cross-tenant isolation
        exec_id = audit_data["execution_id"]
        replay_res = client.get(f"/v1/evidence/executions/{exec_id}", headers=hdr_a_member)
        assert replay_res.status_code == 200
        assert replay_res.json()["execution_id"] == exec_id
        assert replay_res.json()["metrics"]["llm_tokens_used"] == 0

        cross_tenant_exec = client.get(f"/v1/evidence/executions/{exec_id}", headers=hdr_b_admin)
        assert cross_tenant_exec.status_code == 404
        cross_tenant_esc = client.post(
            f"/v1/evidence/conflicts/{cf_id}/escalate",
            headers=hdr_b_admin,
            json={"reason": "Cross-tenant escalation attempt"},
        )
        assert cross_tenant_esc.status_code == 404
    finally:
        registry.clear()
        if prev_reg is not None:
            _state["cognitive_registry"] = prev_reg
        else:
            _state.pop("cognitive_registry", None)
        if prev_sys is not None:
            _state["cognitive_system"] = prev_sys
        if prev_lio is not None:
            _state["large_io_service"] = prev_lio

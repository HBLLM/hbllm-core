"""Tests for plugins/hbllm_evidence_aec (CSI classification, precedence, tolerances & pilot)."""

from __future__ import annotations

import asyncio

from hbllm.serving.large_io_service import LargeIOService
from plugins.hbllm_evidence_aec import (
    aec_tolerance_policy,
    classify_csi_division,
    load_aec_pilot_into_service,
    recommend_governing_document,
    render_aec_audit_report,
)


def test_aec_csi_classification_precedence_and_tolerances() -> None:
    csi_conc = classify_csi_division("SPEC-033000-RevA", "concrete strength 35 MPa")
    assert csi_conc["division"] == "03 - Concrete"
    assert csi_conc["discipline"] == "Structural"

    csi_ins = classify_csi_division("SPEC-072100", "roof insulation")
    assert csi_ins["division"] == "07 - Thermal & Moisture Protection"

    assert recommend_governing_document("SPEC-033000-RevA", "CR-014-Approved") == "CR-014-Approved"
    assert (
        recommend_governing_document("DWG-S102-Schedule", "RFI-088-Approved") == "RFI-088-Approved"
    )
    assert recommend_governing_document("CONTRACT-GC-01", "CR-014-Approved") == "CONTRACT-GC-01"

    strict = aec_tolerance_policy(strict=True)
    field = aec_tolerance_policy(strict=False)
    assert strict.tolerances_for("m") == (1e-6, 0.0)
    assert field.tolerances_for("m") == (1e-6, 0.002)
    assert field.tolerances_for("Pa") == (1e-6, 500_000.0)


def test_aec_pilot_load_and_audit_report_via_large_io_service() -> None:
    svc = LargeIOService(rehydrate_on_boot=False)
    try:
        summary = load_aec_pilot_into_service(svc, tenant_id="tenant_aec_pack")
        assert summary["documents_loaded"] == 8

        resp = asyncio.run(
            svc.query_collection(
                tenant_id="tenant_aec_pack",
                project_id="aec_alpha",
                collection_id="aec_project_pilot_v1",
                query="Audit all active technical conflicts across specifications and schedules",
                mode="global_audit",
            )
        )
        assert resp["metrics"]["llm_tokens_used"] == 0
        assert resp["conflicts"]
        report = render_aec_audit_report(resp)
        assert "# Engineering & Construction Evidence Audit Report" in report
        assert resp["execution_id"] in report
        assert "CR-014-Approved" in report
    finally:
        svc.close()

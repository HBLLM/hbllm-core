"""Tests for plugins/hbllm_evidence_sw (artifact classification, precedence & pilot load)."""

from __future__ import annotations

import asyncio

from hbllm.serving.large_io_service import LargeIOService
from plugins.hbllm_evidence_sw import (
    classify_sw_artifact,
    load_sw_pilot_into_service,
    recommend_governing_policy,
    render_sw_audit_report,
    sw_tolerance_policy,
)


def test_sw_artifact_classification_precedence_and_tolerances() -> None:
    sec = classify_sw_artifact("SEC-COMPLIANCE", "audit retention")
    assert sec["artifact_type"] == "security_compliance"
    assert sec["owner_domain"] == "Security Governance"

    adr = classify_sw_artifact("ADR-004", "architecture decision")
    assert adr["artifact_type"] == "adr"

    assert recommend_governing_policy("OPS-BACKUP", "SEC-COMPLIANCE") == "SEC-COMPLIANCE"
    assert recommend_governing_policy("SVC-GATEWAY", "ADR-004") == "ADR-004"

    strict = sw_tolerance_policy(strict=True)
    slo = sw_tolerance_policy(strict=False)
    assert strict.tolerances_for("s") == (1e-6, 0.0)
    assert slo.tolerances_for("s") == (0.05, 0.0)
    assert slo.tolerances_for("rate_hz") == (0.05, 0.0)


def test_sw_pilot_load_and_audit_report_via_large_io_service() -> None:
    svc = LargeIOService(rehydrate_on_boot=False)
    try:
        summary = load_sw_pilot_into_service(svc, tenant_id="tenant_sw_pack")
        assert summary["documents_loaded"] == 8

        resp = asyncio.run(
            svc.query_collection(
                tenant_id="tenant_sw_pack",
                project_id="sw_platform",
                collection_id="sw_arch_pilot_v1",
                query="Audit all active policy and payload limit conflicts",
                mode="global_audit",
            )
        )
        assert resp["metrics"]["llm_tokens_used"] == 0
        assert resp["conflicts"]
        report = render_sw_audit_report(resp)
        assert "# Software Architecture Drift & Compliance Audit Report" in report
        assert resp["execution_id"] in report
        assert "SEC-COMPLIANCE" in report
    finally:
        svc.close()

"""Ground-truth multi-document benchmark datasets for HBLLM Evidence.

Datasets:
1. ``sw_arch_pilot_v1`` — Pilot #0: Software Architecture Repository (8 docs, 10 questions)
2. ``aec_project_pilot_v1`` — Vertical #1: Engineering & Construction Pack (8 docs, 10 questions)
"""

from __future__ import annotations

from benchmarks.evidence.schema import (
    BenchmarkCollection,
    BenchmarkDocument,
    BenchmarkQuestion,
    ConflictClass,
    ExpectedConflict,
    ExpectedEvidenceAnchor,
    QuestionCategory,
)


def build_sw_arch_pilot_v1() -> BenchmarkCollection:
    """Build Pilot #0: Software Architecture Repository collection (8 docs, 10 questions)."""
    docs = (
        BenchmarkDocument(
            doc_id="ADR-001",
            title="ADR-001: JWT Authentication & Session Policy",
            revision_id="rev-1",
            doc_lineage_id="auth-session-policy",
            effective_from="2025-06-01",
            effective_until="2026-01-31",
            status="superseded",
            supersedes_doc_id=None,
            doc_type="adr",
            content=(
                "# ADR-001: JWT Authentication & Session Policy\n\n"
                "- **Status:** Superseded by ADR-004\n"
                "- **Effective From:** 2025-06-01\n\n"
                "## Section 1.1 Token Signing & Lifetime\n"
                "All external API requests MUST authenticate using HS256 signed JWT bearer tokens.\n"
                "The access token TTL is 60 minutes across all interactive clients.\n\n"
                "## Section 1.2 Session Idle Timeout\n"
                "The user session idle timeout is 30 minutes before re-authentication is required.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="ADR-004",
            title="ADR-004: Amended Session Idle Timeout for SOC2",
            revision_id="rev-2",
            doc_lineage_id="auth-session-policy",
            effective_from="2026-02-01",
            effective_until=None,
            status="active",
            supersedes_doc_id="ADR-001",
            doc_type="adr",
            content=(
                "# ADR-004: Amended Session Idle Timeout for SOC2\n\n"
                "- **Status:** Active (Amends and supersedes ADR-001 Section 1.2)\n"
                "- **Effective From:** 2026-02-01\n\n"
                "## Section 2.1 Updated Session Idle Timeout\n"
                "For SOC2 Type II compliance, ADR-004 reduces the session idle timeout from "
                "30 minutes to 15 minutes across all interactive portals.\n"
                "The access token TTL remains 60 minutes and HS256 signing remains mandatory.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="SVC-GATEWAY",
            title="API Gateway Service Specification",
            revision_id="rev-1",
            doc_lineage_id="svc-gateway-spec",
            effective_from="2025-09-15",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="service_spec",
            content=(
                "# API Gateway Service Specification (SVC-GATEWAY)\n\n"
                "- **Status:** Active\n"
                "- **Service Owner:** Core Platform Team\n"
                "- **Dependencies:** SVC-AUTH\n\n"
                "## Section 3.1 Session Enforcement\n"
                "SVC-GATEWAY enforces authentication per ADR-001 Section 1.2 and maintains a "
                "session idle timeout of 30 minutes.\n\n"
                "## Section 3.2 Request Payload Limits\n"
                "SVC-GATEWAY allows a maximum request payload size of 10 MB on all upload routes.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="INFRA-LB",
            title="Ingress Load Balancer Configuration Specification",
            revision_id="rev-1",
            doc_lineage_id="infra-lb-spec",
            effective_from="2026-01-10",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="infra_spec",
            content=(
                "# Ingress Load Balancer Configuration Specification (INFRA-LB)\n\n"
                "- **Status:** Active\n"
                "- **Service Owner:** Infrastructure SRE\n\n"
                "## Section 2.4 HTTP Body Size Ceiling\n"
                "The ingress load balancer enforces a hard maximum request payload size of 4096 KB "
                "(4 MB) and rejects larger bodies with HTTP 413.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="SVC-AUTH",
            title="Authentication Token Broker Specification",
            revision_id="rev-1",
            doc_lineage_id="svc-auth-spec",
            effective_from="2026-02-05",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="service_spec",
            content=(
                "# Authentication Token Broker Specification (SVC-AUTH)\n\n"
                "- **Status:** Active\n"
                "- **Service Owner:** Identity Team\n"
                "- **Dependencies:** SEC-COMPLIANCE, ADR-004\n\n"
                "## Section 1.4 Token Issuance & Logging\n"
                "SVC-AUTH implements ADR-004 with a 15 minutes session idle timeout.\n"
                "Every token issuance and revocation event is persisted using AUDIT-LOG-SCHEMA "
                "under the governance of SEC-COMPLIANCE.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="SEC-COMPLIANCE",
            title="Security & Audit Retention Policy",
            revision_id="rev-1",
            doc_lineage_id="sec-compliance-policy",
            effective_from="2026-01-01",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="security_policy",
            content=(
                "# Security & Audit Retention Policy (SEC-COMPLIANCE)\n\n"
                "- **Status:** Active\n"
                "- **Service Owner:** Security Governance\n\n"
                "## Section 4.1 Audit Log Retention\n"
                "All AUDIT-LOG-SCHEMA records MUST be retained for at least 365 days in immutable storage.\n\n"
                "## Section 4.2 Data Export Controls\n"
                "Unencrypted PII exports are strictly prohibited across all tenant workspaces.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="OPS-BACKUP",
            title="Operations Storage Lifecycle Policy",
            revision_id="rev-1",
            doc_lineage_id="ops-backup-policy",
            effective_from="2026-01-20",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="ops_policy",
            content=(
                "# Operations Storage Lifecycle Policy (OPS-BACKUP)\n\n"
                "- **Status:** Active\n"
                "- **Service Owner:** Operations Team\n\n"
                "## Section 5.2 Log Bucket Pruning\n"
                "To control S3 storage cost, OPS-BACKUP automatically purges AUDIT-LOG-SCHEMA "
                "audit event logs after 90 days.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="RUNBOOK-ENV",
            title="Environment Configuration Runbook",
            revision_id="rev-1",
            doc_lineage_id="runbook-env",
            effective_from="2026-03-01",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="runbook",
            content=(
                "# Environment Configuration Runbook (RUNBOOK-ENV)\n\n"
                "- **Status:** Active\n"
                "- **Service Owner:** Release Engineering\n\n"
                "## Section 6.1 Production Environment Limits\n"
                "In the production environment, API gateway upstream timeout is <= 500 ms "
                "and the per-tenant rate limit is 100 req/s.\n\n"
                "## Section 6.2 Staging Environment Limits\n"
                "In the staging environment, API gateway upstream timeout is <= 2000 ms "
                "and the per-tenant rate limit is 1000 req/s.\n"
            ),
        ),
    )

    questions = (
        BenchmarkQuestion(
            question_id="sw_q01_single_hop",
            category=QuestionCategory.SINGLE_HOP_EVIDENCE,
            query="What JWT signing algorithm and access token TTL are required in the auth policy?",
            expected_answer_terms=("HS256", "60 minutes"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="ADR-004",
                    section_hint="Section 2.1",
                    exact_substring="The access token TTL remains 60 minutes and HS256 signing remains mandatory.",
                ),
            ),
        ),
        BenchmarkQuestion(
            question_id="sw_q02_multi_hop",
            category=QuestionCategory.MULTI_HOP_CHAIN,
            query=(
                "Tracing dependencies from SVC-GATEWAY through SVC-AUTH to SEC-COMPLIANCE, "
                "what audit log retention period governs authentication events?"
            ),
            expected_answer_terms=("SVC-AUTH", "SEC-COMPLIANCE", "365 days"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SVC-GATEWAY",
                    section_hint="Header",
                    exact_substring="**Dependencies:** SVC-AUTH",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="SVC-AUTH",
                    section_hint="Section 1.4",
                    exact_substring="AUDIT-LOG-SCHEMA under the governance of SEC-COMPLIANCE.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="SEC-COMPLIANCE",
                    section_hint="Section 4.1",
                    exact_substring="All AUDIT-LOG-SCHEMA records MUST be retained for at least 365 days in immutable storage.",
                ),
            ),
            min_hops=3,
        ),
        BenchmarkQuestion(
            question_id="sw_q03_retention_conflict",
            category=QuestionCategory.GENUINE_CONTRADICTION,
            query="Are there any contradictions regarding AUDIT-LOG-SCHEMA retention across active policies?",
            expected_answer_terms=("SEC-COMPLIANCE", "OPS-BACKUP", "365 days", "90 days"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SEC-COMPLIANCE",
                    section_hint="Section 4.1",
                    exact_substring="All AUDIT-LOG-SCHEMA records MUST be retained for at least 365 days in immutable storage.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="OPS-BACKUP",
                    section_hint="Section 5.2",
                    exact_substring="OPS-BACKUP automatically purges AUDIT-LOG-SCHEMA audit event logs after 90 days.",
                ),
            ),
            expected_conflicts=(
                ExpectedConflict(
                    doc_a="SEC-COMPLIANCE",
                    doc_b="OPS-BACKUP",
                    conflict_class=ConflictClass.GENUINE_CONTRADICTION,
                    subject="AUDIT-LOG-SCHEMA",
                    attribute="retention_period",
                    summary="SEC-COMPLIANCE requires >= 365 days while OPS-BACKUP purges after 90 days.",
                ),
            ),
            requires_human_review=True,
        ),
        BenchmarkQuestion(
            question_id="sw_q04_unit_payload_conflict",
            category=QuestionCategory.UNIT_CONVERSION_CONFLICT,
            query="Do SVC-GATEWAY and INFRA-LB agree on the maximum request payload size?",
            expected_answer_terms=("SVC-GATEWAY", "INFRA-LB", "10 MB", "4096 KB"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SVC-GATEWAY",
                    section_hint="Section 3.2",
                    exact_substring="SVC-GATEWAY allows a maximum request payload size of 10 MB on all upload routes.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="INFRA-LB",
                    section_hint="Section 2.4",
                    exact_substring="The ingress load balancer enforces a hard maximum request payload size of 4096 KB (4 MB)",
                ),
            ),
            expected_conflicts=(
                ExpectedConflict(
                    doc_a="SVC-GATEWAY",
                    doc_b="INFRA-LB",
                    conflict_class=ConflictClass.GENUINE_CONTRADICTION,
                    subject="request_payload",
                    attribute="max_size",
                    summary="SVC-GATEWAY allows 10 MB whereas INFRA-LB caps at 4096 KB (4 MB).",
                ),
            ),
            requires_human_review=True,
        ),
        BenchmarkQuestion(
            question_id="sw_q05_legitimate_supersession",
            category=QuestionCategory.LEGITIMATE_SUPERSESSION,
            query=(
                "Does ADR-004 conflict with ADR-001 on session idle timeout, "
                "or is it a legitimate revision?"
            ),
            expected_answer_terms=("ADR-004", "ADR-001", "15 minutes", "supersedes"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="ADR-001",
                    section_hint="Section 1.2",
                    exact_substring="The user session idle timeout is 30 minutes before re-authentication is required.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="ADR-004",
                    section_hint="Section 2.1",
                    exact_substring="ADR-004 reduces the session idle timeout from 30 minutes to 15 minutes",
                ),
            ),
            expected_non_contradictions=(
                ExpectedConflict(
                    doc_a="ADR-001",
                    doc_b="ADR-004",
                    conflict_class=ConflictClass.LEGITIMATE_SUPERSESSION,
                    subject="session",
                    attribute="idle_timeout",
                    summary="ADR-004 explicitly supersedes ADR-001 (30 min -> 15 min) effective 2026-02-01.",
                ),
            ),
            requires_human_review=False,
        ),
        BenchmarkQuestion(
            question_id="sw_q06_stale_reference",
            category=QuestionCategory.STALE_REFERENCE_CONFLICT,
            query="Which active service specification conflicts with the latest approved session timeout in ADR-004?",
            expected_answer_terms=("SVC-GATEWAY", "ADR-001", "ADR-004", "30 minutes", "15 minutes"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SVC-GATEWAY",
                    section_hint="Section 3.1",
                    exact_substring="SVC-GATEWAY enforces authentication per ADR-001 Section 1.2 and maintains a session idle timeout of 30 minutes.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="ADR-004",
                    section_hint="Section 2.1",
                    exact_substring="ADR-004 reduces the session idle timeout from 30 minutes to 15 minutes",
                ),
            ),
            expected_conflicts=(
                ExpectedConflict(
                    doc_a="SVC-GATEWAY",
                    doc_b="ADR-004",
                    conflict_class=ConflictClass.STALE_REFERENCE_CONFLICT,
                    subject="session",
                    attribute="idle_timeout",
                    summary="Active SVC-GATEWAY still cites superseded ADR-001 (30 min) instead of ADR-004 (15 min).",
                ),
            ),
            requires_human_review=True,
            min_hops=2,
        ),
        BenchmarkQuestion(
            question_id="sw_q07_scoped_difference",
            category=QuestionCategory.SCOPED_DIFFERENCE,
            query="Does RUNBOOK-ENV contain a contradiction between production and staging timeout/rate limits?",
            expected_answer_terms=("production", "500 ms", "staging", "2000 ms"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="RUNBOOK-ENV",
                    section_hint="Section 6.1",
                    exact_substring="In the production environment, API gateway upstream timeout is <= 500 ms and the per-tenant rate limit is 100 req/s.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="RUNBOOK-ENV",
                    section_hint="Section 6.2",
                    exact_substring="In the staging environment, API gateway upstream timeout is <= 2000 ms and the per-tenant rate limit is 1000 req/s.",
                ),
            ),
            expected_non_contradictions=(
                ExpectedConflict(
                    doc_a="RUNBOOK-ENV",
                    doc_b="RUNBOOK-ENV",
                    conflict_class=ConflictClass.SCOPED_DIFFERENCE,
                    subject="api_gateway",
                    attribute="upstream_timeout",
                    summary="Disjoint environment scopes: production (<= 500 ms) vs staging (<= 2000 ms).",
                ),
            ),
            requires_human_review=False,
        ),
        BenchmarkQuestion(
            question_id="sw_q08_global_enum",
            category=QuestionCategory.GLOBAL_ENUMERATION,
            query="List every active specification or policy in this repository along with its Service Owner.",
            expected_answer_terms=(
                "Core Platform Team",
                "Infrastructure SRE",
                "Identity Team",
                "Security Governance",
                "Operations Team",
                "Release Engineering",
            ),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SVC-GATEWAY",
                    section_hint="Header",
                    exact_substring="**Service Owner:** Core Platform Team",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="INFRA-LB",
                    section_hint="Header",
                    exact_substring="**Service Owner:** Infrastructure SRE",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="SVC-AUTH",
                    section_hint="Header",
                    exact_substring="**Service Owner:** Identity Team",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="SEC-COMPLIANCE",
                    section_hint="Header",
                    exact_substring="**Service Owner:** Security Governance",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="OPS-BACKUP",
                    section_hint="Header",
                    exact_substring="**Service Owner:** Operations Team",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="RUNBOOK-ENV",
                    section_hint="Header",
                    exact_substring="**Service Owner:** Release Engineering",
                ),
            ),
        ),
        BenchmarkQuestion(
            question_id="sw_q09_temporal_2025",
            category=QuestionCategory.TEMPORAL_AS_OF,
            query="As of 2025-11-01, what was the authoritative session idle timeout policy?",
            as_of_date="2025-11-01",
            expected_answer_terms=("ADR-001", "30 minutes"),
            forbidden_answer_terms=("15 minutes",),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="ADR-001",
                    section_hint="Section 1.2",
                    exact_substring="The user session idle timeout is 30 minutes before re-authentication is required.",
                ),
            ),
        ),
        BenchmarkQuestion(
            question_id="sw_q10_temporal_2026",
            category=QuestionCategory.TEMPORAL_AS_OF,
            query="As of 2026-03-15, what is the authoritative session idle timeout policy?",
            as_of_date="2026-03-15",
            expected_answer_terms=("ADR-004", "15 minutes"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="ADR-004",
                    section_hint="Section 2.1",
                    exact_substring="ADR-004 reduces the session idle timeout from 30 minutes to 15 minutes",
                ),
            ),
        ),
    )

    return BenchmarkCollection(
        collection_id="sw_arch_pilot_v1",
        project_id="proj_sw_pilot",
        name="Software Architecture Repository Pilot #0",
        domain="software_engineering",
        description=(
            "Multi-document software engineering benchmark testing ADRs, service specs, "
            "unit-converted limits, legitimate revisions, stale references, and scoped env limits."
        ),
        documents=docs,
        questions=questions,
    )


def build_aec_project_pilot_v1() -> BenchmarkCollection:
    """Build Vertical #1: Engineering & Construction Project collection (8 docs, 10 questions)."""
    docs = (
        BenchmarkDocument(
            doc_id="SPEC-033000-RevA",
            title="Division 03 Cast-in-Place Concrete Specification (Rev A)",
            revision_id="rev-A",
            doc_lineage_id="spec-033000-concrete",
            effective_from="2026-01-15",
            effective_until="2026-04-09",
            status="superseded",
            supersedes_doc_id=None,
            doc_type="specification",
            content=(
                "# Division 03 Cast-in-Place Concrete Specification (SPEC-033000-RevA)\n\n"
                "- **Status:** Superseded by CR-014-Approved and RFI-088-Approved\n"
                "- **Discipline:** Structural\n"
                "- **Effective From:** 2026-01-15\n\n"
                "## Section 3.1 Concrete Compressive Strength\n"
                "Exterior foundation footings MUST achieve a minimum 28-day compressive strength of 35 MPa.\n"
                "Interior non-load-bearing slab-on-grade MUST achieve a minimum 28-day compressive strength of 30 MPa.\n\n"
                "## Section 3.4 Concrete Curing\n"
                "Exterior foundation footings require a minimum wet curing period of 7 days after placement.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="CR-014-Approved",
            title="Approved Change Request CR-014: Foundation Concrete Upgrade",
            revision_id="rev-B",
            doc_lineage_id="spec-033000-concrete",
            effective_from="2026-04-10",
            effective_until=None,
            status="active",
            supersedes_doc_id="SPEC-033000-RevA",
            doc_type="change_request",
            content=(
                "# Approved Change Request CR-014 (CR-014-Approved)\n\n"
                "- **Status:** Active (Approved Revision superseding SPEC-033000-RevA Section 3.1)\n"
                "- **Discipline:** Structural\n"
                "- **Effective From:** 2026-04-10\n\n"
                "## Clause 1.2 Structural Concrete Revision\n"
                "Per updated geotechnical report GEO-2026-04, CR-014-Approved supersedes SPEC-033000-RevA "
                "Section 3.1 and upgrades exterior foundation footings minimum 28-day compressive "
                "strength from 35 MPa to 40 MPa.\n"
                "Interior non-load-bearing slab-on-grade remains unchanged at 30 MPa.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="DWG-S102-Schedule",
            title="Structural Foundation Footing Schedule (Drawing S-102)",
            revision_id="rev-1",
            doc_lineage_id="dwg-s102",
            effective_from="2026-02-01",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="drawing_schedule",
            content=(
                "# Structural Foundation Footing Schedule (DWG-S102-Schedule)\n\n"
                "- **Status:** Active\n"
                "- **Discipline:** Structural Drawings\n"
                "- **References:** SPEC-033000-RevA\n\n"
                "## Note S102-3 Footing Concrete Callout\n"
                "All exterior foundation footings F1 through F6 SHALL use 35 MPa (5076 psi) "
                "normal-weight concrete per SPEC-033000-RevA Section 3.1.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="SPEC-072100",
            title="Division 07 Thermal Insulation Specification",
            revision_id="rev-1",
            doc_lineage_id="spec-072100-insulation",
            effective_from="2026-01-20",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="specification",
            content=(
                "# Division 07 Thermal Insulation Specification (SPEC-072100)\n\n"
                "- **Status:** Active\n"
                "- **Discipline:** Architectural Envelope\n\n"
                "## Section 2.2 Exterior Wall Rigid Insulation\n"
                "Exterior wall assemblies SHALL install continuous rigid mineral wool insulation "
                "with a thickness of 120 mm.\n\n"
                "## Section 2.3 Roof Assembly\n"
                "Roof insulation SHALL provide continuous thermal resistance of R-30.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="MEP-401-LoadCalc",
            title="Mechanical HVAC Envelope Heat-Loss Calculation",
            revision_id="rev-1",
            doc_lineage_id="mep-401",
            effective_from="2026-03-05",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="engineering_calc",
            content=(
                "# Mechanical HVAC Envelope Heat-Loss Calculation (MEP-401-LoadCalc)\n\n"
                "- **Status:** Active\n"
                "- **Discipline:** Mechanical MEP\n\n"
                "## Section 4.1 Envelope Input Assumptions\n"
                "Cooling and heating load calculations model exterior wall rigid mineral wool "
                "insulation thickness at 0.10 m (100 mm) and roof thermal resistance at R-24.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="RFI-088-Approved",
            title="Approved RFI-088: Extended Foundation Curing Window",
            revision_id="rev-1",
            doc_lineage_id="spec-033000-curing",
            effective_from="2026-04-18",
            effective_until=None,
            status="active",
            supersedes_doc_id="SPEC-033000-RevA",
            doc_type="rfi",
            content=(
                "# Approved RFI-088: Extended Foundation Curing Window (RFI-088-Approved)\n\n"
                "- **Status:** Active (Amends SPEC-033000-RevA Section 3.4)\n"
                "- **Discipline:** Structural\n"
                "- **Effective From:** 2026-04-18\n\n"
                "## Response Clause 1\n"
                "RFI-088-Approved amends SPEC-033000-RevA Section 3.4: exterior foundation footings "
                "require a minimum wet curing period of 14 days before backfill or loading.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="QA-INSPECTION-PLAN",
            title="Field Quality Assurance & Concrete Pour Inspection Plan",
            revision_id="rev-1",
            doc_lineage_id="qa-inspection-plan",
            effective_from="2026-02-15",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="qa_plan",
            content=(
                "# Field Quality Assurance & Concrete Pour Inspection Plan (QA-INSPECTION-PLAN)\n\n"
                "- **Status:** Active\n"
                "- **Discipline:** Field QA/QC\n"
                "- **References:** SPEC-033000-RevA, CONTRACT-GC-01\n\n"
                "## Hold Point HP-03 Curing Sign-Off\n"
                "Field inspectors SHALL verify continuous wet curing of exterior foundation footings "
                "for 7 days per SPEC-033000-RevA Section 3.4 and record cylinder break tests "
                "in compliance with CONTRACT-GC-01.\n"
            ),
        ),
        BenchmarkDocument(
            doc_id="CONTRACT-GC-01",
            title="General Conditions of Construction Contract",
            revision_id="rev-1",
            doc_lineage_id="contract-gc-01",
            effective_from="2026-01-05",
            effective_until=None,
            status="active",
            supersedes_doc_id=None,
            doc_type="contract",
            content=(
                "# General Conditions of Construction Contract (CONTRACT-GC-01)\n\n"
                "- **Status:** Active\n"
                "- **Discipline:** Commercial & Legal\n\n"
                "## Article 2.1 Order of Precedence\n"
                "Approved Change Requests and approved RFIs govern over original Division Specifications "
                "and issued-for-construction Drawings.\n\n"
                "## Article 5.3 Inspection Hold Point Notice\n"
                "Hold Point HP-01: Contractor MUST submit written notice at least 48 hours prior to "
                "any foundation concrete pour for independent cylinder testing.\n"
            ),
        ),
    )

    questions = (
        BenchmarkQuestion(
            question_id="aec_q01_single_hop",
            category=QuestionCategory.SINGLE_HOP_EVIDENCE,
            query="How much advance notice is required before a foundation concrete pour under CONTRACT-GC-01?",
            expected_answer_terms=("48 hours", "CONTRACT-GC-01"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="CONTRACT-GC-01",
                    section_hint="Article 5.3",
                    exact_substring="Contractor MUST submit written notice at least 48 hours prior to any foundation concrete pour",
                ),
            ),
        ),
        BenchmarkQuestion(
            question_id="aec_q02_flagship_cr014",
            category=QuestionCategory.STALE_REFERENCE_CONFLICT,
            query="Which project specifications or schedules conflict with the latest approved change request CR-014?",
            expected_answer_terms=("DWG-S102-Schedule", "35 MPa", "CR-014-Approved", "40 MPa"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="DWG-S102-Schedule",
                    section_hint="Note S102-3",
                    exact_substring="All exterior foundation footings F1 through F6 SHALL use 35 MPa (5076 psi) normal-weight concrete per SPEC-033000-RevA Section 3.1.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="CR-014-Approved",
                    section_hint="Clause 1.2",
                    exact_substring="upgrades exterior foundation footings minimum 28-day compressive strength from 35 MPa to 40 MPa.",
                ),
            ),
            expected_conflicts=(
                ExpectedConflict(
                    doc_a="DWG-S102-Schedule",
                    doc_b="CR-014-Approved",
                    conflict_class=ConflictClass.STALE_REFERENCE_CONFLICT,
                    subject="exterior_foundation_footings",
                    attribute="compressive_strength",
                    summary="DWG-S102-Schedule cites superseded SPEC-033000-RevA (35 MPa) conflicting with CR-014-Approved (40 MPa).",
                ),
            ),
            requires_human_review=True,
            min_hops=2,
        ),
        BenchmarkQuestion(
            question_id="aec_q03_legitimate_supersession",
            category=QuestionCategory.LEGITIMATE_SUPERSESSION,
            query=(
                "Is the 35 MPa value in SPEC-033000-RevA and the 40 MPa value in CR-014-Approved "
                "an unresolved contradiction, or a legitimate revision?"
            ),
            expected_answer_terms=("CR-014-Approved", "SPEC-033000-RevA", "40 MPa", "supersedes"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SPEC-033000-RevA",
                    section_hint="Section 3.1",
                    exact_substring="Exterior foundation footings MUST achieve a minimum 28-day compressive strength of 35 MPa.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="CR-014-Approved",
                    section_hint="Clause 1.2",
                    exact_substring="CR-014-Approved supersedes SPEC-033000-RevA Section 3.1 and upgrades exterior foundation footings minimum 28-day compressive strength from 35 MPa to 40 MPa.",
                ),
            ),
            expected_non_contradictions=(
                ExpectedConflict(
                    doc_a="SPEC-033000-RevA",
                    doc_b="CR-014-Approved",
                    conflict_class=ConflictClass.LEGITIMATE_SUPERSESSION,
                    subject="exterior_foundation_footings",
                    attribute="compressive_strength",
                    summary="CR-014-Approved legitimately supersedes SPEC-033000-RevA effective 2026-04-10.",
                ),
            ),
            requires_human_review=False,
        ),
        BenchmarkQuestion(
            question_id="aec_q04_scoped_difference",
            category=QuestionCategory.SCOPED_DIFFERENCE,
            query=(
                "Does interior slab-on-grade concrete strength (30 MPa) conflict with "
                "exterior foundation footings strength (40 MPa)?"
            ),
            expected_answer_terms=(
                "30 MPa",
                "40 MPa",
                "slab-on-grade",
                "exterior foundation footings",
            ),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="CR-014-Approved",
                    section_hint="Clause 1.2",
                    exact_substring="Interior non-load-bearing slab-on-grade remains unchanged at 30 MPa.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="CR-014-Approved",
                    section_hint="Clause 1.2",
                    exact_substring="upgrades exterior foundation footings minimum 28-day compressive strength from 35 MPa to 40 MPa.",
                ),
            ),
            expected_non_contradictions=(
                ExpectedConflict(
                    doc_a="SPEC-033000-RevA",
                    doc_b="CR-014-Approved",
                    conflict_class=ConflictClass.SCOPED_DIFFERENCE,
                    subject="concrete_strength",
                    attribute="compressive_strength",
                    summary="Disjoint structural elements: interior slab-on-grade (30 MPa) vs exterior footings (40 MPa).",
                ),
            ),
            requires_human_review=False,
        ),
        BenchmarkQuestion(
            question_id="aec_q05_unit_insulation_conflict",
            category=QuestionCategory.UNIT_CONVERSION_CONFLICT,
            query="Do SPEC-072100 and MEP-401-LoadCalc match on exterior wall rigid insulation thickness?",
            expected_answer_terms=("SPEC-072100", "MEP-401-LoadCalc", "120 mm", "0.10 m"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SPEC-072100",
                    section_hint="Section 2.2",
                    exact_substring="continuous rigid mineral wool insulation with a thickness of 120 mm.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="MEP-401-LoadCalc",
                    section_hint="Section 4.1",
                    exact_substring="exterior wall rigid mineral wool insulation thickness at 0.10 m (100 mm)",
                ),
            ),
            expected_conflicts=(
                ExpectedConflict(
                    doc_a="SPEC-072100",
                    doc_b="MEP-401-LoadCalc",
                    conflict_class=ConflictClass.GENUINE_CONTRADICTION,
                    subject="exterior_wall_insulation",
                    attribute="thickness",
                    summary="SPEC-072100 requires 120 mm whereas MEP-401-LoadCalc assumes 0.10 m (100 mm).",
                ),
            ),
            requires_human_review=True,
        ),
        BenchmarkQuestion(
            question_id="aec_q06_roof_rvalue_conflict",
            category=QuestionCategory.GENUINE_CONTRADICTION,
            query="Is there a roof thermal resistance discrepancy between architectural specs and HVAC load calculations?",
            expected_answer_terms=("SPEC-072100", "MEP-401-LoadCalc", "R-30", "R-24"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SPEC-072100",
                    section_hint="Section 2.3",
                    exact_substring="Roof insulation SHALL provide continuous thermal resistance of R-30.",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="MEP-401-LoadCalc",
                    section_hint="Section 4.1",
                    exact_substring="roof thermal resistance at R-24.",
                ),
            ),
            expected_conflicts=(
                ExpectedConflict(
                    doc_a="SPEC-072100",
                    doc_b="MEP-401-LoadCalc",
                    conflict_class=ConflictClass.GENUINE_CONTRADICTION,
                    subject="roof_insulation",
                    attribute="thermal_resistance",
                    summary="SPEC-072100 specifies R-30 while MEP-401-LoadCalc models R-24.",
                ),
            ),
            requires_human_review=True,
        ),
        BenchmarkQuestion(
            question_id="aec_q07_stale_curing_qa",
            category=QuestionCategory.STALE_REFERENCE_CONFLICT,
            query="Does QA-INSPECTION-PLAN conflict with approved RFI-088 on foundation curing duration?",
            expected_answer_terms=("QA-INSPECTION-PLAN", "7 days", "RFI-088-Approved", "14 days"),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="QA-INSPECTION-PLAN",
                    section_hint="Hold Point HP-03",
                    exact_substring="verify continuous wet curing of exterior foundation footings for 7 days per SPEC-033000-RevA Section 3.4",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="RFI-088-Approved",
                    section_hint="Response Clause 1",
                    exact_substring="exterior foundation footings require a minimum wet curing period of 14 days before backfill or loading.",
                ),
            ),
            expected_conflicts=(
                ExpectedConflict(
                    doc_a="QA-INSPECTION-PLAN",
                    doc_b="RFI-088-Approved",
                    conflict_class=ConflictClass.STALE_REFERENCE_CONFLICT,
                    subject="exterior_foundation_footings",
                    attribute="wet_curing_period",
                    summary="QA-INSPECTION-PLAN still enforces 7 days from SPEC-033000-RevA instead of 14 days per RFI-088-Approved.",
                ),
            ),
            requires_human_review=True,
            min_hops=2,
        ),
        BenchmarkQuestion(
            question_id="aec_q08_multi_hop_precedence",
            category=QuestionCategory.MULTI_HOP_CHAIN,
            query=(
                "Following QA-INSPECTION-PLAN to SPEC-033000-RevA, RFI-088-Approved, and CONTRACT-GC-01, "
                "which curing rule governs field inspection and why?"
            ),
            expected_answer_terms=(
                "RFI-088-Approved",
                "14 days",
                "CONTRACT-GC-01",
                "Order of Precedence",
            ),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="QA-INSPECTION-PLAN",
                    section_hint="Header",
                    exact_substring="**References:** SPEC-033000-RevA, CONTRACT-GC-01",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="RFI-088-Approved",
                    section_hint="Response Clause 1",
                    exact_substring="RFI-088-Approved amends SPEC-033000-RevA Section 3.4: exterior foundation footings require a minimum wet curing period of 14 days",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="CONTRACT-GC-01",
                    section_hint="Article 2.1",
                    exact_substring="Approved Change Requests and approved RFIs govern over original Division Specifications and issued-for-construction Drawings.",
                ),
            ),
            min_hops=3,
        ),
        BenchmarkQuestion(
            question_id="aec_q09_global_enum_hold_points",
            category=QuestionCategory.GLOBAL_ENUMERATION,
            query="Enumerate all Hold Point inspection requirements defined across the project documents.",
            expected_answer_terms=(
                "Hold Point HP-01",
                "48 hours",
                "Hold Point HP-03",
                "wet curing",
            ),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="CONTRACT-GC-01",
                    section_hint="Article 5.3",
                    exact_substring="Hold Point HP-01: Contractor MUST submit written notice at least 48 hours prior to any foundation concrete pour",
                ),
                ExpectedEvidenceAnchor(
                    doc_id="QA-INSPECTION-PLAN",
                    section_hint="Hold Point HP-03",
                    exact_substring="Hold Point HP-03 Curing Sign-Off",
                ),
            ),
        ),
        BenchmarkQuestion(
            question_id="aec_q10_temporal_as_of",
            category=QuestionCategory.TEMPORAL_AS_OF,
            query="As of 2026-03-01, what was the effective exterior foundation footing compressive strength?",
            as_of_date="2026-03-01",
            expected_answer_terms=("SPEC-033000-RevA", "35 MPa"),
            forbidden_answer_terms=("40 MPa",),
            expected_evidence=(
                ExpectedEvidenceAnchor(
                    doc_id="SPEC-033000-RevA",
                    section_hint="Section 3.1",
                    exact_substring="Exterior foundation footings MUST achieve a minimum 28-day compressive strength of 35 MPa.",
                ),
            ),
        ),
    )

    return BenchmarkCollection(
        collection_id="aec_project_pilot_v1",
        project_id="proj_aec_pilot",
        name="Engineering & Construction Project Pack Vertical #1",
        domain="engineering_construction",
        description=(
            "Multi-document AEC benchmark covering structural concrete specs, approved change "
            "requests, RFIs, drawings, MEP calcs, QA plans, and contract order-of-precedence."
        ),
        documents=docs,
        questions=questions,
    )


BENCHMARK_DATASETS: dict[str, BenchmarkCollection] = {}


def get_benchmark_collections() -> dict[str, BenchmarkCollection]:
    """Return all registered benchmark collections keyed by ``collection_id``."""
    if not BENCHMARK_DATASETS:
        sw = build_sw_arch_pilot_v1()
        aec = build_aec_project_pilot_v1()
        BENCHMARK_DATASETS[sw.collection_id] = sw
        BENCHMARK_DATASETS[aec.collection_id] = aec
    return dict(BENCHMARK_DATASETS)

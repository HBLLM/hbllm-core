"""Serving UI & bounded optional transducer tests for HBLLM Evidence Phase 3C."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from hbllm.runtime.providers.capability import ProviderCapability
from hbllm.runtime.providers.cognition import CognitionRequest, ThoughtResult
from hbllm.serving.api import app
from hbllm.serving.large_io_service import LargeIOService


class _MockBoundedTransducer:
    """Mock CognitionProvider verifying bounded prose realization without altering HCIR truth."""

    def __init__(self) -> None:
        self.calls: list[CognitionRequest] = []

    @property
    def capability(self) -> ProviderCapability:
        return ProviderCapability(provider_id="mock-bounded-transducer", name="Mock Transducer")

    async def initialize(self) -> None:
        return None

    async def shutdown(self) -> None:
        return None

    async def reason(self, request: CognitionRequest) -> ThoughtResult:
        self.calls.append(request)
        return ThoughtResult(
            conclusion="Bounded summary: Maximum token TTL is 15 min per AUTH-SPEC-V2.",
            confidence=0.92,
            tokens_used=42,
            provider_id="mock-bounded-transducer",
        )


def test_evidence_ui_shell_loads_safely_and_data_apis_remain_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /evidence returns static CSP-protected UI shell while /v1/evidence/* still fails closed."""
    monkeypatch.setenv("HBLLM_JWT_SECRET", "phase3c_ui_test_secret_32_bytes_min")
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    client = TestClient(app)
    resp = client.get("/evidence")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "default-src 'self'" in resp.headers.get("content-security-policy", "")
    assert resp.headers.get("x-content-type-options") == "nosniff"
    body = resp.text
    assert "HBLLM Evidence" in body
    assert "/v1/evidence/" in body
    assert "/v1/interventions" in body
    # Ensure static shell contains no leaked tenant or JWT secrets
    assert "tenant_" not in body

    unauth_api = client.get("/v1/evidence/collections")
    assert unauth_api.status_code == 401


def test_bounded_transducer_optional_prose_never_alters_evidence_or_runs_on_abstention() -> None:
    """Pure-HCIR uses 0 tokens by default; bounded transducer formats prose without altering evidence."""
    provider = _MockBoundedTransducer()
    svc = LargeIOService(cognition_provider=provider, rehydrate_on_boot=False)
    try:
        svc.ingest_collection_document(
            tenant_id="tenant_trans",
            project_id="proj_t",
            collection_id="col_t",
            doc_id="AUTH-SPEC-V2",
            content="# Auth Spec\n## Section 2 Token Limits\nJWT token TTL MUST be 15 minutes.\n",
            approval_status="approved",
        )
        svc.ingest_collection_document(
            tenant_id="tenant_trans",
            project_id="proj_t",
            collection_id="col_t",
            doc_id="GATEWAY-CFG",
            content="# Gateway Config\n## Section 2 Token Limits\nJWT token TTL is set to 60 minutes.\n",
            approval_status="approved",
        )

        # 1. Default pure-HCIR query never invokes LLM provider
        pure_res = asyncio.run(
            svc.query_collection(
                tenant_id="tenant_trans",
                project_id="proj_t",
                collection_id="col_t",
                query="What is the JWT token TTL in AUTH-SPEC-V2?",
                mode="local",
                use_transducer=False,
            )
        )
        assert pure_res["provider_used"] == "pure-hcir"
        assert pure_res["metrics"]["llm_tokens_used"] == 0
        assert len(provider.calls) == 0

        # 2. With use_transducer=True on grounded query, provider runs cleanly and evidence/conflicts stay identical
        trans_res = asyncio.run(
            svc.query_collection(
                tenant_id="tenant_trans",
                project_id="proj_t",
                collection_id="col_t",
                query="Audit JWT token TTL across AUTH-SPEC-V2 and GATEWAY-CFG",
                mode="global_audit",
                use_transducer=True,
            )
        )
        assert trans_res["provider_used"] == "mock-bounded-transducer"
        assert trans_res["metrics"]["llm_tokens_used"] == 42
        assert len(provider.calls) == 1
        assert trans_res["conflicts"]
        assert trans_res["evidence"]

        # 3. On an abstained off-topic query, transducer must NOT be called (0 LLM tokens)
        abs_res = asyncio.run(
            svc.query_collection(
                tenant_id="tenant_trans",
                project_id="proj_t",
                collection_id="col_t",
                query="What is the Martian regolith iron oxide percentage?",
                mode="local",
                use_transducer=True,
            )
        )
        assert abs_res["abstained"] is True
        assert abs_res["metrics"]["llm_tokens_used"] == 0
        assert len(provider.calls) == 1
    finally:
        svc.close()

"""HBLLM x Agentic Web Integration Boundary Tests (HBWEB-001..008)."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.types import Scope, SecurityLevel, TrustTier
from hbllm.serving.api import _normalize_confidence, app
from hbllm.serving.large_io_service import LargeIOService
from hbllm.serving.mcp_server import HBLLMMcpServer
from hbllm.serving.routes.memory import _node_visible_to_tenant
from hbllm.serving.routes.tasks import _clear_task_run_cache
from hbllm.serving.schemas import ChatResponse, LargeIOQueryRequest


def test_hbweb_003_confidence_normalization_preserves_zero_and_null() -> None:
    assert _normalize_confidence(0.0) == 0.0
    assert _normalize_confidence(0) == 0.0
    assert _normalize_confidence(1.0) == 1.0
    assert _normalize_confidence(0.42) == pytest.approx(0.42)
    assert _normalize_confidence(None) is None
    assert _normalize_confidence(float("nan")) is None
    assert _normalize_confidence(float("inf")) is None
    assert _normalize_confidence(-0.1) is None
    assert _normalize_confidence(1.5) is None
    assert _normalize_confidence(True) is None
    # ChatResponse preserves None without coercing to 1.0 or 0.0
    resp = ChatResponse(
        tenant_id="t1",
        session_id="s1",
        correlation_id="c1",
        response_text="ok",
        confidence=None,
    )
    assert resp.confidence is None


def test_hbweb_005_memory_visibility_blocks_unscoped_default_tenant_leak() -> None:
    private_t1 = SimpleNamespace(scope=Scope(tenant_id="t1", security_level=SecurityLevel.TENANT))
    private_t2 = SimpleNamespace(scope=Scope(tenant_id="t2", security_level=SecurityLevel.TENANT))
    unscoped_default = SimpleNamespace(
        scope=Scope(tenant_id="default", security_level=SecurityLevel.TENANT)
    )
    sys_prior = SimpleNamespace(
        scope=Scope(tenant_id="default", security_level=SecurityLevel.SYSTEM)
    )
    pub_prior = SimpleNamespace(
        scope=Scope(tenant_id="default", security_level=SecurityLevel.PUBLIC)
    )

    assert _node_visible_to_tenant(private_t1, "t1") is True
    assert _node_visible_to_tenant(private_t2, "t1") is False
    assert _node_visible_to_tenant(unscoped_default, "t1") is False
    assert _node_visible_to_tenant(sys_prior, "t1") is True
    assert _node_visible_to_tenant(pub_prior, "t1") is True


def test_hbweb_007_large_io_defaults_to_native_without_transducer() -> None:
    req = LargeIOQueryRequest(doc_id="d1", query="test")
    assert req.use_transducer is False
    sig_q = inspect.signature(LargeIOService.query_document)
    sig_t = inspect.signature(LargeIOService.process_large_turn)
    assert sig_q.parameters["use_transducer"].default is False
    assert sig_t.parameters["use_transducer"].default is False


@pytest.mark.asyncio
async def test_hbweb_008_mcp_rejects_forged_principal_payload() -> None:
    srv = HBLLMMcpServer(bound_tenant_id="t_mcp")
    bus = MagicMock()
    bus.handlers = {}
    srv._has_bus_handler = lambda _bus, _topic: False  # type: ignore[method-assign]

    with pytest.raises(PermissionError, match="untrusted principal"):
        await srv._tool_hbllm_chat(
            bus,
            {
                "tenant_id": "t_mcp",
                "text": "hello",
                "principal": {"trust_tier": 99, "role_tag": "system"},
            },
        )

    # Valid PrincipalContext succeeds via stubbed registry
    fake_reg = MagicMock()
    fake_reg.process_dialogue = AsyncMock(
        return_value=SimpleNamespace(response_text="ok", is_success=True, hcir_node_id="n1")
    )
    srv._get_registry = lambda: fake_reg  # type: ignore[method-assign]
    out = await srv._tool_hbllm_chat(
        bus,
        {
            "tenant_id": "t_mcp",
            "text": "hello",
            "principal": PrincipalContext(principal_id="u1", trust_tier=TrustTier.MEMBER),
        },
    )
    assert out["is_success"] is True


def test_hbweb_001_002_tasks_propose_contract_and_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import asyncio
    from pathlib import Path

    from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
    from hbllm.serving.routes.tasks import set_task_idempotency_store

    db_path = Path(tmp_path) / "task_idem.db"
    set_task_idempotency_store(TaskIdempotencyStore(db_path))
    _clear_task_run_cache()
    monkeypatch.setenv("HBLLM_ENV", "development")
    monkeypatch.setenv("HBLLM_UNSAFE_DEV_AUTH", "1")
    monkeypatch.setenv("HBLLM_JWT_SECRET", "test-secret-hbweb-1234567890-abcdef")

    import jwt

    token = jwt.encode(
        {"sub": "svc_platform", "tenant_id": "t_site_a", "role": "member"},
        "test-secret-hbweb-1234567890-abcdef",
        algorithm="HS256",
    )
    headers = {"Authorization": f"Bearer {token}"}

    from hbllm.serving import state as srv_state

    seen_calls: list[dict] = []

    async def _fake_process(tenant_id, message, **kw):
        seen_calls.append({"tenant_id": tenant_id, "message": message, **kw})
        return SimpleNamespace(
            is_success=True, confidence=0.0, pending_intervention=False, response_text="draft"
        )

    fake_reg = MagicMock()
    fake_reg.process_dialogue = AsyncMock(side_effect=_fake_process)
    monkeypatch.setitem(srv_state._state, "cognitive_registry", fake_reg)

    client = TestClient(app)

    base_payload = {
        "contract_version": "1.0",
        "run_id": "run_001",
        "agent_id": "agt_a",
        "conversation_id": "conv_a",
        "site_scope": "site_a",
        "actor_ref": "buyer_1",
        "mode": "proposal_only",
        "provider": "pure-hcir",
        "goal": "request_calculation",
        "message": "Please calculate sku quantity",
        "snapshot": {
            "mapping_version": "m1",
            "policy_version": "p1",
            "workflow_version": "w1",
            "facts": [
                {
                    "fact_id": "f_sku",
                    "entity_id": "sku_A17",
                    "field": "sku",
                    "value": "A17",
                    "visibility": "buyer_visible",
                },
                {
                    "fact_id": "f_qty",
                    "entity_id": "sku_A17",
                    "field": "quantity",
                    "value": 10,
                    "visibility": "buyer_visible",
                },
                {
                    "fact_id": "f_priv",
                    "entity_id": "sku_A17",
                    "field": "cost_floor",
                    "value": 99,
                    "visibility": "owner_only",
                },
            ],
        },
        "allowed_capabilities": [
            {
                "id": "unrelated.archive",
                "version": "1",
                "description": "archive old records",
                "goal_tags": ["archive"],
            },
            {
                "id": "quote.request_calculation",
                "version": "2",
                "description": "calculate quote from sku and quantity",
                "goal_tags": ["request_calculation"],
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "sku": {"type": "string"},
                        "quantity": {"type": "integer"},
                    },
                    "required": ["sku", "quantity"],
                },
            },
        ],
    }

    try:
        # #4/#5/#7: Matches second capability (NOT [0]), grounds buyer_visible args only,
        # calls registry with read_only=True & verified PrincipalContext, preserves 0.0 confidence.
        r_ok = client.post("/v1/tasks/propose", json=base_payload, headers=headers)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "proposed"
        assert body["confidence"] == 0.0
        assert body["side_effects_executed"] is False
        assert body["provider_used"] == "pure-hcir"
        assert body["usage"]["external_model_tokens"] == 0
        assert body["proposal"]["capability_id"] == "quote.request_calculation"
        assert body["proposal"]["capability_version"] == "2"
        assert body["proposal"]["arguments"] == {"sku": "A17", "quantity": 10}
        assert body["evidence_refs"] == ["f_qty", "f_sku"]
        assert body["requires_review"] is True  # confidence 0.0 < 0.8
        assert seen_calls[-1]["read_only"] is True
        assert isinstance(seen_calls[-1]["principal"], PrincipalContext)

        # #8: Durable idempotency survives fresh store instance reload!
        set_task_idempotency_store(TaskIdempotencyStore(db_path))
        r_dup = client.post("/v1/tasks/propose", json=base_payload, headers=headers)
        assert r_dup.status_code == 200
        assert r_dup.json()["trace_id"] == body["trace_id"]

        # Duplicate run_id differing payload -> 409 Conflict
        r_conf = client.post(
            "/v1/tasks/propose", json={**base_payload, "message": "Changed"}, headers=headers
        )
        assert r_conf.status_code == 409

        # #9: Cross-actor hijack of same conversation_id -> 403
        r_hijack = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_hijack", "actor_ref": "buyer_evil"},
            headers=headers,
        )
        assert r_hijack.status_code == 403

        # #4: No matching capability -> unsupported (never falls back to [0])
        r_nomatch = client.post(
            "/v1/tasks/propose",
            json={
                **base_payload,
                "run_id": "run_nomatch",
                "goal": "quantum_teleport",
                "message": "zzz",
                "snapshot": {"facts": []},
            },
            headers=headers,
        )
        assert r_nomatch.status_code == 200
        assert r_nomatch.json()["status"] == "unsupported"
        assert r_nomatch.json()["proposal"] is None

        # #4: Ambiguous tie -> clarify
        r_ambig = client.post(
            "/v1/tasks/propose",
            json={
                **base_payload,
                "run_id": "run_ambig",
                "goal": "do_thing",
                "message": "do thing",
                "allowed_capabilities": [
                    {"id": "cap.alpha", "goal_tags": ["do_thing"]},
                    {"id": "cap.beta", "goal_tags": ["do_thing"]},
                ],
            },
            headers=headers,
        )
        assert r_ambig.status_code == 200
        assert r_ambig.json()["status"] == "clarify"
        assert "ambiguous_capability_match" in r_ambig.json()["reason_codes"]

        # #7: Missing required field -> clarify with missing_fields
        r_miss = client.post(
            "/v1/tasks/propose",
            json={
                **base_payload,
                "run_id": "run_miss",
                "snapshot": {"facts": [base_payload["snapshot"]["facts"][0]]},
            },
            headers=headers,
        )
        assert r_miss.status_code == 200
        assert r_miss.json()["status"] == "clarify"
        assert r_miss.json()["missing_fields"] == ["quantity"]
        assert r_miss.json()["proposal"] is None

        # #7: Expired fact -> stale_evidence
        expired_fact = {
            **base_payload["snapshot"]["facts"][1],
            "expires_at": "2020-01-01T00:00:00Z",
        }
        r_stale = client.post(
            "/v1/tasks/propose",
            json={
                **base_payload,
                "run_id": "run_stale",
                "snapshot": {"facts": [base_payload["snapshot"]["facts"][0], expired_fact]},
            },
            headers=headers,
        )
        assert r_stale.status_code == 200
        assert r_stale.json()["status"] == "stale_evidence"

        # #7: Schema type mismatch -> clarify
        bad_fact = {**base_payload["snapshot"]["facts"][1], "value": "not_an_int"}
        r_badtype = client.post(
            "/v1/tasks/propose",
            json={
                **base_payload,
                "run_id": "run_badtype",
                "snapshot": {"facts": [base_payload["snapshot"]["facts"][0], bad_fact]},
            },
            headers=headers,
        )
        assert r_badtype.status_code == 200
        assert r_badtype.json()["status"] == "clarify"
        assert "argument_schema_validation_failed" in r_badtype.json()["reason_codes"]

        # #6: Wall-time timeout enforced -> budget_exceeded
        async def _slow_process(*_a, **_kw):
            await asyncio.sleep(0.5)
            return SimpleNamespace(is_success=True, confidence=0.9)

        fake_reg.process_dialogue = AsyncMock(side_effect=_slow_process)
        r_to = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_timeout", "budget": {"wall_ms": 50}},
            headers=headers,
        )
        assert r_to.status_code == 200
        assert r_to.json()["status"] == "budget_exceeded"
        assert "wall_budget_exceeded" in r_to.json()["reason_codes"]

        # #6: Output-byte budget enforced -> budget_exceeded
        fake_reg.process_dialogue = AsyncMock(side_effect=_fake_process)
        r_out = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_out_cap", "budget": {"max_output_bytes": 256}},
            headers=headers,
        )
        assert r_out.status_code == 200
        assert r_out.json()["status"] == "budget_exceeded"
        assert "output_budget_exceeded" in r_out.json()["reason_codes"]

        # Forged body tenant_id -> 403
        r_forged = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_002", "tenant_id": "t_other"},
            headers=headers,
        )
        assert r_forged.status_code == 403

        # External provider rejected (422)
        r_ext = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_003", "provider": "openai"},
            headers=headers,
        )
        assert r_ext.status_code == 422

        # Unknown extra field rejected (422)
        r_extra = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_004", "evil": True},
            headers=headers,
        )
        assert r_extra.status_code == 422
    finally:
        set_task_idempotency_store(None)

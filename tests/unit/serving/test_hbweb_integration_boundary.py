"""HBLLM x Agentic Web Integration Boundary Tests (HBWEB-001..008)."""

from __future__ import annotations

import inspect
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
from hbllm.hcir.types import Scope, SecurityLevel, TrustTier
from hbllm.serving.api import _normalize_confidence, app
from hbllm.serving.large_io_service import LargeIOService
from hbllm.serving.mcp_server import HBLLMMcpServer
from hbllm.serving.routes.memory import _node_visible_to_tenant
from hbllm.serving.routes.tasks import (
    TrustedCapabilityDefinition,
    _clear_task_run_cache,
    clear_trusted_capabilities,
    register_trusted_capability,
    set_task_idempotency_store,
)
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


class _StubReadOnlyRegistry:
    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls: list[dict] = []

    async def process_dialogue(
        self,
        tenant_id: str,
        text: str,
        *,
        session_id: str = "default_session",
        speaker_id: str = "human",
        principal=None,
        read_only: bool = False,
        deadline_mono: float | None = None,
        max_steps: int | None = None,
        cancel_event=None,
    ):
        import asyncio

        self.calls.append(
            {
                "tenant_id": tenant_id,
                "message": text,
                "session_id": session_id,
                "speaker_id": speaker_id,
                "principal": principal,
                "read_only": read_only,
                "deadline_mono": deadline_mono,
                "max_steps": max_steps,
                "cancel_event": cancel_event,
            }
        )
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        return SimpleNamespace(
            is_success=True,
            confidence=0.0,
            pending_intervention=False,
            response_text="draft",
            steps_executed=3,
            turn_status="read_only",
        )


def test_hbweb_001_002_tasks_propose_contract_and_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    db_path = tmp_path / "task_idem.db"
    set_task_idempotency_store(TaskIdempotencyStore(db_path))
    _clear_task_run_cache()
    clear_trusted_capabilities()
    quote_schema = {
        "type": "object",
        "properties": {
            "sku": {"type": "string"},
            "quantity": {"type": "integer", "minimum": 1},
        },
        "required": ["sku", "quantity"],
        "additionalProperties": False,
    }
    register_trusted_capability(
        TrustedCapabilityDefinition(
            capability_id="quote.request_calculation",
            version="2",
            input_schema=quote_schema,
            description="calculate quote from sku and quantity",
            goal_tags=("request_calculation",),
            tenant_scope="t_site_a",
        )
    )
    register_trusted_capability(
        TrustedCapabilityDefinition(
            capability_id="cap.alpha",
            version="1",
            input_schema={"type": "object"},
            goal_tags=("do_thing",),
            tenant_scope="t_site_a",
        )
    )
    register_trusted_capability(
        TrustedCapabilityDefinition(
            capability_id="cap.beta",
            version="1",
            input_schema={"type": "object"},
            goal_tags=("do_thing",),
            tenant_scope="t_site_a",
        )
    )

    monkeypatch.setenv("HBLLM_ENV", "development")
    monkeypatch.setenv("HBLLM_UNSAFE_DEV_AUTH", "1")
    secret = "test-secret-hbweb-1234567890-abcdef"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)

    token = jwt.encode(
        {
            "sub": "svc_platform",
            "tenant_id": "t_site_a",
            "user_id": "svc_platform",
            "site_scope": "site_a",
            "actor_ref": "buyer_1",
            "role": "member",
        },
        secret,
        algorithm="HS256",
    )
    headers = {"Authorization": f"Bearer {token}"}

    from hbllm.serving import state as srv_state

    fake_reg = _StubReadOnlyRegistry()
    monkeypatch.setitem(srv_state._state, "cognitive_registry", fake_reg)

    now_iso = datetime.now(timezone.utc).isoformat()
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
                    "source_ref": "catalog:v1",
                    "revision": "r1",
                    "observed_at": now_iso,
                    "visibility": "buyer_visible",
                },
                {
                    "fact_id": "f_qty",
                    "entity_id": "sku_A17",
                    "field": "quantity",
                    "value": 10,
                    "source_ref": "cart:v1",
                    "revision": "r1",
                    "observed_at": now_iso,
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
                "input_schema": quote_schema,
            },
        ],
    }

    try:
        r_ok = client.post("/v1/tasks/propose", json=base_payload, headers=headers)
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["status"] == "proposed"
        assert body["confidence"] == 0.0
        assert body["side_effects_executed"] is False
        assert body["provider_used"] == "pure-hcir"
        assert body["usage"]["external_model_tokens"] == 0
        assert body["usage"]["native_memory_enforced"] is False
        assert body["usage"]["steps"] >= 3
        assert body["proposal"]["capability_id"] == "quote.request_calculation"
        assert body["proposal"]["capability_version"] == "2"
        assert body["proposal"]["arguments"] == {"sku": "A17", "quantity": 10}
        assert body["evidence_refs"] == ["f_qty", "f_sku"]
        assert body["requires_review"] is True
        assert fake_reg.calls[-1]["read_only"] is True
        assert fake_reg.calls[-1]["deadline_mono"] is not None
        assert fake_reg.calls[-1]["max_steps"] is not None
        assert isinstance(fake_reg.calls[-1]["principal"], PrincipalContext)

        # Durable idempotency survives fresh store instance reload!
        set_task_idempotency_store(TaskIdempotencyStore(db_path))
        r_dup = client.post("/v1/tasks/propose", json=base_payload, headers=headers)
        assert r_dup.status_code == 200
        assert r_dup.json()["trace_id"] == body["trace_id"]

        # Duplicate run_id differing payload -> 409 Conflict
        r_conf = client.post(
            "/v1/tasks/propose", json={**base_payload, "message": "Changed"}, headers=headers
        )
        assert r_conf.status_code == 409

        # Undelegated cross-actor request -> 403
        r_hijack = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_hijack", "actor_ref": "buyer_evil"},
            headers=headers,
        )
        assert r_hijack.status_code == 403

        # No matching capability -> unsupported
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

        # Ambiguous tie -> clarify
        r_ambig = client.post(
            "/v1/tasks/propose",
            json={
                **base_payload,
                "run_id": "run_ambig",
                "goal": "do_thing",
                "message": "do thing",
                "allowed_capabilities": [
                    {"id": "cap.alpha", "version": "1", "goal_tags": ["do_thing"]},
                    {"id": "cap.beta", "version": "1", "goal_tags": ["do_thing"]},
                ],
            },
            headers=headers,
        )
        assert r_ambig.status_code == 200
        assert r_ambig.json()["status"] == "clarify"
        assert "ambiguous_capability_match" in r_ambig.json()["reason_codes"]

        # Missing required field -> clarify with missing_fields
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

        # Expired fact -> stale_evidence
        expired_fact = {
            **base_payload["snapshot"]["facts"][1],
            "observed_at": "2019-12-31T00:00:00Z",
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

        # Schema type mismatch -> clarify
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

        # Wall-time timeout enforced -> budget_exceeded
        slow_reg = _StubReadOnlyRegistry(delay_s=0.5)
        monkeypatch.setitem(srv_state._state, "cognitive_registry", slow_reg)
        r_to = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_timeout", "budget": {"wall_ms": 50}},
            headers=headers,
        )
        assert r_to.status_code == 200
        assert r_to.json()["status"] == "budget_exceeded"
        assert "wall_budget_exceeded" in r_to.json()["reason_codes"]
        assert slow_reg.calls[-1]["cancel_event"].is_set() is True

        # Output-byte budget enforced -> budget_exceeded and byte count <= limit
        monkeypatch.setitem(srv_state._state, "cognitive_registry", fake_reg)
        r_out = client.post(
            "/v1/tasks/propose",
            json={**base_payload, "run_id": "run_out_cap", "budget": {"max_output_bytes": 512}},
            headers=headers,
        )
        assert r_out.status_code == 200
        assert r_out.json()["status"] == "budget_exceeded"
        assert "output_budget_exceeded" in r_out.json()["reason_codes"]
        assert len(r_out.content) <= 512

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
        clear_trusted_capabilities()
        set_task_idempotency_store(None)

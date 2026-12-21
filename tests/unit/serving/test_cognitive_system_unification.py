"""Tests proving all non-cloud serving, Large-I/O, sync, knowledge, and MCP paths unify onto build_cognitive_system()."""

from __future__ import annotations

import json
import time
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.stores.span_store import InMemorySpanStore, SQLiteSpanStore
from hbllm.network.bus import InProcessBus
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.serving.api import _state, app
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.mcp_server import HBLLMMcpServer


def _jwt_headers(secret: str, tenant_id: str) -> dict[str, str]:
    tok = jwt.encode(
        {"tenant_id": tenant_id, "exp": int(time.time()) + 3600},
        secret,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {tok}"}


def test_build_cognitive_system_provisions_unified_span_store(tmp_path: Path) -> None:
    """`build_cognitive_system()` provisions tenant `ISpanStore` + hybrid/hierarchy indexes."""
    mem_sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="mem_only", memory_dir=None, enable_grounding=False)
    )
    try:
        assert isinstance(mem_sys.services.span_store, InMemorySpanStore)
        assert mem_sys.services.hybrid_span_index is not None
        assert mem_sys.services.hierarchical_corpus_index is not None
    finally:
        mem_sys.close()

    disk_sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="disk_span",
            memory_dir=tmp_path / "disk_mem",
            enable_grounding=False,
        )
    )
    try:
        assert isinstance(disk_sys.services.span_store, SQLiteSpanStore)
        assert (tmp_path / "disk_mem" / "spans.db").exists()
    finally:
        disk_sys.close()


def test_serving_large_io_sync_feedback_and_knowledge_unify_on_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without `_state['brain']`, Large-I/O, sync, feedback, and knowledge endpoints run on CognitiveSystemRegistry."""
    secret = "unified_cognitive_serving_secret_32b"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "tenants", enable_grounding=False)
    prev_reg = _state.get("cognitive_registry")
    prev_sys = _state.pop("cognitive_system", None)
    prev_brain = _state.pop("brain", None)
    prev_lio = _state.pop("large_io_service", None)
    _state["cognitive_registry"] = registry
    try:
        client = TestClient(app)
        hdr_a = _jwt_headers(secret, "tenant_uni_a")
        hdr_b = _jwt_headers(secret, "tenant_uni_b")

        # 1. /v1/large-io/ingest & discover-math bind to tenant A's CognitiveSystem stores
        ingest_resp = client.post(
            "/v1/large-io/ingest",
            headers=hdr_a,
            json={
                "doc_id": "doc_math_uni",
                "content": (
                    "MATH_EXAMPLE: add(0, 0) = 0\n"
                    "MATH_EXAMPLE: add(0, 1) = 1\n"
                    "MATH_EXAMPLE: add(1, 0) = 1\n"
                    "MATH_EXAMPLE: add(1, 2) = 3\n"
                    "MATH_CONJECTURE: add(x, zero) = x\n"
                ),
            },
        )
        assert ingest_resp.status_code == 200

        # Confirm the ingested document lives inside tenant A's KernelServices span_store
        sys_a = registry.get_or_create("tenant_uni_a")
        assert (
            len(sys_a.services.span_store.list_document_spans("tenant_uni_a", "doc_math_uni")) >= 1
        )

        math_resp = client.post(
            "/v1/large-io/discover-math",
            headers=hdr_a,
            json={"doc_id": "doc_math_uni", "discover_theories": True},
        )
        assert math_resp.status_code == 200
        assert "add" in math_resp.json()["synthesized_operators"]
        assert math_resp.json()["nodes_committed"] >= 1

        # Tenant B must not see tenant A's Large-I/O document or commits
        q_b = client.post(
            "/v1/large-io/query",
            headers=hdr_b,
            json={"doc_id": "doc_math_uni", "query": "add", "mode": "local"},
        )
        assert q_b.status_code == 200
        assert q_b.json()["span_refs"] == []

        # 2. /v1/sync/episodic, /v1/sync/semantic, /v1/feedback run without _state['brain']
        ep_resp = client.post(
            "/v1/sync/episodic",
            headers=hdr_a,
            json={"memories": [{"summary": "Checked deployment logs", "outcome": "ok"}]},
        )
        assert ep_resp.status_code == 200
        assert ep_resp.json()["synced"] == 1

        sem_resp = client.post(
            "/v1/sync/semantic",
            headers=hdr_a,
            json={"knowledge_items": [{"claim": "Mercury orbits the Sun"}]},
        )
        assert sem_resp.status_code == 200
        assert sem_resp.json()["synced"] == 1

        fb_resp = client.post(
            "/v1/feedback",
            headers=hdr_a,
            json={"tenant_id": "tenant_uni_a", "message_id": "msg_uni_1", "rating": 1},
        )
        assert fb_resp.status_code == 200
        assert fb_resp.json()["status"] == "accepted"

        # 3. /v1/knowledge/stats runs cleanly against CognitiveSystem (not 503 and not swallowed by {entity})
        stats_a = client.get("/v1/knowledge/stats", headers=hdr_a)
        assert stats_a.status_code == 200
        assert stats_a.json()["entity_count"] >= 3
        assert stats_a.json()["tenant_id"] == "tenant_uni_a"
    finally:
        registry.close_all()
        if prev_reg is None:
            _state.pop("cognitive_registry", None)
        else:
            _state["cognitive_registry"] = prev_reg
        if prev_sys is not None:
            _state["cognitive_system"] = prev_sys
        if prev_brain is not None:
            _state["brain"] = prev_brain
        if prev_lio is not None:
            _state["large_io_service"] = prev_lio


@pytest.mark.asyncio
async def test_mcp_server_executes_tools_via_cognitive_system_registry(tmp_path: Path) -> None:
    """HBLLMMcpServer executes tools through CognitiveSystemRegistry when bus has no subscribers."""
    bus = InProcessBus()
    await bus.start()
    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "mcp", enable_grounding=False)
    server = HBLLMMcpServer(bus=bus, cognitive_registry=registry)
    try:
        # Assert via hbllm_chat, then plan, store, query, feedback
        r_chat = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "hbllm_chat",
                    "arguments": {"text": "calculate 8 * 7", "tenant_id": "mcp_t1"},
                },
            }
        )
        assert r_chat is not None and not r_chat["result"]["isError"]
        chat_body = json.loads(r_chat["result"]["content"][0]["text"])
        assert chat_body["engine"] == "pure-hcir"
        assert "56" in chat_body["response"]

        r_plan = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "hbllm_plan",
                    "arguments": {"query": "verify release candidate", "tenant_id": "mcp_t1"},
                },
            }
        )
        assert r_plan is not None
        plan_body = json.loads(r_plan["result"]["content"][0]["text"])
        # CU-007: fail-closed planning explicitly returns NO_RESULT/UNAVAILABLE/INVALID when prerequisites missing
        assert plan_body.get("status") in ("NO_RESULT", "UNAVAILABLE", "INVALID")
        assert int(plan_body.get("candidates_generated", 0) or 0) == 0

        # Valid planning.validate call through registry succeeds with typed output
        valid_plan = await registry.execute_capability(
            "mcp_t1",
            "planning.validate",
            params={"preconditions": {"energy_required": 2}, "energy_available": 5},
            read_only=True,
        )
        assert valid_plan.get("status") in ("success", "ok", "SUCCESS")

        r_store = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "hbllm_memory_store",
                    "arguments": {"content": "Helium is a noble gas", "tenant_id": "mcp_t1"},
                },
            }
        )
        assert r_store is not None and json.loads(r_store["result"]["content"][0]["text"])["stored"]

        r_fb = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "hbllm_feedback",
                    "arguments": {"message_id": "m1", "rating": 1, "tenant_id": "mcp_t1"},
                },
            }
        )
        assert r_fb is not None and json.loads(r_fb["result"]["content"][0]["text"])["recorded"]
    finally:
        registry.close_all()
        await bus.stop()

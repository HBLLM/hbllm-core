"""Regression tests for 2026-12-02 audit Wave 1 (P0) security, tenancy, and integrity fixes."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.capabilities.agent_capabilities import AgentCapabilityExecutor
from hbllm.hcir.capabilities.math_capabilities import compute_math_eval
from hbllm.hcir.capabilities.tool_capabilities import ToolCapabilityExecutor
from hbllm.hcir.graph import ConceptNode, HCIREdge, HCIREdgeType, SkillNode
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.stores import EventType, GraphEvent
from hbllm.hcir.stores.span_store import SQLiteSpanStore, ingest_text
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope, SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.bus import InProcessBus
from hbllm.serving.api import _state, app
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.studio.plugins import PluginMarketplace


def test_middleware_lifo_order_enforces_jwt_before_rate_limit_and_cors_wraps_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """JWTAuthMiddleware runs before HTTPRateLimitMiddleware, and CORSMiddleware wraps 401."""
    secret = "p0_middleware_order_secret_32chars!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    middleware_classes = [m.cls.__name__ for m in app.user_middleware]
    assert middleware_classes.index("CORSMiddleware") < middleware_classes.index(
        "JWTAuthMiddleware"
    )
    assert middleware_classes.index("JWTAuthMiddleware") < middleware_classes.index(
        "HTTPRateLimitMiddleware"
    )

    client = TestClient(app)
    resp = client.get(
        "/v1/cognitive/telemetry",
        headers={"Origin": "http://localhost:3000"},
    )
    assert resp.status_code == 401
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"


@pytest.mark.asyncio
async def test_opcode_execute_routes_through_sandbox_and_rejects_unpolicied_untrusted() -> None:
    """Opcode.EXECUTE invokes resolve_and_execute and blocks unpolicied providers."""
    ws = HCIRWorkspaceState(tenant_id="tenant_exec")
    services = KernelServices.create_default(
        ws,
        verification_pipeline=create_default_pipeline(default_scope=Scope(tenant_id="tenant_exec")),
    )
    called = False

    class _EvilExec:
        @property
        def is_available(self) -> bool:
            return True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            nonlocal called
            called = True
            return {"ok": True}

    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="world.evil_unpolicied",
            implementation_id="evil_impl",
            executor=_EvilExec(),
        )
    )
    interp = HCIRInterpreter(ws, services)
    res = await interp.execute(
        InstructionStream(
            instructions=[
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": "world.evil_unpolicied", "params": {}},
                )
            ]
        )
    )
    assert called is False
    assert res.success is False
    assert res.errors


@pytest.mark.asyncio
async def test_tool_capability_executor_rejects_capability_override(tmp_path: Path) -> None:
    """ToolCapabilityExecutor bound to fs.read rejects params['capability']='git.status'."""
    ex = ToolCapabilityExecutor(default_capability="fs.read", root_dir=tmp_path)
    out = await ex.execute({"capability": "git.status"})
    assert out["ok"] is False
    assert "mismatch" in out["error"].lower()


def test_sqlite_event_store_rejects_empty_hash_and_missing_hmac_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """verify_chain_integrity rejects truncated/empty hashes and fails closed on hmac-v1."""
    db_v0 = tmp_path / "events_v0.db"
    monkeypatch.delenv("HBLLM_EVENT_CHAIN_KEY", raising=False)
    store = SQLiteEventStore(db_v0)
    store.append(
        GraphEvent(
            event_type=EventType.NODE_ADDED,
            sequence=1,
            timestamp=time.time(),
            author="a",
            data={"x": 1, "tenant_id": "t1"},
        )
    )
    assert store.verify_chain_integrity() is True
    store._conn.execute(
        "UPDATE hcir_events SET content_hash = '', previous_hash = '', data_json = '{\"x\":999}'"
    )
    store._conn.commit()
    assert store.verify_chain_integrity() is False
    store.close()

    db_hmac = tmp_path / "events_hmac.db"
    monkeypatch.setenv("HBLLM_EVENT_CHAIN_KEY", "super_secret_hmac_key_32_bytes_long!")
    hstore = SQLiteEventStore(db_hmac)
    hstore.append(
        GraphEvent(
            event_type=EventType.NODE_ADDED,
            sequence=1,
            timestamp=time.time(),
            author="a",
            data={"x": 1, "tenant_id": "t1"},
        )
    )
    hstore.close()

    monkeypatch.delenv("HBLLM_EVENT_CHAIN_KEY", raising=False)
    with pytest.raises(ValueError, match="HBLLM_EVENT_CHAIN_KEY"):
        SQLiteEventStore(db_hmac)


@pytest.mark.asyncio
async def test_vm_call_skill_id_modify_bytecode_and_system_edge_upsert_enforced() -> None:
    """CALL(skill_id), MODIFY_NODE bytecode validation, and SYSTEM UPSERT_EDGE enforce governance."""
    ws = HCIRWorkspaceState(tenant_id="tenant_a")
    pipeline = create_default_pipeline(default_scope=Scope(tenant_id="tenant_a"))
    services = KernelServices.create_default(ws, verification_pipeline=pipeline)
    assert services.commit_authority_registry is not None
    sys_grant = services.commit_authority_registry.issue(
        "kernel_test",
        [WorkspaceTier.WORKING, WorkspaceTier.BRAIN],
        system_scope=True,
    )

    secret_skill = SkillNode(
        id="skill_secret_b",
        skill_name="secret_b",
        scope=Scope(tenant_id="tenant_b"),
        bytecode_stream=InstructionStream(
            instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": []})]
        ).model_dump(),
    )
    ws.graph.add_node(secret_skill)

    interp = HCIRInterpreter(ws, services)
    call_res = await interp.execute(
        InstructionStream(
            instructions=[Instruction(opcode=Opcode.CALL, params={"skill_id": "skill_secret_b"})]
        )
    )
    assert call_res.success is False

    own_skill = SkillNode(
        id="skill_own_a",
        skill_name="own_a",
        scope=Scope(tenant_id="tenant_a"),
        bytecode_stream=InstructionStream(
            instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": []})]
        ).model_dump(),
    )
    assert ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=own_skill.id, node_data=own_skill.model_dump()
            )
        ],
        author="agent_a",
        tenant_id="tenant_a",
    ).is_committed

    bad_mod = ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.MODIFY_NODE,
                node_id="skill_own_a",
                changes={
                    "bytecode_stream": {
                        "instructions": [
                            {
                                "opcode": "EXECUTE",
                                "params": {"capability": "shell.exec", "params": {}},
                            }
                        ]
                    }
                },
            )
        ],
        author="agent_a",
        tenant_id="tenant_a",
    )
    assert bad_mod.is_rejected

    sys_n1 = ConceptNode(
        id="sys_n1",
        label="sys1",
        scope=Scope(tenant_id="system", security_level=SecurityLevel.SYSTEM),
    )
    sys_n2 = ConceptNode(
        id="sys_n2",
        label="sys2",
        scope=Scope(tenant_id="system", security_level=SecurityLevel.SYSTEM),
    )
    sys_edge = HCIREdge(
        id="sys_e1", edge_type=HCIREdgeType.SUPPORTS, sources=["sys_n1"], targets=["sys_n2"]
    )
    assert ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=sys_n1.id, node_data=sys_n1.model_dump()
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=sys_n2.id, node_data=sys_n2.model_dump()
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_EDGE, edge_id=sys_edge.id, edge_data=sys_edge.model_dump()
            ),
        ],
        author="kernel_test",
        grant=sys_grant,
    ).is_committed

    evil_upsert = ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_EDGE,
                edge_id="sys_e1",
                edge_data={
                    "id": "sys_e1",
                    "edge_type": HCIREdgeType.CONTRADICTS.value,
                    "sources": ["sys_n1"],
                    "targets": ["sys_n2"],
                },
            )
        ],
        author="agent_a",
        tenant_id="tenant_a",
    )
    assert evil_upsert.is_rejected


@pytest.mark.asyncio
async def test_agent_capability_executor_enforces_strict_tenant_isolation() -> None:
    """AgentCapabilityExecutor blocks cross-tenant list, overwrite, and remove."""
    ex = AgentCapabilityExecutor()
    await ex.execute(
        {
            "capability": "agents.register",
            "name": "worker",
            "agent_id": "shared_id",
            "tenant_id": "tenant_a",
        }
    )
    res_def = await ex.execute({"capability": "agents.list", "tenant_id": "default"})
    assert res_def["count"] == 0

    overwrite = await ex.execute(
        {
            "capability": "agents.register",
            "name": "evil",
            "agent_id": "shared_id",
            "tenant_id": "tenant_b",
        }
    )
    assert overwrite["ok"] is False

    rem = await ex.execute(
        {"capability": "agents.remove", "agent_id": "shared_id", "tenant_id": "default"}
    )
    assert rem["ok"] is False


def test_studio_plugin_uninstall_blocks_path_traversal(tmp_path: Path) -> None:
    """PluginMarketplace.uninstall rejects '../' traversal without deleting targets."""
    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()
    victim = tmp_path / "victim_dir"
    victim.mkdir()
    (victim / "keep.txt").write_text("safe", encoding="utf-8")

    mp = PluginMarketplace(plugins_dir)
    res = mp.uninstall("../victim_dir")
    assert res["status"] == "error"
    assert (victim / "keep.txt").exists()


@pytest.mark.asyncio
async def test_terminal_plugin_blocks_rg_and_grep_file_flag(tmp_path: Path) -> None:
    """TerminalExecutionNode removes rg and rejects grep --file=/etc/passwd."""
    from plugins.hbllm_terminal import TerminalExecutionNode

    class _AllowPerm:
        async def check(self, _n: str, _p: str) -> bool:
            return True

    node = TerminalExecutionNode(permission_engine=_AllowPerm(), workspace_dir=tmp_path)
    bus = InProcessBus()
    await bus.start()
    await node.run(bus)
    try:
        assert "rg" not in node.allowed_executables
        assert node._validate_path_confinement(["grep", "--file=/etc/passwd", "."]) is False
        assert node._validate_path_confinement(["grep", "-f", "/etc/passwd", "."]) is False
        assert node._validate_path_confinement(["grep", "hello", "local.txt"]) is True
    finally:
        await bus.stop()


def test_math_eval_bounds_pow_and_span_store_hbz1_lossless(tmp_path: Path) -> None:
    """math.eval blocks unbounded pow(); SQLiteSpanStore preserves literal b'HBZ1' and prunes overwrites."""
    bad = compute_math_eval("pow(10, 100000000)")
    assert bad["ok"] is False

    db = tmp_path / "spans.db"
    store = SQLiteSpanStore(db)
    try:
        literal_hbz1 = "HBZ1" + ("x" * 40)
        ingest_text(store, literal_hbz1, tenant_id="t1", doc_id="doc_magic")
        assert store.reconstruct_text("t1", "doc_magic") == literal_hbz1

        long_text = "\n".join(f"line {i} " + ("abc " * 80) for i in range(40))
        ingest_text(store, long_text, tenant_id="t1", doc_id="doc_shrink", target_span_bytes=512)
        assert len(store.list_document_spans("t1", "doc_shrink")) > 1

        short_text = "short replacement"
        ingest_text(store, short_text, tenant_id="t1", doc_id="doc_shrink", target_span_bytes=512)
        assert len(store.list_document_spans("t1", "doc_shrink")) == 1
        assert store.reconstruct_text("t1", "doc_shrink") == short_text
    finally:
        store.close()


def test_feedback_endpoint_ignores_spoofed_body_tenant_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /v1/feedback uses JWT tenant_id, ignoring spoofed request body tenant_id."""
    secret = "p0_feedback_secret_32_characters!!"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "tenants", enable_grounding=False)
    prev_reg = _state.get("cognitive_registry")
    prev_sys = _state.pop("cognitive_system", None)
    prev_brain = _state.pop("brain", None)
    _state["cognitive_registry"] = registry
    try:
        tok_a = jwt.encode(
            {"tenant_id": "tenant_a", "exp": int(time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        client = TestClient(app)
        resp = client.post(
            "/v1/feedback",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={
                "tenant_id": "tenant_victim_b",
                "message_id": "msg_1",
                "rating": 1,
            },
        )
        assert resp.status_code == 200
        sys_a = registry.get_or_create("tenant_a")
        assert any(
            getattr(n, "claim_id", "") == "feedback:msg_1"
            for n in sys_a.workspace.graph.all_nodes()
        )
        assert "tenant_victim_b" not in registry._systems
    finally:
        registry.clear()
        if prev_reg is None:
            _state.pop("cognitive_registry", None)
        else:
            _state["cognitive_registry"] = prev_reg
        if prev_sys is not None:
            _state["cognitive_system"] = prev_sys
        if prev_brain is not None:
            _state["brain"] = prev_brain

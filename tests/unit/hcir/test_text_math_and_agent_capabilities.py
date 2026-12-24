"""End-to-end tests for natural-language & API execution of math, planning, and agent orchestration."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.bytecode import Instruction, Opcode
from hbllm.hcir.interpreter import SyscallAllowlist, sys_execute
from hbllm.network.multi_agent.protocol import DelegationTask
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.serving.api import _state, app
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry


def _make_system(tmp_path: Path, tenant_id: str = "tenant_a"):
    return build_cognitive_system(
        CognitiveSystemConfig(
            world_id=f"world_{tenant_id}",
            tenant_id=tenant_id,
            memory_dir=tmp_path / f"mem_{tenant_id}",
            enable_logging=False,
            enable_grounding=False,
        )
    )


def test_text_commands_enable_math_eval_and_discover(tmp_path: Path) -> None:
    """Natural-language math commands invoke AST-safe evaluation and MathematicalCorpusEngine."""
    system = _make_system(tmp_path)
    try:
        t1 = system.process_dialogue("calculate 2 + 3 * 4")
        assert t1.is_success
        assert t1.response_text == "2 + 3 * 4 = 14"

        t2 = system.process_dialogue("compute (10 + 5) * 2")
        assert t2.is_success
        assert t2.response_text == "(10 + 5) * 2 = 30"

        t3 = system.process_dialogue("evaluate sqrt(144) + 8")
        assert t3.is_success
        assert t3.response_text == "sqrt(144) + 8 = 20"

        t_bad = system.process_dialogue("calculate __import__('os').system('echo pwned')")
        assert not t_bad.is_success
        assert "failed" in t_bad.response_text.lower()

        t_disc = system.process_dialogue(
            "discover add(0, 0) = 0; add(0, 1) = 1; add(1, 0) = 1; add(1, 2) = 3; add(x, zero) = x"
        )
        assert t_disc.is_success
        assert "synthesized=['add']" in t_disc.response_text
        assert "proved=" in t_disc.response_text
    finally:
        system.close()


def test_text_commands_enable_planning_and_agent_orchestration(tmp_path: Path) -> None:
    """Text commands register, inspect, delegate to, and remove MultiAgentCoordinator peers."""
    system = _make_system(tmp_path)
    try:
        plan_turn = system.process_dialogue("plan deploy verification pipeline")
        assert not plan_turn.is_success
        assert (
            "no candidate actions" in plan_turn.response_text.lower()
            or "no_result" in plan_turn.response_text.lower()
        )

        empty_turn = system.process_dialogue("list agents")
        assert empty_turn.is_success
        assert "no peer agents registered" in empty_turn.response_text.lower()

        reg_turn = system.process_dialogue(
            "register agent math_bot with capabilities math,planning"
        )
        assert reg_turn.is_success
        assert "math_bot" in reg_turn.response_text

        list_turn = system.process_dialogue("list agents")
        assert list_turn.is_success
        assert "math_bot" in list_turn.response_text

        status_turn = system.process_dialogue("status agents")
        assert status_turn.is_success
        assert "1 visible agents" in status_turn.response_text

        del_turn = system.process_dialogue("delegate calculate 7 * 9 to math_bot")
        assert del_turn.is_success
        assert "math_bot" in del_turn.response_text
        assert "7 * 9 = 63" in del_turn.response_text

        # Peer registered with only ["math"] cannot run planning.* commands
        reg_strict = system.process_dialogue("register agent strict_math with capabilities math")
        assert reg_strict.is_success
        denied = system.process_dialogue("delegate plan rollout to strict_math")
        assert not denied.is_success
        assert "lacks permission" in denied.response_text.lower()

        rm_turn = system.process_dialogue("unregister agent math_bot")
        assert rm_turn.is_success
        assert "removed agent 'math_bot'" in rm_turn.response_text.lower()

        after_rm = system.process_dialogue("list agents")
        assert "math_bot" not in after_rm.response_text
    finally:
        system.close()


@pytest.mark.asyncio
async def test_math_capabilities_allowlisted_in_vm_and_custom_handler_runs(tmp_path: Path) -> None:
    """`math.eval` / `math.discover` pass SyscallAllowlist(strict=True); custom peer handler executes."""
    allow = SyscallAllowlist(strict=True)
    assert allow.classify("math.eval") == "allowed"
    assert allow.classify("math.discover") == "allowed"

    system = _make_system(tmp_path)
    try:
        res = await sys_execute(
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.eval", "params": {"expression": "6 * 7"}},
            ),
            system.workspace,
            system.services,
        )
        assert res["result"]["ok"] is True
        assert res["result"]["value"] == 42

        impl = system.services.capability_resolver.resolve_implementation("agents.delegate")
        assert impl is not None
        seen_tasks: list[str] = []

        def _custom_worker(task: DelegationTask) -> dict[str, Any]:
            seen_tasks.append(task.description)
            return {"ok": True, "content": f"custom_done:{task.description}"}

        reg = await system.services.capability_resolver.resolve_and_execute(
            "agents.register",
            {"name": "custom_worker", "capabilities": ["planning"], "handler": _custom_worker},
        )
        assert reg["ok"] is True

        dres = await system.services.capability_resolver.resolve_and_execute(
            "agents.delegate",
            {"description": "audit rollout", "agent_id": "custom_worker"},
        )
        assert dres["ok"] is True
        assert "custom_done:audit rollout" in dres["content"]
        assert seen_tasks == ["audit rollout"]
    finally:
        system.close()


def test_serving_math_agent_and_chat_endpoints_with_tenant_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FastAPI endpoints and /v1/chat enforce tenant isolation across math and peer agents."""
    secret = "test_math_agent_secret_32_bytes_len"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    def _headers(tenant: str) -> dict[str, str]:
        tok = jwt.encode(
            {"tenant_id": tenant, "exp": int(time.time()) + 3600},
            secret,
            algorithm="HS256",
        )
        return {"Authorization": f"Bearer {tok}"}

    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "tenants", enable_grounding=False)
    prev_reg = _state.get("cognitive_registry")
    prev_sys = _state.pop("cognitive_system", None)
    prev_brain = _state.pop("brain", None)
    _state["cognitive_registry"] = registry
    try:
        client = TestClient(app)

        # Direct math API
        m_resp = client.post(
            "/v1/math/eval",
            headers=_headers("tenant_x"),
            json={"expression": "3 ** 4 + 19"},
        )
        assert m_resp.status_code == 200
        assert m_resp.json()["value"] == 100

        # Natural-language /v1/chat -> Pure-HCIR math command
        c_math = client.post(
            "/v1/chat",
            headers=_headers("tenant_x"),
            json={"session_id": "s1", "text": "calculate 12 * 12"},
        )
        assert c_math.status_code == 200
        assert c_math.json()["source_node"] == "pure-hcir"
        assert "12 * 12 = 144" in c_math.json()["response_text"]

        # Register agent via REST, delegate via natural language /v1/chat, verify isolation
        reg_resp = client.post(
            "/v1/kernel/agents/register",
            headers=_headers("tenant_x"),
            json={"name": "solver_x", "capabilities": ["math"]},
        )
        assert reg_resp.status_code == 200
        assert reg_resp.json()["ok"] is True

        c_del = client.post(
            "/v1/chat",
            headers=_headers("tenant_x"),
            json={"session_id": "s1", "text": "delegate compute 9 * 9 to solver_x"},
        )
        assert c_del.status_code == 200
        assert "9 * 9 = 81" in c_del.json()["response_text"]

        # Tenant Y must not see tenant X's agent
        list_y = client.get("/v1/kernel/agents", headers=_headers("tenant_y"))
        assert list_y.status_code == 200
        assert list_y.json()["count"] == 0

        # Tenant X can delete its registered agent
        del_x = client.delete("/v1/kernel/agents/solver_x", headers=_headers("tenant_x"))
        assert del_x.status_code == 200
        assert del_x.json()["ok"] is True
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

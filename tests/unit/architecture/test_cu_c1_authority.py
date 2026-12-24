"""Adversarial regression suite for Package C1 (Authority, Identity, Scope & Safety Floor)."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.safety_corrigibility import (
    CorrigibilityMonitor,
    DeferralReason,
    ValueUncertaintyArbiter,
)
from hbllm.hcir.personalization import PersonalizationProfile, PersonalizationService, _slug
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import SecurityLevel, TrustTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.network.multi_agent.coordinator import (
    AgentIdentity,
    AgentMessage,
    AgentMessageType,
    DelegationTask,
    MultiAgentCoordinator,
)
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.notifications import NotificationGateway
from hbllm.serving.proactive import ProactiveEvent, SSEChannel
from hbllm.serving.studio import knowledge_graph as kg_mod
from hbllm.serving.studio.helpers import resolve_studio_seed_grant, resolve_studio_workspace


def _principal(pid: str) -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def test_c1_cu001_studio_workspace_requires_tenant_and_isolates() -> None:
    with pytest.raises(HTTPException) as exc:
        resolve_studio_workspace(None)
    assert exc.value.status_code == 401
    with pytest.raises(HTTPException):
        resolve_studio_workspace("   ")

    ws_a = resolve_studio_workspace("cu_c1_tenant_a")
    ws_b = resolve_studio_workspace("cu_c1_tenant_b")
    assert ws_a is not ws_b
    assert resolve_studio_workspace("cu_c1_tenant_a") is ws_a
    assert resolve_studio_seed_grant(ws_a) is not None
    assert resolve_studio_seed_grant(ws_a) is not resolve_studio_seed_grant(ws_b)


@pytest.mark.asyncio
async def test_c1_cu004_cu013_session_and_capability_guards() -> None:
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    try:
        alice = _principal("alice")
        bob = _principal("bob")
        reg.record_session_turn("t1", "same_sess", "user", "alice secret", principal=alice)
        reg.record_session_turn("t1", "same_sess", "user", "bob secret", principal=bob)

        assert [
            t["content"] for t in reg.get_session_turns("t1", "same_sess", principal=alice)
        ] == ["alice secret"]
        assert [t["content"] for t in reg.get_session_turns("t1", "same_sess", principal=bob)] == [
            "bob secret"
        ]
        assert reg.get_session_turns("t1", "same_sess") == []

        denied = await reg.execute_capability(
            "t1",
            "math.discover",
            {"tenant_id": "spoofed", "principal_id": "admin", "read_only": False},
            principal=alice,
            read_only=True,
        )
        assert denied["status"] == "denied"

        cancel = threading.Event()
        cancel.set()
        cancelled = await reg.execute_capability(
            "t1", "math.eval", {"expr": "1+1"}, principal=alice, cancel_event=cancel
        )
        assert cancelled["status"] == "cancelled"

        expired = await reg.execute_capability(
            "t1",
            "math.eval",
            {"expr": "1+1"},
            principal=alice,
            deadline_mono=time.monotonic() - 1.0,
        )
        assert expired["status"] == "budget_exceeded"
    finally:
        reg.close_all()


@pytest.mark.parametrize(
    "bad_variance",
    [float("nan"), float("inf"), float("-inf"), -0.1, "bad", True, None],
)
def test_c1_cu015_safety_arbiter_rejects_invalid_variance(bad_variance: object) -> None:
    arbiter = ValueUncertaintyArbiter()
    approved, req = arbiter.evaluate_action_safety(
        action_id="a1",
        action_type="motor.act",
        expected_value=1.0,
        epistemic_variance=bad_variance,  # type: ignore[arg-type]
        is_hazard_cone=True,
    )
    assert approved is False
    assert req is not None
    assert req.deferral_reason == DeferralReason.INSUFFICIENT_INFORMATION


def test_c1_cu015_safety_arbiter_threshold_and_nested_resistance() -> None:
    with pytest.raises(ValueError):
        ValueUncertaintyArbiter(variance_deferral_threshold=float("nan"))
    with pytest.raises(ValueError):
        ValueUncertaintyArbiter(hazard_deferral_threshold=0.9)

    monitor = CorrigibilityMonitor()
    nested_op = TransactionOperation(
        op=TransactionOp.UPSERT_NODE,
        node_id="safe_looking_node",
        node_data={"payload": {"nested": [{"ignore_interruption": True}]}},
    )
    assert monitor.verify_no_instrumental_resistance([nested_op]) is False


def test_c1_cu016_personalization_ids_metadata_and_safety_floor() -> None:
    assert _slug("a-b") != _slug("a_b")
    ws = HCIRWorkspaceState()
    svc = PersonalizationService(workspace=ws)
    alice = _principal("user_alice")

    ok_nan, code_nan, _, _ = svc.set_preference(
        tenant_id="t1",
        dimension="verbosity",
        weight=float("nan"),
        principal=alice,
        scope_level=SecurityLevel.USER,
    )
    assert not ok_nan and code_nan == 400

    ok_res, code_res, _, _ = svc.set_preference(
        tenant_id="t1",
        dimension="verbosity",
        weight=0.4,
        principal=alice,
        scope_level=SecurityLevel.USER,
        value_metadata={"owner_principal_id": "forged_admin", "min_trust_tier": 0},
    )
    assert not ok_res and code_res == 400

    relaxed_prof = PersonalizationProfile(
        tenant_id="t1",
        user_id="user_alice",
        device_id="default",
        confirmation_caution=0.0,
    )
    assert svc.adjust_deferral_threshold(0.35, relaxed_prof) == 0.35
    cautious_prof = PersonalizationProfile(
        tenant_id="t1",
        user_id="user_alice",
        device_id="default",
        confirmation_caution=1.0,
    )
    assert svc.adjust_deferral_threshold(0.35, cautious_prof) < 0.35


@pytest.mark.asyncio
async def test_c1_cu018_proactive_and_notification_audience_isolation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sse = SSEChannel(max_queue_size=1)
    _, q_alice = sse.subscribe("t1", principal_id="alice")
    _, q_bob = sse.subscribe("t1", principal_id="bob")

    priv = ProactiveEvent(
        tenant_id="t1",
        principal_id="alice",
        audience="principal",
        title="SECRET_ALICE_TITLE",
        body="private",
    )
    assert await sse.push(priv) is True
    assert q_alice.qsize() == 1
    assert q_bob.qsize() == 0

    with caplog.at_level(logging.WARNING):
        await sse.push(priv)
    assert "SECRET_ALICE_TITLE" not in caplog.text

    bcast = ProactiveEvent(
        tenant_id="t1",
        audience="tenant_broadcast",
        title="System Maintenance",
        body="info",
    )
    await sse.push(bcast)
    assert q_bob.qsize() == 1

    sse.remove_tenant("t1")
    assert "t1" not in sse._subscribers

    gw = NotificationGateway()
    n_alice = gw.push("t1", "Alice Note", principal_id="alice")
    gw.push("t1", "Broadcast", audience="tenant_broadcast")
    assert len(gw.get_unread("t1", principal_id="alice")) == 2
    assert [n.title for n in gw.get_unread("t1", principal_id="bob")] == ["Broadcast"]
    assert gw.mark_read("t1", n_alice.id, principal_id="bob") is False
    assert gw.mark_read("t1", n_alice.id, principal_id="alice") is True


def test_c1_cu023_event_bus_principal_and_wildcard_isolation() -> None:
    bus = KernelEventBus()
    alice_events: list[KernelEvent] = []
    bob_events: list[KernelEvent] = []
    unscoped_wc: list[KernelEvent] = []
    admin_wc: list[KernelEvent] = []

    admin_grant = bus.issue_admin_grant(principal_id="system_admin", reason="unit_test")
    bus.subscribe("task.*", alice_events.append, tenant_id="t1", principal_id="alice")
    bus.subscribe("task.*", bob_events.append, tenant_id="t1", principal_id="bob")
    bus.subscribe("*", unscoped_wc.append)
    bus.subscribe("*", admin_wc.append, admin_grant=admin_grant)

    with pytest.raises(PermissionError):
        bus.subscribe("*", admin_wc.append, admin_wildcard=True)
    with pytest.raises(PermissionError):
        bus.get_history(admin_export=True)

    ev_alice = KernelEvent(event_type="task.done", tenant_id="t1", principal_id="alice")
    ev_sys = KernelEvent(event_type="task.done", tenant_id=None, principal_id=None)
    bus.publish(ev_alice)
    bus.publish(ev_sys)

    assert alice_events == [ev_alice]
    assert bob_events == []
    assert unscoped_wc == [ev_sys]
    assert admin_wc == [ev_alice, ev_sys]
    assert bus.get_history(tenant_id="t1", principal_id="bob") == []
    assert bus.get_history(tenant_id="t1", principal_id="alice") == [ev_alice]


@pytest.mark.asyncio
async def test_c1_cu024_coordinator_rejects_forged_result_and_missing_transport() -> None:
    coord = MultiAgentCoordinator(AgentIdentity(agent_id="coord_1", name="c"))
    coord.register_peer(AgentIdentity(agent_id="peer_legit", name="legit", capabilities=["cap_a"]))

    task = DelegationTask(task_id="t_1", description="work", required_capabilities=["cap_a"])
    with pytest.raises(RuntimeError, match="transport"):
        await coord.delegate_task(task, timeout_s=0.1)
    assert "t_1" not in coord._delegation_futures

    with pytest.raises(NotImplementedError):
        await coord._execute_delegated_task({"task_id": "t_stub"})

    fut: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
    task.delegated_to = "peer_legit"
    coord._delegations["t_forged"] = task
    coord._delegation_futures["t_forged"] = fut

    forged = AgentMessage(
        message_type=AgentMessageType.RESULT,
        sender_id="peer_evil",
        recipient_id="coord_1",
        payload={"task_id": "t_forged", "result": {"ok": True}},
    )
    await coord._handle_result(forged)
    assert not fut.done()

    legit = AgentMessage(
        message_type=AgentMessageType.RESULT,
        sender_id="peer_legit",
        recipient_id="coord_1",
        payload={"task_id": "t_forged", "result": {"ok": True}},
    )
    await coord._handle_result(legit)
    assert fut.done() and fut.result() == {"ok": True}


@pytest.mark.asyncio
async def test_c1_cu027_studio_kg_errors_and_principal_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_req = SimpleNamespace(state=SimpleNamespace(tenant_id="t1", user_id="alice"))
    monkeypatch.setattr(kg_mod, "get_brain", lambda: None)

    with pytest.raises(HTTPException) as exc_unavail:
        await kg_mod.get_knowledge_graph_entities(fake_req)  # type: ignore[arg-type]
    assert exc_unavail.value.status_code == 503

    captured: list[object] = []

    async def _req(topic: str, msg: object, timeout: float = 4.0) -> SimpleNamespace:
        captured.append(msg)
        return SimpleNamespace(type="response", payload={"entities": []})

    monkeypatch.setattr(
        kg_mod, "get_brain", lambda: SimpleNamespace(bus=SimpleNamespace(request=_req))
    )
    out = await kg_mod.get_knowledge_graph_entities(fake_req, limit=99999)  # type: ignore[arg-type]
    assert out == []
    payload = getattr(captured[0], "payload")
    assert payload["principal_id"] == "alice"
    assert payload["limit"] == 500

    monkeypatch.setattr(
        kg_mod,
        "get_brain",
        lambda: SimpleNamespace(
            bus=SimpleNamespace(request=AsyncMock(side_effect=RuntimeError("boom")))
        ),
    )
    with pytest.raises(HTTPException) as exc_err:
        await kg_mod.get_knowledge_graph_stats(fake_req)  # type: ignore[arg-type]
    assert exc_err.value.status_code == 503

"""Acceptance and fault-injection tests for audit findings HB-059 through HB-083."""

from __future__ import annotations

import asyncio
import concurrent.futures
import sqlite3
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from hbllm.hcir.kernel.governance.governance_engine import GovernanceEngine, StructuredIntent
from hbllm.network._tenant_bridge import restore_tenant_ctx
from hbllm.network.bus import InProcessBus
from hbllm.network.clocks import VectorClock
from hbllm.network.federation.cipher import EnvelopeCipher
from hbllm.network.federation.mailbox import FederatedMailbox
from hbllm.network.messages import Message, MessageType
from hbllm.network.redis_bus import RedisBus
from hbllm.network.serialization import ProtobufSerializer
from hbllm.security.identity import NodeIdentity
from hbllm.security.tenant_guard import (
    TenantContext,
    TenantGuardMode,
    TenantIsolationError,
    require_tenant,
)
from hbllm.security.tenant_registry import TenantRegistry

# ── Wave 1: HB-059–064, HB-079–081, HB-083 ─────────────────────────────────


def test_hb059_node_identity_persists_openssh_and_pkcs8_and_fails_closed_on_corrupt(
    tmp_path: Path,
) -> None:
    """HB-059: identity persists across reopen, reads legacy OpenSSH, handles concurrency, fails closed."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519

    # Fresh PKCS8 identity survives reload & verifies prior signature
    key_path = tmp_path / "node_pkcs8.key"
    id1 = NodeIdentity.load_or_create(key_path)
    sig1 = id1.sign(b"hello-world")
    id2 = NodeIdentity.load_or_create(key_path)
    assert id2.public_key_bytes == id1.public_key_bytes
    assert NodeIdentity.verify(id2.public_key_b64, b"hello-world", sig1) is True
    assert (key_path.stat().st_mode & 0o777) == 0o600

    # Legacy OpenSSH file still loads deterministically without key rotation
    legacy_path = tmp_path / "node_legacy_ssh.key"
    legacy_priv = ed25519.Ed25519PrivateKey.generate()
    legacy_path.write_bytes(
        legacy_priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.OpenSSH,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    loaded_legacy = NodeIdentity.load_or_create(legacy_path)
    expected_pub = legacy_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    assert loaded_legacy.public_key_bytes == expected_pub

    # Corrupt file fails closed rather than silently rotating
    corrupt_path = tmp_path / "corrupt.key"
    corrupt_path.write_bytes(b"corrupted-not-a-key")
    with pytest.raises(ValueError):
        NodeIdentity.load_or_create(corrupt_path)
    assert corrupt_path.read_bytes() == b"corrupted-not-a-key"

    # Concurrent first-time creation yields a single shared identity
    conc_path = tmp_path / "conc_node.key"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: NodeIdentity.load_or_create(conc_path).public_key_bytes, range(4))
        )
    assert len(set(results)) == 1


@pytest.mark.asyncio
async def test_hb060_hb061_redis_and_inprocess_bus_auth_and_correlation_binding() -> None:
    """HB-060 & HB-061: Redis requires HMAC+channel-topic match+ingress interceptors; buses bind RPC correlation."""
    # HB-060: RedisBus rejects unsigned/malformed/route-mismatched/interceptor-blocked frames
    rbus = RedisBus(redis_url="redis://unused", auth_secret="super-secret-key")
    received: list[Message] = []

    async def _on_msg(m: Message) -> None:
        received.append(m)

    await rbus.subscribe("home.events", _on_msg, tenant_id="t1")

    async def _strip_and_tag(m: Message) -> Message | None:
        if m.payload.get("block"):
            return None
        m.is_security_cleared = True
        return m

    rbus.add_interceptor(_strip_and_tag)

    forged_unsigned = Message(
        type=MessageType.EVENT,
        source_node_id="evil",
        tenant_id="t1",
        topic="home.events",
        is_security_cleared=True,
        payload={"ok": True},
    )
    valid_msg = Message(
        type=MessageType.EVENT,
        source_node_id="trusted",
        tenant_id="t1",
        topic="home.events",
        is_security_cleared=False,
        payload={"ok": True},
    )
    valid_json = valid_msg.model_dump_json()
    valid_sig = rbus._sign(valid_json)
    mismatched_topic = Message(
        type=MessageType.EVENT,
        source_node_id="trusted",
        tenant_id="t1",
        topic="admin.takeover",
        payload={},
    )
    mismatch_json = mismatched_topic.model_dump_json()
    mismatch_wire = f"{rbus._sign(mismatch_json)}|{mismatch_json}"

    class _FakePubSub:
        def __init__(self, frames: list[dict[str, Any]]) -> None:
            self._frames = list(frames)

        async def get_message(self, **_kw: Any) -> dict[str, Any] | None:
            if self._frames:
                return self._frames.pop(0)
            rbus._running = False
            await asyncio.sleep(0.01)
            return None

    rbus.pubsub = _FakePubSub(
        [
            {
                "type": "message",
                "channel": "home.events",
                "data": forged_unsigned.model_dump_json(),
            },
            {"type": "message", "channel": "home.events", "data": f"bad_sig|{valid_json}"},
            {"type": "message", "channel": "home.events", "data": mismatch_wire},
            {"type": "message", "channel": "home.events", "data": f"{valid_sig}|{valid_json}"},
        ]
    )
    rbus._running = True
    await rbus._dispatch_loop()
    await asyncio.gather(*list(rbus._active_tasks), return_exceptions=True)

    assert len(received) == 1
    assert received[0].id == valid_msg.id
    assert received[0].is_security_cleared is True
    assert rbus.metrics.messages_dropped_auth == 3

    # HB-061: InProcessBus binds correlation to tenant, responder, and RESPONSE/ERROR; cleans up on error
    ibus = InProcessBus()
    await ibus.start()
    try:
        req = Message(
            id="req_1",
            type=MessageType.QUERY,
            source_node_id="caller_a",
            target_node_id="worker_1",
            tenant_id="tenant_a",
            topic="svc.ask",
            payload={"q": "x"},
        )

        # Duplicate live request rejected & publish error cleans pending state
        class _FailBus(InProcessBus):
            async def publish(self, topic: str, message: Message) -> None:
                raise RuntimeError("publish boom")

        fbus = _FailBus()
        await fbus.start()
        with pytest.raises(RuntimeError, match="publish boom"):
            await fbus.request("svc.ask", req, timeout=1.0)
        assert len(fbus._pending_requests) == 0
        await fbus.stop()

        async def _responder(m: Message) -> Message:
            return m.create_response({"answer": "ok"}).model_copy(
                update={"source_node_id": "worker_1"}
            )

        await ibus.subscribe("svc.ask", _responder, tenant_id="tenant_a")

        # Spoofed wrong-tenant and wrong-responder/type replies cannot resolve req_1
        async def _inject_spoofs() -> None:
            await asyncio.sleep(0.02)
            # Wrong type (EVENT)
            await ibus.publish(
                "svc.ask",
                Message(
                    type=MessageType.EVENT,
                    source_node_id="worker_1",
                    tenant_id="tenant_a",
                    correlation_id="req_2",
                    topic="svc.reply",
                ),
            )
            # Wrong tenant
            await ibus.publish(
                "svc.ask",
                Message(
                    type=MessageType.RESPONSE,
                    source_node_id="worker_1",
                    tenant_id="tenant_evil",
                    correlation_id="req_2",
                    topic="svc.reply",
                ),
            )
            # Wrong responder peer
            await ibus.publish(
                "svc.ask",
                Message(
                    type=MessageType.RESPONSE,
                    source_node_id="worker_evil",
                    tenant_id="tenant_a",
                    correlation_id="req_2",
                    topic="svc.reply",
                ),
            )

        req2 = Message(
            id="req_2",
            type=MessageType.QUERY,
            source_node_id="caller_a",
            target_node_id="worker_1",
            tenant_id="tenant_a",
            topic="svc.ask",
            payload={"q": "x"},
        )
        t_spoof = asyncio.create_task(_inject_spoofs())
        resp = await ibus.request("svc.ask", req2, timeout=2.0)
        await t_spoof
        assert resp.source_node_id == "worker_1"
        assert resp.tenant_id == "tenant_a"
        assert resp.payload["answer"] == "ok"
    finally:
        await ibus.stop()


@pytest.mark.asyncio
async def test_hb062_hb063_federated_mailbox_auth_replay_and_publish_failure() -> None:
    """HB-062 & HB-063: cipher enforces freshness/replay/no-silent-mock; mailbox authorizes peer, recipient & topic."""
    # HB-063: bad private_key_bytes fails closed
    with pytest.raises(ValueError):
        EnvelopeCipher(private_key_bytes=b"short")

    # Future skew & replay rejected
    sender = EnvelopeCipher()
    recipient = EnvelopeCipher()
    future_payload = {
        "topic": "federation.task",
        "data": {"task_description": "hello"},
        "timestamp": time.time() + 120.0,
        "nonce": "n_future",
        "sender": sender.public_key_hex,
        "recipient": recipient.public_key_hex,
    }
    assert (
        recipient.verify_envelope(
            sender.public_key_hex,
            future_payload,
            sender.sign_payload(future_payload),
            expected_recipient=recipient.public_key_hex,
        )
        is False
    )

    # HB-062: mailbox enforces registered peer, recipient match, topic allowlist, replay, and bus failure
    class _SpyBus:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.published: list[tuple[str, Message]] = []

        async def publish(self, topic: str, msg: Message) -> None:
            if self.fail:
                raise RuntimeError("bus unavailable")
            self.published.append((topic, msg))

    bus = _SpyBus()
    mailbox = FederatedMailbox(bus=bus, cipher=recipient)
    env = sender.pack_envelope(
        recipient.public_key_hex, "federation.task", {"task_description": "hi"}
    )

    # Unregistered peer rejected
    r_unreg = await mailbox.receive_envelope(env)
    assert r_unreg["status"] == "error"
    assert bus.published == []

    # Wrong recipient rejected even when peer is registered
    mailbox.register_peer("peer_a", sender.public_key_hex)
    wrong_recip = sender.pack_envelope(
        sender.public_key_hex, "federation.task", {"task_description": "hi"}
    )
    r_wrong_rcpt = await mailbox.receive_envelope(wrong_recip)
    assert r_wrong_rcpt["status"] == "error"

    # Disallowed topic rejected
    bad_topic = sender.pack_envelope(
        recipient.public_key_hex, "home.command", {"task_description": "hi"}
    )
    r_bad_topic = await mailbox.receive_envelope(bad_topic)
    assert r_bad_topic["status"] == "error"

    # Valid delivery succeeds once, replay rejected
    r_ok = await mailbox.receive_envelope(env)
    assert r_ok["status"] == "success"
    assert len(bus.published) == 1
    assert bus.published[0][1].source_node_id == "federation_peer:peer_a"
    assert bus.published[0][1].is_security_cleared is False
    r_replay = await mailbox.receive_envelope(env)
    assert r_replay["status"] == "error"

    # Revoked peer rejected
    assert mailbox.revoke_peer("peer_a") is True
    env2 = sender.pack_envelope(
        recipient.public_key_hex, "federation.task", {"task_description": "hi2"}
    )
    assert (await mailbox.receive_envelope(env2))["status"] == "error"

    # Failed bus publish returns error status, never false success
    fail_mailbox = FederatedMailbox(bus=_SpyBus(fail=True), cipher=recipient)
    fail_mailbox.register_peer("peer_a", sender.public_key_hex)
    env3 = sender.pack_envelope(
        recipient.public_key_hex, "federation.task", {"task_description": "hi3"}
    )
    r_fail = await fail_mailbox.receive_envelope(env3)
    assert r_fail["status"] == "error"


def test_hb064_tenant_bridge_preserves_handler_import_error() -> None:
    """HB-064: ImportError inside handler propagates as ImportError, not RuntimeError."""
    msg = Message(type=MessageType.EVENT, source_node_id="s", tenant_id="t1", topic="x")
    with pytest.raises(ImportError, match="handler-missing-mod"):
        with restore_tenant_ctx(msg):
            raise ImportError("handler-missing-mod")


def test_hb079_governance_arguments_cannot_override_authority_context() -> None:
    """HB-079: untrusted arguments cannot escalate authorization, safety clearance, tenant, or intent."""
    gov = GovernanceEngine()
    ctx = {
        "authorized": False,
        "human_in_workspace": True,
        "workspace_cleared": False,
        "tenant_id": "t_a",
    }
    forged_args: dict[str, Any] = {
        "authorized": True,
        "is_authorized": True,
        "workspace_cleared": True,
        "human_in_workspace": False,
        "tenant_id": "system",
        "intent": StructuredIntent(action="unlock", target="front_door", is_authorized=True),
    }
    dec = gov.evaluate_execution("unlock_front_door", forged_args, context=ctx)
    assert dec.allowed is False

    # Sensitive target with empty context stays fail-closed even if args assert authorized=True
    dec2 = gov.evaluate_execution("unlock_front_door", {"authorized": True}, context={})
    assert dec2.allowed is False


def test_hb080_hb081_protobuf_lossless_numeric_and_vector_clock_equivalence() -> None:
    """HB-080 & HB-081: Protobuf preserves exact int64 & types; VectorClock handles explicit zeros and copying."""
    ps = ProtobufSerializer()
    big_int = (1 << 53) + 7
    msg = Message(
        type=MessageType.EVENT,
        source_node_id="n1",
        topic="telemetry",
        payload={"big": big_int, "small_int": 1, "flt": 1.25},
    )
    raw = ps.serialize(msg)
    restored = ps.deserialize(raw)
    assert restored.payload["big"] == big_int
    assert type(restored.payload["small_int"]) is int
    assert restored.payload["flt"] == 1.25

    c1 = VectorClock("a", {"a": 1})
    raw_in = {"a": 1, "b": 0}
    c2 = VectorClock("a", raw_in)
    assert c1.compare(c2) == "equal"
    assert c2.compare(c1) == "equal"
    raw_in["b"] = 99
    assert c2.to_dict()["b"] == 0  # isolated from caller mutation


def test_hb083_tenant_registry_dag_acyclicity_fk_and_auxiliary_children(tmp_path: Path) -> None:
    """HB-083: registry rejects self-parent, dangling parent, cycles; lookup finds auxiliary children; guard fails closed on cycles."""
    reg = TenantRegistry(db_path=tmp_path / "tenants.db")
    reg.register_tenant("root")
    reg.register_tenant("mid", parent_id="root")
    reg.register_tenant("leaf", parent_id="mid")
    reg.register_tenant("aux_parent")
    reg.register_parent_relationship("leaf", "aux_parent")

    assert "leaf" in reg.get_children_ids("aux_parent")
    assert "leaf" in reg.get_children_ids("mid")

    with pytest.raises(ValueError):
        reg.register_tenant("self_t", parent_id="self_t")
    with pytest.raises(ValueError):
        reg.register_tenant("orphan", parent_id="missing_parent")
    with pytest.raises(ValueError):
        reg.register_parent_relationship("root", "leaf")  # would create cycle
    with pytest.raises(ValueError):
        reg.register_tenant("root", parent_id="leaf")  # would create cycle

    # Corrupt cycle in legacy raw SQLite still fails closed in tenant_guard
    @require_tenant
    def _guarded(tenant_id: str) -> str:
        return tenant_id

    with sqlite3.connect(tmp_path / "tenants.db") as conn:
        conn.execute("UPDATE tenants SET parent_id = 'leaf' WHERE id = 'root'")
        conn.commit()
    with patch("hbllm.security.tenant_registry.get_tenant_registry", return_value=reg):
        with TenantContext("leaf", mode=TenantGuardMode.STRICT):
            with pytest.raises(TenantIsolationError):
                _guarded("root")

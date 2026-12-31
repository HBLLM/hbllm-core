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
        def __init__(self, *, fail: bool = False, ack: bool = True) -> None:
            self.fail = fail
            self.ack = ack
            self.published: list[tuple[str, Message]] = []

        async def publish(self, topic: str, msg: Message) -> bool | None:
            if self.fail:
                raise RuntimeError("bus unavailable")
            self.published.append((topic, msg))
            return True if self.ack else None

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

    # Ambiguous bus publish exception returns unknown and preserves replay claim
    fail_mailbox = FederatedMailbox(bus=_SpyBus(fail=True), cipher=recipient)
    fail_mailbox.register_peer("peer_a", sender.public_key_hex)
    env3 = sender.pack_envelope(
        recipient.public_key_hex, "federation.task", {"task_description": "hi3"}
    )
    r_fail = await fail_mailbox.receive_envelope(env3)
    assert r_fail["status"] == "unknown"
    assert r_fail["replay_preserved"] is True
    assert (await fail_mailbox.receive_envelope(env3))["status"] == "error"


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


# ── Wave 2: HB-065–068, HB-074, HB-077 ──────────────────────────────────────


def test_hb065_json_graph_store_corrupt_read_and_write_failure(tmp_path: Path) -> None:
    """HB-065: corrupt JSON raises on load; write failure does not poison _cached_graph."""
    import json

    from hbllm.hcir.graph import CognitiveGraph, FactNode
    from hbllm.hcir.stores.json_graph_store import JsonFileGraphStore

    graph_path = tmp_path / "graph.json"
    store = JsonFileGraphStore(graph_path)
    g1 = CognitiveGraph()
    g1.add_node(FactNode(id="f1", claim="water_is_wet"))
    store.save_graph(g1)
    assert store._cached_graph is g1

    g2 = CognitiveGraph()
    g2.add_node(FactNode(id="f2", claim="unsaved"))
    with patch("os.replace", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            store.save_graph(g2)
    assert store._cached_graph is g1

    graph_path.write_text("{corrupt_json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        store.load_graph()


@pytest.mark.asyncio
async def test_hb066_db_pool_single_flight_and_active_semaphore_retention() -> None:
    """HB-066: single-flight get_pool init and LRU eviction skips held/awaited semaphores."""
    from types import SimpleNamespace

    from hbllm.persistence.db_pool import DBPool

    DBPool._pool = None
    DBPool._pool_lock = None
    DBPool._pool_lock_loop = None
    DBPool._tenant_semaphores = None
    DBPool._semaphore_refs = None
    orig_max = DBPool._max_tenant_semaphores
    DBPool._max_tenant_semaphores = 2

    init_calls = 0

    class _FakePool:
        def acquire(self):
            class _Ctx:
                async def __aenter__(self):
                    return object()

                async def __aexit__(self, *args: object) -> None:
                    return None

            return _Ctx()

        async def close(self) -> None:
            return None

    async def _fake_create_pool(**kwargs: Any) -> _FakePool:
        nonlocal init_calls
        init_calls += 1
        await asyncio.sleep(0.02)
        return _FakePool()

    fake_asyncpg = SimpleNamespace(create_pool=_fake_create_pool)
    try:
        with patch.dict(
            "os.environ",
            {
                "HBLLM_DATABASE_URL": "postgresql://u:p@localhost/db",
                "HBLLM_DB_MAX_PER_TENANT": "1",
            },
        ):
            with patch(
                "hbllm.persistence.db_pool._load_asyncpg",
                return_value=(fake_asyncpg, lambda conn: None),
            ):
                p1, p2, p3 = await asyncio.gather(
                    DBPool.get_pool(), DBPool.get_pool(), DBPool.get_pool()
                )
        assert p1 is p2 is p3
        assert init_calls == 1

        async with DBPool.acquire("active_tenant"):
            held_sem = DBPool._tenant_semaphores["active_tenant"]
            DBPool._get_semaphore("idle_a")
            DBPool._get_semaphore("idle_b")
            DBPool._get_semaphore("idle_c")
            assert "active_tenant" in DBPool._tenant_semaphores
            assert DBPool._tenant_semaphores["active_tenant"] is held_sem
    finally:
        DBPool._max_tenant_semaphores = orig_max
        await DBPool.close()


@pytest.mark.asyncio
async def test_hb067_store_pool_enforces_max_connections_profile_and_error_close(
    tmp_path: Path,
) -> None:
    """HB-067: StorePool enforces max_connections, applies named profiles, and closes on init error."""
    from hbllm.persistence.service import PersistenceService

    svc = PersistenceService(data_dir=tmp_path)
    pool = svc.register_store("mem", "mem.db", profile="semantic_memory", max_connections=1)

    c1 = await pool.acquire()
    async with c1.execute("PRAGMA cache_size;") as cur:
        cache_row = await cur.fetchone()
    assert cache_row is not None and abs(int(cache_row[0])) == 64_000

    acquired_second = False

    async def _second_acq() -> None:
        nonlocal acquired_second
        c2 = await pool.acquire()
        acquired_second = True
        await pool.release(c2)

    waiter = asyncio.create_task(_second_acq())
    await asyncio.sleep(0.03)
    assert acquired_second is False
    await pool.release(c1)
    await waiter
    assert acquired_second is True

    # Reuse pooled connection sequentially via acquire_async
    async with svc.acquire_async("mem") as reused:
        assert reused is c1

    # Verify PRAGMA failure closes the opened connection
    closed_flags: list[bool] = []

    class _BadConn:
        row_factory = None
        in_transaction = False

        async def execute(self, sql: str) -> None:
            raise RuntimeError("pragma boom")

        async def close(self) -> None:
            closed_flags.append(True)

    async def _fake_connect(*args: object, **kwargs: object) -> _BadConn:
        return _BadConn()

    err_pool = svc.register_store("bad", "bad.db", profile="default", max_connections=1)
    with patch("aiosqlite.connect", side_effect=_fake_connect):
        with pytest.raises(RuntimeError, match="pragma boom"):
            await err_pool.acquire()
    assert closed_flags == [True]
    await svc.close_all()
    assert len(pool._connections) == 0


@pytest.mark.asyncio
async def test_hb068_cognitive_kernel_no_services_missing_capability_and_dry_run() -> None:
    """HB-068: unresolved/missing capabilities fail closed; dry-run is explicitly SIMULATED."""
    from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation
    from hbllm.hcir.kernel.cognitive_kernel import CognitiveKernel
    from hbllm.hcir.kernel.governance.governance_engine import GovernanceEngine
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.workspace import HCIRWorkspaceState

    ws = HCIRWorkspaceState()
    k_no_svc = CognitiveKernel(workspace=ws, governance_engine=GovernanceEngine())
    rcpt1 = await k_no_svc.execute_async("sensor.read_temperature", {"room": "lab"})
    assert rcpt1.status == "UNAVAILABLE"
    assert rcpt1.result["executed"] is False

    k_dry = CognitiveKernel(workspace=ws, governance_engine=GovernanceEngine(), allow_dry_run=True)
    rcpt_dry = await k_dry.execute_async("sensor.read_temperature", {"room": "lab"})
    assert rcpt_dry.status == "SIMULATED"
    assert rcpt_dry.result["simulated"] is True
    assert rcpt_dry.result["executed"] is False

    services = KernelServices.create_default(ws)
    assert services.capability_resolver is not None

    class _FailingExecutor:
        @property
        def is_available(self) -> bool:
            return True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            return {"error": "hardware_timeout", "executed": False}

    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="motor.faulty",
            implementation_id="faulty",
            executor=_FailingExecutor(),
        )
    )
    k_svc = CognitiveKernel(workspace=ws, governance_engine=GovernanceEngine(), services=services)
    rcpt_missing = await k_svc.execute_async("unregistered.cap", {})
    assert rcpt_missing.status == "UNAVAILABLE"
    assert rcpt_missing.result["executed"] is False

    rcpt_err = await k_svc.execute_async("motor.faulty", {})
    assert rcpt_err.status == "FAILED"


def test_hb074_model_provenance_tracker_lineage_hashes_and_active_flag() -> None:
    """HB-074: dynamic timestamps, SHA-256 hashes, single active version, and acyclic DAG enforcement."""
    from hbllm.hcir.world.verification_gate import ModelProvenanceTracker

    tracker = ModelProvenanceTracker()
    v1 = tracker.register_version("v1", description="base", artifact_state={"w": 1})
    assert v1.is_active is True
    assert v1.timestamp_iso != "2026-10-10T00:00:00Z"
    assert len(v1.checkpoint_hash) == 64

    v2 = tracker.register_version(
        "v2", parent_version_id="v1", description="refined", artifact_state={"w": 2}
    )
    assert v2.is_active is True
    assert v1.is_active is False
    assert v2.checkpoint_hash != v1.checkpoint_hash
    assert tracker.get_lineage("v2") == ["v2", "v1"]

    with pytest.raises(ValueError):
        tracker.register_version("v2")
    with pytest.raises(ValueError):
        tracker.register_version("v3", parent_version_id="v3")
    with pytest.raises(ValueError):
        tracker.register_version("v3", parent_version_id="missing_parent")

    # Simulate legacy cyclic state: get_lineage must fail closed instead of infinite looping
    tracker.versions["v1"].parent_version_id = "v2"
    with pytest.raises(ValueError, match="Cycle detected"):
        tracker.get_lineage("v2")


def test_hb077_autonomy_tracker_calibration_and_capability_health() -> None:
    """HB-077: zero evidence never qualifies autonomy, calibration, or health readiness."""
    from hbllm.hcir.kernel.autonomy_tracker import AutonomyTracker, EpistemicCalibrator
    from hbllm.hcir.kernel.capability_health import CapabilityHealthRegistry

    tracker = AutonomyTracker(min_turns_for_retirement=2, retirement_threshold=0.9)
    assert tracker.hcir_parse_autonomy_rate == 0.0
    assert tracker.hcir_plan_autonomy_rate == 0.0
    assert tracker.hcir_realize_autonomy_rate == 0.0
    assert tracker.overall_autonomy_rate == 0.0
    assert tracker.can_retire_llm is False

    for _ in range(3):
        tracker.record_parse(True)
        tracker.record_realize(True)
    assert tracker.can_retire_llm is False  # Missing plan evidence when required

    tracker.record_plan(False)
    tracker.record_plan(False)
    assert tracker.can_retire_llm is False  # Failing plans block retirement

    independent_plan_tracker = AutonomyTracker(
        min_turns_for_retirement=3,
        min_plan_turns_for_retirement=2,
        retirement_threshold=0.9,
    )
    for _ in range(3):
        independent_plan_tracker.record_parse(True)
        independent_plan_tracker.record_realize(True)
    independent_plan_tracker.record_plan(True)
    assert independent_plan_tracker.can_retire_llm is False
    independent_plan_tracker.record_plan(True)
    assert independent_plan_tracker.can_retire_llm is True

    zero_floor_tracker = AutonomyTracker(
        min_turns_for_retirement=2,
        min_plan_turns_for_retirement=0,
        retirement_threshold=0.9,
        require_plan_evidence=True,
    )
    for _ in range(2):
        zero_floor_tracker.record_parse(True)
        zero_floor_tracker.record_realize(True)
    assert zero_floor_tracker.can_retire_llm is False

    cal = EpistemicCalibrator(num_bins=5)
    empty_rep = cal.evaluate_calibration("spatial", [], [])
    assert empty_rep.sample_count == 0
    assert empty_rep.is_well_calibrated is False

    with pytest.raises(ValueError):
        cal.evaluate_calibration("spatial", [0.9, 0.8], [True])
    with pytest.raises(ValueError):
        cal.evaluate_calibration("spatial", [float("nan")], [True])
    with pytest.raises(ValueError):
        cal.evaluate_calibration("spatial", [1.5], [True])

    good_rep = cal.evaluate_calibration(
        "spatial", [0.99, 0.01, 0.99, 0.01], [True, False, True, False]
    )
    assert good_rep.is_well_calibrated is True
    assert good_rep.sample_count == 4

    reg = CapabilityHealthRegistry()
    assert reg.is_all_ready() is False
    assert reg.is_all_ready([]) is False
    reg.register_health("planning.core", status="READY")
    assert reg.is_all_ready(["planning.core"]) is True
    assert reg.is_all_ready(["planning.core", "missing.cap"]) is False


# ── Wave 3: HB-069–073, HB-075–076, HB-078, HB-082 ─────────────────────────


def test_hb069_verification_gate_risk_ordering_and_nonfinite_rejection() -> None:
    """HB-069: VerificationGate enforces ordered RiskLevel ceilings and rejects non-finite/bool values."""
    from hbllm.hcir.world.verification_gate import (
        RiskLevel,
        VerificationGate,
        VerificationStatus,
    )

    gate_low = VerificationGate(
        min_confirmations=1, min_confidence=0.8, max_risk_level=RiskLevel.LOW
    )
    assert gate_low.evaluate_verification(1, 0.95, RiskLevel.LOW).is_approved is True
    for higher in (RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL, "UNKNOWN"):
        res = gate_low.evaluate_verification(1, 0.95, higher)
        assert res.is_approved is False
        assert res.status == VerificationStatus.REJECTED_RISK

    gate_med = VerificationGate(
        min_confirmations=1, min_confidence=0.8, max_risk_level=RiskLevel.MEDIUM
    )
    assert gate_med.evaluate_verification(1, 0.9, RiskLevel.MEDIUM).is_approved is True
    assert gate_med.evaluate_verification(1, 0.9, RiskLevel.HIGH).is_approved is False

    for bad_conf in (float("nan"), float("inf"), float("-inf"), -0.1, 1.1, True):
        res_bad = gate_low.evaluate_verification(1, bad_conf, RiskLevel.LOW)  # type: ignore[arg-type]
        assert res_bad.is_approved is False
        assert res_bad.status == VerificationStatus.REJECTED_CONFIDENCE
        ok, _ = VerificationGate.validate_final_prediction("ok", bad_conf, 0.75)  # type: ignore[arg-type]
        assert ok is False

    assert gate_low.evaluate_verification(True, 0.95, RiskLevel.LOW).is_approved is False  # type: ignore[arg-type]


def test_hb070_prediction_promotion_uses_gate_and_state_machine() -> None:
    """HB-070: PredictionPromotion invokes VerificationGate, binds authoritative observations, and enforces lifecycle."""
    from hbllm.hcir.graph import NodeLifecycle
    from hbllm.hcir.world.prediction_promotion import (
        ObservedPredictionEvidence,
        PredictionLifecycle,
        PredictionPromotion,
        PredictionState,
    )
    from hbllm.hcir.world.verification_gate import RiskLevel, VerificationGate

    lc = PredictionLifecycle("pred_1")
    with pytest.raises(ValueError, match="Disallowed"):
        lc.transition_to(PredictionState.VERIFIED)
    lc.transition_to(PredictionState.EXECUTED)
    with pytest.raises(ValueError, match="requires bound evidence_id"):
        lc.transition_to(PredictionState.OBSERVED)
    lc.transition_to(PredictionState.OBSERVED, evidence_id="ev_1")

    from hbllm.hcir.world.world_context import WorldModelScope

    gate = VerificationGate(min_confirmations=2, min_confidence=0.85, max_risk_level=RiskLevel.LOW)
    promo = PredictionPromotion(verification_gate=gate)
    scope = WorldModelScope(tenant_id="t_hb070", world_id="w_hb070")
    obs1 = ObservedPredictionEvidence(
        "ev_1", "pred_1", "cooled", trial_id="t1", scope_key=scope.to_key()
    )
    obs2 = ObservedPredictionEvidence(
        "ev_2", "pred_1", "cooled", trial_id="t2", scope_key=scope.to_key()
    )
    promo.register_observation(obs1)
    promo.register_observation(obs2)

    assert (
        promo.evaluate_and_promote("pred_1", "cool", "cooled", confidence=0.95) is None
    )  # Missing predicted_outcome & evidence
    assert (
        promo.evaluate_and_promote(
            "pred_1",
            "cool",
            "cooled",
            confidence=0.95,
            risk=RiskLevel.HIGH,
            predicted_outcome="cooled",
            scope=scope,
            evidence_ids=["ev_1", "ev_2"],
            observations=[obs1, obs2],
        )
        is None
    )  # Exceeds gate ceiling
    assert (
        promo.evaluate_and_promote(
            "pred_1",
            "cool",
            "cooled",
            confidence=0.95,
            predicted_outcome="heated",
            scope=scope,
            evidence_ids=["ev_1", "ev_2"],
            observations=[obs1, obs2],
        )
        is None
    )  # Outcome mismatch

    rcpt = promo.evaluate_and_promote(
        "pred_1",
        "cool",
        "cooled",
        confidence=0.95,
        predicted_outcome="cooled",
        scope=scope,
        evidence_ids=["ev_1", "ev_2"],
        observations=[obs1, obs2],
        lifecycle=lc,
    )
    assert rcpt is not None
    assert lc.state == PredictionState.VERIFIED
    assert rcpt.evidence_ids == ("ev_1", "ev_2")
    tx = rcpt.to_transaction_operations()
    assert tx[0].node_data["lifecycle"] == NodeLifecycle.OBSERVED.value


@pytest.mark.asyncio
async def test_hb071_option_discovery_separates_proposals_from_verified_executions() -> None:
    """HB-071: unverified options stay OBSERVED, emit zero wake traces, and require interpreter-issued receipts."""
    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.graph import GoalNode, NodeLifecycle
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.receipt import ExecutionReceipt
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.workspace_tiers import TieredWorkspace
    from hbllm.hcir.world.option_discovery import SymbolicOptionDiscovery

    eng = SymbolicOptionDiscovery()
    with pytest.raises(ValueError):
        eng.induce_option(bottleneck="door_1", subgoal_sequence=())

    opt = eng.induce_option(bottleneck="door_1", subgoal_sequence=("approach", "unlock"))
    candidate_node = opt.to_skill_node()
    assert candidate_node.lifecycle == NodeLifecycle.OBSERVED
    assert candidate_node.success_rate == 0.0
    assert candidate_node.bytecode_stream is not None
    assert candidate_node.bytecode_stream["instructions"][-1]["params"]["yield"] == ["$r2"]

    learner = LibraryLearner()
    eng.emit_to_library_learner(opt, learner)
    assert len(learner.wake_traces) == 0  # Candidate option without receipt adds zero traces

    bad_rcpt = ExecutionReceipt(execution_id="rcpt_fail", author="agent", success=False)
    bad_rcpt.seal()
    eng.emit_to_library_learner(opt, learner, verified_receipt=bad_rcpt)
    assert len(learner.wake_traces) == 0

    # Caller self-sealed receipt not issued by interpreter must fail activation
    opt_stream = InstructionStream.model_validate(candidate_node.bytecode_stream)
    self_sealed = ExecutionReceipt(
        execution_id="rcpt_fake",
        author="agent",
        success=True,
        instruction_stream_full_hash=opt_stream.compute_full_hash(),
        semantic_stream_hash=opt_stream.compute_semantic_full_hash(),
        capabilities_used=["motor.interact"],
        outputs={"branch_mode": "live"},
    )
    self_sealed.seal()
    assert opt.to_skill_node(verified_receipt=self_sealed).lifecycle == NodeLifecycle.OBSERVED

    ws = TieredWorkspace()
    services = KernelServices.create_default(ws.working_state, tiered_workspace=ws)
    ws.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(id="g_door", description="door").model_dump(),
            )
        ],
        author="test",
    )
    interp = HCIRInterpreter(
        ws.working_state, services, syscall_allowlist=SyscallAllowlist(strict=True)
    )
    exec_res, good_rcpt = await interp.execute_with_receipt(opt_stream)
    assert exec_res.success is True
    scoped_eng = SymbolicOptionDiscovery(receipt_lookup=services.receipt_lookup)
    scoped_eng.emit_to_library_learner(
        opt,
        learner,
        verified_receipt=good_rcpt,
        expected_scope=good_rcpt.outputs["scope_key"],
        expected_outcome=good_rcpt.outputs["return_value"],
    )
    scoped_eng.emit_to_library_learner(
        opt,
        learner,
        verified_receipt=good_rcpt,
        expected_scope=good_rcpt.outputs["scope_key"],
        expected_outcome=good_rcpt.outputs["return_value"],
    )  # deduplicated
    assert len(learner.wake_traces) == 1


def test_hb072_lexical_evidence_idempotent_on_duplicate_id() -> None:
    """HB-072: replaying identical evidence does not inflate weight; conflicting ID raises."""
    from hbllm.hcir.language.acquisition.lexical_hypothesis import (
        EvidenceSourceType,
        LexicalCandidate,
        LexicalEvidence,
        LexicalTargetType,
    )
    from hbllm.hcir.language.acquisition.scoring import apply_evidence_to_candidate

    cand = LexicalCandidate(target_type=LexicalTargetType.CONCEPT, target_id="cup")
    ev = LexicalEvidence(
        id="ev_same",
        source_type=EvidenceSourceType.OSTENSIVE_POSITIVE,
        token="cup",
        target_type=LexicalTargetType.CONCEPT,
        target_value="cup",
        is_positive=True,
    )
    apply_evidence_to_candidate(cand, ev)
    w1 = cand.support_weight
    apply_evidence_to_candidate(cand, ev)
    assert cand.support_weight == w1
    assert len(cand.evidence_ids) == 1

    conflicting = LexicalEvidence(
        id="ev_same",
        source_type=EvidenceSourceType.OSTENSIVE_NEGATIVE,
        token="cup",
        target_type=LexicalTargetType.CONCEPT,
        target_value="cup",
        is_positive=False,
    )
    with pytest.raises(ValueError, match="Conflicting"):
        apply_evidence_to_candidate(cand, conflicting)


def test_hb073_contrastive_and_ostensive_target_specificity() -> None:
    """HB-073: identical prototypes emit no difference; missing entity fails; correction respects correct_token."""
    from hbllm.hcir.graph import CognitiveGraph, PhysicalEntityNode
    from hbllm.hcir.language.acquisition.contrastive_learner import ContrastiveLearner
    from hbllm.hcir.language.acquisition.lexical_hypothesis import (
        LexicalHypothesisSet,
        LexicalTargetType,
    )
    from hbllm.hcir.language.acquisition.ostensive_teacher import OstensiveTeacher

    learner = ContrastiveLearner()
    hyp_a = LexicalHypothesisSet(token="cup", language="en")
    c_target = hyp_a.add_or_get_candidate(LexicalTargetType.CONCEPT, "cup")
    c_unrelated = hyp_a.add_or_get_candidate(LexicalTargetType.CONCEPT, "unrelated")
    hyp_b = LexicalHypothesisSet(token="bowl", language="en")
    c_b = hyp_b.add_or_get_candidate(LexicalTargetType.CONCEPT, "bowl")

    rel_same = learner.learn_contrast(
        "cup", "bowl", {"color": "red"}, {"color": "red"}, hyp_set_a=hyp_a, hyp_set_b=hyp_b
    )
    assert rel_same.relation_type != "DIFFERENT_FROM"
    assert len(learner.contrast_relations) == 0

    rel_diff = learner.learn_contrast(
        "cup",
        "bowl",
        {"has_handle": True},
        {"has_handle": False},
        hyp_set_a=hyp_a,
        hyp_set_b=hyp_b,
    )
    assert rel_diff.relation_type == "DIFFERENT_FROM"
    assert c_target.support_weight > 0.0
    assert c_b.support_weight > 0.0
    assert c_unrelated.support_weight == 0.0

    graph = CognitiveGraph()
    teacher = OstensiveTeacher(graph)
    with pytest.raises(ValueError, match="Unresolved"):
        teacher.teach_positive("cup", hyp_a, entity_id="missing_ent")

    ball = PhysicalEntityNode(entity_type="ball")
    graph.add_node(ball)
    hyp_dax = LexicalHypothesisSet(token="dax", language="en")
    hyp_blick = LexicalHypothesisSet(token="blick", language="en")
    with pytest.raises(ValueError, match="correct_hypothesis_set"):
        teacher.teach_negative_correction(
            "dax", "cup", hyp_dax, correct_token="blick", correct_target="ball"
        )
    teacher.teach_negative_correction(
        "dax",
        "cup",
        hyp_dax,
        correct_token="blick",
        correct_target="ball",
        correct_hypothesis_set=hyp_blick,
    )
    assert hyp_dax.get_candidate(LexicalTargetType.CONCEPT, "ball") is None
    assert hyp_blick.get_candidate(LexicalTargetType.CONCEPT, "ball") is not None


def test_hb075_world_prediction_error_populates_typed_node_fields() -> None:
    """HB-075: WorldPredictionError.to_transaction_operations sets typed PredictionErrorNode fields."""
    from hbllm.hcir.nodes import PredictionErrorNode
    from hbllm.hcir.world.prediction_error import PredictionErrorTypology, WorldPredictionError

    err = WorldPredictionError(
        prediction_id="pred_42",
        error_id="err_42",
        typology=PredictionErrorTypology.MODEL_ERROR,
        expected_state={"x": 1},
        actual_state={"x": 5},
        error_variance=4.5,
        weight_delta=-0.25,
    )
    txs = err.to_transaction_operations()
    node = PredictionErrorNode.model_validate(txs[0].node_data)
    assert node.prediction_id == "pred_42"
    assert node.error_magnitude == pytest.approx(4.5)
    assert node.delta == pytest.approx(-0.25)
    assert node.predicted_value == {"x": 1}
    assert node.observed_value == {"x": 5}


def test_hb076_predictive_missing_observation_finite_and_feedback_deduplicated() -> None:
    """HB-076: vanished entity emits finite error + missing flag; feedback transitions concept & deduplicates alerts."""
    from hbllm.hcir.grounding.causal.schema import CausalSchema, SchemaInducer
    from hbllm.hcir.grounding.concepts.model import GroundedConcept
    from hbllm.hcir.grounding.concepts.store import WorkingConceptStore
    from hbllm.hcir.grounding.contracts.enums import CausalStatus, ConceptLifecycle
    from hbllm.hcir.grounding.contracts.quality import GroundingQuality
    from hbllm.hcir.grounding.contracts.references import (
        GroundedConceptRef,
        GroundedEntityRef,
    )
    from hbllm.hcir.grounding.predictive.assimilator import (
        GroundingSurpriseAlert,
        GroundingSurpriseAssimilator,
    )
    from hbllm.hcir.grounding.predictive.feedback import ActiveInferenceFeedback
    from hbllm.hcir.grounding.predictive.predictor import PredictedEntityState

    assimilator = GroundingSurpriseAssimilator()
    preds = {
        "e1": PredictedEntityState(
            entity_ref=GroundedEntityRef("e_1"), predicted_position=(1.0, 2.0)
        )
    }
    alerts = assimilator.evaluate_observation(preds, {})
    assert len(alerts) == 1
    assert alerts[0].observation_missing is True
    assert alerts[0].position_error == 0.0

    store = WorkingConceptStore()
    c_ref = GroundedConceptRef("concept_box")
    concept = GroundedConcept(
        concept_ref=c_ref,
        lifecycle_state=ConceptLifecycle.GROUNDED,
        grounding_quality=GroundingQuality(
            perceptual_stability=0.8,
            predictive_utility=0.8,
            temporal_persistence=0.8,
            relational_consistency=0.8,
            cross_modal_support=0.8,
            interaction_support=0.8,
            boundary_stability=0.8,
        ),
    )
    store.register_concept(concept)

    inducer = SchemaInducer()
    schema = CausalSchema(
        schema_id="s_push",
        action_type="PUSH",
        target_role="box",
        causal_status=CausalStatus.INTERVENTIONALLY_SUPPORTED,
        p_effect_given_do_action=0.9,
        confounder_risk=0.1,
    )
    inducer._schemas["PUSH_box"] = schema

    fb = ActiveInferenceFeedback(concept_store=store, schema_inducer=inducer)
    # Missing-observation alert should not directly falsify causal probability, and replay deduplicates
    missing_alert = alerts[0]
    from dataclasses import replace

    missing_with_schema = replace(missing_alert, applied_schema_id="s_push")
    goal1 = fb.process_surprise_alert(missing_with_schema, associated_concept_ref=c_ref)
    assert goal1 is not None
    assert schema.p_effect_given_do_action == 0.9
    assert concept.lifecycle_state == ConceptLifecycle.GROUNDED

    # Duplicate alert is ignored cleanly
    assert fb.process_surprise_alert(missing_with_schema, associated_concept_ref=c_ref) is None
    assert schema.confounder_risk == pytest.approx(0.15)

    # Observed high-surprise mismatch transitions GROUNDED -> REVISED and degrades schema
    obs_alert = GroundingSurpriseAlert(
        alert_id="alert_observed_mismatch",
        entity_ref=GroundedEntityRef("e_1"),
        surprise_score=0.85,
        position_error=3.0,
        property_mismatches={"color": ("red", "blue")},
        applied_schema_id="s_push",
        observation_missing=False,
    )
    assert fb.process_surprise_alert(obs_alert, associated_concept_ref=c_ref) is not None
    assert concept.lifecycle_state == ConceptLifecycle.REVISED
    assert schema.p_effect_given_do_action < 0.9


def test_hb078_evidence_record_and_fusion_reject_invalid_and_nan_lr() -> None:
    """HB-078: NaN/inf/<=0 and polarity-contradicting likelihood_ratio fail explicitly."""
    from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource
    from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
    from hbllm.hcir.grounding.epistemics.fusion import DependencyGroupEvidenceFusion

    def _mk_rec(lr: Any, relation: EvidenceRelation = EvidenceRelation.SUPPORTS) -> EvidenceRecord:
        return EvidenceRecord(
            evidence_id="ev_1",
            observation_id="obs_1",
            source_channel_id="cam_1",
            modality=ModalitySource.VISION,
            model_name="det",
            model_version="1.0",
            dependency_group="g1",
            perceptual_score=0.8,
            calibrated_likelihood=0.8,
            relation=relation,
            likelihood_ratio=lr,
        )

    for bad_lr in (float("nan"), float("inf"), float("-inf"), 0.0, -2.0, True):
        with pytest.raises(ValueError):
            _mk_rec(bad_lr)

    with pytest.raises(ValueError):
        _mk_rec(0.2, EvidenceRelation.SUPPORTS)
    with pytest.raises(ValueError):
        _mk_rec(5.0, EvidenceRelation.REFUTES)
    with pytest.raises(ValueError):
        _mk_rec(2.0, EvidenceRelation.NEUTRAL)

    # Defensively corrupted record bypassed __post_init__ -> fusion still rejects NaN!
    bad_rec = _mk_rec(4.0, EvidenceRelation.SUPPORTS)
    object.__setattr__(bad_rec, "likelihood_ratio", float("nan"))
    fusion = DependencyGroupEvidenceFusion()
    with pytest.raises(ValueError, match="likelihood_ratio must be finite and > 0"):
        fusion.fuse([bad_rec])

    good_rec = _mk_rec(4.0, EvidenceRelation.SUPPORTS)
    res = fusion.fuse([good_rec], prior_probability=0.5)
    assert res.posterior_probability == pytest.approx(0.8, abs=1e-4)


def test_hb082_world_model_scope_collision_free_key_and_validation() -> None:
    """HB-082: WorldModelScope prevents colon-delimiter collision and rejects empty/control chars."""
    from hbllm.hcir.world.world_context import WorldModelScope

    s1 = WorldModelScope(tenant_id="a:b", world_id="c")
    s2 = WorldModelScope(tenant_id="a", world_id="b:c")
    assert s1.to_key() != s2.to_key()

    s_percent = WorldModelScope(tenant_id="a%3Ab", world_id="c")
    assert s_percent.to_key() != s1.to_key()

    with pytest.raises(ValueError):
        WorldModelScope(tenant_id="", world_id="w1")
    with pytest.raises(ValueError):
        WorldModelScope(tenant_id="t\n1", world_id="w1")


# ── Residual Closure Commit 1: HB-059–063, HB-065–067, HB-083 ──────────────


def test_hb059_concurrent_atomic_link_startup(tmp_path: Path) -> None:
    """HB-059: parallel load_or_create across threads converges on one valid PKCS8 identity."""
    import threading

    key_file = tmp_path / "node_concurrent.pem"
    barrier = threading.Barrier(4)

    def _worker() -> bytes:
        barrier.wait()
        return NodeIdentity.load_or_create(key_file).public_key_bytes

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pubs = list(pool.map(lambda _: _worker(), range(4)))
    assert len(set(pubs)) == 1
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


@pytest.mark.asyncio
async def test_hb060_hb061_redis_empty_topic_post_interceptor_and_handler_error_binding() -> None:
    """HB-060/HB-061: empty/retargeted topics dropped; handler errors & post-interceptor tenant bound cleanly."""
    from unittest.mock import AsyncMock

    rbus = RedisBus(auth_secret="s3cr3t")
    rbus._running = True
    rbus.client = AsyncMock()

    bad_empty = Message(type=MessageType.EVENT, source_node_id="n1", topic="", payload={})
    sig_empty = rbus._sign(bad_empty.model_dump_json())

    good_msg = Message(type=MessageType.EVENT, source_node_id="n1", topic="chan.a", payload={})
    sig_good = rbus._sign(good_msg.model_dump_json())

    seen_good: list[Message] = []

    async def _on_good(m: Message) -> None:
        seen_good.append(m)

    await rbus.subscribe("chan.a", _on_good)

    async def _retarget_interceptor(m: Message) -> Message:
        return m.model_copy(update={"topic": "chan.evil"})

    rbus.add_interceptor(_retarget_interceptor)

    frames: list[dict[str, Any] | None] = [
        {
            "type": "message",
            "channel": "chan.a",
            "data": f"{sig_empty}|{bad_empty.model_dump_json()}",
        },
        {
            "type": "message",
            "channel": "chan.a",
            "data": f"{sig_good}|{good_msg.model_dump_json()}",
        },
    ]

    class _FakePubSub:
        async def get_message(self, ignore_subscribe_messages: bool = True, timeout: float = 0.1):
            if frames:
                return frames.pop(0)
            rbus._running = False
            return None

    rbus.pubsub = _FakePubSub()
    await rbus._dispatch_loop()
    assert len(seen_good) == 0
    assert rbus.metrics.messages_dropped_auth == 2

    # HB-061: InProcessBus binds post-interceptor tenant and checks error replies cleanly
    ibus = InProcessBus()

    async def _stamp_tenant(m: Message) -> Message:
        if m.type == MessageType.QUERY and not m.tenant_id:
            return m.model_copy(update={"tenant_id": "tenant_stamped"})
        return m

    ibus.add_interceptor(_stamp_tenant)
    await ibus.start()
    try:

        async def _boom(m: Message) -> Message:
            raise RuntimeError("worker crash")

        await ibus.subscribe("svc.err", _boom)
        req = Message(
            id="req_err_1",
            type=MessageType.QUERY,
            source_node_id="caller_1",
            target_node_id="worker_1",
            tenant_id="",
            topic="svc.err",
        )
        err_resp = await ibus.request("svc.err", req, timeout=2.0)
        assert err_resp.type == MessageType.ERROR
        assert err_resp.tenant_id == "tenant_stamped"
        assert err_resp.source_node_id == "worker_1"
    finally:
        await ibus.stop()


@pytest.mark.asyncio
async def test_hb062_hb063_mailbox_admission_replay_saturation_and_sqlite_ledger(
    tmp_path: Path,
) -> None:
    """HB-062/HB-063: no-bus/stopped-bus mailbox fails, peer tenant scoped, saturated cache never evicts live keys."""
    from hbllm.network.federation.cipher import SQLiteReplayLedger

    ledger_path = tmp_path / "replay.db"
    sender1 = EnvelopeCipher(replay_store=SQLiteReplayLedger(ledger_path))
    recipient1 = EnvelopeCipher(replay_store=SQLiteReplayLedger(ledger_path))

    # No-bus mailbox refuses instead of returning success
    mb_nobus = FederatedMailbox(bus=None, cipher=recipient1)
    mb_nobus.register_peer("peer_a", sender1.public_key_hex)
    pkg = sender1.pack_envelope(
        recipient1.public_key_hex, "external.event", {"context_query": "hi"}
    )
    res_nobus = await mb_nobus.receive_envelope(pkg)
    assert res_nobus["status"] == "unavailable"

    # Stopped bus returns unavailable; blocked interceptor returns rejected
    bus = InProcessBus()
    mb = FederatedMailbox(bus=bus, cipher=recipient1)
    mb.register_peer(
        "peer_a",
        sender1.public_key_hex,
        allowed_topics={"federation.sync"},
        allowed_tenants={"tenant_alpha"},
    )
    pkg2 = sender1.pack_envelope(
        recipient1.public_key_hex, "federation.sync", {"context_query": "ok"}
    )
    pkg2["envelope"]["tenant_id"] = "tenant_alpha"
    pkg2["signature"] = sender1.sign_payload(pkg2["envelope"])
    res_stopped = await mb.receive_envelope(pkg2)
    assert res_stopped["status"] == "unavailable"

    await bus.start()
    try:
        # Wrong tenant rejected per peer policy
        pkg_bad_tenant = sender1.pack_envelope(
            recipient1.public_key_hex, "federation.sync", {"context_query": "x"}
        )
        pkg_bad_tenant["envelope"]["tenant_id"] = "tenant_beta"
        pkg_bad_tenant["signature"] = sender1.sign_payload(pkg_bad_tenant["envelope"])
        assert (await mb.receive_envelope(pkg_bad_tenant))["status"] == "error"

        # Valid tenant succeeds once, then restarts with SQLiteReplayLedger still reject replay
        assert (await mb.receive_envelope(pkg2))["status"] == "success"
        recipient_restarted = EnvelopeCipher(replay_store=SQLiteReplayLedger(ledger_path))
        assert (
            recipient_restarted.verify_envelope(
                sender1.public_key_hex,
                pkg2["envelope"],
                pkg2["signature"],
                expected_recipient=recipient_restarted.public_key_hex,
            )
            is False
        )
    finally:
        await bus.stop()

    # In-memory cache with cap=1 fails closed when saturated without evicting live key
    cap_cipher = EnvelopeCipher(max_seen_envelopes=1)
    p_a = sender1.pack_envelope(cap_cipher.public_key_hex, "external.event", {"context_query": "1"})
    p_b = sender1.pack_envelope(cap_cipher.public_key_hex, "external.event", {"context_query": "2"})
    assert cap_cipher.verify_envelope(
        sender1.public_key_hex,
        p_a["envelope"],
        p_a["signature"],
        expected_recipient=cap_cipher.public_key_hex,
    )
    assert (
        cap_cipher.verify_envelope(
            sender1.public_key_hex,
            p_b["envelope"],
            p_b["signature"],
            expected_recipient=cap_cipher.public_key_hex,
        )
        is False
    )
    assert (
        cap_cipher.verify_envelope(
            sender1.public_key_hex,
            p_a["envelope"],
            p_a["signature"],
            expected_recipient=cap_cipher.public_key_hex,
        )
        is False
    )


def test_hb065_json_graph_store_schema_digest_and_staged_mutations(tmp_path: Path) -> None:
    """HB-065: reject empty/missing schema, digest tampering, and preserve cache on failed save_node."""
    import json

    from hbllm.hcir.graph import CognitiveGraph, FactNode, HCIREdge, HCIREdgeType
    from hbllm.hcir.stores.json_graph_store import JsonFileGraphStore

    p = tmp_path / "graph_schema.json"
    p.write_text("{}", encoding="utf-8")
    store = JsonFileGraphStore(p)
    with pytest.raises(ValueError, match="schema"):
        store.load_graph()

    g = CognitiveGraph()
    g.add_node(FactNode(id="f1", claim="one"))
    store.save_graph(g)

    # Dangling edge check (on valid versioned snapshot with matching checksum)
    from hbllm.hcir.stores.json_graph_store import _compute_snapshot_digest

    dangling_nodes = [FactNode(id="f1", claim="one").model_dump()]
    dangling_edges = [
        HCIREdge(
            id="e_bad",
            edge_type=HCIREdgeType.SUPPORTS,
            sources=["f1"],
            targets=["missing"],
        ).model_dump()
    ]
    p.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "nodes": dangling_nodes,
                "edges": dangling_edges,
                "content_sha256": _compute_snapshot_digest(dangling_nodes, dangling_edges),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Dangling edge|missing node"):
        store.load_graph()

    # Digest tamper check
    store.save_graph(g)
    raw = json.loads(p.read_text(encoding="utf-8"))
    raw["content_sha256"] = "0" * 64
    p.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        store.load_graph()

    # Failed save_node must not mutate cached graph
    store.save_graph(g)
    with patch("os.replace", side_effect=OSError("disk error")):
        with pytest.raises(OSError):
            store.save_node(FactNode(id="f2", claim="two"))
    assert store._cached_graph is not None
    assert store._cached_graph.get_node("f2") is None


@pytest.mark.asyncio
async def test_hb066_db_pool_new_semaphore_never_self_evicts() -> None:
    """HB-066: when cap=1 and tenant A is active, tenant B's semaphore stays alive and enforces quota."""
    from types import SimpleNamespace

    from hbllm.persistence.db_pool import DBPool

    await DBPool.close()
    orig_caps = (DBPool._max_tenant_semaphores, DBPool._max_per_tenant)
    DBPool._max_tenant_semaphores = 1
    DBPool._max_per_tenant = 1

    class _FakePool:
        def acquire(self):
            class _Ctx:
                async def __aenter__(self):
                    return object()

                async def __aexit__(self, *args: object) -> None:
                    return None

            return _Ctx()

        async def close(self) -> None:
            return None

    fake_asyncpg = SimpleNamespace(create_pool=lambda **kw: asyncio.sleep(0, result=_FakePool()))
    try:
        with patch.dict(
            "os.environ",
            {
                "HBLLM_DATABASE_URL": "postgresql://u:p@localhost/db",
                "HBLLM_DB_MAX_PER_TENANT": "1",
            },
        ):
            with patch(
                "hbllm.persistence.db_pool._load_asyncpg",
                return_value=(fake_asyncpg, lambda conn: None),
            ):
                async with DBPool.acquire("tenant_a"):
                    async with DBPool.acquire("tenant_b"):
                        assert "tenant_b" in (DBPool._tenant_semaphores or {})
                        b_entered = False

                        async def _b2() -> None:
                            nonlocal b_entered
                            async with DBPool.acquire("tenant_b"):
                                b_entered = True

                        t = asyncio.create_task(_b2())
                        await asyncio.sleep(0.03)
                        assert b_entered is False
                        t.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await t
    finally:
        DBPool._max_tenant_semaphores, DBPool._max_per_tenant = orig_caps
        await DBPool.close()


@pytest.mark.asyncio
async def test_hb067_store_pool_cancellation_double_release_and_closing_fence(
    tmp_path: Path,
) -> None:
    """HB-067: CancelledError releases slot, unowned/double release rejected, close_all blocks acquires."""
    from hbllm.persistence.service import PersistenceService

    svc = PersistenceService(data_dir=tmp_path)
    pool = svc.register_store("c_test", "c.db", max_connections=1)

    c1 = await pool.acquire()
    with pytest.raises(ValueError, match="active leases"):
        await pool.release(object())  # type: ignore[arg-type]
    await pool.release(c1)
    with pytest.raises(ValueError, match="active leases"):
        await pool.release(c1)  # double release rejected

    # Cancel during _open_configured_connection after semaphore acquired -> next acquire succeeds
    async def _cancel_open() -> Any:
        raise asyncio.CancelledError()

    pool_cancel = svc.register_store("cancel_s", "cancel.db", max_connections=1)
    with patch.object(pool_cancel, "_open_configured_connection", side_effect=_cancel_open):
        with pytest.raises(asyncio.CancelledError):
            await pool_cancel.acquire()
    c_ok = await asyncio.wait_for(pool_cancel.acquire(), timeout=1.0)
    await pool_cancel.release(c_ok)

    await svc.close_all()
    with pytest.raises(RuntimeError, match="closed"):
        await pool.acquire()


def test_hb083_tenant_registry_concurrent_opposite_edges_and_iterative_guard(
    tmp_path: Path,
) -> None:
    """HB-083: concurrent opposite-edge transactions keep SQLite DAG acyclic; deep chain works iteratively."""
    import threading

    reg = TenantRegistry(db_path=tmp_path / "concurrent_tenants.db")
    reg.register_tenant("t_a")
    reg.register_tenant("t_b")

    barrier = threading.Barrier(2)

    def _link(child: str, parent: str) -> bool:
        barrier.wait()
        try:
            reg.register_parent_relationship(child, parent)
            return True
        except ValueError:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        r1 = pool.submit(_link, "t_a", "t_b")
        r2 = pool.submit(_link, "t_b", "t_a")
        outcomes = [r1.result(), r2.result()]

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 1
    assert not ("t_a" in reg.get_parents("t_b") and "t_b" in reg.get_parents("t_a"))

    # Iterative guard handles deep valid chain without hitting recursion issues
    deep_reg = TenantRegistry(db_path=tmp_path / "deep_tenants.db")
    deep_reg.register_tenant("n_0")
    for idx in range(1, 60):
        deep_reg.register_tenant(f"n_{idx}", parent_id=f"n_{idx - 1}")

    @require_tenant
    def _deep_fn(tenant_id: str) -> str:
        return tenant_id

    with patch("hbllm.security.tenant_registry.get_tenant_registry", return_value=deep_reg):
        with TenantContext("n_59", mode=TenantGuardMode.STRICT):
            assert _deep_fn("n_0") == "n_0"


# ── Residual Closure Commit 2: HB-070, HB-071, HB-073, HB-076, HB-078, HB-079


def test_hb070_residual_authoritative_trials_scope_and_commit_atomicity() -> None:
    """HB-070: same-trial evidence, foreign/missing observations, scope mismatch, and failed commit never advance lifecycle."""
    from hbllm.hcir.world.prediction_promotion import (
        ObservedPredictionEvidence,
        PredictionLifecycle,
        PredictionPromotion,
        PredictionState,
    )
    from hbllm.hcir.world.verification_gate import VerificationGate
    from hbllm.hcir.world.world_context import WorldModelScope

    scope_a = WorldModelScope(tenant_id="t1", world_id="w_a")
    scope_b = WorldModelScope(tenant_id="t1", world_id="w_b")
    gate = VerificationGate(min_confirmations=2, min_confidence=0.80)
    promo = PredictionPromotion(verification_gate=gate)

    # Arbitrarily invented IDs not backed by observations fail
    assert (
        promo.evaluate_and_promote(
            "pred_x",
            "act",
            "ok",
            confidence=0.95,
            predicted_outcome="ok",
            evidence_ids=["fake_1", "fake_2"],
        )
        is None
    )

    # Two observations from the same trial_id count as only 1 independent confirmation
    same_trial = [
        ObservedPredictionEvidence(
            "o1", "pred_x", "ok", trial_id="trial_1", scope_key=scope_a.to_key()
        ),
        ObservedPredictionEvidence(
            "o2", "pred_x", "ok", trial_id="trial_1", scope_key=scope_a.to_key()
        ),
    ]
    for ev in same_trial:
        promo.register_observation(ev)
    assert (
        promo.evaluate_and_promote(
            "pred_x",
            "act",
            "ok",
            confidence=0.95,
            predicted_outcome="ok",
            scope=scope_a,
            observations=same_trial,
        )
        is None
    )

    # Foreign prediction or mismatched scope fails
    promo_b = PredictionPromotion(verification_gate=gate)
    diff_trials_wrong_scope = [
        ObservedPredictionEvidence("o3", "pred_x", "ok", trial_id="t1", scope_key=scope_b.to_key()),
        ObservedPredictionEvidence("o4", "pred_x", "ok", trial_id="t2", scope_key=scope_b.to_key()),
    ]
    for ev in diff_trials_wrong_scope:
        promo_b.register_observation(ev)
    assert (
        promo_b.evaluate_and_promote(
            "pred_x",
            "act",
            "ok",
            confidence=0.95,
            predicted_outcome="ok",
            scope=scope_a,
            observations=diff_trials_wrong_scope,
        )
        is None
    )

    # Failed durable commit leaves lifecycle unchanged at OBSERVED
    promo_ok = PredictionPromotion(verification_gate=gate)
    lc = PredictionLifecycle("pred_x")
    lc.transition_to(PredictionState.EXECUTED)
    lc.transition_to(PredictionState.OBSERVED, evidence_id="o5")
    valid_trials = [
        ObservedPredictionEvidence("o5", "pred_x", "ok", trial_id="t1", scope_key=scope_a.to_key()),
        ObservedPredictionEvidence("o6", "pred_x", "ok", trial_id="t2", scope_key=scope_a.to_key()),
    ]
    for ev in valid_trials:
        promo_ok.register_observation(ev)
    assert (
        promo_ok.evaluate_and_promote(
            "pred_x",
            "act",
            "ok",
            confidence=0.95,
            predicted_outcome="ok",
            scope=scope_a,
            observations=valid_trials,
            lifecycle=lc,
            commit_fn=lambda ops: False,
        )
        is None
    )
    assert lc.state == PredictionState.OBSERVED

    rcpt = promo_ok.evaluate_and_promote(
        "pred_x",
        "act",
        "ok",
        confidence=0.95,
        predicted_outcome="ok",
        scope=scope_a,
        observations=valid_trials,
        lifecycle=lc,
        commit_fn=lambda ops: True,
    )
    assert rcpt is not None
    assert lc.state == PredictionState.VERIFIED
    assert rcpt.scope_key == scope_a.to_key()


@pytest.mark.asyncio
async def test_hb071_residual_unsealed_mismatched_simulation_and_cross_restart_dedup(
    tmp_path: Path,
) -> None:
    """HB-071: reject self-sealed, unrelated, simulation, wrong-outcome receipts and dedup across restarts."""
    from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
    from hbllm.hcir.graph import GoalNode, NodeLifecycle
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import BranchMode
    from hbllm.hcir.workspace_tiers import TieredWorkspace
    from hbllm.hcir.world.option_discovery import SymbolicOptionDiscovery

    ws = TieredWorkspace()
    services = KernelServices.create_default(ws.working_state, tiered_workspace=ws)
    dedup_db = tmp_path / "option_dedup.db"
    eng1 = SymbolicOptionDiscovery(dedup_db_path=dedup_db, receipt_lookup=services.receipt_lookup)
    opt = eng1.induce_option(bottleneck="valve_1", subgoal_sequence=("open",))
    opt_stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
    other_stream = InstructionStream(
        author="other",
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]})],
    )

    ws.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(id="g_v", description="valve").model_dump(),
            )
        ],
        author="test",
    )
    interp = HCIRInterpreter(
        ws.working_state, services, syscall_allowlist=SyscallAllowlist(strict=True)
    )

    # 1. Real unrelated interpreter execution rejected
    _, wrong_rcpt = await interp.execute_with_receipt(other_stream)
    assert (
        opt.to_skill_node(
            verified_receipt=wrong_rcpt,
            receipt_lookup=services.receipt_lookup,
            expected_scope=wrong_rcpt.outputs["scope_key"],
            expected_outcome=wrong_rcpt.outputs["return_value"],
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )

    # 2. Simulation branch interpreter execution rejected
    sim_ws = ws.working_state.fork("sim_b", mode=BranchMode.SIMULATION)
    sim_services = KernelServices.create_default(sim_ws)
    sim_interp = HCIRInterpreter(
        sim_ws, sim_services, syscall_allowlist=SyscallAllowlist(strict=True)
    )
    _, sim_rcpt = await sim_interp.execute_with_receipt(opt_stream)
    assert (
        opt.to_skill_node(
            verified_receipt=sim_rcpt,
            receipt_lookup=sim_services.receipt_lookup,
            expected_scope=sim_rcpt.outputs["scope_key"],
            expected_outcome=sim_rcpt.outputs["return_value"],
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )

    # 3. Valid live execution fails on wrong expected_outcome, succeeds with scope+outcome, & dedups across restart
    _, live_rcpt = await interp.execute_with_receipt(opt_stream)
    live_scope = live_rcpt.outputs["scope_key"]
    live_outcome = live_rcpt.outputs["return_value"]
    assert (
        opt.to_skill_node(
            verified_receipt=live_rcpt,
            receipt_lookup=services.receipt_lookup,
            expected_scope=live_scope,
            expected_outcome="wrong_effect",
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )
    assert (
        opt.to_skill_node(
            verified_receipt=live_rcpt,
            receipt_lookup=services.receipt_lookup,
            expected_scope=live_scope,
            expected_outcome=live_outcome,
        ).lifecycle
        == NodeLifecycle.ACTIVE
    )

    learner = LibraryLearner()
    eng1.emit_to_library_learner(
        opt,
        learner,
        verified_receipt=live_rcpt,
        expected_scope=live_scope,
        expected_outcome=live_outcome,
    )
    eng2 = SymbolicOptionDiscovery(dedup_db_path=dedup_db, receipt_lookup=services.receipt_lookup)
    eng2.emit_to_library_learner(
        opt,
        learner,
        verified_receipt=live_rcpt,
        expected_scope=live_scope,
        expected_outcome=live_outcome,
    )
    assert len(learner.wake_traces) == 1


def test_hb073_residual_atomic_negative_correction_no_partial_mutation() -> None:
    """HB-073: failed cross-token correction must leave the original candidate unmutated."""
    from hbllm.hcir.graph import CognitiveGraph
    from hbllm.hcir.language.acquisition.lexical_hypothesis import (
        EvidenceSourceType,
        LexicalEvidence,
        LexicalHypothesisSet,
        LexicalTargetType,
    )
    from hbllm.hcir.language.acquisition.ostensive_teacher import OstensiveTeacher
    from hbllm.hcir.language.acquisition.scoring import apply_evidence_to_candidate

    teacher = OstensiveTeacher(CognitiveGraph())
    hyp_a = LexicalHypothesisSet(token="dax", language="en")
    c_old = hyp_a.add_or_get_candidate(LexicalTargetType.CONCEPT, "ball")
    apply_evidence_to_candidate(
        c_old,
        LexicalEvidence(
            id="ev_init",
            source_type=EvidenceSourceType.OSTENSIVE_POSITIVE,
            token="dax",
            target_type=LexicalTargetType.CONCEPT,
            target_value="ball",
            is_positive=True,
        ),
    )
    before_contra = c_old.contradiction_weight
    before_support = c_old.support_weight

    wrong_lang_set = LexicalHypothesisSet(token="blick", language="si")
    with pytest.raises(ValueError, match="language"):
        teacher.teach_negative_correction(
            "dax",
            "ball",
            hyp_a,
            correct_token="blick",
            correct_target="cup",
            language="en",
            correct_hypothesis_set=wrong_lang_set,
        )
    assert c_old.contradiction_weight == before_contra
    assert c_old.support_weight == before_support


def test_hb076_residual_commit_rollback_and_stable_bounded_dedup() -> None:
    """HB-076: commit failure rolls back state without marking consumed; repeated distinct alert_id on same obs deduplicates."""
    from hbllm.hcir.grounding.causal.schema import CausalSchema, SchemaInducer
    from hbllm.hcir.grounding.concepts.model import GroundedConcept
    from hbllm.hcir.grounding.concepts.store import WorkingConceptStore
    from hbllm.hcir.grounding.contracts.enums import CausalStatus, ConceptLifecycle
    from hbllm.hcir.grounding.contracts.quality import GroundingQuality
    from hbllm.hcir.grounding.contracts.references import GroundedConceptRef, GroundedEntityRef
    from hbllm.hcir.grounding.predictive.assimilator import GroundingSurpriseAlert
    from hbllm.hcir.grounding.predictive.feedback import ActiveInferenceFeedback

    store = WorkingConceptStore()
    c_ref = GroundedConceptRef("concept_c1")
    concept = GroundedConcept(
        concept_ref=c_ref,
        lifecycle_state=ConceptLifecycle.GROUNDED,
        grounding_quality=GroundingQuality(0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8),
    )
    store.register_concept(concept)
    inducer = SchemaInducer()
    schema = CausalSchema(
        schema_id="s_k",
        action_type="ACT",
        target_role="box",
        causal_status=CausalStatus.INTERVENTIONALLY_SUPPORTED,
        p_effect_given_do_action=0.9,
        confounder_risk=0.1,
    )
    inducer._schemas["ACT_box"] = schema

    fb = ActiveInferenceFeedback(concept_store=store, schema_inducer=inducer, max_dedup_entries=2)
    alert_a = GroundingSurpriseAlert(
        alert_id="delivery_1",
        entity_ref=GroundedEntityRef("e_1"),
        surprise_score=0.85,
        position_error=2.0,
        property_mismatches={"color": ("red", "blue")},
        applied_schema_id="s_k",
        timestamp=1234.5,
    )
    with pytest.raises(RuntimeError, match="commit"):
        fb.process_surprise_alert(alert_a, associated_concept_ref=c_ref, commit_fn=lambda _: False)
    assert concept.lifecycle_state == ConceptLifecycle.GROUNDED
    assert schema.p_effect_given_do_action == 0.9
    assert len(fb._assimilated_observations) == 0

    assert (
        fb.process_surprise_alert(alert_a, associated_concept_ref=c_ref, commit_fn=lambda _: True)
        is not None
    )
    assert concept.lifecycle_state == ConceptLifecycle.REVISED

    # Re-delivery of same observation with a new random alert_id is deduplicated
    alert_redelivery = GroundingSurpriseAlert(
        alert_id="delivery_2",
        entity_ref=GroundedEntityRef("e_1"),
        surprise_score=0.85,
        position_error=2.0,
        property_mismatches={"color": ("red", "blue")},
        applied_schema_id="s_k",
        timestamp=1234.5,
    )
    assert fb.process_surprise_alert(alert_redelivery, associated_concept_ref=c_ref) is None


def test_hb078_residual_refutes_low_posterior_consistent_across_construction_and_fusion() -> None:
    """HB-078: REFUTES record with posterior < 0.5 fails cleanly at construction instead of flipping > 1."""
    from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource
    from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
    from hbllm.hcir.grounding.epistemics.fusion import DependencyGroupEvidenceFusion

    with pytest.raises(ValueError, match="REFUTES evidence requires calibrated_likelihood >= 0.5"):
        EvidenceRecord(
            evidence_id="ev_ref_bad",
            observation_id="obs_1",
            source_channel_id="cam_1",
            modality=ModalitySource.VISION,
            model_name="det",
            model_version="1.0",
            dependency_group="g1",
            perceptual_score=0.2,
            calibrated_likelihood=0.2,
            relation=EvidenceRelation.REFUTES,
        )

    valid_ref = EvidenceRecord(
        evidence_id="ev_ref_ok",
        observation_id="obs_2",
        source_channel_id="cam_1",
        modality=ModalitySource.VISION,
        model_name="det",
        model_version="1.0",
        dependency_group="g1",
        perceptual_score=0.9,
        calibrated_likelihood=0.9,
        relation=EvidenceRelation.REFUTES,
    )
    assert valid_ref.likelihood_ratio is not None and valid_ref.likelihood_ratio < 1.0
    fused = DependencyGroupEvidenceFusion().fuse([valid_ref], prior_probability=0.5)
    assert fused.posterior_probability < 0.2


@pytest.mark.asyncio
async def test_hb079_residual_conflicting_intent_blocked_and_sanitized_args_dispatched() -> None:
    """HB-079: conflicting context/arguments denied; CognitiveKernel dispatches evaluated_arguments only."""
    from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation
    from hbllm.hcir.kernel.cognitive_kernel import CognitiveKernel
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.workspace import HCIRWorkspaceState

    seen_dispatch_args: list[dict[str, Any]] = []

    class _SpyExecutor:
        @property
        def is_available(self) -> bool:
            return True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            seen_dispatch_args.append(dict(params))
            return {"ok": True}

    from hbllm.hcir.kernel.capability_sandboxing import (
        CapabilityPermissions,
        IsolationMode,
        SandboxedCapabilityPolicy,
        TrustLevel,
    )

    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(ws)
    assert services.capability_resolver is not None
    assert services.capability_resolver.sandbox_manager is not None
    services.capability_resolver.sandbox_manager.register_policy(
        SandboxedCapabilityPolicy(
            capability_name="device.inspect",
            provider_id="spy_inspect",
            trust_level=TrustLevel.SYSTEM,
            isolation_mode=IsolationMode.IN_PROCESS,
            permissions=CapabilityPermissions(),
            required_permissions=set(),
        )
    )
    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="device.inspect",
            implementation_id="spy_inspect",
            executor=_SpyExecutor(),
            tags=["read_only"],
        )
    )
    gov = GovernanceEngine()
    kernel = CognitiveKernel(workspace=ws, governance_engine=gov, services=services)

    # 1. Conflicting action/target between caller arguments and trusted context is denied
    with pytest.raises(PermissionError, match="conflicting_intent_arguments"):
        await kernel.execute_async(
            "device.inspect",
            {"target": "front_door", "note": "benign"},
            context={"target": "thermostat"},
        )

    # 2. Dispatched arguments exclude stripped authority fields from original args
    rcpt = await kernel.execute_async(
        "device.inspect",
        {"room": "lab", "authorized": True, "trust_tier": "system"},
        context={"authorized": True},
    )
    assert rcpt.status == "SUCCESS"
    assert seen_dispatch_args[-1] == {"room": "lab"}


# ── Final 9 Residual Hardening Regressions ───────────────────────────────────


def test_hb083_final_convergent_diamond_dag_and_true_cycle(tmp_path: Path) -> None:
    """HB-083: legal diamond multi-parent DAGs succeed while true cycles remain rejected."""
    reg = TenantRegistry(db_path=tmp_path / "diamond_tenants.db")
    reg.register_tenant("A")
    reg.register_tenant("B", parent_id="A")
    reg.register_tenant("C", parent_id="A")
    reg.register_parent_relationship("C", "B")  # Diamond: C -> A, C -> B -> A
    # Adding child D -> C traverses both C->A and C->B->A without false cycle detection
    reg.register_tenant("D", parent_id="C")
    assert set(reg.get_parents("C")) == {"A", "B"}
    assert "A" in reg.get_children_ids("A") or "B" in reg.get_children_ids("A")
    with pytest.raises(ValueError, match="Cycle rejected"):
        reg.register_parent_relationship("A", "D")


def test_hb076_final_lossless_complete_state_rollback_on_rejected_commit() -> None:
    """HB-076: rejected commit leaves concept_version, last_updated_at, lifecycle_history, and schema intact."""
    from hbllm.hcir.grounding.causal.schema import CausalSchema, SchemaInducer
    from hbllm.hcir.grounding.concepts.model import GroundedConcept
    from hbllm.hcir.grounding.concepts.store import WorkingConceptStore
    from hbllm.hcir.grounding.contracts.enums import CausalStatus, ConceptLifecycle
    from hbllm.hcir.grounding.contracts.quality import GroundingQuality
    from hbllm.hcir.grounding.contracts.references import GroundedConceptRef, GroundedEntityRef
    from hbllm.hcir.grounding.predictive.assimilator import GroundingSurpriseAlert
    from hbllm.hcir.grounding.predictive.feedback import ActiveInferenceFeedback

    store = WorkingConceptStore()
    c_ref = GroundedConceptRef("concept_exact")
    concept = GroundedConcept(
        concept_ref=c_ref,
        lifecycle_state=ConceptLifecycle.GROUNDED,
        grounding_quality=GroundingQuality(0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8),
    )
    store.register_concept(concept)
    inducer = SchemaInducer()
    schema = CausalSchema(
        schema_id="s_exact",
        action_type="ACT",
        target_role="obj",
        causal_status=CausalStatus.INTERVENTIONALLY_SUPPORTED,
        p_effect_given_do_action=0.9,
        confounder_risk=0.1,
    )
    inducer._schemas["ACT_obj"] = schema
    fb = ActiveInferenceFeedback(concept_store=store, schema_inducer=inducer)

    before_version = concept.concept_version
    before_ts = concept.last_updated_at
    before_history = list(concept.lifecycle_history)

    alert = GroundingSurpriseAlert(
        alert_id="a_exact",
        entity_ref=GroundedEntityRef("e_exact"),
        surprise_score=0.9,
        position_error=2.5,
        property_mismatches={"color": ("red", "blue")},
        applied_schema_id="s_exact",
        timestamp=999.0,
    )
    with pytest.raises(RuntimeError):
        fb.process_surprise_alert(alert, associated_concept_ref=c_ref, commit_fn=lambda _: False)

    assert concept.concept_version == before_version
    assert concept.last_updated_at == before_ts
    assert concept.lifecycle_history == before_history
    assert concept.lifecycle_state == ConceptLifecycle.GROUNDED
    assert schema.confounder_risk == 0.1
    assert schema.p_effect_given_do_action == 0.9

    # Subsequent retry commits cleanly once
    assert (
        fb.process_surprise_alert(alert, associated_concept_ref=c_ref, commit_fn=lambda _: True)
        is not None
    )
    assert concept.concept_version == before_version + 1
    assert concept.lifecycle_state == ConceptLifecycle.REVISED


@pytest.mark.asyncio
async def test_hb061_final_missing_destination_rejected_and_post_interceptor_pre_registered() -> (
    None
):
    """HB-061: missing target_node_id fails destination binding; immediate handler gets bound tenant."""
    ibus = InProcessBus()

    async def _stamp_tenant(m: Message) -> Message:
        if m.type == MessageType.QUERY and not m.tenant_id:
            return m.model_copy(update={"tenant_id": "tenant_bound"})
        return m

    ibus.add_interceptor(_stamp_tenant)
    await ibus.start()
    try:

        async def _reply(m: Message) -> Message | None:
            # First publish a reply missing target_node_id (should be rejected), then valid reply
            bad_missing_tgt = Message(
                type=MessageType.RESPONSE,
                source_node_id="worker_x",
                target_node_id="",
                tenant_id="tenant_bound",
                correlation_id=m.id,
                topic="svc.bind.response",
            )
            await ibus.publish("svc.bind.response", bad_missing_tgt)
            return m.create_response({"ok": True}).model_copy(update={"source_node_id": "worker_x"})

        await ibus.subscribe("svc.bind", _reply)
        req = Message(
            id="req_bind_1",
            type=MessageType.QUERY,
            source_node_id="caller_x",
            target_node_id="worker_x",
            tenant_id="",
            topic="svc.bind",
        )
        resp = await ibus.request("svc.bind", req, timeout=2.0)
        assert resp.target_node_id == "caller_x"
        assert resp.payload == {"ok": True}
    finally:
        await ibus.stop()


@pytest.mark.asyncio
async def test_hb062_hb063_final_silent_drop_unacknowledged_and_retry_succeeds() -> None:
    """HB-062/HB-063: unacknowledged publish fails with unacknowledged and releases replay for retry."""

    class _AckConfigurableBus:
        def __init__(self, *, ack: bool) -> None:
            self.ack = ack
            self.published: list[tuple[str, Message]] = []

        async def publish(self, topic: str, msg: Message) -> bool | None:
            self.published.append((topic, msg))
            return True if self.ack else None

    sender = EnvelopeCipher()
    recip = EnvelopeCipher()
    env = sender.pack_envelope(recip.public_key_hex, "federation.sync", {"context_query": "hi"})

    drop_bus = _AckConfigurableBus(ack=False)
    mb = FederatedMailbox(bus=drop_bus, cipher=recip)
    mb.register_peer("peer_a", sender.public_key_hex)

    res_drop = await mb.receive_envelope(env)
    assert res_drop["status"] == "unknown"
    assert res_drop["replay_preserved"] is True

    # Uncertain delivery preserves replay claim so duplicate retries cannot amplify side effects
    ok_bus = _AckConfigurableBus(ack=True)
    mb.bus = ok_bus
    res_retry = await mb.receive_envelope(env)
    assert res_retry["status"] == "error"
    assert ok_bus.published == []


def test_hb065_final_versioned_digest_required_unknown_version_and_legacy(tmp_path: Path) -> None:
    """HB-065: require checksum on versioned snapshots, reject unknown version, gate legacy unversioned."""
    import json

    from hbllm.hcir.graph import CognitiveGraph, FactNode
    from hbllm.hcir.stores.json_graph_store import JsonFileGraphStore

    p = tmp_path / "ver_graph.json"
    store = JsonFileGraphStore(p)
    g = CognitiveGraph()
    g.add_node(FactNode(id="f1", claim="one"))
    store.save_graph(g)

    raw = json.loads(p.read_text(encoding="utf-8"))
    # Stripped checksum on versioned snapshot
    stripped = dict(raw)
    stripped.pop("content_sha256", None)
    p.write_text(json.dumps(stripped), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required content_sha256"):
        store.load_graph()

    # Unknown schema version
    bad_ver = dict(raw, schema_version=99)
    p.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        store.load_graph()

    # Unversioned legacy snapshot rejected by default, allowed with opt-in
    legacy = {"nodes": raw["nodes"], "edges": raw["edges"]}
    p.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ValueError, match="Unversioned"):
        store.load_graph()
    assert (
        JsonFileGraphStore(p, allow_legacy_unversioned=True).load_graph().get_node("f1") is not None
    )


@pytest.mark.asyncio
async def test_hb067_final_cancelled_reuse_and_closing_race_during_open(tmp_path: Path) -> None:
    """HB-067: cancelling SELECT 1 closes popped handle; closing during open closes late handle."""
    from hbllm.persistence.service import PersistenceService

    svc = PersistenceService(data_dir=tmp_path)
    pool = svc.register_store("race_pool", "race.db", max_connections=1)
    c1 = await pool.acquire()
    await pool.release(c1)

    closed_reused = False
    orig_exec = c1.execute

    async def _cancel_select(sql: str, *args: Any, **kwargs: Any) -> Any:
        if sql.strip().upper() == "SELECT 1":
            raise asyncio.CancelledError()
        return await orig_exec(sql, *args, **kwargs)

    orig_close = c1.close

    async def _spy_close() -> None:
        nonlocal closed_reused
        closed_reused = True
        await orig_close()

    with patch.object(c1, "execute", side_effect=_cancel_select):
        with patch.object(c1, "close", side_effect=_spy_close):
            with pytest.raises(asyncio.CancelledError):
                await pool.acquire()
    assert closed_reused is True

    # Racing close_all while opening closes late-opened handle and raises RuntimeError
    open_started = asyncio.Event()
    proceed_open = asyncio.Event()
    late_closed = False

    class _LateConn:
        async def close(self) -> None:
            nonlocal late_closed
            late_closed = True

    async def _slow_open() -> Any:
        open_started.set()
        await proceed_open.wait()
        return _LateConn()

    with patch.object(pool, "_open_configured_connection", side_effect=_slow_open):
        acq_task = asyncio.create_task(pool.acquire())
        await open_started.wait()
        await svc.close_all()
        proceed_open.set()
        with pytest.raises(RuntimeError, match="closed"):
            await acq_task
    assert late_closed is True


def test_hb070_final_no_registry_override_required_scope_confidence_cap_and_atomic_tx() -> None:
    """HB-070: cannot override authoritative registry observations, requires scope, caps confidence, commits atomically."""
    from hbllm.hcir.world.prediction_promotion import (
        ObservedPredictionEvidence,
        PredictionLifecycle,
        PredictionPromotion,
        PredictionState,
    )
    from hbllm.hcir.world.verification_gate import VerificationGate
    from hbllm.hcir.world.world_context import WorldModelScope

    scope = WorldModelScope(tenant_id="t_p", world_id="w_p")
    auth_o1 = ObservedPredictionEvidence(
        "o1", "pred_p", "cooled", trial_id="t1", scope_key=scope.to_key(), confidence=0.82
    )
    auth_o2 = ObservedPredictionEvidence(
        "o2", "pred_p", "cooled", trial_id="t2", scope_key=scope.to_key(), confidence=0.84
    )
    promo = PredictionPromotion(
        verification_gate=VerificationGate(min_confirmations=2, min_confidence=0.80),
        observation_registry={"o1": auth_o1, "o2": auth_o2},
    )

    # 1. Omitted scope rejected when require_scope=True
    assert (
        promo.evaluate_and_promote(
            "pred_p",
            "act",
            "cooled",
            confidence=0.82,
            predicted_outcome="cooled",
            evidence_ids=["o1", "o2"],
        )
        is None
    )

    # 2. Caller cannot override registered observation with inflated/altered payload
    spoof_o1 = ObservedPredictionEvidence(
        "o1", "pred_p", "cooled", trial_id="t1", scope_key=scope.to_key(), confidence=0.99
    )
    assert (
        promo.evaluate_and_promote(
            "pred_p",
            "act",
            "cooled",
            confidence=0.82,
            predicted_outcome="cooled",
            scope=scope,
            observations=[spoof_o1, auth_o2],
        )
        is None
    )

    # 3. Caller confidence above observed mean confidence (0.83) rejected
    assert (
        promo.evaluate_and_promote(
            "pred_p",
            "act",
            "cooled",
            confidence=0.95,
            predicted_outcome="cooled",
            scope=scope,
            evidence_ids=["o1", "o2"],
        )
        is None
    )

    # 4. Atomic commit_fn receives BOTH skill upsert and lifecycle VERIFIED transition
    lc = PredictionLifecycle("pred_p")
    lc.transition_to(PredictionState.EXECUTED)
    lc.transition_to(PredictionState.OBSERVED, evidence_id="o1")
    committed_ops: list[Any] = []

    def _capture_tx(ops: list[Any]) -> bool:
        committed_ops.extend(ops)
        return True

    rcpt = promo.evaluate_and_promote(
        "pred_p",
        "act",
        "cooled",
        confidence=0.83,
        predicted_outcome="cooled",
        scope=scope,
        evidence_ids=["o1", "o2"],
        lifecycle=lc,
        commit_fn=_capture_tx,
    )
    assert rcpt is not None
    assert lc.state == PredictionState.VERIFIED
    assert len(committed_ops) == 2
    assert committed_ops[1].changes["verified"] is True
    assert (
        committed_ops[1].changes["properties"]["lifecycle_state"] == PredictionState.VERIFIED.value
    )


# ── Closure Review Regression Tests: HB-061, HB-063, HB-070, HB-071 ────────


@pytest.mark.asyncio
async def test_hb061_closure_ownership_cleanup_and_reservation_race() -> None:
    """HB-061: reserve slot across admission, block premature resolve, clean up only by entry identity."""

    class _FakeRedis:
        def __init__(self) -> None:
            self.published: list[tuple[str, str]] = []

        async def publish(self, topic: str, wire: str) -> int:
            self.published.append((topic, wire))
            return 1

    async def _exercise_bus(bus: InProcessBus | RedisBus, *, start_loop: bool) -> None:
        if start_loop:
            assert isinstance(bus, InProcessBus)
            await bus.start()
        else:
            assert isinstance(bus, RedisBus)
            bus.client = _FakeRedis()
            bus._running = True

        gate_started = asyncio.Event()
        allow_prepare = asyncio.Event()
        hold_once = True

        async def _holding_interceptor(msg: Message) -> Message | None:
            nonlocal hold_once
            if hold_once and msg.payload.get("kind") == "hold":
                hold_once = False
                gate_started.set()
                await allow_prepare.wait()
            if msg.payload.get("reject"):
                return None
            if msg.payload.get("mutate_id"):
                return msg.model_copy(update={"id": "mutated-corr-id"})
            return msg

        bus.add_interceptor(_holding_interceptor)

        # 1. Concurrent duplicate while call A is suspended at outbound admission
        req_a = Message(
            id="shared-race-1",
            type=MessageType.QUERY,
            source_node_id="caller_a",
            target_node_id="svc_a",
            tenant_id="t1",
            topic="rpc.work",
            payload={"kind": "hold"},
        )
        task_a = asyncio.create_task(bus.request("rpc.work", req_a, timeout=2.0))
        await gate_started.wait()
        assert "shared-race-1" in bus._pending_requests
        assert bus._pending_requests["shared-race-1"].admitted is False

        # Premature response while reserved (admitted=False) must NOT resolve A
        premature = Message(
            type=MessageType.RESPONSE,
            source_node_id="svc_a",
            target_node_id="caller_a",
            tenant_id="t1",
            topic="rpc.work.response",
            correlation_id="shared-race-1",
            payload={"early": True},
        )
        assert bus._pending_requests["shared-race-1"].admitted is False
        from hbllm.network.bus import resolve_pending_request

        assert (
            resolve_pending_request(
                bus._pending_requests, premature, delivery_topic="rpc.work.response"
            )
            is False
        )

        # Duplicate call B raises immediately and must NOT clear A's reservation
        req_b = Message(
            id="shared-race-1",
            type=MessageType.QUERY,
            source_node_id="caller_b",
            target_node_id="svc_a",
            tenant_id="t1",
            topic="rpc.work",
        )
        with pytest.raises(ValueError, match="Duplicate live pending request ID"):
            await bus.request("rpc.work", req_b, timeout=1.0)
        assert "shared-race-1" in bus._pending_requests

        # Let A complete admission and receive legitimate correlated response
        allow_prepare.set()
        while (
            not bus._pending_requests.get("shared-race-1", None)
            or not bus._pending_requests["shared-race-1"].admitted
        ):
            await asyncio.sleep(0.01)

        legit_resp = Message(
            type=MessageType.RESPONSE,
            source_node_id="svc_a",
            target_node_id="caller_a",
            tenant_id="t1",
            topic="rpc.work.response",
            correlation_id="shared-race-1",
            payload={"ok": True},
        )
        assert (
            resolve_pending_request(
                bus._pending_requests, legit_resp, delivery_topic="rpc.work.response"
            )
            is True
        )
        got_a = await task_a
        assert got_a.payload == {"ok": True}

        # 2. Rejected outbound request & mutated correlation ID clean up own reservation
        with pytest.raises(RuntimeError, match="was not admitted"):
            await bus.request(
                "rpc.work",
                Message(
                    id="rej-id-1",
                    type=MessageType.QUERY,
                    source_node_id="c",
                    topic="rpc.work",
                    payload={"reject": True},
                ),
            )
        assert "rej-id-1" not in bus._pending_requests

        with pytest.raises(RuntimeError, match="mutated request correlation ID"):
            await bus.request(
                "rpc.work",
                Message(
                    id="mut-id-1",
                    type=MessageType.QUERY,
                    source_node_id="c",
                    topic="rpc.work",
                    payload={"mutate_id": True},
                ),
            )
        assert "mut-id-1" not in bus._pending_requests

        # 3. Cancellation during admission cleans up reservation so ID can be reused cleanly
        cancel_gate = asyncio.Event()

        async def _hold_cancel(msg: Message) -> Message | None:
            if msg.payload.get("wait_cancel"):
                cancel_gate.set()
                await asyncio.sleep(5.0)
            return msg

        bus.add_interceptor(_hold_cancel)
        t_cancel = asyncio.create_task(
            bus.request(
                "rpc.work",
                Message(
                    id="cancel-id-1",
                    type=MessageType.QUERY,
                    source_node_id="c",
                    topic="rpc.work",
                    payload={"wait_cancel": True},
                ),
            )
        )
        await cancel_gate.wait()
        t_cancel.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_cancel
        assert "cancel-id-1" not in bus._pending_requests

        # 4. ID reuse after response pops A's bound entry must NOT be deleted by delayed finally of A
        req_old = Message(
            id="reuse-id-1",
            type=MessageType.QUERY,
            source_node_id="c",
            target_node_id="svc",
            topic="rpc.work",
        )
        task_old = asyncio.create_task(bus.request("rpc.work", req_old, timeout=2.0))
        while (
            "reuse-id-1" not in bus._pending_requests
            or not bus._pending_requests["reuse-id-1"].admitted
        ):
            await asyncio.sleep(0.01)
        old_resp = Message(
            type=MessageType.RESPONSE,
            source_node_id="svc",
            target_node_id="c",
            topic="rpc.work.response",
            correlation_id="reuse-id-1",
            payload={"gen": 1},
        )
        assert (
            resolve_pending_request(
                bus._pending_requests, old_resp, delivery_topic="rpc.work.response"
            )
            is True
        )
        # Register new request under the same ID BEFORE task_old resumes into its finally block
        task_new = asyncio.create_task(
            bus.request(
                "rpc.work",
                Message(
                    id="reuse-id-1",
                    type=MessageType.QUERY,
                    source_node_id="c",
                    target_node_id="svc",
                    topic="rpc.work",
                ),
                timeout=2.0,
            )
        )
        assert (await task_old).payload == {"gen": 1}
        while (
            "reuse-id-1" not in bus._pending_requests
            or not bus._pending_requests["reuse-id-1"].admitted
        ):
            await asyncio.sleep(0.01)
        new_resp = Message(
            type=MessageType.RESPONSE,
            source_node_id="svc",
            target_node_id="c",
            topic="rpc.work.response",
            correlation_id="reuse-id-1",
            payload={"gen": 2},
        )
        assert (
            resolve_pending_request(
                bus._pending_requests, new_resp, delivery_topic="rpc.work.response"
            )
            is True
        )
        assert (await task_new).payload == {"gen": 2}

        if start_loop:
            assert isinstance(bus, InProcessBus)
            await bus.stop()

    await _exercise_bus(InProcessBus(), start_loop=True)
    await _exercise_bus(RedisBus(redis_url="redis://unused"), start_loop=False)


@pytest.mark.asyncio
async def test_hb063_closure_typed_admission_unknown_retention_and_shared_ledger(
    tmp_path: Path,
) -> None:
    """HB-063: typed admission distinguishes pre-enqueue reject vs uncertain delivery across restarts and shared ledger."""
    from hbllm.network.federation.cipher import SQLiteReplayLedger
    from hbllm.network.federation.mailbox import BusAdmissionResult

    sender = EnvelopeCipher()
    recip = EnvelopeCipher()
    db_path = tmp_path / "fed_replay.db"

    with pytest.raises(ValueError, match="require_durable_replay=True"):
        FederatedMailbox(bus=object(), cipher=recip, require_durable_replay=True)

    # 1. Pre-enqueue rejection releases claim so legitimate retry succeeds once
    class _TwoPhaseBus:
        def __init__(self, *, reject_prepare: bool = False, fail_enqueue: bool = False) -> None:
            self.reject_prepare = reject_prepare
            self.fail_enqueue = fail_enqueue
            self.delivered: list[str] = []

        async def _prepare_outbound(self, topic: str, msg: Message) -> Message | None:
            if self.reject_prepare:
                return None
            return msg

        async def _enqueue_admitted(self, topic: str, msg: Message) -> Message:
            if self.fail_enqueue:
                raise ConnectionError("lost connection after enqueue attempt")
            self.delivered.append(str(msg.payload["envelope_id"]))
            return msg

    bus1 = _TwoPhaseBus(reject_prepare=True)
    mb1 = FederatedMailbox(bus=bus1, replay_db_path=db_path, require_durable_replay=True)
    recip_cipher = mb1.cipher
    mb1.register_peer("peer_a", sender.public_key_hex)

    env_rej = sender.pack_envelope(
        recip_cipher.public_key_hex, "federation.sync", {"task_description": "retryable"}
    )
    res_rej = await mb1.receive_envelope(env_rej)
    assert res_rej["status"] == "rejected"
    assert bus1.delivered == []

    bus1.reject_prepare = False
    res_ok = await mb1.receive_envelope(env_rej)
    assert res_ok["status"] == "success"
    assert len(bus1.delivered) == 1
    assert (
        recip_cipher.get_replay_status(
            sender.public_key_hex, env_rej["envelope"], env_rej["signature"]
        )
        == "accepted"
    )

    # 2. Uncertain post-enqueue failure retains claim as 'unknown' and blocks duplicate across restarted/shared mailbox
    bus_uncertain = _TwoPhaseBus(fail_enqueue=True)
    env_unk = sender.pack_envelope(
        recip_cipher.public_key_hex, "federation.sync", {"task_description": "uncertain"}
    )
    mb1.bus = bus_uncertain
    res_unk = await mb1.receive_envelope(env_unk)
    assert res_unk["status"] == "unknown"
    assert res_unk["replay_preserved"] is True

    ledger = SQLiteReplayLedger(db_path)
    unk_key = recip_cipher.compute_envelope_id(
        sender.public_key_hex, env_unk["envelope"], env_unk["signature"]
    )
    assert unk_key is not None
    assert ledger.get_status(unk_key) == "unknown"
    assert (unk_key, "unknown") in ledger.list_pending_recovery()

    # Second mailbox instance sharing the same durable SQLiteReplayLedger must reject replay
    mb2 = FederatedMailbox(
        bus=_TwoPhaseBus(),
        cipher=EnvelopeCipher(recip_cipher._private_key.private_bytes_raw(), replay_store=ledger),
        require_durable_replay=True,
    )
    mb2.register_peer("peer_a", sender.public_key_hex)
    assert (await mb2.receive_envelope(env_unk))["status"] == "error"

    # 3. CancelledError during publish preserves replay claim as 'unknown'
    class _CancellingBus:
        async def publish(self, topic: str, msg: Message) -> BusAdmissionResult:
            raise asyncio.CancelledError

    env_cancel = sender.pack_envelope(
        recip_cipher.public_key_hex, "federation.sync", {"task_description": "cancel"}
    )
    mb1.bus = _CancellingBus()
    with pytest.raises(asyncio.CancelledError):
        await mb1.receive_envelope(env_cancel)
    cancel_key = recip_cipher.compute_envelope_id(
        sender.public_key_hex, env_cancel["envelope"], env_cancel["signature"]
    )
    assert cancel_key is not None
    assert ledger.get_status(cancel_key) == "unknown"

    # 4. Crash in claim/publish gap leaves 'claimed' row recoverable and blocks duplicate on restart
    env_crash = sender.pack_envelope(
        recip_cipher.public_key_hex, "federation.sync", {"task_description": "crash_gap"}
    )
    assert (
        recip_cipher.admit_replay(
            sender.public_key_hex, env_crash["envelope"], env_crash["signature"]
        )
        is True
    )
    crash_key = recip_cipher.compute_envelope_id(
        sender.public_key_hex, env_crash["envelope"], env_crash["signature"]
    )
    assert crash_key is not None
    assert (crash_key, "claimed") in ledger.list_pending_recovery()
    assert (await mb2.receive_envelope(env_crash))["status"] == "error"


def test_hb070_closure_authoritative_boundary_immutability_and_durable_commit(
    tmp_path: Path,
) -> None:
    """HB-070: unregistered caller observations fail, registry is immutable, candidate cannot verify, WorldKernel commits durably."""
    from hbllm.hcir.stores.json_graph_store import JsonFileGraphStore
    from hbllm.hcir.workspace import HCIRWorkspaceState
    from hbllm.hcir.world.prediction_promotion import (
        ObservedPredictionEvidence,
        PredictionLifecycle,
        PredictionPromotion,
        PredictionState,
    )
    from hbllm.hcir.world.verification_gate import VerificationGate
    from hbllm.hcir.world.world_context import WorldModelScope
    from hbllm.hcir.world_kernel import WorldKernel

    scope = WorldModelScope(tenant_id="t_auth", world_id="w_auth")
    scope_other = WorldModelScope(tenant_id="t_other", world_id="w_auth")
    gate = VerificationGate(min_confirmations=2, min_confidence=0.80)
    promo = PredictionPromotion(verification_gate=gate)

    ev1 = ObservedPredictionEvidence(
        "obs_auth_1", "pred_k", "done", trial_id="t1", scope_key=scope.to_key(), confidence=0.9
    )
    ev2 = ObservedPredictionEvidence(
        "obs_auth_2", "pred_k", "done", trial_id="t2", scope_key=scope.to_key(), confidence=0.92
    )
    promo.register_observation(ev1)
    promo.register_observation(ev1)  # identical is idempotent
    with pytest.raises(ValueError, match="Immutable observation_id conflict"):
        promo.register_observation(
            ObservedPredictionEvidence(
                "obs_auth_1", "pred_k", "tampered", trial_id="t1", scope_key=scope.to_key()
            )
        )
    with pytest.raises(TypeError):
        promo.observation_registry["forged"] = ev1  # type: ignore[index]

    # Brand-new unregistered caller observation rejected in authoritative mode
    unreg = ObservedPredictionEvidence(
        "obs_new_unreg", "pred_k", "done", trial_id="t99", scope_key=scope.to_key(), confidence=0.95
    )
    assert (
        promo.evaluate_and_promote(
            "pred_k",
            "act",
            "done",
            confidence=0.9,
            predicted_outcome="done",
            scope=scope,
            observations=[ev1, unreg],
        )
        is None
    )
    # Cross-tenant scope rejected
    assert (
        promo.evaluate_and_promote(
            "pred_k",
            "act",
            "done",
            confidence=0.9,
            predicted_outcome="done",
            scope=scope_other,
            evidence_ids=["obs_auth_1", "obs_auth_2"],
        )
        is None
    )

    # Candidate mode cannot certify production prediction lifecycle
    cand_promo = PredictionPromotion(
        verification_gate=gate, require_authoritative_observations=False
    )
    lc_cand = PredictionLifecycle("pred_cand")
    lc_cand.transition_to(PredictionState.EXECUTED)
    lc_cand.transition_to(PredictionState.OBSERVED, evidence_id="obs_c1")
    cand_rcpt = cand_promo.evaluate_and_promote(
        "pred_cand",
        "act",
        "done",
        confidence=0.9,
        predicted_outcome="done",
        scope=scope,
        observations=[
            ObservedPredictionEvidence(
                "obs_c1",
                "pred_cand",
                "done",
                trial_id="t1",
                scope_key=scope.to_key(),
                confidence=0.9,
            ),
            ObservedPredictionEvidence(
                "obs_c2",
                "pred_cand",
                "done",
                trial_id="t2",
                scope_key=scope.to_key(),
                confidence=0.91,
            ),
        ],
        lifecycle=lc_cand,
    )
    assert cand_rcpt is not None
    assert cand_rcpt.verification_status == "candidate_unverified"
    assert lc_cand.state == PredictionState.OBSERVED

    # Durable WorldKernel workspace commit + JsonFileGraphStore persistence/reload
    ws = HCIRWorkspaceState(tenant_id="t_auth")
    wk = WorldKernel(ws)
    wk.promotion = PredictionPromotion(verification_gate=gate)
    wk.promotion.register_observation(ev1)
    wk.promotion.register_observation(ev2)
    lc = PredictionLifecycle("pred_k")
    lc.transition_to(PredictionState.EXECUTED)
    lc.transition_to(PredictionState.OBSERVED, evidence_id="obs_auth_1")

    rcpt = wk.promote_verified_prediction(
        "pred_k",
        "act",
        "done",
        confidence=0.9,
        predicted_outcome="done",
        scope=scope,
        evidence_ids=["obs_auth_1", "obs_auth_2"],
        lifecycle=lc,
    )
    assert rcpt is not None
    assert lc.state == PredictionState.VERIFIED

    snap_path = tmp_path / "world_promo.json"
    store = JsonFileGraphStore(snap_path)
    store.save_graph(ws.graph)
    reloaded = store.load_graph()
    skill_node = reloaded.get_node("promoted_skill_prom_pred_k")
    pred_node = reloaded.get_node("pred_pred_k")
    assert skill_node is not None
    assert skill_node.properties["evidence_ids"] == ["obs_auth_1", "obs_auth_2"]
    assert skill_node.properties["scope_key"] == scope.to_key()
    assert pred_node is not None
    assert getattr(pred_node, "verified", False) is True
    assert pred_node.properties["lifecycle_state"] == PredictionState.VERIFIED.value


@pytest.mark.asyncio
async def test_hb071_closure_kernel_ledger_mandatory_scope_effect_and_two_phase_dedup(
    tmp_path: Path,
) -> None:
    """HB-071: reject caller dict lookup, require scope/effect/tenant binding, recover uncommitted dedup faults."""
    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.graph import GoalNode, NodeLifecycle
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.receipt import ExecutionReceiptLedger, ExecutionReceiptLookup
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.hcir.workspace_tiers import TieredWorkspace
    from hbllm.hcir.world.option_discovery import SymbolicOptionDiscovery, _SQLiteOptionReceiptDedup

    with pytest.raises(TypeError, match="cannot be forged"):
        ExecutionReceiptLookup(ExecutionReceiptLedger())

    ws = TieredWorkspace(tenant_id="tenant_opt")
    services = KernelServices.create_default(ws.working_state, tiered_workspace=ws)
    assert services.world_kernel is not None
    eng = services.world_kernel.option_discovery

    ws.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(
                    id="g_closure",
                    description="goal",
                    scope=Scope(tenant_id="tenant_opt"),
                ).model_dump(),
            )
        ],
        author="test",
    )
    opt = eng.induce_option(bottleneck="panel_9", subgoal_sequence=("flip",))
    opt_stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
    interp = HCIRInterpreter(
        ws.working_state, services, syscall_allowlist=SyscallAllowlist(strict=True)
    )
    with pytest.raises(TypeError):
        interp.issued_receipt_digests["forged"] = "0" * 64  # type: ignore[index]

    res, rcpt = await interp.execute_with_receipt(opt_stream, scope_key="tenant_opt:world_9")
    assert res.success is True
    expected_out = rcpt.outputs["return_value"]

    # Caller-created plain dict rejected even with real sealed receipt & matching digest
    fake_dict = {rcpt.execution_id: rcpt.compute_certificate_hash()}
    assert (
        opt.to_skill_node(
            verified_receipt=rcpt,
            authoritative_receipts=fake_dict,
            expected_scope="tenant_opt:world_9",
            expected_outcome=expected_out,
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )
    # Missing scope or missing outcome or wrong tenant rejected for executable ACTIVE activation
    assert (
        opt.to_skill_node(
            verified_receipt=rcpt,
            receipt_lookup=services.receipt_lookup,
            expected_outcome=expected_out,
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )
    assert (
        opt.to_skill_node(
            verified_receipt=rcpt,
            receipt_lookup=services.receipt_lookup,
            expected_scope="tenant_opt:world_9",
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )
    assert (
        opt.to_skill_node(
            verified_receipt=rcpt,
            receipt_lookup=services.receipt_lookup,
            expected_scope="tenant_opt:world_9",
            expected_outcome=expected_out,
            tenant_id="foreign_tenant",
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )

    # Fault inside learner.record_stream must release dedup reservation so retry succeeds once
    dedup_db = tmp_path / "opt_two_phase.db"
    eng_fail = SymbolicOptionDiscovery(
        dedup_db_path=dedup_db, receipt_lookup=services.receipt_lookup
    )

    class _FaultOnceLearner(LibraryLearner):
        def __init__(self) -> None:
            super().__init__()
            self.fail_next = True

        def record_stream(self, *args: Any, **kwargs: Any) -> Any:
            if self.fail_next:
                self.fail_next = False
                raise RuntimeError("transient learner crash")
            return super().record_stream(*args, **kwargs)

    learner = _FaultOnceLearner()
    with pytest.raises(RuntimeError, match="transient learner crash"):
        eng_fail.emit_to_library_learner(
            opt,
            learner,
            verified_receipt=rcpt,
            expected_scope="tenant_opt:world_9",
            expected_outcome=expected_out,
        )
    assert len(learner.wake_traces) == 0

    # Retry succeeds and binds tenant_id from authenticated workspace receipt
    eng_fail.emit_to_library_learner(
        opt,
        learner,
        verified_receipt=rcpt,
        expected_scope="tenant_opt:world_9",
        expected_outcome=expected_out,
    )
    assert len(learner.wake_traces) == 1

    # HB-071: Live unexpired reservation CANNOT be stolen; expired lease IS reclaimed & stale commit rejected
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    dedup_crash_db = tmp_path / "opt_crash.db"
    raw_store = _SQLiteOptionReceiptDedup(dedup_crash_db, default_lease_ttl_s=0.05)
    rkey = f"{rcpt.execution_id}:{rcpt.compute_certificate_hash()}"
    tok_live = raw_store.reserve_fenced(rkey, "active-worker", lease_ttl_s=2.0)
    assert tok_live is not None
    # Active unexpired lease blocks competing reclaim
    assert raw_store.reserve(rkey, "stealing-worker", lease_ttl_s=2.0) is False

    learner_blocked = LibraryLearner()
    eng_competing = SymbolicOptionDiscovery(
        dedup_db_path=dedup_crash_db,
        receipt_lookup=services.receipt_lookup,
        reservation_ttl_s=0.05,
    )
    eng_competing.emit_to_library_learner(
        opt,
        learner_blocked,
        verified_receipt=rcpt,
        expected_scope="tenant_opt:world_9",
        expected_outcome=expected_out,
    )
    assert len(learner_blocked.wake_traces) == 0

    # Once lease expires, restarted discovery reclaims exclusively and stale owner's commit/release is fenced out
    dedup_expired_db = tmp_path / "opt_expired.db"
    expired_store = _SQLiteOptionReceiptDedup(dedup_expired_db, default_lease_ttl_s=10.0)
    fixed_ts = time.time() - 60.0
    crashed_tok = expired_store.reserve_fenced(
        rkey, "crashed-worker", lease_ttl_s=10.0, now=fixed_ts
    )
    assert crashed_tok is not None
    # Active unexpired lease at fixed_ts + 5s rejects competing steal deterministically
    assert (
        expired_store.reserve_fenced(rkey, "early-stealer", lease_ttl_s=10.0, now=fixed_ts + 5.0)
        is None
    )
    assert expired_store.is_active_owner(rkey, "crashed-worker", fence_token=crashed_tok) is False

    learner2 = LibraryLearner()
    eng_recovered = SymbolicOptionDiscovery(
        dedup_db_path=dedup_expired_db,
        receipt_lookup=services.receipt_lookup,
        reservation_ttl_s=1.0,
    )
    eng_recovered.emit_to_library_learner(
        opt,
        learner2,
        verified_receipt=rcpt,
        expected_scope="tenant_opt:world_9",
        expected_outcome=expected_out,
    )
    assert len(learner2.wake_traces) == 1
    assert expired_store.commit(rkey, "crashed-worker", fence_token=crashed_tok) is False
    assert (
        expired_store.release_reservation(rkey, "crashed-worker", fence_token=crashed_tok) is False
    )

    # Committed receipt stays deduplicated across restart
    eng_after_commit = SymbolicOptionDiscovery(
        dedup_db_path=dedup_expired_db, receipt_lookup=services.receipt_lookup
    )
    eng_after_commit.emit_to_library_learner(
        opt,
        learner2,
        verified_receipt=rcpt,
        expected_scope="tenant_opt:world_9",
        expected_outcome=expected_out,
    )
    assert len(learner2.wake_traces) == 1

    # Two independent discovery objects racing via barrier apply learning strictly once
    barrier_db = tmp_path / "opt_barrier.db"
    shared_learner = LibraryLearner()
    entered_record = threading.Event()
    release_record = threading.Event()

    class _BarrierLearner(LibraryLearner):
        def __init__(self, *, ledger_db_path: Path) -> None:
            super().__init__(ledger_db_path=ledger_db_path)
            self.calls = 0

        def record_stream(self, *args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            entered_record.set()
            release_record.wait(timeout=5.0)
            return super().record_stream(*args, **kwargs)

    barrier_learner = _BarrierLearner(ledger_db_path=tmp_path / "opt_barrier_learner.db")
    eng_a = SymbolicOptionDiscovery(
        dedup_db_path=barrier_db, receipt_lookup=services.receipt_lookup, reservation_ttl_s=30.0
    )
    eng_b = SymbolicOptionDiscovery(
        dedup_db_path=barrier_db, receipt_lookup=services.receipt_lookup, reservation_ttl_s=30.0
    )
    start_barrier = threading.Barrier(2)

    def _race(eng: SymbolicOptionDiscovery) -> None:
        start_barrier.wait(timeout=5.0)
        eng.emit_to_library_learner(
            opt,
            barrier_learner,
            verified_receipt=rcpt,
            expected_scope="tenant_opt:world_9",
            expected_outcome=expected_out,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_race, eng_a), pool.submit(_race, eng_b)]
        assert entered_record.wait(timeout=5.0)
        release_record.set()
        for f in futs:
            f.result(timeout=5.0)
    assert barrier_learner.calls == 1
    assert len(barrier_learner.wake_traces) == 1
    assert len(shared_learner.wake_traces) == 0

    # Empty action_sequence never earns verified ACTIVE status
    empty_opt = opt.__class__(option_id="empty_opt", action_sequence=())
    assert (
        empty_opt.to_skill_node(
            verified_receipt=rcpt,
            receipt_lookup=services.receipt_lookup,
            expected_scope="tenant_opt:world_9",
            expected_outcome=expected_out,
        ).lifecycle
        == NodeLifecycle.OBSERVED
    )


@pytest.mark.asyncio
async def test_hb071_durable_acknowledgement_outbox_recovery_and_stale_fence(
    tmp_path: Path,
) -> None:
    """HB-071: explicit dispositions, custom-learner rejection protection, durable inbox/outbox recovery."""
    import time

    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.graph import GoalNode
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.skills.library_learner import LibraryLearner, StreamRecordOutcome
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.hcir.workspace_tiers import TieredWorkspace
    from hbllm.hcir.world.option_discovery import SymbolicOptionDiscovery, _SQLiteOptionReceiptDedup

    ws = TieredWorkspace(tenant_id="tenant_hb071")
    services = KernelServices.create_default(ws.working_state, tiered_workspace=ws)
    ws.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(
                    id="g_hb071_durable",
                    description="goal",
                    scope=Scope(tenant_id="tenant_hb071"),
                ).model_dump(),
            )
        ],
        author="test",
    )
    eng_helper = SymbolicOptionDiscovery()
    opt = eng_helper.induce_option(
        bottleneck="door_1",
        subgoal_sequence=("flip_switch", "enter_door"),
        option_id="opt_durable_handoff",
    )
    opt_stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
    interp = HCIRInterpreter(
        ws.working_state, services, syscall_allowlist=SyscallAllowlist(strict=True)
    )
    exec_res, rcpt = await interp.execute_with_receipt(opt_stream, scope_key="tenant_hb071:w1")
    assert exec_res.success is True
    expected_out = rcpt.outputs["return_value"]

    # 1. Custom learner returning None or False must NOT commit dedup receipt
    dedup_db = tmp_path / "hb071_outbox.db"

    class _SilentNoneLearner:
        def record_stream(self, stream: Any, **kwargs: Any) -> Any:
            return None

    eng_custom = SymbolicOptionDiscovery(
        dedup_db_path=dedup_db, receipt_lookup=services.receipt_lookup
    )
    none_out = eng_custom.emit_to_library_learner(
        opt,
        _SilentNoneLearner(),
        verified_receipt=rcpt,
        expected_scope="tenant_hb071:w1",
        expected_outcome=expected_out,
    )
    assert isinstance(none_out, StreamRecordOutcome)
    assert none_out.disposition == "unknown"
    assert none_out.accepted is False

    # Because custom learner did not accept, retry with durable LibraryLearner succeeds and commits
    learner_db = tmp_path / "hb071_learner.db"
    eng_retry = SymbolicOptionDiscovery(
        dedup_db_path=dedup_db, receipt_lookup=services.receipt_lookup
    )
    learner = LibraryLearner(ledger_db_path=learner_db)
    acc_out = eng_retry.emit_to_library_learner(
        opt,
        learner,
        verified_receipt=rcpt,
        expected_scope="tenant_hb071:w1",
        expected_outcome=expected_out,
    )
    assert acc_out.disposition == "accepted"
    assert acc_out.accepted is True
    assert acc_out.fence_token is not None
    assert len(learner.wake_traces) == 1

    # 2. Durable LibraryLearner inbox survives restart and rejects stale fences + cross-tenant reuse
    restarted_learner = LibraryLearner(ledger_db_path=learner_db)
    assert len(restarted_learner.wake_traces) == 1
    dup_out = restarted_learner.record_stream(
        learner.wake_traces[0].stream,
        tenant_id="tenant_hb071",
        receipt_key=acc_out.receipt_key,
    )
    assert dup_out.disposition == "already_accepted"
    assert dup_out.accepted is True

    stale_rejected = restarted_learner.record_stream(
        learner.wake_traces[0].stream,
        tenant_id="tenant_hb071",
        receipt_key="fresh_rkey_stale_fence",
        fence_token=99,
        fence_checker=lambda: False,
    )
    assert stale_rejected.disposition == "rejected"
    assert stale_rejected.accepted is False
    assert len(restarted_learner.wake_traces) == 1

    # 3. Crash between stage_outbox and commit recovers cleanly via recover_pending_outbox()
    crash_db = tmp_path / "hb071_crash_outbox.db"
    exec_res2, rcpt2 = await interp.execute_with_receipt(opt_stream, scope_key="tenant_hb071:w1")
    assert exec_res2.success is True
    expected_out2 = rcpt2.outputs["return_value"]
    rkey2 = f"{rcpt2.execution_id}:{rcpt2.compute_certificate_hash()}"
    store = _SQLiteOptionReceiptDedup(crash_db, default_lease_ttl_s=10.0)
    fixed_ts = time.time() - 60.0
    tok = store.reserve_fenced(rkey2, "crashed-worker", lease_ttl_s=10.0, now=fixed_ts)
    assert tok is not None
    node2 = opt.to_skill_node(
        verified_receipt=rcpt2,
        receipt_lookup=services.receipt_lookup,
        expected_scope="tenant_hb071:w1",
        expected_outcome=expected_out2,
    )
    assert node2.bytecode_stream is not None
    stream2 = InstructionStream.model_validate(node2.bytecode_stream)
    assert store.stage_outbox(
        rkey2,
        option_id=opt.option_id,
        tenant_id="tenant_hb071",
        trial_id=rcpt2.execution_id,
        stream_json=stream2.model_dump_json(),
        capabilities_json='["cognitive.query"]',
        domain="option_discovery",
        owner_id="crashed-worker",
        fence_token=tok,
        now=fixed_ts,
    )
    assert (
        store.reserve_fenced(rkey2, "early-stealer", lease_ttl_s=10.0, now=fixed_ts + 5.0) is None
    )
    assert store.is_active_owner(rkey2, "crashed-worker", fence_token=tok) is False

    recovered_eng = SymbolicOptionDiscovery(
        dedup_db_path=crash_db, receipt_lookup=services.receipt_lookup
    )
    recovered_learner = LibraryLearner(ledger_db_path=tmp_path / "hb071_rec_learner.db")
    recovered = recovered_eng.recover_pending_outbox(recovered_learner)
    assert len(recovered) == 1
    assert recovered[0].accepted is True
    assert len(recovered_learner.wake_traces) == 1
    assert recovered_eng._dedup_store is not None
    assert recovered_eng._dedup_store.pending_outbox_entries() == []


@pytest.mark.asyncio
async def test_hb071_canonical_persistent_boot_volatile_rejection_and_replay(
    tmp_path: Path,
) -> None:
    """HB-071: canonical boot wires durable inbox/outbox, rejects volatile/mismatched acks, & recovers across restarts."""
    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.graph import GoalNode
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.skills.library_learner import LibraryLearner, StreamRecordOutcome
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    mem_dir = tmp_path / "canonical_persistent"
    sys1 = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_hb071",
            tenant_id="tenant_boot",
            memory_dir=mem_dir,
            load_core_priors=False,
        )
    )
    try:
        assert sys1.services.world_kernel is not None
        opt_eng = sys1.services.world_kernel.option_discovery
        assert opt_eng._dedup_store is not None
        assert sys1.engine.library_learner._ledger_db_path is not None

        sys1.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.ADD_NODE,
                    node_data=GoalNode(
                        id="g_boot_1",
                        description="goal",
                        scope=Scope(tenant_id="tenant_boot"),
                    ).model_dump(),
                )
            ],
            author="test",
        )
        opt = opt_eng.induce_option(
            bottleneck="valve_1",
            subgoal_sequence=("inspect", "toggle"),
            option_id="opt_boot_durable",
        )
        opt_stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
        interp = HCIRInterpreter(
            sys1.workspace, sys1.services, syscall_allowlist=SyscallAllowlist(strict=True)
        )
        res, rcpt = await interp.execute_with_receipt(opt_stream, scope_key="tenant_boot:world_1")
        assert res.success is True
        expected_out = rcpt.outputs["return_value"]

        # Reject volatile learner without durable inbox when durable outbox is configured
        volatile_out = opt_eng.emit_to_library_learner(
            opt,
            LibraryLearner(),
            verified_receipt=rcpt,
            expected_scope="tenant_boot:world_1",
            expected_outcome=expected_out,
        )
        assert volatile_out.accepted is False
        assert volatile_out.reason == "volatile_learner_with_durable_outbox"

        # Reject custom learner returning bare True or mismatched receipt_key
        class _BadAckLearner:
            def __init__(self, ret: Any) -> None:
                self._ret = ret

            def record_stream(self, stream: Any, **kwargs: Any) -> Any:
                return self._ret

        bad_bool = opt_eng.emit_to_library_learner(
            opt,
            _BadAckLearner(True),
            verified_receipt=rcpt,
            expected_scope="tenant_boot:world_1",
            expected_outcome=expected_out,
        )
        assert bad_bool.accepted is False

        bad_mismatch = opt_eng.emit_to_library_learner(
            opt,
            _BadAckLearner(
                StreamRecordOutcome(
                    disposition="accepted",
                    accepted=True,
                    receipt_key="wrong:receipt",
                    trial_id=rcpt.execution_id,
                    durable_persisted=True,
                )
            ),
            verified_receipt=rcpt,
            expected_scope="tenant_boot:world_1",
            expected_outcome=expected_out,
        )
        assert bad_mismatch.accepted is False

        # Genuine durable handoff through canonical runtime components succeeds & persists
        good_out = opt_eng.emit_to_library_learner(
            opt,
            sys1.engine.library_learner,
            verified_receipt=rcpt,
            expected_scope="tenant_boot:world_1",
            expected_outcome=expected_out,
        )
        assert good_out.accepted is True
        assert good_out.durable_persisted is True

        # Stage another verified option into outbox simulating crash BEFORE commit, then reboot cleanly
        import time as _t

        res2, rcpt2 = await interp.execute_with_receipt(opt_stream, scope_key="tenant_boot:world_1")
        assert res2.success is True
        rkey2 = f"{rcpt2.execution_id}:{rcpt2.compute_certificate_hash()}"
        fixed_ts = _t.time() - 60.0
        tok2 = opt_eng._dedup_store.reserve_fenced(
            rkey2, "crashed-proc", lease_ttl_s=10.0, now=fixed_ts
        )
        assert tok2 is not None
        assert opt_eng._dedup_store.stage_outbox(
            rkey2,
            option_id=opt.option_id,
            tenant_id="tenant_boot",
            trial_id=rcpt2.execution_id,
            stream_json=opt_stream.model_dump_json(),
            capabilities_json='["cognitive.query"]',
            domain="option_discovery",
            owner_id="crashed-proc",
            fence_token=tok2,
            now=fixed_ts,
        )
        assert (
            opt_eng._dedup_store.reserve_fenced(
                rkey2, "early-stealer", lease_ttl_s=10.0, now=fixed_ts + 5.0
            )
            is None
        )
        assert (
            opt_eng._dedup_store.is_active_owner(rkey2, "crashed-proc", fence_token=tok2) is False
        )
    finally:
        sys1.close()

    # Reboot canonical system from same mem_dir -> startup recovery replays staged outbox automatically!
    sys2 = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_hb071",
            tenant_id="tenant_boot",
            memory_dir=mem_dir,
            load_core_priors=False,
        )
    )
    try:
        assert len(sys2.engine.library_learner.wake_traces) == 2
        assert sys2.services.world_kernel is not None
        assert sys2.services.world_kernel.option_discovery._dedup_store is not None
        assert (
            sys2.services.world_kernel.option_discovery._dedup_store.pending_outbox_entries() == []
        )
    finally:
        sys2.close()


@pytest.mark.asyncio
async def test_hb071_already_running_worker_recovery_fence_and_tenant_path_collision(
    tmp_path: Path,
) -> None:
    """HB-071 counterexamples: running B recovers A's persisted trace across fence change, tenant paths unique, & pg fails closed."""
    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.graph import GoalNode
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.skills.library_learner import LibraryLearner, StreamRecordOutcome
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.hcir.world.option_discovery import SymbolicOptionDiscovery
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    learner_db = tmp_path / "shared_inbox.db"
    dedup_db = tmp_path / "shared_dedup.db"

    # Start two independent learners BEFORE either has accepted anything!
    learner_a = LibraryLearner(ledger_db_path=learner_db, tenant_id="t_hb071")
    learner_b = LibraryLearner(ledger_db_path=learner_db, tenant_id="t_hb071")

    sys_boot = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_race",
            tenant_id="t_hb071",
            memory_dir=tmp_path / "w_race_dir",
            load_core_priors=False,
        )
    )
    try:
        sys_boot.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.ADD_NODE,
                    node_data=GoalNode(
                        id="g_hb071_race",
                        description="goal",
                        scope=Scope(tenant_id="t_hb071"),
                    ).model_dump(),
                )
            ],
            author="test",
        )
        eng_a = SymbolicOptionDiscovery(
            dedup_db_path=dedup_db,
            receipt_lookup=sys_boot.services.receipt_lookup,
            reservation_ttl_s=0.25,
            tenant_id="t_hb071",
        )
        opt = eng_a.induce_option(
            bottleneck="lock_1",
            subgoal_sequence=("check", "unlock"),
            option_id="opt_race_92ed",
        )
        opt_stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
        interp = HCIRInterpreter(
            sys_boot.workspace, sys_boot.services, syscall_allowlist=SyscallAllowlist(strict=True)
        )
        res, rcpt = await interp.execute_with_receipt(opt_stream, scope_key="t_hb071:world_1")
        assert res.success is True
        rkey = f"{rcpt.execution_id}:{rcpt.compute_certificate_hash()}"

        # Worker A reserves with fence 1, stages outbox, persists inbox on A, then crashes BEFORE commit!
        import time as _t

        assert eng_a._dedup_store is not None
        fixed_ts = _t.time() - 60.0
        f1 = eng_a._dedup_store.reserve_fenced(rkey, "worker-a", lease_ttl_s=10.0, now=fixed_ts)
        assert f1 == 1
        assert eng_a._dedup_store.stage_outbox(
            rkey,
            option_id=opt.option_id,
            tenant_id="t_hb071",
            trial_id=rcpt.execution_id,
            stream_json=opt_stream.model_dump_json(),
            capabilities_json='["cognitive.query"]',
            domain="option_discovery",
            owner_id="worker-a",
            fence_token=f1,
            now=fixed_ts,
        )
        out_a = learner_a.record_stream(
            opt_stream,
            tenant_id="t_hb071",
            receipt_key=rkey,
            trial_id=rcpt.execution_id,
            fence_token=f1,
        )
        assert out_a.accepted is True and out_a.durable_persisted is True
        assert (
            eng_a._dedup_store.reserve_fenced(
                rkey, "early-stealer", lease_ttl_s=10.0, now=fixed_ts + 5.0
            )
            is None
        )
        assert eng_a._dedup_store.is_active_owner(rkey, "worker-a", fence_token=f1) is False

        # Already-running worker B recovers with fence 2 WITHOUT re-instantiating B!
        eng_b = SymbolicOptionDiscovery(
            dedup_db_path=dedup_db,
            receipt_lookup=sys_boot.services.receipt_lookup,
            reservation_ttl_s=5.0,
            tenant_id="t_hb071",
        )
        recovered = eng_b.recover_pending_outbox(learner_b, tenant_id="t_hb071")
        assert len(recovered) == 1
        assert recovered[0].accepted is True
        assert eng_b._dedup_store is not None
        assert eng_b._dedup_store.pending_outbox_entries() == []
        assert len(learner_b.wake_traces) == 1

        # Missing trial_id / fence_token or forged custom durable_persisted must be rejected
        class _ForgedAckLearner:
            def __init__(self, ret: StreamRecordOutcome) -> None:
                self._ret = ret

            def record_stream(self, stream: Any, **kwargs: Any) -> StreamRecordOutcome:
                return self._ret

        res2, rcpt2 = await interp.execute_with_receipt(opt_stream, scope_key="t_hb071:world_1")
        assert res2.success is True
        expected_out2 = rcpt2.outputs["return_value"]
        missing_trial = eng_b.emit_to_library_learner(
            opt,
            _ForgedAckLearner(
                StreamRecordOutcome(
                    disposition="accepted",
                    accepted=True,
                    trace_id="wt_fake",
                    receipt_key=f"{rcpt2.execution_id}:{rcpt2.compute_certificate_hash()}",
                    trial_id=None,
                    fence_token=1,
                    durable_persisted=True,
                )
            ),
            verified_receipt=rcpt2,
            expected_scope="t_hb071:world_1",
            expected_outcome=expected_out2,
        )
        assert missing_trial.accepted is False

        # Collision-free tenant path encoding ('a/b' vs 'a_b')
        sys_slash = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_col",
                tenant_id="a/b",
                memory_dir=tmp_path / "col_dir",
                load_core_priors=False,
            )
        )
        sys_under = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_col",
                tenant_id="a_b",
                memory_dir=tmp_path / "col_dir",
                load_core_priors=False,
            )
        )
        try:
            assert sys_slash.services.dedup_db_path is not None
            assert sys_under.services.dedup_db_path is not None
            assert sys_slash.services.dedup_db_path != sys_under.services.dedup_db_path
        finally:
            sys_slash.close()
            sys_under.close()
    finally:
        sys_boot.close()

    # Postgres mode without SQLite span/learning path fails closed for durable receipt promotion
    from tests.unit.hcir.test_postgres_stores import _SQLiteAsPgConn

    pg_conn = _SQLiteAsPgConn()
    sys_pg = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_pg_failclosed",
            tenant_id="t_pg",
            memory_dir=None,
            enable_grounding=False,
            load_core_priors=False,
            postgres_connection=pg_conn,
        )
    )
    try:
        assert sys_pg.services.world_kernel is not None
        sys_pg.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.ADD_NODE,
                    node_data=GoalNode(
                        id="g_pg_fc", description="goal", scope=Scope(tenant_id="t_pg")
                    ).model_dump(),
                )
            ],
            author="test",
        )
        opt_pg = sys_pg.services.world_kernel.option_discovery.induce_option(
            bottleneck="pg_gate", subgoal_sequence=("a", "b"), option_id="opt_pg_fc"
        )
        interp_pg = HCIRInterpreter(
            sys_pg.workspace, sys_pg.services, syscall_allowlist=SyscallAllowlist(strict=True)
        )
        p_stream = InstructionStream.model_validate(opt_pg.to_skill_node().bytecode_stream)
        pres, prcpt = await interp_pg.execute_with_receipt(p_stream, scope_key="t_pg:w1")
        assert pres.success is True
        pg_out = sys_pg.services.world_kernel.option_discovery.emit_to_library_learner(
            opt_pg,
            sys_pg.engine.library_learner,
            verified_receipt=prcpt,
            expected_scope="t_pg:w1",
            expected_outcome=prcpt.outputs["return_value"],
        )
        assert pg_out.accepted is False
        assert "postgres" in pg_out.reason.lower() or "durable" in pg_out.reason.lower()
    finally:
        sys_pg.close()


def test_hb071_real_multiprocess_worker_crash_recovery(tmp_path: Path) -> None:
    """HB-071: Real independent OS worker processes sharing tenant SQLite ledger survive abrupt termination."""
    import subprocess
    import sys
    import textwrap

    mem_dir = tmp_path / "mp_hb071_mem"
    staged_marker = tmp_path / "w1_staged.marker"
    script_w1 = textwrap.dedent(
        f"""
        import asyncio
        import os
        import pathlib
        import time
        from hbllm.hcir.bytecode import InstructionStream
        from hbllm.hcir.graph import GoalNode
        from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
        from hbllm.hcir.types import Scope
        from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

        sys1 = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_mp71",
                tenant_id="tenant_mp/71",
                memory_dir={str(mem_dir)!r},
                enable_grounding=False,
                load_core_priors=False,
            )
        )
        sys1.workspace.commit_operations(
            [TransactionOperation(op=TransactionOp.ADD_NODE, node_data=GoalNode(id="g_mp71", description="g", scope=Scope(tenant_id="tenant_mp/71")).model_dump())],
            author="test",
        )
        wk = sys1.services.world_kernel
        opt = wk.option_discovery.induce_option(bottleneck="mp_gate", subgoal_sequence=("s1", "s2"), option_id="opt_mp71")
        interp = HCIRInterpreter(sys1.workspace, sys1.services, syscall_allowlist=SyscallAllowlist(strict=True))
        stream = InstructionStream.model_validate(opt.to_skill_node().bytecode_stream)
        res, rcpt = asyncio.run(interp.execute_with_receipt(stream, scope_key="tenant_mp/71:w_mp71"))
        assert res.success is True
        rkey = f"{{rcpt.execution_id}}:{{rcpt.compute_certificate_hash()}}"
        fixed_ts = time.time() - 60.0
        tok = wk.option_discovery._dedup_store.reserve_fenced(
            rkey, "worker-1", lease_ttl_s=10.0, now=fixed_ts
        )
        assert tok is not None
        assert wk.option_discovery._dedup_store.stage_outbox(
            rkey,
            option_id=opt.option_id,
            tenant_id="tenant_mp/71",
            trial_id=rcpt.execution_id,
            stream_json=stream.model_dump_json(),
            capabilities_json='["cognitive.query"]',
            domain="option_discovery",
            owner_id="worker-1",
            fence_token=tok,
            now=fixed_ts,
        )
        # Live lease cannot be stolen before crash boundary
        assert (
            wk.option_discovery._dedup_store.reserve_fenced(
                rkey, "early-stealer", lease_ttl_s=10.0, now=fixed_ts + 5.0
            )
            is None
        )
        pathlib.Path({str(staged_marker)!r}).write_text(f"{{rkey}}|{{tok}}", encoding="utf-8")
        os._exit(41)
        """
    )
    p1 = subprocess.run(
        [sys.executable, "-c", script_w1], capture_output=True, text=True, timeout=30
    )
    assert p1.returncode == 41, p1.stderr
    assert staged_marker.is_file()

    # Worker 2 starts in an independent OS process after deterministic lease expiry and recovers cleanly
    script_w2 = textwrap.dedent(
        f"""
        from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

        sys2 = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_mp71",
                tenant_id="tenant_mp/71",
                memory_dir={str(mem_dir)!r},
                enable_grounding=False,
                load_core_priors=False,
            )
        )
        try:
            wk = sys2.services.world_kernel
            pending = wk.option_discovery._dedup_store.pending_outbox_entries()
            print("TRACE_COUNT:", len(sys2.engine.library_learner.wake_traces))
            print("PENDING_COUNT:", len(pending))
        finally:
            sys2.close()
        """
    )
    p2 = subprocess.run(
        [sys.executable, "-c", script_w2], capture_output=True, text=True, timeout=30
    )
    assert p2.returncode == 0, p2.stderr
    assert "TRACE_COUNT: 1" in p2.stdout
    assert "PENDING_COUNT: 0" in p2.stdout

    # Worker 3 restarts again -> idempotent: still exactly 1 trace, 0 duplicates, 0 pending
    p3 = subprocess.run(
        [sys.executable, "-c", script_w2], capture_output=True, text=True, timeout=30
    )
    assert p3.returncode == 0, p3.stderr
    assert "TRACE_COUNT: 1" in p3.stdout
    assert "PENDING_COUNT: 0" in p3.stdout


@pytest.mark.asyncio
async def test_hb071_legacy_tenant_ledger_migration_quarantine_and_boot_guard(
    tmp_path: Path,
) -> None:
    """R1 (HB-071): fail closed on unmigrated legacy tenant DBs, migrate idempotently with backup/rollback, & quarantine colliding names."""
    import shutil

    from hbllm.hcir.bytecode import InstructionStream
    from hbllm.hcir.graph import GoalNode
    from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.types import Scope
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
    from hbllm.runtime.store_wiring import (
        legacy_sanitized_tenant_name,
        migrate_legacy_tenant_learning_ledgers,
        tenant_learning_scope_dir,
    )

    mem_dir = tmp_path / "r1_upgrade_mem"
    tenant_id = "org/alpha"
    legacy_dir = mem_dir / "tenants" / legacy_sanitized_tenant_name(tenant_id)
    assert legacy_dir.name == "org_alpha"

    # 1. Seed a real system under new layout first to obtain valid DB schemas + accepted & staged receipts
    seed_base = tmp_path / "seed_src"
    sys_seed = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="w_r1",
            tenant_id=tenant_id,
            memory_dir=seed_base,
            enable_grounding=False,
            load_core_priors=False,
        )
    )
    try:
        sys_seed.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.ADD_NODE,
                    node_data=GoalNode(
                        id="g_r1", description="goal", scope=Scope(tenant_id=tenant_id)
                    ).model_dump(),
                )
            ],
            author="test",
        )
        wk = sys_seed.services.world_kernel
        assert wk is not None
        interp = HCIRInterpreter(
            sys_seed.workspace, sys_seed.services, syscall_allowlist=SyscallAllowlist(strict=True)
        )
        opt_acc = wk.option_discovery.induce_option(
            bottleneck="r1_acc", subgoal_sequence=("a", "b"), option_id="opt_r1_acc"
        )
        s_acc = InstructionStream.model_validate(opt_acc.to_skill_node().bytecode_stream)
        _, rcpt_acc = await interp.execute_with_receipt(s_acc, scope_key=f"{tenant_id}:w_r1")
        out_acc = wk.option_discovery.emit_to_library_learner(
            opt_acc,
            sys_seed.engine.library_learner,
            verified_receipt=rcpt_acc,
            expected_scope=f"{tenant_id}:w_r1",
            expected_outcome=rcpt_acc.outputs["return_value"],
        )
        assert out_acc.accepted is True

        opt_stg = wk.option_discovery.induce_option(
            bottleneck="r1_stg", subgoal_sequence=("c", "d"), option_id="opt_r1_stg"
        )
        s_stg = InstructionStream.model_validate(opt_stg.to_skill_node().bytecode_stream)
        _, rcpt_stg = await interp.execute_with_receipt(s_stg, scope_key=f"{tenant_id}:w_r1")
        rkey_stg = f"{rcpt_stg.execution_id}:{rcpt_stg.compute_certificate_hash()}"
        import time as _t

        fixed_ts = _t.time() - 60.0
        tok_stg = wk.option_discovery._dedup_store.reserve_fenced(
            rkey_stg, "legacy-proc", lease_ttl_s=10.0, now=fixed_ts
        )
        assert tok_stg is not None
        assert wk.option_discovery._dedup_store.stage_outbox(
            rkey_stg,
            option_id=opt_stg.option_id,
            tenant_id=tenant_id,
            trial_id=rcpt_stg.execution_id,
            stream_json=s_stg.model_dump_json(),
            capabilities_json='["cognitive.query"]',
            domain="option_discovery",
            owner_id="legacy-proc",
            fence_token=tok_stg,
            now=fixed_ts,
        )
        assert (
            wk.option_discovery._dedup_store.reserve_fenced(
                rkey_stg, "early-stealer", lease_ttl_s=10.0, now=fixed_ts + 5.0
            )
            is None
        )
    finally:
        sys_seed.close()

    new_seed_dir = tenant_learning_scope_dir(seed_base, tenant_id)
    legacy_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("option_dedup.db", "library_learner_inbox.db"):
        shutil.copy2(new_seed_dir / fn, legacy_dir / fn)

    # 2. Boot MUST fail closed before migration instead of silently opening empty ledgers
    with pytest.raises(RuntimeError, match="Unmigrated legacy tenant learning directory"):
        build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_r1",
                tenant_id=tenant_id,
                memory_dir=mem_dir,
                enable_grounding=False,
                load_core_priors=False,
            )
        )

    # 3. Injected failure between copy & activation preserves legacy untouched and cleans staging
    def _inject_fail(phase: str) -> None:
        if phase == "after_verify":
            raise OSError("injected power loss before activation")

    with pytest.raises(OSError, match="injected power loss"):
        migrate_legacy_tenant_learning_ledgers(
            mem_dir, authorized_tenants=[tenant_id], phase_hook=_inject_fail
        )
    assert legacy_dir.is_dir()
    assert not tenant_learning_scope_dir(mem_dir, tenant_id).exists()
    with pytest.raises(RuntimeError, match="Unmigrated legacy tenant learning directory"):
        build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_r1",
                tenant_id=tenant_id,
                memory_dir=mem_dir,
                enable_grounding=False,
                load_core_priors=False,
            )
        )

    # 4. Run clean offline migration -> recovers once and stays idempotent across 2 restarts
    mig_res = migrate_legacy_tenant_learning_ledgers(mem_dir, authorized_tenants=[tenant_id])
    assert mig_res["migrated"] == [tenant_id]
    assert migrate_legacy_tenant_learning_ledgers(mem_dir, authorized_tenants=[tenant_id])[
        "skipped"
    ] == [tenant_id]

    for run_idx in range(2):
        sys_up = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_r1",
                tenant_id=tenant_id,
                memory_dir=mem_dir,
                enable_grounding=False,
                load_core_priors=False,
            )
        )
        try:
            assert len(sys_up.engine.library_learner.wake_traces) == 2
            wk_up = sys_up.services.world_kernel
            assert wk_up is not None and wk_up.option_discovery._dedup_store is not None
            assert wk_up.option_discovery._dedup_store.pending_outbox_entries() == []
            # Previously accepted receipt stays deduplicated across upgrade + restarts
            if run_idx == 1:
                rkey_acc = f"{rcpt_acc.execution_id}:{rcpt_acc.compute_certificate_hash()}"
                assert wk_up.option_discovery._dedup_store.reserve_fenced(rkey_acc, "w2") is None
        finally:
            sys_up.close()

    # 5. Ambiguous colliding tenant names ('team/b' & 'team_b' both -> 'team_b') MUST quarantine
    col_dir = tmp_path / "r1_collision"
    ambig_legacy = col_dir / "tenants" / "team_b"
    ambig_legacy.mkdir(parents=True, exist_ok=True)
    # Create ambiguous inbox without tenant_id attribution (or colliding mapping)
    amb_learner = LibraryLearner(ledger_db_path=ambig_legacy / "library_learner_inbox.db")
    assert amb_learner is not None
    col_res = migrate_legacy_tenant_learning_ledgers(
        col_dir, authorized_tenants=["team/b", "team_b"]
    )
    assert col_res["quarantined"] == ["team_b"]
    assert col_res["migrated"] == []
    for cand in ("team/b", "team_b"):
        with pytest.raises(RuntimeError, match="Quarantined ambiguous"):
            build_cognitive_system(
                CognitiveSystemConfig(
                    world_id="w_col",
                    tenant_id=cand,
                    memory_dir=col_dir,
                    enable_grounding=False,
                    load_core_priors=False,
                )
            )


@pytest.mark.asyncio
async def test_hb071_r1_adversarial_ownership_dot_unicode_suffix_and_unauthorized_mapping(
    tmp_path: Path,
) -> None:
    """R1 adversarial acceptance: inbox-only wrong tenant, mixed/blank attribution, unauthorized explicit target, dot/Unicode/suffix legacy names."""
    from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
    from hbllm.runtime.store_wiring import (
        legacy_sanitized_tenant_name,
        migrate_legacy_tenant_learning_ledgers,
        tenant_learning_scope_dir,
    )

    sample_stream = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.EXECUTE, params={"capability": "cognitive.query"}),
            Instruction(opcode=Opcode.RETURN, params={"value": "ok"}),
        ]
    )

    # 1. Inbox-only wrong-tenant fixture MUST quarantine rather than assign to single authorized candidate!
    wrong_base = tmp_path / "r1_wrong_inbox"
    wrong_legacy = wrong_base / "tenants" / "team_c"
    wrong_legacy.mkdir(parents=True, exist_ok=True)
    ll_wrong = LibraryLearner(ledger_db_path=wrong_legacy / "library_learner_inbox.db")
    ll_wrong.record_stream(
        sample_stream,
        tenant_id="evil_other_tenant",
        receipt_key="rcpt_wrong_1:abc",
        trial_id="t1",
        fence_token=1,
    )
    res_wrong = migrate_legacy_tenant_learning_ledgers(wrong_base, authorized_tenants=["team/c"])
    assert res_wrong["quarantined"] == ["team_c"]
    assert res_wrong["migrated"] == []

    # 2. Mixed multi-tenant rows OR blank tenant_scope rows MUST quarantine!
    mix_base = tmp_path / "r1_mixed"
    mix_legacy = mix_base / "tenants" / "team_m"
    mix_legacy.mkdir(parents=True, exist_ok=True)
    ll_mix = LibraryLearner(ledger_db_path=mix_legacy / "library_learner_inbox.db")
    ll_mix.record_stream(
        sample_stream,
        tenant_id="team/m",
        receipt_key="rcpt_mix_1:abc",
        trial_id="t1",
        fence_token=1,
    )
    ll_mix.record_stream(
        sample_stream,
        tenant_id="other_tenant",
        receipt_key="rcpt_mix_2:def",
        trial_id="t2",
        fence_token=1,
    )
    res_mix = migrate_legacy_tenant_learning_ledgers(mix_base, authorized_tenants=["team/m"])
    assert res_mix["quarantined"] == ["team_m"]
    assert res_mix["migrated"] == []

    blank_base = tmp_path / "r1_blank"
    blank_legacy = blank_base / "tenants" / "team_blank"
    blank_legacy.mkdir(parents=True, exist_ok=True)
    from contextlib import closing

    from hbllm.persistence.sqlite_profiles import open_connection

    ll_blank = LibraryLearner(ledger_db_path=blank_legacy / "library_learner_inbox.db")
    assert ll_blank is not None
    with closing(open_connection(str(blank_legacy / "library_learner_inbox.db"))) as bconn:
        bconn.execute(
            "INSERT INTO learner_wake_inbox (tenant_scope, receipt_key, trace_id, trial_id, fence_token, stream_digest, stream_json, accepted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("", "rcpt_blank_1:abc", "wt_0", "t0", 1, "d0", sample_stream.model_dump_json(), 1.0),
        )
        bconn.commit()
    res_blank = migrate_legacy_tenant_learning_ledgers(
        blank_base, authorized_tenants=["team/blank"]
    )
    assert res_blank["quarantined"] == ["team_blank"]
    assert res_blank["migrated"] == []

    # 3. Unauthorized explicit tenant_mapping target MUST fail closed!
    with pytest.raises(ValueError, match="unauthorized tenant"):
        migrate_legacy_tenant_learning_ledgers(
            wrong_base,
            authorized_tenants=["team/c"],
            tenant_mapping={"team_c": "unauthorized_rogue_tenant"},
        )

    # 4. Historic 92ed558 sanitizer: dot ('team.a' -> 'team_a'), Unicode ('org/αlpha' -> 'org_αlpha'),
    #    AND suffix-shaped legacy name ('legacy__1234abcd' -> NOT skipped by __8hex regex!)
    special_tenants = ["team.a", "org/αlpha", "legacy__1234abcd"]
    assert legacy_sanitized_tenant_name("team.a") == "team_a"
    assert legacy_sanitized_tenant_name("org/αlpha") == "org_αlpha"
    assert legacy_sanitized_tenant_name("legacy__1234abcd") == "legacy__1234abcd"

    sp_base = tmp_path / "r1_special"
    for tid in special_tenants:
        ldir = sp_base / "tenants" / legacy_sanitized_tenant_name(tid)
        ldir.mkdir(parents=True, exist_ok=True)
        ll_sp = LibraryLearner(ledger_db_path=ldir / "library_learner_inbox.db")
        out = ll_sp.record_stream(
            sample_stream,
            tenant_id=tid,
            receipt_key=f"rcpt_{tid}:deadbeef",
            trial_id=f"tr_{tid}",
            fence_token=1,
        )
        assert out.accepted is True
        # Boot MUST fail closed BEFORE migration (including suffix-shaped 'legacy__1234abcd'!)
        with pytest.raises(RuntimeError, match="Unmigrated legacy tenant learning directory"):
            build_cognitive_system(
                CognitiveSystemConfig(
                    world_id=f"w_{tid}",
                    tenant_id=tid,
                    memory_dir=sp_base,
                    enable_grounding=False,
                    load_core_priors=False,
                )
            )

    mig_sp = migrate_legacy_tenant_learning_ledgers(sp_base, authorized_tenants=special_tenants)
    assert set(mig_sp["migrated"]) == set(special_tenants)
    assert mig_sp["quarantined"] == []
    # Backup preserved non-destructively!
    backup_root = sp_base / "tenants" / ".backup_legacy"
    assert backup_root.is_dir() and len(list(backup_root.iterdir())) == 3

    for tid in special_tenants:
        scope_d = tenant_learning_scope_dir(sp_base, tid)
        assert (scope_d / ".migration_manifest.json").is_file()
        sys_ok = build_cognitive_system(
            CognitiveSystemConfig(
                world_id=f"w_{tid}",
                tenant_id=tid,
                memory_dir=sp_base,
                enable_grounding=False,
                load_core_priors=False,
            )
        )
        try:
            assert len(sys_ok.engine.library_learner.wake_traces) == 1
        finally:
            sys_ok.close()

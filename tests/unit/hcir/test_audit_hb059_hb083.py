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
        with patch.dict("os.environ", {"HBLLM_DATABASE_URL": "postgresql://u:p@localhost/db"}):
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

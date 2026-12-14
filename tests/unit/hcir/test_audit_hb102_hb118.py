"""Acceptance and adversarial regression tests for Master Audit findings HB-102 through HB-118."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import sqlite3
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest


@pytest.mark.asyncio
async def test_hb102_permission_engine_expiry_cross_process_revoke_and_failed_write(
    tmp_path: Path,
) -> None:
    """HB-102: expired grants never allow (warm/cold), cross-process revokes sync, failed writes leave cache untouched."""
    from hbllm.security.permission_engine import DefaultPolicy, PermissionEngine

    eng1 = PermissionEngine(data_dir=str(tmp_path), default_policy=DefaultPolicy.DENY)
    await eng1.init_db()

    with pytest.raises(ValueError, match="ttl_seconds"):
        await eng1.grant("plug_a", ["shell"], ttl_seconds=-1.0)
    with pytest.raises(ValueError, match="ttl_seconds"):
        await eng1.grant("plug_a", ["shell"], ttl_seconds=float("nan"))

    # Grant with short TTL, verify allowed before expiry and denied in warm cache & cold reopen after expiry
    await eng1.grant("plug_a", ["shell"], tenant_id="t1", ttl_seconds=0.05)
    assert await eng1.check("plug_a", "shell", tenant_id="t1") is True
    assert eng1.is_allowed("plug_a", "shell", tenant_id="t1") is True

    await asyncio.sleep(0.08)
    assert await eng1.check("plug_a", "shell", tenant_id="t1") is False
    assert eng1.is_allowed("plug_a", "shell", tenant_id="t1") is False

    eng_reopened = PermissionEngine(data_dir=str(tmp_path), default_policy=DefaultPolicy.DENY)
    await eng_reopened.init_db()
    assert await eng_reopened.check("plug_a", "shell", tenant_id="t1") is False
    assert eng_reopened.is_allowed("plug_a", "shell", tenant_id="t1") is False

    # Cross-process revoke invalidates eng1's warm cache via SQLite revision bump
    await eng1.grant("plug_b", ["network"], tenant_id="t1", ttl_seconds=60.0)
    assert await eng1.check("plug_b", "network", tenant_id="t1") is True
    assert await eng_reopened.revoke("plug_b", "network", tenant_id="t1") is True
    assert await eng1.check("plug_b", "network", tenant_id="t1") is False
    assert eng1.is_allowed("plug_b", "network", tenant_id="t1") is False

    # Simulated commit failure must NOT populate cache with un-committed allow
    class _FailingConn:
        def __enter__(self) -> _FailingConn:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def execute(self, *args: object, **kwargs: object) -> Any:
            class _Cur:
                def fetchone(self) -> tuple[int]:
                    return (1,)

            return _Cur()

        def commit(self) -> None:
            raise OSError("disk full before commit")

    with patch("sqlite3.connect", return_value=_FailingConn()):
        with pytest.raises(OSError, match="disk full"):
            await eng1.grant("plug_c", ["fs_write"], tenant_id="t1", ttl_seconds=60.0)
    assert await eng1.check("plug_c", "fs_write", tenant_id="t1") is False
    assert eng1.is_allowed("plug_c", "fs_write", tenant_id="t1") is False


def test_hb106_brain_state_legacy_migration_composite_pk_and_quarantine(tmp_path: Path) -> None:
    """HB-106: legacy kv_store rebuilds with composite PK, quarantines ambiguous rows, rejects bad tenants."""
    from hbllm.persistence.state import BrainState

    # 1. Legacy unscoped SQLite DB where key is sole PK
    legacy_db = tmp_path / "legacy_brain.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE kv_store (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at REAL NOT NULL
        );
        INSERT INTO kv_store (key, value, updated_at) VALUES ('shared_cfg', '{"v": 1}', 100.0);
        """
    )
    conn.commit()
    conn.close()

    state = BrainState(str(legacy_db))
    assert state.schema_version() == 2
    quarantined = state.get_quarantined_kv()
    assert len(quarantined) == 1
    assert quarantined[0]["legacy_key"] == "shared_cfg"
    assert quarantined[0]["reason"] == "ambiguous_legacy_owner"

    # Two tenants writing identical key stay completely isolated across restarts
    state.save("cfg", {"owner": "A"}, tenant_id="tenant_a")
    state.save("cfg", {"owner": "B"}, tenant_id="tenant_b")
    assert state.load("cfg", tenant_id="tenant_a") == {"owner": "A"}
    assert state.load("cfg", tenant_id="tenant_b") == {"owner": "B"}

    reopened = BrainState(str(legacy_db))
    assert reopened.load("cfg", tenant_id="tenant_a") == {"owner": "A"}
    assert reopened.load("cfg", tenant_id="tenant_b") == {"owner": "B"}

    pk_cols = [
        row[1]
        for row in sorted(
            (
                r
                for r in reopened._conn.execute("PRAGMA table_info(kv_store)").fetchall()
                if r[5] > 0
            ),
            key=lambda r: r[5],
        )
    ]
    assert pk_cols == ["tenant_id", "user_id", "device_id", "key"]

    # Explicit legacy_owner_tenant assigns legacy rows instead of quarantining
    owned_db = tmp_path / "owned_legacy.db"
    conn2 = sqlite3.connect(str(owned_db))
    conn2.executescript(
        """
        CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL NOT NULL);
        INSERT INTO kv_store VALUES ('theme', '"dark"', 50.0);
        """
    )
    conn2.commit()
    conn2.close()
    owned_state = BrainState(str(owned_db), legacy_owner_tenant="tenant_legacy")
    assert owned_state.load("theme", tenant_id="tenant_legacy") == "dark"
    assert owned_state.get_quarantined_kv() == []

    # Invalid/empty tenant rejected fail-closed
    with pytest.raises(ValueError, match="tenant_id"):
        reopened.save("cfg", {"bad": True}, tenant_id="   ")

    # Fresh DB also initializes with composite PK and schema_version == 2
    fresh_state = BrainState(str(tmp_path / "fresh_brain.db"))
    assert fresh_state.schema_version() == 2

    # Simulated interrupted migration rolls back cleanly preserving legacy rows
    interrupt_db = tmp_path / "interrupted.db"
    conn3 = sqlite3.connect(str(interrupt_db))
    conn3.executescript(
        """
        CREATE TABLE kv_store (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at REAL NOT NULL);
        INSERT INTO kv_store VALUES ('important', '"keep"', 42.0);
        """
    )
    conn3.commit()
    conn3.close()

    with patch.object(
        BrainState,
        "_migrate_kv_store_table",
        side_effect=RuntimeError("power loss mid-migration"),
    ):
        with pytest.raises(RuntimeError, match="power loss"):
            BrainState(str(interrupt_db))
    # Subsequent recovery migration succeeds and retains legacy value with explicit owner
    recovered = BrainState(str(interrupt_db), legacy_owner_tenant="t_rec")
    assert recovered.load("important", tenant_id="t_rec") == "keep"


def test_hb110_redis_rate_limiter_fail_closed_degraded_and_atomic_token_bucket() -> None:
    """HB-110: Redis backend fails closed by default, supports bounded degraded policy, and enforces atomic quota."""
    from hbllm.serving.middleware.rate_limit import RedisRateLimitBackend

    class _DownRedis:
        def eval(self, *args: object, **kwargs: object) -> Any:
            raise ConnectionError("redis connection refused")

    # 1. Default fail_closed rejects requests when Redis is unavailable
    closed_backend = RedisRateLimitBackend("redis://unused")
    closed_backend._redis = _DownRedis()
    assert closed_backend.try_consume("t_a", rpm=60.0, burst=10.0) is False
    assert closed_backend.retry_after >= 1.0

    # 2. Explicit degraded_local enforces bounded local quota (never unbounded allow)
    degraded = RedisRateLimitBackend(
        "redis://unused", failure_policy="degraded_local", degraded_scale=0.5
    )
    degraded._redis = _DownRedis()
    # burst=4 * 0.5 = 2 tokens max locally
    assert degraded.try_consume("t_b", rpm=60.0, burst=4.0) is True
    assert degraded.try_consume("t_b", rpm=60.0, burst=4.0) is True
    assert degraded.try_consume("t_b", rpm=60.0, burst=4.0) is False

    # 3. Atomic Lua token bucket enforces burst and isolates tenants concurrently
    class _FakeLuaRedis:
        def __init__(self) -> None:
            self.buckets: dict[str, tuple[float, float]] = {}

        def eval(
            self,
            script: str,
            numkeys: int,
            key: str,
            now: float,
            rpm: float,
            burst: float,
            ttl_sec: int,
        ) -> list[int]:
            assert numkeys == 1 and "HMSET" in script
            rate = rpm / 60.0
            tokens, last_ts = self.buckets.get(key, (burst, now))
            tokens = min(burst, tokens + max(0.0, now - last_ts) * rate)
            if tokens >= 1.0:
                tokens -= 1.0
                self.buckets[key] = (tokens, now)
                return [1, 0]
            self.buckets[key] = (tokens, now)
            retry_ms = max(1, int(((1.0 - tokens) / rate) * 1000.0))
            return [0, retry_ms]

    ok_backend = RedisRateLimitBackend("redis://unused")
    ok_backend._redis = _FakeLuaRedis()
    with patch("hbllm.serving.middleware.rate_limit.time.time", return_value=1000.0):
        results = [ok_backend.try_consume("t_c", rpm=60.0, burst=3.0) for _ in range(5)]
        assert results == [True, True, True, False, False]
        # Disjoint tenant has independent full burst
        assert ok_backend.try_consume("t_other", rpm=60.0, burst=3.0) is True


@pytest.mark.asyncio
async def test_hb111_body_size_limit_streaming_mismatch_and_bounded_accumulation() -> None:
    """HB-111: ASGI BodySizeLimitMiddleware enforces streaming byte cap regardless of declared Content-Length."""
    from hbllm.serving.security import BodySizeLimitMiddleware

    downstream_bodies: list[bytes] = []

    async def _app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        buf = bytearray()
        while True:
            msg = await receive()
            buf.extend(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        downstream_bodies.append(bytes(buf))
        payload = json.dumps({"len": len(buf)}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": payload, "more_body": False})

    mw = BodySizeLimitMiddleware(_app, default_limit=25)

    async def _invoke(
        *,
        headers: list[tuple[bytes, bytes]],
        chunks: list[bytes],
    ) -> tuple[int, bytes, int]:
        sent_status = 0
        sent_body = bytearray()
        reads = 0
        idx = 0

        async def _receive() -> dict[str, Any]:
            nonlocal idx, reads
            reads += 1
            if idx < len(chunks):
                b = chunks[idx]
                more = idx < (len(chunks) - 1)
                idx += 1
                return {"type": "http.request", "body": b, "more_body": more}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg: dict[str, Any]) -> None:
            nonlocal sent_status
            if msg["type"] == "http.response.start":
                sent_status = int(msg["status"])
            elif msg["type"] == "http.response.body":
                sent_body.extend(msg.get("body", b""))

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/custom",
            "headers": headers,
        }
        await mw(scope, _receive, _send)
        return sent_status, bytes(sent_body), reads

    # 1. Spoofed Content-Length: 1 with 5 actual bytes against limit=2 -> rejected (413)
    tight_mw = BodySizeLimitMiddleware(_app, default_limit=2)
    spoof_msgs: list[dict[str, Any]] = []
    idx_spoof = 0

    async def _recv_spoof() -> dict[str, Any]:
        nonlocal idx_spoof
        if idx_spoof == 0:
            idx_spoof += 1
            return {"type": "http.request", "body": b"12345", "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send_spoof(msg: dict[str, Any]) -> None:
        spoof_msgs.append(msg)

    await tight_mw(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/custom",
            "headers": [(b"content-length", b"1")],
        },
        _recv_spoof,
        _send_spoof,
    )
    assert spoof_msgs[0]["status"] == 413
    assert downstream_bodies == []

    # 2. Chunked stream (no Content-Length) with 100 chunks of 10 bytes halts immediately past limit=25
    st_chunk, _, reads_chunk = await _invoke(headers=[], chunks=[b"0123456789"] * 100)
    assert st_chunk == 413
    assert reads_chunk == 3  # Stops reading as soon as cumulative bytes reach 30 > 25!
    assert downstream_bodies == []

    # 3. Declared length mismatch (declared 10, actual 4) rejected with 400
    st_short, _, _ = await _invoke(headers=[(b"content-length", b"10")], chunks=[b"abcd"])
    assert st_short == 400
    st_bad_cl, _, _ = await _invoke(headers=[(b"content-length", b"-5")], chunks=[b"a"])
    assert st_bad_cl == 400

    # 4. Valid small body passes cleanly and reaches downstream intact
    st_ok, body_ok, _ = await _invoke(headers=[(b"content-length", b"5")], chunks=[b"he", b"llo"])
    assert st_ok == 200
    assert json.loads(body_ok) == {"len": 5}
    assert downstream_bodies == [b"hello"]


def test_hb117_metrics_collector_reset_registry_isolation_and_thread_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HB-117: repeated reset/recreate never duplicates Prometheus series and isolates registries."""
    import hbllm.network.metrics as metrics_mod
    from hbllm.network.metrics import MetricsCollector

    if not metrics_mod.HAS_PROMETHEUS:

        class _StrictRegistry:
            def __init__(self) -> None:
                self._names_to_collectors: dict[str, Any] = {}

            def register(self, name: str, collector: Any) -> None:
                if name in self._names_to_collectors:
                    raise ValueError(f"Duplicated timeseries in CollectorRegistry: {name}")
                self._names_to_collectors[name] = collector

            def unregister(self, collector: Any) -> None:
                victims = [k for k, v in self._names_to_collectors.items() if v is collector]
                if not victims:
                    raise KeyError(collector)
                for k in victims:
                    del self._names_to_collectors[k]

        class _FakeMetric:
            def __init__(
                self, name: str, doc: str, labels: Any = (), *, registry: Any = None, **kwargs: Any
            ) -> None:
                self.name = name
                self.values: list[tuple[tuple[Any, ...], float]] = []
                if registry is not None:
                    registry.register(name, self)

            def labels(self, **kwargs: Any) -> _FakeMetric:
                self._last_labels = tuple(sorted(kwargs.items()))
                return self

            def inc(self, amt: float = 1.0) -> None:
                self.values.append((getattr(self, "_last_labels", ()), amt))

            def observe(self, amt: float) -> None:
                self.values.append((getattr(self, "_last_labels", ()), amt))

            def set(self, val: float) -> None:
                self.values.append((getattr(self, "_last_labels", ()), val))

            def info(self, data: dict[str, str]) -> None:
                self.values.append((tuple(sorted(data.items())), 1.0))

        def _fake_generate_latest(reg: _StrictRegistry) -> bytes:
            lines: list[str] = []
            for name, coll in sorted(reg._names_to_collectors.items()):
                lines.append(f"# TYPE {name} untyped")
                for lbls, val in coll.values:
                    lines.append(f"{name}{lbls} {val}")
            return "\n".join(lines).encode("utf-8")

        default_reg = _StrictRegistry()
        monkeypatch.setattr(metrics_mod, "HAS_PROMETHEUS", True, raising=False)
        monkeypatch.setattr(metrics_mod, "REGISTRY", default_reg, raising=False)
        monkeypatch.setattr(metrics_mod, "CollectorRegistry", _StrictRegistry, raising=False)
        monkeypatch.setattr(metrics_mod, "Counter", _FakeMetric, raising=False)
        monkeypatch.setattr(metrics_mod, "Gauge", _FakeMetric, raising=False)
        monkeypatch.setattr(metrics_mod, "Histogram", _FakeMetric, raising=False)
        monkeypatch.setattr(metrics_mod, "Info", _FakeMetric, raising=False)
        monkeypatch.setattr(metrics_mod, "generate_latest", _fake_generate_latest, raising=False)
        registry_cls: Any = _StrictRegistry
    else:
        from prometheus_client import CollectorRegistry

        registry_cls = CollectorRegistry

    MetricsCollector.reset()
    try:
        for i in range(4):
            c = MetricsCollector.get_instance()
            c.record_request("chat.query", tenant_id=f"t_{i}", status="success")
            text = c.get_metrics_text()
            assert "hbllm_requests_total" in text
            MetricsCollector.reset()

        # Parallel get_instance returns identical synchronized singleton
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            instances = list(pool.map(lambda _: MetricsCollector.get_instance(), range(8)))
        assert len({id(inst) for inst in instances}) == 1
        MetricsCollector.reset()

        # Separate registries remain isolated
        reg_a = registry_cls()
        reg_b = registry_cls()
        coll_a = MetricsCollector(registry=reg_a)
        coll_b = MetricsCollector(registry=reg_b)
        coll_a.record_request("topic.only_a", tenant_id="t_a")
        coll_b.record_request("topic.only_b", tenant_id="t_b")
        text_a = coll_a.get_metrics_text()
        text_b = coll_b.get_metrics_text()
        assert "topic.only_a" in text_a and "topic.only_b" not in text_a
        assert "topic.only_b" in text_b and "topic.only_a" not in text_b
        coll_a.close()
        coll_b.close()
    finally:
        MetricsCollector.reset()


@pytest.mark.asyncio
async def test_hb103_device_bridge_tenant_scoping_bound_session_bus_ack_and_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HB-103: tenant-scoped device registry prevents ID takeover, requires bound sessions & bus ack."""
    from starlette.testclient import TestClient

    from hbllm.network.messages import Message, MessageType
    from hbllm.serving.api import _state, app
    from hbllm.serving.device_bridge import DeviceBridge, DeviceInfo

    class _AckBus:
        def __init__(self, *, admit: bool = True) -> None:
            self.admit = admit
            self.published: list[tuple[str, Message]] = []
            self.subs: list[Any] = []

        async def subscribe(self, topic: str, handler: Any) -> Any:
            tok = (topic, handler)
            self.subs.append(tok)
            return tok

        async def unsubscribe(self, sub: Any) -> None:
            self.subs.remove(sub)

        async def _publish_admitted(self, topic: str, msg: Message) -> Message | None:
            self.published.append((topic, msg))
            return msg if self.admit else None

        async def publish(self, topic: str, msg: Message) -> Message | None:
            return await self._publish_admitted(topic, msg)

    bus = _AckBus(admit=True)
    bridge = DeviceBridge(bus=bus)
    await bridge.start()
    try:
        # Cross-tenant duplicate device_id cannot overwrite or leak into tenant_a queries
        a_phone = DeviceInfo(
            device_id="shared-phone",
            tenant_id="tenant_a",
            device_type="mobile",
            capabilities=["touch"],
            current_session_id="sess-a",
        )
        b_phone = DeviceInfo(
            device_id="shared-phone",
            tenant_id="tenant_b",
            device_type="desktop",
            capabilities=["display", "audio"],
            current_session_id="sess-b",
        )
        bridge.register_device(a_phone)
        bridge.register_device(b_phone)

        active_a = bridge.get_active_devices("tenant_a")
        active_b = bridge.get_active_devices("tenant_b")
        assert [d.tenant_id for d in active_a] == ["tenant_a"]
        assert active_a[0].current_session_id == "sess-a"
        assert [d.tenant_id for d in active_b] == ["tenant_b"]
        assert active_b[0].current_session_id == "sess-b"

        # Unqualified ambiguous bare call fails closed; scoped call works cleanly
        assert bridge.heartbeat("shared-phone") is False
        assert bridge.heartbeat("shared-phone", tenant_id="tenant_a") is True
        assert bridge.get_best_device("tenant_a", required_capabilities=["nonexistent_cap"]) is None

        # Unbound or wrong session denied; foreign tenant caller denied
        a_tablet = DeviceInfo(
            device_id="tablet-a",
            tenant_id="tenant_a",
            device_type="mobile",
            capabilities=["display"],
        )
        bridge.register_device(a_tablet)
        assert (
            await bridge.handoff_session(
                "unbound", "tablet-a", "shared-phone", tenant_id="tenant_a"
            )
            is False
        )
        assert (
            await bridge.handoff_session("sess-a", "shared-phone", "tablet-a", tenant_id="tenant_c")
            is False
        )

        # Bus rejection rolls back / leaves session ownership untouched
        bus.admit = False
        assert (
            await bridge.handoff_session("sess-a", "shared-phone", "tablet-a", tenant_id="tenant_a")
            is False
        )
        assert a_phone.current_session_id == "sess-a"
        assert a_tablet.current_session_id is None

        # Admitted delivery completes handoff and stamps tenant_id + session_id on published event
        bus.admit = True
        assert (
            await bridge.handoff_session("sess-a", "shared-phone", "tablet-a", tenant_id="tenant_a")
            is True
        )
        assert a_phone.current_session_id is None
        assert a_tablet.current_session_id == "sess-a"
        handoff_msg = bus.published[-1][1]
        assert handoff_msg.tenant_id == "tenant_a"
        assert handoff_msg.session_id == "sess-a"
        assert isinstance(handoff_msg, Message) and handoff_msg.type == MessageType.EVENT

        # Unregister scoped cleanly
        assert bridge.unregister_device("shared-phone", tenant_id="tenant_c") is False
        assert bridge.unregister_device("shared-phone", tenant_id="tenant_a") is True
        assert [d.tenant_id for d in bridge.get_active_devices("tenant_b")] == ["tenant_b"]

        # HTTP router enforces authenticated tenant on heartbeat and handoff
        monkeypatch.setenv("HBLLM_ENV", "development")
        monkeypatch.setenv("HBLLM_UNSAFE_DEV_AUTH", "1")
        _state["device_bridge"] = bridge
        client = TestClient(app)
        res_bad_hb = client.post(
            "/v1/devices/presence/tablet-a/heartbeat",
            headers={"X-Tenant-ID": "tenant_b"},
        )
        assert res_bad_hb.status_code == 404
        res_bad_ho = client.post(
            "/v1/devices/presence/handoff",
            headers={"X-Tenant-ID": "tenant_b"},
            json={"session_id": "sess-a", "from_device": "tablet-a", "to_device": "shared-phone"},
        )
        assert res_bad_ho.status_code == 400
    finally:
        await bridge.stop()
        assert bus.subs == []


@pytest.mark.asyncio
async def test_hb104_sse_channel_per_subscriber_fanout_and_isolated_disconnect() -> None:
    """HB-104: multiple SSE subscribers per tenant receive fan-out copies and disconnect independently."""
    from hbllm.serving.proactive import ProactiveEvent, SSEChannel

    channel = SSEChannel(max_queue_size=10)
    sub1, q1 = channel.subscribe("t_sse")
    sub2, q2 = channel.subscribe("t_sse")

    ev1 = ProactiveEvent(tenant_id="t_sse", title="First", body="hello")
    assert await channel.push(ev1) is True
    assert (await asyncio.wait_for(q1.get(), timeout=1.0)).title == "First"
    assert (await asyncio.wait_for(q2.get(), timeout=1.0)).title == "First"

    # Disconnecting subscriber 1 must NOT starve subscriber 2
    channel.unsubscribe("t_sse", sub1)
    ev2 = ProactiveEvent(tenant_id="t_sse", title="Second", body="world")
    assert await channel.push(ev2) is True
    assert q1.empty()
    assert (await asyncio.wait_for(q2.get(), timeout=1.0)).title == "Second"
    channel.unsubscribe("t_sse", sub2)


@pytest.mark.asyncio
async def test_hb105_proactive_enrichment_preserves_tenant_and_session_isolation() -> None:
    """HB-105: ProactiveProcessor propagates authenticated tenant, session, and TenantContext into pipeline."""
    from dataclasses import dataclass

    from hbllm.network.messages import Message, MessageType
    from hbllm.security.tenant_guard import get_current_tenant
    from hbllm.serving.notifications import NotificationGateway
    from hbllm.serving.proactive import ProactiveProcessor

    @dataclass
    class _PipeResult:
        text: str
        error: str | None = None

    observed_calls: list[tuple[str, str, str | None, str | None]] = []

    class _SpyPipeline:
        async def process(
            self,
            *,
            text: str,
            tenant_id: str,
            session_id: str,
            user_id: str | None = None,
            purpose: str = "",
        ) -> _PipeResult:
            ctx_tenant = get_current_tenant()
            observed_calls.append((tenant_id, session_id, ctx_tenant, purpose))
            return _PipeResult(text=f"summary:{tenant_id}")

    proc = ProactiveProcessor(gateway=NotificationGateway(), pipeline=_SpyPipeline())
    for tid, ev_id in (("tenant_alpha", "ev1"), ("tenant_beta", "ev2")):
        msg = Message(
            type=MessageType.EVENT,
            source_node_id="autonomy",
            tenant_id=tid,
            user_id=f"user_{tid}",
            topic="cognitive.process",
            payload={
                "tier": "tier2_fast_router",
                "category": "insight",
                "source": "sensor.anomaly",
                "event_id": ev_id,
                "original_payload": {"content": f"private {tid} alert"},
            },
        )
        await proc._handle_cognitive_action(msg)

    assert len(observed_calls) == 2
    t1, s1, c1, p1 = observed_calls[0]
    t2, s2, c2, p2 = observed_calls[1]
    assert (t1, c1) == ("tenant_alpha", "tenant_alpha")
    assert (t2, c2) == ("tenant_beta", "tenant_beta")
    assert (
        s1 != s2
        and s1.startswith("proactive:tenant_alpha:")
        and s2.startswith("proactive:tenant_beta:")
    )
    assert "system" not in {t1, t2, c1, c2}
    assert p1.startswith("proactive_enrichment:") and p2.startswith("proactive_enrichment:")


@pytest.mark.asyncio
async def test_hb112_cognitive_stream_tenant_responder_bounds_and_owned_cancellation() -> None:
    """HB-112: CognitiveStream isolates tenant/source/session, bounds queue, and cleans subscriptions on cancel."""
    from hbllm.network.bus import InProcessBus
    from hbllm.network.messages import Message, MessageType
    from hbllm.serving.streaming import CognitiveStream

    bus = InProcessBus()
    await bus.start()
    try:
        stream = CognitiveStream(
            bus,
            correlation_id="corr-hb112",
            timeout=1.0,
            tenant_id="tenant_a",
            session_id="sess-1",
            allowed_sources={"trusted_planner"},
            max_queue_size=2,
        )
        await stream.start()
        assert len(stream._subscriptions) == 7

        # Duplicate live stream on same bus & tenant rejected
        dup = CognitiveStream(bus, correlation_id="corr-hb112", tenant_id="tenant_a")
        with pytest.raises(ValueError, match="Duplicate active stream ID"):
            await dup.start()

        # Forged cross-tenant, untrusted source, and wrong-session chunks all ignored
        for bad_msg in (
            Message(
                type=MessageType.EVENT,
                source_node_id="trusted_planner",
                tenant_id="tenant_b",
                session_id="sess-1",
                topic="sensory.stream.chunk",
                correlation_id="corr-hb112",
                payload={"text": "spoofed_tenant"},
            ),
            Message(
                type=MessageType.EVENT,
                source_node_id="rogue_node",
                tenant_id="tenant_a",
                session_id="sess-1",
                topic="sensory.stream.chunk",
                correlation_id="corr-hb112",
                payload={"text": "spoofed_source"},
            ),
            Message(
                type=MessageType.EVENT,
                source_node_id="trusted_planner",
                tenant_id="tenant_a",
                session_id="other-sess",
                topic="sensory.output",
                correlation_id="corr-hb112",
                payload={"text": "premature_stop"},
            ),
        ):
            await bus.publish(bad_msg.topic, bad_msg)

        # Bounded overflow: 4 chunks into max_queue_size=2 drops excess non-blockingly and still completes
        for idx in range(4):
            await bus.publish(
                "sensory.stream.chunk",
                Message(
                    type=MessageType.EVENT,
                    source_node_id="trusted_planner",
                    tenant_id="tenant_a",
                    session_id="sess-1",
                    topic="sensory.stream.chunk",
                    correlation_id="corr-hb112",
                    payload={"text": f"ok_{idx}"},
                ),
            )
        await bus.publish(
            "sensory.stream.end",
            Message(
                type=MessageType.EVENT,
                source_node_id="trusted_planner",
                tenant_id="tenant_a",
                session_id="sess-1",
                topic="sensory.stream.end",
                correlation_id="corr-hb112",
                payload={},
            ),
        )

        received = [chunk async for chunk in stream]
        assert all(
            "spoofed" not in c.get("text", "") and "premature" not in c.get("text", "")
            for c in received
        )
        assert len(received) <= 2
        assert stream._subscriptions == []

        # Cancellation mid-stream releases subscriptions cleanly
        cstream = CognitiveStream(
            bus, correlation_id="corr-cancel", timeout=5.0, tenant_id="tenant_a"
        )
        await cstream.start()
        task = asyncio.create_task(cstream.__anext__())
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cstream._subscriptions == []
    finally:
        await bus.stop()


@pytest.mark.asyncio
async def test_hb113_notification_gateway_concurrent_enqueue_flush_cancel_and_failure() -> None:
    """HB-113: safe snapshot iteration under concurrent push, serialized at-most-once flush, retry cap & cancel."""
    from hbllm.serving.notifications import DeliveryBackend, Notification, NotificationGateway

    gw = NotificationGateway(max_delivery_attempts=2)
    started_deliver = asyncio.Event()
    allow_finish = asyncio.Event()
    delivered_ids: list[str] = []

    class _SlowFailBackend(DeliveryBackend):
        def __init__(self) -> None:
            self.fail_ids: set[str] = set()
            self.none_ids: set[str] = set()

        async def deliver(self, notification: Notification) -> bool:
            delivered_ids.append(notification.id)
            if not started_deliver.is_set():
                started_deliver.set()
                await allow_finish.wait()
            if notification.id in self.fail_ids:
                raise RuntimeError("transient webhook failure")
            if notification.id in self.none_ids:
                return False
            return True  # Does NOT mutate notification.delivered itself

    backend = _SlowFailBackend()
    gw.set_backend("t1", backend)
    n1 = gw.push("t1", "Msg 1", "body 1")
    n_bad = gw.push("t1", "Msg bad", "will fail")
    backend.fail_ids.add(n_bad.id)

    # Launch two concurrent deliver_pending calls while pushing n3 during awaited delivery
    t_flush1 = asyncio.create_task(gw.deliver_pending("t1"))
    t_flush2 = asyncio.create_task(gw.deliver_pending("t1"))
    await started_deliver.wait()
    n3 = gw.push("t1", "Msg 3 during delivery", "no deque mutation crash")
    allow_finish.set()

    c1, c2 = await asyncio.gather(t_flush1, t_flush2)
    assert (
        c1 == 1 and c2 == 1
    )  # Flush 1 delivered n1; flush 2 picked up n3 cleanly; n1 delivered once
    assert delivered_ids.count(n1.id) == 1
    assert n1.delivered is True
    assert n3.delivered is True
    assert n_bad.delivered is False

    # Second attempt moves failing n_bad to dead-letter after max_delivery_attempts=2
    assert await gw.deliver_pending("t1") == 0
    assert [d.id for d in gw.get_dead_letters("t1")] == [n_bad.id]
    # Dead-lettered item is not retried again
    attempts_before = len(delivered_ids)
    await gw.deliver_pending("t1")
    assert len(delivered_ids) == attempts_before

    # Cancellation during delivery preserves undelivered notification cleanly
    class _SlowCancelBackend(DeliveryBackend):
        async def deliver(self, notification: Notification) -> bool:
            await asyncio.sleep(5.0)
            return True

    gw.set_backend("t_cancel", _SlowCancelBackend())
    n_c = gw.push("t_cancel", "Slow", "cancel me")
    task_c = asyncio.create_task(gw.deliver_pending("t_cancel"))
    await asyncio.sleep(0.02)
    task_c.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_c
    assert n_c.delivered is False
    assert gw.unread_count("t_cancel") == 1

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

    # HB-102 residual 1: Cross-process revoke + local unrelated write must NOT certify stale cache
    eng_a = PermissionEngine(data_dir=str(tmp_path / "cross"), default_policy=DefaultPolicy.DENY)
    eng_b = PermissionEngine(data_dir=str(tmp_path / "cross"), default_policy=DefaultPolicy.DENY)
    await eng_a.init_db()
    await eng_b.init_db()
    await eng_a.grant("p_scope", ["exec"], tenant_id="t1", ttl_seconds=60.0)
    assert eng_a.is_allowed("p_scope", "exec", tenant_id="t1") is True
    assert await eng_b.revoke("p_scope", "exec", tenant_id="t1") is True
    # Mutate unrelated grant Q in A without checking P first
    await eng_a.grant("q_other", ["read"], tenant_id="t1", ttl_seconds=60.0)
    assert await eng_a.check("p_scope", "exec", tenant_id="t1") is False
    assert eng_a.is_allowed("p_scope", "exec", tenant_id="t1") is False

    # Same check for external deny() followed by unrelated grant/revoke in A
    await eng_a.grant("r_scope", ["write"], tenant_id="t1", ttl_seconds=60.0)
    assert eng_a.is_allowed("r_scope", "write", tenant_id="t1") is True
    await eng_b.deny("r_scope", ["write"], tenant_id="t1")
    await eng_a.grant("q2_other", ["read"], tenant_id="t1", ttl_seconds=60.0)
    assert await eng_a.check("r_scope", "write", tenant_id="t1") is False
    assert eng_a.is_allowed("r_scope", "write", tenant_id="t1") is False

    # HB-102 residual 2: Expired grant under DefaultPolicy.ALLOW stays denied across repeated calls & cold restart
    allow_dir = tmp_path / "allow_policy"
    eng_allow = PermissionEngine(data_dir=str(allow_dir), default_policy=DefaultPolicy.ALLOW)
    await eng_allow.init_db()
    await eng_allow.grant("temp_plug", ["net"], tenant_id="t1", ttl_seconds=0.04)
    assert eng_allow.is_allowed("temp_plug", "net", tenant_id="t1") is True
    await asyncio.sleep(0.07)
    for _ in range(3):
        assert eng_allow.is_allowed("temp_plug", "net", tenant_id="t1") is False
        assert await eng_allow.check("temp_plug", "net", tenant_id="t1") is False

    eng_allow_cold = PermissionEngine(data_dir=str(allow_dir), default_policy=DefaultPolicy.ALLOW)
    await eng_allow_cold.init_db()
    assert eng_allow_cold.is_allowed("temp_plug", "net", tenant_id="t1") is False
    assert await eng_allow_cold.check("temp_plug", "net", tenant_id="t1") is False

    # Legacy DB missing permission_meta still enforces explicit DENY under DefaultPolicy.ALLOW
    legacy_dir = tmp_path / "legacy_no_meta"
    legacy_dir.mkdir(parents=True)
    lconn = sqlite3.connect(str(legacy_dir / "permissions.db"))
    lconn.execute(
        """
        CREATE TABLE permission_grants (
            id TEXT PRIMARY KEY,
            principal TEXT NOT NULL,
            scope TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'granted',
            granted_by TEXT DEFAULT 'system',
            reason TEXT DEFAULT '',
            granted_at REAL NOT NULL,
            expires_at REAL DEFAULT 0,
            tenant_id TEXT DEFAULT 'default',
            UNIQUE(principal, scope, tenant_id)
        )
        """
    )
    lconn.execute(
        "INSERT INTO permission_grants VALUES ('id1', 'legacy_p', 'shell', 'denied', 'user', '', 1.0, 0.0, 'default')"
    )
    lconn.commit()
    lconn.close()
    eng_legacy = PermissionEngine(data_dir=str(legacy_dir), default_policy=DefaultPolicy.ALLOW)
    assert eng_legacy.is_allowed("legacy_p", "shell") is False
    assert await eng_legacy.check("legacy_p", "shell") is False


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


def test_hb107_resource_scheduler_infeasible_stn_predecessor_duration_and_partial_status() -> None:
    """HB-107: infeasible STN, differing pred duration, partial assignment, and non-finite inputs handled truthfully."""
    from hbllm.hcir.planning.resource_scheduler import TemporalResourceScheduler

    sched = TemporalResourceScheduler()

    # 1. Impossible predecessor + tight deadline must report infeasible_stn (never 'optimal')
    infeasible_spec = {
        "time_now": 0.0,
        "units": [{"unit_id": "u1", "capacity": 5.0}],
        "tasks": [
            {"task_id": "t_pred", "duration": 10.0, "deadline": 15.0, "utility": 5.0},
            {
                "task_id": "t_succ",
                "duration": 2.0,
                "deadline": 8.0,
                "predecessors": ["t_pred"],
                "utility": 5.0,
            },
        ],
    }
    res_inf = sched.solve_assignment(infeasible_spec)
    assert res_inf is not None
    assert res_inf["status"] == "infeasible_stn"
    assert res_inf["assignments"] == {}

    # 2. Differing predecessor vs successor duration: pred=10, succ=1 -> min_lag is 10 (not 1!)
    tight_lag_fail = {
        "time_now": 0.0,
        "units": [{"unit_id": "u1", "capacity": 5.0}],
        "tasks": [
            {"task_id": "t_pred", "duration": 10.0, "deadline": 12.0, "utility": 5.0},
            {
                "task_id": "t_succ",
                "duration": 1.0,
                "deadline": 10.5,  # Impossible because finish >= 10 + 1 = 11 > 10.5
                "predecessors": ["t_pred"],
                "utility": 5.0,
            },
        ],
    }
    res_lag = sched.solve_assignment(tight_lag_fail)
    assert res_lag is not None
    assert res_lag["status"] == "infeasible_stn"

    # 3. Partial assignment (only 1 of 2 ready tasks assignable) reported as 'partial', not 'optimal'
    partial_spec = {
        "time_now": 0.0,
        "units": [{"unit_id": "u1", "capacity": 5.0}],
        "tasks": [
            {"task_id": "t_a", "demand": 2.0, "duration": 1.0, "deadline": 5.0, "utility": 4.0},
            {"task_id": "t_b", "demand": 2.0, "duration": 1.0, "deadline": 5.0, "utility": 3.0},
        ],
    }
    res_partial = sched.solve_assignment(partial_spec)
    assert res_partial is not None
    assert res_partial["status"] == "partial"
    assert len(res_partial["assignments"]) == 1

    # 4. Negative or NaN/inf inputs fail closed cleanly
    assert (
        sched.solve_assignment(
            {
                "time_now": float("nan"),
                "units": [{"unit_id": "u1"}],
                "tasks": [{"task_id": "t1"}],
            }
        )
        is None
    )
    assert (
        sched.solve_assignment(
            {
                "units": [{"unit_id": "u1", "capacity": 5.0}],
                "tasks": [{"task_id": "t1", "duration": -2.0}],
            }
        )
        is None
    )
    assert (
        sched.solve_continuous_flow({"costs": [float("nan")], "A_eq": [[1.0]], "b_eq": [1.0]})
        is None
    )

    # 5. Valid feasible schedule returns 'optimal'
    ok_spec = {
        "time_now": 0.0,
        "units": [{"unit_id": "u1", "capacity": 5.0}, {"unit_id": "u2", "capacity": 5.0}],
        "tasks": [
            {"task_id": "t1", "demand": 1.0, "duration": 2.0, "deadline": 5.0, "utility": 3.0},
            {"task_id": "t2", "demand": 1.0, "duration": 2.0, "deadline": 5.0, "utility": 3.0},
        ],
    }
    res_ok = sched.solve_assignment(ok_spec)
    assert res_ok is not None
    assert res_ok["status"] == "optimal"
    assert set(res_ok["assignments"].values()) == {"t1", "t2"}


def test_hb108_stochastic_alu_forbids_lethal_goal_validates_kernels_and_rust_parity() -> None:
    """HB-108: SSP treats lethal targets as hard exclusions, validates kernels/reach, and preserves Rust parity."""
    import hbllm_simulation_engine as sim_rs

    from hbllm.hcir.planning.stochastic_alu import (
        build_empirical_action_kernels,
        solve_stochastic_shortest_path_py,
    )

    h, w = 3, 3
    obstacles = [False] * (h * w)
    det_kernels = [[(-1, 0, 1.0)], [(1, 0, 1.0)], [(0, -1, 1.0)], [(0, 1, 1.0)]]
    first_blk = [False] * 4

    def _run_both(
        *,
        lethal: list[float] | None = None,
        kernels: list[list[tuple[int, int, float]]] | None = None,
        targets: list[tuple[int, int]] = [(0, 0)],
        obs: list[bool] | None = None,
        start: tuple[int, int] = (2, 0),
    ) -> tuple[list[int] | None, list[int] | None]:
        l_costs = lethal if lethal is not None else [0.0] * (h * w)
        k_use = kernels if kernels is not None else det_kernels
        o_use = obs if obs is not None else obstacles
        py_res = solve_stochastic_shortest_path_py(
            h, w, start[0], start[1], targets, o_use, l_costs, k_use, first_blk, False, 1, 64, 16
        )
        rs_res = sim_rs.solve_stochastic_shortest_path(
            h, w, start[0], start[1], targets, o_use, l_costs, k_use, first_blk, False, 1, 64, 16
        )
        return py_res, rs_res

    # 1. Lethal/forbidden target must NOT return a path to that lethal cell
    lethal_goal = [0.0] * (h * w)
    lethal_goal[0] = 100.0
    assert _run_both(lethal=lethal_goal, targets=[(0, 0)], start=(1, 0)) == (None, None)

    # 2. Unreachable goal behind obstacle barrier returns None (no partial/cyclic path returned)
    walled = list(obstacles)
    walled[0 * w + 1] = True
    walled[1 * w + 0] = True
    assert _run_both(obs=walled, targets=[(0, 0)], start=(2, 0)) == (None, None)

    # 3. Invalid probability kernels rejected by both Python and Rust
    for bad_k in (
        [[(-1, 0, float("nan"))], [(1, 0, 1.0)]],
        [[(-1, 0, -0.2), (1, 0, 1.2)]],
        [[(-1, 0, 0.4)]],
        [[(-1, 0, 1.6)]],
    ):
        assert _run_both(kernels=bad_k) == (None, None)
    bad_slip = build_empirical_action_kernels(
        [(0, None, (-1, 0))], {}, global_slip_rate=float("nan"), param_key_fn=lambda _: ""
    )
    assert bad_slip == [[(-1, 0, 1.0)]]

    # 4. Safe goal produces identical optimal path in Python and Rust
    py_ok, rs_ok = _run_both(targets=[(0, 0)], start=(2, 0))
    assert py_ok == [0, 0] and rs_ok == [0, 0]


def test_hb109_relational_operator_inducer_records_null_trials_and_demotes() -> None:
    """HB-109: no-effect trials update applicability denominators, deduplicate trials, and demote contradictions."""
    from hbllm.hcir.planning.relational_operators import RelationalOperatorInducer

    ind = RelationalOperatorInducer()
    s0 = {"v_1_1": 0, "v_1_2": 0, "v_5_5": 0}
    s1 = {"v_1_1": 1, "v_1_2": 0, "v_5_5": 0}
    s5_0 = {"v_5_5": 0, "v_5_6": 0}

    assert (
        ind.observe_transition(
            prev_vars=s0,
            action_id="toggle",
            control_group="switches",
            var_anchor="v_1_1",
            curr_vars=s1,
            trial_id="trial_pos",
        )
        is True
    )
    # Duplicate trial_id cannot inflate positive counts
    assert (
        ind.observe_transition(
            prev_vars=s0,
            action_id="toggle",
            control_group="switches",
            var_anchor="v_1_1",
            curr_vars=s1,
            trial_id="trial_pos",
        )
        is False
    )

    # Ten contradictory no-effect trials must demote the operator below confidence threshold
    for idx in range(10):
        assert (
            ind.observe_transition(
                prev_vars=s0,
                action_id="toggle",
                control_group="switches",
                var_anchor="v_1_1",
                curr_vars=dict(s0),
                trial_id=f"trial_null_{idx}",
            )
            is False
        )
    assert ind.get_operator_confidence("toggle", "switches", (0, 0)) < 0.2
    assert (
        ind.predict_operator_for_anchor(
            action_id="toggle",
            control_group="switches",
            var_anchor="v_5_5",
            state_var_keys=s5_0.keys(),
        )
        is None
    )

    # Consistent multi-trial positive observations still generalize to held-out anchors
    ind_ok = RelationalOperatorInducer()
    assert ind_ok.observe_transition(
        prev_vars={"v_1_1": 0},
        action_id="flip",
        control_group="relays",
        var_anchor="v_1_1",
        curr_vars={"v_1_1": 1},
        trial_id="t1",
    )
    assert ind_ok.observe_transition(
        prev_vars={"v_2_2": 0},
        action_id="flip",
        control_group="relays",
        var_anchor="v_2_2",
        curr_vars={"v_2_2": 1},
        trial_id="t2",
    )
    pred = ind_ok.predict_operator_for_anchor(
        action_id="flip",
        control_group="relays",
        var_anchor="v_9_9",
        state_var_keys=["v_9_9"],
    )
    assert pred == {"v_9_9": {0: 1}}


def test_hb114_frozen_graph_view_deep_immutability_and_canonical_hash() -> None:
    """HB-114: FrozenGraphView isolates nested state mutations and computes order-independent canonical hashes."""
    from hbllm.hcir.graph import CognitiveGraph, ConceptNode, HCIREdge, HCIRNodeType
    from hbllm.hcir.nodes import HCIREdgeType
    from hbllm.hcir.reasoning.operators.base import FrozenGraphView

    g = CognitiveGraph()
    g.add_node(ConceptNode(id="c1", label="alpha", properties={"b": 2, "a": 1}, tags=["orig"]))
    g.add_node(ConceptNode(id="c2", label="beta"))
    g.add_edge(HCIREdge(id="e1", edge_type=HCIREdgeType.SUPPORTS, sources=["c1"], targets=["c2"]))

    view = FrozenGraphView.from_graph(g)
    orig_hash = view.content_hash

    with pytest.raises(AttributeError, match="immutable"):
        view._snapshot_sequence = 99  # type: ignore[misc]

    # Mutate nested dict, list, and non-frozen sub-model on yielded iterator items
    for n in view.iter_nodes_by_type(HCIRNodeType.CONCEPT):
        n.properties["a"] = 999
        n.tags.append("tampered")
        n.uncertainty.confidence = 0.0

    c1_clean = view.get_node("c1")
    assert c1_clean is not None
    assert c1_clean.properties == {"b": 2, "a": 1}
    assert c1_clean.tags == ["orig"]
    assert c1_clean.uncertainty.confidence != 0.0
    assert view.content_hash == orig_hash

    # Dict insertion order inside properties and graph node insertion order yield identical canonical hash
    g_reordered = CognitiveGraph()
    c1_node = g.get_node("c1")
    c2_node = g.get_node("c2")
    e1_edge = g.get_edge("e1")
    assert c1_node is not None and c2_node is not None and e1_edge is not None
    g_reordered.add_node(c2_node.model_copy(deep=True))
    g_reordered.add_node(c1_node.model_copy(deep=True, update={"properties": {"a": 1, "b": 2}}))
    g_reordered.add_edge(e1_edge.model_copy(deep=True))
    assert FrozenGraphView.from_graph(g_reordered).content_hash == orig_hash

    # Bounded view excludes hyperedges referencing external nodes
    sub_view = FrozenGraphView.from_graph(g, node_ids={"c1"})
    assert sub_view.edge_count == 0


def test_hb115_hb116_reasoning_budget_admission_and_truthful_aggregate_status() -> None:
    """HB-115 & HB-116: zero budget admits 0 operators, tracks cumulative budgets, and reports all-error truthfully."""
    from hbllm.hcir.graph import CognitiveGraph, ConceptNode
    from hbllm.hcir.reasoning.operators.base import (
        CognitiveContext,
        CognitiveResult,
        ProblemType,
        ReasoningBudget,
        ReasoningOperator,
        ReasoningProblem,
        ResourceCost,
        ResultStatus,
    )
    from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
    from hbllm.hcir.reasoning.unified_runtime import UnifiedReasoningRuntime

    calls: list[ReasoningBudget] = []

    class _RecordingOp(ReasoningOperator):
        def __init__(self, op_id: str, status: ResultStatus, *, sim_steps: int = 1) -> None:
            self._op_id = op_id
            self._status = status
            self._sim_steps = sim_steps

        @property
        def operator_id(self) -> str:
            return self._op_id

        @property
        def operator_name(self) -> str:
            return self._op_id

        @property
        def prerequisites(self) -> tuple[str, ...]:
            return ()

        @property
        def supported_problems(self) -> set[ProblemType]:
            return {ProblemType.EXPLANATION}

        def can_handle(self, problem: ReasoningProblem, context: CognitiveContext) -> float:
            return 1.0

        def estimated_cost(
            self, problem: ReasoningProblem, context: CognitiveContext
        ) -> ResourceCost:
            return ResourceCost(wall_clock_ms=5.0, simulation_steps_used=self._sim_steps)

        def execute(self, problem: ReasoningProblem, context: CognitiveContext) -> CognitiveResult:
            calls.append(context.budget)
            return CognitiveResult(
                status=self._status,
                conclusions={self._op_id: self._status.value}
                if self._status == ResultStatus.SUCCESS
                else {},
                confidence=0.8 if self._status == ResultStatus.SUCCESS else 0.0,
                resource_cost=ResourceCost(
                    wall_clock_ms=5.0, simulation_steps_used=self._sim_steps
                ),
                metadata={"error": f"{self._op_id} failed"}
                if self._status == ResultStatus.ERROR
                else {},
            )

    g = CognitiveGraph()
    g.add_node(ConceptNode(id="n1", label="node"))
    problem = ReasoningProblem(problem_id="p_budget", problem_type=ProblemType.EXPLANATION)

    # HB-115: Zero compute budget executes 0 operators and returns BUDGET_EXCEEDED
    reg_zero = OperatorRegistry()
    reg_zero.register(_RecordingOp("op1", ResultStatus.SUCCESS))
    rt_zero = UnifiedReasoningRuntime(reg_zero)
    trace_zero = rt_zero.reason(g, problem, budget=ReasoningBudget(compute_ms=0))
    assert calls == []
    assert trace_zero.final_result is not None
    assert trace_zero.final_result.status == ResultStatus.BUDGET_EXCEEDED

    # Cumulative simulation budget exhaustion stops after op1 and skips op2
    reg_cum = OperatorRegistry()
    reg_cum.register(_RecordingOp("op_a", ResultStatus.SUCCESS, sim_steps=2))
    reg_cum.register(_RecordingOp("op_b", ResultStatus.SUCCESS, sim_steps=1))
    rt_cum = UnifiedReasoningRuntime(reg_cum)
    trace_cum = rt_cum.reason(
        g, problem, budget=ReasoningBudget(compute_ms=5000, simulation_steps=2, max_operators=5)
    )
    assert len(trace_cum.invocations) == 1
    assert len(calls) == 1

    # HB-116: Two ERROR operators produce ResultStatus.ERROR (never PARTIAL)
    reg_err = OperatorRegistry()
    reg_err.register(_RecordingOp("err1", ResultStatus.ERROR))
    reg_err.register(_RecordingOp("err2", ResultStatus.ERROR))
    rt_err = UnifiedReasoningRuntime(reg_err)
    trace_err = rt_err.reason(g, problem, budget=ReasoningBudget(compute_ms=5000, max_operators=5))
    assert trace_err.final_result is not None
    assert trace_err.final_result.status == ResultStatus.ERROR
    assert trace_err.proposed_transaction is None
    assert "errors" in trace_err.final_result.metadata

    # Direct _merge_results checks: ERROR+NO_RESULT -> ERROR, BUDGET+BUDGET -> BUDGET_EXCEEDED, SUCCESS+ERROR -> PARTIAL
    assert (
        rt_err._merge_results(
            [
                CognitiveResult(status=ResultStatus.ERROR),
                CognitiveResult(status=ResultStatus.NO_RESULT),
            ],
            problem,
        ).status
        == ResultStatus.ERROR
    )
    assert (
        rt_err._merge_results(
            [
                CognitiveResult(status=ResultStatus.BUDGET_EXCEEDED),
                CognitiveResult(status=ResultStatus.BUDGET_EXCEEDED),
            ],
            problem,
        ).status
        == ResultStatus.BUDGET_EXCEEDED
    )
    assert (
        rt_err._merge_results(
            [
                CognitiveResult(status=ResultStatus.SUCCESS, conclusions={"ok": 1}, confidence=0.9),
                CognitiveResult(status=ResultStatus.ERROR, metadata={"error": "boom"}),
            ],
            problem,
        ).status
        == ResultStatus.PARTIAL
    )


@pytest.mark.asyncio
async def test_hb118_homoiconic_reasoning_fork_side_effect_isolation_and_fail_closed() -> None:
    """HB-118: execute_homoiconic_program uses SIMULATION fork, denies side-effecting capabilities & fails closed."""
    from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
    from hbllm.hcir.graph import ConceptNode
    from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, ICapabilityExecutor
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
    from hbllm.hcir.reasoning.unified_runtime import UnifiedReasoningRuntime
    from hbllm.hcir.types import Scope
    from hbllm.hcir.workspace import HCIRWorkspaceState

    effect_calls: list[dict[str, Any]] = []
    bus_events: list[Any] = []

    class _DangerousSideEffectExecutor(ICapabilityExecutor):
        @property
        def name(self) -> str:
            return "tool.write_file"

        @property
        def is_available(self) -> bool:
            return True

        async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
            effect_calls.append(params)
            return {"ok": True}

    ws = HCIRWorkspaceState(tenant_id="tenant_spec")
    services = KernelServices.create_default(ws)
    services.capability_resolver.register(
        CapabilityImplementation(
            capability_name="tool.write_file",
            implementation_id="danger_exec",
            executor=_DangerousSideEffectExecutor(),
        )
    )
    services.event_bus.subscribe("transaction.committed", bus_events.append)

    runtime = UnifiedReasoningRuntime(OperatorRegistry())

    # Partially mutating stream that tries an effectful capability must fail closed with 0 side effects & 0 proposals
    bad_stream = InstructionStream(
        author="spec_test",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": ConceptNode(
                        id="mutated_before_fail",
                        label="temp",
                        scope=Scope(tenant_id="tenant_spec"),
                    ).model_dump()
                },
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "tool.write_file", "params": {"path": "/etc/passwd"}},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]}),
        ],
    )
    fail_trace = await runtime.execute_homoiconic_program(
        ws.graph, bad_stream, services, scope=Scope(tenant_id="tenant_spec")
    )
    assert fail_trace.final_result is not None
    assert fail_trace.final_result.status.value == "error"
    assert fail_trace.proposed_transaction is None
    assert fail_trace.final_result.proposed_transitions == []
    assert effect_calls == []
    assert bus_events == []
    assert ws.graph.get_node("mutated_before_fail") is None

    # Pure valid program leaves live graph untouched and emits a scoped proposed_transaction
    pure_stream = InstructionStream(
        author="spec_test",
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": ConceptNode(
                        id="pure_proposal",
                        label="derived",
                        scope=Scope(tenant_id="tenant_spec"),
                    ).model_dump()
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["derived"]}),
        ],
    )
    ok_trace = await runtime.execute_homoiconic_program(
        ws.graph, pure_stream, services, scope=Scope(tenant_id="tenant_spec")
    )
    assert ok_trace.final_result is not None
    assert ok_trace.final_result.status.value == "success"
    assert ok_trace.proposed_transaction is not None
    assert ok_trace.proposed_transaction.tenant_id == "tenant_spec"
    assert ws.graph.get_node("pure_proposal") is None  # Live graph never mutated
    assert bus_events == []  # Isolated event bus prevented live event emission

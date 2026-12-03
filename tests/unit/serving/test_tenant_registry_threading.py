"""Per-tenant owner-thread registry tests.

Regression: a `CognitiveSystem` built on one thread used to fail when
``process_dialogue`` ran on another thread — SQLite raised a cross-thread
``ProgrammingError``, the turn still reported success ("Understood."), and
nothing was durably stored.  The registry now builds and runs each tenant on
a dedicated single-worker executor.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.serving.cognitive_registry import (
    CognitiveSystemRegistry,
    _sanitize_tenant_slug,
)


def _mk_registry(tmp_path: Path, **kw: Any) -> CognitiveSystemRegistry:
    return CognitiveSystemRegistry(base_memory_dir=tmp_path, **kw)


def _reopen(tmp_path: Path, tenant: str) -> Any:
    return build_cognitive_system(
        CognitiveSystemConfig(
            world_id=f"tenant_{tenant}",
            memory_dir=tmp_path / _sanitize_tenant_slug(tenant),
            tenant_id=tenant,
            enable_logging=False,
            enable_brain_llm=False,
        )
    )


def _persisted_node_texts(system: Any) -> list[str]:
    pw = system.tiered_workspace.persistent
    return [repr(n) for n in pw.graph.nodes.values()]


@pytest.mark.asyncio
async def test_cross_thread_turn_persists_and_survives_reopen(tmp_path: Path) -> None:
    reg = _mk_registry(tmp_path)
    try:
        res = await reg.process_dialogue("acme", "A robin is not a mammal.")
        assert res.is_success is True
    finally:
        reg.close_all()

    # Fresh system on the same on-disk dir must see the durable write.
    sys2 = _reopen(tmp_path, "acme")
    try:
        texts = _persisted_node_texts(sys2)
        assert any("robin" in t for t in texts)
    finally:
        sys2.close()


@pytest.mark.asyncio
async def test_concurrent_turns_serialized_per_tenant_isolated_across_tenants(
    tmp_path: Path,
) -> None:
    reg = _mk_registry(tmp_path)
    try:
        turns_a = [reg.process_dialogue("acme", f"A sparrow-{i} is a bird.") for i in range(10)]
        turns_b = [reg.process_dialogue("globex", f"A thrush-{i} is a bird.") for i in range(10)]
        results = await asyncio.gather(*turns_a, *turns_b)
        assert all(r.is_success for r in results)
    finally:
        reg.close_all()

    sys_a = _reopen(tmp_path, "acme")
    sys_b = _reopen(tmp_path, "globex")
    try:
        texts_a = " ".join(_persisted_node_texts(sys_a))
        texts_b = " ".join(_persisted_node_texts(sys_b))
        assert "sparrow" in texts_a
        assert "thrush" in texts_b
        # Tenant isolation: no cross-contamination.
        assert "thrush" not in texts_a
        assert "sparrow" not in texts_b
    finally:
        sys_a.close()
        sys_b.close()


@pytest.mark.asyncio
async def test_eviction_closes_store_and_rebuild_recovers_data(
    tmp_path: Path,
) -> None:
    reg = _mk_registry(tmp_path, max_tenants=1)
    sys_a = reg.get_or_create("acme")
    store_a = sys_a.tiered_workspace.persistent.event_store
    try:
        res = await reg.process_dialogue("acme", "A robin is a bird.")
        assert res.is_success is True

        # Tenant B overflows the LRU — A's system must be closed on its own
        # owner thread after queued turns drain.
        res_b = await reg.process_dialogue("globex", "A wren is a bird.")
        assert res_b.is_success is True
        # give the queued close a moment to run on the retired executor
        await asyncio.sleep(0.5)
        with pytest.raises(sqlite3.ProgrammingError):
            store_a._conn.execute("SELECT 1").fetchall()

        # Re-accessing A rebuilds the system; the data survives.
        res_a2 = await reg.process_dialogue("acme", "A jay is a bird.")
        assert res_a2.is_success is True
    finally:
        reg.close_all()

    sys_a2 = _reopen(tmp_path, "acme")
    try:
        texts = " ".join(_persisted_node_texts(sys_a2))
        assert "robin" in texts
        assert "jay" in texts
    finally:
        sys_a2.close()


@pytest.mark.asyncio
async def test_busy_tenant_eviction_and_cold_build_leave_loop_responsive(monkeypatch):
    import threading
    from types import SimpleNamespace

    registry = CognitiveSystemRegistry(None, max_tenants=1, max_sessions=2)
    cold_started = threading.Event()
    release = threading.Event()
    events = []
    workers = set()

    def build(config):
        workers.add(threading.get_ident())
        tenant = config.tenant_id
        events.append((tenant, "open"))
        if tenant == "cold":
            cold_started.set()
            assert release.wait(5)
        return SimpleNamespace(
            process_dialogue=lambda text, **kw: events.append((tenant, text)),
            close=lambda: events.append((tenant, "close")),
        )

    monkeypatch.setattr("hbllm.runtime.bootstrap.build_cognitive_system", build)
    try:
        cold = asyncio.create_task(registry.process_dialogue("cold", "first"))
        assert await asyncio.to_thread(cold_started.wait, 2)
        warm = asyncio.create_task(registry.process_dialogue("warm", "second"))
        await asyncio.sleep(0)
        assert not warm.done()
        reopened = asyncio.create_task(registry.process_dialogue("cold", "third"))
        release.set()
        await asyncio.gather(cold, warm, reopened)
        assert [event for tenant, event in events if tenant == "cold"] == [
            "open",
            "first",
            "close",
            "open",
            "third",
        ]
        assert len(workers) == 1
        for tenant in ("a", "b", "c"):
            registry.record_session_turn(tenant, "s", "user", tenant)
        assert registry.get_session_turns("a", "s") == []
        assert registry.get_session_turns("c", "s")[0]["content"] == "c"
    finally:
        release.set()
        registry.close_all()
    assert not registry._retiring


@pytest.mark.asyncio
async def test_live_tenant_backup_restores_acknowledged_fact(tmp_path: Path) -> None:
    from hbllm.persistence.backup import BackupManager

    data_dir = tmp_path / "data"
    backup = BackupManager(data_dir, tmp_path / "backups")
    with pytest.raises(FileNotFoundError):
        backup.create_backup()

    registry = _mk_registry(data_dir / "tenants")
    try:
        result = await registry.process_dialogue("acme", "A robin is not a mammal.")
        assert result.is_success
        archive = await asyncio.to_thread(backup.create_backup)
    finally:
        registry.close_all()

    restored = tmp_path / "restored"
    backup.restore(archive, restored)
    system = _reopen(restored / "tenants", "acme")
    try:
        assert any("robin" in text for text in _persisted_node_texts(system))
    finally:
        system.close()

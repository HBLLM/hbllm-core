"""TransactionManager durable-commit ordering: fault-injection tests.

The SQLite commit inside ``SQLiteEventStore.batch()`` is the single durable
commit point.  Any failure up to and including that commit must reject the
transaction and revert the live mutation; a *post*-commit maintenance failure
(maybe_compact) must NOT roll the committed transaction back.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from hbllm.hcir.graph import GoalNode
from hbllm.hcir.kernel.event_bus import KernelEventBus, KernelEventType
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOp,
    TransactionOperation,
    TransactionStatus,
)
from hbllm.hcir.workspace import HCIRWorkspaceState


def _mk(
    tmp_path: Any, *, max_events: int | None = None
) -> tuple[SQLiteEventStore, HCIRWorkspaceState, TransactionManager, KernelEventBus]:
    store = SQLiteEventStore(tmp_path / "events.db", max_events=max_events)
    ws = HCIRWorkspaceState(event_store=store)
    bus = KernelEventBus()
    mgr = TransactionManager(ws, event_bus=bus)
    return store, ws, mgr, bus


def _tx(node_id: str = "g_fault") -> HCIRTransaction:
    return HCIRTransaction(
        author="fault-test",
        operations=[
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=GoalNode(id=node_id, description="durable test").model_dump(),
            )
        ],
    )


def _reopen(tmp_path: Any) -> SQLiteEventStore:
    return SQLiteEventStore(tmp_path / "events.db")


class TestDurableCommitPoint:
    def test_apply_failure_rejects_and_reverts(self, tmp_path, monkeypatch) -> None:
        store, ws, mgr, _bus = _mk(tmp_path)
        before = ws.graph.content_hash()
        monkeypatch.setattr(
            mgr,
            "_apply_operations",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("apply exploded")),
        )
        tx = mgr.commit(_tx())
        assert tx.status == TransactionStatus.REJECTED
        assert ws.graph.content_hash() == before
        assert ws.get_node("g_fault") is None
        assert all(t.id != tx.id for t in mgr.committed_log)
        store.close()
        reopened = _reopen(tmp_path)
        assert all(tx.id not in str(e.data) for e in reopened.get_events())
        reopened.close()

    def test_snapshot_failure_rejects_and_reverts(self, tmp_path, monkeypatch) -> None:
        store, ws, mgr, _bus = _mk(tmp_path)
        before = ws.graph.content_hash()
        monkeypatch.setattr(
            ws,
            "create_snapshot",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("snapshot exploded")),
        )
        tx = mgr.commit(_tx())
        assert tx.status == TransactionStatus.REJECTED
        assert ws.graph.content_hash() == before
        assert ws.get_node("g_fault") is None
        store.close()
        reopened = _reopen(tmp_path)
        assert all(tx.id not in str(e.data) for e in reopened.get_events())
        reopened.close()

    def test_sqlite_commit_failure_rejects_and_rolls_back(self, tmp_path, monkeypatch) -> None:
        store, ws, mgr, _bus = _mk(tmp_path)
        before = ws.graph.content_hash()

        manager = ws.snapshot_manager
        version = manager.current_version
        head = manager.branches["main"]

        class _BoomConn:
            """Proxy that fails only `commit` — every other call passes through."""

            def __init__(self, real: sqlite3.Connection) -> None:
                self._real = real

            def __getattr__(self, name: str) -> Any:
                return getattr(self._real, name)

            def commit(self) -> None:
                raise sqlite3.OperationalError("disk is gone")

        connection = store._conn
        monkeypatch.setattr(store, "_conn", _BoomConn(connection))
        tx = mgr.commit(_tx())
        assert manager.current_version == version
        assert manager.branches["main"] == head
        assert manager.get_snapshot(version + 1) is None
        assert tx.status == TransactionStatus.REJECTED
        assert ws.graph.content_hash() == before
        assert ws.get_node("g_fault") is None
        assert not connection.in_transaction
        monkeypatch.setattr(store, "_conn", connection)
        retry = mgr.commit(_tx("g_retry"))
        assert retry.is_committed
        store.close()
        reopened = _reopen(tmp_path)
        assert all(tx.id not in str(e.data) for e in reopened.get_events())
        replay = HCIRWorkspaceState(event_store=reopened)
        assert replay.get_node("g_fault") is None
        assert replay.get_node("g_retry") is not None
        reopened.close()

    def test_compaction_failure_keeps_commit(self, tmp_path, monkeypatch) -> None:
        store, ws, mgr, bus = _mk(tmp_path, max_events=0)
        seen: list[str] = []
        bus.subscribe("*", lambda ev: seen.append(ev.event_type))

        def _boom(*a: Any, **k: Any) -> None:
            raise RuntimeError("compaction exploded")

        monkeypatch.setattr(store, "compact", _boom)
        tx = mgr.commit(_tx())
        assert tx.status == TransactionStatus.COMMITTED
        assert ws.get_node("g_fault") is not None
        assert any(t.id == tx.id for t in mgr.committed_log)
        assert any(
            a.severity == "warning" and "compaction" in a.assertion.lower() for a in tx.annotations
        )
        assert KernelEventType.STORE_COMPACTION_FAILED in seen
        store.close()
        reopened = _reopen(tmp_path)
        assert any(tx.id in str(e.data) for e in reopened.get_events())
        reopened.close()

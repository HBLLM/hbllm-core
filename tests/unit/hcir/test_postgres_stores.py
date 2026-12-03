"""Hermetic contract tests for PostgresEventStore and PostgresSpanStore."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from typing import Any

import pytest

from hbllm.hcir.stores import (
    EventType,
    GraphEvent,
    PostgresEventStore,
    PostgresSpanStore,
    ingest_text,
)

_DDL_TYPE_RE = re.compile(r"\b(?:BIGSERIAL|DOUBLE PRECISION|BYTEA|BIGINT)\b")


def _translate_pg_sql(sql: str) -> str:
    translated = sql.replace("%s", "?")
    translated = translated.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
    translated = _DDL_TYPE_RE.sub(
        lambda m: {
            "BIGSERIAL": "INTEGER",
            "BIGINT": "INTEGER",
            "DOUBLE PRECISION": "REAL",
            "BYTEA": "BLOB",
        }[m.group(0)],
        translated,
    )
    return translated


class _SQLiteAsPgCursor:
    def __init__(self, inner: sqlite3.Cursor, conn_wrapper: _SQLiteAsPgConn) -> None:
        self._inner = inner
        self._wrapper = conn_wrapper

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        return self._inner.execute(_translate_pg_sql(sql), params)

    def executemany(self, sql: str, seq_of_params: Iterable[tuple[Any, ...]]) -> Any:
        if self._wrapper.fail_executemany:
            raise RuntimeError("injected pg executemany failure")
        return self._inner.executemany(_translate_pg_sql(sql), seq_of_params)

    def fetchone(self) -> Any:
        return self._inner.fetchone()

    def fetchall(self) -> list[Any]:
        return self._inner.fetchall()

    @property
    def rowcount(self) -> int:
        return self._inner.rowcount

    def close(self) -> None:
        self._inner.close()


class _SQLiteAsPgConn:
    """Minimal DB-API 2.0 PostgreSQL adapter over in-memory SQLite for hermetic tests."""

    def __init__(self) -> None:
        self._inner = sqlite3.connect(":memory:", check_same_thread=False)
        self.fail_executemany = False

    def cursor(self) -> _SQLiteAsPgCursor:
        return _SQLiteAsPgCursor(self._inner.cursor(), self)

    def commit(self) -> None:
        self._inner.commit()

    def rollback(self) -> None:
        self._inner.rollback()

    def close(self) -> None:
        self._inner.close()


def test_postgres_event_store_chain_batch_compact_and_hmac(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgresEventStore enforces hmac-v1 keys, chain integrity, batch rollback, and compaction."""
    conn = _SQLiteAsPgConn()
    monkeypatch.setenv("HBLLM_EVENT_CHAIN_KEY", "test-pg-chain-secret")
    store = PostgresEventStore(connection=conn, tenant_id="tenant_pg")

    for i in range(1, 5):
        store.append(
            GraphEvent(
                sequence=i,
                event_type=EventType.NODE_ADDED,
                timestamp=1000.0 + i,
                author="pg_test",
                data={"node_id": f"n{i}", "tenant_id": "tenant_pg"},
            )
        )
    assert store.latest_sequence() == 4
    assert store.event_count == 4
    assert store.verify_chain_integrity() is True
    assert len(store.get_events(from_sequence=2, to_sequence=3)) == 2

    # batch rollback leaves count & sequence unchanged
    with pytest.raises(RuntimeError, match="boom"):
        with store.batch():
            store.append(
                GraphEvent(
                    sequence=5,
                    event_type=EventType.NODE_ADDED,
                    timestamp=1005.0,
                    author="pg_test",
                    data={"node_id": "n5"},
                )
            )
            raise RuntimeError("boom")
    assert store.event_count == 4
    assert store.latest_sequence() == 4

    # compact failure rolls back cleanly
    conn.fail_executemany = True
    with pytest.raises(RuntimeError, match="injected pg executemany failure"):
        store.compact(keep_after_sequence=3)
    conn.fail_executemany = False
    assert store.event_count == 4

    # compact succeeds and preserves verifiable chain
    removed = store.compact(keep_after_sequence=3)
    assert removed > 0
    assert store.verify_chain_integrity() is True

    # reopening hmac-v1 without key fails closed
    monkeypatch.delenv("HBLLM_EVENT_CHAIN_KEY")
    with pytest.raises(ValueError, match="HBLLM_EVENT_CHAIN_KEY"):
        PostgresEventStore(connection=conn, tenant_id="tenant_pg")

    # tamper detection
    monkeypatch.setenv("HBLLM_EVENT_CHAIN_KEY", "test-pg-chain-secret")
    reopened = PostgresEventStore(connection=conn, tenant_id="tenant_pg")
    cur = conn.cursor()
    cur.execute("UPDATE hcir_events SET author = 'evil_actor'")
    conn.commit()
    cur.close()
    assert reopened.verify_chain_integrity() is False


def test_postgres_span_store_roundtrip_hbr0_isolation_and_overwrite_prune() -> None:
    """PostgresSpanStore preserves exact bytes, HBZ1/HBR0 literals, tenant isolation, and pruning."""
    conn = _SQLiteAsPgConn()
    store = PostgresSpanStore(connection=conn, compress_blobs=True, compression_threshold=512)

    ingest_text(
        store,
        "Hello Postgres SpanStore! Repeated line.\n" * 60,
        tenant_id="tenant_a",
        doc_id="doc_1",
        target_span_bytes=512,
        min_span_bytes=128,
        overlap_bytes=32,
    )
    ingest_text(
        store,
        b"HBZ1_literal_uncompressed_prefix_and_HBR0_prefix",
        tenant_id="tenant_a",
        doc_id="doc_magic",
        target_span_bytes=4096,
        min_span_bytes=64,
        overlap_bytes=0,
    )
    ingest_text(
        store,
        "Tenant B private document.",
        tenant_id="tenant_b",
        doc_id="doc_1",
        target_span_bytes=1024,
        min_span_bytes=64,
        overlap_bytes=0,
    )

    docs = store.list_all_documents()
    assert ("tenant_a", "doc_1") in docs
    assert ("tenant_b", "doc_1") in docs

    magic_spans = store.list_document_spans("tenant_a", "doc_magic")
    assert len(magic_spans) == 1
    assert store.read_span_bytes("tenant_a", magic_spans[0].span_id) == (
        b"HBZ1_literal_uncompressed_prefix_and_HBR0_prefix"
    )
    assert store.read_span_bytes("tenant_b", magic_spans[0].span_id) is None

    spans_a = store.list_document_spans("tenant_a", "doc_1")
    batch_map = store.read_spans_bytes_batch("tenant_a", [s.span_id for s in spans_a])
    assert len(batch_map) == len(spans_a)

    # Trailing-span pruning on shorter overwrite
    ingest_text(
        store,
        "Short replacement.",
        tenant_id="tenant_a",
        doc_id="doc_1",
        target_span_bytes=512,
        min_span_bytes=64,
        overlap_bytes=0,
    )
    assert len(store.list_document_spans("tenant_a", "doc_1")) == 1
    assert store.delete_document("tenant_b", "doc_1") == 1
    assert store.get_document_manifest("tenant_b", "doc_1") is None


def test_bootstrap_wires_postgres_event_and_span_stores() -> None:
    """build_cognitive_system wires PostgresEventStore & PostgresSpanStore when configured."""
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    conn = _SQLiteAsPgConn()
    system = build_cognitive_system(
        CognitiveSystemConfig(
            memory_dir=None,
            tenant_id="tenant-pg",
            enable_grounding=False,
            load_core_priors=False,
            postgres_connection=conn,
        )
    )
    try:
        assert isinstance(system.tiered_workspace.persistent.event_store, PostgresEventStore)
        assert isinstance(system.services.span_store, PostgresSpanStore)
        ingest_text(
            system.services.span_store,
            "Hello PostgreSQL span store.",
            tenant_id="tenant-pg",
            doc_id="doc-1",
        )
        spans = system.services.span_store.list_document_spans("tenant-pg", "doc-1")
        assert len(spans) == 1
        assert spans[0].doc_id == "doc-1"
    finally:
        system.close()


def test_cognitive_registry_uses_hbllm_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """CognitiveSystemRegistry picks up postgresql:// HBLLM_DATABASE_URL automatically."""
    import hbllm.hcir.stores.postgres_event_store as pg_event_mod
    import hbllm.hcir.stores.postgres_span_store as pg_span_mod
    from hbllm.serving.cognitive_registry import CognitiveSystemRegistry

    monkeypatch.setenv("HBLLM_DATABASE_URL", "postgresql://hbllm:secret@localhost:5432/hbllm")
    shared_conn = _SQLiteAsPgConn()
    monkeypatch.setattr(pg_event_mod, "_open_pg_connection", lambda dsn: shared_conn)
    monkeypatch.setattr(pg_span_mod, "_open_pg_connection", lambda dsn: shared_conn)

    registry = CognitiveSystemRegistry(base_memory_dir=":memory:", enable_grounding=False)
    try:
        system = registry.get_or_create("tenant-alpha")
        assert isinstance(system.tiered_workspace.persistent.event_store, PostgresEventStore)
        assert isinstance(system.services.span_store, PostgresSpanStore)
    finally:
        registry.close_all()

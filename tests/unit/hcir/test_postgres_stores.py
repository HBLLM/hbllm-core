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


class _CatalogAwarePgCursor:
    """Cursor wrapper that answers PostgreSQL catalog queries from SQLite metadata."""

    def __init__(self, inner: sqlite3.Cursor, conn_wrapper: _CatalogAwarePgConn) -> None:
        self._inner = inner
        self._wrapper = conn_wrapper
        self._override_rows: list[tuple[Any, ...]] | None = None
        self._override_idx = 0

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        self._wrapper.executed_sql.append(" ".join(sql.split()))
        self._wrapper.in_pg_transaction = True
        sql_lower = sql.lower()
        if "information_schema.tables" in sql_lower:
            rows = self._inner.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            self._override_rows = [(r[0],) for r in rows]
            self._override_idx = 0
            return self
        if "information_schema.columns" in sql_lower and params:
            table_name = str(params[-1])
            if not table_name.isidentifier():
                raise ValueError(f"unsafe table name: {table_name!r}")
            rows = self._inner.execute(f"PRAGMA table_info({table_name})").fetchall()
            self._override_rows = [(r[1],) for r in rows]
            self._override_idx = 0
            return self
        if "pg_indexes" in sql_lower and params:
            table_name = str(params[-1])
            rows = self._inner.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name = ?",
                (table_name,),
            ).fetchall()
            self._override_rows = [(r[0],) for r in rows]
            self._override_idx = 0
            return self
        self._override_rows = None
        return self._inner.execute(_translate_pg_sql(sql), params)

    def executemany(self, sql: str, seq_of_params: Iterable[tuple[Any, ...]]) -> Any:
        self._wrapper.executed_sql.append(" ".join(sql.split()))
        self._wrapper.in_pg_transaction = True
        self._override_rows = None
        return self._inner.executemany(_translate_pg_sql(sql), seq_of_params)

    def fetchone(self) -> Any:
        if self._override_rows is not None:
            if self._override_idx >= len(self._override_rows):
                return None
            row = self._override_rows[self._override_idx]
            self._override_idx += 1
            return row
        return self._inner.fetchone()

    def fetchall(self) -> list[Any]:
        if self._override_rows is not None:
            rest = self._override_rows[self._override_idx :]
            self._override_idx = len(self._override_rows)
            return rest
        return self._inner.fetchall()

    @property
    def rowcount(self) -> int:
        return self._inner.rowcount

    def close(self) -> None:
        self._inner.close()


class _CatalogAwarePgConn:
    """SQLite-backed fake psycopg connection tracking open read transactions and DDL."""

    def __init__(self, inner: sqlite3.Connection) -> None:
        self._inner = inner
        self.executed_sql: list[str] = []
        self.in_pg_transaction = False
        self.commit_count = 0
        self.rollback_count = 0
        self.closed = False

    def cursor(self) -> _CatalogAwarePgCursor:
        return _CatalogAwarePgCursor(self._inner.cursor(), self)

    def commit(self) -> None:
        self._inner.commit()
        self.in_pg_transaction = False
        self.commit_count += 1

    def rollback(self) -> None:
        self._inner.rollback()
        self.in_pg_transaction = False
        self.rollback_count += 1

    def close(self) -> None:
        self.closed = True


def test_postgres_stores_commit_reads_and_skip_redundant_ddl_on_reopen(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Owned reads commit (no IDLE IN TRANSACTION) and reopen avoids AccessExclusiveLock DDL."""
    import hbllm.hcir.stores.evidence_audit_store as audit_mod
    import hbllm.hcir.stores.postgres_event_store as event_mod
    import hbllm.hcir.stores.postgres_span_store as span_mod
    from hbllm.hcir.stores.claim_store import PostgresClaimStore
    from hbllm.hcir.stores.evidence_audit_store import PostgresEvidenceAuditStore

    db_file = tmp_path / "shared_pg_sim.sqlite"

    def _open_conn(_dsn: str) -> _CatalogAwarePgConn:
        inner = sqlite3.connect(str(db_file), check_same_thread=False)
        return _CatalogAwarePgConn(inner)

    conns: list[_CatalogAwarePgConn] = []

    def _tracked_open(dsn: str) -> _CatalogAwarePgConn:
        c = _open_conn(dsn)
        conns.append(c)
        return c

    monkeypatch.setattr(event_mod, "_open_pg_connection", _tracked_open)
    monkeypatch.setattr(span_mod, "_open_pg_connection", _tracked_open)
    monkeypatch.setattr(audit_mod, "_open_pg_connection", _tracked_open)

    dsn = "postgresql://hbllm:secret@localhost:5432/hbllm"

    # 1. EventStore: init + reads leave no open read transaction
    ev = PostgresEventStore(dsn=dsn, tenant_id="t-reopen")
    ev.append(
        GraphEvent(
            sequence=1,
            event_type=EventType.NODE_ADDED,
            timestamp=10.0,
            author="test",
            data={"node_id": "n1", "tenant_id": "t-reopen"},
        )
    )
    ev_conn = conns[-1]
    assert ev_conn.in_pg_transaction is False
    assert len(ev.get_events()) == 1
    assert ev_conn.in_pg_transaction is False
    assert ev.verify_chain_integrity() is True
    assert ev_conn.in_pg_transaction is False

    # 2. SpanStore: init + ingest + reads leave no open read transaction
    sp1 = PostgresSpanStore(dsn=dsn)
    sp1_conn = conns[-1]
    doc = ingest_text(sp1, "alpha beta gamma", tenant_id="t-reopen", doc_id="doc-reopen")
    assert sp1_conn.in_pg_transaction is False
    spans = sp1.list_document_spans(tenant_id="t-reopen", doc_id=doc.doc_id)
    assert len(spans) >= 1
    assert sp1_conn.in_pg_transaction is False
    assert sp1.get_document_manifest(tenant_id="t-reopen", doc_id=doc.doc_id) is not None
    assert sp1_conn.in_pg_transaction is False
    assert sp1.get_span(tenant_id="t-reopen", span_id=spans[0].span_id) is not None
    assert sp1_conn.in_pg_transaction is False
    assert sp1.read_span_bytes(tenant_id="t-reopen", span_id=spans[0].span_id)
    assert sp1_conn.in_pg_transaction is False
    assert sp1.read_spans_bytes_batch(tenant_id="t-reopen", span_ids=[spans[0].span_id])
    assert sp1_conn.in_pg_transaction is False
    assert len(sp1.list_documents(tenant_id="t-reopen")) == 1
    assert sp1_conn.in_pg_transaction is False

    # Reopening SpanStore with catalog populated must emit ZERO CREATE/ALTER/INDEX/UPDATE DDL
    sp2 = PostgresSpanStore(dsn=dsn)
    sp2_conn = conns[-1]
    assert sp2_conn.in_pg_transaction is False
    ddl_or_update = [
        sql
        for sql in sp2_conn.executed_sql
        if any(
            kw in sql.upper() for kw in ("CREATE TABLE", "ALTER TABLE", "CREATE INDEX", "UPDATE ")
        )
    ]
    assert ddl_or_update == []
    sp2.close()
    sp1.close()

    # 3. ClaimStore: init + reads commit, and reopen emits ZERO DDL
    cs1 = PostgresClaimStore(dsn=dsn)
    cs1_conn = conns[-1]
    assert cs1_conn.in_pg_transaction is False
    assert cs1.list_claims_for_docs(tenant_id="t-reopen", doc_ids=[doc.doc_id]) == []
    assert cs1_conn.in_pg_transaction is False
    assert cs1.get_indexed_doc_hashes(tenant_id="t-reopen", doc_ids=[doc.doc_id]) == {}
    assert cs1_conn.in_pg_transaction is False

    cs2 = PostgresClaimStore(dsn=dsn)
    cs2_conn = conns[-1]
    assert cs2_conn.in_pg_transaction is False
    assert [
        sql
        for sql in cs2_conn.executed_sql
        if any(kw in sql.upper() for kw in ("CREATE TABLE", "ALTER TABLE", "CREATE INDEX"))
    ] == []
    cs2.close()
    cs1.close()

    # 4. EvidenceAuditStore: init + reads commit, and reopen emits ZERO DDL
    es1 = PostgresEvidenceAuditStore(dsn=dsn)
    es1_conn = conns[-1]
    assert es1_conn.in_pg_transaction is False
    assert es1.list_collections(tenant_id="t-reopen") == []
    assert es1_conn.in_pg_transaction is False
    assert es1.get_execution(tenant_id="t-reopen", execution_id="missing") is None
    assert es1_conn.in_pg_transaction is False
    assert es1.get_conflict(tenant_id="t-reopen", conflict_id="missing") is None
    assert es1_conn.in_pg_transaction is False

    es2 = PostgresEvidenceAuditStore(dsn=dsn)
    es2_conn = conns[-1]
    assert es2_conn.in_pg_transaction is False
    assert [
        sql
        for sql in es2_conn.executed_sql
        if any(kw in sql.upper() for kw in ("CREATE TABLE", "ALTER TABLE", "CREATE INDEX"))
    ] == []
    es2.close()
    es1.close()
    ev.close()

"""Live PostgreSQL integration tests for PostgresEventStore, PostgresSpanStore, and LargeIOService."""

from __future__ import annotations

import os
import time
import uuid

import pytest

from hbllm.hcir.stores import (
    EventType,
    GraphEvent,
    PostgresEventStore,
    PostgresSpanStore,
    ingest_text,
)
from hbllm.serving.large_io_service import LargeIOService


def _pg_dsn() -> str:
    return os.getenv("HBLLM_DATABASE_URL", "").strip()


def _pg_driver_available() -> bool:
    for mod in ("psycopg", "psycopg2"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


_HAS_LIVE_PG = _pg_dsn().lower().startswith(("postgres://", "postgresql://")) and (
    _pg_driver_available()
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _HAS_LIVE_PG,
        reason="Requires live PostgreSQL via HBLLM_DATABASE_URL and psycopg/psycopg2 installed",
    ),
]


def test_live_postgres_event_store_roundtrip_and_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Create, append, query, compact, and verify hash-chain integrity on live PostgreSQL."""
    monkeypatch.setenv("HBLLM_EVENT_CHAIN_KEY", "live-ci-event-chain-key")
    dsn = _pg_dsn()
    store = PostgresEventStore(dsn=dsn, tenant_id=f"pg-ev-{uuid.uuid4().hex[:8]}")
    try:
        store.clear()
        base_ts = time.time()
        for seq in range(1, 5):
            store.append(
                GraphEvent(
                    sequence=seq,
                    event_type=EventType.NODE_ADDED,
                    timestamp=base_ts + seq,
                    author="pg_live_test",
                    data={"node_id": f"node_{seq}"},
                )
            )
        assert store.latest_sequence() == 4
        assert store.event_count == 4
        assert store.verify_chain_integrity() is True

        events = store.get_events(from_sequence=2, to_sequence=3)
        assert [e.sequence for e in events] == [2, 3]
        assert store.compact(keep_after_sequence=3) > 0
        assert store.verify_chain_integrity() is True
    finally:
        store.clear()
        store.close()


def test_live_postgres_span_store_tenant_isolation_and_large_io() -> None:
    """Verify live PostgresSpanStore tenant partitioning and LargeIOService auto-wiring."""
    dsn = _pg_dsn()
    suffix = uuid.uuid4().hex[:8]
    tenant_a = f"pg-tenant-a-{suffix}"
    tenant_b = f"pg-tenant-b-{suffix}"
    doc_id = f"doc-{suffix}"

    store = PostgresSpanStore(dsn=dsn)
    try:
        ingest_text(
            store,
            "PostgreSQL persistent span isolation verification text.\n" * 16,
            tenant_id=tenant_a,
            doc_id=doc_id,
            target_span_bytes=512,
            min_span_bytes=64,
            overlap_bytes=0,
        )
        assert len(store.list_document_spans(tenant_a, doc_id)) >= 1
        assert store.list_document_spans(tenant_b, doc_id) == []
        assert store.get_document_manifest(tenant_b, doc_id) is None

        # LargeIOService.from_env picks up HBLLM_DATABASE_URL postgresql:// DSN cleanly.
        svc = LargeIOService.from_env()
        try:
            assert isinstance(svc.span_store, PostgresSpanStore)
            assert svc.rehydrated_documents >= 1
        finally:
            svc.close()
    finally:
        store.delete_document(tenant_a, doc_id)
        store.delete_document(tenant_b, doc_id)
        store.close()

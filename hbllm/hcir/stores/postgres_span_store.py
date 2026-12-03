"""PostgreSQL-backed Out-of-Core Verbatim Span Store (multi-replica P0 substrate).

Implements :class:`~hbllm.hcir.stores.span_store.ISpanStore` over PostgreSQL
(``psycopg`` or ``psycopg2``, loaded lazily or via injected DB-API 2.0
connection). Preserves ``HBZ1`` / ``HBR0`` blob framing, 64 MiB decompression
caps, strict ``tenant_id`` partitioning, and trailing-span overwrite pruning.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from typing import Any

from hbllm.hcir.stores.postgres_event_store import _open_pg_connection
from hbllm.hcir.stores.span_store import (
    DocumentManifest,
    ISpanStore,
    VerbatimSpan,
    _compress_blob,
    _decompress_blob,
)

_PG_SPAN_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS hcir_documents (
        tenant_id        TEXT NOT NULL,
        doc_id           TEXT NOT NULL,
        span_count       INTEGER NOT NULL,
        total_bytes      INTEGER NOT NULL,
        total_chars      INTEGER NOT NULL,
        total_tokens_est INTEGER NOT NULL,
        content_hash     TEXT NOT NULL,
        source_uri       TEXT NOT NULL DEFAULT '',
        created_at       DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (tenant_id, doc_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS hcir_spans (
        tenant_id          TEXT NOT NULL,
        span_id            TEXT NOT NULL,
        doc_id             TEXT NOT NULL,
        ordinal            INTEGER NOT NULL,
        byte_start         INTEGER NOT NULL,
        byte_end           INTEGER NOT NULL,
        context_byte_start INTEGER NOT NULL,
        context_byte_end   INTEGER NOT NULL,
        char_len           INTEGER NOT NULL,
        token_estimate     INTEGER NOT NULL,
        content_hash       TEXT NOT NULL,
        section_path_json  TEXT NOT NULL,
        symbols_json       TEXT NOT NULL,
        content_ref        TEXT NOT NULL,
        canonical_bytes    BYTEA NOT NULL,
        context_bytes      BYTEA NOT NULL,
        created_at         DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (tenant_id, span_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_hcir_spans_doc_ord ON hcir_spans(tenant_id, doc_id, ordinal)",
)


class PostgresSpanStore(ISpanStore):
    """Persistent PostgreSQL span store isolated cleanly from ``hcir_events``."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        connection: Any | None = None,
        compress_blobs: bool = True,
        compression_threshold: int = 256,
    ) -> None:
        if connection is not None:
            self._conn = connection
            self._owns_connection = False
        elif dsn:
            self._conn = _open_pg_connection(dsn)
            self._owns_connection = True
        else:
            raise ValueError("PostgresSpanStore requires either 'dsn' or an existing 'connection'")

        self._lock = threading.RLock()
        self._compress_blobs = bool(compress_blobs)
        self._compression_threshold = max(64, int(compression_threshold))

        with self._lock:
            cur = self._conn.cursor()
            try:
                for stmt in _PG_SPAN_SCHEMA:
                    cur.execute(stmt)
                self._conn.commit()
            finally:
                cur.close()

    def close(self) -> None:
        with self._lock:
            if self._owns_connection and self._conn is not None:
                self._conn.close()

    def put_document_header(self, manifest: DocumentManifest) -> None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    INSERT INTO hcir_documents (
                        tenant_id, doc_id, span_count, total_bytes, total_chars,
                        total_tokens_est, content_hash, source_uri, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, doc_id) DO UPDATE SET
                        span_count = EXCLUDED.span_count,
                        total_bytes = EXCLUDED.total_bytes,
                        total_chars = EXCLUDED.total_chars,
                        total_tokens_est = EXCLUDED.total_tokens_est,
                        content_hash = EXCLUDED.content_hash,
                        source_uri = EXCLUDED.source_uri,
                        created_at = EXCLUDED.created_at
                    """,
                    (
                        manifest.tenant_id,
                        manifest.doc_id,
                        manifest.span_count,
                        manifest.total_bytes,
                        manifest.total_chars,
                        manifest.total_tokens_est,
                        manifest.content_hash,
                        manifest.source_uri,
                        float(manifest.created_at),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def put_spans_batch(self, items: Sequence[tuple[VerbatimSpan, bytes, bytes]]) -> None:
        if not items:
            return
        rows = [
            (
                sp.tenant_id,
                sp.span_id,
                sp.doc_id,
                sp.ordinal,
                sp.byte_start,
                sp.byte_end,
                sp.context_byte_start,
                sp.context_byte_end,
                sp.char_len,
                sp.token_estimate,
                sp.content_hash,
                json.dumps(list(sp.section_path)),
                json.dumps(list(sp.symbols)),
                sp.content_ref,
                canonical_b
                if not self._compress_blobs
                else _compress_blob(canonical_b, self._compression_threshold),
                context_b
                if not self._compress_blobs
                else _compress_blob(context_b, self._compression_threshold),
                float(sp.created_at),
            )
            for sp, canonical_b, context_b in items
        ]
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.executemany(
                    """
                    INSERT INTO hcir_spans (
                        tenant_id, span_id, doc_id, ordinal, byte_start, byte_end,
                        context_byte_start, context_byte_end, char_len, token_estimate,
                        content_hash, section_path_json, symbols_json, content_ref,
                        canonical_bytes, context_bytes, created_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, span_id) DO UPDATE SET
                        doc_id = EXCLUDED.doc_id,
                        ordinal = EXCLUDED.ordinal,
                        byte_start = EXCLUDED.byte_start,
                        byte_end = EXCLUDED.byte_end,
                        context_byte_start = EXCLUDED.context_byte_start,
                        context_byte_end = EXCLUDED.context_byte_end,
                        char_len = EXCLUDED.char_len,
                        token_estimate = EXCLUDED.token_estimate,
                        content_hash = EXCLUDED.content_hash,
                        section_path_json = EXCLUDED.section_path_json,
                        symbols_json = EXCLUDED.symbols_json,
                        content_ref = EXCLUDED.content_ref,
                        canonical_bytes = EXCLUDED.canonical_bytes,
                        context_bytes = EXCLUDED.context_bytes,
                        created_at = EXCLUDED.created_at
                    """,
                    rows,
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    @staticmethod
    def _row_to_span(row: tuple[Any, ...]) -> VerbatimSpan:
        return VerbatimSpan(
            tenant_id=str(row[0]),
            span_id=str(row[1]),
            doc_id=str(row[2]),
            ordinal=int(row[3]),
            byte_start=int(row[4]),
            byte_end=int(row[5]),
            context_byte_start=int(row[6]),
            context_byte_end=int(row[7]),
            char_len=int(row[8]),
            token_estimate=int(row[9]),
            content_hash=str(row[10]),
            section_path=tuple(json.loads(row[11])),
            symbols=tuple(json.loads(row[12])),
            content_ref=str(row[13]),
            created_at=float(row[14]),
        )

    def get_span(self, tenant_id: str, span_id: str) -> VerbatimSpan | None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    SELECT tenant_id, span_id, doc_id, ordinal, byte_start, byte_end,
                           context_byte_start, context_byte_end, char_len, token_estimate,
                           content_hash, section_path_json, symbols_json, content_ref, created_at
                    FROM hcir_spans
                    WHERE tenant_id = %s AND span_id = %s
                    """,
                    (tenant_id, span_id),
                )
                row = cur.fetchone()
            finally:
                cur.close()
        return self._row_to_span(row) if row is not None else None

    def read_span_bytes(
        self, tenant_id: str, span_id: str, *, include_overlap: bool = False
    ) -> bytes | None:
        col = "context_bytes" if include_overlap else "canonical_bytes"
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    f"SELECT {col} FROM hcir_spans WHERE tenant_id = %s AND span_id = %s",  # nosec B608
                    (tenant_id, span_id),
                )
                row = cur.fetchone()
            finally:
                cur.close()
        if row is None:
            return None
        raw = bytes(row[0])
        return _decompress_blob(raw) if self._compress_blobs else raw

    def read_spans_bytes_batch(
        self,
        tenant_id: str,
        span_ids: Sequence[str],
        *,
        include_overlap: bool = False,
    ) -> dict[str, bytes]:
        if not span_ids:
            return {}
        col = "context_bytes" if include_overlap else "canonical_bytes"
        out: dict[str, bytes] = {}
        chunk_sz = 450
        with self._lock:
            cur = self._conn.cursor()
            try:
                for pos in range(0, len(span_ids), chunk_sz):
                    batch_ids = list(dict.fromkeys(span_ids[pos : pos + chunk_sz]))
                    placeholders = ",".join("%s" for _ in batch_ids)
                    cur.execute(
                        f"SELECT span_id, {col} FROM hcir_spans "  # nosec B608
                        f"WHERE tenant_id = %s AND span_id IN ({placeholders})",
                        (tenant_id, *batch_ids),
                    )
                    for r in cur.fetchall():
                        raw = bytes(r[1])
                        out[str(r[0])] = _decompress_blob(raw) if self._compress_blobs else raw
            finally:
                cur.close()
        return out

    def list_document_spans(self, tenant_id: str, doc_id: str) -> list[VerbatimSpan]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    SELECT tenant_id, span_id, doc_id, ordinal, byte_start, byte_end,
                           context_byte_start, context_byte_end, char_len, token_estimate,
                           content_hash, section_path_json, symbols_json, content_ref, created_at
                    FROM hcir_spans
                    WHERE tenant_id = %s AND doc_id = %s
                    ORDER BY ordinal ASC
                    """,
                    (tenant_id, doc_id),
                )
                rows = cur.fetchall()
            finally:
                cur.close()
        return [self._row_to_span(r) for r in rows]

    def get_document_manifest(self, tenant_id: str, doc_id: str) -> DocumentManifest | None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    SELECT tenant_id, doc_id, span_count, total_bytes, total_chars,
                           total_tokens_est, content_hash, source_uri, created_at
                    FROM hcir_documents
                    WHERE tenant_id = %s AND doc_id = %s
                    """,
                    (tenant_id, doc_id),
                )
                row = cur.fetchone()
            finally:
                cur.close()
        if row is None:
            return None
        return DocumentManifest(
            tenant_id=str(row[0]),
            doc_id=str(row[1]),
            span_count=int(row[2]),
            total_bytes=int(row[3]),
            total_chars=int(row[4]),
            total_tokens_est=int(row[5]),
            content_hash=str(row[6]),
            source_uri=str(row[7]),
            created_at=float(row[8]),
        )

    def delete_document_spans_from(self, tenant_id: str, doc_id: str, from_ordinal: int) -> int:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "DELETE FROM hcir_spans WHERE tenant_id = %s AND doc_id = %s AND ordinal >= %s",
                    (tenant_id, doc_id, int(from_ordinal)),
                )
                deleted = int(cur.rowcount)
                self._conn.commit()
                return deleted
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "DELETE FROM hcir_spans WHERE tenant_id = %s AND doc_id = %s",
                    (tenant_id, doc_id),
                )
                deleted = int(cur.rowcount)
                cur.execute(
                    "DELETE FROM hcir_documents WHERE tenant_id = %s AND doc_id = %s",
                    (tenant_id, doc_id),
                )
                self._conn.commit()
                return deleted
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def list_all_documents(self) -> list[tuple[str, str]]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "SELECT tenant_id, doc_id FROM hcir_documents ORDER BY tenant_id, doc_id"
                )
                rows = cur.fetchall()
            finally:
                cur.close()
        return [(str(r[0]), str(r[1])) for r in rows]


__all__ = ["PostgresSpanStore"]

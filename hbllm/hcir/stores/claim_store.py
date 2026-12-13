"""Persistent Normalized Claim Index (``hcir_claims``) with In-Memory, SQLite & PostgreSQL Parity.

Stores extracted, unit-normalized quantitative claims indexed by ``(tenant_id, doc_id)`` and
``(tenant_id, canonical_unit)`` so global conflict audits avoid reparsing unmodified documents.

Authoritative Registry Rule:
- Mutable governance fields (``project_id``, ``collection_id``, ``approval_status``,
  ``effective_from``, ``effective_until``, ``supersedes_doc_id``, ``amends_doc_id``)
  live exclusively on ``hcir_documents`` (``DocumentManifest``) and are never duplicated here.
- ``doc_content_hash`` lets incremental indexers detect stale/revised documents in O(1).
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import weakref
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hbllm.persistence.sqlite_profiles import open_connection


@dataclass(frozen=True)
class IndexedClaimRecord:
    """Persistent normalized quantitative claim record tied to a document content hash."""

    tenant_id: str
    claim_id: str
    doc_id: str
    span_id: str
    section_path: tuple[str, ...]
    clause_ref: str | None
    subject_tokens: frozenset[str]
    scope_qualifiers: frozenset[str]
    operator: str
    value_low: float
    value_high: float
    unit: str
    canonical_low: float
    canonical_high: float
    canonical_unit: str
    polarity: int
    raw_text: str
    sentence_index: int
    doc_content_hash: str


class IClaimStore(ABC):
    """Abstract persistent claim store partitioned strictly by ``tenant_id``."""

    @abstractmethod
    def replace_document_claims(
        self,
        tenant_id: str,
        doc_id: str,
        doc_content_hash: str,
        claims: Sequence[IndexedClaimRecord],
    ) -> int:
        """Atomically replace all indexed claims for *(tenant_id, doc_id)*."""
        ...

    @abstractmethod
    def delete_document_claims(self, tenant_id: str, doc_id: str) -> int:
        """Invalidate/delete all indexed claims for *(tenant_id, doc_id)*."""
        ...

    @abstractmethod
    def list_claims_for_docs(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
        *,
        canonical_unit: str | None = None,
    ) -> list[IndexedClaimRecord]:
        """Fetch indexed claims for an authorized set of ``doc_id``s."""
        ...

    @abstractmethod
    def get_indexed_doc_hashes(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
    ) -> dict[str, str]:
        """Return ``{doc_id: doc_content_hash}`` for documents tracked in the claim index."""
        ...

    def close(self) -> None:
        """Release any underlying store connections (no-op for in-memory stores)."""
        return None


class InMemoryClaimStore(IClaimStore):
    """In-memory multi-tenant ``IClaimStore`` implementation for tests and ephemeral runs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._claims_by_doc: dict[tuple[str, str], list[IndexedClaimRecord]] = {}
        self._doc_hashes: dict[tuple[str, str], str] = {}

    def replace_document_claims(
        self,
        tenant_id: str,
        doc_id: str,
        doc_content_hash: str,
        claims: Sequence[IndexedClaimRecord],
    ) -> int:
        with self._lock:
            normalized = [
                IndexedClaimRecord(
                    tenant_id=tenant_id,
                    claim_id=c.claim_id,
                    doc_id=doc_id,
                    span_id=c.span_id,
                    section_path=tuple(c.section_path),
                    clause_ref=c.clause_ref,
                    subject_tokens=frozenset(c.subject_tokens),
                    scope_qualifiers=frozenset(c.scope_qualifiers),
                    operator=c.operator,
                    value_low=float(c.value_low),
                    value_high=float(c.value_high),
                    unit=c.unit,
                    canonical_low=float(c.canonical_low),
                    canonical_high=float(c.canonical_high),
                    canonical_unit=c.canonical_unit,
                    polarity=int(c.polarity),
                    raw_text=c.raw_text,
                    sentence_index=int(c.sentence_index),
                    doc_content_hash=doc_content_hash,
                )
                for c in claims
            ]
            self._claims_by_doc[(tenant_id, doc_id)] = normalized
            self._doc_hashes[(tenant_id, doc_id)] = doc_content_hash
            return len(normalized)

    def delete_document_claims(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            removed = len(self._claims_by_doc.pop((tenant_id, doc_id), ()))
            self._doc_hashes.pop((tenant_id, doc_id), None)
            return removed

    def list_claims_for_docs(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
        *,
        canonical_unit: str | None = None,
    ) -> list[IndexedClaimRecord]:
        if not doc_ids:
            return []
        with self._lock:
            out: list[IndexedClaimRecord] = []
            for did in dict.fromkeys(doc_ids):
                for rec in self._claims_by_doc.get((tenant_id, did), ()):
                    if canonical_unit is None or rec.canonical_unit == canonical_unit:
                        out.append(rec)
            return out

    def get_indexed_doc_hashes(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
    ) -> dict[str, str]:
        if not doc_ids:
            return {}
        with self._lock:
            out: dict[str, str] = {}
            for did in doc_ids:
                h = self._doc_hashes.get((tenant_id, did))
                if h is not None:
                    out[did] = h
            return out


_SQLITE_CLAIM_SCHEMA = """
CREATE TABLE IF NOT EXISTS hcir_claims (
    tenant_id           TEXT NOT NULL,
    claim_id            TEXT NOT NULL,
    doc_id              TEXT NOT NULL,
    span_id             TEXT NOT NULL,
    section_path_json   TEXT NOT NULL DEFAULT '[]',
    clause_ref          TEXT,
    subject_tokens_json TEXT NOT NULL DEFAULT '[]',
    scope_json          TEXT NOT NULL DEFAULT '[]',
    operator            TEXT NOT NULL,
    value_low           REAL NOT NULL,
    value_high          REAL NOT NULL,
    unit                TEXT NOT NULL,
    canonical_low       REAL NOT NULL,
    canonical_high      REAL NOT NULL,
    canonical_unit      TEXT NOT NULL,
    polarity            INTEGER NOT NULL DEFAULT 1,
    raw_text            TEXT NOT NULL,
    sentence_index      INTEGER NOT NULL DEFAULT 0,
    doc_content_hash    TEXT NOT NULL,
    PRIMARY KEY (tenant_id, claim_id)
);

CREATE TABLE IF NOT EXISTS hcir_claim_doc_state (
    tenant_id        TEXT NOT NULL,
    doc_id           TEXT NOT NULL,
    doc_content_hash TEXT NOT NULL,
    claim_count      INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant_id, doc_id)
);

CREATE INDEX IF NOT EXISTS idx_hcir_claims_doc
    ON hcir_claims(tenant_id, doc_id);
CREATE INDEX IF NOT EXISTS idx_hcir_claims_unit
    ON hcir_claims(tenant_id, canonical_unit);
"""

_CLAIM_SELECT_COLS = (
    "tenant_id, claim_id, doc_id, span_id, section_path_json, clause_ref, "
    "subject_tokens_json, scope_json, operator, value_low, value_high, unit, "
    "canonical_low, canonical_high, canonical_unit, polarity, raw_text, "
    "sentence_index, doc_content_hash"
)


def _row_to_claim(row: tuple[Any, ...]) -> IndexedClaimRecord:
    return IndexedClaimRecord(
        tenant_id=str(row[0]),
        claim_id=str(row[1]),
        doc_id=str(row[2]),
        span_id=str(row[3]),
        section_path=tuple(str(x) for x in json.loads(row[4])),
        clause_ref=str(row[5]) if row[5] is not None else None,
        subject_tokens=frozenset(str(x) for x in json.loads(row[6])),
        scope_qualifiers=frozenset(str(x) for x in json.loads(row[7])),
        operator=str(row[8]),
        value_low=float(row[9]),
        value_high=float(row[10]),
        unit=str(row[11]),
        canonical_low=float(row[12]),
        canonical_high=float(row[13]),
        canonical_unit=str(row[14]),
        polarity=int(row[15]),
        raw_text=str(row[16]),
        sentence_index=int(row[17]),
        doc_content_hash=str(row[18]),
    )


def _claim_to_row(
    tenant_id: str, doc_id: str, doc_content_hash: str, rec: IndexedClaimRecord
) -> tuple[Any, ...]:
    return (
        tenant_id,
        rec.claim_id,
        doc_id,
        rec.span_id,
        json.dumps(list(rec.section_path)),
        rec.clause_ref,
        json.dumps(sorted(rec.subject_tokens)),
        json.dumps(sorted(rec.scope_qualifiers)),
        rec.operator,
        float(rec.value_low),
        float(rec.value_high),
        rec.unit,
        float(rec.canonical_low),
        float(rec.canonical_high),
        rec.canonical_unit,
        int(rec.polarity),
        rec.raw_text,
        int(rec.sentence_index),
        doc_content_hash,
    )


class SQLiteClaimStore(IClaimStore):
    """Persistent SQLite normalized claim index."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        profile: str = "semantic_memory",
    ) -> None:
        self._db_path = ":memory:" if str(db_path) == ":memory:" else os.fspath(db_path)
        self._lock = threading.RLock()
        self._profile = profile
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = open_connection(
            self._db_path,
            profile=self._profile,
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn_ref: sqlite3.Connection | None = conn
        self._finalizer = weakref.finalize(self, conn.close)
        with self._conn() as c:
            c.executescript(_SQLITE_CLAIM_SCHEMA)
            c.commit()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._conn_ref is not None:
                yield self._conn_ref
                return
            conn = open_connection(self._db_path, profile=self._profile, timeout=30.0)
            try:
                yield conn
            finally:
                conn.close()

    def close(self) -> None:
        with self._lock:
            if self._conn_ref is not None:
                self._conn_ref = None
                self._finalizer()

    def replace_document_claims(
        self,
        tenant_id: str,
        doc_id: str,
        doc_content_hash: str,
        claims: Sequence[IndexedClaimRecord],
    ) -> int:
        rows = [_claim_to_row(tenant_id, doc_id, doc_content_hash, c) for c in claims]
        with self._conn() as conn:
            conn.execute(
                "DELETE FROM hcir_claims WHERE tenant_id = ? AND doc_id = ?",
                (tenant_id, doc_id),
            )
            if rows:
                conn.executemany(
                    """
                    INSERT INTO hcir_claims (
                        tenant_id, claim_id, doc_id, span_id, section_path_json, clause_ref,
                        subject_tokens_json, scope_json, operator, value_low, value_high, unit,
                        canonical_low, canonical_high, canonical_unit, polarity, raw_text,
                        sentence_index, doc_content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.execute(
                """
                INSERT INTO hcir_claim_doc_state (tenant_id, doc_id, doc_content_hash, claim_count)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(tenant_id, doc_id) DO UPDATE SET
                    doc_content_hash = excluded.doc_content_hash,
                    claim_count = excluded.claim_count
                """,
                (tenant_id, doc_id, doc_content_hash, len(rows)),
            )
            conn.commit()
        return len(rows)

    def delete_document_claims(self, tenant_id: str, doc_id: str) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM hcir_claims WHERE tenant_id = ? AND doc_id = ?",
                (tenant_id, doc_id),
            )
            conn.execute(
                "DELETE FROM hcir_claim_doc_state WHERE tenant_id = ? AND doc_id = ?",
                (tenant_id, doc_id),
            )
            conn.commit()
            return int(cur.rowcount)

    def list_claims_for_docs(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
        *,
        canonical_unit: str | None = None,
    ) -> list[IndexedClaimRecord]:
        if not doc_ids:
            return []
        uniq = list(dict.fromkeys(doc_ids))
        out: list[IndexedClaimRecord] = []
        chunk_sz = 450
        with self._conn() as conn:
            for pos in range(0, len(uniq), chunk_sz):
                batch = uniq[pos : pos + chunk_sz]
                ph = ",".join("?" for _ in batch)
                if canonical_unit is None:
                    rows = conn.execute(
                        f"SELECT {_CLAIM_SELECT_COLS} FROM hcir_claims "  # nosec B608
                        f"WHERE tenant_id = ? AND doc_id IN ({ph}) ORDER BY doc_id, sentence_index",
                        (tenant_id, *batch),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT {_CLAIM_SELECT_COLS} FROM hcir_claims "  # nosec B608
                        f"WHERE tenant_id = ? AND canonical_unit = ? AND doc_id IN ({ph}) "
                        "ORDER BY doc_id, sentence_index",
                        (tenant_id, canonical_unit, *batch),
                    ).fetchall()
                out.extend(_row_to_claim(r) for r in rows)
        return out

    def get_indexed_doc_hashes(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
    ) -> dict[str, str]:
        if not doc_ids:
            return {}
        uniq = list(dict.fromkeys(doc_ids))
        out: dict[str, str] = {}
        chunk_sz = 450
        with self._conn() as conn:
            for pos in range(0, len(uniq), chunk_sz):
                batch = uniq[pos : pos + chunk_sz]
                ph = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT doc_id, doc_content_hash FROM hcir_claim_doc_state "  # nosec B608
                    f"WHERE tenant_id = ? AND doc_id IN ({ph})",
                    (tenant_id, *batch),
                ).fetchall()
                for did, dhash in rows:
                    out[str(did)] = str(dhash)
        return out


_PG_CLAIM_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS hcir_claims (
        tenant_id           TEXT NOT NULL,
        claim_id            TEXT NOT NULL,
        doc_id              TEXT NOT NULL,
        span_id             TEXT NOT NULL,
        section_path_json   TEXT NOT NULL DEFAULT '[]',
        clause_ref          TEXT,
        subject_tokens_json TEXT NOT NULL DEFAULT '[]',
        scope_json          TEXT NOT NULL DEFAULT '[]',
        operator            TEXT NOT NULL,
        value_low           DOUBLE PRECISION NOT NULL,
        value_high          DOUBLE PRECISION NOT NULL,
        unit                TEXT NOT NULL,
        canonical_low       DOUBLE PRECISION NOT NULL,
        canonical_high      DOUBLE PRECISION NOT NULL,
        canonical_unit      TEXT NOT NULL,
        polarity            INTEGER NOT NULL DEFAULT 1,
        raw_text            TEXT NOT NULL,
        sentence_index      INTEGER NOT NULL DEFAULT 0,
        doc_content_hash    TEXT NOT NULL,
        PRIMARY KEY (tenant_id, claim_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS hcir_claim_doc_state (
        tenant_id        TEXT NOT NULL,
        doc_id           TEXT NOT NULL,
        doc_content_hash TEXT NOT NULL,
        claim_count      INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (tenant_id, doc_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_hcir_claims_doc ON hcir_claims(tenant_id, doc_id)",
    "CREATE INDEX IF NOT EXISTS idx_hcir_claims_unit ON hcir_claims(tenant_id, canonical_unit)",
)


class PostgresClaimStore(IClaimStore):
    """PostgreSQL-backed normalized claim index using DB-API 2.0 connections."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        connection: Any | None = None,
    ) -> None:
        if connection is not None:
            self._conn = connection
            self._owns_connection = False
        elif dsn:
            from hbllm.hcir.stores.postgres_event_store import _open_pg_connection

            self._conn = _open_pg_connection(dsn)
            self._owns_connection = True
        else:
            raise ValueError("PostgresClaimStore requires either 'dsn' or an existing 'connection'")

        self._lock = threading.RLock()
        from hbllm.hcir.stores.postgres_event_store import _pg_existing_indexes, _pg_existing_tables

        with self._lock:
            existing_tables = _pg_existing_tables(self._conn)
            existing_idx = _pg_existing_indexes(self._conn, "hcir_claims")
            needs_schema = (
                existing_tables is None
                or "hcir_claims" not in existing_tables
                or "hcir_claim_doc_state" not in existing_tables
                or existing_idx is None
                or "idx_hcir_claims_doc" not in existing_idx
                or "idx_hcir_claims_unit" not in existing_idx
            )
            if needs_schema:
                cur = self._conn.cursor()
                try:
                    for stmt in _PG_CLAIM_SCHEMA:
                        cur.execute(stmt)
                    self._conn.commit()
                finally:
                    cur.close()

    def close(self) -> None:
        with self._lock:
            if self._owns_connection and self._conn is not None:
                self._conn.close()

    def replace_document_claims(
        self,
        tenant_id: str,
        doc_id: str,
        doc_content_hash: str,
        claims: Sequence[IndexedClaimRecord],
    ) -> int:
        rows = [_claim_to_row(tenant_id, doc_id, doc_content_hash, c) for c in claims]
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "DELETE FROM hcir_claims WHERE tenant_id = %s AND doc_id = %s",
                    (tenant_id, doc_id),
                )
                if rows:
                    cur.executemany(
                        """
                        INSERT INTO hcir_claims (
                            tenant_id, claim_id, doc_id, span_id, section_path_json, clause_ref,
                            subject_tokens_json, scope_json, operator, value_low, value_high, unit,
                            canonical_low, canonical_high, canonical_unit, polarity, raw_text,
                            sentence_index, doc_content_hash
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        rows,
                    )
                cur.execute(
                    """
                    INSERT INTO hcir_claim_doc_state (tenant_id, doc_id, doc_content_hash, claim_count)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (tenant_id, doc_id) DO UPDATE SET
                        doc_content_hash = EXCLUDED.doc_content_hash,
                        claim_count = EXCLUDED.claim_count
                    """,
                    (tenant_id, doc_id, doc_content_hash, len(rows)),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()
        return len(rows)

    def delete_document_claims(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "DELETE FROM hcir_claims WHERE tenant_id = %s AND doc_id = %s",
                    (tenant_id, doc_id),
                )
                deleted = int(cur.rowcount)
                cur.execute(
                    "DELETE FROM hcir_claim_doc_state WHERE tenant_id = %s AND doc_id = %s",
                    (tenant_id, doc_id),
                )
                self._conn.commit()
                return deleted
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def list_claims_for_docs(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
        *,
        canonical_unit: str | None = None,
    ) -> list[IndexedClaimRecord]:
        if not doc_ids:
            return []
        uniq = list(dict.fromkeys(doc_ids))
        out: list[IndexedClaimRecord] = []
        chunk_sz = 450
        with self._lock:
            cur = self._conn.cursor()
            try:
                for pos in range(0, len(uniq), chunk_sz):
                    batch = uniq[pos : pos + chunk_sz]
                    ph = ",".join("%s" for _ in batch)
                    if canonical_unit is None:
                        cur.execute(
                            f"SELECT {_CLAIM_SELECT_COLS} FROM hcir_claims "  # nosec B608
                            f"WHERE tenant_id = %s AND doc_id IN ({ph}) ORDER BY doc_id, sentence_index",
                            (tenant_id, *batch),
                        )
                    else:
                        cur.execute(
                            f"SELECT {_CLAIM_SELECT_COLS} FROM hcir_claims "  # nosec B608
                            f"WHERE tenant_id = %s AND canonical_unit = %s AND doc_id IN ({ph}) "
                            "ORDER BY doc_id, sentence_index",
                            (tenant_id, canonical_unit, *batch),
                        )
                    out.extend(_row_to_claim(r) for r in cur.fetchall())
            finally:
                cur.close()
                from hbllm.hcir.stores.postgres_event_store import _pg_finish_read

                _pg_finish_read(self._conn, self._owns_connection)
        return out

    def get_indexed_doc_hashes(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
    ) -> dict[str, str]:
        if not doc_ids:
            return {}
        uniq = list(dict.fromkeys(doc_ids))
        out: dict[str, str] = {}
        chunk_sz = 450
        with self._lock:
            cur = self._conn.cursor()
            try:
                for pos in range(0, len(uniq), chunk_sz):
                    batch = uniq[pos : pos + chunk_sz]
                    ph = ",".join("%s" for _ in batch)
                    cur.execute(
                        f"SELECT doc_id, doc_content_hash FROM hcir_claim_doc_state "  # nosec B608
                        f"WHERE tenant_id = %s AND doc_id IN ({ph})",
                        (tenant_id, *batch),
                    )
                    for did, dhash in cur.fetchall():
                        out[str(did)] = str(dhash)
            finally:
                cur.close()
                from hbllm.hcir.stores.postgres_event_store import _pg_finish_read

                _pg_finish_read(self._conn, self._owns_connection)
        return out


__all__ = [
    "IClaimStore",
    "InMemoryClaimStore",
    "IndexedClaimRecord",
    "PostgresClaimStore",
    "SQLiteClaimStore",
]

"""PostgreSQL-backed Event Store for HCIR Cognitive OS multi-replica deployments.

Implements :class:`~hbllm.hcir.stores.IEventStore` over a PostgreSQL DB-API 2.0
connection (``psycopg`` v3 or ``psycopg2``, loaded lazily so PostgreSQL drivers
remain optional for local SQLite/in-memory installs). Preserves the exact
``sha256-v0`` / ``hmac-v1`` full-envelope hash chain and atomic compaction
semantics of :class:`~hbllm.hcir.stores.sqlite_event_store.SQLiteEventStore`.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from hbllm.hcir.stores import (
    EventType,
    GraphEvent,
    IEventStore,
    _resolve_compaction_split,
)
from hbllm.hcir.stores.sqlite_event_store import (
    _compute_event_hash,
    _compute_event_hash_legacy,
    _compute_event_hmac,
)

logger = logging.getLogger(__name__)

_PG_CREATE_TABLES: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS hcir_events (
        id              BIGSERIAL PRIMARY KEY,
        sequence        BIGINT UNIQUE NOT NULL,
        event_type      TEXT    NOT NULL,
        author          TEXT    NOT NULL DEFAULT '',
        tenant_id       TEXT    NOT NULL DEFAULT 'default',
        transaction_id  TEXT    DEFAULT '',
        timestamp       DOUBLE PRECISION NOT NULL,
        data_json       TEXT    NOT NULL DEFAULT '{}',
        content_hash    TEXT    NOT NULL,
        previous_hash   TEXT    NOT NULL DEFAULT ''
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_hcir_events_type ON hcir_events(event_type)",
    "CREATE INDEX IF NOT EXISTS idx_hcir_events_tenant ON hcir_events(tenant_id)",
    "CREATE INDEX IF NOT EXISTS idx_hcir_events_timestamp ON hcir_events(timestamp)",
    """
    CREATE TABLE IF NOT EXISTS hcir_meta (
        key             TEXT    PRIMARY KEY,
        value           TEXT    NOT NULL
    )
    """,
)


def _pg_finish_read(conn: Any, owns_conn: bool, batch_depth: int = 0) -> None:
    """Commit read-only transactions on owned PG connections so locks do not linger."""
    if owns_conn and batch_depth == 0:
        conn.commit()


def _pg_existing_tables(conn: Any) -> set[str] | None:
    """Return lowercase table names in current schema, or None if catalog is unavailable."""
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = current_schema()"
        )
        rows = cur.fetchall()
        conn.commit()
        return {str(r[0]).lower() for r in rows}
    except Exception:
        conn.rollback()
        return None
    finally:
        cur.close()


def _pg_existing_columns(conn: Any, table_name: str) -> set[str] | None:
    """Return lowercase column names for *table_name*, or None if catalog is unavailable."""
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = current_schema() AND table_name = %s",
            (table_name,),
        )
        rows = cur.fetchall()
        conn.commit()
        return {str(r[0]).lower() for r in rows}
    except Exception:
        conn.rollback()
        return None
    finally:
        cur.close()


def _pg_existing_indexes(conn: Any, table_name: str) -> set[str] | None:
    """Return lowercase index names for *table_name*, or None if catalog is unavailable."""
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT indexname FROM pg_indexes "
            "WHERE schemaname = current_schema() AND tablename = %s",
            (table_name,),
        )
        rows = cur.fetchall()
        conn.commit()
        return {str(r[0]).lower() for r in rows}
    except Exception:
        conn.rollback()
        return None
    finally:
        cur.close()


def _open_pg_connection(dsn: str) -> Any:
    """Open a DB-API 2.0 PostgreSQL connection via ``psycopg`` or ``psycopg2``."""
    for mod_name in ("psycopg", "psycopg2"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        return mod.connect(dsn)
    raise RuntimeError(
        "No PostgreSQL driver available; install 'psycopg' or 'psycopg2' to connect via DSN"
    )


class PostgresEventStore(IEventStore):
    """Persistent PostgreSQL event store with full-envelope hash-chained integrity."""

    def __init__(
        self,
        dsn: str | None = None,
        *,
        connection: Any | None = None,
        max_events: int | None = None,
        tenant_id: str | None = None,
        verify_on_open: bool = True,
    ) -> None:
        if connection is not None:
            self._conn = connection
            self._owns_connection = False
        elif dsn:
            self._conn = _open_pg_connection(dsn)
            self._owns_connection = True
        else:
            raise ValueError("PostgresEventStore requires either 'dsn' or an existing 'connection'")

        self._dsn = dsn
        self._lock = threading.RLock()
        self._max_events: int | None = max_events
        self._tenant_id: str | None = tenant_id
        self._last_hash: str = ""
        self._sequence: int = 0
        self._event_count: int = 0
        self._batch_depth: int = 0
        self._batch_saved_state: tuple[str, int, int] | None = None
        self._chain_scheme: str = "sha256-v0"
        self._chain_key: bytes = b""

        self._initialize()
        if verify_on_open and not self.verify_chain_integrity():
            if self._owns_connection:
                self.close()
            raise RuntimeError("PostgreSQL event-chain integrity check failed; refusing to open")

    def _initialize(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                for stmt in _PG_CREATE_TABLES:
                    cur.execute(stmt)
                self._conn.commit()

                cur.execute(
                    "SELECT sequence, content_hash FROM hcir_events ORDER BY id DESC LIMIT 1"
                )
                row = cur.fetchone()
                if row is not None:
                    self._sequence = int(row[0])
                    self._last_hash = str(row[1])

                cur.execute("SELECT COUNT(*) FROM hcir_events")
                cnt_row = cur.fetchone()
                self._event_count = int(cnt_row[0]) if cnt_row is not None else 0

                cur.execute("SELECT value FROM hcir_meta WHERE key = 'chain_scheme'")
                meta = cur.fetchone()
                if meta is not None:
                    self._chain_scheme = str(meta[0])
                    _pg_finish_read(self._conn, self._owns_connection, self._batch_depth)
                else:
                    key = os.environ.get("HBLLM_EVENT_CHAIN_KEY", "")
                    self._chain_scheme = (
                        "hmac-v1" if (self._event_count == 0 and key) else "sha256-v0"
                    )
                    cur.execute(
                        """
                        INSERT INTO hcir_meta (key, value) VALUES (%s, %s)
                        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
                        """,
                        ("chain_scheme", self._chain_scheme),
                    )
                    self._conn.commit()
            finally:
                cur.close()

            env_key = os.environ.get("HBLLM_EVENT_CHAIN_KEY", "")
            if self._chain_scheme == "hmac-v1" and not env_key:
                raise ValueError("HBLLM_EVENT_CHAIN_KEY is required to open an hmac-v1 event store")
            self._chain_key = env_key.encode() if self._chain_scheme == "hmac-v1" else b""

    def _hash_event(
        self,
        sequence: int,
        event_type: str,
        data_json: str,
        previous_hash: str,
        *,
        author: str = "",
        tenant_id: str = "default",
        timestamp: float = 0.0,
    ) -> str:
        if self._chain_scheme == "hmac-v1":
            return _compute_event_hmac(
                self._chain_key,
                sequence,
                event_type,
                data_json,
                previous_hash,
                author=author,
                tenant_id=tenant_id,
                timestamp=timestamp,
            )
        return _compute_event_hash(
            sequence,
            event_type,
            data_json,
            previous_hash,
            author=author,
            tenant_id=tenant_id,
            timestamp=timestamp,
        )

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Coalesce all appends/updates inside a block into one PostgreSQL transaction."""
        with self._lock:
            if self._batch_depth == 0:
                self._batch_saved_state = (self._last_hash, self._sequence, self._event_count)
            self._batch_depth += 1
            try:
                yield
                if self._batch_depth == 1:
                    self._conn.commit()
                    self._batch_saved_state = None
            except BaseException:
                if self._batch_depth == 1:
                    self._conn.rollback()
                    if self._batch_saved_state is not None:
                        self._last_hash, self._sequence, self._event_count = self._batch_saved_state
                    self._batch_saved_state = None
                raise
            finally:
                self._batch_depth -= 1

    def _sync_tail_locked(self, cur: Any, incoming_sequence: int) -> str:
        """Read and lock the database tail row before hashing a new event."""
        is_pg = "psycopg" in type(self._conn).__module__
        if is_pg:
            cur.execute("SELECT pg_advisory_xact_lock(74291042)")
            cur.execute(
                "SELECT sequence, content_hash FROM hcir_events ORDER BY id DESC LIMIT 1 FOR UPDATE"
            )
        else:
            cur.execute("SELECT sequence, content_hash FROM hcir_events ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        if row is not None:
            db_seq = int(row[0])
            db_hash = str(row[1])
            if db_seq != self._sequence or db_hash != self._last_hash:
                if incoming_sequence <= db_seq:
                    raise ValueError(
                        f"Concurrent event store write conflict: sequence {incoming_sequence} "
                        f"<= database head {db_seq}"
                    )
                self._sequence = db_seq
                self._last_hash = db_hash
            return db_hash
        return self._last_hash

    def append(self, event: GraphEvent) -> None:
        """Append an event with full-envelope hash chaining."""
        data_json = json.dumps(event.data, default=str)
        tenant_id = str(event.data.get("tenant_id") or self._tenant_id or "default")
        with self._lock:
            cur = self._conn.cursor()
            try:
                prev_hash = self._sync_tail_locked(cur, event.sequence)
                content_hash = self._hash_event(
                    event.sequence,
                    str(event.event_type),
                    data_json,
                    prev_hash,
                    author=event.author,
                    tenant_id=tenant_id,
                    timestamp=event.timestamp,
                )
                cur.execute(
                    """
                    INSERT INTO hcir_events
                        (sequence, event_type, author, tenant_id, timestamp,
                         data_json, content_hash, previous_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        event.sequence,
                        str(event.event_type),
                        event.author,
                        tenant_id,
                        float(event.timestamp),
                        data_json,
                        content_hash,
                        prev_hash,
                    ),
                )
                if self._batch_depth == 0:
                    self._conn.commit()
            except Exception:
                if self._batch_depth == 0:
                    self._conn.rollback()
                raise
            finally:
                cur.close()
            self._event_count += 1
            self._last_hash = content_hash
            self._sequence = max(self._sequence, event.sequence)

    def maybe_compact(self) -> bool:
        """Compact the event log when idle and over ``max_events``."""
        if self._batch_depth != 0:
            return False
        if self._max_events is None or self.event_count <= self._max_events:
            return False
        self.compact(max_events=self._max_events)
        return True

    def compact(
        self,
        *,
        keep_after_sequence: int | None = None,
        max_events: int | None = None,
        retain_tail: int | None = None,
    ) -> int:
        """Compact prefix events into one SNAPSHOT_CREATED checkpoint row atomically."""
        with self._lock:
            cur = self._conn.cursor()
            try:
                # Acquire transaction-scoped advisory lock on PostgreSQL to serialize compactors
                if type(self._conn).__module__.startswith("psycopg"):
                    cur.execute("SELECT pg_advisory_xact_lock(%s)", (0x48424C4C4D_4350,))
                if self._tenant_id:
                    cur.execute(
                        "SELECT sequence, event_type, author, tenant_id, timestamp, "
                        "data_json, content_hash, previous_hash "
                        "FROM hcir_events WHERE tenant_id = %s ORDER BY sequence ASC, id ASC",
                        (self._tenant_id,),
                    )
                else:
                    cur.execute(
                        "SELECT sequence, event_type, author, tenant_id, timestamp, "
                        "data_json, content_hash, previous_hash "
                        "FROM hcir_events ORDER BY sequence ASC, id ASC"
                    )
                rows = cur.fetchall()
            finally:
                cur.close()

            events = [
                GraphEvent(
                    sequence=int(r[0]),
                    event_type=str(r[1]),  # type: ignore[arg-type]
                    author=str(r[2]),
                    timestamp=float(r[4]),
                    data=json.loads(r[5]),
                )
                for r in rows
            ]
            prefix, _suffix = _resolve_compaction_split(
                events,
                keep_after_sequence=keep_after_sequence,
                max_events=max_events,
                retain_tail=retain_tail,
            )
            if not prefix:
                return 0

            from hbllm.hcir.snapshot import fold_events_to_snapshot_payload

            cut = len(prefix)
            suffix_rows = rows[cut:]
            anchor_seq = prefix[-1].sequence
            pre_hash = str(rows[cut - 1][6])
            nodes_data, edges_data = fold_events_to_snapshot_payload(prefix)
            ckpt_data = {
                "compacted_events": len(prefix),
                "compacted_through": anchor_seq,
                "pre_compaction_hash": pre_hash,
                "nodes": nodes_data,
                "edges": edges_data,
            }
            ckpt_json = json.dumps(ckpt_data, default=str)
            now = time.time()
            ckpt_tenant = str(self._tenant_id or rows[cut - 1][3] or "default")
            ckpt_hash = self._hash_event(
                anchor_seq,
                str(EventType.SNAPSHOT_CREATED),
                ckpt_json,
                pre_hash,
                author="event_compactor",
                tenant_id=ckpt_tenant,
                timestamp=now,
            )
            rebuilt_rows: list[tuple[Any, ...]] = [
                (
                    anchor_seq,
                    str(EventType.SNAPSHOT_CREATED),
                    "event_compactor",
                    ckpt_tenant,
                    now,
                    ckpt_json,
                    ckpt_hash,
                    pre_hash,
                )
            ]
            prev_hash = ckpt_hash
            for r in suffix_rows:
                row_hash = self._hash_event(
                    int(r[0]),
                    str(r[1]),
                    str(r[5]),
                    prev_hash,
                    author=str(r[2]),
                    tenant_id=str(r[3]),
                    timestamp=float(r[4]),
                )
                rebuilt_rows.append(
                    (
                        int(r[0]),
                        str(r[1]),
                        str(r[2]),
                        str(r[3]),
                        float(r[4]),
                        str(r[5]),
                        row_hash,
                        prev_hash,
                    )
                )
                prev_hash = row_hash

            cur = self._conn.cursor()
            try:
                if self._tenant_id:
                    cur.execute("DELETE FROM hcir_events WHERE tenant_id = %s", (self._tenant_id,))
                else:
                    cur.execute("DELETE FROM hcir_events")
                cur.executemany(
                    """
                    INSERT INTO hcir_events
                        (sequence, event_type, author, tenant_id, timestamp,
                         data_json, content_hash, previous_hash)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    rebuilt_rows,
                )
                if self._batch_depth == 0:
                    self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

            self._last_hash = prev_hash
            self._event_count = len(rebuilt_rows)
            return len(rows) - len(rebuilt_rows)

    def get_events(
        self,
        from_sequence: int = 0,
        to_sequence: int | None = None,
        event_types: list[EventType] | None = None,
    ) -> list[GraphEvent]:
        """Retrieve events in sequence order."""
        query = (
            "SELECT sequence, event_type, timestamp, author, data_json "
            "FROM hcir_events WHERE sequence >= %s"
        )
        params: list[Any] = [int(from_sequence)]
        if to_sequence is not None:
            query += " AND sequence <= %s"
            params.append(int(to_sequence))
        if event_types:
            placeholders = ",".join("%s" for _ in event_types)
            query += f" AND event_type IN ({placeholders})"  # nosec B608
            params.extend(str(et) for et in event_types)
        query += " ORDER BY sequence ASC"

        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(query, tuple(params))
                rows = cur.fetchall()
            finally:
                cur.close()
                _pg_finish_read(self._conn, self._owns_connection, self._batch_depth)
        return [
            GraphEvent(
                sequence=int(row[0]),
                event_type=str(row[1]),  # type: ignore[arg-type]
                timestamp=float(row[2]),
                author=str(row[3]),
                data=json.loads(row[4]),
            )
            for row in rows
        ]

    def latest_sequence(self) -> int:
        return self._sequence

    def clear(self) -> None:
        """Clear all stored events (for testing only)."""
        with self._lock:
            cur = self._conn.cursor()
            try:
                if self._tenant_id:
                    cur.execute("DELETE FROM hcir_events WHERE tenant_id = %s", (self._tenant_id,))
                else:
                    cur.execute("DELETE FROM hcir_events")
                self._conn.commit()
            finally:
                cur.close()
            self._last_hash = ""
            self._sequence = 0
            self._event_count = 0

    def verify_chain_integrity(self) -> bool:
        """Verify the full-envelope hash chain hasn't been tampered with."""
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "SELECT sequence, event_type, author, tenant_id, timestamp, "
                    "data_json, content_hash, previous_hash "
                    "FROM hcir_events ORDER BY id ASC"
                )
                rows = cur.fetchall()
            finally:
                cur.close()
                _pg_finish_read(self._conn, self._owns_connection, self._batch_depth)

        prev_hash: str | None = None
        for idx, row in enumerate(rows):
            seq = int(row[0])
            etype = str(row[1])
            author = str(row[2])
            tenant = str(row[3])
            ts = float(row[4])
            data_json = str(row[5])
            stored = str(row[6])
            row_prev = str(row[7])

            expected = self._hash_event(
                seq,
                etype,
                data_json,
                row_prev,
                author=author,
                tenant_id=tenant,
                timestamp=ts,
            )
            if expected != stored and self._chain_scheme == "sha256-v0" and len(stored) >= 16:
                legacy = _compute_event_hash_legacy(seq, etype, data_json, row_prev)
                if legacy == stored or legacy.startswith(stored) or expected.startswith(stored):
                    expected = stored
            if expected != stored:
                logger.error(
                    "PostgreSQL hash chain broken at sequence %d: expected %s, got %s",
                    seq,
                    expected,
                    stored,
                )
                return False
            if idx == 0:
                if etype == str(EventType.SNAPSHOT_CREATED):
                    try:
                        ckpt = json.loads(data_json)
                    except Exception:
                        return False
                    anchor = ckpt.get("pre_compaction_hash", "")
                    if row_prev != anchor and not (
                        self._chain_scheme == "sha256-v0" and row_prev == ""
                    ):
                        return False
                elif row_prev != "":
                    return False
            elif row_prev != prev_hash:
                return False
            prev_hash = stored
        return True

    @property
    def event_count(self) -> int:
        return self._event_count

    def close(self) -> None:
        if self._owns_connection:
            self._conn.close()


__all__ = [
    "PostgresEventStore",
    "_open_pg_connection",
    "_pg_existing_columns",
    "_pg_existing_indexes",
    "_pg_existing_tables",
    "_pg_finish_read",
]

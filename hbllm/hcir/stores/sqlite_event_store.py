"""
SQLite Event Store — persistent, hash-chained event log for HCIR.

Stores ``GraphEvent`` records in an append-only SQLite table with
content hashing for tamper detection and snapshot version bookmarks.

Schema::

    hcir_events
    ├── id              INTEGER PRIMARY KEY AUTOINCREMENT
    ├── sequence        INTEGER UNIQUE
    ├── event_type      TEXT NOT NULL
    ├── author          TEXT NOT NULL DEFAULT ''
    ├── tenant_id       TEXT NOT NULL DEFAULT 'default'
    ├── transaction_id  TEXT DEFAULT ''
    ├── timestamp       REAL NOT NULL
    ├── data_json       TEXT NOT NULL DEFAULT '{}'
    ├── content_hash    TEXT NOT NULL
    └── previous_hash   TEXT NOT NULL DEFAULT ''
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from hbllm.hcir.stores import (
    EventType,
    GraphEvent,
    IEventStore,
)

logger = logging.getLogger(__name__)


_CREATE_EVENTS_TABLE = """
CREATE TABLE IF NOT EXISTS hcir_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    sequence        INTEGER UNIQUE NOT NULL,
    event_type      TEXT    NOT NULL,
    author          TEXT    NOT NULL DEFAULT '',
    tenant_id       TEXT    NOT NULL DEFAULT 'default',
    transaction_id  TEXT    DEFAULT '',
    timestamp       REAL    NOT NULL,
    data_json       TEXT    NOT NULL DEFAULT '{}',
    content_hash    TEXT    NOT NULL,
    previous_hash   TEXT    NOT NULL DEFAULT ''
);
"""

_CREATE_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_hcir_events_type
    ON hcir_events(event_type);
CREATE INDEX IF NOT EXISTS idx_hcir_events_tenant
    ON hcir_events(tenant_id);
CREATE INDEX IF NOT EXISTS idx_hcir_events_timestamp
    ON hcir_events(timestamp);
CREATE INDEX IF NOT EXISTS idx_hcir_events_transaction
    ON hcir_events(transaction_id);
"""

_CREATE_SNAPSHOTS_TABLE = """
CREATE TABLE IF NOT EXISTS hcir_snapshots (
    version         INTEGER PRIMARY KEY,
    event_sequence  INTEGER NOT NULL,
    timestamp       REAL    NOT NULL,
    node_count      INTEGER NOT NULL DEFAULT 0,
    edge_count      INTEGER NOT NULL DEFAULT 0,
    content_hash    TEXT    NOT NULL DEFAULT ''
);
"""

_CREATE_NODES_INDEX = """
CREATE TABLE IF NOT EXISTS hcir_nodes_index (
    node_id         TEXT    PRIMARY KEY,
    node_type       TEXT    NOT NULL,
    category        TEXT    NOT NULL DEFAULT '',
    tenant_id       TEXT    NOT NULL DEFAULT 'default',
    lifecycle       TEXT    NOT NULL DEFAULT 'created',
    created_at      REAL    NOT NULL,
    updated_at      REAL    NOT NULL,
    data_json       TEXT    NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_hcir_nodes_type
    ON hcir_nodes_index(node_type);
CREATE INDEX IF NOT EXISTS idx_hcir_nodes_tenant
    ON hcir_nodes_index(tenant_id);
CREATE INDEX IF NOT EXISTS idx_hcir_nodes_lifecycle
    ON hcir_nodes_index(lifecycle);
"""

_CREATE_EDGES_INDEX = """
CREATE TABLE IF NOT EXISTS hcir_edges_index (
    edge_id         TEXT    PRIMARY KEY,
    edge_type       TEXT    NOT NULL,
    tenant_id       TEXT    NOT NULL DEFAULT 'default',
    sources_json    TEXT    NOT NULL DEFAULT '[]',
    targets_json    TEXT    NOT NULL DEFAULT '[]',
    created_at      REAL    NOT NULL,
    data_json       TEXT    NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_hcir_edges_type
    ON hcir_edges_index(edge_type);
"""


def _compute_event_hash(
    sequence: int,
    event_type: str,
    data_json: str,
    previous_hash: str,
    *,
    author: str = "",
    tenant_id: str = "default",
    timestamp: float = 0.0,
) -> str:
    """Compute a deterministic SHA-256 hash over the full event envelope in the chain."""
    ts_repr = repr(float(timestamp))
    payload = f"{sequence}:{event_type}:{author}:{tenant_id}:{ts_repr}:{data_json}:{previous_hash}"
    return hashlib.sha256(payload.encode()).hexdigest()


def _compute_event_hash_legacy(
    sequence: int,
    event_type: str,
    data_json: str,
    previous_hash: str,
) -> str:
    """Pre-envelope chain hash used by early ``sha256-v0`` databases."""
    payload = f"{sequence}:{event_type}:{data_json}:{previous_hash}"
    return hashlib.sha256(payload.encode()).hexdigest()


def _compute_event_hmac(
    key: bytes,
    sequence: int,
    event_type: str,
    data_json: str,
    previous_hash: str,
    *,
    author: str = "",
    tenant_id: str = "default",
    timestamp: float = 0.0,
) -> str:
    """HMAC-SHA256 variant of the chain hash (``hmac-v1`` scheme)."""
    ts_repr = repr(float(timestamp))
    payload = f"{sequence}:{event_type}:{author}:{tenant_id}:{ts_repr}:{data_json}:{previous_hash}"
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()


_CREATE_META_TABLE = """
CREATE TABLE IF NOT EXISTS hcir_meta (
    key             TEXT    PRIMARY KEY,
    value           TEXT    NOT NULL
);
"""


class SQLiteEventStore(IEventStore):
    """Persistent event store with hash-chained integrity.

    The event log is append-only. Each event's ``content_hash``
    includes the ``previous_hash``, forming an immutable chain
    for tamper detection.

    Also maintains materialized indexes for nodes and edges
    (cache, not source of truth).

    Usage::

        store = SQLiteEventStore("/path/to/hcir.db")
        store.append(GraphEvent(
            sequence=1,
            event_type=EventType.NODE_ADDED,
            timestamp=time.time(),
            author="planner",
            data={"node_id": "g1"},
        ))
    """

    def __init__(
        self,
        db_path: str | Path,
        max_events: int | None = None,
        *,
        synchronous_full: bool = False,
        tenant_id: str | None = None,
        verify_on_open: bool = True,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "PRAGMA synchronous=FULL" if synchronous_full else "PRAGMA synchronous=NORMAL"
        )
        self._conn.execute("PRAGMA busy_timeout=15000")
        self._max_events: int | None = max_events
        self._tenant_id: str | None = tenant_id
        self._last_hash: str = ""
        self._sequence: int = 0
        self._event_count: int = 0
        self._batch_depth: int = 0
        self._batch_saved_state: tuple[str, int, int] | None = None
        self._initialize()
        if verify_on_open and not self.verify_chain_integrity():
            self._conn.close()
            raise RuntimeError(
                f"Event-chain integrity check failed for {self._db_path}; refusing to open"
            )

    def _initialize(self) -> None:
        """Create all tables and indexes."""
        self._conn.executescript(
            _CREATE_EVENTS_TABLE
            + _CREATE_INDEXES
            + _CREATE_SNAPSHOTS_TABLE
            + _CREATE_NODES_INDEX
            + _CREATE_EDGES_INDEX
            + _CREATE_META_TABLE
        )
        self._conn.commit()
        # Recover last hash, sequence, and count
        row = self._conn.execute(
            "SELECT sequence, content_hash FROM hcir_events ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row:
            self._sequence = row["sequence"]
            self._last_hash = row["content_hash"]
        self._event_count = int(
            self._conn.execute("SELECT COUNT(*) FROM hcir_events").fetchone()[0]
        )
        # Chain integrity scheme: existing DBs without a scheme stay on the
        # legacy unkeyed sha256-v0; new DBs opt into hmac-v1 when
        # HBLLM_EVENT_CHAIN_KEY is provisioned.
        meta = self._conn.execute(
            "SELECT value FROM hcir_meta WHERE key = 'chain_scheme'"
        ).fetchone()
        if meta is not None:
            self._chain_scheme = str(meta["value"])
        else:
            key = os.environ.get("HBLLM_EVENT_CHAIN_KEY", "")
            self._chain_scheme = "hmac-v1" if (self._event_count == 0 and key) else "sha256-v0"
            self._conn.execute(
                "INSERT OR REPLACE INTO hcir_meta (key, value) VALUES ('chain_scheme', ?)",
                (self._chain_scheme,),
            )
            self._conn.commit()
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

    # ── IEventStore interface ────────────────────────────────────────

    def _sync_tail_from_db(self, *, force: bool = False) -> None:
        """Refresh sequence, chain hash, and count from SQLite."""
        if self._batch_depth != 0 and not force:
            return
        row = self._conn.execute(
            "SELECT sequence, content_hash FROM hcir_events ORDER BY sequence DESC, id DESC LIMIT 1"
        ).fetchone()
        if row:
            db_seq = int(row["sequence"])
            db_hash = str(row["content_hash"])
            if db_seq != self._sequence or db_hash != self._last_hash:
                self._sequence = db_seq
                self._last_hash = db_hash
                self._event_count = int(
                    self._conn.execute("SELECT COUNT(*) FROM hcir_events").fetchone()[0]
                )
        elif self._sequence != 0 or self._event_count != 0:
            self._sequence = 0
            self._last_hash = ""
            self._event_count = 0

    @contextmanager
    def write_fence(self) -> Iterator[None]:
        """Acquire SQLite IMMEDIATE write lock and sync latest committed tail across processes."""
        if self._batch_depth > 0:
            self._sync_tail_from_db(force=True)
            yield
            return
        started_tx = False
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
            started_tx = True
        try:
            self._sync_tail_from_db(force=True)
            yield
            if started_tx and self._conn.in_transaction:
                self._conn.commit()
        except BaseException:
            if started_tx and self._conn.in_transaction:
                self._conn.rollback()
            raise

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Coalesce all appends/updates inside a block under SQLite IMMEDIATE write lock."""
        if self._batch_depth == 0:
            if not self._conn.in_transaction:
                self._conn.execute("BEGIN IMMEDIATE")
            self._sync_tail_from_db(force=True)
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

    def append(self, event: GraphEvent) -> None:
        """Append an event with full-envelope hash chaining."""
        data_json = json.dumps(event.data, default=str)
        tenant_id = str(event.data.get("tenant_id") or self._tenant_id or "default")
        content_hash = self._hash_event(
            event.sequence,
            str(event.event_type),
            data_json,
            self._last_hash,
            author=event.author,
            tenant_id=tenant_id,
            timestamp=event.timestamp,
        )
        self._conn.execute(
            """
            INSERT INTO hcir_events
                (sequence, event_type, author, tenant_id, timestamp,
                 data_json, content_hash, previous_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.sequence,
                event.event_type,
                event.author,
                tenant_id,
                event.timestamp,
                data_json,
                content_hash,
                self._last_hash,
            ),
        )
        self._event_count += 1
        if self._batch_depth == 0:
            self._conn.commit()
        self._last_hash = content_hash
        self._sequence = max(self._sequence, event.sequence)

    def maybe_compact(self) -> bool:
        """Compact the event log when idle and over ``max_events``.

        The SQLite commit inside :meth:`batch` is the single durable commit
        point; compaction runs only after that commit completes.  Called by
        the TransactionManager after a successful commit, and by hygiene
        callers that previously relied on automatic compaction.

        Returns True when a compaction ran.  Raises on failure — callers
        decide how to handle it (a committed transaction stays committed).
        """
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
        """Compact prefix events into one SNAPSHOT_CREATED checkpoint row with intact hash chain."""
        total = int(self._conn.execute("SELECT COUNT(*) FROM hcir_events").fetchone()[0])
        if total < 2:
            return 0
        if keep_after_sequence is not None:
            cut = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM hcir_events WHERE sequence <= ?",
                    (keep_after_sequence,),
                ).fetchone()[0]
            )
        elif max_events is not None and total > max(1, max_events):
            budget = max(1, max_events)
            default_tail = max(0, (budget - 1) // 2)
            tail_len = min(
                max(0, retain_tail if retain_tail is not None else default_tail),
                budget - 1,
            )
            cut = total - tail_len
        else:
            return 0
        if cut < 2:
            return 0

        from hbllm.hcir.snapshot import fold_events_to_snapshot_payload

        anchor_row = self._conn.execute(
            "SELECT sequence, content_hash, tenant_id FROM hcir_events "
            "ORDER BY sequence ASC, id ASC LIMIT 1 OFFSET ?",
            (cut - 1,),
        ).fetchone()
        if anchor_row is None:
            return 0
        anchor_seq = int(anchor_row["sequence"])
        pre_hash = str(anchor_row["content_hash"])
        anchor_tenant = str(anchor_row["tenant_id"] or "default")

        prefix_tenants = {
            str(r[0] or "default")
            for r in self._conn.execute(
                "SELECT DISTINCT tenant_id FROM hcir_events "
                "WHERE sequence <= ? ORDER BY sequence ASC, id ASC",
                (anchor_seq,),
            ).fetchall()
        }
        if len(prefix_tenants) > 1 or (
            self._tenant_id and prefix_tenants and prefix_tenants != {str(self._tenant_id)}
        ):
            raise ValueError(
                f"Cannot compact mixed-tenant events ({sorted(prefix_tenants)}) into a single tenant checkpoint"
            )

        suffix_rows = self._conn.execute(
            "SELECT sequence, event_type, author, tenant_id, timestamp, data_json "
            "FROM hcir_events ORDER BY sequence ASC, id ASC LIMIT -1 OFFSET ?",
            (cut,),
        ).fetchall()

        ckpt_json: str | None = None
        try:
            import hbllm_hcir_graph

            fold_fn = getattr(hbllm_hcir_graph, "fold_events_json_to_checkpoint", None)
            if callable(fold_fn):
                raw_prefix = [
                    (str(r[0]), str(r[1]))
                    for r in self._conn.execute(
                        "SELECT event_type, data_json FROM hcir_events "
                        "ORDER BY sequence ASC, id ASC LIMIT ?",
                        (cut,),
                    ).fetchall()
                ]
                ckpt_json = fold_fn(raw_prefix, cut, anchor_seq, pre_hash)
        except Exception:
            ckpt_json = None

        if ckpt_json is None:

            def _stream_prefix() -> Iterator[GraphEvent]:
                p_cur = self._conn.execute(
                    "SELECT sequence, event_type, timestamp, author, data_json "
                    "FROM hcir_events ORDER BY sequence ASC, id ASC LIMIT ?",
                    (cut,),
                )
                while chunk := p_cur.fetchmany(1000):
                    for r in chunk:
                        yield GraphEvent(
                            sequence=r["sequence"],
                            event_type=r["event_type"],
                            timestamp=r["timestamp"],
                            author=r["author"],
                            data=json.loads(r["data_json"]),
                        )

            nodes_data, edges_data = fold_events_to_snapshot_payload(_stream_prefix())
            ckpt_data = {
                "compacted_events": cut,
                "compacted_through": anchor_seq,
                "pre_compaction_hash": pre_hash,
                "nodes": nodes_data,
                "edges": edges_data,
            }
            ckpt_json = json.dumps(ckpt_data, default=str)
        now = time.time()
        ckpt_tenant = str(self._tenant_id or anchor_tenant or "default")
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
                r["sequence"],
                str(r["event_type"]),
                r["data_json"],
                prev_hash,
                author=r["author"],
                tenant_id=r["tenant_id"],
                timestamp=r["timestamp"],
            )
            rebuilt_rows.append(
                (
                    r["sequence"],
                    r["event_type"],
                    r["author"],
                    r["tenant_id"],
                    r["timestamp"],
                    r["data_json"],
                    row_hash,
                    prev_hash,
                )
            )
            prev_hash = row_hash

        try:
            self._conn.execute("DELETE FROM hcir_events")
            self._conn.executemany(
                """
                INSERT INTO hcir_events
                    (sequence, event_type, author, tenant_id, timestamp,
                     data_json, content_hash, previous_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rebuilt_rows,
            )
            if self._batch_depth == 0:
                self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        self._last_hash = prev_hash
        self._event_count = len(rebuilt_rows)
        return total - len(rebuilt_rows)

    def iter_events(
        self,
        from_sequence: int = 0,
        to_sequence: int | None = None,
        event_types: list[EventType] | None = None,
        *,
        batch_size: int = 2000,
    ) -> Iterator[GraphEvent]:
        """Stream events in sequence order in bounded SQLite fetch batches."""
        query = "SELECT sequence, event_type, timestamp, author, data_json FROM hcir_events WHERE sequence >= ?"
        params: list[Any] = [from_sequence]

        if to_sequence is not None:
            query += " AND sequence <= ?"
            params.append(to_sequence)

        if event_types:
            placeholders = ",".join("?" for _ in event_types)
            query += f" AND event_type IN ({placeholders})"
            params.extend(event_types)

        query += " ORDER BY sequence ASC, id ASC"
        cursor = self._conn.execute(query, params)
        step = max(1, int(batch_size))
        while chunk := cursor.fetchmany(step):
            for row in chunk:
                yield GraphEvent(
                    sequence=row["sequence"],
                    event_type=row["event_type"],
                    timestamp=row["timestamp"],
                    author=row["author"],
                    data=json.loads(row["data_json"]),
                )

    def get_events(
        self,
        from_sequence: int = 0,
        to_sequence: int | None = None,
        event_types: list[EventType] | None = None,
    ) -> list[GraphEvent]:
        """Retrieve events in sequence order."""
        return list(
            self.iter_events(
                from_sequence=from_sequence,
                to_sequence=to_sequence,
                event_types=event_types,
            )
        )

    def latest_sequence(self) -> int:
        if self._batch_depth == 0:
            self._sync_tail_from_db()
        return self._sequence

    def clear(self) -> None:
        """Clear all data (testing only)."""
        self._conn.executescript("""
            DELETE FROM hcir_events;
            DELETE FROM hcir_snapshots;
            DELETE FROM hcir_nodes_index;
            DELETE FROM hcir_edges_index;
        """)
        self._conn.commit()
        self._last_hash = ""
        self._sequence = 0
        self._event_count = 0

    # ── Snapshot management ──────────────────────────────────────────

    def save_snapshot(
        self,
        version: int,
        node_count: int = 0,
        edge_count: int = 0,
    ) -> None:
        """Record a snapshot bookmark at the current event sequence."""
        self._conn.execute(
            """
            INSERT OR REPLACE INTO hcir_snapshots
                (version, event_sequence, timestamp, node_count, edge_count, content_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (version, self._sequence, time.time(), node_count, edge_count, self._last_hash),
        )
        if self._batch_depth == 0:
            self._conn.commit()

    def get_latest_snapshot_version(self) -> int:
        """Return the latest snapshot version, or 0 if none."""
        row = self._conn.execute("SELECT MAX(version) as v FROM hcir_snapshots").fetchone()
        return row["v"] if row and row["v"] is not None else 0

    # ── Node/Edge Index (materialized cache) ─────────────────────────

    def index_node(
        self,
        node_id: str,
        node_type: str,
        category: str = "",
        tenant_id: str = "default",
        lifecycle: str = "created",
        data: dict[str, Any] | None = None,
    ) -> None:
        """Upsert a node into the materialized index."""
        now = time.time()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO hcir_nodes_index
                (node_id, node_type, category, tenant_id, lifecycle,
                 created_at, updated_at, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node_id,
                node_type,
                category,
                tenant_id,
                lifecycle,
                now,
                now,
                json.dumps(data or {}, default=str),
            ),
        )
        if self._batch_depth == 0:
            self._conn.commit()

    def remove_node_index(self, node_id: str) -> None:
        self._conn.execute("DELETE FROM hcir_nodes_index WHERE node_id = ?", (node_id,))
        if self._batch_depth == 0:
            self._conn.commit()

    def index_edge(
        self,
        edge_id: str,
        edge_type: str,
        sources: list[str],
        targets: list[str],
        tenant_id: str = "default",
        data: dict[str, Any] | None = None,
    ) -> None:
        """Upsert an edge into the materialized index."""
        self._conn.execute(
            """
            INSERT OR REPLACE INTO hcir_edges_index
                (edge_id, edge_type, tenant_id, sources_json, targets_json,
                 created_at, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                edge_id,
                edge_type,
                tenant_id,
                json.dumps(sources),
                json.dumps(targets),
                time.time(),
                json.dumps(data or {}, default=str),
            ),
        )
        if self._batch_depth == 0:
            self._conn.commit()

    def remove_edge_index(self, edge_id: str) -> None:
        self._conn.execute("DELETE FROM hcir_edges_index WHERE edge_id = ?", (edge_id,))
        if self._batch_depth == 0:
            self._conn.commit()

    # ── Integrity verification ───────────────────────────────────────

    def verify_chain_integrity(self) -> bool:
        """Verify the full-envelope hash chain hasn't been tampered with.

        Returns True if all event hashes, metadata columns, and compaction anchors are consistent.
        """
        cursor = self._conn.execute(
            "SELECT sequence, event_type, author, tenant_id, timestamp, "
            "data_json, content_hash, previous_hash "
            "FROM hcir_events ORDER BY id ASC"
        )
        prev_hash: str | None = None
        for idx, row in enumerate(cursor):
            expected = self._hash_event(
                row["sequence"],
                str(row["event_type"]),
                row["data_json"],
                row["previous_hash"],
                author=row["author"],
                tenant_id=row["tenant_id"],
                timestamp=row["timestamp"],
            )
            stored = row["content_hash"]
            if expected != stored and self._chain_scheme == "sha256-v0" and len(stored) >= 16:
                # Early v0 databases predate the author/tenant/timestamp
                # envelope and may also store truncated digests (>= 16 hex chars).
                legacy = _compute_event_hash_legacy(
                    row["sequence"],
                    str(row["event_type"]),
                    row["data_json"],
                    row["previous_hash"],
                )
                if legacy == stored or legacy.startswith(stored) or expected.startswith(stored):
                    expected = stored
            if expected != stored:
                logger.error(
                    "Hash chain broken at sequence %d: expected %s, got %s",
                    row["sequence"],
                    expected,
                    row["content_hash"],
                )
                return False
            if idx == 0:
                if str(row["event_type"]) == str(EventType.SNAPSHOT_CREATED):
                    try:
                        ckpt = json.loads(row["data_json"])
                    except Exception:
                        logger.error(
                            "Malformed compaction checkpoint at sequence %d", row["sequence"]
                        )
                        return False
                    anchor = ckpt.get("pre_compaction_hash", "")
                    prev = row["previous_hash"]
                    # Early v0 checkpoints recorded the anchor in the payload
                    # but left previous_hash empty.
                    if prev != anchor and not (self._chain_scheme == "sha256-v0" and prev == ""):
                        logger.error("Compaction anchor mismatch at sequence %d", row["sequence"])
                        return False
                elif row["previous_hash"] != "":
                    logger.error("Unexpected non-empty previous_hash at chain head")
                    return False
            elif row["previous_hash"] != prev_hash:
                logger.error("Previous hash mismatch at sequence %d", row["sequence"])
                return False
            prev_hash = row["content_hash"]
        return True

    @property
    def event_count(self) -> int:
        return self._event_count

    def close(self) -> None:
        self._conn.close()

    def __del__(self) -> None:
        try:
            self._conn.close()
        except Exception as exc:
            logger.debug("SqliteEventStore __del__ close skipped: %s", exc)

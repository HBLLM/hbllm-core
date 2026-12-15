"""Event Log — Append-only SQLite truth ledger for perception events.

This is the absolute source of truth for the cognitive system.
It stores normalized events that have passed through the RealityEventBus
and EventNormalizer. By storing the log, we can rebuild the WorldStateEngine
probabilistic graph from scratch.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any

from hbllm.perception.reality_bus import PerceptionEvent
from hbllm.persistence.sqlite_profiles import open_connection

logger = logging.getLogger(__name__)


class EventLog:
    """Append-only SQLite truth ledger for normalized perception events."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "event_log.db"
        self._init_db()

    def _init_db(self) -> None:
        with closing(open_connection(self.db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS perception_events (
                    event_id TEXT PRIMARY KEY,
                    logical_clock INTEGER NOT NULL,
                    entity_id TEXT,
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    event_type TEXT,
                    sub_type TEXT,
                    modality TEXT,
                    origin TEXT,
                    confidence REAL,
                    source_trust REAL,
                    priority_hint INTEGER,
                    event_timestamp REAL,
                    ingest_timestamp REAL,
                    payload TEXT,
                    embedding TEXT
                )
            """)
            cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(perception_events)").fetchall()
            }
            if "tenant_id" not in cols:
                conn.execute(
                    "ALTER TABLE perception_events ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'"
                )
            if "embedding" not in cols:
                conn.execute("ALTER TABLE perception_events ADD COLUMN embedding TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_logical_clock ON perception_events(logical_clock)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tenant_clock ON perception_events(tenant_id, logical_clock)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_entity_id ON perception_events(entity_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_event_timestamp "
                "ON perception_events(event_timestamp)"
            )
            conn.commit()

    def append(self, event: PerceptionEvent) -> bool:
        """Append a normalized event to the log durably.

        Returns True when newly persisted, False when an identical event_id is
        already recorded. Raises ValueError if event_id collides with a different
        payload, and propagates underlying persistence/serialization errors.
        """
        payload_json = json.dumps(event.payload, sort_keys=True)
        embedding_json = (
            json.dumps([float(v) for v in event.embedding]) if event.embedding is not None else None
        )
        with closing(open_connection(self.db_path)) as conn:
            try:
                conn.execute(
                    """INSERT INTO perception_events
                       (event_id, logical_clock, entity_id, tenant_id, event_type, sub_type,
                        modality, origin, confidence, source_trust, priority_hint,
                        event_timestamp, ingest_timestamp, payload, embedding)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        event.event_id,
                        event.logical_clock,
                        event.entity_id,
                        event.tenant_id,
                        event.event_type,
                        event.sub_type,
                        event.modality.value,
                        event.origin.value,
                        event.confidence,
                        event.source_trust,
                        event.priority_hint,
                        event.event_timestamp,
                        event.ingest_timestamp,
                        payload_json,
                        embedding_json,
                    ),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError as exc:
                row = conn.execute(
                    "SELECT tenant_id, payload, embedding "
                    "FROM perception_events WHERE event_id = ?",
                    (event.event_id,),
                ).fetchone()
                if row is None:
                    raise exc
                existing_sig = (
                    str(row[0] or "default"),
                    str(row[1] or "{}"),
                    row[2],
                )
                incoming_sig = (
                    str(event.tenant_id),
                    payload_json,
                    embedding_json,
                )
                if existing_sig != incoming_sig:
                    raise ValueError(
                        f"Conflicting duplicate event_id '{event.event_id}' with altered payload"
                    ) from exc
                logger.debug("Event %s already in log, ignoring idempotently.", event.event_id)
                return False

    def replay(
        self, start_clock: int = 0, *, tenant_id: str | None = None
    ) -> Iterator[PerceptionEvent]:
        """Yield events in deterministic `(logical_clock, rowid)` order for rebuilding state."""
        with closing(open_connection(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            if tenant_id is not None:
                cursor = conn.execute(
                    "SELECT * FROM perception_events WHERE logical_clock >= ? AND tenant_id = ? "
                    "ORDER BY logical_clock ASC, rowid ASC",
                    (start_clock, tenant_id),
                )
            else:
                cursor = conn.execute(
                    "SELECT * FROM perception_events WHERE logical_clock >= ? "
                    "ORDER BY logical_clock ASC, rowid ASC",
                    (start_clock,),
                )
            try:
                for row in cursor:
                    d: dict[str, Any] = dict(row)
                    d["payload"] = json.loads(d.get("payload") or "{}")
                    raw_emb = d.get("embedding")
                    d["embedding"] = json.loads(raw_emb) if raw_emb else None
                    yield PerceptionEvent.from_dict(d)
            finally:
                cursor.close()

    def get_latest_clock(self, *, tenant_id: str | None = None) -> int:
        """Get the highest logical clock currently stored."""
        with closing(open_connection(self.db_path)) as conn:
            if tenant_id is not None:
                row = conn.execute(
                    "SELECT MAX(logical_clock) FROM perception_events WHERE tenant_id = ?",
                    (tenant_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT MAX(logical_clock) FROM perception_events").fetchone()
            return int(row[0]) if row and row[0] is not None else 0

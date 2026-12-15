"""
Brain State — SQLite-backed state storage for HBLLM brain sessions.

Supports:
- Key-value store for configuration snapshots
- Conversation history
- Memory checkpoints
- Tool execution logs
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import time
from typing import Any

from hbllm.persistence.db_pool import DBPool
from hbllm.security.tenant_guard import require_tenant

logger = logging.getLogger(__name__)


class BrainState:
    """
    Persistent state manager for HBLLM brain sessions.

    Usage:
        state = BrainState(path="./data/brain_state.db")
        state.save("config", {"name": "researcher"})
        config = state.load("config")

        # Conversation history
        state.append_message("user", "What is AI?")
        state.append_message("assistant", "AI is...")
        history = state.get_messages(limit=10)

        # Checkpointing
        state.checkpoint({"step": 42, "memory_count": 100})
        latest = state.latest_checkpoint()
    """

    def __init__(
        self,
        path: str = "./brain_state.db",
        *,
        legacy_owner_tenant: str | None = None,
    ):
        self.path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        from hbllm.persistence.sqlite_profiles import open_connection

        self._legacy_owner_tenant: str | None = (
            legacy_owner_tenant.strip()
            if isinstance(legacy_owner_tenant, str) and legacy_owner_tenant.strip()
            else None
        )
        self._conn = open_connection(self.path, profile="default", timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self) -> None:
        """Create tables if they don't exist."""
        # Phase 1: Create tables (no-op if they already exist)
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS tenants (
                id TEXT PRIMARY KEY,
                parent_id TEXT REFERENCES tenants(id),
                metadata TEXT DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS kv_store (
                tenant_id TEXT DEFAULT '',
                user_id TEXT DEFAULT '',
                device_id TEXT DEFAULT '',
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (tenant_id, user_id, device_id, key)
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT DEFAULT '',
                user_id TEXT DEFAULT '',
                device_id TEXT DEFAULT '',
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata TEXT DEFAULT '{}',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT DEFAULT '',
                user_id TEXT DEFAULT '',
                device_id TEXT DEFAULT '',
                data TEXT NOT NULL,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tool_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_id TEXT DEFAULT '',
                user_id TEXT DEFAULT '',
                device_id TEXT DEFAULT '',
                tool_name TEXT NOT NULL,
                input TEXT NOT NULL,
                output TEXT NOT NULL,
                duration_ms REAL DEFAULT 0,
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS kv_store_quarantine (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                legacy_key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL,
                reason TEXT NOT NULL,
                quarantined_at REAL NOT NULL
            );
        """)

        # Phase 2: Migrate legacy tables that predate multi-tenant columns
        self._migrate_columns()

        # Phase 3: Create indexes (safe now that columns exist)
        self._conn.executescript("""
            CREATE INDEX IF NOT EXISTS idx_messages_tenant_time
                ON messages(tenant_id, user_id, device_id, created_at);
            CREATE INDEX IF NOT EXISTS idx_checkpoints_tenant
                ON checkpoints(tenant_id, user_id, device_id, id DESC);
            CREATE INDEX IF NOT EXISTS idx_tool_logs_tenant_name
                ON tool_logs(tenant_id, user_id, device_id, tool_name);
        """)
        self._conn.commit()

    def _migrate_columns(self) -> None:
        """Add missing multi-tenant columns and atomically rebuild legacy unscoped kv_store."""
        _ALLOWED_TABLES = frozenset({"kv_store", "messages", "checkpoints", "tool_logs"})
        migrations = {
            "kv_store": ["tenant_id", "user_id", "device_id"],
            "messages": ["tenant_id", "user_id", "device_id"],
            "checkpoints": ["tenant_id", "user_id", "device_id"],
            "tool_logs": ["tenant_id", "user_id", "device_id"],
        }
        _ALLOWED_COLS = frozenset({"tenant_id", "user_id", "device_id"})
        for table, columns in migrations.items():
            assert table in _ALLOWED_TABLES, f"Unsafe table name in migration: {table}"
            if table == "kv_store":
                continue
            existing = {
                row[1] for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col in columns:
                assert col in _ALLOWED_COLS, f"Unsafe column name in migration: {col}"
                if col not in existing:
                    self._conn.execute(
                        f"ALTER TABLE {table} ADD COLUMN {col} TEXT DEFAULT ''"  # noqa: S608
                    )
        self._migrate_kv_store_table()

    def _migrate_kv_store_table(self) -> None:
        """Rebuild legacy kv_store with composite (tenant_id, user_id, device_id, key) PK."""
        info_rows = self._conn.execute("PRAGMA table_info(kv_store)").fetchall()
        col_names = {row[1] for row in info_rows}
        pk_cols = [row[1] for row in sorted((r for r in info_rows if r[5] > 0), key=lambda r: r[5])]
        target_pk = ["tenant_id", "user_id", "device_id", "key"]
        if pk_cols == target_pk:
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (2, time.time()),
            )
            return

        self._conn.commit()
        now = time.time()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                CREATE TABLE kv_store_v2 (
                    tenant_id TEXT NOT NULL DEFAULT '',
                    user_id TEXT NOT NULL DEFAULT '',
                    device_id TEXT NOT NULL DEFAULT '',
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, user_id, device_id, key)
                )
                """
            )
            has_tenant = "tenant_id" in col_names
            has_user = "user_id" in col_names
            has_device = "device_id" in col_names
            rows = self._conn.execute(
                f"SELECT {', '.join([col for col in ('tenant_id' if has_tenant else None, 'user_id' if has_user else None, 'device_id' if has_device else None, 'key', 'value', 'updated_at') if col is not None])} FROM kv_store"  # noqa: S608
            ).fetchall()
            for row in rows:
                rdict = dict(row)
                raw_tenant = rdict.get("tenant_id", "") if has_tenant else ""
                resolved_tenant = (
                    raw_tenant.strip()
                    if isinstance(raw_tenant, str) and raw_tenant.strip()
                    else (self._legacy_owner_tenant or "")
                )
                legacy_key = str(rdict["key"])
                raw_val = str(rdict["value"])
                updated_at = float(rdict.get("updated_at") or now)
                if not resolved_tenant:
                    self._conn.execute(
                        "INSERT INTO kv_store_quarantine "
                        "(legacy_key, value, updated_at, reason, quarantined_at) VALUES (?, ?, ?, ?, ?)",
                        (legacy_key, raw_val, updated_at, "ambiguous_legacy_owner", now),
                    )
                    continue
                resolved_user = str(rdict.get("user_id", "") or "") if has_user else ""
                resolved_device = str(rdict.get("device_id", "") or "") if has_device else ""
                self._conn.execute(
                    "INSERT OR REPLACE INTO kv_store_v2 "
                    "(tenant_id, user_id, device_id, key, value, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        resolved_tenant,
                        resolved_user,
                        resolved_device,
                        legacy_key,
                        raw_val,
                        updated_at,
                    ),
                )
            self._conn.execute("DROP TABLE kv_store")
            self._conn.execute("ALTER TABLE kv_store_v2 RENAME TO kv_store")
            post_info = self._conn.execute("PRAGMA table_info(kv_store)").fetchall()
            post_pk = [
                row[1] for row in sorted((r for r in post_info if r[5] > 0), key=lambda r: r[5])
            ]
            if post_pk != target_pk:
                raise RuntimeError(f"kv_store migration failed PK verification: {post_pk}")
            self._conn.execute(
                "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (2, now),
            )
            self._conn.commit()
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _validate_tenant_id(tenant_id: str) -> str:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("BrainState requires a non-empty tenant_id")
        return tenant_id.strip()

    def schema_version(self) -> int:
        """Return highest applied BrainState schema version."""
        row = self._conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM schema_migrations"
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def get_quarantined_kv(self) -> list[dict[str, Any]]:
        """Return legacy kv_store rows quarantined due to ambiguous tenant ownership."""
        rows = self._conn.execute(
            "SELECT id, legacy_key, value, updated_at, reason, quarantined_at "
            "FROM kv_store_quarantine ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Key-Value Store ───────────────────────────────────────────────────

    @require_tenant
    def save(
        self,
        key: str,
        value: Any,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> None:
        """Save a value to the key-value store."""
        scoped_tenant = self._validate_tenant_id(tenant_id)
        self._conn.execute(
            "INSERT OR REPLACE INTO kv_store (tenant_id, user_id, device_id, key, value, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (scoped_tenant, user_id, device_id, key, json.dumps(value), time.time()),
        )
        self._conn.commit()

    @require_tenant
    def load(
        self,
        key: str,
        default: Any = None,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> Any:
        """Load a value from the key-value store."""
        scoped_tenant = self._validate_tenant_id(tenant_id)
        row = self._conn.execute(
            "SELECT value FROM kv_store WHERE tenant_id = ? AND user_id = ? AND device_id = ? AND key = ?",
            (scoped_tenant, user_id, device_id, key),
        ).fetchone()
        if row:
            return json.loads(row[0])
        return default

    @require_tenant
    def delete(
        self, key: str, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> None:
        """Delete a key from the store."""
        scoped_tenant = self._validate_tenant_id(tenant_id)
        self._conn.execute(
            "DELETE FROM kv_store WHERE tenant_id = ? AND user_id = ? AND device_id = ? AND key = ?",
            (scoped_tenant, user_id, device_id, key),
        )
        self._conn.commit()

    # ── Conversation History ──────────────────────────────────────────────

    @require_tenant
    def append_message(
        self,
        role: str,
        content: str,
        metadata: dict | None = None,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> int:
        """Append a message to conversation history."""
        cursor = self._conn.execute(
            "INSERT INTO messages (tenant_id, user_id, device_id, role, content, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (tenant_id, user_id, device_id, role, content, json.dumps(metadata or {}), time.time()),
        )
        self._conn.commit()
        return cursor.lastrowid or 0

    @require_tenant
    def get_messages(
        self,
        limit: int = 50,
        offset: int = 0,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> list[dict]:
        """Get recent messages from conversation history."""
        rows = self._conn.execute(
            "SELECT id, role, content, metadata, created_at FROM messages "
            "WHERE tenant_id = ? AND user_id = ? AND device_id = ? "
            "ORDER BY id DESC LIMIT ? OFFSET ?",
            (tenant_id, user_id, device_id, limit, offset),
        ).fetchall()
        return [
            {
                "id": row[0],
                "role": row[1],
                "content": row[2],
                "metadata": json.loads(row[3]),
                "created_at": row[4],
            }
            for row in reversed(rows)  # Return in chronological order
        ]

    @require_tenant
    def clear_messages(
        self, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> None:
        """Clear all conversation history."""
        self._conn.execute(
            "DELETE FROM messages WHERE tenant_id = ? AND user_id = ? AND device_id = ?",
            (tenant_id, user_id, device_id),
        )
        self._conn.commit()

    # ── Checkpoints ───────────────────────────────────────────────────────

    @require_tenant
    def checkpoint(
        self, data: dict, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> int:
        """Save a checkpoint."""
        cursor = self._conn.execute(
            "INSERT INTO checkpoints (tenant_id, user_id, device_id, data, created_at) VALUES (?, ?, ?, ?, ?)",
            (tenant_id, user_id, device_id, json.dumps(data), time.time()),
        )
        self._conn.commit()
        return cursor.lastrowid or 0

    @require_tenant
    def latest_checkpoint(
        self, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> dict | None:
        """Get the most recent checkpoint."""
        row = self._conn.execute(
            "SELECT data, created_at FROM checkpoints WHERE tenant_id = ? AND user_id = ? AND device_id = ? ORDER BY id DESC LIMIT 1",
            (tenant_id, user_id, device_id),
        ).fetchone()
        if row:
            return {"data": json.loads(row[0]), "created_at": row[1]}
        return None

    @require_tenant
    def list_checkpoints(
        self, limit: int = 10, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> list[dict]:
        """List recent checkpoints."""
        rows = self._conn.execute(
            "SELECT id, data, created_at FROM checkpoints WHERE tenant_id = ? AND user_id = ? AND device_id = ? ORDER BY id DESC LIMIT ?",
            (tenant_id, user_id, device_id, limit),
        ).fetchall()
        return [{"id": row[0], "data": json.loads(row[1]), "created_at": row[2]} for row in rows]

    # ── Tool Logs ─────────────────────────────────────────────────────────

    @require_tenant
    def log_tool_call(
        self,
        tool_name: str,
        input_data: str,
        output: str,
        duration_ms: float = 0,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> None:
        """Log a tool invocation."""
        self._conn.execute(
            "INSERT INTO tool_logs (tenant_id, user_id, device_id, tool_name, input, output, duration_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tenant_id,
                user_id,
                device_id,
                tool_name,
                input_data,
                output[:5000]
                if len(output) <= 5000
                else output[:4950] + f"\n... [truncated from {len(output)} chars]",
                duration_ms,
                time.time(),
            ),
        )
        self._conn.commit()

    @require_tenant
    def get_tool_logs(
        self,
        tool_name: str | None = None,
        limit: int = 20,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> list[dict]:
        """Get tool execution logs."""
        if tool_name:
            rows = self._conn.execute(
                "SELECT tool_name, input, output, duration_ms, created_at FROM tool_logs "
                "WHERE tenant_id = ? AND user_id = ? AND device_id = ? AND tool_name = ? ORDER BY id DESC LIMIT ?",
                (tenant_id, user_id, device_id, tool_name, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT tool_name, input, output, duration_ms, created_at FROM tool_logs "
                "WHERE tenant_id = ? AND user_id = ? AND device_id = ? ORDER BY id DESC LIMIT ?",
                (tenant_id, user_id, device_id, limit),
            ).fetchall()
        return [
            {
                "tool": row[0],
                "input": row[1],
                "output": row[2],
                "duration_ms": row[3],
                "created_at": row[4],
            }
            for row in rows
        ]

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    @property
    def stats(self) -> dict:
        """Get state storage statistics."""
        kv_count = self._conn.execute("SELECT COUNT(*) FROM kv_store").fetchone()[0]
        msg_count = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        cp_count = self._conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        tool_count = self._conn.execute("SELECT COUNT(*) FROM tool_logs").fetchone()[0]
        return {
            "kv_entries": kv_count,
            "messages": msg_count,
            "checkpoints": cp_count,
            "tool_logs": tool_count,
        }


class AsyncBrainState:
    """
    Async Postgres-backed persistent state manager for HBLLM brain sessions.
    Falls back to synchronous sqlite-backed BrainState if Postgres is unavailable.
    """

    def __init__(self, path: str = "./brain_state.db"):
        self.path = path
        self._fallback = BrainState(path)
        self._pg_tables_created = False

    @property
    def _fb(self) -> Any:
        """Untyped accessor — avoids Pyright false positives on @require_tenant methods."""
        return self._fallback

    async def _ensure_pg_tables(self) -> Any | None:
        """Lazily create the PostgreSQL tables on first write."""
        pool = await DBPool.get_pool()
        if pool is None:
            return None

        if not self._pg_tables_created:
            async with pool.acquire() as conn:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS tenants (
                        id TEXT PRIMARY KEY,
                        parent_id TEXT REFERENCES tenants(id),
                        metadata JSONB DEFAULT '{}',
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE IF NOT EXISTS kv_store (
                        tenant_id TEXT DEFAULT '',
                        user_id TEXT DEFAULT '',
                        device_id TEXT DEFAULT '',
                        key TEXT NOT NULL,
                        value JSONB NOT NULL,
                        updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (tenant_id, user_id, device_id, key)
                    );
                    CREATE TABLE IF NOT EXISTS messages (
                        id SERIAL PRIMARY KEY,
                        tenant_id TEXT DEFAULT '',
                        user_id TEXT DEFAULT '',
                        device_id TEXT DEFAULT '',
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        metadata JSONB DEFAULT '{}',
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE IF NOT EXISTS checkpoints (
                        id SERIAL PRIMARY KEY,
                        tenant_id TEXT DEFAULT '',
                        user_id TEXT DEFAULT '',
                        device_id TEXT DEFAULT '',
                        data JSONB NOT NULL,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE IF NOT EXISTS tool_logs (
                        id SERIAL PRIMARY KEY,
                        tenant_id TEXT DEFAULT '',
                        user_id TEXT DEFAULT '',
                        device_id TEXT DEFAULT '',
                        tool_name TEXT NOT NULL,
                        input TEXT NOT NULL,
                        output TEXT NOT NULL,
                        duration_ms REAL DEFAULT 0,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );

                    -- Performance indexes for tenant-scoped queries
                    CREATE INDEX IF NOT EXISTS idx_pg_messages_tenant_time
                        ON messages(tenant_id, user_id, device_id, created_at);
                    CREATE INDEX IF NOT EXISTS idx_pg_checkpoints_tenant
                        ON checkpoints(tenant_id, user_id, device_id, id DESC);
                    CREATE INDEX IF NOT EXISTS idx_pg_tool_logs_tenant_name
                        ON tool_logs(tenant_id, user_id, device_id, tool_name);
                """)
            self._pg_tables_created = True
        return pool

    # ── Key-Value Store ───────────────────────────────────────────────────

    @require_tenant
    async def save(
        self,
        key: str,
        value: Any,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> None:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO kv_store (tenant_id, user_id, device_id, key, value) VALUES ($1, $2, $3, $4, $5) "
                    "ON CONFLICT (tenant_id, user_id, device_id, key) DO UPDATE SET value = EXCLUDED.value, updated_at = CURRENT_TIMESTAMP",
                    tenant_id,
                    user_id,
                    device_id,
                    key,
                    value,
                )
        else:
            await asyncio.to_thread(
                lambda: self._fb.save(
                    key, value, tenant_id=tenant_id, user_id=user_id, device_id=device_id
                )
            )

    @require_tenant
    async def load(
        self,
        key: str,
        default: Any = None,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> Any:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT value FROM kv_store WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3 AND key = $4",
                    tenant_id,
                    user_id,
                    device_id,
                    key,
                )
                if row:
                    return row["value"]
                return default
        return await asyncio.to_thread(
            lambda: self._fb.load(
                key, default, tenant_id=tenant_id, user_id=user_id, device_id=device_id
            )
        )

    @require_tenant
    async def delete(
        self, key: str, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> None:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                await conn.execute(
                    "DELETE FROM kv_store WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3 AND key = $4",
                    tenant_id,
                    user_id,
                    device_id,
                    key,
                )
        else:
            await asyncio.to_thread(
                lambda: self._fb.delete(
                    key, tenant_id=tenant_id, user_id=user_id, device_id=device_id
                )
            )

    # ── Conversation History ──────────────────────────────────────────────

    @require_tenant
    async def append_message(
        self,
        role: str,
        content: str,
        metadata: dict | None = None,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> int:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                row_id = await conn.fetchval(
                    "INSERT INTO messages (tenant_id, user_id, device_id, role, content, metadata) VALUES ($1, $2, $3, $4, $5, $6) RETURNING id",
                    tenant_id,
                    user_id,
                    device_id,
                    role,
                    content,
                    metadata or {},
                )
                return int(row_id) if row_id else 0
        return await asyncio.to_thread(
            lambda: self._fb.append_message(
                role, content, metadata, tenant_id=tenant_id, user_id=user_id, device_id=device_id
            )
        )

    @require_tenant
    async def get_messages(
        self,
        limit: int = 50,
        offset: int = 0,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> list[dict]:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT id, role, content, metadata, extract(epoch from created_at) as created_at "
                    "FROM messages WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3 "
                    "ORDER BY id DESC LIMIT $4 OFFSET $5",
                    tenant_id,
                    user_id,
                    device_id,
                    limit,
                    offset,
                )
                return [
                    {
                        "id": row["id"],
                        "role": row["role"],
                        "content": row["content"],
                        "metadata": row["metadata"],
                        "created_at": row["created_at"],
                    }
                    for row in reversed(rows)
                ]
        return await asyncio.to_thread(
            lambda: self._fb.get_messages(
                limit, offset, tenant_id=tenant_id, user_id=user_id, device_id=device_id
            )
        )

    @require_tenant
    async def clear_messages(
        self, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> None:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                await conn.execute(
                    "DELETE FROM messages WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3",
                    tenant_id,
                    user_id,
                    device_id,
                )
        else:
            await asyncio.to_thread(
                lambda: self._fb.clear_messages(
                    tenant_id=tenant_id, user_id=user_id, device_id=device_id
                )
            )

    # ── Checkpoints ───────────────────────────────────────────────────────

    @require_tenant
    async def checkpoint(
        self, data: dict, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> int:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                row_id = await conn.fetchval(
                    "INSERT INTO checkpoints (tenant_id, user_id, device_id, data) VALUES ($1, $2, $3, $4) RETURNING id",
                    tenant_id,
                    user_id,
                    device_id,
                    data,
                )
                return int(row_id) if row_id else 0
        return await asyncio.to_thread(
            lambda: self._fb.checkpoint(
                data, tenant_id=tenant_id, user_id=user_id, device_id=device_id
            )
        )

    @require_tenant
    async def latest_checkpoint(
        self, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> dict | None:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT data, extract(epoch from created_at) as created_at "
                    "FROM checkpoints WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3 ORDER BY id DESC LIMIT 1",
                    tenant_id,
                    user_id,
                    device_id,
                )
                if row:
                    return {"data": row["data"], "created_at": row["created_at"]}
                return None
        return await asyncio.to_thread(
            lambda: self._fb.latest_checkpoint(
                tenant_id=tenant_id, user_id=user_id, device_id=device_id
            )
        )

    @require_tenant
    async def list_checkpoints(
        self, limit: int = 10, tenant_id: str = "default", user_id: str = "", device_id: str = ""
    ) -> list[dict]:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT id, data, extract(epoch from created_at) as created_at "
                    "FROM checkpoints WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3 ORDER BY id DESC LIMIT $4",
                    tenant_id,
                    user_id,
                    device_id,
                    limit,
                )
                return [
                    {"id": row["id"], "data": row["data"], "created_at": row["created_at"]}
                    for row in rows
                ]
        return await asyncio.to_thread(
            lambda: self._fb.list_checkpoints(
                limit, tenant_id=tenant_id, user_id=user_id, device_id=device_id
            )
        )

    # ── Tool Logs ─────────────────────────────────────────────────────────

    @require_tenant
    async def log_tool_call(
        self,
        tool_name: str,
        input_data: str,
        output: str,
        duration_ms: float = 0,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> None:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO tool_logs (tenant_id, user_id, device_id, tool_name, input, output, duration_ms) VALUES ($1, $2, $3, $4, $5, $6, $7)",
                    tenant_id,
                    user_id,
                    device_id,
                    tool_name,
                    input_data,
                    output[:5000],
                    duration_ms,
                )
        else:
            await asyncio.to_thread(
                lambda: self._fb.log_tool_call(
                    tool_name,
                    input_data,
                    output,
                    duration_ms,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    device_id=device_id,
                )
            )

    @require_tenant
    async def get_tool_logs(
        self,
        tool_name: str | None = None,
        limit: int = 20,
        tenant_id: str = "default",
        user_id: str = "",
        device_id: str = "",
    ) -> list[dict]:
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                if tool_name:
                    rows = await conn.fetch(
                        "SELECT tool_name, input, output, duration_ms, extract(epoch from created_at) as created_at "
                        "FROM tool_logs WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3 AND tool_name = $4 ORDER BY id DESC LIMIT $5",
                        tenant_id,
                        user_id,
                        device_id,
                        tool_name,
                        limit,
                    )
                else:
                    rows = await conn.fetch(
                        "SELECT tool_name, input, output, duration_ms, extract(epoch from created_at) as created_at "
                        "FROM tool_logs WHERE tenant_id = $1 AND user_id = $2 AND device_id = $3 ORDER BY id DESC LIMIT $4",
                        tenant_id,
                        user_id,
                        device_id,
                        limit,
                    )
                return [
                    {
                        "tool": row["tool_name"],
                        "input": row["input"],
                        "output": row["output"],
                        "duration_ms": row["duration_ms"],
                        "created_at": row["created_at"],
                    }
                    for row in rows
                ]
        return await asyncio.to_thread(
            lambda: self._fb.get_tool_logs(
                tool_name, limit, tenant_id=tenant_id, user_id=user_id, device_id=device_id
            )
        )

    async def close(self) -> None:
        # DBPool handles global connection closure, but we close the fallback
        await asyncio.to_thread(self._fallback.close)

    async def get_stats(self) -> dict:
        """Return storage statistics."""
        pool = await self._ensure_pg_tables()
        if pool:
            async with pool.acquire() as conn:
                kv_count = await conn.fetchval("SELECT COUNT(*) FROM kv_store")
                msg_count = await conn.fetchval("SELECT COUNT(*) FROM messages")
                cp_count = await conn.fetchval("SELECT COUNT(*) FROM checkpoints")
                tool_count = await conn.fetchval("SELECT COUNT(*) FROM tool_logs")
                return {
                    "kv_entries": kv_count,
                    "messages": msg_count,
                    "checkpoints": cp_count,
                    "tool_logs": tool_count,
                }
        return await asyncio.to_thread(lambda: self._fallback.stats)

"""
Tenant Registry — Central metadata database for tenant hierarchy relationships.

Maintains a local SQLite database at ~/.hbllm/tenants.db to map child
workspace tenants to parent developer/org tenants.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)


class TenantRegistry:
    """Manages SQLite-based registry for parent/child tenant mappings."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            db_dir = Path(os.path.expanduser("~/.hbllm"))
            db_dir.mkdir(parents=True, exist_ok=True)
            self.db_path = db_dir / "tenants.db"
        else:
            self.db_path = Path(db_path)

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        return conn

    def _init_db(self) -> None:
        """Create the tenants metadata table if not exists."""
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tenants (
                        id TEXT PRIMARY KEY,
                        parent_id TEXT,
                        name TEXT,
                        created_at REAL DEFAULT (strftime('%s', 'now'))
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tenant_parents (
                        tenant_id TEXT,
                        parent_id TEXT,
                        PRIMARY KEY (tenant_id, parent_id),
                        FOREIGN KEY (tenant_id) REFERENCES tenants(id),
                        FOREIGN KEY (parent_id) REFERENCES tenants(id)
                    )
                    """
                )
                conn.commit()
        except sqlite3.Error as e:
            logger.error("Failed to initialize tenants database: %s", e)

    @staticmethod
    def _all_ancestors_conn(conn: sqlite3.Connection, start_id: str) -> set[str]:
        """Iterative 3-color DFS allowing valid diamond convergence while rejecting true cycles."""
        ancestors: set[str] = set()
        state: dict[str, int] = {}  # 1 = visiting (on active stack), 2 = done
        max_nodes = 1024
        stack: list[tuple[str, int]] = [(start_id, 0)]

        while stack:
            curr, phase = stack.pop()
            if phase == 1:
                state[curr] = 2
                continue
            cur_state = state.get(curr, 0)
            if cur_state == 2:
                continue
            if len(state) >= max_nodes:
                raise ValueError(f"Tenant hierarchy traversal exceeded max_nodes={max_nodes}")
            state[curr] = 1
            stack.append((curr, 1))

            parents: list[str] = []
            row = conn.execute("SELECT parent_id FROM tenants WHERE id = ?", (curr,)).fetchone()
            if row and row[0]:
                parents.append(str(row[0]))
            aux = conn.execute(
                "SELECT parent_id FROM tenant_parents WHERE tenant_id = ?", (curr,)
            ).fetchall()
            parents.extend(str(r[0]) for r in aux if r and r[0])

            for p in parents:
                if p == start_id:
                    ancestors.add(p)
                    continue
                p_state = state.get(p, 0)
                if p_state == 1:
                    raise ValueError(f"Corrupt cyclic tenant hierarchy detected involving '{p}'")
                ancestors.add(p)
                if p_state == 0:
                    stack.append((p, 0))

        return ancestors

    def register_tenant(
        self,
        tenant_id: str,
        parent_id: str | None = None,
        name: str | None = None,
    ) -> None:
        """Register or update a tenant and its optional parent relationship (enforces DAG)."""
        if not tenant_id or not isinstance(tenant_id, str):
            raise ValueError("tenant_id must be a non-empty string")
        if parent_id is not None:
            if not parent_id:
                raise ValueError("parent_id cannot be empty; pass None for root tenant")
            if parent_id == tenant_id:
                raise ValueError(f"Tenant '{tenant_id}' cannot be its own parent")
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if parent_id is not None:
                        parent_row = conn.execute(
                            "SELECT 1 FROM tenants WHERE id = ?", (parent_id,)
                        ).fetchone()
                        if parent_row is None:
                            raise ValueError(
                                f"Parent tenant '{parent_id}' does not exist for '{tenant_id}'"
                            )
                        if tenant_id in self._all_ancestors_conn(conn, parent_id):
                            raise ValueError(
                                f"Cycle rejected: '{tenant_id}' is already an ancestor of '{parent_id}'"
                            )
                    conn.execute(
                        """
                        INSERT INTO tenants (id, parent_id, name)
                        VALUES (?, ?, ?)
                        ON CONFLICT(id) DO UPDATE SET
                            parent_id = COALESCE(?, parent_id),
                            name = COALESCE(?, name)
                        """,
                        (tenant_id, parent_id, name, parent_id, name),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as e:
            logger.error("Failed to register tenant %s: %s", tenant_id, e)
            raise RuntimeError(f"Failed to register tenant '{tenant_id}': {e}") from e

    def register_parent_relationship(self, tenant_id: str, parent_id: str) -> None:
        """Register an auxiliary parent-child relationship (enforces existence and acyclicity)."""
        if not tenant_id or not parent_id:
            raise ValueError("Both tenant_id and parent_id must be non-empty")
        if tenant_id == parent_id:
            raise ValueError(f"Tenant '{tenant_id}' cannot reference itself as parent")
        try:
            with self._connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for tid in (tenant_id, parent_id):
                        if (
                            conn.execute("SELECT 1 FROM tenants WHERE id = ?", (tid,)).fetchone()
                            is None
                        ):
                            raise ValueError(f"Tenant '{tid}' must be registered before linking")
                    if tenant_id in self._all_ancestors_conn(conn, parent_id):
                        raise ValueError(
                            f"Cycle rejected: '{tenant_id}' is already an ancestor of '{parent_id}'"
                        )
                    conn.execute(
                        "INSERT OR IGNORE INTO tenant_parents (tenant_id, parent_id) VALUES (?, ?)",
                        (tenant_id, parent_id),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as e:
            logger.error("Failed to register parent relation %s -> %s: %s", tenant_id, parent_id, e)
            raise RuntimeError(
                f"Failed to register parent relation '{tenant_id}' -> '{parent_id}': {e}"
            ) from e

    def get_parent_id(self, tenant_id: str) -> str | None:
        """Retrieve the parent ID for a given child tenant."""
        try:
            with self._connect() as conn:
                cursor = conn.execute("SELECT parent_id FROM tenants WHERE id = ?", (tenant_id,))
                row = cursor.fetchone()
                return str(row[0]) if row and row[0] is not None else None
        except sqlite3.Error as e:
            logger.error("Failed to look up parent for tenant %s: %s", tenant_id, e)
            raise RuntimeError(f"Failed to look up parent for tenant '{tenant_id}': {e}") from e

    def get_parents(self, tenant_id: str) -> list[str]:
        """Retrieve all registered parents for a given tenant (default + auxiliary)."""
        parents = []
        default_parent = self.get_parent_id(tenant_id)
        if default_parent:
            parents.append(default_parent)

        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    "SELECT parent_id FROM tenant_parents WHERE tenant_id = ?", (tenant_id,)
                )
                parents.extend([str(row[0]) for row in cursor.fetchall()])
        except sqlite3.Error as e:
            logger.error("Failed to query auxiliary parents for %s: %s", tenant_id, e)
            raise RuntimeError(
                f"Failed to query auxiliary parents for tenant '{tenant_id}': {e}"
            ) from e

        return list(dict.fromkeys(parents))

    def get_children_ids(self, parent_id: str) -> list[str]:
        """Retrieve all registered primary and auxiliary child tenant IDs for a parent tenant."""
        children: list[str] = []
        try:
            with self._connect() as conn:
                primary = conn.execute(
                    "SELECT id FROM tenants WHERE parent_id = ?", (parent_id,)
                ).fetchall()
                children.extend(str(row[0]) for row in primary)
                aux = conn.execute(
                    "SELECT tenant_id FROM tenant_parents WHERE parent_id = ?", (parent_id,)
                ).fetchall()
                children.extend(str(row[0]) for row in aux)
        except sqlite3.Error as e:
            logger.error("Failed to look up children for parent tenant %s: %s", parent_id, e)
            return []
        return list(dict.fromkeys(children))


_registry: TenantRegistry | None = None


def get_tenant_registry() -> TenantRegistry:
    """Retrieve the global instance of the TenantRegistry."""
    global _registry
    if _registry is None:
        _registry = TenantRegistry()
    return _registry

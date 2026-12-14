"""
Permission Engine — Mobile-style sandbox scoping for plugins and packages.

Enforces a capability-based permission model where plugins must declare
what they need, users can review and approve, and the engine denies
undeclared access at runtime.

Design principles (modeled after iOS/Android permissions):
    1. Plugins declare required permissions in their manifest.
    2. Users review and approve during installation.
    3. Permissions can be revoked at any time.
    4. Undeclared access is denied by default.
    5. Audit trail logs all permission checks.

Permission scopes mirror ``hbllm.hbpkg.manifest.PermissionScope``.

Architecture::

    Plugin attempts action (e.g., shell command)
        ↓
    PermissionEngine.check("my-plugin", "shell")
        ↓
    Policy lookup: granted? denied? ask-user?
        ↓
    Result: Allow / Deny / Prompt

Usage::

    from hbllm.security.permission_engine import PermissionEngine

    engine = PermissionEngine(data_dir="data")
    await engine.init_db()

    # Grant permissions during installation
    await engine.grant("devops-agent", ["shell", "internet", "read_files"])

    # Runtime check
    if await engine.check("devops-agent", "shell"):
        # Execute shell command
        ...

    # Revoke a permission
    await engine.revoke("devops-agent", "shell")

    # Audit: what does this plugin have access to?
    perms = await engine.list_grants("devops-agent")
"""

from __future__ import annotations

import logging
import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Grant Status
# ═══════════════════════════════════════════════════════════════════════════


class GrantStatus(StrEnum):
    """Status of a permission grant."""

    GRANTED = "granted"  # Explicitly allowed
    DENIED = "denied"  # Explicitly denied
    ASK = "ask"  # Prompt user each time
    UNSET = "unset"  # No policy — depends on default


class DefaultPolicy(StrEnum):
    """Default policy when no explicit grant exists."""

    DENY = "deny"  # Safe default — deny undeclared access
    ALLOW = "allow"  # Permissive — allow unless denied (dev mode)
    ASK = "ask"  # Interactive — prompt user


# ═══════════════════════════════════════════════════════════════════════════
# Permission Grant Record
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PermissionGrant:
    """A single permission grant or denial."""

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    principal: str = ""  # Plugin name or package name
    scope: str = ""  # Permission scope (e.g., "shell", "internet")
    status: GrantStatus = GrantStatus.GRANTED
    granted_by: str = "system"  # Who granted (user, system, auto)
    reason: str = ""
    granted_at: float = field(default_factory=time.time)
    expires_at: float = 0.0  # 0 = never
    tenant_id: str = "default"

    @property
    def is_expired(self) -> bool:
        if self.expires_at == 0:
            return False
        return time.time() >= self.expires_at


@dataclass(frozen=True)
class _CachedGrant:
    """In-memory cached grant carrying its expiry timestamp and status."""

    status: GrantStatus
    expires_at: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Audit Entry
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PermissionAuditEntry:
    """An audit log entry for a permission check."""

    principal: str
    scope: str
    result: str  # "allowed", "denied"
    checked_at: float = field(default_factory=time.time)
    context: str = ""


# ═══════════════════════════════════════════════════════════════════════════
# Permission Engine
# ═══════════════════════════════════════════════════════════════════════════


class PermissionEngine:
    """Enforces capability-based permission scoping for plugins.

    Plugins declare required permissions; users approve/deny them.
    The engine checks every privileged action at runtime.

    Thread-safe for concurrent reads. Write operations (grant/revoke)
    serialize through SQLite transactions.
    """

    def __init__(
        self,
        data_dir: str = "data",
        default_policy: DefaultPolicy = DefaultPolicy.DENY,
    ) -> None:
        self._db_path = Path(data_dir) / "permissions.db"
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._default_policy = default_policy

        # In-memory cache for fast lookups: (tenant_id, principal, scope) -> _CachedGrant
        self._lock = threading.RLock()
        self._cache: dict[tuple[str, str, str], _CachedGrant] = {}
        self._cache_revision: int = -1

        # Audit ring buffer (last 200 checks)
        self._audit: list[PermissionAuditEntry] = []

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._db_path), timeout=5.0, isolation_level=None)

    @staticmethod
    def _configure_conn(conn: sqlite3.Connection, *, write_mode: bool = False) -> None:
        if write_mode:
            try:
                conn.execute("PRAGMA journal_mode=WAL")
            except sqlite3.OperationalError:
                pass
        try:
            conn.execute("PRAGMA busy_timeout=5000")
        except sqlite3.OperationalError:
            pass

    @staticmethod
    def _rollback_safely(conn: sqlite3.Connection) -> None:
        in_tx = getattr(conn, "in_transaction", False)
        if not in_tx:
            return
        rb = getattr(conn, "rollback", None)
        if callable(rb):
            try:
                rb()
            except sqlite3.Error:
                pass

    @staticmethod
    def _close_safely(conn: sqlite3.Connection) -> None:
        cl = getattr(conn, "close", None)
        if callable(cl):
            cl()

    async def init_db(self) -> None:
        """Create the permissions tables."""
        with self._lock:
            conn = self._connect()
            try:
                self._configure_conn(conn, write_mode=True)
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS permission_grants (
                        id TEXT PRIMARY KEY,
                        principal TEXT NOT NULL,
                        scope TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'granted',
                        granted_by TEXT DEFAULT 'system',
                        reason TEXT DEFAULT '',
                        granted_at REAL NOT NULL,
                        expires_at REAL DEFAULT 0,
                        tenant_id TEXT DEFAULT 'default',
                        UNIQUE(principal, scope, tenant_id)
                    )
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_perm_principal
                    ON permission_grants(principal, tenant_id)
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS permission_audit (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        principal TEXT NOT NULL,
                        scope TEXT NOT NULL,
                        result TEXT NOT NULL,
                        checked_at REAL NOT NULL,
                        context TEXT DEFAULT ''
                    )
                """)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS permission_meta (
                        key TEXT PRIMARY KEY,
                        value INTEGER NOT NULL
                    )
                """)
                conn.execute(
                    "INSERT OR IGNORE INTO permission_meta (key, value) VALUES ('revision', 0)"
                )
                conn.commit()
            except BaseException:
                self._rollback_safely(conn)
                raise
            finally:
                self._close_safely(conn)

            # Warm cache atomically after init
            self._warm_cache_sync_locked()
        logger.info("PermissionEngine initialized (policy=%s)", self._default_policy)

    # ── Core API ─────────────────────────────────────────────────────────

    def _evaluate_cached_locked(self, principal: str, scope: str, tenant_id: str) -> bool:
        """Evaluate cached permission without dropping expired entries."""
        cached = self._cache.get((tenant_id, principal, scope))
        if cached is not None:
            if cached.expires_at > 0.0 and time.time() >= cached.expires_at:
                return False
            return cached.status == GrantStatus.GRANTED
        return self._default_policy == DefaultPolicy.ALLOW

    async def check(
        self,
        principal: str,
        scope: str,
        *,
        tenant_id: str = "default",
        context: str = "",
    ) -> bool:
        """Check if a principal has a permission.

        Args:
            principal: Plugin or package name.
            scope: Permission scope to check.
            tenant_id: Tenant scope.
            context: Optional context for audit logging.

        Returns:
            True if the action is allowed.
        """
        with self._lock:
            authority_ok = self._ensure_cache_fresh_locked()
            allowed = (
                self._evaluate_cached_locked(principal, scope, tenant_id) if authority_ok else False
            )

            # Audit
            result = "allowed" if allowed else "denied"
            self._record_audit(principal, scope, result, context)

        if not allowed:
            logger.debug(
                "Permission DENIED: [%s] %s → %s (context=%s)",
                tenant_id,
                principal,
                scope,
                context,
            )

        return allowed

    def is_allowed(self, principal: str, scope: str, *, tenant_id: str = "default") -> bool:
        """Synchronous check synchronized against SQLite authority revision."""
        with self._lock:
            if not self._ensure_cache_fresh_locked():
                return False
            return self._evaluate_cached_locked(principal, scope, tenant_id)

    # ── Grant / Revoke ───────────────────────────────────────────────────

    async def grant(
        self,
        principal: str,
        scopes: list[str],
        *,
        granted_by: str = "user",
        reason: str = "",
        tenant_id: str = "default",
        ttl_seconds: float = 0,
    ) -> int:
        """Grant permissions to a principal.

        Args:
            principal: Plugin or package name.
            scopes: List of permission scopes to grant.
            granted_by: Who is granting (user, system, auto).
            reason: Why the grant was made.
            tenant_id: Tenant scope.
            ttl_seconds: Time-to-live (0 = forever).

        Returns:
            Number of permissions granted.
        """
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(float(ttl_seconds))
            or float(ttl_seconds) < 0.0
        ):
            raise ValueError(f"Invalid ttl_seconds: {ttl_seconds!r}")
        now = time.time()
        expires = now + float(ttl_seconds) if float(ttl_seconds) > 0.0 else 0.0

        count = 0
        staged: list[tuple[tuple[str, str, str], _CachedGrant]] = []
        with self._lock:
            conn = self._connect()
            try:
                self._configure_conn(conn, write_mode=True)
                conn.execute("BEGIN IMMEDIATE")
                prev_rev = self._read_db_revision(conn)
                for scope in scopes:
                    grant_id = str(uuid.uuid4())[:12]
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO permission_grants
                        (id, principal, scope, status, granted_by, reason,
                         granted_at, expires_at, tenant_id)
                        VALUES (?, ?, ?, 'granted', ?, ?, ?, ?, ?)
                        """,
                        (grant_id, principal, scope, granted_by, reason, now, expires, tenant_id),
                    )
                    staged.append(
                        ((tenant_id, principal, scope), _CachedGrant(GrantStatus.GRANTED, expires))
                    )
                    count += 1
                new_rev = self._bump_revision(conn)
                conn.commit()
            except BaseException:
                self._rollback_safely(conn)
                raise
            finally:
                self._close_safely(conn)

            if self._cache_revision >= 0 and self._cache_revision == prev_rev:
                for cache_key, entry in staged:
                    self._cache[cache_key] = entry
                self._cache_revision = new_rev
            else:
                self._warm_cache_sync_locked()

        logger.info(
            "Granted %d permissions to '%s' [tenant=%s]: %s",
            count,
            principal,
            tenant_id,
            scopes,
        )
        return count

    async def deny(
        self,
        principal: str,
        scopes: list[str],
        *,
        reason: str = "",
        tenant_id: str = "default",
    ) -> int:
        """Explicitly deny permissions to a principal."""
        now = time.time()
        count = 0
        staged: list[tuple[tuple[str, str, str], _CachedGrant]] = []

        with self._lock:
            conn = self._connect()
            try:
                self._configure_conn(conn, write_mode=True)
                conn.execute("BEGIN IMMEDIATE")
                prev_rev = self._read_db_revision(conn)
                for scope in scopes:
                    grant_id = str(uuid.uuid4())[:12]
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO permission_grants
                        (id, principal, scope, status, granted_by, reason,
                         granted_at, expires_at, tenant_id)
                        VALUES (?, ?, ?, 'denied', 'user', ?, ?, 0, ?)
                        """,
                        (grant_id, principal, scope, reason, now, tenant_id),
                    )
                    staged.append(
                        ((tenant_id, principal, scope), _CachedGrant(GrantStatus.DENIED, 0.0))
                    )
                    count += 1
                new_rev = self._bump_revision(conn)
                conn.commit()
            except BaseException:
                self._rollback_safely(conn)
                raise
            finally:
                self._close_safely(conn)

            if self._cache_revision >= 0 and self._cache_revision == prev_rev:
                for cache_key, entry in staged:
                    self._cache[cache_key] = entry
                self._cache_revision = new_rev
            else:
                self._warm_cache_sync_locked()

        logger.info(
            "Denied %d permissions for '%s' [tenant=%s]: %s", count, principal, tenant_id, scopes
        )
        return count

    async def revoke(
        self,
        principal: str,
        scope: str,
        *,
        tenant_id: str = "default",
    ) -> bool:
        """Revoke a single permission grant.

        Returns True if the grant was found and removed.
        """
        with self._lock:
            conn = self._connect()
            try:
                self._configure_conn(conn, write_mode=True)
                conn.execute("BEGIN IMMEDIATE")
                prev_rev = self._read_db_revision(conn)
                cursor = conn.execute(
                    """
                    DELETE FROM permission_grants
                    WHERE principal = ? AND scope = ? AND tenant_id = ?
                    """,
                    (principal, scope, tenant_id),
                )
                new_rev = self._bump_revision(conn)
                conn.commit()
                removed = cursor.rowcount > 0
            except BaseException:
                self._rollback_safely(conn)
                raise
            finally:
                self._close_safely(conn)

            if self._cache_revision >= 0 and self._cache_revision == prev_rev:
                self._cache.pop((tenant_id, principal, scope), None)
                self._cache_revision = new_rev
            else:
                self._warm_cache_sync_locked()

        if removed:
            logger.info(
                "Revoked '%s' permission from '%s' [tenant=%s]", scope, principal, tenant_id
            )
        return removed

    async def revoke_all(self, principal: str, *, tenant_id: str = "default") -> int:
        """Revoke all permissions for a principal within a tenant."""
        with self._lock:
            conn = self._connect()
            try:
                self._configure_conn(conn, write_mode=True)
                conn.execute("BEGIN IMMEDIATE")
                prev_rev = self._read_db_revision(conn)
                cursor = conn.execute(
                    "DELETE FROM permission_grants WHERE principal = ? AND tenant_id = ?",
                    (principal, tenant_id),
                )
                new_rev = self._bump_revision(conn)
                conn.commit()
                count = cursor.rowcount
            except BaseException:
                self._rollback_safely(conn)
                raise
            finally:
                self._close_safely(conn)

            if self._cache_revision >= 0 and self._cache_revision == prev_rev:
                self._cache = {
                    k: v
                    for k, v in self._cache.items()
                    if not (k[0] == tenant_id and k[1] == principal)
                }
                self._cache_revision = new_rev
            else:
                self._warm_cache_sync_locked()

        logger.info("Revoked all %d permissions from '%s' [tenant=%s]", count, principal, tenant_id)
        return count

    # ── Introspection ────────────────────────────────────────────────────

    async def list_grants(
        self,
        principal: str,
        *,
        tenant_id: str = "default",
    ) -> list[PermissionGrant]:
        """List all permission grants for a principal."""
        conn = self._connect()
        try:
            self._configure_conn(conn)
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT * FROM permission_grants
                WHERE principal = ? AND tenant_id = ?
                ORDER BY scope
                """,
                (principal, tenant_id),
            ).fetchall()
        finally:
            self._close_safely(conn)

        return [
            PermissionGrant(
                id=row["id"],
                principal=row["principal"],
                scope=row["scope"],
                status=GrantStatus(row["status"]),
                granted_by=row["granted_by"],
                reason=row["reason"],
                granted_at=row["granted_at"],
                expires_at=row["expires_at"],
                tenant_id=row["tenant_id"],
            )
            for row in rows
        ]

    async def list_all_principals(self, *, tenant_id: str = "default") -> list[str]:
        """List all principals with any grants."""
        conn = self._connect()
        try:
            self._configure_conn(conn)
            rows = conn.execute(
                "SELECT DISTINCT principal FROM permission_grants WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchall()
        finally:
            self._close_safely(conn)
        return [row[0] for row in rows]

    def get_audit_log(self, limit: int = 50) -> list[dict[str, Any]]:
        """Get recent permission check audit entries."""
        with self._lock:
            entries = list(self._audit[-limit:])
        return [
            {
                "principal": e.principal,
                "scope": e.scope,
                "result": e.result,
                "checked_at": e.checked_at,
                "context": e.context,
            }
            for e in entries
        ]

    # ── Helpers ──────────────────────────────────────────────────────────

    async def _get_grant(
        self, principal: str, scope: str, tenant_id: str
    ) -> PermissionGrant | None:
        """Look up a specific grant from the database."""
        conn = self._connect()
        try:
            self._configure_conn(conn)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT * FROM permission_grants
                WHERE principal = ? AND scope = ? AND tenant_id = ?
                """,
                (principal, scope, tenant_id),
            ).fetchone()
        finally:
            self._close_safely(conn)

        if row is None:
            return None

        return PermissionGrant(
            id=row["id"],
            principal=row["principal"],
            scope=row["scope"],
            status=GrantStatus(row["status"]),
            granted_by=row["granted_by"],
            reason=row["reason"],
            granted_at=row["granted_at"],
            expires_at=row["expires_at"],
            tenant_id=row["tenant_id"],
        )

    def _read_db_revision(self, conn: sqlite3.Connection) -> int:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS permission_meta (
                key TEXT PRIMARY KEY,
                value INTEGER NOT NULL
            )
            """
        )
        conn.execute("INSERT OR IGNORE INTO permission_meta (key, value) VALUES ('revision', 0)")
        row = conn.execute("SELECT value FROM permission_meta WHERE key = 'revision'").fetchone()
        return int(row[0]) if row is not None else 0

    def _bump_revision(self, conn: sqlite3.Connection) -> int:
        self._read_db_revision(conn)
        conn.execute("UPDATE permission_meta SET value = value + 1 WHERE key = 'revision'")
        row = conn.execute("SELECT value FROM permission_meta WHERE key = 'revision'").fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def _build_cache_from_rows(
        rows: list[tuple[Any, ...]],
    ) -> dict[tuple[str, str, str], _CachedGrant]:
        """Materialize all grant rows including expired ones so expiry never resets to default."""
        rebuilt: dict[tuple[str, str, str], _CachedGrant] = {}
        for tenant_id, principal, scope, status, raw_expires in rows:
            expires_at = float(raw_expires or 0.0)
            rebuilt[(str(tenant_id), str(principal), str(scope))] = _CachedGrant(
                GrantStatus(status), expires_at
            )
        return rebuilt

    def _ensure_cache_fresh_locked(self) -> bool:
        """Refresh local cache atomically if authoritative DB revision differs or meta is absent.

        Returns False (fail-closed) if the permission store exists but is unreadable/corrupt.
        """
        if not self._db_path.exists():
            return True
        conn = self._connect()
        try:
            self._configure_conn(conn)
            conn.execute("BEGIN DEFERRED")
            grants_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='permission_grants'"
            ).fetchone()
            if grants_exists is None:
                self._cache = {}
                self._cache_revision = -1
                conn.commit()
                return True

            meta_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='permission_meta'"
            ).fetchone()
            db_rev: int | None = None
            if meta_exists is not None:
                row = conn.execute(
                    "SELECT value FROM permission_meta WHERE key = 'revision'"
                ).fetchone()
                if row is not None:
                    db_rev = int(row[0])

            if db_rev is None or db_rev != self._cache_revision:
                rows = conn.execute(
                    "SELECT tenant_id, principal, scope, status, expires_at FROM permission_grants"
                ).fetchall()
                conn.commit()
                self._cache = self._build_cache_from_rows(rows)
                self._cache_revision = db_rev if db_rev is not None else -1
            else:
                conn.commit()
            return True
        except (sqlite3.Error, ValueError) as exc:
            self._rollback_safely(conn)
            logger.error("Permission authority read failed (failing closed): %s", exc)
            return False
        finally:
            self._close_safely(conn)

    def _warm_cache_sync_locked(self) -> None:
        """Load all grants (including expired grants) and revision on a single connection."""
        if not self._db_path.exists():
            return
        conn = self._connect()
        try:
            self._configure_conn(conn)
            conn.execute("BEGIN DEFERRED")
            table_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='permission_grants'"
            ).fetchone()
            if table_exists is None:
                self._cache = {}
                self._cache_revision = -1
                conn.commit()
                return
            meta_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='permission_meta'"
            ).fetchone()
            rev = -1
            if meta_exists is not None:
                row = conn.execute(
                    "SELECT value FROM permission_meta WHERE key = 'revision'"
                ).fetchone()
                if row is not None:
                    rev = int(row[0])
            rows = conn.execute(
                "SELECT tenant_id, principal, scope, status, expires_at FROM permission_grants"
            ).fetchall()
            conn.commit()
        except BaseException:
            self._rollback_safely(conn)
            raise
        finally:
            self._close_safely(conn)

        self._cache = self._build_cache_from_rows(rows)
        self._cache_revision = rev
        logger.debug("Warmed permission cache with %d entries (rev=%d)", len(self._cache), rev)

    def _warm_cache_sync(self) -> None:
        with self._lock:
            self._warm_cache_sync_locked()

    def _sync_cache_if_stale(self) -> None:
        with self._lock:
            self._ensure_cache_fresh_locked()

    async def _warm_cache(self) -> None:
        """Load all grants into memory cache."""
        with self._lock:
            self._warm_cache_sync_locked()

    def _record_audit(self, principal: str, scope: str, result: str, context: str) -> None:
        """Record an audit entry (in-memory ring buffer)."""
        self._audit.append(
            PermissionAuditEntry(
                principal=principal,
                scope=scope,
                result=result,
                context=context,
            )
        )
        # Keep last 200
        if len(self._audit) > 200:
            self._audit = self._audit[-200:]

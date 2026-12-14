"""
Kernel Persistence Service — Centralized database pool management.

Provides unified database pool management, profile configuration, and backend
abstraction for SQLite (and future PostgreSQL / libSQL) across all cognitive subsystems.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import aiosqlite

from hbllm.persistence.sqlite_profiles import SQLiteProfile, get_profile, open_connection

logger = logging.getLogger(__name__)


class StorePool:
    """Connection pool container for a named store."""

    def __init__(
        self,
        name: str,
        db_path: str | Path,
        profile: str | SQLiteProfile = "default",
        max_connections: int = 5,
    ) -> None:
        self.name = name
        self.db_path = Path(db_path)
        self.profile = profile
        self.max_connections = max(1, int(max_connections))
        self._connections: list[aiosqlite.Connection] = []
        self._in_use: set[aiosqlite.Connection] = set()
        self._closing: bool = False
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_connections)
            self._semaphore_loop = loop
        return self._semaphore

    def _resolve_profile(self) -> SQLiteProfile:
        return get_profile(self.profile) if isinstance(self.profile, str) else self.profile

    async def _open_configured_connection(self) -> aiosqlite.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self.db_path))
        try:
            conn.row_factory = aiosqlite.Row
            prof = self._resolve_profile()
            await conn.execute(f"PRAGMA journal_mode={prof.journal_mode};")
            await conn.execute(f"PRAGMA synchronous={prof.synchronous};")
            await conn.execute(f"PRAGMA cache_size=-{prof.cache_size_kb};")
            await conn.execute(f"PRAGMA temp_store={prof.temp_store};")
            await conn.execute(f"PRAGMA mmap_size={prof.mmap_size_mb * 1024 * 1024};")
            await conn.execute(f"PRAGMA busy_timeout={prof.busy_timeout_ms};")
            return conn
        except BaseException:
            await conn.close()
            raise

    async def acquire(self) -> aiosqlite.Connection:
        """Acquire or reuse a tuned aiosqlite connection up to max_connections."""
        if self._closing:
            raise RuntimeError(f"StorePool '{self.name}' is closed")
        sem = self._get_semaphore()
        await sem.acquire()
        try:
            if self._closing:
                raise RuntimeError(f"StorePool '{self.name}' is closed")
            while self._connections:
                conn = self._connections.pop()
                try:
                    await conn.execute("SELECT 1")
                except asyncio.CancelledError:
                    try:
                        await conn.close()
                    except Exception as close_err:
                        logger.debug(
                            "[StorePool:%s] Error closing cancelled conn: %s",
                            self.name,
                            close_err,
                        )
                    raise
                except Exception:
                    try:
                        await conn.close()
                    except Exception as close_err:
                        logger.debug(
                            "[StorePool:%s] Error closing stale conn: %s", self.name, close_err
                        )
                    continue
                if self._closing:
                    try:
                        await conn.close()
                    except Exception as close_err:
                        logger.debug(
                            "[StorePool:%s] Error closing drained conn: %s", self.name, close_err
                        )
                    raise RuntimeError(f"StorePool '{self.name}' is closed")
                self._in_use.add(conn)
                return conn
            conn = await self._open_configured_connection()
            if self._closing:
                try:
                    await conn.close()
                except Exception as close_err:
                    logger.debug(
                        "[StorePool:%s] Error closing late-opened conn: %s", self.name, close_err
                    )
                raise RuntimeError(f"StorePool '{self.name}' is closed")
            self._in_use.add(conn)
            return conn
        except BaseException:
            sem.release()
            raise

    async def release(self, conn: aiosqlite.Connection) -> None:
        """Return an owned connection to the pool or close it if excess/dirty."""
        if conn not in self._in_use:
            raise ValueError(
                f"Connection does not belong to active leases of StorePool '{self.name}'"
            )
        self._in_use.discard(conn)
        try:
            if conn.in_transaction:
                await conn.rollback()
            total_open = len(self._connections) + len(self._in_use)
            if not self._closing and total_open < self.max_connections:
                self._connections.append(conn)
            else:
                await conn.close()
        except BaseException:
            try:
                await conn.close()
            except Exception as close_err:
                logger.debug("[StorePool:%s] Error closing released conn: %s", self.name, close_err)
        finally:
            if self._semaphore is not None:
                self._semaphore.release()

    async def close_all(self) -> None:
        """Fence off new acquires and close all idle and in-use connections."""
        self._closing = True
        to_close = [*self._connections, *self._in_use]
        self._connections.clear()
        self._in_use.clear()
        for conn in to_close:
            try:
                await conn.close()
            except Exception as e:
                logger.debug("[StorePool:%s] Error closing conn: %s", self.name, e)


class PersistenceService:
    """
    Kernel-managed Database Service.

    Centralizes store registration, connection pooling, and lifecycle management.
    """

    def __init__(self, data_dir: str | Path = "data", backend: str = "sqlite") -> None:
        self.data_dir = Path(data_dir)
        self.backend = backend
        self._stores: dict[str, StorePool] = {}

    def register_store(
        self,
        name: str,
        db_name: str,
        profile: str = "default",
        max_connections: int = 5,
    ) -> StorePool:
        """Register a named database store during boot."""
        db_path = self.data_dir / db_name
        self.data_dir.mkdir(parents=True, exist_ok=True)

        pool = StorePool(
            name=name,
            db_path=db_path,
            profile=profile,
            max_connections=max_connections,
        )
        self._stores[name] = pool
        logger.info(
            "[PersistenceService] Registered store '%s' at %s (profile=%s)", name, db_path, profile
        )
        return pool

    def get_sync_connection(self, name: str) -> sqlite3.Connection:
        """Get an optimized synchronous SQLite connection for a registered store."""
        pool = self._stores.get(name)
        if pool is None:
            # Fallback for unregistered stores
            db_path = self.data_dir / f"{name}.db"
            return open_connection(db_path, profile=name)

        return open_connection(pool.db_path, profile=pool.profile)

    @asynccontextmanager
    async def acquire_async(self, name: str) -> AsyncGenerator[aiosqlite.Connection, None]:
        """Acquire an async database connection for a registered store."""
        pool = self._stores.get(name)
        if pool is None:
            pool = self.register_store(name, f"{name}.db")

        conn = await pool.acquire()
        try:
            yield conn
        finally:
            await pool.release(conn)

    async def close_all(self) -> None:
        """Close all registered database pools."""
        for pool in self._stores.values():
            await pool.close_all()
        self._stores.clear()
        logger.info("[PersistenceService] All persistence pools closed")

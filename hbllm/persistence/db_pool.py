"""
Database Connection Pool Manager.

Provides asyncpg connection pooling for PostgreSQL.
Falls back to a warning/No-Op mode if `HBLLM_DATABASE_URL` is not set, allowing
local SQLite components to continue functioning as default if preferred.

Per-tenant connection quotas prevent noisy neighbor exhaustion of the shared pool.
"""

import asyncio
import logging
import os
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Any

logger = logging.getLogger(__name__)


def _load_asyncpg() -> tuple[Any | None, Any | None]:
    try:
        import asyncpg  # type: ignore[import-untyped]
        from pgvector.asyncpg import register_vector  # type: ignore[import-untyped]

        return asyncpg, register_vector
    except ImportError:
        return None, None


class DBPool:
    """Singleton asyncpg connection pool manager with per-tenant quotas."""

    _pool: Any | None = None
    _db_url: str | None = None
    _pool_lock: asyncio.Lock | None = None
    _pool_lock_loop: asyncio.AbstractEventLoop | None = None
    _tenant_semaphores: OrderedDict[str, asyncio.Semaphore] | None = None
    _semaphore_refs: dict[str, int] | None = None
    _semaphores_loop: asyncio.AbstractEventLoop | None = None
    _max_per_tenant: int = 5  # Max concurrent connections per tenant
    _max_tenant_semaphores: int = 1000  # LRU cap on tracked tenants

    @classmethod
    def _get_pool_lock(cls) -> asyncio.Lock:
        """Return a single-flight init lock bound to the current running event loop."""
        loop = asyncio.get_running_loop()
        if cls._pool_lock is None or cls._pool_lock_loop is not loop:
            cls._pool_lock = asyncio.Lock()
            cls._pool_lock_loop = loop
        return cls._pool_lock

    @classmethod
    async def get_pool(cls) -> Any | None:
        """Get the connection pool, initializing it once under a single-flight lock."""
        if cls._pool is not None:
            return cls._pool

        async with cls._get_pool_lock():
            if cls._pool is not None:
                return cls._pool

            cls._db_url = os.getenv("HBLLM_DATABASE_URL")
            if not cls._db_url:
                # We don't error out, allowing SQLite fallbacks
                return None

            asyncpg, register_vector = _load_asyncpg()
            if asyncpg is None or register_vector is None:
                logger.warning(
                    "asyncpg or pgvector not installed. PostgreSQL persistence unavailable."
                )
                return None

            cls._max_per_tenant = int(os.getenv("HBLLM_DB_MAX_PER_TENANT", "5"))

            try:

                async def init_connection(conn: Any) -> None:
                    await register_vector(conn)
                    import json

                    await conn.set_type_codec(
                        "json", encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
                    )

                cls._pool = await asyncpg.create_pool(
                    dsn=cls._db_url,
                    min_size=2,
                    max_size=20,
                    init=init_connection,
                    timeout=10.0,
                )
                logger.info(
                    "PostgreSQL connection pool initialized (max_per_tenant=%d).",
                    cls._max_per_tenant,
                )
                return cls._pool
            except Exception as e:
                logger.error(f"Failed to initialize PostgreSQL pool: {e}")
                return None

    @classmethod
    def _ensure_semaphore_maps(cls) -> OrderedDict[str, asyncio.Semaphore]:
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and cls._semaphores_loop is not loop:
            cls._tenant_semaphores = OrderedDict()
            cls._semaphore_refs = {}
            cls._semaphores_loop = loop
        if cls._tenant_semaphores is None:
            cls._tenant_semaphores = OrderedDict()
        if cls._semaphore_refs is None:
            cls._semaphore_refs = {}
        return cls._tenant_semaphores

    @classmethod
    def _evict_idle_semaphores_locked(cls, *, exclude: str | None = None) -> None:
        """Evict least-recently-used idle semaphores without disturbing held/awaited ones."""
        if (
            cls._tenant_semaphores is None
            or len(cls._tenant_semaphores) <= cls._max_tenant_semaphores
        ):
            return
        refs = cls._semaphore_refs or {}
        idle_keys = [
            key
            for key, existing_sem in cls._tenant_semaphores.items()
            if key != exclude and refs.get(key, 0) == 0 and not existing_sem.locked()
        ]
        excess = len(cls._tenant_semaphores) - cls._max_tenant_semaphores
        for key in idle_keys[:excess]:
            cls._tenant_semaphores.pop(key, None)
            refs.pop(key, None)

    @classmethod
    def _get_semaphore(cls, tenant_id: str) -> asyncio.Semaphore:
        """Get or create a semaphore for a tenant without evicting the target entry."""
        sem_map = cls._ensure_semaphore_maps()
        if tenant_id in sem_map:
            sem_map.move_to_end(tenant_id)
            return sem_map[tenant_id]
        sem = asyncio.Semaphore(cls._max_per_tenant)
        sem_map[tenant_id] = sem
        cls._evict_idle_semaphores_locked(exclude=tenant_id)
        return sem

    @classmethod
    def _acquire_semaphore_ref(cls, tenant_id: str) -> asyncio.Semaphore:
        """Reserve a reference on the tenant semaphore before eviction or waiting."""
        sem_map = cls._ensure_semaphore_maps()
        if tenant_id in sem_map:
            sem_map.move_to_end(tenant_id)
            sem = sem_map[tenant_id]
        else:
            sem = asyncio.Semaphore(cls._max_per_tenant)
            sem_map[tenant_id] = sem
        assert cls._semaphore_refs is not None
        cls._semaphore_refs[tenant_id] = cls._semaphore_refs.get(tenant_id, 0) + 1
        cls._evict_idle_semaphores_locked(exclude=tenant_id)
        return sem

    @classmethod
    @asynccontextmanager
    async def acquire(cls, tenant_id: str = "default"):
        """Acquire a pooled connection with per-tenant quota enforcement.

        Usage::

            async with DBPool.acquire(tenant_id="t1") as conn:
                rows = await conn.fetch("SELECT ...")

        Raises:
            asyncio.TimeoutError: If tenant quota is exhausted for 10s.
        """
        pool = await cls.get_pool()
        if pool is None:
            yield None
            return

        sem = cls._acquire_semaphore_ref(tenant_id)
        acquired = False
        try:
            try:
                # Wait up to 10s for a tenant slot
                await asyncio.wait_for(sem.acquire(), timeout=10.0)
                acquired = True
            except (TimeoutError, asyncio.TimeoutError):
                logger.warning(
                    "[DBPool] Tenant %s exceeded max %d concurrent connections",
                    tenant_id,
                    cls._max_per_tenant,
                )
                raise

            async with pool.acquire() as conn:
                yield conn
        finally:
            if acquired:
                sem.release()
            if cls._semaphore_refs is not None:
                remaining = cls._semaphore_refs.get(tenant_id, 0) - 1
                if remaining > 0:
                    cls._semaphore_refs[tenant_id] = remaining
                else:
                    cls._semaphore_refs.pop(tenant_id, None)
                    cls._evict_idle_semaphores_locked()

    @classmethod
    async def close(cls) -> None:
        """Close the connection pool and clear per-tenant semaphores."""
        async with cls._get_pool_lock():
            if cls._pool:
                await cls._pool.close()
                cls._pool = None
            cls._tenant_semaphores = None
            cls._semaphore_refs = None
            cls._semaphores_loop = None
        cls._pool_lock = None
        cls._pool_lock_loop = None
        logger.info("PostgreSQL connection pool closed.")

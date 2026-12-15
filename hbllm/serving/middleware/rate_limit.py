"""
HTTP Rate Limiting Middleware — per-tenant token bucket for API endpoints.

Supports two backends:
  - In-memory (default): fast, single-instance only
  - Redis (multi-replica): cluster-safe sliding window counter

Prevents any single tenant from flooding the API. Uses configurable RPM
and burst limits per tenant.

Skip list:
  - Health check endpoints (/health, /health/live, /health/ready)
  - Metrics endpoints (/metrics, /routing/stats)
  - CORS preflight (OPTIONS)
  - Static file paths (/admin/static)
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

logger = logging.getLogger(__name__)

# Paths exempt from rate limiting
_EXEMPT_PATHS = frozenset(
    {
        "/health",
        "/health/live",
        "/health/ready",
        "/metrics",
        "/routing/stats",
        "/docs",
        "/openapi.json",
    }
)

_EXEMPT_PREFIXES = (
    "/admin/static",
    "/studio/",
)


# ── Rate Limit Backend Protocol ──────────────────────────────────────────────


class RateLimitBackend(Protocol):
    """Protocol for pluggable rate limiting backends."""

    def try_consume(self, tenant_id: str, rpm: float, burst: float) -> bool:
        """Try to consume one token. Returns True if allowed."""
        ...

    @property
    def retry_after(self) -> float:
        """Seconds until next token is available (after a failed consume)."""
        ...


# ── In-Memory Backend (Single Instance) ──────────────────────────────────────


class _TenantBucket:
    """Token bucket for a single tenant."""

    __slots__ = ("tokens", "last_refill", "rpm", "burst")

    def __init__(self, rpm: float, burst: float) -> None:
        self.rpm = rpm
        self.burst = burst
        self.tokens = burst
        self.last_refill = time.monotonic()

    def try_consume(self) -> bool:
        """Try to consume one token. Returns True if allowed."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        # Refill: rpm/60 tokens per second
        self.tokens = min(self.burst, self.tokens + elapsed * (self.rpm / 60.0))
        self.last_refill = now

        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False

    @property
    def retry_after(self) -> float:
        """Seconds until one token is available."""
        if self.tokens >= 1.0:
            return 0.0
        deficit = 1.0 - self.tokens
        return deficit / (self.rpm / 60.0)


class InMemoryRateLimitBackend:
    """In-memory token bucket backend. Fast but single-instance only."""

    def __init__(self) -> None:
        self._buckets: dict[str, _TenantBucket] = {}
        self._last_retry_after: float = 0.0
        self._lock = threading.Lock()

    def try_consume(self, tenant_id: str, rpm: float, burst: float) -> bool:
        with self._lock:
            if tenant_id not in self._buckets:
                self._buckets[tenant_id] = _TenantBucket(rpm=rpm, burst=burst)
            bucket = self._buckets[tenant_id]
            bucket.rpm = rpm
            bucket.burst = burst
            result = bucket.try_consume()
            if not result:
                self._last_retry_after = bucket.retry_after
            return result

    @property
    def retry_after(self) -> float:
        return self._last_retry_after


# ── Redis Backend (Multi-Replica) ────────────────────────────────────────────

_REDIS_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local rpm = tonumber(ARGV[2])
local burst = tonumber(ARGV[3])
local ttl_sec = tonumber(ARGV[4])
local rate = rpm / 60.0

local data = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(data[1])
local last_ts = tonumber(data[2])

if tokens == nil or last_ts == nil then
    tokens = burst
    last_ts = now
else
    local elapsed = math.max(0, now - last_ts)
    tokens = math.min(burst, tokens + elapsed * rate)
    last_ts = now
end

if tokens >= 1.0 then
    tokens = tokens - 1.0
    redis.call('HMSET', key, 'tokens', tostring(tokens), 'ts', tostring(last_ts))
    redis.call('EXPIRE', key, ttl_sec)
    return {1, 0}
end

redis.call('HMSET', key, 'tokens', tostring(tokens), 'ts', tostring(last_ts))
redis.call('EXPIRE', key, ttl_sec)
local retry_ms = math.ceil(((1.0 - tokens) / rate) * 1000.0)
return {0, math.max(1, retry_ms)}
"""


class RedisRateLimitBackend:
    """Redis-backed atomic token-bucket rate limiter with explicit failure policy."""

    def __init__(
        self,
        redis_url: str,
        *,
        failure_policy: Literal["fail_closed", "degraded_local"] = "fail_closed",
        degraded_scale: float = 0.5,
    ) -> None:
        if failure_policy not in {"fail_closed", "degraded_local"}:
            raise ValueError(f"Unsupported rate-limit failure_policy: {failure_policy!r}")
        if (
            isinstance(degraded_scale, bool)
            or not isinstance(degraded_scale, (int, float))
            or not math.isfinite(float(degraded_scale))
            or not (0.0 < float(degraded_scale) <= 1.0)
        ):
            raise ValueError(f"degraded_scale must be in (0, 1], got {degraded_scale!r}")
        self._redis_url = redis_url
        self._redis: Any = None
        self._failure_policy: Literal["fail_closed", "degraded_local"] = failure_policy
        self._degraded_scale = float(degraded_scale)
        self._degraded_backend = InMemoryRateLimitBackend()
        self._last_retry_after: float = 1.0

    def _get_redis(self) -> Any:
        """Lazy-initialize Redis connection."""
        if self._redis is None:
            try:
                import redis as redis_lib

                self._redis = redis_lib.from_url(self._redis_url, decode_responses=True)
            except Exception as e:
                logger.error("[RateLimit] Failed to connect to Redis: %s", e)
                raise
        return self._redis

    def try_consume(self, tenant_id: str, rpm: float, burst: float) -> bool:
        """Atomically consume one token with sustained RPM refill and burst ceiling."""
        if not math.isfinite(rpm) or not math.isfinite(burst) or rpm <= 0.0 or burst < 1.0:
            self._last_retry_after = 60.0
            return False
        try:
            r = self._get_redis()
            key = f"rl:tb:{tenant_id}"
            ttl_sec = max(60, int(math.ceil((burst / (rpm / 60.0)) * 2.0)))
            raw_res = r.eval(_REDIS_TOKEN_BUCKET_LUA, 1, key, time.time(), rpm, burst, ttl_sec)
            allowed = int(raw_res[0]) == 1
            retry_ms = int(raw_res[1])
            self._last_retry_after = 0.0 if allowed else max(0.001, retry_ms / 1000.0)
            return allowed
        except Exception as e:
            logger.error("[RateLimit] Redis backend error (policy=%s): %s", self._failure_policy, e)
            if self._failure_policy == "degraded_local":
                scaled_rpm = max(1.0, rpm * self._degraded_scale)
                scaled_burst = max(1.0, burst * self._degraded_scale)
                ok = self._degraded_backend.try_consume(tenant_id, scaled_rpm, scaled_burst)
                self._last_retry_after = (
                    max(1.0, self._degraded_backend.retry_after) if not ok else 0.0
                )
                return ok
            self._last_retry_after = 5.0
            return False

    @property
    def retry_after(self) -> float:
        return self._last_retry_after


# ── Backend Factory ──────────────────────────────────────────────────────────


def _create_backend(
    redis_url: str | None = None,
    *,
    failure_policy: Literal["fail_closed", "degraded_local"] = "fail_closed",
) -> InMemoryRateLimitBackend | RedisRateLimitBackend:
    """Create the appropriate rate limit backend."""
    url = redis_url or os.environ.get("HBLLM_REDIS_URL", "")
    bus_backend = os.environ.get("HBLLM_BUS_BACKEND", "")

    if url and (bus_backend == "redis" or redis_url is not None):
        backend = RedisRateLimitBackend(url, failure_policy=failure_policy)
        try:
            backend._get_redis()
            logger.info("[RateLimit] Using Redis backend at %s", url.split("@")[-1])
        except Exception as e:
            logger.warning(
                "[RateLimit] Redis initially unavailable (%s); policy=%s active",
                e,
                failure_policy,
            )
        return backend

    logger.info("[RateLimit] Using in-memory backend (single-instance)")
    return InMemoryRateLimitBackend()


# ── Middleware ───────────────────────────────────────────────────────────────


class HTTPRateLimitMiddleware(BaseHTTPMiddleware):
    """Per-tenant rate limiting middleware for FastAPI.

    Uses a token bucket algorithm with configurable RPM and burst multiplier.
    Tenant ID is read from ``request.state.tenant_id`` (set by JWTAuthMiddleware).

    Returns 429 Too Many Requests with Retry-After header when exceeded.

    Supports both in-memory (single-instance) and Redis (multi-replica) backends.
    The backend is selected automatically based on environment configuration.
    """

    def __init__(
        self,
        app: Any,
        default_rpm: float = 60.0,
        burst_multiplier: float = 1.5,
        tenant_limits: dict[str, float] | None = None,
        redis_url: str | None = None,
        failure_policy: Literal["fail_closed", "degraded_local"] = "fail_closed",
    ) -> None:
        """
        Args:
            app: The ASGI application.
            default_rpm: Default requests per minute per tenant.
            burst_multiplier: Burst allowance multiplier over RPM.
            tenant_limits: Optional per-tenant RPM overrides.
            redis_url: Optional Redis URL for multi-replica rate limiting.
            failure_policy: Behavior when Redis backend errors ('fail_closed' or 'degraded_local').
        """
        super().__init__(app)
        self.default_rpm = default_rpm
        self.burst_multiplier = burst_multiplier
        self.tenant_limits = tenant_limits or {}
        self._backend = _create_backend(redis_url, failure_policy=failure_policy)

        # Keep legacy _buckets reference for test backward compatibility
        if isinstance(self._backend, InMemoryRateLimitBackend):
            self._buckets = self._backend._buckets

    def _get_rpm(self, tenant_id: str) -> float:
        """Get the RPM limit for a tenant."""
        return self.tenant_limits.get(tenant_id, self.default_rpm)

    def _get_bucket(self, tenant_id: str) -> _TenantBucket:
        """Get or create a bucket for a tenant (backward compatibility).

        Only works with the in-memory backend. Used by existing tests.
        """
        if isinstance(self._backend, InMemoryRateLimitBackend):
            rpm = self._get_rpm(tenant_id)
            burst = rpm * self.burst_multiplier
            # Trigger bucket creation via try_consume if needed
            if tenant_id not in self._backend._buckets:
                self._backend._buckets[tenant_id] = _TenantBucket(rpm=rpm, burst=burst)
            return self._backend._buckets[tenant_id]
        raise RuntimeError("_get_bucket() is only available with the in-memory backend")

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Skip exempt paths
        path = request.url.path
        if (
            request.method == "OPTIONS"
            or path in _EXEMPT_PATHS
            or path.startswith(_EXEMPT_PREFIXES)
        ):
            return await call_next(request)

        # Get tenant ID (set by JWTAuthMiddleware upstream)
        tenant_id = getattr(request.state, "tenant_id", None)
        if not tenant_id:
            # No tenant context yet — let auth middleware handle it
            return await call_next(request)

        # System tenant is exempt
        if tenant_id == "system":
            return await call_next(request)

        rpm = self._get_rpm(tenant_id)
        burst = rpm * self.burst_multiplier

        if not self._backend.try_consume(tenant_id, rpm, burst):
            retry_after = max(1, int(self._backend.retry_after))
            logger.warning(
                "[RateLimit] Tenant %s exceeded %d RPM (retry_after=%ds)",
                tenant_id,
                int(rpm),
                retry_after,
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "RATE_LIMITED",
                        "message": f"Rate limit exceeded. Retry after {retry_after}s.",
                    }
                },
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)

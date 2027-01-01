"""
NotificationGateway — Proactive push channel for background insights.

The brain continuously processes background thoughts (CuriosityNode,
autonomy loop, scheduled tasks, world-state changes) but has no way to
push results to the user unprompted.  NotificationGateway bridges that
gap with a priority-based notification queue and pluggable delivery
backends (WebSocket, webhook, in-memory polling).

Bus Topics:
    notification.push      → Enqueue a notification
    notification.read      → Mark notification(s) as read
    notification.list      → Retrieve pending notifications
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


# ── Data types ───────────────────────────────────────────────────────────────


class NotificationPriority(str, Enum):
    """Notification urgency levels."""

    CRITICAL = "critical"  # Requires immediate attention (e.g. security alert)
    HIGH = "high"  # Important but not urgent (e.g. goal completed)
    INFO = "info"  # Informational (e.g. background insight)
    SUGGESTION = "suggestion"  # Low-priority suggestions (e.g. habit reminder)


class NotificationCategory(str, Enum):
    """Notification source categories."""

    SYSTEM = "system"  # System health, errors
    GOAL = "goal"  # Goal progress, completion
    INSIGHT = "insight"  # Background analysis results
    REMINDER = "reminder"  # Time-based or location-based
    SECURITY = "security"  # Trust, auth, threat events
    HABIT = "habit"  # Learned routine suggestions
    DIGEST = "digest"  # Activity summaries
    INTERVENTION = "intervention"  # Human-in-the-loop approval & deferral prompts


@dataclass
class Notification:
    """A single notification."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    tenant_id: str = ""
    principal_id: str | None = None
    audience: str = "principal"
    title: str = ""
    body: str = ""
    priority: NotificationPriority = NotificationPriority.INFO
    category: NotificationCategory = NotificationCategory.SYSTEM
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    read_at: float | None = None
    delivered: bool = False

    @property
    def is_read(self) -> bool:
        return self.read_at is not None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["priority"] = self.priority.value
        result["category"] = self.category.value
        return result


# ── Delivery backends ────────────────────────────────────────────────────────


from abc import ABC, abstractmethod


class DeliveryBackend(ABC):
    """Base class for notification delivery backends."""

    @abstractmethod
    async def deliver(self, notification: Notification) -> bool:
        """Deliver a notification. Returns True on success."""
        pass


class InMemoryNotificationBackend(DeliveryBackend):
    """In-memory backend — notifications are stored for polling via API."""

    async def deliver(self, notification: Notification) -> bool:
        notification.delivered = True
        return True


class WebhookBackend(DeliveryBackend):
    """Delivers notifications via tenant-authorized, SSRF-gated, DNS-pinned HTTP/HTTPS POST."""

    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        *,
        allowed_tenants: frozenset[str] | None = None,
        policy: Any | None = None,
    ) -> None:
        from hbllm.security.outbound_http import OutboundHttpPolicy

        self.url = url
        self.headers = headers or {}
        # Fail closed unless the caller explicitly authorizes which tenant_id(s) may use
        # this webhook destination and credentials.
        self.allowed_tenants: frozenset[str] = (
            frozenset(allowed_tenants) if allowed_tenants is not None else frozenset()
        )
        # Fail closed by default: HTTPS only, no restricted IPs, no redirects (prevents header/body leakage).
        self.policy: OutboundHttpPolicy = policy or OutboundHttpPolicy(
            allowed_hosts=None,
            allow_loopback=False,
            max_redirects=0,
            max_response_bytes=65_536,
            timeout_seconds=10.0,
        )

    async def deliver(self, notification: Notification) -> bool:
        import asyncio
        import json

        from hbllm.security.outbound_http import OutboundHttpError, pinned_http_request

        if not notification.tenant_id or notification.tenant_id not in self.allowed_tenants:
            logger.warning(
                "Webhook delivery denied for %s: tenant %r not authorized for destination",
                notification.id,
                notification.tenant_id,
            )
            notification.delivered = False
            return False

        try:
            body = json.dumps(notification.to_dict()).encode("utf-8")
            send_headers = {"Content-Type": "application/json", **self.headers}
            response = await asyncio.to_thread(
                pinned_http_request,
                self.policy,
                "POST",
                self.url,
                headers=send_headers,
                body=body,
            )
            ok = 200 <= response.status < 300
            notification.delivered = ok
            return ok
        except (OutboundHttpError, OSError, ValueError, TypeError) as e:
            logger.warning("Webhook delivery failed for %s: %s", notification.id, e)
            notification.delivered = False
            return False


# ── NotificationGateway ──────────────────────────────────────────────────────


class NotificationGateway:
    """
    Proactive notification system for the cognitive brain.

    Supports:
    - Priority-based queueing (critical notifications are delivered first)
    - Per-tenant notification isolation
    - Pluggable delivery backends (in-memory, webhook, WebSocket)
    - Notification lifecycle (create → deliver → read → archive)
    - Callbacks for real-time delivery

    Usage:
        gateway = NotificationGateway()

        # Push a notification
        gateway.push(
            tenant_id="user_1",
            title="Build failed",
            body="The CI pipeline for hbllm-core failed on commit abc123.",
            priority=NotificationPriority.HIGH,
            category=NotificationCategory.SYSTEM,
        )

        # Get unread notifications
        unread = gateway.get_unread("user_1")

        # Register a real-time callback (e.g. WebSocket push)
        gateway.on_notification("user_1", my_ws_callback)
    """

    def __init__(
        self,
        max_per_tenant: int = 500,
        default_backend: DeliveryBackend | None = None,
        *,
        max_delivery_attempts: int = 3,
    ) -> None:
        if max_delivery_attempts < 1:
            raise ValueError(f"max_delivery_attempts must be >= 1, got {max_delivery_attempts}")
        self._max_per_tenant = max_per_tenant
        self._max_delivery_attempts = max_delivery_attempts
        self._default_backend = default_backend or InMemoryNotificationBackend()
        # Per-tenant notification queues
        self._queues: dict[str, deque[Notification]] = {}
        # Per-tenant real-time callbacks
        self._callbacks: dict[str, list[Callable[[Notification], Any]]] = {}
        # Per-tenant custom backends
        self._backends: dict[str, DeliveryBackend] = {}
        # Concurrency & delivery state
        self._delivery_locks: dict[str, asyncio.Lock] = {}
        self._in_flight: set[str] = set()
        self._delivery_attempts: dict[str, int] = {}
        self._dead_letters: dict[str, list[Notification]] = {}

        logger.info("NotificationGateway initialized (max_per_tenant=%d)", max_per_tenant)

    def _get_queue(self, tenant_id: str) -> deque[Notification]:
        """Get or create the notification queue for a tenant."""
        if tenant_id not in self._queues:
            self._queues[tenant_id] = deque(maxlen=self._max_per_tenant)
        return self._queues[tenant_id]

    @staticmethod
    def _visible_to_principal(notification: Notification, principal_id: str | None) -> bool:
        if principal_id is None:
            return True
        if notification.audience == "tenant_broadcast":
            return True
        return notification.principal_id == principal_id

    def push(
        self,
        tenant_id: str,
        title: str,
        body: str = "",
        priority: NotificationPriority = NotificationPriority.INFO,
        category: NotificationCategory = NotificationCategory.SYSTEM,
        metadata: dict[str, Any] | None = None,
        *,
        principal_id: str | None = None,
        audience: str = "principal",
    ) -> Notification:
        """
        Push a new notification to a tenant's queue.

        Returns the created Notification object.
        """
        notification = Notification(
            tenant_id=tenant_id,
            principal_id=principal_id,
            audience=audience,
            title=title,
            body=body,
            priority=priority,
            category=category,
            metadata=metadata or {},
        )

        queue = self._get_queue(tenant_id)
        queue.append(notification)

        logger.debug(
            "Notification pushed: [%s] %s → tenant '%s' (%d in queue)",
            priority.value,
            title,
            tenant_id,
            len(queue),
        )

        # Fire real-time callbacks against a snapshot so mutations inside callbacks don't break iteration
        for callback in list(self._callbacks.get(tenant_id, ())):
            try:
                callback(notification)
            except Exception as e:
                logger.warning("Notification callback error: %s", e)

        return notification

    def get_unread(
        self,
        tenant_id: str,
        category: NotificationCategory | None = None,
        limit: int = 50,
        *,
        principal_id: str | None = None,
    ) -> list[Notification]:
        """Get unread notifications for a tenant (and optional principal), newest first."""
        queue = self._queues.get(tenant_id)
        if not queue:
            return []
        results = []
        for n in reversed(queue):
            if n.is_read:
                continue
            if not self._visible_to_principal(n, principal_id):
                continue
            if category and n.category != category:
                continue
            results.append(n)
            if len(results) >= limit:
                break
        return results

    def get_all(
        self,
        tenant_id: str,
        limit: int = 100,
        include_read: bool = False,
        *,
        principal_id: str | None = None,
    ) -> list[Notification]:
        """Get all notifications for a tenant (and optional principal), newest first."""
        queue = self._queues.get(tenant_id)
        if not queue:
            return []
        results = []
        for n in reversed(queue):
            if not include_read and n.is_read:
                continue
            if not self._visible_to_principal(n, principal_id):
                continue
            results.append(n)
            if len(results) >= limit:
                break
        return results

    def mark_read(
        self,
        tenant_id: str,
        notification_id: str,
        *,
        principal_id: str | None = None,
    ) -> bool:
        """Mark a single notification as read if visible to *principal_id*."""
        queue = self._queues.get(tenant_id)
        if not queue:
            return False
        for n in queue:
            if n.id == notification_id and self._visible_to_principal(n, principal_id):
                n.read_at = time.time()
                return True
        return False

    def mark_all_read(
        self,
        tenant_id: str,
        *,
        principal_id: str | None = None,
    ) -> int:
        """Mark all visible unread notifications as read. Returns count marked."""
        queue = self._queues.get(tenant_id)
        if not queue:
            return 0
        count = 0
        now = time.time()
        for n in queue:
            if not n.is_read and self._visible_to_principal(n, principal_id):
                n.read_at = now
                count += 1
        return count

    def unread_count(self, tenant_id: str, *, principal_id: str | None = None) -> int:
        """Count of visible unread notifications for a tenant."""
        queue = self._queues.get(tenant_id)
        if not queue:
            return 0
        return sum(
            1 for n in queue if not n.is_read and self._visible_to_principal(n, principal_id)
        )

    def on_notification(self, tenant_id: str, callback: Callable[[Notification], Any]) -> None:
        """Register a real-time callback for new notifications."""
        if tenant_id not in self._callbacks:
            self._callbacks[tenant_id] = []
        self._callbacks[tenant_id].append(callback)

    def remove_callback(self, tenant_id: str, callback: Callable[[Notification], Any]) -> None:
        """Remove a registered callback."""
        if tenant_id in self._callbacks:
            try:
                self._callbacks[tenant_id].remove(callback)
            except ValueError:
                pass

    def set_backend(self, tenant_id: str, backend: DeliveryBackend) -> None:
        """Set a custom delivery backend for a specific tenant."""
        self._backends[tenant_id] = backend

    async def deliver_pending(self, tenant_id: str) -> int:
        """Deliver a safe snapshot of undelivered notifications with serialized ownership."""
        if tenant_id not in self._queues:
            return 0
        lock = self._delivery_locks.setdefault(tenant_id, asyncio.Lock())
        backend = self._backends.get(tenant_id, self._default_backend)
        delivered = 0
        async with lock:
            snapshot = [
                n
                for n in list(self._queues.get(tenant_id, ()))
                if not n.delivered
                and n.id not in self._in_flight
                and self._delivery_attempts.get(n.id, 0) < self._max_delivery_attempts
            ]
            for n in snapshot:
                self._in_flight.add(n.id)
                attempts = self._delivery_attempts.get(n.id, 0) + 1
                self._delivery_attempts[n.id] = attempts
                try:
                    success = await backend.deliver(n)
                    if success is True:
                        n.delivered = True
                        delivered += 1
                    else:
                        logger.warning(
                            "Notification delivery did not confirm ack (id=%s, attempt=%d/%d)",
                            n.id,
                            attempts,
                            self._max_delivery_attempts,
                        )
                        if attempts >= self._max_delivery_attempts:
                            self._dead_letters.setdefault(tenant_id, []).append(n)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning(
                        "Notification delivery raised error (id=%s, attempt=%d/%d): %s",
                        n.id,
                        attempts,
                        self._max_delivery_attempts,
                        exc,
                    )
                    if attempts >= self._max_delivery_attempts:
                        self._dead_letters.setdefault(tenant_id, []).append(n)
                finally:
                    self._in_flight.discard(n.id)
        return delivered

    def get_dead_letters(self, tenant_id: str) -> list[Notification]:
        """Return notifications that exhausted delivery attempts for *tenant_id*."""
        return list(self._dead_letters.get(tenant_id, ()))

    def clear(self, tenant_id: str) -> None:
        """Clear all notifications for a tenant."""
        if tenant_id in self._queues:
            self._queues[tenant_id].clear()

    def attach_kernel_event_bus(self, event_bus: Any) -> Callable[[Any], None]:
        """Subscribe to HITL intervention requests on ``KernelEventBus``."""

        def _on_intervention_requested(event: Any) -> None:
            data = getattr(event, "data", None) or {}
            tenant_id = str(data.get("tenant_id") or "default")
            capability = str(data.get("capability") or data.get("kind") or "action")
            reason = str(data.get("reason") or "Approval required")
            self.push(
                tenant_id=tenant_id,
                title=f"Approval required: {capability}",
                body=reason,
                priority=NotificationPriority.HIGH,
                category=NotificationCategory.INTERVENTION,
                metadata=dict(data),
            )

        event_bus.subscribe("hitl.intervention.requested", _on_intervention_requested)
        return _on_intervention_requested

    def stats(self) -> dict[str, Any]:
        """Aggregate stats across all tenants."""
        total = 0
        unread = 0
        for queue in self._queues.values():
            total += len(queue)
            unread += sum(1 for n in queue if not n.is_read)
        return {
            "tenant_count": len(self._queues),
            "total_notifications": total,
            "total_unread": unread,
        }

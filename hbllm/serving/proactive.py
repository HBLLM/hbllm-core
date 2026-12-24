"""
ProactiveProcessor — bridge between autonomy actions and user-facing output.

When the AutonomyCore generates a cognitive action (proactive reminder,
anomaly detection, background insight, goal progress), this processor
routes it through the CognitivePipeline for LLM enrichment and delivers
the result via NotificationGateway + real-time push channels (SSE/WS).

Bus Topics:
    cognitive.process       → Subscribed (from AutonomyCore)
    proactive.output        → Published (enriched result for delivery)
    notification.push       → Published (queued for NotificationGateway)
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from hbllm.network.bus import MessageBus, Subscription
from hbllm.network.messages import Message, MessageType
from hbllm.security.tenant_guard import TenantContext
from hbllm.serving.notifications import (
    NotificationCategory,
    NotificationGateway,
    NotificationPriority,
)

logger = logging.getLogger(__name__)


# ── Category Mapping ─────────────────────────────────────────────────────────

_CATEGORY_MAP: dict[str, NotificationCategory] = {
    "user_action": NotificationCategory.SYSTEM,
    "sensor": NotificationCategory.SYSTEM,
    "system_alert": NotificationCategory.SYSTEM,
    "device_change": NotificationCategory.SYSTEM,
    "background": NotificationCategory.INSIGHT,
    "internal": NotificationCategory.INSIGHT,
    "reminder": NotificationCategory.REMINDER,
    "goal_progress": NotificationCategory.GOAL,
    "routine": NotificationCategory.HABIT,
    "security": NotificationCategory.SECURITY,
    "digest": NotificationCategory.DIGEST,
}

_PRIORITY_MAP: dict[str, NotificationPriority] = {
    "tier3_heavy_reasoning": NotificationPriority.HIGH,
    "tier2_fast_router": NotificationPriority.INFO,
    "tier1_reflex": NotificationPriority.SUGGESTION,
}


# ── SSE Channel ──────────────────────────────────────────────────────────────


@dataclass
class ProactiveEvent:
    """A proactive output event ready for delivery."""

    tenant_id: str
    title: str
    body: str
    priority: NotificationPriority = NotificationPriority.INFO
    category: NotificationCategory = NotificationCategory.INSIGHT
    source_event_id: str = ""
    correlation_id: str = ""
    principal_id: str | None = None
    audience: str = "principal"
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "principal_id": self.principal_id,
            "audience": self.audience,
            "title": self.title,
            "body": self.body,
            "priority": self.priority.value,
            "category": self.category.value,
            "source_event_id": self.source_event_id,
            "correlation_id": self.correlation_id,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


class SSEChannel:
    """Server-Sent Events channel for real-time proactive push.

    Each subscribed client receives its own bounded ``asyncio.Queue`` fan-out
    scoped to ``(tenant_id, principal_id)`` so disconnect or slow consumption
    never disrupts peers and private events never leak across principals.
    """

    def __init__(self, max_queue_size: int = 100) -> None:
        self._queues: dict[str, asyncio.Queue[ProactiveEvent]] = {}
        self._subscribers: dict[
            str, dict[str, tuple[str | None, asyncio.Queue[ProactiveEvent]]]
        ] = {}
        self._max_queue_size = max_queue_size

    @staticmethod
    def _audience_matches(sub_principal_id: str | None, event: ProactiveEvent) -> bool:
        if event.audience == "tenant_broadcast":
            return True
        if event.principal_id is not None:
            return sub_principal_id == event.principal_id
        return sub_principal_id is None

    def subscribe(
        self, tenant_id: str, *, principal_id: str | None = None
    ) -> tuple[str, asyncio.Queue[ProactiveEvent]]:
        """Register an owned per-connection queue for ``(tenant_id, principal_id)``."""
        sub_id = uuid.uuid4().hex
        queue: asyncio.Queue[ProactiveEvent] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers.setdefault(tenant_id, {})[sub_id] = (principal_id, queue)
        return sub_id, queue

    def unsubscribe(self, tenant_id: str, subscriber_id: str) -> None:
        """Remove ONLY *subscriber_id* without disrupting sibling subscribers."""
        subs = self._subscribers.get(tenant_id)
        if not subs:
            return
        subs.pop(subscriber_id, None)
        if not subs:
            self._subscribers.pop(tenant_id, None)

    def get_queue(self, tenant_id: str) -> asyncio.Queue[ProactiveEvent]:
        """Get or create the legacy per-tenant SSE queue."""
        if tenant_id not in self._queues:
            self._queues[tenant_id] = asyncio.Queue(maxsize=self._max_queue_size)
        return self._queues[tenant_id]

    async def push(self, event: ProactiveEvent) -> bool:
        """Fan out *event* to authorized per-subscriber queues for ``event.tenant_id``."""
        subs = self._subscribers.get(event.tenant_id)
        if subs:
            delivered_any = False
            for sub_id, (sub_principal_id, q) in list(subs.items()):
                if not self._audience_matches(sub_principal_id, event):
                    continue
                try:
                    q.put_nowait(event)
                    delivered_any = True
                except asyncio.QueueFull:
                    logger.warning(
                        "SSE subscriber queue full for tenant '%s' (sub=%s, category=%s, source=%s)",
                        event.tenant_id,
                        sub_id,
                        event.category.value,
                        event.source_event_id,
                    )
            legacy_q = self._queues.get(event.tenant_id)
            if legacy_q is not None and (
                event.audience == "tenant_broadcast" or event.principal_id is None
            ):
                try:
                    legacy_q.put_nowait(event)
                except asyncio.QueueFull:
                    pass
            return delivered_any

        if event.principal_id is not None and event.audience != "tenant_broadcast":
            return False
        queue = self.get_queue(event.tenant_id)
        try:
            queue.put_nowait(event)
            return True
        except asyncio.QueueFull:
            logger.warning(
                "SSE queue full for tenant '%s' (category=%s, source=%s)",
                event.tenant_id,
                event.category.value,
                event.source_event_id,
            )
            return False

    async def stream(
        self, tenant_id: str, *, principal_id: str | None = None
    ) -> AsyncIterator[ProactiveEvent]:
        """Async iterator with per-subscriber queue ownership."""
        sub_id, queue = self.subscribe(tenant_id, principal_id=principal_id)
        try:
            while True:
                event = await queue.get()
                yield event
        finally:
            self.unsubscribe(tenant_id, sub_id)

    def remove_tenant(self, tenant_id: str) -> None:
        """Remove both the tenant's legacy queue and all active named subscribers."""
        self._queues.pop(tenant_id, None)
        self._subscribers.pop(tenant_id, None)


# ── ProactiveProcessor ───────────────────────────────────────────────────────


class ProactiveProcessor:
    """Routes AutonomyCore cognitive actions to user-facing output.

    Flow:
        1. AutonomyCore emits ``cognitive.process`` or proactive messages
        2. ProactiveProcessor receives them via bus subscription
        3. For messages needing LLM enrichment: routes through pipeline
        4. Delivers final result via:
           a. NotificationGateway (persistent, pollable)
           b. SSE channel (real-time push)
           c. Bus topic ``proactive.output`` (for other subscribers)

    Usage::

        processor = ProactiveProcessor(
            gateway=notification_gateway,
            pipeline=cognitive_pipeline,  # Optional: for LLM enrichment
        )
        await processor.start(bus)
    """

    def __init__(
        self,
        gateway: NotificationGateway,
        pipeline: Any | None = None,
        *,
        sse_channel: SSEChannel | None = None,
        enrich_via_llm: bool = True,
        enrichment_timeout: float = 15.0,
    ) -> None:
        self.gateway = gateway
        self.pipeline = pipeline
        self.sse = sse_channel or SSEChannel()
        self._enrich_via_llm = enrich_via_llm and pipeline is not None
        self._enrichment_timeout = enrichment_timeout

        self._bus: MessageBus | None = None
        self._subscriptions: list[Subscription] = []

        # Telemetry
        self._events_received = 0
        self._events_enriched = 0
        self._events_delivered = 0
        self._enrichment_failures = 0

    async def start(self, bus: MessageBus) -> None:
        """Subscribe to cognitive action topics on the bus."""
        self._bus = bus

        self._subscriptions = [
            await bus.subscribe("cognitive.process", self._handle_cognitive_action),
            await bus.subscribe("proactive.push", self._handle_direct_push),
        ]
        logger.info(
            "ProactiveProcessor started (enrich=%s, timeout=%.1fs)",
            self._enrich_via_llm,
            self._enrichment_timeout,
        )

    async def stop(self) -> None:
        """Unsubscribe and clean up."""
        if self._bus:
            for sub in self._subscriptions:
                await self._bus.unsubscribe(sub)
        self._subscriptions.clear()
        logger.info(
            "ProactiveProcessor stopped (received=%d, delivered=%d, enrichment_failures=%d)",
            self._events_received,
            self._events_delivered,
            self._enrichment_failures,
        )

    async def _handle_cognitive_action(self, msg: Message) -> None:
        """Handle a cognitive action from AutonomyCore within authenticated tenant scope."""
        self._events_received += 1

        tenant_id = msg.tenant_id.strip() if isinstance(msg.tenant_id, str) else ""
        if not tenant_id:
            logger.warning("Rejected cognitive action missing authenticated tenant_id")
            return

        payload = msg.payload if isinstance(msg.payload, dict) else {}
        tier = str(payload.get("tier", "tier1_reflex"))
        category = str(payload.get("category", "background"))
        source = str(payload.get("source", "unknown"))
        event_id = str(payload.get("event_id", ""))
        raw_orig = payload.get("original_payload")
        original_payload = raw_orig if isinstance(raw_orig, dict) else {}

        # Determine if this needs LLM enrichment
        needs_enrichment = self._enrich_via_llm and tier in (
            "tier2_fast_router",
            "tier3_heavy_reasoning",
        )

        # Build the proactive event
        title = self._generate_title(source, category, original_payload)
        body = str(original_payload.get("content", original_payload.get("text", "")) or "")

        raw_user = getattr(msg, "user_id", None) or payload.get("user_id")
        principal = (
            str(raw_user).strip() if isinstance(raw_user, str) and raw_user.strip() else None
        )
        raw_session = getattr(msg, "session_id", None)
        session_id = (
            raw_session.strip()
            if isinstance(raw_session, str)
            and raw_session.strip()
            and raw_session.strip() != "default"
            else f"proactive:{tenant_id}:{event_id or uuid.uuid4().hex[:12]}"
        )

        if needs_enrichment and self.pipeline:
            body = await self._enrich_with_llm(
                body,
                source,
                category,
                tenant_id=tenant_id,
                session_id=session_id,
                principal=principal,
                purpose=f"proactive_enrichment:{category}",
            )

        event = ProactiveEvent(
            tenant_id=tenant_id,
            title=title,
            body=body,
            priority=_PRIORITY_MAP.get(tier, NotificationPriority.INFO),
            category=_CATEGORY_MAP.get(category, NotificationCategory.INSIGHT),
            source_event_id=event_id,
            correlation_id=msg.correlation_id or "",
            metadata={"source": source, "tier": tier, "session_id": session_id},
        )

        await self._deliver(event)

    async def _handle_direct_push(self, msg: Message) -> None:
        """Handle a direct push notification (bypass enrichment)."""
        self._events_received += 1

        tenant_id = msg.tenant_id.strip() if isinstance(msg.tenant_id, str) else ""
        if not tenant_id:
            logger.warning("Rejected direct push missing authenticated tenant_id")
            return

        payload = msg.payload if isinstance(msg.payload, dict) else {}
        try:
            priority = NotificationPriority(str(payload.get("priority", "info")))
        except ValueError:
            priority = NotificationPriority.INFO
        try:
            category = NotificationCategory(str(payload.get("category", "system")))
        except ValueError:
            category = NotificationCategory.SYSTEM

        event = ProactiveEvent(
            tenant_id=tenant_id,
            title=str(payload.get("title", "Notification")),
            body=str(payload.get("body", "")),
            priority=priority,
            category=category,
            correlation_id=msg.correlation_id or "",
            metadata=dict(payload.get("metadata", {}) or {}),
        )

        await self._deliver(event)

    async def _enrich_with_llm(
        self,
        text: str,
        source: str,
        category: str,
        *,
        tenant_id: str,
        session_id: str,
        principal: str | None = None,
        purpose: str = "proactive_enrichment",
    ) -> str:
        """Enrich a proactive message strictly inside the caller's tenant and session context."""
        cleaned_tenant = tenant_id.strip() if isinstance(tenant_id, str) else ""
        if not self.pipeline or not text or not cleaned_tenant or cleaned_tenant == "system":
            return text

        try:
            prompt = (
                f"The system detected a background event from '{source}' "
                f"(category: {category}). Summarize this concisely for the user "
                f"as a brief notification (1-2 sentences max):\n\n{text}"
            )
            call_kwargs: dict[str, Any] = {
                "text": prompt,
                "tenant_id": cleaned_tenant,
                "session_id": session_id,
            }
            try:
                sig = inspect.signature(self.pipeline.process)
                has_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if principal is not None and ("user_id" in sig.parameters or has_varkw):
                    call_kwargs["user_id"] = principal
                if "purpose" in sig.parameters or has_varkw:
                    call_kwargs["purpose"] = purpose
            except (TypeError, ValueError):
                pass

            with TenantContext(tenant_id=cleaned_tenant, user_id=principal):
                result = await asyncio.wait_for(
                    self.pipeline.process(**call_kwargs),
                    timeout=self._enrichment_timeout,
                )
            if not result.error and result.text:
                self._events_enriched += 1
                return result.text
        except (TimeoutError, asyncio.TimeoutError):
            logger.debug("LLM enrichment timed out for proactive event")
            self._enrichment_failures += 1
        except Exception:
            logger.warning("LLM enrichment failed", exc_info=True)
            self._enrichment_failures += 1

        return text

    async def _deliver(self, event: ProactiveEvent) -> None:
        """Deliver a proactive event through all channels."""
        # 1. NotificationGateway (persistent)
        self.gateway.push(
            tenant_id=event.tenant_id,
            title=event.title,
            body=event.body,
            priority=event.priority,
            category=event.category,
            metadata=event.metadata,
        )

        # 2. SSE channel (real-time)
        await self.sse.push(event)

        # 3. Bus broadcast (for other subscribers)
        if self._bus:
            broadcast = Message(
                type=MessageType.EVENT,
                source_node_id="proactive_processor",
                topic="proactive.output",
                tenant_id=event.tenant_id,
                correlation_id=event.correlation_id or None,
                payload=event.to_dict(),
            )
            await self._bus.publish("proactive.output", broadcast)

        self._events_delivered += 1

    def _generate_title(self, source: str, category: str, payload: dict[str, Any]) -> str:
        """Generate a human-readable title from event metadata."""
        # Use explicit title if provided
        if "title" in payload:
            return str(payload["title"])

        # Generate from source
        title_map = {
            "sensor.anomaly": "Sensor Alert",
            "device.change": "Device Update",
            "system.critical": "System Alert",
            "internal.reminder": "Reminder",
            "internal.reflection": "Background Insight",
            "internal.deferred_goal": "Goal Update",
        }

        for prefix, title in title_map.items():
            if source.startswith(prefix) or source == prefix:
                return title

        if category == "goal_progress":
            return "Goal Progress"
        if category == "routine":
            return "Routine Suggestion"

        return f"Update: {source.split('.')[-1].replace('_', ' ').title()}"

    def snapshot(self) -> dict[str, Any]:
        """Telemetry snapshot."""
        return {
            "events_received": self._events_received,
            "events_enriched": self._events_enriched,
            "events_delivered": self._events_delivered,
            "enrichment_failures": self._enrichment_failures,
            "gateway_stats": self.gateway.stats(),
        }

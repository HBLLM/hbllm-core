"""
Kernel Event Bus — typed internal event system for the HCIR kernel.

Provides an in-process publish/subscribe bus for kernel-level events.
All kernel subsystems (scheduler, transaction manager, verifiers)
publish events here, enabling:

    - Monitoring and observability
    - Debugging and tracing
    - Training data collection
    - Analytics and telemetry

Bus events are different from graph events:
    - Graph events (``IEventStore``) are persisted, append-only state changes.
    - Bus events (``KernelEventBus``) are ephemeral notifications.

Usage::

    bus = KernelEventBus()
    bus.subscribe("transaction.committed", lambda e: print(e))
    bus.publish(KernelEvent(
        event_type="transaction.committed",
        source="transaction_manager",
        data={"tx_id": "tx_001"},
    ))
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import secrets
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EventBusAdminGrant:
    """Opaque, bus-issued, revocable admin capability token (CU-R11).

    Replaces raw boolean ``admin_wildcard`` / ``admin_export`` elevation flags
    so unprivileged callers cannot self-authorize cross-tenant reads.
    """

    token: str
    principal_id: str
    reason: str
    issued_at: float
    bus_id: int
    expires_at: float | None = None


# ═══════════════════════════════════════════════════════════════════════════
# Kernel Event Types
# ═══════════════════════════════════════════════════════════════════════════


class KernelEventType(StrEnum):
    """Standard kernel event types."""

    # Transaction lifecycle
    TRANSACTION_PROPOSED = "transaction.proposed"
    TRANSACTION_COMMITTED = "transaction.committed"
    TRANSACTION_REJECTED = "transaction.rejected"

    # Storage maintenance
    STORE_COMPACTION_FAILED = "store.compaction_failed"

    # Capability lifecycle
    CAPABILITY_REGISTERED = "capability.registered"
    CAPABILITY_BOUND = "capability.bound"
    CAPABILITY_FAILED = "capability.failed"

    # Instruction execution
    INSTRUCTION_STARTED = "instruction.started"
    INSTRUCTION_COMPLETED = "instruction.completed"
    INSTRUCTION_FAILED = "instruction.failed"

    # Scheduler
    TASK_SCHEDULED = "scheduler.task_scheduled"
    TASK_COMPLETED = "scheduler.task_completed"

    # Budget
    BUDGET_WARNING = "budget.warning"
    BUDGET_EXCEEDED = "budget.exceeded"

    # Simulation
    SIMULATION_FORKED = "simulation.forked"
    SIMULATION_MERGED = "simulation.merged"
    SIMULATION_ROLLED_BACK = "simulation.rolled_back"

    # Security
    SECURITY_VIOLATION = "security.violation"
    SCOPE_VIOLATION = "security.scope_violation"

    # Compilation
    COMPILATION_STARTED = "compiler.started"
    COMPILATION_COMPLETED = "compiler.completed"

    # Human-in-the-loop interventions & closed-loop feedback (ADR 010)
    INTERVENTION_REQUESTED = "hitl.intervention.requested"
    INTERVENTION_RESOLVED = "hitl.intervention.resolved"
    INTERVENTION_EXPIRED = "hitl.intervention.expired"
    FEEDBACK_RECEIVED = "feedback.received"
    FEEDBACK_ASSIMILATED = "feedback.assimilated"

    # Real-time bidirectional graphics canvas
    CANVAS_PATCH_EMITTED = "canvas.patch_emitted"
    CANVAS_INPUT_RECEIVED = "canvas.input_received"

    # Real-time bidirectional audio & soundscape
    AUDIO_PATCH_EMITTED = "audio.patch_emitted"
    AUDIO_INPUT_RECEIVED = "audio.input_received"

    # Real-time bidirectional universal sensory telemetry
    SENSORY_PATCH_EMITTED = "sensory.patch_emitted"
    SENSORY_INPUT_RECEIVED = "sensory.input_received"

    # Real-time bidirectional motion & trajectory streams
    MOTION_PATCH_EMITTED = "motion.patch_emitted"
    MOTION_INPUT_RECEIVED = "motion.input_received"


# ═══════════════════════════════════════════════════════════════════════════
# Kernel Event
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class KernelEvent:
    """An ephemeral kernel event for internal observability."""

    event_type: str
    source: str = "kernel"  # Which kernel component emitted this
    timestamp: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] | None = None
    tenant_id: str | None = None
    principal_id: str | None = None
    correlation_id: str = ""

    def __post_init__(self) -> None:
        if self.payload is not None and not self.data:
            object.__setattr__(self, "data", self.payload)
        elif self.data and self.payload is None:
            object.__setattr__(self, "payload", self.data)

    @property
    def is_error(self) -> bool:
        return (
            "failed" in self.event_type
            or "violation" in self.event_type
            or "exceeded" in self.event_type
        )


# ═══════════════════════════════════════════════════════════════════════════
# Event Handler type
# ═══════════════════════════════════════════════════════════════════════════

KernelEventHandler = Callable[[KernelEvent], Any]


# ═══════════════════════════════════════════════════════════════════════════
# Kernel Event Bus
# ═══════════════════════════════════════════════════════════════════════════


class KernelEventBus:
    """In-process pub/sub bus for kernel-level events.

    Supports:
        - Topic-based subscription (exact match)
        - Wildcard subscription ("*" receives all events)
        - Prefix subscription ("transaction.*" matches "transaction.committed")
        - Event history (configurable ring buffer)
    """

    def __init__(self, history_size: int = 1000, *, authority_token: str | None = None) -> None:
        self._handlers: dict[str, list[KernelEventHandler]] = defaultdict(list)
        self._prefix_handlers: dict[str, list[KernelEventHandler]] = defaultdict(list)
        self._handler_scopes: dict[tuple[str, int], tuple[str | None, str | None, str | None]] = {}
        self._history: deque[KernelEvent] = deque(maxlen=history_size)
        self._history_size = history_size
        self._event_count = 0
        self._active_admin_grants: dict[str, EventBusAdminGrant] = {}
        self._authority_token: str | None = authority_token
        # Strong refs to spawned handler tasks so they are never GC'd mid-flight.
        self._tasks: set[asyncio.Task[Any]] = set()
        self._grant_tasks: dict[str, set[asyncio.Task[Any]]] = defaultdict(set)

    def bind_authority(self, authority_token: str) -> None:
        """Bind an owner authority token required for future admin grant issuance (CU-R11)."""
        if self._authority_token is not None:
            raise PermissionError("KernelEventBus authority token is already bound")
        self._authority_token = str(authority_token)

    def issue_admin_grant(
        self,
        *,
        principal_id: str = "system_kernel",
        reason: str = "internal",
        ttl_s: float | None = None,
        authority_token: str | None = None,
    ) -> EventBusAdminGrant:
        """Issue an opaque, revocable admin grant bound to this bus instance (CU-R11)."""
        if self._authority_token is not None:
            if authority_token is None or not secrets.compare_digest(
                str(authority_token), self._authority_token
            ):
                raise PermissionError("Unauthorized admin grant issuance")
        now = time.time()
        exp = (now + float(ttl_s)) if ttl_s is not None else None
        grant = EventBusAdminGrant(
            token=secrets.token_urlsafe(24),
            principal_id=principal_id,
            reason=reason,
            issued_at=now,
            bus_id=id(self),
            expires_at=exp,
        )
        self._active_admin_grants[grant.token] = grant
        return grant

    def revoke_admin_grant(self, grant: EventBusAdminGrant | str) -> bool:
        """Revoke an admin grant AND immediately prune all bound subscriptions (CU-R11)."""
        tok = grant.token if isinstance(grant, EventBusAdminGrant) else str(grant)
        removed = self._active_admin_grants.pop(tok, None) is not None
        # Prune any active subscriptions bound to the revoked grant token immediately.
        stale_keys = [
            key
            for key, (_, _, gtok) in list(self._handler_scopes.items())
            if gtok is not None and secrets.compare_digest(gtok, tok)
        ]
        if stale_keys:
            prefix_dirty = False
            for topic, hid in stale_keys:
                self._handler_scopes.pop((topic, hid), None)
                handlers = self._handlers.get(topic, [])
                kept = [h for h in handlers if id(h) != hid]
                if kept:
                    self._handlers[topic] = kept
                elif topic in self._handlers:
                    del self._handlers[topic]
                if topic.endswith(".*"):
                    prefix_dirty = True
            if prefix_dirty:
                self._rebuild_prefix_cache()
        for task in list(self._grant_tasks.pop(tok, set())):
            if not task.done():
                task.cancel()
        return removed

    def _validate_admin_grant_token(self, token: str | None) -> bool:
        """Revalidate grant token liveness & expiry on EVERY dispatch (CU-R11)."""
        if not token:
            return False
        stored = self._active_admin_grants.get(token)
        if stored is None or stored.bus_id != id(self):
            return False
        if not secrets.compare_digest(stored.token, token):
            return False
        if stored.expires_at is not None and time.time() >= stored.expires_at:
            self.revoke_admin_grant(token)
            return False
        return True

    def _validate_admin_grant(self, admin_grant: EventBusAdminGrant | None) -> bool:
        """Return True only when *admin_grant* is an active, unexpired token issued by this bus."""
        if not isinstance(admin_grant, EventBusAdminGrant):
            return False
        if admin_grant.bus_id != id(self):
            return False
        return self._validate_admin_grant_token(admin_grant.token)

    @staticmethod
    def _scope_allows(
        event: KernelEvent,
        *,
        sub_tenant: str | None,
        sub_principal: str | None,
        admin_wildcard: bool,
        is_wildcard: bool,
    ) -> bool:
        """Fail-closed event scoping (CU-R11): private events require matching tenant+principal."""
        if admin_wildcard:
            return True
        if sub_tenant is not None and event.tenant_id != sub_tenant:
            return False
        if event.principal_id is not None:
            if event.tenant_id is not None and (
                sub_tenant is None or sub_tenant != event.tenant_id
            ):
                return False
            if sub_principal is None or event.principal_id != sub_principal:
                return False
        elif sub_principal is not None:
            return False
        return True

    def _rebuild_prefix_cache(self) -> None:
        """Rebuild the prefix topic cache for O(1) prefix lookup."""
        self._prefix_handlers.clear()
        for topic, handlers in self._handlers.items():
            if topic.endswith(".*"):
                prefix = topic[:-2]
                self._prefix_handlers[prefix].extend(handlers)

    def subscribe(
        self,
        topic: str,
        handler: KernelEventHandler,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        admin_wildcard: bool = False,
        admin_grant: EventBusAdminGrant | None = None,
    ) -> None:
        """Subscribe a handler to a topic with optional tenant/principal scoping.

        Topics:
            "transaction.committed"  — exact match
            "transaction.*"         — prefix match
            "*"                     — all events (private principal events require
                                      matching scope or a valid bus-issued ``admin_grant``)
        """
        grant_token: str | None = None
        if admin_grant is not None:
            if not self._validate_admin_grant(admin_grant):
                raise PermissionError("Invalid or revoked EventBusAdminGrant")
            grant_token = admin_grant.token
        elif admin_wildcard:
            raise PermissionError(
                "Raw admin_wildcard=True forbidden without a valid bus-issued EventBusAdminGrant (CU-R11)"
            )
        self._handlers[topic].append(handler)
        self._handler_scopes[(topic, id(handler))] = (tenant_id, principal_id, grant_token)
        if topic.endswith(".*"):
            self._rebuild_prefix_cache()

    def unsubscribe(self, topic: str, handler: KernelEventHandler) -> bool:
        """Remove a handler from a topic."""
        handlers = self._handlers.get(topic, [])
        try:
            handlers.remove(handler)
            self._handler_scopes.pop((topic, id(handler)), None)
            if not handlers:
                del self._handlers[topic]
            if topic.endswith(".*"):
                self._rebuild_prefix_cache()
            return True
        except ValueError:
            return False

    def publish(self, event: KernelEvent) -> None:
        """Publish an event to all matching authorized subscribers."""
        self._event_count += 1

        # Store in bounded history
        self._history.append(event)

        # Dispatch to handlers
        matched = set()

        # 1. Exact match
        for handler in list(self._handlers.get(event.event_type, [])):
            hid = id(handler)
            if hid in matched:
                continue
            sub_tenant, sub_principal, grant_tok = self._handler_scopes.get(
                (event.event_type, hid), (None, None, None)
            )
            admin_wc = self._validate_admin_grant_token(grant_tok) if grant_tok else False
            if grant_tok and not admin_wc:
                continue
            if not self._scope_allows(
                event,
                sub_tenant=sub_tenant,
                sub_principal=sub_principal,
                admin_wildcard=admin_wc,
                is_wildcard=False,
            ):
                continue
            matched.add(hid)
            self._safe_call(handler, event, grant_tok=grant_tok)

        # 2. Prefix match (e.g., "transaction.*") via pre-cached index
        for prefix, handlers in list(self._prefix_handlers.items()):
            if event.event_type.startswith(prefix + "."):
                full_topic = prefix + ".*"
                for handler in list(handlers):
                    hid = id(handler)
                    if hid in matched:
                        continue
                    sub_tenant, sub_principal, grant_tok = self._handler_scopes.get(
                        (full_topic, hid), (None, None, None)
                    )
                    admin_wc = self._validate_admin_grant_token(grant_tok) if grant_tok else False
                    if grant_tok and not admin_wc:
                        continue
                    if not self._scope_allows(
                        event,
                        sub_tenant=sub_tenant,
                        sub_principal=sub_principal,
                        admin_wildcard=admin_wc,
                        is_wildcard=True,
                    ):
                        continue
                    matched.add(hid)
                    self._safe_call(handler, event, grant_tok=grant_tok)

        # 3. Wildcard
        for handler in list(self._handlers.get("*", [])):
            hid = id(handler)
            if hid in matched:
                continue
            sub_tenant, sub_principal, grant_tok = self._handler_scopes.get(
                ("*", hid), (None, None, None)
            )
            admin_wc = self._validate_admin_grant_token(grant_tok) if grant_tok else False
            if grant_tok and not admin_wc:
                continue
            if not self._scope_allows(
                event,
                sub_tenant=sub_tenant,
                sub_principal=sub_principal,
                admin_wildcard=admin_wc,
                is_wildcard=True,
            ):
                continue
            matched.add(hid)
            self._safe_call(handler, event, grant_tok=grant_tok)

    def publish_many(self, events: list[KernelEvent]) -> None:
        """Publish a batch of events efficiently."""
        for event in events:
            self.publish(event)

    def _safe_call(
        self,
        handler: KernelEventHandler,
        event: KernelEvent,
        *,
        grant_tok: str | None = None,
    ) -> None:
        """Call a handler, revalidating admin grant immediately before async delivery (CU-R11)."""
        try:
            if grant_tok is not None and inspect.iscoroutinefunction(handler):
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    if self._validate_admin_grant_token(grant_tok):
                        asyncio.run(handler(event))
                    return

                async def _guarded() -> Any:
                    if not self._validate_admin_grant_token(grant_tok):
                        return None
                    return await handler(event)

                task = loop.create_task(_guarded())
                self._tasks.add(task)
                self._grant_tasks[grant_tok].add(task)
                task.add_done_callback(
                    lambda t, gt=grant_tok: (
                        self._grant_tasks[gt].discard(t) if gt in self._grant_tasks else None
                    )
                )
                task.add_done_callback(self._task_done)
                return

            res = handler(event)
            if inspect.iscoroutine(res):
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    if grant_tok is not None and not self._validate_admin_grant_token(grant_tok):
                        res.close()
                        return
                    asyncio.run(res)
                    return

                async def _guarded_coro(coro: Any = res) -> Any:
                    if grant_tok is not None and not self._validate_admin_grant_token(grant_tok):
                        coro.close()
                        return None
                    return await coro

                task = loop.create_task(_guarded_coro())
                self._tasks.add(task)
                if grant_tok is not None:
                    self._grant_tasks[grant_tok].add(task)
                    task.add_done_callback(
                        lambda t, gt=grant_tok: (
                            self._grant_tasks[gt].discard(t) if gt in self._grant_tasks else None
                        )
                    )
                task.add_done_callback(self._task_done)
        except Exception as exc:
            logger.error(
                "Kernel event handler error for %s: %s",
                event.event_type,
                exc,
            )

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("Kernel event task failed: %s", exc)

    async def wait_for(
        self,
        event_type: str,
        timeout_ms: int = 1000,
        predicate: Callable[[KernelEvent], bool] | None = None,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        admin_wildcard: bool = False,
        admin_grant: EventBusAdminGrant | None = None,
    ) -> KernelEvent:
        """Asynchronously wait for a scoped kernel event (CU-R11)."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[KernelEvent] = loop.create_future()

        def listener(ev: KernelEvent) -> None:
            if not future.done():
                if predicate is None or predicate(ev):
                    future.set_result(ev)

        self.subscribe(
            event_type,
            listener,
            tenant_id=tenant_id,
            principal_id=principal_id,
            admin_wildcard=admin_wildcard,
            admin_grant=admin_grant,
        )
        try:
            return await asyncio.wait_for(future, timeout=timeout_ms / 1000.0)
        finally:
            self.unsubscribe(event_type, listener)

    def get_history(
        self,
        event_type: str | None = None,
        last_n: int = 50,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        admin_export: bool = False,
        admin_grant: EventBusAdminGrant | None = None,
    ) -> list[KernelEvent]:
        """Retrieve recent events with strict tenant/principal scoping (CU-R11)."""
        eff_admin = False
        if admin_grant is not None:
            if not self._validate_admin_grant(admin_grant):
                raise PermissionError("Invalid or revoked EventBusAdminGrant")
            eff_admin = True
        elif admin_export:
            raise PermissionError(
                "Raw admin_export=True forbidden without a valid bus-issued EventBusAdminGrant (CU-R11)"
            )
        events = list(self._history)
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        if not eff_admin:
            if tenant_id is not None:
                events = [e for e in events if e.tenant_id == tenant_id]
                if principal_id is not None:
                    events = [e for e in events if e.principal_id == principal_id]
                else:
                    events = [e for e in events if e.principal_id is None]
            else:
                # Without explicit tenant_id, tenant-scoped private events are never returned (CU-R11).
                events = [
                    e
                    for e in events
                    if not (e.tenant_id is not None and e.principal_id is not None)
                    and (
                        e.principal_id == principal_id
                        if principal_id is not None
                        else e.principal_id is None
                    )
                ]
        return events[-last_n:]

    @property
    def event_count(self) -> int:
        return self._event_count

    def stats(self) -> dict[str, Any]:
        return {
            "total_events": self._event_count,
            "history_size": len(self._history),
            "subscriptions": {topic: len(handlers) for topic, handlers in self._handlers.items()},
        }

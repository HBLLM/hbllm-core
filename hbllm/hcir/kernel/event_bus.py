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
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)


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

    def __init__(self, history_size: int = 1000) -> None:
        self._handlers: dict[str, list[KernelEventHandler]] = defaultdict(list)
        self._prefix_handlers: dict[str, list[KernelEventHandler]] = defaultdict(list)
        self._history: deque[KernelEvent] = deque(maxlen=history_size)
        self._history_size = history_size
        self._event_count = 0
        # Strong refs to spawned handler tasks so they are never GC'd mid-flight.
        self._tasks: set[asyncio.Task[Any]] = set()

    def _rebuild_prefix_cache(self) -> None:
        """Rebuild the prefix topic cache for O(1) prefix lookup."""
        self._prefix_handlers.clear()
        for topic, handlers in self._handlers.items():
            if topic.endswith(".*"):
                prefix = topic[:-2]
                self._prefix_handlers[prefix].extend(handlers)

    def subscribe(self, topic: str, handler: KernelEventHandler) -> None:
        """Subscribe a handler to a topic.

        Topics:
            "transaction.committed"  — exact match
            "transaction.*"         — prefix match
            "*"                     — all events
        """
        self._handlers[topic].append(handler)
        if topic.endswith(".*"):
            self._rebuild_prefix_cache()

    def unsubscribe(self, topic: str, handler: KernelEventHandler) -> bool:
        """Remove a handler from a topic."""
        handlers = self._handlers.get(topic, [])
        try:
            handlers.remove(handler)
            if not handlers:
                del self._handlers[topic]
            if topic.endswith(".*"):
                self._rebuild_prefix_cache()
            return True
        except ValueError:
            return False

    def publish(self, event: KernelEvent) -> None:
        """Publish an event to all matching subscribers."""
        self._event_count += 1

        # Store in bounded history
        self._history.append(event)

        # Dispatch to handlers
        matched = set()

        # 1. Exact match
        for handler in self._handlers.get(event.event_type, []):
            if id(handler) not in matched:
                matched.add(id(handler))
                self._safe_call(handler, event)

        # 2. Prefix match (e.g., "transaction.*") via pre-cached index
        for prefix, handlers in self._prefix_handlers.items():
            if event.event_type.startswith(prefix + "."):
                for handler in handlers:
                    if id(handler) not in matched:
                        matched.add(id(handler))
                        self._safe_call(handler, event)

        # 3. Wildcard
        for handler in self._handlers.get("*", []):
            if id(handler) not in matched:
                matched.add(id(handler))
                self._safe_call(handler, event)

    def publish_many(self, events: list[KernelEvent]) -> None:
        """Publish a batch of events efficiently."""
        for event in events:
            self.publish(event)

    def _safe_call(self, handler: KernelEventHandler, event: KernelEvent) -> None:
        """Call a handler, catching exceptions and safely scheduling async coroutines."""
        try:
            res = handler(event)
            if inspect.iscoroutine(res):
                try:
                    loop = asyncio.get_running_loop()
                    task = loop.create_task(res)
                    self._tasks.add(task)
                    task.add_done_callback(self._task_done)
                except RuntimeError:
                    asyncio.run(res)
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
    ) -> KernelEvent:
        """Asynchronously wait for a specific kernel event.

        Args:
            event_type: Exact event type, prefix ("transaction.*"), or wildcard "*".
            timeout_ms: Timeout in milliseconds.
            predicate: Optional filter callable returning True for matching events.

        Returns:
            The matched KernelEvent.

        Raises:
            TimeoutError: If no matching event is observed within timeout_ms.
        """
        loop = asyncio.get_running_loop()
        future: asyncio.Future[KernelEvent] = loop.create_future()

        def listener(ev: KernelEvent) -> None:
            if not future.done():
                if predicate is None or predicate(ev):
                    future.set_result(ev)

        self.subscribe(event_type, listener)
        try:
            return await asyncio.wait_for(future, timeout=timeout_ms / 1000.0)
        finally:
            self.unsubscribe(event_type, listener)

    def get_history(
        self,
        event_type: str | None = None,
        last_n: int = 50,
    ) -> list[KernelEvent]:
        """Retrieve recent events from the ring buffer."""
        events = list(self._history)
        if event_type:
            events = [e for e in events if e.event_type == event_type]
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

"""Reality Event Bus — unified perception ingestion layer.

This module provides the schema and routing for all real-world events
(OS activity, sensors, apps) into the cognitive system.

Key concepts:
- Modality Tiers: Differentiate high-trust system events from noisy sensors.
- Logical Ordering: Vector clocks and ingest timestamps for sync.
- Origin Tagging: Prevent infinite feedback loops from autonomous actions.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)


class PerceptionModality(StrEnum):
    """Trust tiers for incoming perception events."""

    SYSTEM = "system"  # High trust, unlimited budget (e.g., OS idle state)
    APP = "app"  # Medium trust, throttled (e.g., calendar, VSCode)
    SENSOR = "sensor"  # Low trust/noisy, sampled (e.g., webcam motion)
    INFERRED = "inferred"  # AI-generated, heavily rate-limited


class EventOrigin(StrEnum):
    """Where did this event originate from?"""

    EXTERNAL = "external"  # Physical world / user
    SYSTEM = "system"  # OS / Device
    AUTONOMY = "autonomy"  # HBLLM AutonomyCore (danger: feedback loop risk)


@dataclass
class PerceptionEvent:
    """A standardized event representing a change in real-world reality."""

    # Identity
    event_id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:12]}")
    entity_id: str = "unknown"
    tenant_id: str = "default"
    principal_id: str | None = None

    # Classification
    event_type: str = ""
    sub_type: str = ""
    modality: PerceptionModality = PerceptionModality.APP
    origin: EventOrigin = EventOrigin.EXTERNAL

    # Confidence & Truth
    confidence: float = 1.0  # 0.0 to 1.0
    source_trust: float = 1.0  # 0.0 to 1.0
    priority_hint: int = 0

    # Ordering
    event_timestamp: float = field(default_factory=time.time)
    ingest_timestamp: float = 0.0
    logical_clock: int = 0

    # Payload
    payload: dict[str, Any] = field(default_factory=dict)

    # Multimodal Embedding
    embedding: list[float] | None = None

    def snapshot(self) -> PerceptionEvent:
        """Return an isolated deep copy safe against subscriber mutation."""
        return copy.deepcopy(self)

    def validate(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("PerceptionEvent.event_id must be a non-empty string")
        for fname, val in (
            ("confidence", self.confidence),
            ("source_trust", self.source_trust),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(f"PerceptionEvent.{fname} must be finite, got {val!r}")
            if not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"PerceptionEvent.{fname} must be in [0.0, 1.0], got {val!r}")
        if (
            isinstance(self.event_timestamp, bool)
            or not isinstance(self.event_timestamp, (int, float))
            or not math.isfinite(float(self.event_timestamp))
        ):
            raise ValueError(
                f"PerceptionEvent.event_timestamp must be finite, got {self.event_timestamp!r}"
            )
        if self.embedding is not None:
            for item in self.embedding:
                if (
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    or not math.isfinite(float(item))
                ):
                    raise ValueError("PerceptionEvent.embedding contains non-finite value")

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "entity_id": self.entity_id,
            "tenant_id": self.tenant_id,
            "principal_id": self.principal_id,
            "event_type": self.event_type,
            "sub_type": self.sub_type,
            "modality": self.modality.value,
            "origin": self.origin.value,
            "confidence": self.confidence,
            "source_trust": self.source_trust,
            "priority_hint": self.priority_hint,
            "event_timestamp": self.event_timestamp,
            "ingest_timestamp": self.ingest_timestamp,
            "logical_clock": self.logical_clock,
            "payload": copy.deepcopy(self.payload),
            "embedding": list(self.embedding) if self.embedding is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PerceptionEvent:
        raw_emb = d.get("embedding")
        return cls(
            event_id=d["event_id"],
            entity_id=d.get("entity_id", "unknown"),
            tenant_id=d.get("tenant_id", "default"),
            principal_id=d.get("principal_id"),
            event_type=d.get("event_type", ""),
            sub_type=d.get("sub_type", ""),
            modality=PerceptionModality(d.get("modality", "app")),
            origin=EventOrigin(d.get("origin", "external")),
            confidence=d.get("confidence", 1.0),
            source_trust=d.get("source_trust", 1.0),
            priority_hint=d.get("priority_hint", 0),
            event_timestamp=d.get("event_timestamp", 0.0),
            ingest_timestamp=d.get("ingest_timestamp", 0.0),
            logical_clock=d.get("logical_clock", 0),
            payload=d.get("payload", {}),
            embedding=list(raw_emb) if raw_emb is not None else None,
        )


class RealityEventBus:
    """Supervised, ordered ingestion pipeline for reality events with loop & isolation guards."""

    def __init__(
        self,
        *,
        max_pending_tasks: int = 256,
        autonomy_window_s: float = 2.0,
        max_autonomy_events_per_key: int = 4,
    ) -> None:
        self._subscribers: list[Callable[[PerceptionEvent], Any]] = []
        self._pre_subscribers: list[Callable[[PerceptionEvent], Any]] = []
        self._sub_scopes: dict[Callable[[PerceptionEvent], Any], tuple[str | None, str | None]] = {}
        self._pre_scopes: dict[Callable[[PerceptionEvent], Any], tuple[str | None, str | None]] = {}
        self._logical_clock: int = 0
        self._lock = asyncio.Lock()
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._max_pending_tasks = max(1, int(max_pending_tasks))
        self._autonomy_window_s = float(autonomy_window_s)
        self._max_autonomy_events_per_key = max(1, int(max_autonomy_events_per_key))
        self._autonomy_history: dict[tuple[str, str, str, str], deque[float]] = {}
        self.suppressed_autonomy_events: int = 0
        self.dropped_backpressure_tasks: int = 0

    def set_initial_clock(self, clock: int) -> None:
        """Advance initial logical clock after log recovery (never rewinds backward)."""
        self._logical_clock = max(self._logical_clock, int(clock))

    def subscribe(
        self,
        callback: Callable[[PerceptionEvent], Any],
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
    ) -> None:
        """Subscribe to the raw reality stream with optional tenant/principal scoping (MM-041)."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)
        self._sub_scopes[callback] = (tenant_id, principal_id)

    def unsubscribe(self, callback: Callable[[PerceptionEvent], Any]) -> None:
        """Remove a subscription."""
        if callback in self._subscribers:
            self._subscribers.remove(callback)
        self._sub_scopes.pop(callback, None)

    def subscribe_pre(
        self,
        callback: Callable[[PerceptionEvent], Any],
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
    ) -> None:
        """Subscribe synchronously before normal subscribers with optional scope filter."""
        if callback not in self._pre_subscribers:
            self._pre_subscribers.append(callback)
        self._pre_scopes[callback] = (tenant_id, principal_id)

    def unsubscribe_pre(self, callback: Callable[[PerceptionEvent], Any]) -> None:
        """Remove a pre-subscription."""
        if callback in self._pre_subscribers:
            self._pre_subscribers.remove(callback)
        self._pre_scopes.pop(callback, None)

    @staticmethod
    def _scope_matches(event: PerceptionEvent, scope: tuple[str | None, str | None] | None) -> bool:
        if scope is None:
            return True
        sub_tenant, sub_principal = scope
        if sub_tenant is not None and event.tenant_id != sub_tenant:
            return False
        if sub_principal is not None and event.principal_id != sub_principal:
            return False
        return True

    def _on_task_done(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("Error in RealityEventBus async subscriber: %s", exc)

    def _is_autonomy_feedback_burst(self, event: PerceptionEvent, now: float) -> bool:
        if event.origin != EventOrigin.AUTONOMY:
            return False
        key = (event.tenant_id, event.entity_id, event.event_type, event.sub_type)
        q = self._autonomy_history.setdefault(key, deque())
        while q and (now - q[0]) > self._autonomy_window_s:
            q.popleft()
        if len(q) >= self._max_autonomy_events_per_key:
            self.suppressed_autonomy_events += 1
            return True
        q.append(now)
        return False

    async def ingest(self, event: PerceptionEvent) -> bool:
        """Validate, clock-stamp, snapshot, and dispatch an incoming perception event.

        Returns False if suppressed as an AUTONOMY feedback burst.
        Raises on validation errors or required pre-subscriber rejection.
        """
        event.validate()
        async with self._lock:
            now = time.time()
            if self._is_autonomy_feedback_burst(event, now):
                logger.warning(
                    "Suppressed AUTONOMY feedback loop burst: %s/%s:%s",
                    event.tenant_id,
                    event.event_type,
                    event.sub_type,
                )
                return False

            self._logical_clock += 1
            event.logical_clock = self._logical_clock
            event.ingest_timestamp = now

            pre_subs = list(self._pre_subscribers)
            subs = list(self._subscribers)

            for pre_sub in pre_subs:
                if not self._scope_matches(event, self._pre_scopes.get(pre_sub)):
                    continue
                res = pre_sub(event.snapshot())
                if asyncio.iscoroutine(res):
                    await res

            for sub in subs:
                if not self._scope_matches(event, self._sub_scopes.get(sub)):
                    continue
                try:
                    res = sub(event.snapshot())
                    if asyncio.iscoroutine(res):
                        if len(self._background_tasks) >= self._max_pending_tasks:
                            res.close()
                            self.dropped_backpressure_tasks += 1
                            logger.warning(
                                "RealityEventBus pending task limit (%d) reached; dropped async dispatch",
                                self._max_pending_tasks,
                            )
                            continue
                        task = asyncio.create_task(res)
                        self._background_tasks.add(task)
                        task.add_done_callback(self._on_task_done)
                except Exception as exc:
                    logger.error("Error in RealityEventBus subscriber: %s", exc)
        return True

    async def drain(self, timeout: float | None = 5.0) -> None:
        """Await pending supervised async subscriber tasks cleanly."""
        pending = list(self._background_tasks)
        if not pending:
            return
        if timeout is None:
            await asyncio.gather(*pending, return_exceptions=True)
        else:
            await asyncio.wait_for(
                asyncio.gather(*pending, return_exceptions=True),
                timeout=timeout,
            )

    def get_current_clock(self) -> int:
        return self._logical_clock

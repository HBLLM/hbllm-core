"""
MessageBus — the communication backbone of HBLLM.

Defines the MessageBus protocol and provides InProcessBus as the default
implementation. In distributed deployments, swap to RedisBus with zero changes
to node code.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from datetime import timezone
from typing import Any, Protocol, runtime_checkable

from hbllm.network._tenant_bridge import restore_tenant_ctx
from hbllm.network.messages import Message, MessageType
from hbllm.network.tracing import BusMetrics, trace_span

logger = logging.getLogger(__name__)

# Type alias for message handlers
MessageHandler = Callable[[Message], Coroutine[Any, Any, Message | None]]


@dataclass
class PendingRequest:
    """Correlation record binding an in-flight RPC future to tenant and peer identity."""

    future: asyncio.Future[Message]
    tenant_id: str | None
    expected_responder: str | None
    request_topic: str
    requester_node_id: str | None = None
    admitted: bool = True


async def _run_correlated_request(
    pending_map: dict[str, PendingRequest],
    topic: str,
    message: Message,
    timeout: float,
    *,
    use_admitted_path: bool,
    prepare_outbound: Callable[[str, Message], Coroutine[Any, Any, Message | None]],
    enqueue_admitted: Callable[[str, Message], Coroutine[Any, Any, Any]],
    publish: Callable[[str, Message], Coroutine[Any, Any, Any]],
) -> Message:
    """Reserve a correlation slot, validate outbound admission, and clean up by entry identity."""
    req_id = message.id
    if req_id in pending_map:
        raise ValueError(f"Duplicate live pending request ID: {req_id}")
    future: asyncio.Future[Message] = asyncio.get_running_loop().create_future()
    reservation = PendingRequest(
        future=future,
        tenant_id=message.tenant_id or None,
        expected_responder=message.target_node_id or None,
        request_topic=topic,
        requester_node_id=message.source_node_id or None,
        admitted=False,
    )
    pending_map[req_id] = reservation
    owned_entry = reservation

    try:
        if use_admitted_path:
            admitted = await prepare_outbound(topic, message)
            if admitted is None:
                raise RuntimeError(f"Request {req_id} to topic '{topic}' was not admitted")
            if admitted.id != req_id:
                raise RuntimeError(
                    f"Outbound interceptor mutated request correlation ID from {req_id!r} to {admitted.id!r}"
                )
            if pending_map.get(req_id) is not owned_entry:
                raise ValueError(f"Duplicate live pending request ID: {req_id}")
            bound = PendingRequest(
                future=future,
                tenant_id=admitted.tenant_id or None,
                expected_responder=admitted.target_node_id or None,
                request_topic=topic,
                requester_node_id=admitted.source_node_id or None,
                admitted=True,
            )
            pending_map[req_id] = bound
            owned_entry = bound
            await enqueue_admitted(topic, admitted)
        else:
            bound = PendingRequest(
                future=future,
                tenant_id=message.tenant_id or None,
                expected_responder=message.target_node_id or None,
                request_topic=topic,
                requester_node_id=message.source_node_id or None,
                admitted=True,
            )
            pending_map[req_id] = bound
            owned_entry = bound
            await publish(topic, message)
        return await asyncio.wait_for(future, timeout=timeout)
    except (TimeoutError, asyncio.TimeoutError):
        raise TimeoutError(f"Request {req_id} to topic '{topic}' timed out after {timeout}s")
    finally:
        if pending_map.get(req_id) is owned_entry:
            pending_map.pop(req_id, None)


def resolve_pending_request(
    pending_map: dict[str, PendingRequest],
    message: Message,
    *,
    delivery_topic: str | None = None,
) -> bool:
    """Validate and consume a correlated RESPONSE/ERROR message against ``pending_map``."""
    corr_id = message.correlation_id
    if not corr_id or corr_id not in pending_map:
        return False
    msg_type = message.type.value if isinstance(message.type, MessageType) else str(message.type)
    if msg_type not in (MessageType.RESPONSE.value, MessageType.ERROR.value):
        return False
    if delivery_topic and (not message.topic or message.topic != delivery_topic):
        logger.warning(
            "Rejected route-mismatched correlated response %s (wire=%r, message.topic=%r)",
            corr_id,
            delivery_topic,
            message.topic,
        )
        return False
    pending = pending_map[corr_id]
    if not pending.admitted:
        return False
    if pending.request_topic:
        allowed_topics = (
            pending.request_topic,
            f"{pending.request_topic}.response",
            f"{pending.request_topic}.error",
        )
        if not message.topic or message.topic not in allowed_topics:
            logger.warning(
                "Rejected topic-mismatched correlated response %s (expected one of %s, got=%r)",
                corr_id,
                allowed_topics,
                message.topic,
            )
            return False
    if pending.tenant_id and message.tenant_id != pending.tenant_id:
        logger.warning(
            "Rejected cross-tenant correlated response %s (expected tenant=%r, got=%r)",
            corr_id,
            pending.tenant_id,
            message.tenant_id,
        )
        return False
    if pending.expected_responder and message.source_node_id != pending.expected_responder:
        logger.warning(
            "Rejected unexpected responder for %s (expected=%r, got=%r)",
            corr_id,
            pending.expected_responder,
            message.source_node_id,
        )
        return False
    if pending.requester_node_id and (
        not message.target_node_id or message.target_node_id != pending.requester_node_id
    ):
        logger.warning(
            "Rejected target-mismatched correlated response %s (expected target=%r, got=%r)",
            corr_id,
            pending.requester_node_id,
            message.target_node_id,
        )
        return False
    pending_map.pop(corr_id, None)
    if not pending.future.done():
        pending.future.set_result(message)
    return True


class Subscription:
    """Represents an active subscription to a topic."""

    def __init__(
        self, topic: str, handler: MessageHandler, sub_id: str, tenant_id: str | None = None
    ) -> None:
        self.topic = topic
        self.handler = handler
        self.id = sub_id
        self.tenant_id = tenant_id
        self._active = True

    @property
    def active(self) -> bool:
        return self._active

    def cancel(self) -> None:
        self._active = False


@runtime_checkable
class MessageBus(Protocol):
    """
    Protocol defining the MessageBus interface.

    All outer serving, edge, perception, and plugin communication uses this
    interface (``InProcessBus``, ``RedisBus``).
    """

    async def publish(self, topic: str, message: Message) -> None:
        """Publish a message to a topic (fire-and-forget)."""
        ...

    async def request(self, topic: str, message: Message, timeout: float = 90.0) -> Message:
        """Send a request and wait for a correlated response."""
        ...

    async def subscribe(
        self, topic: str, handler: MessageHandler, tenant_id: str | None = None
    ) -> Subscription:
        """Subscribe to messages on a topic."""
        ...

    def add_interceptor(
        self, interceptor: Callable[[Message], Coroutine[Any, Any, Message | None]]
    ) -> None:
        """Add a proactive message interceptor."""
        ...

    async def unsubscribe(self, subscription: Subscription) -> None:
        """Remove a subscription."""
        ...

    async def start(self) -> None:
        """Start the bus."""
        ...

    async def stop(self) -> None:
        """Stop the bus and clean up."""
        ...

    def has_subscribers(self, topic: str) -> bool:
        """Check if a topic has any active subscribers."""
        ...


class InProcessBus:
    """
    In-process MessageBus using asyncio.

    All messages are delivered via async queues within a single process.
    For multi-server deployments, swap to ``RedisBus``.
    """

    def __init__(self, queue_size: int = 1000, max_concurrent_handlers: int = 1000) -> None:
        self._subscriptions: dict[str, list[Subscription]] = defaultdict(list)
        self._pending_requests: dict[str, PendingRequest] = {}
        self._queue: asyncio.PriorityQueue[tuple[int, float, str, Message]] = asyncio.PriorityQueue(
            maxsize=queue_size
        )
        self._queue_size = queue_size
        self._running = False
        self._dispatch_task: asyncio.Task[None] | None = None
        self._sub_counter = 0
        self._msg_counter = 0  # Tiebreaker for priority queue ordering
        self.metrics = BusMetrics()
        # Backpressure monitoring
        self._backpressure_warning_threshold = 0.8  # Warn at 80% full
        # Concurrency control: limit simultaneous handler tasks to prevent OOM
        self._handler_semaphore = asyncio.Semaphore(max_concurrent_handlers)
        # Track active handler tasks for graceful shutdown
        self._active_tasks: set[asyncio.Task[Any]] = set()
        # Message interceptors for proactive governance
        self._interceptors: list[Callable[[Message], Coroutine[Any, Any, Message | None]]] = []
        # M11: Bounded set for message deduplication (prevents duplicate dispatch)
        self._seen_message_ids: OrderedDict[str, None] = OrderedDict()
        self._max_seen_ids: int = 10_000
        # M7: Cache of wildcard-only topic patterns for faster matching
        self._wildcard_topics: list[str] = []

    def add_interceptor(
        self, interceptor: Callable[[Message], Coroutine[Any, Any, Message | None]]
    ) -> None:
        """Add an interceptor to evaluate messages before queuing."""
        self._interceptors.append(interceptor)

    async def start(self) -> None:
        """Start the message dispatch loop."""
        if getattr(self, "_running", False):
            return
        self._running = True
        self._dispatch_task = asyncio.create_task(self._dispatch_loop())
        logger.info("InProcessBus started")

    async def stop(self) -> None:
        """Stop the bus and cancel pending requests."""
        # Drain remaining messages before shutting down
        await self.drain(timeout=5.0)

        self._running = False

        # Cancel all pending requests
        for pending in self._pending_requests.values():
            if not pending.future.done():
                pending.future.cancel()
        self._pending_requests.clear()

        # Cancel all active handler tasks to prevent event-loop hang
        for task in list(self._active_tasks):
            if not task.done():
                task.cancel()

        # Wait for all active handler tasks to finish
        if self._active_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._active_tasks, return_exceptions=True),
                    timeout=5.0,
                )
            except (TimeoutError, asyncio.TimeoutError):
                logger.warning(
                    "InProcessBus.stop() timed out waiting for %d active tasks.",
                    len(self._active_tasks),
                )
                for idx, t in enumerate(self._active_tasks):
                    logger.warning("Active Task %d: %s", idx, t)

        self._active_tasks.clear()

        # Stop dispatch loop
        if self._dispatch_task and not self._dispatch_task.done():
            self._dispatch_task.cancel()
            try:
                await self._dispatch_task
            except asyncio.CancelledError:
                pass

        self._subscriptions.clear()
        logger.info("InProcessBus stopped")

    async def drain(self, timeout: float = 5.0) -> None:
        """Wait for the message queue to empty, up to `timeout` seconds.

        This allows in-flight messages to be processed before shutdown,
        preventing silent message loss.
        """
        if not self._running or self._queue.empty():
            return

        logger.info(
            "Draining bus queue (%d messages, timeout=%.1fs)",
            self._queue.qsize(),
            timeout,
        )
        try:
            deadline = asyncio.get_event_loop().time() + timeout
            while not self._queue.empty():
                remaining = deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    logger.warning(
                        "Bus drain timed out with %d messages remaining",
                        self._queue.qsize(),
                    )
                    break
                await asyncio.sleep(0.05)  # Yield to let dispatch loop process
        except Exception:
            logger.warning("Error during bus drain")

    async def _prepare_outbound(self, topic: str, message: Message) -> Message | None:
        """Run running-state, backpressure, and outbound interceptor checks before enqueue."""
        if not self._running:
            self.metrics.record_drop(topic)
            logger.warning("Bus is not running, message dropped: %s", message.id)
            return None

        queue_fullness = self._queue.qsize() / self._queue_size
        if queue_fullness >= self._backpressure_warning_threshold:
            logger.warning(
                "Bus queue at %.0f%% capacity (%d/%d)",
                queue_fullness * 100,
                self._queue.qsize(),
                self._queue_size,
            )

        for interceptor in self._interceptors:
            try:
                new_msg = await interceptor(message)
                if new_msg is None:
                    self.metrics.record_drop(topic)
                    await self._route_to_dlq(message, "interceptor_blocked")
                    return None
                message = new_msg
            except Exception as e:
                logger.error(
                    "Interceptor failed on topic '%s', blocking message. Error: %s", topic, e
                )
                self.metrics.record_drop(topic)
                await self._route_to_dlq(message, f"interceptor_error: {e}")
                return None

        return message

    async def _enqueue_admitted(self, topic: str, message: Message) -> Message:
        self.metrics.record_publish(topic)
        self._msg_counter += 1
        priority_key = -message.priority.value  # CRITICAL=3 → -3 (highest)
        await self._queue.put((priority_key, float(self._msg_counter), topic, message))
        return message

    async def _publish_admitted(self, topic: str, message: Message) -> Message | None:
        """Publish a message if running and admitted by interceptors; return admitted Message or None."""
        prepared = await self._prepare_outbound(topic, message)
        if prepared is None:
            return None
        return await self._enqueue_admitted(topic, prepared)

    async def publish(self, topic: str, message: Message) -> None:
        """Publish a message to all subscribers of a topic, respecting priority."""
        await self._publish_admitted(topic, message)

    async def _route_to_dlq(self, message: Message, reason: str) -> None:
        """Route a dropped message to the Dead Letter Queue (DLQ)."""
        if message.topic == "system.dlq":
            return  # Prevent infinite DLQ loops

        dlq_msg = message.model_copy(
            update={
                "topic": "system.dlq",
                "payload": {
                    **message.payload,
                    "dlq_reason": reason,
                    "original_topic": message.topic,
                },
            }
        )

        # Bypass interceptors and queue directly
        self._msg_counter += 1
        priority_key = -dlq_msg.priority.value
        await self._queue.put((priority_key, float(self._msg_counter), "system.dlq", dlq_msg))

    async def request(self, topic: str, message: Message, timeout: float = 90.0) -> Message:
        """Send a request and wait for a bound correlated response."""
        return await _run_correlated_request(
            self._pending_requests,
            topic,
            message,
            timeout,
            use_admitted_path=type(self).publish is InProcessBus.publish,
            prepare_outbound=self._prepare_outbound,
            enqueue_admitted=self._enqueue_admitted,
            publish=self.publish,
        )

    async def subscribe(
        self, topic: str, handler: MessageHandler, tenant_id: str | None = None
    ) -> Subscription:
        """Subscribe a handler to a topic."""
        self._sub_counter += 1
        sub = Subscription(
            topic=topic, handler=handler, sub_id=f"sub-{self._sub_counter}", tenant_id=tenant_id
        )
        self._subscriptions[topic].append(sub)
        self.metrics.record_subscribe()
        self._rebuild_wildcard_cache()
        logger.debug("Subscribed to '%s' (id=%s)", topic, sub.id)
        return sub

    async def unsubscribe(self, subscription: Subscription) -> None:
        """Remove a subscription."""
        subscription.cancel()
        subs = self._subscriptions[subscription.topic]
        if subscription in subs:
            subs.remove(subscription)
        # M19: Clean up empty topic entries to prevent stale accumulation
        if not subs:
            del self._subscriptions[subscription.topic]
        self.metrics.record_unsubscribe()
        self._rebuild_wildcard_cache()
        logger.debug("Unsubscribed '%s' from '%s'", subscription.id, subscription.topic)

    def has_subscribers(self, topic: str) -> bool:
        """Check if a topic has any active subscribers."""
        return bool(self._subscriptions.get(topic))

    async def _dispatch_loop(self) -> None:
        """Main loop: dequeue messages by priority and dispatch to subscribers."""
        while self._running:
            try:
                priority_key, _counter, topic, message = await self._queue.get()
            except asyncio.CancelledError:
                break

            # TTL enforcement: drop expired messages
            if message.ttl_seconds is not None:
                age = time.time() - message.timestamp.replace(tzinfo=timezone.utc).timestamp()
                if age > message.ttl_seconds:
                    self.metrics.record_drop(topic)
                    logger.debug(
                        "Dropped expired message %s (age=%.1fs, ttl=%.1fs)",
                        message.id,
                        age,
                        message.ttl_seconds,
                    )
                    await self._route_to_dlq(message, "ttl_expired")
                    continue
            # Check if this is a valid correlated response to a pending request
            if resolve_pending_request(self._pending_requests, message, delivery_topic=topic):
                continue  # Delivered to caller future
            await self._dispatch_to_subscribers(topic, message)

    async def _dispatch_to_subscribers(self, topic: str, message: Message) -> None:
        """Dispatch a message to all active subscribers for a topic."""
        # Match exact topic and wildcard patterns
        matching_topics = self._get_matching_topics(topic)

        for match_topic in matching_topics:
            for sub in self._subscriptions.get(match_topic, []):
                if not sub.active:
                    continue

                # Tenant Isolation check
                if sub.tenant_id and sub.tenant_id != "*":
                    msg_tenant = message.tenant_id or "default"
                    if msg_tenant not in (sub.tenant_id, "*", "system") and not topic.startswith(
                        "system."
                    ):
                        continue

                async def _run_handler(
                    s: Subscription = sub, t: str = topic, m: Message = message
                ) -> None:
                    async with self._handler_semaphore:
                        _start = time.monotonic()
                        try:
                            with restore_tenant_ctx(m):
                                with trace_span(
                                    f"handle:{t}", {"topic": t, "node": s.id, "msg_id": m.id}
                                ):
                                    response = await s.handler(m)
                            latency = (time.monotonic() - _start) * 1000
                            self.metrics.record_delivery(t, latency)
                            # If handler returns a response, route it back
                            if response is not None:
                                if response.correlation_id is None:
                                    response.correlation_id = m.id
                                await self.publish(response.topic, response)
                        except Exception as exc:
                            self.metrics.record_error(t)
                            logger.exception(
                                "Error in handler for topic '%s', message %s",
                                t,
                                m.id,
                            )
                            # Route failed messages to DLQ for observability
                            await self._route_to_dlq(m, f"handler_error: {type(exc).__name__}")
                            # Resolve correlated pending request through the validated admission path
                            error_resp = m.create_error(
                                f"Handler error: {type(exc).__name__}"
                            ).model_copy(
                                update={
                                    "source_node_id": m.target_node_id or s.id,
                                    "target_node_id": m.source_node_id,
                                    "tenant_id": m.tenant_id,
                                    "correlation_id": m.correlation_id or m.id,
                                    "topic": f"{t}.error",
                                }
                            )
                            resolve_pending_request(self._pending_requests, error_resp)

                task = asyncio.create_task(_run_handler())
                self._active_tasks.add(task)
                task.add_done_callback(self._active_tasks.discard)

    def _get_matching_topics(self, topic: str) -> list[str]:
        """Get all registered topics that match (exact + wildcard).

        M7: Uses O(1) dict lookup for exact matches (common case)
        and only iterates over cached wildcard patterns.
        """
        matches: list[str] = []

        # O(1) exact match — the most common case
        if topic in self._subscriptions:
            matches.append(topic)

        # Only iterate wildcard patterns, not all registered topics
        for wc_topic in self._wildcard_topics:
            if wc_topic == "*":
                if topic not in matches:  # avoid double-add
                    matches.append(wc_topic)
            elif wc_topic.endswith(".*"):
                prefix = wc_topic[:-2]
                if topic.startswith(prefix) and wc_topic not in matches:
                    matches.append(wc_topic)

        return matches

    def _rebuild_wildcard_cache(self) -> None:
        """Rebuild the wildcard topic cache after subscription changes."""
        self._wildcard_topics = [t for t in self._subscriptions if t == "*" or t.endswith(".*")]

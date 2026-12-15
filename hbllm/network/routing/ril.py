"""
Routing Intelligence Layer (RIL) — The decision engine for message routing.

The RIL evaluates the best transport for each message using a probabilistic
scoring model. It implements the MessageBus protocol so existing nodes can
use it as a drop-in replacement, while internally dispatching across multiple
transports (InProcess, WebSocket, Redis, WebRTC).

The RIL:
  - Chooses the best transport per message.
  - Maintains fallback chains.
  - Attaches ExecutionContext for traceability.
  - Factors in NodeState (load, health) for scoring (Phase 2).
  - Queries NetworkCapabilityRegistry for capability-aware routing (Phase 2).

The RIL MUST NOT:
  - Manage memory sync logic.
  - Handle cognitive decisions.
  - Run discovery logic directly.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from hbllm.network.bus import MessageHandler, Subscription
from hbllm.network.messages import Message
from hbllm.network.routing.context import ExecutionContext
from hbllm.network.transports.base import Transport, TransportState

if TYPE_CHECKING:
    from hbllm.network.discovery.registry import NetworkCapabilityRegistry
    from hbllm.network.node_state import NodeStateEngine

logger = logging.getLogger(__name__)


class RoutingIntelligenceLayer:
    """
    Central routing engine that dispatches messages across multiple transports.

    Implements a scoring model to select the optimal transport per message:

        score = capability_match + latency_score + reliability_score
                + trust_score - load_penalty

    Phase 2 enhancements:
      - NodeState integration: node load_score is applied as a penalty.
      - NetworkCapabilityRegistry integration: if a target capability is specified,
        the RIL queries the registry for the best transport to reach it.

    The RIL exposes the same publish/subscribe/request interface as
    MessageBus, so existing nodes can use it transparently.
    """

    def __init__(self, node_id: str = "local") -> None:
        self.node_id = node_id
        self._transports: dict[str, Transport] = {}
        self._transport_priorities: dict[str, int] = {}
        self._transport_priority: list[str] = []  # Ordered by preference
        self._composite_subscriptions: dict[str, list[tuple[Transport, Subscription]]] = {}
        self._interceptors: list[Callable[[Message], Coroutine[Any, Any, Message | None]]] = []
        self._running = False

        # Phase 2: State awareness (optional, gracefully degrades if not set)
        self._node_state: NodeStateEngine | None = None
        self._capability_registry: NetworkCapabilityRegistry | None = None

    def set_node_state(self, engine: NodeStateEngine) -> None:
        """Attach the NodeState engine for load-aware scoring."""
        self._node_state = engine
        logger.info("RIL: NodeState engine attached (node=%s)", engine.node_id)

    def set_capability_registry(self, registry: NetworkCapabilityRegistry) -> None:
        """Attach the NetworkCapabilityRegistry for capability-aware routing."""
        self._capability_registry = registry
        logger.info("RIL: NetworkCapabilityRegistry attached (%d nodes)", registry.node_count)

    # ── Transport Management ──────────────────────────────────────────

    def register_transport(self, transport: Transport, priority: int = 0) -> None:
        """Register or update a transport with explicit priority (lower = higher preference)."""
        tid = transport.transport_id
        self._transports[tid] = transport
        self._transport_priorities[tid] = int(priority)
        if tid not in self._transport_priority:
            self._transport_priority.append(tid)
        self._transport_priority.sort(
            key=lambda id_: (
                self._transport_priorities.get(id_, 0),
                -self._get_transport_score(id_),
            )
        )
        logger.info(
            "RIL registered transport '%s' (type=%s, priority=%d)",
            tid,
            transport.transport_type,
            priority,
        )

    def deregister_transport(self, transport_id: str) -> None:
        """Remove a transport from the RIL."""
        self._transports.pop(transport_id, None)
        self._transport_priorities.pop(transport_id, None)
        if transport_id in self._transport_priority:
            self._transport_priority.remove(transport_id)
        logger.info("RIL deregistered transport '%s'", transport_id)

    def get_transport(self, transport_id: str) -> Transport | None:
        return self._transports.get(transport_id)

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def start(self) -> None:
        """Start all registered transports."""
        self._running = True
        for transport in self._transports.values():
            try:
                await transport.start()
            except Exception as e:
                logger.error("Failed to start transport '%s': %s", transport.transport_id, e)

        logger.info(
            "RIL started with %d transports: %s",
            len(self._transports),
            list(self._transports.keys()),
        )

    async def stop(self) -> None:
        """Stop all transports and clear composite subscription handles."""
        self._running = False
        self._composite_subscriptions.clear()
        for transport in self._transports.values():
            try:
                await transport.stop()
            except Exception as e:
                logger.error("Failed to stop transport '%s': %s", transport.transport_id, e)

        logger.info("RIL stopped")

    # ── MessageBus-compatible Interface ───────────────────────────────

    def add_interceptor(
        self, interceptor: Callable[[Message], Coroutine[Any, Any, Message | None]]
    ) -> None:
        """Add a proactive message interceptor."""
        self._interceptors.append(interceptor)

    def _prepare_context(self, message: Message) -> tuple[Message, ExecutionContext] | None:
        """Copy message payload before attaching/advancing ExecutionContext with TTL & loop guards."""
        raw_ctx = (
            message.payload.get("_execution_context") if isinstance(message.payload, dict) else None
        )
        if isinstance(raw_ctx, dict):
            try:
                ctx = ExecutionContext.model_validate(raw_ctx)
            except Exception:
                ctx = ExecutionContext(origin_node=self.node_id, origin_transport="ril")
        else:
            ctx = ExecutionContext(origin_node=self.node_id, origin_transport="ril")

        if ctx.is_expired or ctx.has_visited_node(self.node_id):
            return None
        msg_copy = message.model_copy(deep=True)
        return msg_copy, ctx

    async def publish(self, topic: str, message: Message) -> None:
        """Route a message to the best available transport with fallback."""
        if not self._running:
            logger.warning("RIL not running, dropping message %s", message.id)
            return

        # Run interceptors
        for interceptor in self._interceptors:
            try:
                result = await interceptor(message)
                if result is None:
                    return  # Blocked
                message = result
            except Exception as e:
                logger.error("RIL interceptor failed: %s", e)
                return

        prepared = self._prepare_context(message)
        if prepared is None:
            logger.warning(
                "RIL dropped message %s due to ExecutionContext TTL/loop guard", message.id
            )
            return
        msg_out, ctx = prepared

        selected = self._select_transport(topic, msg_out, ctx)
        if selected is None:
            logger.warning(
                "RIL: no transport available for topic '%s', message %s dropped",
                topic,
                msg_out.id,
            )
            return

        ctx.selected_transport = selected.transport_id
        ctx.routing_score = self._get_transport_score(selected.transport_id)
        ctx.add_hop(
            transport_id=selected.transport_id,
            transport_type=selected.transport_type,
            node_id=self.node_id,
        )
        msg_out.payload["_execution_context"] = ctx.model_dump()

        start = time.monotonic()
        try:
            await selected.send(topic, msg_out)
            latency = (time.monotonic() - start) * 1000
            logger.debug(
                "RIL routed '%s' via %s (%.1fms)",
                topic,
                selected.transport_id,
                latency,
            )
        except Exception as e:
            logger.error(
                "RIL: transport '%s' failed for topic '%s': %s. Attempting fallback.",
                selected.transport_id,
                topic,
                e,
            )
            await self._fallback_send(topic, msg_out, ctx, exclude=selected.transport_id)

    async def request(self, topic: str, message: Message, timeout: float = 90.0) -> Message:
        """Route a request to the best transport and wait for a response."""
        if not self._running:
            raise RuntimeError("RIL is not running")

        # Run interceptors (keep explicit block error clear without double-wrapping)
        for interceptor in self._interceptors:
            result = await interceptor(message)
            if result is None:
                raise RuntimeError("Message blocked by interceptor")
            message = result

        prepared = self._prepare_context(message)
        if prepared is None:
            raise RuntimeError(f"ExecutionContext loop/TTL expired for request '{message.id}'")
        msg_out, ctx = prepared

        selected = self._select_transport(topic, msg_out, ctx)
        if selected is None:
            raise RuntimeError(f"No transport available for topic '{topic}'")

        ctx.selected_transport = selected.transport_id
        ctx.add_hop(
            transport_id=selected.transport_id,
            transport_type=selected.transport_type,
            node_id=self.node_id,
        )
        msg_out.payload["_execution_context"] = ctx.model_dump()
        try:
            return await selected.send_request(topic, msg_out, timeout=timeout)
        except Exception as primary_err:
            for tid in self._transport_priority:
                if tid == selected.transport_id or tid in ctx.fallback_path:
                    continue
                alt = self._transports.get(tid)
                if alt and alt.state in (TransportState.CONNECTED, TransportState.DEGRADED):
                    try:
                        ctx.record_fallback(selected.transport_id, str(primary_err))
                        msg_out.payload["_execution_context"] = ctx.model_dump()
                        return await alt.send_request(topic, msg_out, timeout=timeout)
                    except Exception:
                        continue
            raise

    async def subscribe(
        self, topic: str, handler: MessageHandler, tenant_id: str | None = None
    ) -> Subscription:
        """Subscribe across ALL registered transports and return a composite handle owning every subscription."""
        attached: list[tuple[Transport, Subscription]] = []
        try:
            for transport in self._transports.values():
                if hasattr(transport, "subscribe"):
                    sub = await transport.subscribe(topic, handler, tenant_id=tenant_id)
                    attached.append((transport, sub))
        except Exception:
            for tr, sub in attached:
                if hasattr(tr, "unsubscribe"):
                    try:
                        await tr.unsubscribe(sub)
                    except Exception as rollback_err:
                        logger.debug(
                            "[Ril] Subscribe rollback failed on '%s': %s",
                            tr.transport_id,
                            rollback_err,
                        )
            raise

        if not attached:
            raise RuntimeError(f"No transport supports subscriptions for topic '{topic}'")

        composite = Subscription(
            topic=topic,
            handler=handler,
            sub_id=f"ril-sub-{attached[0][1].id}",
            tenant_id=tenant_id,
        )
        self._composite_subscriptions[composite.id] = attached
        return composite

    async def unsubscribe(self, subscription: Subscription) -> None:
        """Idempotently unsubscribe across EVERY transport bound to this composite handle."""
        subscription.cancel()
        bound = self._composite_subscriptions.pop(subscription.id, None)
        if bound is not None:
            for transport, inner_sub in bound:
                if hasattr(transport, "unsubscribe"):
                    try:
                        await transport.unsubscribe(inner_sub)
                    except Exception as e:
                        logger.debug(
                            "[Ril] Unsubscribe error on '%s': %s", transport.transport_id, e
                        )
            return

        for transport in self._transports.values():
            if hasattr(transport, "unsubscribe"):
                try:
                    await transport.unsubscribe(subscription)
                except Exception as e:
                    logger.debug("[Ril] Subscription may not exist on this transport: %s", e)

    def has_subscribers(self, topic: str) -> bool:
        """Check if any transport has subscribers for a topic."""
        return any(t.has_subscribers(topic) for t in self._transports.values())

    # ── Transport Scoring & Selection ─────────────────────────────────

    def _select_transport(
        self,
        topic: str,
        message: Message,
        ctx: ExecutionContext,
    ) -> Transport | None:
        """
        Select the best transport for a message.

        Phase 2 scoring (state-aware):
          1. Prefer InProcess if it has local subscribers for the topic.
          2. If a target capability is specified, query the NetworkCapabilityRegistry
             to find the best transport to reach a node with that capability.
          3. Factor in NodeState load as a penalty.
          4. Fall back to the connected transport with the best score.
        """
        # ── Capability-aware routing (Phase 2) ──
        target_capability = message.payload.get("_target_capability")
        if target_capability and self._capability_registry:
            best_entry = self._capability_registry.find_best_for_capability(
                target_capability, local_only=False
            )
            if best_entry and best_entry.transport_id:
                transport = self._transports.get(best_entry.transport_id)
                if transport and transport.state in (
                    TransportState.CONNECTED,
                    TransportState.DEGRADED,
                ):
                    ctx.capability_required = target_capability
                    ctx.target_node = best_entry.node_id
                    return transport

        # ── Score-based selection ──
        best: Transport | None = None
        best_score = float("-inf")

        for tid in self._transport_priority:
            transport = self._transports.get(tid)
            if transport is None or transport.state not in (
                TransportState.CONNECTED,
                TransportState.DEGRADED,
            ):
                continue

            score = self._score_transport(transport, topic)
            if score > best_score:
                best_score = score
                best = transport

        return best

    def _score_transport(self, transport: Transport, topic: str) -> float:
        """Compute routing score incorporating subscribers, latency, reliability, type, priority, and load."""
        score = 0.0
        metrics = transport.get_metrics()

        # ── Local preference (Execution Authority) ──
        if transport.has_subscribers(topic):
            score += 100.0

        # ── Latency score ──
        if metrics.avg_latency_ms > 0:
            latency_score = max(0.0, 50.0 - metrics.avg_latency_ms)
        else:
            latency_score = 50.0 if transport.transport_type == "inprocess" else 25.0
        score += latency_score

        # ── Reliability score ──
        reliability = 1.0 - metrics.error_rate
        score += reliability * 30.0

        # ── Transport type & explicit registration priority ──
        type_bonuses = {
            "inprocess": 20.0,
            "webrtc": 15.0,
            "redis": 10.0,
            "websocket": 5.0,
        }
        score += type_bonuses.get(transport.transport_type, 0.0)
        score -= float(self._transport_priorities.get(transport.transport_id, 0))

        # ── Load penalty applies only to local inprocess routing ──
        if self._node_state and transport.transport_type == "inprocess":
            score -= self._node_state.load_score * 25.0

        return score

    def _get_transport_score(self, transport_id: str) -> float:
        """Get the current routing score for a transport."""
        transport = self._transports.get(transport_id)
        if transport is None:
            return 0.0
        return self._score_transport(transport, "*")

    async def _fallback_send(
        self,
        topic: str,
        message: Message,
        ctx: ExecutionContext,
        exclude: str,
    ) -> None:
        """Attempt to send via an alternative transport."""
        for tid in self._transport_priority:
            transport = self._transports.get(tid)
            if transport is None or transport.transport_id == exclude or tid in ctx.fallback_path:
                continue
            if transport.state not in (TransportState.CONNECTED, TransportState.DEGRADED):
                continue
            try:
                ctx.record_fallback(exclude, "primary transport send failure")
                message.payload["_execution_context"] = ctx.model_dump()
                await transport.send(topic, message)
                logger.info(
                    "RIL fallback succeeded via '%s' for topic '%s'",
                    transport.transport_id,
                    topic,
                )
                return
            except Exception as e:
                logger.error("RIL fallback '%s' also failed: %s", transport.transport_id, e)

        logger.error("RIL: all transports exhausted for topic '%s'. Message lost.", topic)

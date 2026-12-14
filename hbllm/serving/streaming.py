"""
Cognitive Stream — Async streaming interface for real-time token output.

Platform-agnostic bus-based streaming for any HBLLM brain.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import AsyncIterator
from typing import Any

from hbllm.network.bus import MessageBus, Subscription
from hbllm.network.messages import Message

logger = logging.getLogger(__name__)

_ACTIVE_STREAMS: set[tuple[int, str, str]] = set()


class CognitiveStream:
    """
    Async iterator that streams tokens and embodied signals from the cognitive pipeline.

    Usage:
        stream = CognitiveStream(bus, correlation_id)
        await stream.start()
        async for chunk in stream:
            print(chunk, flush=True)
    """

    def __init__(
        self,
        bus: MessageBus,
        correlation_id: str,
        timeout: float = 120.0,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        session_id: str | None = None,
        allowed_sources: frozenset[str] | set[str] | None = None,
        allowed_topics: frozenset[str] | set[str] | None = None,
        max_queue_size: int = 256,
    ) -> None:
        if not isinstance(correlation_id, str) or not correlation_id.strip():
            raise ValueError("CognitiveStream requires a non-empty correlation_id")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0.0
        ):
            raise ValueError(f"CognitiveStream timeout must be finite > 0, got {timeout!r}")
        if (
            isinstance(max_queue_size, bool)
            or not isinstance(max_queue_size, int)
            or max_queue_size < 1
        ):
            raise ValueError(f"max_queue_size must be >= 1, got {max_queue_size!r}")

        self._bus = bus
        self._corr_id = correlation_id
        self._timeout = float(timeout)
        self._tenant_id = (
            tenant_id.strip() if isinstance(tenant_id, str) and tenant_id.strip() else tenant_id
        )
        self._principal_id = principal_id
        self._session_id = session_id
        self._allowed_sources: frozenset[str] | None = (
            frozenset(allowed_sources) if allowed_sources is not None else None
        )
        self._allowed_topics: frozenset[str] | None = (
            frozenset(allowed_topics) if allowed_topics is not None else None
        )
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=max_queue_size)
        self._done = False
        self._started = False
        self._terminal_enqueued = False
        self._dropped_chunks = 0
        self._stream_key: tuple[int, str, str] | None = None
        self._subscriptions: list[Subscription] = []

    def _enqueue_bounded(self, item: dict[str, Any] | None) -> None:
        """Enqueue item without unbounded growth; reserve space for terminal sentinel."""
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            if item is None:
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    self._queue.put_nowait(None)
                except asyncio.QueueFull:
                    pass
            else:
                self._dropped_chunks += 1

    async def _handle_chunk(self, message: Message) -> Message | None:
        """Capture scoped streaming chunks, internal thoughts, and embodied events from the bus."""
        if self._done or self._terminal_enqueued:
            return None
        if message.correlation_id != self._corr_id:
            return None
        if self._tenant_id is not None and message.tenant_id != self._tenant_id:
            return None
        if (
            self._principal_id is not None
            and getattr(message, "user_id", None) != self._principal_id
        ):
            return None
        if self._session_id is not None and message.session_id != self._session_id:
            return None
        if (
            self._allowed_sources is not None
            and message.source_node_id not in self._allowed_sources
        ):
            return None

        topic = message.topic
        if self._allowed_topics is not None and topic not in self._allowed_topics:
            return None

        if topic == "system.thought":
            thought = message.payload.get("text", "")
            if thought:
                self._enqueue_bounded({"type": "thought", "text": thought})

        elif topic == "sensory.stream.chunk":
            chunk = message.payload.get("text", "")
            if chunk:
                self._enqueue_bounded({"type": "token", "text": chunk})

        elif topic in ("sensory.output", "sensory.stream.end"):
            final = message.payload.get("text", "")
            if final:
                self._enqueue_bounded({"type": "token", "text": final})
            self._terminal_enqueued = True
            self._enqueue_bounded(None)

        elif topic == "embodied.observation":
            self._enqueue_bounded(
                {
                    "type": "embodied_observation",
                    "domain": message.payload.get("domain", "general"),
                    "step": message.payload.get("step", 0),
                    "data": message.payload.get("observation", message.payload),
                }
            )

        elif topic == "embodied.thought":
            thought = message.payload.get("text", "")
            if thought:
                self._enqueue_bounded(
                    {
                        "type": "embodied_thought",
                        "text": thought,
                        "domain": message.payload.get("domain", "general"),
                    }
                )

        elif topic == "embodied.action":
            action = message.payload.get("action", "")
            self._enqueue_bounded(
                {
                    "type": "embodied_action",
                    "action": action,
                    "domain": message.payload.get("domain", "general"),
                    "payload": message.payload,
                }
            )
        return None

    async def start(self) -> None:
        """Subscribe to stream events, internal thoughts, and embodied interactions."""
        if self._started:
            return
        stream_key = (id(self._bus), self._tenant_id or "*", self._corr_id)
        if stream_key in _ACTIVE_STREAMS:
            raise ValueError(f"Duplicate active stream ID: {self._corr_id}")
        _ACTIVE_STREAMS.add(stream_key)
        self._stream_key = stream_key

        topics = [
            "system.thought",
            "sensory.stream.chunk",
            "sensory.stream.end",
            "sensory.output",
            "embodied.observation",
            "embodied.thought",
            "embodied.action",
        ]
        try:
            for topic in topics:
                sub = await self._bus.subscribe(topic, self._handle_chunk)
                self._subscriptions.append(sub)
            self._started = True
        except Exception:
            await self.stop()
            raise

    async def stop(self) -> None:
        """Unsubscribe from all topics, release active key, and wake awaiting consumers."""
        subs = list(self._subscriptions)
        self._subscriptions.clear()
        for sub in subs:
            try:
                if hasattr(self._bus, "unsubscribe"):
                    await self._bus.unsubscribe(sub)
            except Exception as e:
                logger.debug("[Streaming] non-critical error: %s", e)
        if self._stream_key is not None:
            _ACTIVE_STREAMS.discard(self._stream_key)
            self._stream_key = None
        self._started = False
        self._done = True
        if not self._terminal_enqueued:
            self._terminal_enqueued = True
            self._enqueue_bounded(None)

    async def aclose(self) -> None:
        """Explicit async cleanup alias."""
        await self.stop()

    async def __aenter__(self) -> CognitiveStream:
        await self.start()
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.stop()

    def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        return self

    async def __anext__(self) -> dict[str, Any]:
        if self._done and self._queue.empty():
            raise StopAsyncIteration

        try:
            chunk = await asyncio.wait_for(self._queue.get(), timeout=self._timeout)
        except (TimeoutError, asyncio.TimeoutError):
            self._done = True
            await self.stop()
            raise StopAsyncIteration
        except asyncio.CancelledError:
            self._done = True
            await self.stop()
            raise

        if chunk is None:
            self._done = True
            await self.stop()
            raise StopAsyncIteration

        return chunk

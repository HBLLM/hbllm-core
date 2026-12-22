"""
Voice Streaming Bridge — connects ExpressionStream to AudioOutNode.

Provides real-time voice output by intercepting ExpressionStream fragment
callbacks and forwarding completed sentences to AudioOutNode for
sentence-level TTS streaming.

This is the missing link between text generation and voice output:
    ExpressionStream.on_fragment → VoiceStreamBridge → AudioOutNode

Bus Topics:
    sensory.audio.out.stream  → Published (sentence-level TTS requests)
    sensory.stream.end        → Subscribed (to detect response completion)

Usage::

    bridge = VoiceStreamBridge(node_id="voice_bridge")
    await bridge.start(bus)

    # Connect to ExpressionStream:
    expression_stream = ExpressionStream(
        ...,
        on_fragment=bridge.on_fragment,
    )
"""

from __future__ import annotations

import logging
import re
from collections import deque
from dataclasses import dataclass
from typing import Any

from hbllm.network.messages import Message, MessageType
from hbllm.network.node import Node, NodeType

logger = logging.getLogger(__name__)


# ── Configuration ────────────────────────────────────────────────────────────


@dataclass
class VoiceStreamConfig:
    """Configuration for the voice streaming bridge."""

    # Sentence buffering
    min_sentence_length: int = 10  # Skip very short fragments
    max_sentence_length: int = 500  # Split long sentences
    sentence_delay_ms: float = 50.0  # Delay between sentence dispatches

    # Barge-in support
    allow_barge_in: bool = True  # Allow user to interrupt
    barge_in_topic: str = "perception.wake_word.detected"

    # Voice settings
    default_voice_id: str = "af_heart"
    speed: float = 1.0

    # Filtering
    skip_code_blocks: bool = True  # Don't vocalize code blocks
    skip_urls: bool = True  # Don't vocalize raw URLs


# ── Sentence Buffer ──────────────────────────────────────────────────────────


class _SentenceBuffer:
    """Accumulates text fragments and yields complete sentences."""

    def __init__(self, config: VoiceStreamConfig) -> None:
        self._config = config
        self._buffer = ""
        self._sentence_pattern = re.compile(r"(?<=[.!?])\s+|(?<=[.!?])$")

    def add(self, text: str) -> list[str]:
        """Add text and return any complete sentences."""
        self._buffer += text
        sentences: list[str] = []

        # Split on sentence boundaries
        parts = self._sentence_pattern.split(self._buffer)

        if len(parts) > 1:
            # All parts except last are complete sentences
            for part in parts[:-1]:
                cleaned = self._clean(part.strip())
                if cleaned and len(cleaned) >= self._config.min_sentence_length:
                    sentences.append(cleaned)
            self._buffer = parts[-1]

        # Handle buffer overflow
        if len(self._buffer) > self._config.max_sentence_length:
            cleaned = self._clean(self._buffer.strip())
            if cleaned:
                sentences.append(cleaned)
            self._buffer = ""

        return sentences

    def flush(self) -> list[str]:
        """Flush remaining buffer as final sentence."""
        if self._buffer.strip():
            cleaned = self._clean(self._buffer.strip())
            self._buffer = ""
            if cleaned and len(cleaned) >= self._config.min_sentence_length:
                return [cleaned]
        self._buffer = ""
        return []

    def _clean(self, text: str) -> str:
        """Clean text for vocalization."""
        # Remove MCTS Planner headers
        if "[MCTS Planner]" in text:
            if "\n\n" in text:
                parts = text.split("\n\n")
                text = " ".join(parts[1:])
            else:
                return ""

        text = re.sub(
            r"Best path:\s*(?:\[D\d+:\s*Q=\d*(?:\.\d+)?\s*,\s*N=\d+\](?:\s*(?:→|->)\s*)?)+",
            "",
            text,
        )

        if self._config.skip_code_blocks:
            text = re.sub(r"```[\s\S]*?```", " code block omitted ", text)
            text = re.sub(r"`[^`]+`", "", text)

        if self._config.skip_urls:
            text = re.sub(r"https?://\S+", "", text)

        # Remove list numbers/bullets at start of sentences
        text = re.sub(r"(?:^|\s)\d+\.\s+", " ", text)
        text = re.sub(r"(?:^|\s)[-*•]\s+", " ", text)

        # Remove markdown formatting
        text = re.sub(r"[*_~]", "", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()

        return text


# ── Voice Streaming Bridge Node ──────────────────────────────────────────────


class VoiceStreamBridge(Node):
    """Bridges ExpressionStream text output to AudioOutNode voice output.

    Accumulates text fragments from ExpressionStream, extracts complete
    sentences, and dispatches them to AudioOutNode for real-time
    sentence-level TTS synthesis.

    This enables "start speaking as soon as the first sentence is ready"
    behavior, rather than waiting for the full response.
    """

    def __init__(
        self,
        node_id: str = "voice_stream_bridge",
        config: VoiceStreamConfig | None = None,
    ) -> None:
        super().__init__(
            node_id=node_id,
            node_type=NodeType.PERCEPTION,
            capabilities=["voice_streaming", "sentence_tts", "barge_in"],
        )
        self.config = config or VoiceStreamConfig()
        self._buffers: dict[tuple[str, str, str, str], _SentenceBuffer] = {}
        self._active_turns: set[tuple[str, str, str, str]] = set()
        self._interrupted_turns: set[tuple[str, str, str, str]] = set()
        self._active_sessions: set[tuple[str, str, str]] = set()
        self._interrupted_sessions: set[tuple[str, str, str]] = set()
        self._last_dispatched: dict[tuple[str, str, str, str], str] = {}
        self._seen_event_ids: dict[tuple[str, str, str, str], deque[str]] = {}
        self._seen_fragment_ids: dict[tuple[str, str, str, str], deque[str]] = {}
        self._terminated_turns: deque[tuple[str, str, str, str]] = deque(maxlen=256)
        self._terminated_turn_set: set[tuple[str, str, str, str]] = set()

        # Stats
        self._total_sentences: int = 0
        self._total_interruptions: int = 0
        self._deduplicated_sentences: int = 0

    @staticmethod
    def _session_key(
        session_id: str, tenant_id: str = "", principal_id: str = ""
    ) -> tuple[str, str, str]:
        return (str(tenant_id or ""), str(principal_id or ""), str(session_id or "default"))

    @staticmethod
    def _turn_key(
        session_id: str, tenant_id: str = "", principal_id: str = "", turn_id: str = ""
    ) -> tuple[str, str, str, str]:
        return (
            str(tenant_id or ""),
            str(principal_id or ""),
            str(session_id or "default"),
            str(turn_id or ""),
        )

    async def on_start(self) -> None:
        """Subscribe to stream events and barge-in signals."""
        await self.bus.subscribe("sensory.stream.end", self._on_stream_end)

        if self.config.allow_barge_in:
            await self.bus.subscribe(self.config.barge_in_topic, self._on_barge_in)

        logger.info(
            "VoiceStreamBridge started (barge_in=%s)",
            self.config.allow_barge_in,
        )

    def _mark_turn_terminated(self, tkey: tuple[str, str, str, str]) -> None:
        if tkey in self._terminated_turn_set:
            return
        if len(self._terminated_turns) == self._terminated_turns.maxlen:
            evicted = self._terminated_turns.popleft()
            self._terminated_turn_set.discard(evicted)
        self._terminated_turns.append(tkey)
        self._terminated_turn_set.add(tkey)

    def _sync_session_flags(self, skey: tuple[str, str, str]) -> None:
        if not any(tk[:3] == skey for tk in self._active_turns):
            self._active_sessions.discard(skey)
        if not any(tk[:3] == skey for tk in self._interrupted_turns):
            self._interrupted_sessions.discard(skey)

    async def on_stop(self) -> None:
        """Clean up buffers."""
        self._buffers.clear()
        self._active_turns.clear()
        self._interrupted_turns.clear()
        self._active_sessions.clear()
        self._interrupted_sessions.clear()
        logger.info("VoiceStreamBridge stopped")

    async def handle_message(self, message: Message) -> Message | None:
        return None

    # ── Fragment Callback (for ExpressionStream) ─────────────────────────

    async def on_fragment(self, fragment: Any) -> None:
        """Callback for ExpressionStream.on_fragment.

        This method is passed as the ``on_fragment`` callback to
        ExpressionStream, receiving each ThoughtFragment as it's generated.

        Args:
            fragment: A ThoughtFragment with ``.text`` and ``.goal_id``
        """
        text = getattr(fragment, "text", "")
        if not text:
            return

        session_id = getattr(fragment, "session_id", "default")
        tenant_id = str(getattr(fragment, "tenant_id", "") or "")
        principal_id = str(getattr(fragment, "principal_id", "") or "")
        turn_id = str(
            getattr(fragment, "turn_id", "")
            or getattr(fragment, "correlation_id", "")
            or getattr(fragment, "message_id", "")
            or ""
        )
        event_id = str(
            getattr(fragment, "event_id", "")
            or getattr(fragment, "sequence_id", "")
            or getattr(fragment, "seq", "")
            or ""
        )
        skey = self._session_key(session_id, tenant_id, principal_id)
        tkey = self._turn_key(session_id, tenant_id, principal_id, turn_id)

        # MM-032: Reject late fragments arriving after turn termination.
        if turn_id and tkey in self._terminated_turn_set:
            return

        # Check if this turn or session was interrupted
        if tkey in self._interrupted_turns or skey in self._interrupted_sessions:
            return

        # MM-032: Deduplicate retransmitted fragments BEFORE appending to buffer!
        if event_id:
            seen_frags = self._seen_fragment_ids.setdefault(tkey, deque(maxlen=128))
            if event_id in seen_frags:
                self._deduplicated_sentences += 1
                return
            seen_frags.append(event_id)

        # Get or create per-turn buffer so interleaved turns never corrupt each other.
        if tkey not in self._buffers:
            self._buffers[tkey] = _SentenceBuffer(self.config)
        self._active_turns.add(tkey)
        self._active_sessions.add(skey)

        buf = self._buffers[tkey]
        sentences = buf.add(text)

        for idx, sentence in enumerate(sentences):
            chunk_event_id = f"{event_id}#{idx}" if event_id else ""
            await self._dispatch_sentence(
                session_id,
                sentence,
                is_final=False,
                tenant_id=tenant_id,
                principal_id=principal_id,
                turn_id=turn_id,
                event_id=chunk_event_id,
            )

    # ── Bus Event Handlers ───────────────────────────────────────────────

    async def _on_stream_end(self, message: Message) -> None:
        """Handle end of a response stream — emit exactly one final marker per turn (MM-032)."""
        session_id = message.session_id or "default"
        tenant_id = str(getattr(message, "tenant_id", "") or "")
        payload = message.payload or {}
        principal_id = str(payload.get("principal_id") or "")
        turn_id = str(payload.get("turn_id") or getattr(message, "correlation_id", "") or "")
        skey = self._session_key(session_id, tenant_id, principal_id)
        tkey = self._turn_key(session_id, tenant_id, principal_id, turn_id)

        # MM-032: Suppress duplicate terminal events BEFORE any await (race-free).
        if turn_id and tkey in self._terminated_turn_set:
            return
        if turn_id:
            self._mark_turn_terminated(tkey)

        remaining: list[str] = []
        buf = self._buffers.pop(tkey, None)
        if buf is None and not turn_id:
            buf = self._buffers.pop(self._turn_key(session_id, tenant_id, principal_id, ""), None)
        if buf is not None:
            remaining = buf.flush()

        # Clear turn-scoped state only; keep sibling interleaved turns intact.
        self._active_turns.discard(tkey)
        self._interrupted_turns.discard(tkey)
        self._last_dispatched.pop(tkey, None)
        self._seen_event_ids.pop(tkey, None)
        self._seen_fragment_ids.pop(tkey, None)
        self._sync_session_flags(skey)

        if remaining:
            for idx, sentence in enumerate(remaining):
                await self._dispatch_sentence(
                    session_id,
                    sentence,
                    is_final=(idx == len(remaining) - 1),
                    tenant_id=tenant_id,
                    principal_id=principal_id,
                    turn_id=turn_id,
                )
        else:
            await self._dispatch_sentence(
                session_id,
                "",
                is_final=True,
                tenant_id=tenant_id,
                principal_id=principal_id,
                turn_id=turn_id,
            )

    async def _on_barge_in(self, message: Message) -> None:
        """Handle barge-in (user speaking while system is talking)."""
        session_id = message.session_id or "default"
        tenant_id = str(getattr(message, "tenant_id", "") or "")
        payload = message.payload or {}
        principal_id = str(payload.get("principal_id") or "")
        turn_id = str(payload.get("turn_id") or "")
        skey = self._session_key(session_id, tenant_id, principal_id)
        tkey = self._turn_key(session_id, tenant_id, principal_id, turn_id)

        interrupted = False
        if turn_id:
            if tkey in self._active_turns:
                self._interrupted_turns.add(tkey)
                interrupted = True
        elif skey in self._active_sessions:
            for active_tk in [tk for tk in self._active_turns if tk[:3] == skey]:
                self._interrupted_turns.add(active_tk)
            self._interrupted_sessions.add(skey)
            interrupted = True

        if interrupted:
            self._total_interruptions += 1

            logger.info(
                "🔇 Barge-in: interrupted voice stream for session %s",
                session_id,
            )

            # Publish cancellation
            await self.bus.publish(
                "sensory.audio.out.cancel",
                Message(
                    type=MessageType.EVENT,
                    source_node_id=self.node_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    topic="sensory.audio.out.cancel",
                    payload={
                        "reason": "barge_in",
                        "principal_id": principal_id,
                        "turn_id": turn_id,
                    },
                ),
            )

    # ── Sentence Dispatch ────────────────────────────────────────────────

    async def _dispatch_sentence(
        self,
        session_id: str,
        sentence: str,
        is_final: bool,
        *,
        tenant_id: str = "",
        principal_id: str = "",
        turn_id: str = "",
        event_id: str = "",
    ) -> None:
        """Send a sentence to AudioOutNode with event/turn-scoped dedup (MM-032).

        When ``event_id`` is supplied, retries are deduplicated strictly by
        ``(turn_id, event_id)`` so legitimate repeated sentences in the same turn
        are preserved. Empty ``is_final=True`` markers are always emitted.
        """
        tkey = self._turn_key(session_id, tenant_id, principal_id, turn_id)
        norm = " ".join(sentence.strip().split())
        if not norm and not is_final:
            return
        if event_id:
            ev_key = f"{turn_id}:{event_id}"
            seen = self._seen_event_ids.setdefault(tkey, deque(maxlen=64))
            if not is_final and ev_key in seen:
                self._deduplicated_sentences += 1
                return
            seen.append(ev_key)
        else:
            dedup_key = f"{turn_id}:{norm}" if turn_id else norm
            if not is_final and self._last_dispatched.get(tkey) == dedup_key:
                self._deduplicated_sentences += 1
                return
            if norm:
                self._last_dispatched[tkey] = dedup_key
        self._total_sentences += 1

        await self.bus.publish(
            "sensory.audio.out.stream",
            Message(
                type=MessageType.EVENT,
                source_node_id=self.node_id,
                tenant_id=tenant_id,
                session_id=session_id,
                topic="sensory.audio.out.stream",
                payload={
                    "text": sentence,
                    "is_final": is_final,
                    "voice_id": self.config.default_voice_id,
                    "speed": self.config.speed,
                    "sentence_index": self._total_sentences,
                    "principal_id": principal_id,
                    "turn_id": turn_id,
                    "event_id": event_id,
                },
            ),
        )

        logger.debug(
            "📢 Voice dispatch [%s]: '%s' (final=%s)",
            session_id,
            sentence[:60],
            is_final,
        )

    # ── Public API ───────────────────────────────────────────────────────

    def start_session(
        self, session_id: str, *, tenant_id: str = "", principal_id: str = ""
    ) -> None:
        """Explicitly start voice streaming for a scoped session."""
        skey = self._session_key(session_id, tenant_id, principal_id)
        tkey = self._turn_key(session_id, tenant_id, principal_id, "")
        self._buffers[tkey] = _SentenceBuffer(self.config)
        self._active_turns.add(tkey)
        self._active_sessions.add(skey)
        self._interrupted_turns.discard(tkey)
        self._interrupted_sessions.discard(skey)
        self._last_dispatched.pop(tkey, None)

    def stop_session(self, session_id: str, *, tenant_id: str = "", principal_id: str = "") -> None:
        """Stop voice streaming for a scoped session."""
        skey = self._session_key(session_id, tenant_id, principal_id)
        for tk in [k for k in self._buffers if k[:3] == skey]:
            self._buffers.pop(tk, None)
        for tk in [k for k in self._seen_fragment_ids if k[:3] == skey]:
            self._seen_fragment_ids.pop(tk, None)
        for tk in [k for k in self._seen_event_ids if k[:3] == skey]:
            self._seen_event_ids.pop(tk, None)
        for tk in [k for k in self._last_dispatched if k[:3] == skey]:
            self._last_dispatched.pop(tk, None)
        for tk in [k for k in self._active_turns if k[:3] == skey]:
            self._active_turns.discard(tk)
        for tk in [k for k in self._interrupted_turns if k[:3] == skey]:
            self._interrupted_turns.discard(tk)
        self._active_sessions.discard(skey)
        self._interrupted_sessions.discard(skey)

    def is_active(self, session_id: str, *, tenant_id: str = "", principal_id: str = "") -> bool:
        """Check if a scoped session has active voice streaming."""
        return self._session_key(session_id, tenant_id, principal_id) in self._active_sessions

    def stats(self) -> dict[str, Any]:
        """Return bridge statistics."""
        return {
            "active_sessions": len(self._active_sessions),
            "total_sentences_dispatched": self._total_sentences,
            "total_interruptions": self._total_interruptions,
            "barge_in_enabled": self.config.allow_barge_in,
        }

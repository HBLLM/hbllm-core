"""
Conversation Turn Manager — full-duplex audio state machine.

Manages the flow of a voice conversation:
    IDLE → LISTENING → PROCESSING → SPEAKING → LISTENING → ...

Handles:
    - Wake word activation (IDLE → LISTENING)
    - End-of-utterance detection (LISTENING → PROCESSING)
    - Barge-in interruption (SPEAKING → LISTENING, cancels TTS)
    - Silence timeout (LISTENING → IDLE after no speech)
    - Concurrent audio I/O (listen while speaking for barge-in)

Integrates with:
    - AudioInputNode (STT)
    - AudioOutputNode (TTS)
    - WakeWordDetector
    - AutonomyCore (proactive speech)
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.network.messages import Message, MessageType
from hbllm.network.node import Node, NodeType

logger = logging.getLogger(__name__)


class TurnState(StrEnum):
    """Conversation turn states."""

    IDLE = "idle"  # Not in conversation — waiting for wake word
    LISTENING = "listening"  # Capturing user speech
    PROCESSING = "processing"  # Brain is thinking
    SPEAKING = "speaking"  # TTS output active
    INTERRUPTED = "interrupted"  # User barged in during speech


@dataclass
class _TurnSessionState:
    """Isolated per-(tenant_id, session_id) voice conversation turn state (MM-033)."""

    tenant_id: str
    session_id: str
    state: TurnState = TurnState.IDLE
    state_since: float = field(default_factory=time.monotonic)
    turn_count: int = 0
    timeout_task: asyncio.Task[Any] | None = None


class ConversationTurnManager(Node):
    """
    State machine that orchestrates full-duplex voice conversation per (tenant, session).

    Subscribes to:
        - sensory.wake_word      → IDLE → LISTENING
        - sensory.transcription  → LISTENING → PROCESSING
        - sensory.output         → PROCESSING → SPEAKING
        - sensory.audio.chunk    → tracks TTS progress
        - sensory.audio.stream   → detects barge-in during SPEAKING

    Publishes:
        - conversation.state_change   → state transition notifications
        - sensory.audio.out           → TTS requests
        - sensory.audio.interrupt     → cancel TTS on barge-in
    """

    # Configuration
    IDLE_TIMEOUT_S = 30.0  # Return to IDLE after this much silence in LISTENING
    PROCESSING_TIMEOUT_S = 30.0  # Abort if brain doesn't respond
    SPEAKING_BARGE_IN_THRESHOLD = 0.3  # VAD probability to trigger barge-in
    CONTINUOUS_LISTEN = True  # Stay in LISTENING after SPEAKING (no wake word needed)

    def __init__(self, node_id: str = "conversation_turn") -> None:
        super().__init__(
            node_id=node_id,
            node_type=NodeType.PERCEPTION,
            capabilities=["turn_management", "barge_in", "conversation_state"],
        )
        self._sessions: dict[tuple[str, str, str, str], _TurnSessionState] = {}
        self._last_key: tuple[str, str, str, str] | None = None
        self._state = TurnState.IDLE
        self._state_since = time.monotonic()
        self._current_session: str | None = None
        self._speaking_task: asyncio.Task[Any] | None = None
        self._timeout_task: asyncio.Task[Any] | None = None
        self._turn_count = 0

    def _session_key(self, msg: Message) -> tuple[str, str, str, str]:
        tenant_id = msg.tenant_id or "default"
        principal_id = str(msg.payload.get("principal_id") or "")
        session_id = msg.session_id or f"voice_{tenant_id}_default"
        device_id = str(msg.device_id or "default")
        return (tenant_id, principal_id, session_id, device_id)

    def _get_session(self, key: tuple[str, str, str, str]) -> _TurnSessionState:
        sess = self._sessions.get(key)
        if sess is None:
            sess = _TurnSessionState(tenant_id=key[0], session_id=key[2])
            self._sessions[key] = sess
        return sess

    def _sync_compat_fields(self, sess: _TurnSessionState) -> None:
        self._last_key = (sess.tenant_id, "", sess.session_id, "default")
        self._state = sess.state
        self._state_since = sess.state_since
        self._current_session = sess.session_id
        self._turn_count = sess.turn_count
        self._timeout_task = sess.timeout_task

    @property
    def state(self) -> TurnState:
        if self._last_key is not None and self._last_key in self._sessions:
            return self._sessions[self._last_key].state
        return self._state

    def get_session_state(
        self,
        tenant_id: str,
        session_id: str,
        *,
        principal_id: str = "",
        device_id: str = "default",
    ) -> TurnState:
        """Return isolated turn state for ``(tenant_id, principal_id, session_id, device_id)``."""
        sess = self._sessions.get((tenant_id, principal_id, session_id, device_id or "default"))
        return sess.state if sess is not None else TurnState.IDLE

    # ── Lifecycle ────────────────────────────────────────────────────────

    async def on_start(self) -> None:
        """Subscribe to all conversation-relevant topics."""
        logger.info("ConversationTurnManager starting (state=IDLE)")
        await self.bus.subscribe("sensory.wake_word", self._on_wake_word)
        await self.bus.subscribe("sensory.transcription", self._on_transcription)
        await self.bus.subscribe("sensory.output", self._on_brain_output)
        await self.bus.subscribe("sensory.audio.chunk", self._on_tts_chunk)
        await self.bus.subscribe("sensory.tts.done", self._on_tts_done)
        await self.bus.subscribe("conversation.force_idle", self._on_force_idle)

    async def on_stop(self) -> None:
        logger.info("ConversationTurnManager stopping")
        for sess in self._sessions.values():
            if sess.timeout_task:
                sess.timeout_task.cancel()
        if self._timeout_task:
            self._timeout_task.cancel()
        if self._speaking_task:
            self._speaking_task.cancel()

    async def handle_message(self, message: Message) -> Message | None:
        return None

    # ── State Transitions ────────────────────────────────────────────────

    async def _transition(
        self,
        new_state: TurnState,
        reason: str = "",
        *,
        session: _TurnSessionState | None = None,
    ) -> None:
        """Perform a scoped state transition with logging and notification."""
        if session is None:
            key = self._last_key or ("default", "", self._current_session or "default", "")
            session = self._get_session(key)
        old = session.state
        if old == new_state:
            return

        session.state = new_state
        session.state_since = time.monotonic()

        logger.info(
            "Turn state: %s → %s (reason=%s, tenant=%s, session=%s)",
            old.value,
            new_state.value,
            reason,
            session.tenant_id,
            session.session_id,
        )

        # Cancel any pending timeout for this session only
        if session.timeout_task and not session.timeout_task.done():
            session.timeout_task.cancel()
            session.timeout_task = None

        # Publish state change scoped to tenant + session
        await self.bus.publish(
            "conversation.state_change",
            Message(
                type=MessageType.EVENT,
                source_node_id=self.node_id,
                tenant_id=session.tenant_id,
                session_id=session.session_id,
                topic="conversation.state_change",
                payload={
                    "old_state": old.value,
                    "new_state": new_state.value,
                    "reason": reason,
                    "turn_count": session.turn_count,
                },
            ),
        )

        # Start appropriate timeout
        if new_state == TurnState.LISTENING:
            session.timeout_task = asyncio.create_task(self._idle_timeout(session))
        elif new_state == TurnState.PROCESSING:
            session.timeout_task = asyncio.create_task(self._processing_timeout(session))
        self._sync_compat_fields(session)

    # ── Event Handlers ───────────────────────────────────────────────────

    async def _on_wake_word(self, msg: Message) -> None:
        """Wake word detected — start listening."""
        sess = self._get_session(self._session_key(msg))
        if sess.state == TurnState.IDLE:
            sess.turn_count = 0
            await self._transition(TurnState.LISTENING, "wake_word", session=sess)
        elif sess.state == TurnState.SPEAKING:
            # Barge-in: user said wake word while we're speaking
            await self._handle_barge_in("wake_word", session=sess)

    async def _on_transcription(self, msg: Message) -> None:
        """Speech transcribed — send to brain for processing."""
        sess = self._get_session(self._session_key(msg))
        if sess.state != TurnState.LISTENING:
            return

        text = msg.payload.get("text", "").strip()
        if not text:
            return

        sess.turn_count += 1
        await self._transition(TurnState.PROCESSING, "transcription_received", session=sess)

        # Forward to brain pipeline preserving tenant & session scope
        await self.bus.publish(
            "router.query",
            Message(
                type=MessageType.QUERY,
                source_node_id=self.node_id,
                tenant_id=sess.tenant_id,
                session_id=sess.session_id,
                topic="router.query",
                payload={
                    "text": text,
                    "source": "voice",
                    "turn_number": sess.turn_count,
                    "speaker_id": msg.payload.get("speaker_id", "unknown"),
                    "speaker_name": msg.payload.get("speaker_name", ""),
                },
                correlation_id=msg.correlation_id,
            ),
        )

    async def _on_brain_output(self, msg: Message) -> None:
        """Brain produced a response — speak it."""
        sess = self._get_session(self._session_key(msg))
        if sess.state != TurnState.PROCESSING:
            return

        response_text = msg.payload.get("response", "") or msg.payload.get("text", "")
        if not response_text:
            # Empty response — go back to listening
            if self.CONTINUOUS_LISTEN:
                await self._transition(TurnState.LISTENING, "empty_response", session=sess)
            else:
                await self._transition(TurnState.IDLE, "empty_response", session=sess)
            return

        await self._transition(TurnState.SPEAKING, "brain_responded", session=sess)

        # Request TTS preserving tenant & session scope
        await self.bus.publish(
            "sensory.audio.out",
            Message(
                type=MessageType.QUERY,
                source_node_id=self.node_id,
                tenant_id=sess.tenant_id,
                session_id=sess.session_id,
                topic="sensory.audio.out",
                payload={
                    "text": response_text,
                    "stream": True,  # Sentence-level streaming for low latency
                },
                correlation_id=msg.correlation_id,
            ),
        )

    async def _on_tts_chunk(self, msg: Message) -> None:
        """TTS audio chunk generated — track progress."""
        sess = self._get_session(self._session_key(msg))
        if sess.state != TurnState.SPEAKING:
            return

        is_final = msg.payload.get("is_final", False)
        if is_final:
            await self._on_tts_done(msg)

    async def _on_tts_done(self, msg: Message) -> None:
        """TTS finished speaking — return to listening or idle."""
        sess = self._get_session(self._session_key(msg))
        if sess.state != TurnState.SPEAKING:
            return

        if self.CONTINUOUS_LISTEN:
            await self._transition(TurnState.LISTENING, "tts_complete", session=sess)
        else:
            await self._transition(TurnState.IDLE, "tts_complete", session=sess)

    async def _on_force_idle(self, msg: Message) -> None:
        """Force return to idle (e.g., user said 'stop' or timeout)."""
        sess = self._get_session(self._session_key(msg))
        await self._transition(TurnState.IDLE, "forced", session=sess)

    # ── Barge-in ─────────────────────────────────────────────────────────

    async def _handle_barge_in(
        self, reason: str, *, session: _TurnSessionState | None = None
    ) -> None:
        """User interrupted during speech — cancel TTS and listen."""
        if session is None:
            key = self._last_key or ("default", "", self._current_session or "default", "")
            session = self._get_session(key)
        logger.info("Barge-in detected (reason=%s, tenant=%s)", reason, session.tenant_id)

        # Cancel TTS playback
        await self.bus.publish(
            "sensory.audio.interrupt",
            Message(
                type=MessageType.EVENT,
                source_node_id=self.node_id,
                tenant_id=session.tenant_id,
                session_id=session.session_id,
                topic="sensory.audio.interrupt",
                payload={"reason": reason},
            ),
        )

        await self._transition(TurnState.LISTENING, f"barge_in:{reason}", session=session)

    # ── Timeouts ─────────────────────────────────────────────────────────

    async def _idle_timeout(self, session: _TurnSessionState | None = None) -> None:
        """Return to IDLE if no speech detected within timeout."""
        try:
            await asyncio.sleep(self.IDLE_TIMEOUT_S)
            target = session or (self._sessions.get(self._last_key) if self._last_key else None)
            if target is not None and target.state == TurnState.LISTENING:
                await self._transition(TurnState.IDLE, "silence_timeout", session=target)
        except asyncio.CancelledError:
            pass

    async def _processing_timeout(self, session: _TurnSessionState | None = None) -> None:
        """Abort processing if brain doesn't respond."""
        try:
            await asyncio.sleep(self.PROCESSING_TIMEOUT_S)
            target = session or (self._sessions.get(self._last_key) if self._last_key else None)
            if target is not None and target.state == TurnState.PROCESSING:
                logger.warning(
                    "Processing timeout — brain didn't respond in %.0fs", self.PROCESSING_TIMEOUT_S
                )
                if self.CONTINUOUS_LISTEN:
                    await self._transition(
                        TurnState.LISTENING, "processing_timeout", session=target
                    )
                else:
                    await self._transition(TurnState.IDLE, "processing_timeout", session=target)
        except asyncio.CancelledError:
            pass

    # ── Status ───────────────────────────────────────────────────────────

    def snapshot(self) -> dict[str, Any]:
        """Current conversation state snapshot."""
        return {
            "state": self.state.value,
            "state_duration_s": round(time.monotonic() - self._state_since, 1),
            "session_id": self._current_session,
            "turn_count": self._turn_count,
            "active_sessions": len(self._sessions),
            "continuous_listen": self.CONTINUOUS_LISTEN,
        }

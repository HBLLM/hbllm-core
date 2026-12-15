"""
Message types for inter-node communication.

All communication between nodes happens via strongly-typed messages.
This ensures consistency whether the bus is in-process or distributed.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum, StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MessageType(StrEnum):
    """Types of messages that can be sent between nodes."""

    # Queries & responses
    QUERY = "query"
    RESPONSE = "response"
    ERROR = "error"
    EVENT = "event"

    # Routing
    ROUTE_REQUEST = "route_request"
    ROUTE_DECISION = "route_decision"

    # Task planning
    TASK = "task"
    TASK_DECOMPOSE = "task_decompose"
    TASK_ASSIGNMENT = "task_assignment"
    TASK_RESULT = "task_result"
    TASK_AGGREGATE = "task_aggregate"

    # Direct Control
    COMMAND = "command"
    INSTRUCTION = "instruction"

    # Memory operations
    MEMORY_STORE = "memory_store"
    MEMORY_SEARCH = "memory_search"
    MEMORY_RESULT = "memory_result"

    # Health & lifecycle
    HEARTBEAT = "heartbeat"
    HEARTBEAT_ACK = "heartbeat_ack"
    NODE_REGISTERED = "node_registered"
    NODE_DEREGISTERED = "node_deregistered"

    # Learning
    FEEDBACK = "feedback"
    LEARNING_UPDATE = "learning_update"
    # Self-Expansion
    SPAWN_REQUEST = "spawn_request"
    SPAWN_COMPLETE = "spawn_complete"

    # AGI / Self-Improvement
    SYSTEM_IMPROVE = "system_improve"
    SALIENCE_SCORE = "salience_score"

    # Session lifecycle (Gateway ↔ Executive)
    SESSION_START = "session_start"
    SESSION_MESSAGE = "session_message"
    SESSION_RESPONSE = "session_response"
    SESSION_END = "session_end"
    SESSION_MIGRATE = "session_migrate"

    # Workspace management
    WORKSPACE_SWITCH = "workspace_switch"
    WORKSPACE_CREATED = "workspace_created"

    # EventBus — background system events (separate from ConversationBus)
    BACKGROUND_EVENT = "background_event"
    OPPORTUNITY = "opportunity"
    SCHEDULED_TASK = "scheduled_task"


class Priority(int, Enum):
    """Message priority levels for queue ordering (lower value = higher priority)."""

    LOW = 0  # Background tasks, analytics
    NORMAL = 1  # Standard user messages
    HIGH = 2  # System commands, health checks
    CRITICAL = 3  # Safety-critical, emergency shutdown


class Message(BaseModel):
    """Base message for all inter-node communication."""

    model_config = ConfigDict(validate_assignment=False)

    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: MessageType
    source_node_id: str
    target_node_id: str | None = None  # None = broadcast
    tenant_id: str = "default"  # Phase 9.5: Multi-tenant isolation
    user_id: str = "default"  # Hierarchical identity
    device_id: str = "default"  # Edge tracking
    session_id: str = "default"  # Phase 9.5: Session correlation
    topic: str
    payload: dict[str, Any] = Field(default_factory=dict)
    priority: Priority = Priority.NORMAL
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    correlation_id: str | None = None  # Links request → response
    ttl_seconds: float | None = None  # Time-to-live
    is_security_cleared: bool = False  # Set by proactive interceptors
    signature_version: str = "2"  # Signature envelope version
    signature: str | None = None  # Ed25519 signature over canonical envelope
    vector_clock: dict[str, int] | None = None  # For causality tracking

    def create_response(
        self,
        payload: dict[str, Any],
        msg_type: MessageType = MessageType.RESPONSE,
    ) -> Message:
        """Create a response message correlated to this message."""
        return Message.model_construct(
            id=str(uuid.uuid4()),
            type=msg_type,
            source_node_id=self.target_node_id or self.source_node_id,
            target_node_id=self.source_node_id,
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            device_id=self.device_id,
            session_id=self.session_id,
            topic=f"{self.topic}.response",
            payload=payload,
            priority=Priority.NORMAL,
            timestamp=datetime.now(timezone.utc),
            correlation_id=self.id,
            ttl_seconds=None,
            is_security_cleared=False,
            signature_version="2",
            signature=None,
            vector_clock=None,
        )

    @property
    def legacy_signable_data_v1(self) -> bytes:
        """Legacy v1 signature base (ID, Type, Source, Payload only)."""
        payload_str = json.dumps(self.payload, sort_keys=True, separators=(",", ":"))
        data = f"{self.id}|{self.type}|{self.source_node_id}|{payload_str}"
        return data.encode("utf-8")

    @property
    def signable_data(self) -> bytes:
        """Canonical v2 signing base covering routing, identity, freshness, and payload.

        Explicitly excludes ``signature`` and server-only ``is_security_cleared``.
        """
        if self.signature_version == "1":
            return self.legacy_signable_data_v1
        envelope = {
            "v": self.signature_version,
            "id": self.id,
            "type": str(self.type),
            "source_node_id": self.source_node_id,
            "target_node_id": self.target_node_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "device_id": self.device_id,
            "session_id": self.session_id,
            "topic": self.topic,
            "priority": int(self.priority),
            "timestamp": self.timestamp.isoformat(),
            "correlation_id": self.correlation_id,
            "ttl_seconds": self.ttl_seconds,
            "payload": self.payload,
            "vector_clock": self.vector_clock,
        }
        return json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def create_error(self, error: str, code: str = "UNKNOWN") -> Message:
        """Create an error response."""
        return Message.model_construct(
            id=str(uuid.uuid4()),
            type=MessageType.ERROR,
            source_node_id=self.target_node_id or "system",
            target_node_id=self.source_node_id,
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            device_id=self.device_id,
            session_id=self.session_id,
            topic=f"{self.topic}.error",
            payload={"error": error, "code": code},
            priority=Priority.NORMAL,
            timestamp=datetime.now(timezone.utc),
            correlation_id=self.id,
            ttl_seconds=None,
            is_security_cleared=False,
            signature_version="2",
            signature=None,
            vector_clock=None,
        )


# ----- Domain-specific message payloads -----


class QueryPayload(BaseModel):
    """Payload for user queries routed to domain modules."""

    text: str
    context: list[dict[str, Any]] | dict[str, Any] | None = Field(
        default_factory=list,
        description="Conversation history as a list of message dicts (role + content) or enriched context dict.",
    )
    media: list[dict[str, Any]] = Field(default_factory=list)  # Multimodal items (images/audio)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RouteDecisionPayload(BaseModel):
    """Payload for routing decisions from the cognitive router."""

    target_modules: list[str]
    confidence_scores: dict[str, float]
    detected_intent: str
    requires_planning: bool = False
    sub_tasks: list[dict[str, Any]] = Field(default_factory=list)


class MemorySearchPayload(BaseModel):
    """Payload for memory search requests."""

    query_text: str | None = None
    embedding: list[float] | None = None
    memory_type: str = "semantic"  # semantic, episodic, procedural
    scope: str | None = None  # working, episodic, semantic, sensitive
    top_k: int = 5
    domain_filter: str | None = None


class MemoryStorePayload(BaseModel):
    """Payload for memory storage requests."""

    session_id: str = "default_session"
    role: str  # "user" or "assistant"
    content: str
    domain: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tenant_id: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    scope: str = "episodic"
    parent_memory_id: str | None = None


class MemoryRetrievePayload(BaseModel):
    """Payload for memory retrieval requests."""

    session_id: str = "default_session"
    limit: int = 10
    tenant_id: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    scope: str | None = None


class FeedbackPayload(BaseModel):
    """Payload for user feedback on responses."""

    message_id: str
    rating: int  # -1 (bad), 0 (neutral), 1 (good)
    prompt: str | None = None
    response: str | None = None
    comment: str | None = None
    module_id: str | None = None


class HeartbeatPayload(BaseModel):
    """Payload for health check heartbeats."""

    node_id: str
    status: str = "healthy"
    uptime_seconds: float = 0.0
    capabilities: list[str] = Field(default_factory=list)
    load: float = 0.0  # 0.0 - 1.0


class SpawnRequestPayload(BaseModel):
    """Payload to request the creation of a new domain module."""

    topic: str
    trigger_query: str
    confidence_score: float
    tenant_id: str | None = None
    user_id: str | None = None
    device_id: str | None = None
    lora_rank: int | None = None  # Override rank (4, 8, 16, 32, 64)


class SystemImprovePayload(BaseModel):
    """Payload to trigger offline self-improvement on a weak domain."""

    domain: str
    reasoning: str
    dataset_path: str


class TaskAssignmentPayload(BaseModel):
    """Payload for delegating high-level instructions between nodes."""

    task_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    instruction: str
    context: dict[str, Any] = Field(default_factory=dict)
    priority: Priority = Priority.NORMAL
    deadline: datetime | None = None

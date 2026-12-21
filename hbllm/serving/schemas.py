"""Pydantic request and response schemas for the HBLLM HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Incoming chat message from a tenant."""

    tenant_id: str = Field(default="", description="Unique tenant identifier (overridden by JWT)")
    user_id: str = Field(default="", description="User identifier (overridden by JWT)")
    device_id: str = Field(default="", description="Device identifier (overridden by JWT)")
    session_id: str = Field(default="default_session", description="Session identifier")
    text: str = Field(..., min_length=1, description="User message text")
    model_size: str = Field(default="125M", description="Model size to use")
    provider: str | None = Field(
        default=None, description="LLM provider override (openai, anthropic, local)"
    )
    system_prompt: str | None = Field(default=None, description="Optional system prompt")


class FederatedEnvelopeRequest(BaseModel):
    """Encapsulated cryptographic intent envelope for P2P Federation.

    The envelope dict is validated by EnvelopeCipher.verify_envelope() which
    checks signature provenance and replay timestamps. We keep it as a dict
    here because the federation layer owns the schema (topic, data, timestamp,
    sender, recipient).
    """

    envelope: dict[str, Any] = Field(
        ...,
        description="The signed envelope containing the sender ID, timestamp, and target intent payload.",
    )
    signature: str = Field(
        ..., min_length=1, description="Hex-encoded Ed25519 signature of the serialized envelope."
    )


class ChatResponse(BaseModel):
    """Response from the cognitive pipeline."""

    tenant_id: str
    user_id: str = "default"
    device_id: str = "default"
    session_id: str
    correlation_id: str
    response_text: str
    source_node: str = "decision"
    confidence: float | None = None
    provider_used: str | None = None
    usage: dict[str, int] | None = None
    intervention_id: str | None = None
    pending_intervention: bool = False
    turn_status: str | None = None


class OpenAIMessage(BaseModel):
    role: str
    content: str
    name: str | None = None


class OpenAICompletionRequest(BaseModel):
    model: str = "hbllm-125m"
    messages: list[OpenAIMessage]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    user: str | None = None
    session_id: str | None = None


class HealthResponse(BaseModel):
    """Server health check response."""

    status: str = "healthy"
    nodes_registered: int = 0
    bus_type: str = "in_process"
    provider_mode: str = "full"  # 'full' (brain) or 'provider' (external LLM)


class LargeIOIngestRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    target_span_bytes: int = Field(default=6144, ge=256, le=65536)
    overlap_bytes: int = Field(default=256, ge=0, le=8192)
    max_spans_per_section: int = Field(default=12, ge=1, le=256)


class LargeIOQueryRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    query: str = ""
    mode: str = "local"
    top_k: int = Field(default=8, ge=1, le=128)
    max_bundle_tokens: int = Field(default=4096, ge=128, le=32768)
    enum_pattern: str | None = Field(default=None, max_length=512)
    agg_pattern: str | None = Field(default=None, max_length=512)
    seed_symbols: list[str] = Field(default_factory=list)
    use_transducer: bool = False


class LargeIOCompileRequest(BaseModel):
    blueprint_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    title: str = "Compiled Artifact"
    target_format: str = "markdown"
    units: list[dict[str, Any]] = Field(..., max_length=256)
    contracts: list[dict[str, Any]] = Field(default_factory=list, max_length=256)
    use_transducer: bool = False
    keep_in_memory: bool = True


class LargeIOMathDiscoveryRequest(BaseModel):
    doc_id: str = Field(..., min_length=1)
    discover_theories: bool = True
    max_proofs: int = Field(default=12, ge=1, le=100)
    max_vars: int = Field(default=3, ge=1, le=6)
    compile_report: bool = False


class MathEvalRequest(BaseModel):
    expression: str | None = Field(default=None, max_length=4096)
    term: dict[str, Any] | None = None
    rules: list[dict[str, Any]] = Field(default_factory=list, max_length=128)
    variables: dict[str, float] | None = None
    fuel: int = Field(default=256, ge=1, le=10000)


class KernelAgentRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1)
    agent_id: str | None = None
    capabilities: list[str] = Field(default_factory=lambda: ["general"])
    endpoint: str = "local://in-process"
    metadata: dict[str, Any] = Field(default_factory=dict)


class KernelAgentDelegateRequest(BaseModel):
    description: str = Field(..., min_length=1)
    agent_id: str | None = None
    required_capabilities: list[str] = Field(default_factory=list)
    input_data: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = 30.0
    priority: int = 0


class FeedbackRequest(BaseModel):
    """User feedback on a response, execution, skill, or policy (ADR 010)."""

    tenant_id: str = Field(..., description="Tenant who sent the feedback")
    message_id: str = Field(..., description="Correlation ID of the response being rated")
    rating: int = Field(
        ...,
        ge=-1,
        le=1,
        description="-1 (bad), 0 (neutral), 1 (good).",
    )
    feedback_type: str = Field(
        default="reward",
        description="reward | correction | preference | clarification",
    )
    execution_id: str | None = Field(default=None, description="Linked command/execution ID")
    skill_id: str | None = Field(default=None, description="Target SkillNode ID")
    rule_id: str | None = Field(default=None, description="Target LearnedRuleNode ID")
    intervention_id: str | None = Field(default=None, description="Linked HITL intervention ID")
    prompt: str | None = Field(default=None, description="Original prompt text")
    response: str | None = Field(default=None, description="Response text that was rated")
    comment: str | None = Field(default=None, description="Optional user comment")
    corrected_action: dict[str, Any] | None = Field(
        default=None, description="Corrected capability + params payload"
    )
    corrected_response: str | None = Field(default=None, description="Corrected response text")
    preference_dimension: str | None = Field(
        default=None, description="Soft Tier-3 ValueNode dimension"
    )
    preference_weight: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Explicit preference weight [0.0, 1.0]"
    )
    scope_level: str = Field(
        default="user", description="Personalization scope: user | device | tenant"
    )
    device_id: str | None = Field(default=None, description="Optional device scope ID")
    fuzzy_target: dict[str, Any] | None = Field(
        default=None,
        description="Personal fuzzy threshold payload ({target_id, value, contextual_scope?})",
    )
    hard_policy: dict[str, Any] | None = Field(
        default=None, description="ADMIN-only Tier-2 LOCAL_OWNER_POLICY ConstraintNode spec"
    )
    clarification: dict[str, Any] | None = Field(
        default=None, description="Concept clarification payload ({concept, definition, domain})"
    )


class SyncEpisodicRequest(BaseModel):
    """Batch of episodic memories to sync upstream."""

    memories: list[dict[str, Any]] = Field(
        ..., description="List of episodic memory dictionaries to append"
    )


class SyncSemanticRequest(BaseModel):
    """Batch of semantic knowledge items to sync upstream."""

    knowledge_items: list[dict[str, Any]] = Field(
        ..., description="List of knowledge items to append"
    )


class WebRTCOfferRequest(BaseModel):
    """SDP offer from an edge device for a high-bandwidth data channel."""

    sdp: str = Field(..., description="Session Description Protocol payload")
    type: str = Field(..., description="Should be 'offer'")

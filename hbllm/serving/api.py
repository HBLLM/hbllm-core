"""
FastAPI HTTP Server for the HBLLM Cognitive Architecture.

Exposes the full brain pipeline (Router → Workspace → Domain Modules →
Critic → Decision) as REST endpoints with multi-tenant session isolation.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import logging
import math
import os
import uuid
from contextlib import asynccontextmanager

# Sanitize proxy environment variables to prevent httpx/urllib crashing on ::1 IPv6 address
from hbllm.utils.env_sanitize import sanitize_proxy_env

sanitize_proxy_env()
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hbllm.serving.prompt_context import ChatContext

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from hbllm.config import HBLLMCoreConfig
from hbllm.network.messages import Message, MessageType, QueryPayload
from hbllm.security.audit_trail import AuditTrail
from hbllm.serving.auth import (
    JWTAuthMiddleware,
    extract_principal_context,
    require_authenticated_tenant,
)
from hbllm.serving.routers import audio_router, device_router, large_io_router
from hbllm.serving.routers.large_io_router import (
    _exec_tenant_capability as _exec_tenant_capability,
)
from hbllm.serving.routers.large_io_router import (
    _get_large_io_service as _get_large_io_service,
)
from hbllm.serving.routers.large_io_router import (
    _get_tenant_large_io_service as _get_tenant_large_io_service,
)
from hbllm.serving.schemas import (
    ChatRequest as ChatRequest,
)
from hbllm.serving.schemas import (
    ChatResponse as ChatResponse,
)
from hbllm.serving.schemas import (
    FederatedEnvelopeRequest as FederatedEnvelopeRequest,
)
from hbllm.serving.schemas import (
    FeedbackRequest as FeedbackRequest,
)
from hbllm.serving.schemas import (
    HealthResponse as HealthResponse,
)
from hbllm.serving.schemas import (
    KernelAgentDelegateRequest as KernelAgentDelegateRequest,
)
from hbllm.serving.schemas import (
    KernelAgentRegisterRequest as KernelAgentRegisterRequest,
)
from hbllm.serving.schemas import (
    LargeIOCompileRequest as LargeIOCompileRequest,
)
from hbllm.serving.schemas import (
    LargeIOIngestRequest as LargeIOIngestRequest,
)
from hbllm.serving.schemas import (
    LargeIOMathDiscoveryRequest as LargeIOMathDiscoveryRequest,
)
from hbllm.serving.schemas import (
    LargeIOQueryRequest as LargeIOQueryRequest,
)
from hbllm.serving.schemas import (
    MathEvalRequest as MathEvalRequest,
)
from hbllm.serving.schemas import (
    OpenAICompletionRequest as OpenAICompletionRequest,
)
from hbllm.serving.schemas import (
    OpenAIMessage as OpenAIMessage,
)
from hbllm.serving.schemas import (
    SyncEpisodicRequest as SyncEpisodicRequest,
)
from hbllm.serving.schemas import (
    SyncSemanticRequest as SyncSemanticRequest,
)
from hbllm.serving.schemas import (
    WebRTCOfferRequest as WebRTCOfferRequest,
)
from hbllm.serving.security import BodySizeLimitMiddleware, sanitize_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── Global State ─────────────────────────────────────────────────────────────

from hbllm.serving.state import _state


async def _boot_brain(
    app: Any = None,
    model_size: str = "125m",
    bus_type: str = "inprocess",
    redis_url: str | None = None,
) -> None:
    """Initialize the full brain pipeline."""
    # 1. Bus
    import os

    redis_url = redis_url or os.getenv("HBLLM_REDIS_URL", "redis://localhost:6379")
    from hbllm.network.bus import MessageBus

    bus: MessageBus
    if bus_type == "redis":
        from hbllm.network.redis_bus import RedisBus

        bus = RedisBus(redis_url=redis_url)
    else:
        from hbllm.network.bus import InProcessBus

        bus = InProcessBus()

    from hbllm.network.rate_limiter import RateLimitInterceptor

    limiter = RateLimitInterceptor(target_rpm=60.0)
    bus.add_interceptor(limiter.intercept)
    await bus.start()

    # 2. Boot per-tenant Pure-HCIR CognitiveSystemRegistry (no global _state['cognitive_system'])
    from hbllm.hcir.kernel.governance.policies.policy_engine import PolicyEngine
    from hbllm.serving.cognitive_registry import get_cognitive_registry
    from hbllm.serving.prompt_context import ServingConfig
    from hbllm.utils.hardware import is_slow_cpu

    is_slow = is_slow_cpu()
    if is_slow:
        logger.info(
            "Slow CPU-only system detected. Booting HCIR runtime with lightweight grounding."
        )

    config = ServingConfig(
        inject_memory=True,
        inject_identity=True,
        inject_curiosity=True,
        inject_perception=True,
        inject_fuzzy_logic=not is_slow,
        inject_symbolic_logic=not is_slow,
    )

    cognitive_registry = get_cognitive_registry()
    _state["cognitive_registry"] = cognitive_registry
    _state.pop("cognitive_system", None)
    _state.pop("provider", None)

    # 3. Load External Plugins
    import pathlib

    from hbllm.network.plugin_manager import PluginManager
    from hbllm.network.registry import ServiceRegistry

    registry = ServiceRegistry()
    plugin_dir = pathlib.Path(__file__).resolve().parent.parent.parent / "plugins"
    pm = PluginManager(plugin_dirs=[plugin_dir], bus=bus, registry=registry, app=app, brain=None)
    pm.discover()
    await pm.load_all()

    # 4. Start Synapse Gateway
    from hbllm.serving.synapse_gateway import SynapseGateway

    audit_log = _state.get("audit_log")
    gateway = SynapseGateway(bus=bus, audit_log=audit_log)
    await gateway.start()
    _state["synapse_gateway"] = gateway

    # 4.1. Start DeviceBridge (cross-device session continuity & presence)
    from hbllm.serving.device_bridge import DeviceBridge

    device_bridge = DeviceBridge(bus=bus)
    await device_bridge.start()
    _state["device_bridge"] = device_bridge

    # 5. Start WebRTC Gateway (optional high-bandwidth plane)
    try:
        from hbllm.network.webrtc_gateway import WebRTCGateway

        webrtc_gateway = WebRTCGateway(bus=bus)
        _state["webrtc_gateway"] = webrtc_gateway
        logger.info("WebRTC Gateway initialized for high-bandwidth perception")
    except ImportError:
        logger.warning("aiortc not installed. WebRTC perception plane disabled.")

    # Initialize FederatedMailbox with durable replay ledger
    try:
        from hbllm.network.federation.mailbox import FederatedMailbox

        replay_db_path = pathlib.Path(os.getenv("HBLLM_DATA_DIR", "data")) / "federation_replay.db"
        mailbox = FederatedMailbox(
            bus=bus,
            embedder=None,
            replay_db_path=replay_db_path,
            require_durable_replay=True,
        )
        _state["federated_mailbox"] = mailbox
        logger.info("🔒 Zero-Trust Federated Mailbox initialized successfully.")
    except Exception as e:
        logger.warning("Failed to initialize Federated Mailbox: %s", e)

    _state["policy_engine"] = PolicyEngine()
    _state["config"] = config
    _state["bus"] = bus
    _state["service_registry"] = registry
    _state["plugin_manager"] = pm
    _state["bus_type"] = bus_type
    _state["mode"] = "hcir"

    logger.info("HCIR Cognitive OS serving pipeline booted cleanly.")


async def _shutdown_brain() -> None:
    """Gracefully shutdown all nodes and the bus."""
    gateway = _state.get("synapse_gateway")
    if gateway:
        await gateway.stop()

    webrtc_gateway = _state.get("webrtc_gateway")
    if webrtc_gateway:
        await webrtc_gateway.stop()

    device_bridge = _state.get("device_bridge")
    if device_bridge:
        await device_bridge.stop()

    cog_sys = _state.pop("cognitive_system", None)
    if cog_sys is not None:
        if getattr(cog_sys, "runtime", None) is not None:
            await cog_sys.runtime.stop()
        if hasattr(cog_sys, "close"):
            cog_sys.close()

    brain = _state.get("brain")
    if brain and hasattr(brain, "shutdown"):
        await brain.shutdown()

    logger.info("Brain pipeline shutdown complete.")


# ─── FastAPI Application ──────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    """Boot the Pure-HCIR Cognitive OS serving pipeline on startup."""
    import os

    workers = int(os.getenv("WEB_CONCURRENCY", os.getenv("WORKERS", "1")))
    if workers > 1:
        logger.error(
            "HBLLM cannot launch with multiple workers in full brain mode. Found %d workers.",
            workers,
        )
        raise RuntimeError(
            "HBLLM memory architecture is stateful. You must run with exactly 1 worker "
            "(e.g., uvicorn --workers 1 or WEB_CONCURRENCY=1)."
        )

    model_size = os.getenv("HBLLM_MODEL_SIZE", "125m")

    # ── Production secret validation ──────────────────────────────────────────
    hbllm_env = os.getenv("HBLLM_ENV", "development").lower()
    _INSECURE_DEFAULTS = {
        "super-secret-key-change-me",
        "super-secret-jwt-change-me",
        "super-secret-csrf-change-me",
        "admin_password_change_me",
    }
    _SECRET_VARS = {
        "HBLLM_SECRET_KEY": os.getenv("HBLLM_SECRET_KEY", ""),
        "HBLLM_JWT_SECRET": os.getenv("HBLLM_JWT_SECRET", ""),
        "HBLLM_CSRF_SECRET": os.getenv("HBLLM_CSRF_SECRET", ""),
        "HBLLM_ADMIN_PASS": os.getenv("HBLLM_ADMIN_PASS", ""),
    }
    insecure_found = [k for k, v in _SECRET_VARS.items() if v in _INSECURE_DEFAULTS or not v]
    if hbllm_env == "production":
        if insecure_found:
            raise RuntimeError(
                f"HBLLM_ENV=production but the following secrets are missing or use insecure "
                f"defaults: {', '.join(insecure_found)}. Set them to secure values before deploying."
            )
        logger.info("Production security validation passed")
    elif insecure_found:
        logger.warning(
            "⚠️  SECURITY WARNING: The following secrets are missing or use insecure defaults: %s. "
            "These MUST be changed before deploying to production.",
            ", ".join(insecure_found),
        )

    # Initialize Core Config & Security components
    config = HBLLMCoreConfig.load()
    if config.security.audit_enabled:
        _state["audit_log"] = AuditTrail(db_path=config.security.audit_db_path)

    if os.getenv("HBLLM_LARGE_IO_DB", "").strip():
        _get_large_io_service(data_dir=os.getenv("HBLLM_DATA_DIR", "data"))

    trusted_caps_path = os.getenv("HBLLM_TRUSTED_CAPABILITIES_PATH", "").strip()
    if trusted_caps_path:
        from hbllm.serving.routes.tasks import load_trusted_capabilities_from_file

        loaded_caps = load_trusted_capabilities_from_file(trusted_caps_path)
        logger.info("Loaded %d trusted capability definitions", loaded_caps)

    try:
        bus_type = os.getenv("HBLLM_BUS_BACKEND", "inprocess").strip().lower() or "inprocess"
        redis_url = os.getenv("HBLLM_REDIS_URL", "").strip() or None
        await _boot_brain(app=app, model_size=model_size, bus_type=bus_type, redis_url=redis_url)
        logger.info("Pure-HCIR serving pipeline active (bus=%s)", bus_type)
    except (ImportError, RuntimeError, ConnectionError, OSError) as e:
        logger.error("Full pipeline boot degraded: %s — running stateless Pure-HCIR fallback.", e)
        _state["brain_degraded"] = True
        _state["mode"] = "hcir"

    from hbllm.serving.optional_routers import register_optional_routers

    register_optional_routers(app, _state)

    yield

    # Cleanup
    _cog_registry = _state.get("cognitive_registry")
    if _cog_registry is not None:
        try:
            _cog_registry.close_all()
        except Exception as exc:
            logger.warning("Cognitive registry close_all failed: %s", exc)
    if "vector_store" in _state:
        _state["vector_store"].close()
    if "usage_tracker" in _state:
        _state["usage_tracker"].close()
    if "tenant_manager" in _state:
        _state["tenant_manager"].close()
    if "xai" in _state:
        _state["xai"].close()
    _lio_svc = _state.pop("large_io_service", None)
    if _lio_svc is not None:
        try:
            _lio_svc.close()
        except Exception as exc:
            logger.warning("LargeIOService close failed: %s", exc)
    await _shutdown_brain()


app = FastAPI(
    title="HBLLM Cognitive API",
    description="REST API for the Human Brain LLM — a modular cognitive architecture with multi-tenant isolation.",
    version="1.0.0",
    lifespan=lifespan,
)

from fastapi.responses import JSONResponse

from hbllm.security.tenant_guard import TenantIsolationError
from hbllm.serving.errors import HBLLMError, hbllm_error_handler, unhandled_exception_handler
from hbllm.serving.middleware import RequestIDMiddleware

# ─── Exception Handlers ───────────────────────────────────────────────────────


@app.exception_handler(TenantIsolationError)
async def tenant_isolation_exception_handler(request: Request, exc: TenantIsolationError):
    logger.warning("Tenant isolation violation blocked: %s", exc)
    return JSONResponse(
        status_code=403,
        content={
            "detail": f"Access denied: {str(exc)}",
            "error": {"code": "FORBIDDEN", "message": f"Access denied: {str(exc)}"},
        },
    )


app.add_exception_handler(HBLLMError, hbllm_error_handler)  # type: ignore[arg-type]
app.add_exception_handler(Exception, unhandled_exception_handler)  # type: ignore[arg-type]


# ─── Middleware Stack (order matters: outermost first) ────────────────────────

from hbllm.serving.security import validate_cors_config

_cors_origins_raw = os.environ.get(
    "HBLLM_CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://localhost:5174,http://localhost:8080,http://127.0.0.1:3000",
).split(",")
_cors_origins = validate_cors_config([o.strip() for o in _cors_origins_raw])

# Starlette applies add_middleware() in LIFO order (last added runs outermost).
# Execution order: CORS -> RequestID -> BodySizeLimit -> Prometheus -> APIVersion -> JWTAuth -> HTTPRateLimit -> route.
from hbllm.serving.middleware.api_version import APIVersionMiddleware
from hbllm.serving.middleware.prometheus import PrometheusMiddleware, prometheus_endpoint
from hbllm.serving.middleware.rate_limit import HTTPRateLimitMiddleware

_default_rpm = float(os.environ.get("HBLLM_RATE_LIMIT_RPM", "60"))
app.add_middleware(HTTPRateLimitMiddleware, default_rpm=_default_rpm)
app.add_middleware(JWTAuthMiddleware)
app.add_middleware(APIVersionMiddleware)
app.add_middleware(PrometheusMiddleware)
app.add_middleware(BodySizeLimitMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-API-Key"],
)


@app.get("/metrics/prometheus", tags=["monitoring"])
async def get_prometheus_metrics() -> Any:
    """Export metrics in Prometheus text exposition format."""
    brain = _state.get("brain")
    return prometheus_endpoint(brain_getter=lambda: brain)


# ─── Router Registration ──────────────────────────────────────────────────────
from hbllm.serving.routes import (
    evidence_router,
    evidence_ui_router,
    health_router,
    interventions_router,
    memory_router,
    notification_router,
    personalization_router,
)
from hbllm.serving.routes.tasks import router as tasks_router
from hbllm.serving.studio import router as studio_router

app.include_router(studio_router)
app.include_router(evidence_router)
app.include_router(evidence_ui_router)
app.include_router(health_router)
app.include_router(interventions_router)
app.include_router(memory_router)
app.include_router(notification_router)
app.include_router(personalization_router)
app.include_router(tasks_router)


# Health, metrics, and routing stats are now in routes/health.py (health_router)


# ─── Shared Memory Recall Layer ───────────────────────────────────────────────


async def _prepare_chat_context(
    bus: Any,
    tenant_id: str,
    session_id: str,
    user_text: str,
    user_id: str,
    device_id: str,
    correlation_id: str,
) -> tuple[list[dict[str, Any]], ChatContext]:
    """
    Shared memory recall layer for all chat paths.

    Fetches history once, runs the 4-layer cognitive memory recall pipeline,
    and optionally compresses recalled context if it exceeds ~300 tokens.

    Returns:
        (filtered_history, ChatContext)
    """
    from hbllm.serving.prompt_context import ChatContext

    # 1. Fetch history ONCE
    history: list[dict[str, Any]] = []
    try:
        hist_msg = Message(
            type=MessageType.QUERY,
            source_node_id="api_server",
            tenant_id=tenant_id,
            session_id=session_id,
            topic="memory.retrieve_recent",
            payload={"session_id": session_id, "limit": 30},
            correlation_id=correlation_id,
        )
        hist_resp = await bus.request("memory.retrieve_recent", hist_msg, timeout=3.0)
        history = hist_resp.payload.get("turns", [])
    except Exception as e:
        logger.warning("Failed to retrieve conversation history: %s", e)

    # Exclude current query if already saved
    if history and history[-1].get("role") == "user" and history[-1].get("content") == user_text:
        history = history[:-1]

    # Filter to user/assistant turns
    filtered_history = [t for t in history if t.get("role") in ("user", "assistant")]

    # 2. Run 4-layer memory recall
    ctx = ChatContext()
    try:
        from hbllm.serving.prompt_context import get_chat_memories

        ctx = await get_chat_memories(bus, tenant_id, session_id, user_text, filtered_history)
    except Exception as e:
        logger.warning("Memory recall failed (non-fatal): %s", e)

    # 3. Context compression (deterministic truncation when context > ~300 tokens / 1200 chars)
    if len(ctx.recalled_context) > 1200:
        ctx.recalled_context = ctx.recalled_context[:1200]
        last_sep = ctx.recalled_context.rfind("\n---\n")
        if last_sep > 600:
            ctx.recalled_context = ctx.recalled_context[:last_sep]

    logger.debug(
        "[ContextLayer] Prepared context: history=%d, recent=%d, recalled=%d, summary=%d chars",
        len(filtered_history),
        len(ctx.recent_turns),
        len(ctx.recalled_context),
        len(ctx.summary_context),
    )

    return filtered_history, ctx


# ─── Brain-based Chat (full pipeline) ────────────────────────────────────────


async def _chat_via_brain(request: ChatRequest) -> ChatResponse:
    """Handle chat using the active HCIR CognitiveSystem or optional injected runtime."""
    from hbllm.serving.prompt_context import ServingConfig

    config = _state.get("config") or ServingConfig()
    timeout = config.api_timeout

    # Prefer direct Brain.process pipeline execution when brain is available
    brain = _state.get("brain")
    if brain is not None and hasattr(brain, "process"):
        try:
            pipeline_result = await asyncio.wait_for(
                brain.process(
                    text=request.text,
                    tenant_id=request.tenant_id,
                    session_id=request.session_id,
                    model_size=request.model_size,
                ),
                timeout=timeout,
            )
            return ChatResponse(
                tenant_id=request.tenant_id,
                user_id=request.user_id,
                device_id=request.device_id,
                session_id=request.session_id,
                correlation_id=pipeline_result.correlation_id,
                response_text=pipeline_result.text,
                source_node=pipeline_result.source_node,
            )
        except (TimeoutError, asyncio.TimeoutError):
            raise HTTPException(status_code=504, detail=f"Pipeline timed out ({int(timeout)}s)")

    bus = _state["bus"]
    correlation_id = str(uuid.uuid4())

    response_future: asyncio.Future[Message] = asyncio.get_running_loop().create_future()

    async def output_handler(msg: Message) -> None:
        if msg.correlation_id == correlation_id and not response_future.done():
            response_future.set_result(msg)

    sub = await bus.subscribe("sensory.output", output_handler)

    # Store user message in memory
    memory_msg = Message(
        type=MessageType.EVENT,
        source_node_id="api_server",
        tenant_id=request.tenant_id,
        session_id=request.session_id,
        topic="memory.store",
        payload={
            "session_id": request.session_id,
            "tenant_id": request.tenant_id,
            "role": "user",
            "content": request.text,
            "user_id": request.user_id,
            "device_id": request.device_id,
        },
    )
    await bus.publish("memory.store", memory_msg)

    # ── Shared context layer: retrieve history + memory recall ──
    filtered_history, ctx = await _prepare_chat_context(
        bus,
        request.tenant_id,
        request.session_id,
        request.text,
        request.user_id,
        request.device_id,
        correlation_id,
    )

    # Build augmented prompt with memory context injected (for downstream modules)
    # IMPORTANT: Keep QueryPayload.text as the RAW user query so the router's
    # greeting/intent detection works correctly. Pass the enriched prompt in
    # metadata["augmented_prompt"] for domain modules to use during inference.
    augmented_prompt = request.text
    context_prefix = ""
    if ctx.summary_context:
        context_prefix += f"[Memory Summaries]\n{ctx.summary_context}\n\n"
    if ctx.recalled_context:
        context_prefix += f"[Recalled Context]\n{ctx.recalled_context}\n\n"

    if filtered_history:
        flattened_history = ""
        for turn in filtered_history:
            role = turn.get("role", "user").capitalize()
            content = turn.get("content", "")
            flattened_history += f"{role}: {content}\n\n"
        augmented_prompt = (
            context_prefix + flattened_history + f"User: {request.text}\n\nAssistant:"
        )
    elif context_prefix:
        augmented_prompt = context_prefix + f"User: {request.text}\n\nAssistant:"

    # Send to router — text is the RAW query for classification,
    # augmented_prompt carries the full context for inference
    query_metadata: dict[str, Any] = {}
    if augmented_prompt != request.text:
        query_metadata["augmented_prompt"] = sanitize_input(augmented_prompt)

    query_msg = Message(
        type=MessageType.QUERY,
        source_node_id="api_server",
        tenant_id=request.tenant_id,
        user_id=request.user_id,
        device_id=request.device_id,
        session_id=request.session_id,
        topic="router.query",
        payload=QueryPayload(
            text=sanitize_input(request.text),
            context=filtered_history,
            metadata=query_metadata,
        ).model_dump(),
        correlation_id=correlation_id,
    )
    await bus.publish("router.query", query_msg)

    try:
        result_msg = await asyncio.wait_for(response_future, timeout=timeout)
        response_text = result_msg.payload.get("text", "")
        source = result_msg.payload.get("source", "decision")

        # Store assistant response
        store_msg = Message(
            type=MessageType.EVENT,
            source_node_id="api_server",
            tenant_id=request.tenant_id,
            session_id=request.session_id,
            topic="memory.store",
            payload={
                "session_id": request.session_id,
                "tenant_id": request.tenant_id,
                "role": "assistant",
                "content": response_text,
                "user_id": request.user_id,
                "device_id": request.device_id,
            },
        )
        await bus.publish("memory.store", store_msg)

        return ChatResponse(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            device_id=request.device_id,
            session_id=request.session_id,
            correlation_id=correlation_id,
            response_text=response_text,
            source_node=source,
        )
    except (TimeoutError, asyncio.TimeoutError):
        raise HTTPException(status_code=504, detail=f"Pipeline timed out ({int(timeout)}s)")
    finally:
        # Always clean up subscription to prevent memory leak
        await bus.unsubscribe(sub)


@app.post("/v1/federation/mailbox")
async def receive_federated_envelope(request: FederatedEnvelopeRequest) -> dict[str, Any]:
    """
    Exposed zero-trust endpoint to receive, decrypt, and process incoming P2P federation envelopes.
    """
    mailbox = _state.get("federated_mailbox")
    if not mailbox:
        raise HTTPException(
            status_code=503, detail="Federation mailbox is not active or enabled on this node."
        )

    envelope_package = {"envelope": request.envelope, "signature": request.signature}

    result = await mailbox.receive_envelope(envelope_package)
    if result.get("status") == "error":
        raise HTTPException(
            status_code=400, detail=result.get("reason", "Malformed envelope payload.")
        )
    elif result.get("status") == "blocked":
        raise HTTPException(
            status_code=403, detail=result.get("reason", "Security threat blocked.")
        )

    return result


def _normalize_confidence(raw: Any) -> float | None:
    """Preserve genuine 0.0; map missing, non-finite, or out-of-range values to None (HBWEB-003)."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None
    return val


_TERMINAL_TURN_STATUSES: frozenset[str] = frozenset(
    {
        "pending_intervention",
        "budget_exceeded",
        "cancelled",
        "denied",
        "refused",
        "conflicted",
        "unsupported",
        "persistence_failed",
        "read_only_evaluated",
        "read_only_admitted",
        "unavailable",
        "partial",
        "unknown",
        "failed",
        "error",
        "stale",
        "invalid",
    }
)


_IDEMPOTENCY_CACHE: dict[tuple[str, str, str, str], tuple[str, dict[str, Any]]] = {}
_IDEMPOTENCY_INFLIGHT: dict[tuple[str, str, str, str], tuple[str, asyncio.Event]] = {}
_IDEMPOTENCY_LOCK = asyncio.Lock()
_IDEMPOTENCY_MAX_ENTRIES = 2048
_MAX_SSE_CHUNKS = 4096


def _build_hcir_sse_response(
    *,
    correlation_id: str,
    model: str,
    text: str,
    turn_status: str,
    finish_reason: str,
    pending_intervention: bool = False,
    engine_header: str = "pure-hcir",
    extra_headers: dict[str, str] | None = None,
) -> StreamingResponse:
    """Build a bounded canonical SSE StreamingResponse for /v1/chat/completions (CU-R04)."""

    async def _stream() -> Any:
        import json as _json

        msg_id = f"chatcmpl-{correlation_id}"
        created_ts = int(time.time())
        yield (
            "data: "
            + _json.dumps(
                {
                    "id": msg_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                }
            )
            + "\n\n"
        )
        if text:
            words = text.split(" ")
            # Keep total emitted content chunks bounded at _MAX_SSE_CHUNKS.
            chunk_words = max(1, (len(words) + _MAX_SSE_CHUNKS - 1) // _MAX_SSE_CHUNKS)
            for idx in range(0, len(words), chunk_words):
                group = " ".join(words[idx : idx + chunk_words])
                piece = group if idx == 0 else " " + group
                yield (
                    "data: "
                    + _json.dumps(
                        {
                            "id": msg_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": model,
                            "choices": [
                                {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                            ],
                        }
                    )
                    + "\n\n"
                )
        yield (
            "data: "
            + _json.dumps(
                {
                    "id": msg_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": model,
                    "hbllm_turn_status": turn_status,
                    "pending_intervention": pending_intervention,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                }
            )
            + "\n\n"
        )
        yield "data: [DONE]\n\n"

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "X-HBLLM-Engine": engine_header,
    }
    if extra_headers:
        headers.update(extra_headers)
    return StreamingResponse(_stream(), media_type="text/event-stream", headers=headers)


async def _reserve_idempotency(
    *,
    tenant_id: str,
    principal_id: str,
    session_id: str,
    idempotency_key: str,
    request_digest: str,
    route_scope: str = "oai_chat",
    wait_timeout: float = 30.0,
) -> tuple[bool, dict[str, Any] | None]:
    """Atomically reserve an idempotency key via durable TaskIdempotencyStore (CU-R04)."""
    from hbllm.serving.routes.tasks import _get_idempotency_store

    clean_key = (idempotency_key or "").strip()
    if not clean_key:
        return True, None
    store = _get_idempotency_store()
    site_scope = f"{route_scope}:{session_id}" if session_id else route_scope
    ckey = (tenant_id, principal_id, site_scope, clean_key)
    deadline = time.monotonic() + min(max(0.1, float(wait_timeout)), 30.0)
    while True:
        async with _IDEMPOTENCY_LOCK:
            state, payload = store.reserve_or_get(
                tenant_id=tenant_id,
                site_scope=site_scope,
                run_id=clean_key,
                payload_digest=request_digest,
                principal_id=principal_id,
                actor_ref=principal_id,
                legacy_scope_prefix=(
                    "oai_chat" if not session_id and route_scope == "oai_chat" else ""
                ),
            )
            if state == "forbidden":
                raise HTTPException(
                    status_code=403,
                    detail="Idempotency-Key belongs to a different principal",
                )
            if state == "conflict":
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency-Key reused with conflicting request payload",
                )
            if state == "unknown":
                raise HTTPException(
                    status_code=409,
                    detail="Prior idempotent request outcome unknown after dispatch; reconciliation required",
                )
            if state == "completed" and payload is not None:
                return False, payload
            if state == "reserved":
                _IDEMPOTENCY_INFLIGHT[ckey] = (request_digest, asyncio.Event())
                return True, None
            inflight = _IDEMPOTENCY_INFLIGHT.get(ckey)
            if inflight is None:
                # In-progress in another worker/prior process; do not spin indefinitely.
                raise HTTPException(
                    status_code=409,
                    detail="Idempotent request already in progress",
                )
            in_digest, in_event = inflight
            if in_digest != request_digest:
                raise HTTPException(
                    status_code=409,
                    detail="Idempotency-Key reused with conflicting in-flight request payload",
                )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(
                status_code=409,
                detail="Timed out waiting for in-flight idempotent request",
            )
        try:
            await asyncio.wait_for(in_event.wait(), timeout=remaining)
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=409,
                detail="Timed out waiting for in-flight idempotent request",
            ) from exc


async def _finish_idempotency(
    *,
    tenant_id: str,
    principal_id: str,
    session_id: str,
    idempotency_key: str,
    request_digest: str,
    response_payload: dict[str, Any] | None,
    route_scope: str = "oai_chat",
    outcome: str | None = None,
) -> None:
    """Persist completed receipt via CAS, mark unknown, or release pre-dispatch reservation."""
    from hbllm.serving.routes.tasks import _get_idempotency_store

    clean_key = (idempotency_key or "").strip()
    if not clean_key:
        return
    store = _get_idempotency_store()
    site_scope = f"{route_scope}:{session_id}" if session_id else route_scope
    ckey = (tenant_id, principal_id, site_scope, clean_key)
    cas_rejected = False
    async with _IDEMPOTENCY_LOCK:
        if response_payload is not None:
            completed_ok = store.complete(
                tenant_id=tenant_id,
                site_scope=site_scope,
                run_id=clean_key,
                payload_digest=request_digest,
                response=response_payload,
                principal_id=principal_id,
                actor_ref=principal_id,
            )
            if not completed_ok:
                cas_rejected = True
            else:
                if len(_IDEMPOTENCY_CACHE) >= _IDEMPOTENCY_MAX_ENTRIES:
                    oldest = next(iter(_IDEMPOTENCY_CACHE))
                    _IDEMPOTENCY_CACHE.pop(oldest, None)
                _IDEMPOTENCY_CACHE[ckey] = (request_digest, response_payload)
        elif outcome == "unknown":
            store.mark_unknown(
                tenant_id=tenant_id,
                site_scope=site_scope,
                run_id=clean_key,
                payload_digest=request_digest,
                detail={"status": "unknown", "reason": "exception_after_dispatch"},
                principal_id=principal_id,
                actor_ref=principal_id,
            )
        else:
            store.release_incomplete(
                tenant_id=tenant_id,
                site_scope=site_scope,
                run_id=clean_key,
                payload_digest=request_digest,
                principal_id=principal_id,
                actor_ref=principal_id,
            )
        inflight = _IDEMPOTENCY_INFLIGHT.pop(ckey, None)
        if inflight is not None:
            inflight[1].set()
    if cas_rejected:
        raise HTTPException(
            status_code=409,
            detail="Idempotent completion rejected by CAS; prior state already finalized or unknown",
        )


def _check_or_record_idempotency(
    *,
    tenant_id: str,
    principal_id: str,
    session_id: str,
    idempotency_key: str,
    request_digest: str,
    response_payload: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Enforce scoped idempotency with payload-conflict 409 (CU-R04)."""
    clean_key = (idempotency_key or "").strip()
    if not clean_key:
        return None
    ckey = (tenant_id, principal_id, session_id, clean_key)
    existing = _IDEMPOTENCY_CACHE.get(ckey)
    if existing is not None:
        prev_digest, prev_payload = existing
        if prev_digest != request_digest:
            raise HTTPException(
                status_code=409,
                detail="Idempotency-Key reused with conflicting request payload",
            )
        return prev_payload
    if response_payload is not None:
        if len(_IDEMPOTENCY_CACHE) >= _IDEMPOTENCY_MAX_ENTRIES:
            oldest = next(iter(_IDEMPOTENCY_CACHE))
            _IDEMPOTENCY_CACHE.pop(oldest, None)
        _IDEMPOTENCY_CACHE[ckey] = (request_digest, response_payload)
    return None


def _map_openai_finish_reason(turn_status: str, pending_intv: bool) -> str:
    if pending_intv:
        return "stop"
    st = (turn_status or "").lower()
    if st in ("denied", "refused"):
        return "content_filter"
    if st == "budget_exceeded":
        return "length"
    return "stop"


async def _try_pure_hcir_chat_result(
    tenant_id: str,
    text: str,
    *,
    session_id: str = "default_session",
    principal: Any | None = None,
    attributed_history: list[dict[str, str]] | None = None,
) -> tuple[str, float | None, str | None, bool, str] | None:
    """Attempt a deterministic Pure-HCIR turn via the per-tenant `CognitiveSystemRegistry`.

    Returns ``(response_text, confidence, intervention_id, pending_intervention, turn_status)``
    or ``None`` only when Pure-HCIR is genuinely unavailable / non-terminal unresolved.
    Terminal statuses are ALWAYS returned even when ``response_text`` is empty (CU-R04).
    """
    from starlette.concurrency import run_in_threadpool

    from hbllm.serving.cognitive_registry import get_cognitive_registry

    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    _state.setdefault("cognitive_registry", registry)
    ephemeral_hist = (
        [
            {
                "source_id": f"history_{idx}",
                "kind": "attributed_history",
                "content": f"{m.get('role', 'user')}: {m.get('content', '')}",
            }
            for idx, m in enumerate(attributed_history)
            if m.get("content")
        ]
        if attributed_history
        else None
    )
    execution_started = False
    try:
        override_system = _state.get("cognitive_system")
        if override_system is not None:
            sig = inspect.signature(override_system.process_dialogue)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            call_kw: dict[str, Any] = {}
            if accepts_var_kw or "principal" in params:
                call_kw["principal"] = principal
            if accepts_var_kw or "session_id" in params:
                call_kw["session_id"] = session_id
            if ephemeral_hist and (accepts_var_kw or "ephemeral_evidence" in params):
                call_kw["ephemeral_evidence"] = ephemeral_hist
            execution_started = True
            hcir_result = await run_in_threadpool(
                lambda: override_system.process_dialogue(text, **call_kw)
            )
            hcir_ok = bool(getattr(hcir_result, "is_success", False))
            hcir_text = str(getattr(hcir_result, "response_text", "") or "")
            if hcir_ok and hcir_text:
                registry.record_session_turn(
                    tenant_id, session_id, "user", text, principal=principal
                )
                registry.record_session_turn(
                    tenant_id, session_id, "assistant", hcir_text, principal=principal
                )
        else:
            execution_started = True
            hcir_result = await registry.process_dialogue(
                tenant_id,
                text,
                session_id=session_id,
                principal=principal,
                ephemeral_evidence=ephemeral_hist,
            )
            hcir_ok = bool(getattr(hcir_result, "is_success", False))
            hcir_text = str(getattr(hcir_result, "response_text", "") or "")
        turn_status = str(
            getattr(hcir_result, "turn_status", None)
            or getattr(hcir_result, "error_type", "")
            or ("success" if hcir_ok else "")
        ).lower()
        if str(getattr(hcir_result, "error_type", "") or "") == "persistence_failed":
            raise HTTPException(status_code=503, detail="persistence_unavailable")
        pending_intv = bool(getattr(hcir_result, "pending_intervention", False))
        intv_id = getattr(hcir_result, "intervention_id", None)
        is_terminal = pending_intv or turn_status in _TERMINAL_TURN_STATUSES
        if is_terminal or (hcir_ok and hcir_text):
            conf = _normalize_confidence(getattr(hcir_result, "confidence", None))
            eff_status = "pending_intervention" if pending_intv else (turn_status or "success")
            return hcir_text, conf, (str(intv_id) if intv_id else None), pending_intv, eff_status
        # CU-R04: Once execution has started, NEVER silently fall back to a second brain pipeline.
        conf = _normalize_confidence(getattr(hcir_result, "confidence", None))
        eff_status = turn_status or "unknown"
        logger.debug("Pure-HCIR returned non-terminal status=%s; refusing fallback", eff_status)
        return hcir_text, conf, (str(intv_id) if intv_id else None), pending_intv, eff_status
    except HTTPException:
        raise
    except Exception:
        if execution_started:
            logger.error(
                "Pure-HCIR turn failed after execution started; refusing silent fallback",
                exc_info=True,
            )
            return "", None, None, False, "error"
        fallbacks = registry.record_fallback()
        logger.warning(
            "Pure-HCIR fast path failed before execution (fallbacks=%d); falling back to brain pipeline",
            fallbacks,
            exc_info=True,
        )
    return None


async def _try_pure_hcir_chat(
    tenant_id: str,
    text: str,
    *,
    session_id: str = "default_session",
    principal: Any | None = None,
) -> tuple[str, float | None] | None:
    """Backward-compatible wrapper returning ``(response_text, confidence)``."""
    res = await _try_pure_hcir_chat_result(
        tenant_id,
        text,
        session_id=session_id,
        principal=principal,
    )
    if res is None:
        return None
    return res[0], res[1]


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(api_req: Request, request: ChatRequest) -> ChatResponse | Any:
    """
    Send a message through the HBLLM system.

    Routes Pure-HCIR dialogue first (zero LLM) when no explicit external provider is forced;
    falls back to the brain pipeline or external provider when HCIR cannot resolve the turn.
    """
    request.tenant_id = require_authenticated_tenant(api_req)
    request.user_id = getattr(api_req.state, "user_id", None) or request.tenant_id
    request.device_id = getattr(api_req.state, "device_id", None) or "unknown"

    if request.provider and request.provider.lower() not in ("pure-hcir", "hcir"):
        raise HTTPException(
            status_code=503,
            detail="External LLM providers are disabled in Pure-HCIR Core.",
        )

    lio = await _get_tenant_large_io_service(request.tenant_id)
    if lio.should_route_large_io(request.text):
        chat_principal = extract_principal_context(api_req)
        lio_res = await lio.process_large_turn(
            tenant_id=request.tenant_id,
            text=request.text,
            session_id=request.session_id,
            principal_id=chat_principal.principal_id,
        )
        resp_text = str(lio_res["answer"])
        return ChatResponse(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            device_id=request.device_id,
            session_id=request.session_id,
            correlation_id=str(uuid.uuid4()),
            response_text=resp_text,
            source_node="hcir-large-io",
            confidence=float(lio_res["confidence"]),
            provider_used=str(lio_res["provider_used"]),
            usage={
                "prompt_tokens": int(lio_res.get("ingest", {}).get("total_tokens_est", 0)),
                "completion_tokens": len(resp_text.split()),
                "total_tokens": int(lio_res["llm_tokens_used"]),
            },
        )

    hcir_hit = await _try_pure_hcir_chat_result(
        request.tenant_id,
        request.text,
        session_id=request.session_id,
        principal=extract_principal_context(api_req),
    )
    if hcir_hit is not None:
        resp_text, conf, intv_id, pending_intv, turn_status = hcir_hit
        return ChatResponse(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            device_id=request.device_id,
            session_id=request.session_id,
            correlation_id=str(uuid.uuid4()),
            response_text=resp_text,
            source_node="pure-hcir",
            confidence=conf,
            provider_used="pure-hcir",
            intervention_id=intv_id,
            pending_intervention=pending_intv,
            turn_status=turn_status,
            usage={
                "prompt_tokens": len(request.text.split()),
                "completion_tokens": len(resp_text.split()),
                "total_tokens": 0,
            },
        )

    if _state.get("brain") is not None:
        return await _chat_via_brain(request)
    raise HTTPException(
        status_code=503,
        detail="Turn unresolved by Pure-HCIR and no brain pipeline is active.",
    )


@app.post("/v1/chat/stream")
async def chat_stream(api_req: Request, request: ChatRequest) -> StreamingResponse:
    """
    Stream a response from the cognitive pipeline as Server-Sent Events (SSE).

    Supports fragment-level streaming when ExpressionStream is active.
    Each SSE event has the format:
        data: {"token": "...", "done": false, "fragment_id": "..."}
        data: {"token": "", "done": true, "correlation_id": "..."}
    """
    request.tenant_id = require_authenticated_tenant(api_req)
    request.user_id = getattr(api_req.state, "user_id", None) or request.tenant_id
    request.device_id = getattr(api_req.state, "device_id", None) or "unknown"
    correlation_id = str(uuid.uuid4())
    stream_principal = extract_principal_context(api_req)
    stream_session_scope = (request.session_id or "").strip() or "default"
    stream_headers = getattr(api_req, "headers", None)
    stream_idem_key = (
        (stream_headers.get("X-Idempotency-Key") or "").strip()
        if stream_headers is not None
        else ""
    )
    stream_req_digest = ""
    stream_idem_owner = True
    if stream_idem_key:
        import hashlib as _shash
        import json as _sjson

        stream_req_digest = _shash.sha256(
            _sjson.dumps(
                {
                    "tenant_id": request.tenant_id,
                    "principal_id": stream_principal.principal_id,
                    "session_scope": stream_session_scope,
                    "text": request.text,
                    "model_size": request.model_size,
                    "provider": request.provider,
                    "system_prompt": request.system_prompt,
                    "stream": True,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8", errors="replace")
        ).hexdigest()
        stream_idem_owner, stream_cached = await _reserve_idempotency(
            tenant_id=request.tenant_id,
            principal_id=stream_principal.principal_id,
            session_id=stream_session_scope,
            idempotency_key=stream_idem_key,
            request_digest=stream_req_digest,
            route_scope="chat_stream",
        )
        if not stream_idem_owner and stream_cached is not None:

            async def _replay_stream() -> Any:
                import json as _rj

                txt = str(stream_cached.get("text") or "")
                for idx, tok in enumerate(txt.split(" ")):
                    piece = tok if idx == 0 else " " + tok
                    yield f"data: {_rj.dumps({'token': piece, 'done': False})}\n\n"
                yield f"data: {_rj.dumps(stream_cached.get('terminal') or {'token': '', 'done': True})}\n\n"

            return StreamingResponse(
                _replay_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-HBLLM-Engine": str(stream_cached.get("engine") or "pure-hcir"),
                    "X-HBLLM-Idempotent-Replay": "true",
                    "X-Session-Id": stream_session_scope,
                },
            )

    try:
        hcir_hit = await _try_pure_hcir_chat_result(
            request.tenant_id,
            request.text,
            session_id=request.session_id,
            principal=stream_principal,
        )
    except BaseException:
        if stream_idem_key and stream_idem_owner:
            await _finish_idempotency(
                tenant_id=request.tenant_id,
                principal_id=stream_principal.principal_id,
                session_id=stream_session_scope,
                idempotency_key=stream_idem_key,
                request_digest=stream_req_digest,
                response_payload=None,
                route_scope="chat_stream",
                outcome="unknown",
            )
        raise

    if hcir_hit is not None:
        hcir_text, conf, intv_id, pending_intv, turn_status = hcir_hit
        terminal_payload: dict[str, Any] = {
            "token": "",
            "done": True,
            "correlation_id": correlation_id,
            "source_node": "pure-hcir",
            "status": turn_status,
            "confidence": conf,
            "pending_intervention": pending_intv,
            "intervention_id": intv_id,
        }
        if stream_idem_key and stream_idem_owner:
            await _finish_idempotency(
                tenant_id=request.tenant_id,
                principal_id=stream_principal.principal_id,
                session_id=stream_session_scope,
                idempotency_key=stream_idem_key,
                request_digest=stream_req_digest,
                response_payload={
                    "engine": "pure-hcir",
                    "text": hcir_text,
                    "terminal": terminal_payload,
                },
                route_scope="chat_stream",
            )

        async def hcir_event_generator() -> Any:
            import json as _json

            tokens = hcir_text.split(" ")
            for idx, tok in enumerate(tokens):
                piece = tok if idx == 0 else " " + tok
                yield f"data: {_json.dumps({'token': piece, 'done': False})}\n\n"
            yield f"data: {_json.dumps(terminal_payload)}\n\n"

        return StreamingResponse(
            hcir_event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-HBLLM-Engine": "pure-hcir",
                "X-Session-Id": stream_session_scope,
            },
        )
    brain = _state.get("brain")
    bus = getattr(brain, "bus", None)
    if not bus:
        if stream_idem_key and stream_idem_owner:
            await _finish_idempotency(
                tenant_id=request.tenant_id,
                principal_id=stream_principal.principal_id,
                session_id=stream_session_scope,
                idempotency_key=stream_idem_key,
                request_digest=stream_req_digest,
                response_payload=None,
                route_scope="chat_stream",
                outcome="release",
            )
        raise HTTPException(
            status_code=503,
            detail="Turn unresolved by Pure-HCIR and no brain bus configured",
        )
    # Keep reservation marked unknown if falling through to unreceipted brain bus stream.
    if stream_idem_key and stream_idem_owner:
        await _finish_idempotency(
            tenant_id=request.tenant_id,
            principal_id=stream_principal.principal_id,
            session_id=stream_session_scope,
            idempotency_key=stream_idem_key,
            request_digest=stream_req_digest,
            response_payload=None,
            route_scope="chat_stream",
            outcome="unknown",
        )

    stream_done = object()
    stream_interrupted = object()
    token_queue: asyncio.Queue[object] = asyncio.Queue()
    fragments_emitted = False
    stream_terminal = False

    async def fragment_handler(msg: Message) -> None:
        """Handle real-time fragment events from ExpressionStream."""
        nonlocal fragments_emitted
        if stream_terminal or msg.correlation_id != correlation_id:
            return
        text = msg.payload.get("text", "")
        if text:
            fragments_emitted = True
            await token_queue.put(text)

    async def output_handler(msg: Message) -> None:
        """Handle final complete output — emit full text only when no fragments streamed."""
        nonlocal stream_terminal
        if stream_terminal or msg.correlation_id != correlation_id:
            return
        stream_terminal = True
        text = msg.payload.get("text", "")
        if not fragments_emitted and text:
            await token_queue.put(text)
        await token_queue.put(stream_done)

    async def interrupt_handler(msg: Message) -> None:
        """Handle barge-in interruption scoped to correlation_id or explicit tenant/session broadcast."""
        nonlocal stream_terminal
        if stream_terminal:
            return
        is_direct = msg.correlation_id == correlation_id
        is_scoped_broadcast = (
            msg.correlation_id is None
            and isinstance(msg.payload, dict)
            and bool(msg.payload.get("broadcast", False))
            and (msg.tenant_id is None or msg.tenant_id == request.tenant_id)
            and (msg.session_id is None or msg.session_id == request.session_id)
        )
        if not (is_direct or is_scoped_broadcast):
            return
        stream_terminal = True
        await token_queue.put(stream_interrupted)

    stream_subs = [
        await bus.subscribe("sensory.output.fragment", fragment_handler),
        await bus.subscribe("sensory.output", output_handler),
        await bus.subscribe("sensory.output.interrupted", interrupt_handler),
    ]

    async def _cleanup_stream_subs() -> None:
        for sub in stream_subs:
            try:
                await bus.unsubscribe(sub)
            except Exception as exc:
                logger.debug("chat_stream unsubscribe ignored: %s", exc)

    try:
        # Store user message in memory
        memory_msg = Message(
            type=MessageType.EVENT,
            source_node_id="api_server",
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            device_id=request.device_id,
            session_id=request.session_id,
            topic="memory.store",
            payload={
                "session_id": request.session_id,
                "tenant_id": request.tenant_id,
                "user_id": request.user_id,
                "device_id": request.device_id,
                "role": "user",
                "content": request.text,
            },
        )
        await bus.publish("memory.store", memory_msg)

        # Send to router
        query_msg = Message(
            type=MessageType.QUERY,
            source_node_id="api_server",
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            device_id=request.device_id,
            session_id=request.session_id,
            topic="router.query",
            payload=QueryPayload(text=request.text).model_dump(),
            correlation_id=correlation_id,
        )
        await bus.publish("router.query", query_msg)
    except Exception:
        await _cleanup_stream_subs()
        raise

    from hbllm.serving.prompt_context import ServingConfig

    config = _state.get("config") or ServingConfig()
    timeout = config.stream_timeout

    async def event_generator() -> Any:
        import json as _json

        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(token_queue.get(), timeout=timeout)
                except (TimeoutError, asyncio.TimeoutError):
                    yield f"data: {_json.dumps({'token': '', 'done': True, 'error': 'timeout'})}\n\n"
                    break

                if chunk is stream_done or chunk is None:
                    yield f"data: {_json.dumps({'token': '', 'done': True, 'correlation_id': correlation_id})}\n\n"
                    break
                elif chunk is stream_interrupted:
                    yield f"data: {_json.dumps({'token': '', 'done': True, 'interrupted': True, 'correlation_id': correlation_id})}\n\n"
                    break
                else:
                    yield f"data: {_json.dumps({'token': str(chunk), 'done': False})}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            await _cleanup_stream_subs()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ─── OpenAI Compatible API ───────────────────────────────────────────────────

import time


@app.post("/v1/chat/completions")
async def chat_completions(api_req: Request, request: OpenAICompletionRequest) -> Any:
    """
    OpenAI-compatible chat completions endpoint for AI coding assistants like Cursor, Claude Code, etc.

    Routes through Pure-HCIR first (zero LLM); falls back to brain pipeline if HCIR
    parsing fails or is unavailable.
    """
    from hbllm.serving.prompt_context import ServingConfig

    config = _state.get("config") or ServingConfig()
    api_timeout = config.api_timeout
    stream_timeout = config.stream_timeout
    tenant_id = require_authenticated_tenant(api_req)
    explicit_session = (request.session_id or "").strip() or (
        api_req.headers.get("X-Session-Id") or ""
    ).strip()
    session_id = explicit_session or str(uuid.uuid4())
    idem_session_scope = explicit_session or "default"
    correlation_id = str(uuid.uuid4())

    # ── Large-I/O & Pure-HCIR fast path (non-streaming & streaming) ──
    last_user_idx = next(
        (i for i in range(len(request.messages) - 1, -1, -1) if request.messages[i].role == "user"),
        None,
    )
    last_user_msg = request.messages[last_user_idx].content if last_user_idx is not None else None
    prior_history = (
        [{"role": m.role, "content": m.content} for m in request.messages[:last_user_idx]]
        if last_user_idx is not None and last_user_idx > 0
        else None
    )
    if last_user_msg:
        import hashlib as _hashlib
        import json as _idem_json

        oai_principal = extract_principal_context(api_req)
        idem_key = (api_req.headers.get("X-Idempotency-Key") or "").strip()
        # CU-R04: Stable idempotency identity independent of server-generated session_id;
        # server-issued session_id is stored inside receipt and echoed on replay!
        full_req_repr = _idem_json.dumps(
            {
                "tenant_id": tenant_id,
                "principal_id": oai_principal.principal_id,
                "model": request.model,
                "stream": bool(request.stream),
                "temperature": request.temperature,
                "max_tokens": request.max_tokens,
                "user": request.user,
                "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        req_digest = _hashlib.sha256(full_req_repr.encode("utf-8", errors="replace")).hexdigest()
        idem_owner = True
        if idem_key:
            idem_owner, cached = await _reserve_idempotency(
                tenant_id=tenant_id,
                principal_id=oai_principal.principal_id,
                session_id="",
                idempotency_key=idem_key,
                request_digest=req_digest,
                wait_timeout=min(float(api_timeout), 30.0),
            )
            if not idem_owner and cached is not None:
                issued_sid = str(cached.get("hbllm_session_id") or "")
                if explicit_session and issued_sid and explicit_session != issued_sid:
                    raise HTTPException(
                        status_code=409,
                        detail="Idempotency-Key reused with a different session_id",
                    )
                replay_sid = issued_sid or idem_session_scope
                if request.stream and cached.get("object") == "chat.completion.stream_receipt":
                    return _build_hcir_sse_response(
                        correlation_id=str(cached.get("correlation_id") or correlation_id),
                        model=str(cached.get("model") or "hbllm-pure-hcir"),
                        text=str(cached.get("text") or ""),
                        turn_status=str(cached.get("hbllm_turn_status") or "unknown"),
                        finish_reason=str(cached.get("finish_reason") or "stop"),
                        pending_intervention=bool(cached.get("pending_intervention", False)),
                        engine_header=str(cached.get("engine") or "pure-hcir"),
                        extra_headers={
                            "X-HBLLM-Idempotent-Replay": "true",
                            "X-Session-Id": replay_sid,
                        },
                    )
                from fastapi.responses import JSONResponse

                return JSONResponse(
                    content=cached,
                    headers={
                        "X-HBLLM-Idempotent-Replay": "true",
                        "X-Session-Id": replay_sid,
                    },
                )

        dispatched_canonical = False
        try:
            lio = await _get_tenant_large_io_service(tenant_id)
            if lio.should_route_large_io(last_user_msg):
                dispatched_canonical = True
                lio_res = await lio.process_large_turn(
                    tenant_id=tenant_id,
                    text=last_user_msg,
                    session_id=session_id,
                    principal_id=oai_principal.principal_id,
                    attributed_history=prior_history,
                )
                lio_ans = str(lio_res["answer"])
                lio_status = str(lio_res.get("status") or ("success" if lio_ans else "unknown"))
                lio_finish = _map_openai_finish_reason(lio_status, False)
                if request.stream:
                    if idem_key:
                        await _finish_idempotency(
                            tenant_id=tenant_id,
                            principal_id=oai_principal.principal_id,
                            session_id="",
                            idempotency_key=idem_key,
                            request_digest=req_digest,
                            response_payload={
                                "object": "chat.completion.stream_receipt",
                                "correlation_id": correlation_id,
                                "hbllm_session_id": session_id,
                                "model": "hbllm-large-io",
                                "engine": "hcir-large-io",
                                "text": lio_ans,
                                "hbllm_turn_status": lio_status,
                                "finish_reason": lio_finish,
                                "pending_intervention": False,
                            },
                        )
                    return _build_hcir_sse_response(
                        correlation_id=correlation_id,
                        model="hbllm-large-io",
                        text=lio_ans,
                        turn_status=lio_status,
                        finish_reason=lio_finish,
                        engine_header="hcir-large-io",
                        extra_headers={"X-Session-Id": session_id},
                    )
                from fastapi.responses import JSONResponse

                lio_payload = {
                    "id": f"chatcmpl-{correlation_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "hbllm-large-io",
                    "hbllm_session_id": session_id,
                    "hbllm_turn_status": lio_status,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": lio_ans},
                            "finish_reason": lio_finish,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": int(lio_res.get("ingest", {}).get("total_tokens_est", 0)),
                        "completion_tokens": len(lio_ans.split()),
                        "total_tokens": int(lio_res["llm_tokens_used"]),
                    },
                }
                if idem_key:
                    await _finish_idempotency(
                        tenant_id=tenant_id,
                        principal_id=oai_principal.principal_id,
                        session_id="",
                        idempotency_key=idem_key,
                        request_digest=req_digest,
                        response_payload=lio_payload,
                    )
                return JSONResponse(
                    content=lio_payload,
                    headers={"X-HBLLM-Engine": "hcir-large-io", "X-Session-Id": session_id},
                )
            dispatched_canonical = True
            hcir_hit = await _try_pure_hcir_chat_result(
                tenant_id,
                last_user_msg,
                session_id=session_id,
                principal=oai_principal,
                attributed_history=prior_history,
            )
            if hcir_hit is not None:
                hcir_text, _conf, _intv_id, pending_intv, turn_status = hcir_hit
                finish_reason = _map_openai_finish_reason(turn_status, pending_intv)
                logger.info(
                    "HCIR autonomy: status=%s for tenant=%s input_chars=%d",
                    turn_status,
                    tenant_id,
                    len(last_user_msg),
                )
                if not request.stream:
                    from fastapi.responses import JSONResponse

                    hcir_payload = {
                        "id": f"chatcmpl-{correlation_id}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": "hbllm-pure-hcir",
                        "hbllm_session_id": session_id,
                        "hbllm_turn_status": turn_status,
                        "pending_intervention": pending_intv,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": hcir_text,
                                },
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(last_user_msg.split()),
                            "completion_tokens": len(hcir_text.split()),
                            "total_tokens": 0,
                        },
                    }
                    if idem_key:
                        await _finish_idempotency(
                            tenant_id=tenant_id,
                            principal_id=oai_principal.principal_id,
                            session_id="",
                            idempotency_key=idem_key,
                            request_digest=req_digest,
                            response_payload=hcir_payload,
                        )
                    return JSONResponse(
                        content=hcir_payload,
                        headers={"X-HBLLM-Engine": "pure-hcir", "X-Session-Id": session_id},
                    )
                if idem_key:
                    await _finish_idempotency(
                        tenant_id=tenant_id,
                        principal_id=oai_principal.principal_id,
                        session_id="",
                        idempotency_key=idem_key,
                        request_digest=req_digest,
                        response_payload={
                            "object": "chat.completion.stream_receipt",
                            "correlation_id": correlation_id,
                            "hbllm_session_id": session_id,
                            "model": "hbllm-pure-hcir",
                            "engine": "pure-hcir",
                            "text": hcir_text,
                            "hbllm_turn_status": turn_status,
                            "finish_reason": finish_reason,
                            "pending_intervention": pending_intv,
                        },
                    )
                return _build_hcir_sse_response(
                    correlation_id=correlation_id,
                    model="hbllm-pure-hcir",
                    text=hcir_text,
                    turn_status=turn_status,
                    finish_reason=finish_reason,
                    pending_intervention=pending_intv,
                    engine_header="pure-hcir",
                    extra_headers={"X-Session-Id": session_id},
                )
            if idem_key and idem_owner:
                brain_chk = _state.get("brain")
                bus_chk = getattr(brain_chk, "bus", None)
                await _finish_idempotency(
                    tenant_id=tenant_id,
                    principal_id=oai_principal.principal_id,
                    session_id="",
                    idempotency_key=idem_key,
                    request_digest=req_digest,
                    response_payload=None,
                    outcome="unknown" if bus_chk else "release",
                )
        except BaseException:
            if idem_key and idem_owner:
                await _finish_idempotency(
                    tenant_id=tenant_id,
                    principal_id=oai_principal.principal_id,
                    session_id="",
                    idempotency_key=idem_key,
                    request_digest=req_digest,
                    response_payload=None,
                    outcome="unknown" if dispatched_canonical else "release",
                )
            raise

    # ── Brain pipeline path (existing) ───────────────────────────────
    # Flatten the messages list into a single prompt for HBLLM
    text_prompt = ""
    for msg in request.messages:
        text_prompt += f"{msg.role.capitalize()}: {msg.content}\n\n"

    text_prompt += "Assistant:"

    brain = _state.get("brain")
    bus = getattr(brain, "bus", None)
    if not bus:
        raise HTTPException(
            status_code=503,
            detail="Turn unresolved by Pure-HCIR and no brain bus configured",
        )

    if not request.stream:
        response_future: asyncio.Future[Message] = asyncio.get_event_loop().create_future()

        async def output_handler(msg: Message) -> None:
            if msg.correlation_id == correlation_id and not response_future.done():
                response_future.set_result(msg)

        sub = await bus.subscribe("sensory.output", output_handler)

        query_msg = Message(
            type=MessageType.QUERY,
            source_node_id="api_server",
            tenant_id=tenant_id,
            session_id=session_id,
            topic="router.query",
            payload=QueryPayload(text=text_prompt).model_dump(),
            correlation_id=correlation_id,
        )
        await bus.publish("router.query", query_msg)

        try:
            result_msg = await asyncio.wait_for(response_future, timeout=api_timeout)
            response_text = result_msg.payload.get("text", "")

            return {
                "id": f"chatcmpl-{correlation_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": response_text},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(text_prompt) // 4,
                    "completion_tokens": len(response_text) // 4,
                    "total_tokens": (len(text_prompt) + len(response_text)) // 4,
                },
            }
        except (TimeoutError, asyncio.TimeoutError):
            raise HTTPException(status_code=504, detail=f"Pipeline timed out ({int(api_timeout)}s)")
        finally:
            await bus.unsubscribe(sub)

    else:
        # Stream=True handling
        token_queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def stream_handler(msg: Message) -> None:
            if msg.correlation_id == correlation_id:
                text = msg.payload.get("text", "")
                await token_queue.put(text)
                await token_queue.put(None)  # Signal completion

        sub = await bus.subscribe("sensory.output", stream_handler)

        async def _cleanup_completion_sub() -> None:
            try:
                await bus.unsubscribe(sub)
            except Exception as exc:
                logger.debug("chat_completions unsubscribe ignored: %s", exc)

        query_msg = Message(
            type=MessageType.QUERY,
            source_node_id="api_server",
            tenant_id=tenant_id,
            session_id=session_id,
            topic="router.query",
            payload=QueryPayload(text=text_prompt).model_dump(),
            correlation_id=correlation_id,
        )
        try:
            await bus.publish("router.query", query_msg)
        except Exception:
            await _cleanup_completion_sub()
            raise

        async def event_generator() -> Any:
            import json as _json

            try:
                # Issue initial chunk
                yield f"data: {_json.dumps({'id': f'chatcmpl-{correlation_id}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': request.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"

                while True:
                    try:
                        chunk = await asyncio.wait_for(token_queue.get(), timeout=stream_timeout)
                    except (TimeoutError, asyncio.TimeoutError):
                        yield f"data: {_json.dumps({'id': f'chatcmpl-{correlation_id}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': request.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'timeout'}]})}\n\n"
                        break

                    if chunk is None:
                        yield f"data: {_json.dumps({'id': f'chatcmpl-{correlation_id}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': request.model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
                        yield "data: [DONE]\n\n"
                        break
                    else:
                        # Stream tokens naturally
                        tokens = chunk.split(" ")
                        for idx, tok in enumerate(tokens):
                            piece = tok if idx == 0 else " " + tok
                            yield f"data: {_json.dumps({'id': f'chatcmpl-{correlation_id}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': request.model, 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"

            except asyncio.CancelledError:
                pass
            finally:
                await _cleanup_completion_sub()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )


# Memory, sync, feedback, knowledge, and rules endpoints are now in routes/memory.py (memory_router)


# ─── WebSocket Streaming ─────────────────────────────────────────────────────


@app.websocket("/v1/chat/ws")
async def chat_websocket(ws: WebSocket) -> None:
    """
    Bidirectional WebSocket for real-time chat streaming.

    Authentication: Pass a JWT token as a query parameter:
        ws://host/v1/chat/ws?token=<jwt>
    """
    import os

    import jwt as pyjwt

    # ── 1. Extract and verify JWT ──
    from hbllm.hcir.kernel.normative import PrincipalContext
    from hbllm.hcir.types import TrustTier
    from hbllm.security.tenant_guard import TenantContext
    from hbllm.serving.auth import _role_to_trust_tier

    token = ws.query_params.get("token", "")
    unsafe_dev_auth = os.environ.get("HBLLM_UNSAFE_DEV_AUTH", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if not token and os.environ.get("HBLLM_ENV", "").lower() != "production" and unsafe_dev_auth:
        from hbllm.security.identity_resolver import resolve_sovereign_identity

        tenant_id, device_id = resolve_sovereign_identity()
        user_id = tenant_id
        ws_principal = PrincipalContext(
            principal_id=str(user_id),
            role_tag="owner",
            trust_tier=TrustTier.ADMIN,
            auth_method="unsafe_dev_auth_ws",
            auth_confidence=0.5,
        )
    else:
        if not token:
            await ws.close(code=1008, reason="Missing authentication token")
            return

        secret_key = os.environ.get("HBLLM_JWT_SECRET", "")
        if not secret_key:
            auth_mw = next(
                (
                    m
                    for m in getattr(app, "user_middleware", [])
                    if hasattr(m, "kwargs") and "secret_key" in m.kwargs
                ),
                None,
            )
            if auth_mw:
                secret_key = auth_mw.kwargs.get("secret_key", "")

        if not secret_key:
            logger.warning("Chat WS: No JWT secret configured — rejecting connection")
            await ws.close(code=1011, reason="Server auth not configured")
            return

        try:
            payload = pyjwt.decode(token, secret_key, algorithms=["HS256"])
            tenant_id = payload.get("tenant_id")
            if not tenant_id:
                await ws.close(code=1008, reason="Token missing tenant_id")
                return
            user_id = payload.get("user_id", "default")
            device_id = payload.get("device_id", "default")
            role_tag = str(payload.get("role", "member") or "member")
            ws_principal = PrincipalContext(
                principal_id=str(user_id),
                role_tag=role_tag,
                trust_tier=_role_to_trust_tier(role_tag, payload.get("trust_tier")),
                auth_method="jwt_ws",
                auth_confidence=1.0,
            )
        except pyjwt.ExpiredSignatureError:
            await ws.close(code=1008, reason="Token expired")
            return
        except pyjwt.InvalidTokenError:
            await ws.close(code=1008, reason="Invalid token")
            return

    await ws.accept()
    import json as _json

    ws_sub_bus: Any = None
    ws_sub: Any = None
    pending_futures: dict[str, asyncio.Future[Message]] = {}

    async def ws_output_handler(msg: Message) -> None:
        fut = pending_futures.get(msg.correlation_id or "")
        if fut is not None and not fut.done():
            fut.set_result(msg)

    try:
        async with TenantContext(tenant_id, user_id=user_id, device_id=device_id):
            while True:
                # Receive user message
                raw = await ws.receive_text()
                try:
                    data = _json.loads(raw)
                except _json.JSONDecodeError:
                    await ws.send_json({"error": "Invalid JSON"})
                    continue

                session_id = data.get("session_id", str(uuid.uuid4()))
                text = data.get("text", "")

                if not text:
                    await ws.send_json({"error": "Missing 'text' field"})
                    continue

                correlation_id = str(uuid.uuid4())
                hcir_hit = await _try_pure_hcir_chat_result(
                    tenant_id, text, session_id=session_id, principal=ws_principal
                )
                if hcir_hit is not None:
                    response_text, conf, intv_id, pending_intv, turn_status = hcir_hit
                    tokens = response_text.split(" ")
                    for i, token in enumerate(tokens):
                        piece = token if i == 0 else " " + token
                        await ws.send_json({"token": piece, "done": False})
                    await ws.send_json(
                        {
                            "token": "",
                            "done": True,
                            "correlation_id": correlation_id,
                            "engine": "pure-hcir",
                            "status": turn_status,
                            "confidence": conf,
                            "pending_intervention": pending_intv,
                            "intervention_id": intv_id,
                        }
                    )
                    continue

                brain = _state.get("brain")
                bus = getattr(brain, "bus", None)
                if not bus:
                    await ws.send_json({"error": "Brain pipeline not initialized"})
                    await ws.close(code=1011)
                    return

                if ws_sub is None or ws_sub_bus is not bus:
                    if ws_sub_bus is not None and ws_sub is not None:
                        try:
                            await ws_sub_bus.unsubscribe(ws_sub)
                        except Exception as exc:
                            logger.debug("WebSocket old-bus unsubscribe ignored: %s", exc)
                    ws_sub = await bus.subscribe("sensory.output", ws_output_handler)
                    ws_sub_bus = bus

                response_future: asyncio.Future[Message] = asyncio.get_event_loop().create_future()
                pending_futures[correlation_id] = response_future

                # Wait for response and stream it
                try:
                    # Store user message
                    memory_msg = Message(
                        type=MessageType.EVENT,
                        source_node_id="api_server",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        session_id=session_id,
                        topic="memory.store",
                        payload={
                            "session_id": session_id,
                            "tenant_id": tenant_id,
                            "role": "user",
                            "content": text,
                            "user_id": user_id,
                            "device_id": device_id,
                        },
                    )
                    await bus.publish("memory.store", memory_msg)

                    # Route the query
                    query_msg = Message(
                        type=MessageType.QUERY,
                        source_node_id="api_server",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        session_id=session_id,
                        topic="router.query",
                        payload=QueryPayload(text=text).model_dump(),
                        correlation_id=correlation_id,
                    )
                    await bus.publish("router.query", query_msg)

                    from hbllm.serving.prompt_context import ServingConfig

                    config = _state.get("config") or ServingConfig()
                    api_timeout = config.api_timeout

                    result_msg = await asyncio.wait_for(response_future, timeout=api_timeout)
                    response_text = result_msg.payload.get("text", "")

                    # Stream token-by-token for a natural feel
                    tokens = response_text.split(" ")
                    for i, token in enumerate(tokens):
                        piece = token if i == 0 else " " + token
                        await ws.send_json({"token": piece, "done": False})

                    await ws.send_json(
                        {
                            "token": "",
                            "done": True,
                            "correlation_id": correlation_id,
                        }
                    )

                    # Store assistant response
                    store_msg = Message(
                        type=MessageType.EVENT,
                        source_node_id="api_server",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        session_id=session_id,
                        topic="memory.store",
                        payload={
                            "session_id": session_id,
                            "tenant_id": tenant_id,
                            "role": "assistant",
                            "content": response_text,
                            "user_id": user_id,
                            "device_id": device_id,
                        },
                    )
                    await bus.publish("memory.store", store_msg)

                except (TimeoutError, asyncio.TimeoutError):
                    await ws.send_json({"token": "", "done": True, "error": "timeout"})
                finally:
                    pending_futures.pop(correlation_id, None)

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error("WebSocket error: %s", e)
        try:
            await ws.close(code=1011)
        except Exception as e:
            logger.debug(
                "[Api] ─── CLI Entry Point ──────────────────────────────────────────────────────────: %s",
                e,
            )
    finally:
        pending_futures.clear()
        if ws_sub_bus is not None and ws_sub is not None:
            try:
                await ws_sub_bus.unsubscribe(ws_sub)
            except Exception as exc:
                logger.debug("WebSocket unsubscribe ignored: %s", exc)


app.include_router(audio_router)
app.include_router(device_router)
app.include_router(large_io_router)


def main() -> None:
    """Run the FastAPI server with uvicorn."""
    import uvicorn

    parser = argparse.ArgumentParser(description="HBLLM Cognitive API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    uvicorn.run(
        "hbllm.serving.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        loop="uvloop",
    )


if __name__ == "__main__":
    main()

"""
FastAPI HTTP Server for the HBLLM Cognitive Architecture.

Exposes the full brain pipeline (Router → Workspace → Domain Modules →
Critic → Decision) as REST endpoints with multi-tenant session isolation.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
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
    Depends,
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
    from hbllm.serving.provider import get_provider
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

    provider_name = os.getenv("HBLLM_PROVIDER")
    provider_model = os.getenv("HBLLM_PROVIDER_MODEL")

    _KNOWN_PROVIDERS = {
        "openai",
        "anthropic",
        "ollama",
        "local",
        "groq",
        "nvidia",
        "google",
        "deepseek",
    }

    is_provider = False
    if provider_name:
        is_provider = True
    elif "/" in model_size and not os.path.exists(model_size):
        prefix = model_size.split("/")[0].lower()
        if prefix in _KNOWN_PROVIDERS:
            is_provider = True
        else:
            is_provider = False
            logger.info("Detected HuggingFace model ID: %s — routing to local loading", model_size)

    if is_provider:
        prov = (
            model_size
            if ("/" in model_size and not provider_name)
            else (
                f"{provider_name}/{provider_model}"
                if provider_model
                else (provider_name or model_size)
            )
        )
        provider_base_urls = {
            "openai": "OPENAI_BASE_URL",
            "ollama": "OLLAMA_BASE_URL",
            "groq": "GROQ_BASE_URL",
            "nvidia": "NVIDIA_BASE_URL",
        }
        selected_base_url_key = (
            provider_base_urls.get(provider_name.lower()) if provider_name else None
        )
        base_url = (
            os.getenv("HBLLM_PROVIDER_BASE_URL")
            or (os.getenv(selected_base_url_key) if selected_base_url_key else None)
            or os.getenv("OPENAI_BASE_URL")
            or os.getenv("OLLAMA_BASE_URL")
            or os.getenv("GROQ_BASE_URL")
            or os.getenv("NVIDIA_BASE_URL")
        )
        provider_env_keys = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "groq": "GROQ_API_KEY",
            "nvidia": "NVIDIA_API_KEY",
        }
        selected_env_key = provider_env_keys.get(provider_name.lower()) if provider_name else None
        api_key = os.getenv("HBLLM_PROVIDER_API_KEY") or (
            os.getenv(selected_env_key) if selected_env_key else None
        )
        provider_kwargs: dict[str, Any] = {}
        if base_url:
            provider_kwargs["base_url"] = base_url
        if api_key:
            provider_kwargs["api_key"] = api_key
        try:
            _state["provider"] = get_provider(prov, **provider_kwargs)
            logger.info("Initialized external LLM provider alongside HCIR: %s", prov)
        except Exception as exc:
            logger.warning("Optional provider '%s' unavailable: %s", prov, exc)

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

    # Initialize FederatedMailbox
    try:
        from hbllm.network.federation.mailbox import FederatedMailbox

        mailbox = FederatedMailbox(bus=bus, embedder=None)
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


async def _boot_provider_mode() -> None:
    """Lightweight mode: use external LLM providers without the full brain."""
    import os

    from hbllm.serving.provider import get_provider

    provider_name = os.getenv("HBLLM_PROVIDER", "openai")
    provider_model = os.getenv("HBLLM_PROVIDER_MODEL", None)

    kwargs = {}
    if provider_model:
        kwargs["model"] = provider_model

    provider = get_provider(provider_name, **kwargs)
    _state["provider"] = provider
    _state["mode"] = "provider"
    _state["bus"] = None

    logger.info("Provider mode: %s (no full brain)", provider.name)


@asynccontextmanager
async def lifespan(app: FastAPI) -> Any:
    """Boot the brain on startup, fall back to provider mode if it fails."""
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

    try:
        await _boot_brain(app=app, model_size=model_size)
        logger.info("Full brain pipeline active")
    except (ImportError, RuntimeError, ConnectionError, OSError) as e:
        logger.error("Full brain boot failed: %s — falling back to provider-only mode.", e)
        _state["brain_degraded"] = True
        await _boot_provider_mode()

    # ── Cloud features (SaaS layer) — graceful fallback for OSS mode ──
    try:
        from fastapi.staticfiles import StaticFiles
        from hbllm_cloud.admin_api import create_admin_router  # type: ignore[import-not-found]
        from hbllm_cloud.dashboard.routes import (  # type: ignore[import-not-found]
            create_dashboard_router,
        )
        from hbllm_cloud.tenant_manager import TenantManager  # type: ignore[import-not-found]

        from hbllm.hcir.kernel.governance.policies.policy_engine import PolicyEngine
        from hbllm.serving.security import ApiKeyManager

        tm = TenantManager(db_path="data/tenants.db")
        pe = PolicyEngine()
        pe.load_from_yaml("config/policies.yaml")
        akm = ApiKeyManager()
        akm.load_from_env()

        _state["tenant_manager"] = tm
        _state["policy_engine"] = pe
        _state["api_key_manager"] = akm

        # REST API
        admin_router = create_admin_router(tm, pe, akm)
        app.include_router(admin_router, prefix="/v1/admin")

        # Dashboard UI
        dashboard_router = create_dashboard_router(tm, pe, akm)
        app.include_router(dashboard_router, prefix="/admin")

        # Static files
        from pathlib import Path

        import hbllm_cloud.dashboard as _dash_pkg  # type: ignore[import-not-found]

        static_dir = Path(_dash_pkg.__file__).parent / "static"
        if static_dir.exists():
            app.mount("/admin/static", StaticFiles(directory=str(static_dir)), name="admin-static")

        # Auth middleware (protects /admin/* except /admin/login and /admin/static)
        from hbllm_cloud.dashboard.auth import (  # type: ignore[import-not-found]
            DashboardAuthMiddleware,
        )

        app.add_middleware(DashboardAuthMiddleware)

        # API security middleware (protects /v1/* with API key auth + rate limiting)
        from hbllm_cloud.api_middleware import (  # type: ignore[import-not-found]
            ApiSecurityMiddleware,
        )

        from hbllm.serving.security import SecurityRateLimiter

        rate_limiter = SecurityRateLimiter(requests_per_minute=60.0, burst_size=10.0)
        _state["rate_limiter"] = rate_limiter
        app.add_middleware(
            ApiSecurityMiddleware,
            api_key_manager=akm,
            rate_limiter=rate_limiter,
            usage_tracker=_state.get("usage_tracker"),
            billing=_state.get("billing"),
        )

        logger.info("☁️  Cloud features enabled (admin API, dashboard, auth, rate limiting)")
    except ImportError:
        logger.info("🔓 Running in open-source mode (no cloud features)")

    # ── Knowledge Base + Usage + Billing ──
    try:
        from hbllm_cloud.billing import BillingManager  # type: ignore[import-not-found]
        from hbllm_cloud.knowledge.api import (  # type: ignore[import-not-found]
            create_knowledge_router,
        )
        from hbllm_cloud.knowledge.embeddings import (  # type: ignore[import-not-found]
            EmbeddingsService,
        )
        from hbllm_cloud.knowledge.processor import (  # type: ignore[import-not-found]
            DocumentProcessor,
        )
        from hbllm_cloud.knowledge.vector_store import VectorStore  # type: ignore[import-not-found]
        from hbllm_cloud.usage import UsageTracker  # type: ignore[import-not-found]

        embeddings_svc = EmbeddingsService(provider=os.getenv("HBLLM_EMBEDDING_PROVIDER", "openai"))
        vector_store = VectorStore(db_path="data/vectors.db")
        processor = DocumentProcessor()
        usage_tracker = UsageTracker(db_path="data/usage.db")
        billing = BillingManager()

        _state["embeddings"] = embeddings_svc
        _state["vector_store"] = vector_store
        _state["processor"] = processor
        _state["usage_tracker"] = usage_tracker
        _state["billing"] = billing

        # Knowledge Base API
        kb_router = create_knowledge_router(vector_store, embeddings_svc, processor, usage_tracker)
        app.include_router(kb_router)

        # Usage & Billing endpoints
        @app.get("/v1/usage")
        async def get_usage(
            days: int = 30, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            return usage_tracker.get_tenant_usage(tenant_id, days)

        @app.get("/v1/usage/daily")
        async def get_daily_usage(
            days: int = 30, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            return {"daily": usage_tracker.get_daily_usage(tenant_id, days)}

        @app.get("/v1/billing/plans")
        async def list_plans() -> Any:
            return {"plans": billing.list_plans()}

        @app.get("/v1/billing")
        async def get_billing(
            days: int = 30, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            usage = usage_tracker.get_tenant_usage(tenant_id, days)
            cost = usage_tracker.estimate_cost(tenant_id, days)
            return {"usage": usage, "cost": cost}

        logger.info("📊 Knowledge base, usage tracking, and billing enabled")
    except ImportError as e:
        logger.info("Knowledge/billing modules not available: %s", e)

    # ── Tenant Portal (self-service UI) ──
    try:
        from fastapi.staticfiles import StaticFiles as SF2
        from hbllm_cloud.portal.routes import create_portal_router  # type: ignore[import-not-found]

        portal_router = create_portal_router(
            tenant_manager=_state.get("tenant_manager"),
            api_key_manager=_state.get("api_key_manager"),
            vector_store=_state.get("vector_store"),
            usage_tracker=_state.get("usage_tracker"),
            billing=_state.get("billing"),
            embeddings_service=_state.get("embeddings"),
            processor=_state.get("processor"),
        )
        app.include_router(portal_router, prefix="/portal")

        import hbllm_cloud.portal as _portal_pkg  # type: ignore[import-not-found]

        portal_static = Path(_portal_pkg.__file__).parent / "static"
        if portal_static.exists():
            app.mount("/portal/static", SF2(directory=str(portal_static)), name="portal-static")

        logger.info("🌐 Tenant portal enabled at /portal/")
    except ImportError as e:
        logger.info("Tenant portal not available: %s", e)

    # ── High-Value Platform Features ──
    try:
        from hbllm_cloud.agents import AgentRegistry  # type: ignore[import-not-found]
        from hbllm_cloud.extraction import DataExtractor  # type: ignore[import-not-found]
        from hbllm_cloud.multilang import MultiLanguageService  # type: ignore[import-not-found]
        from hbllm_cloud.workflows import WorkflowEngine  # type: ignore[import-not-found]

        provider = _state.get("provider")
        workflow_engine = WorkflowEngine(provider=provider)
        extractor = DataExtractor(provider=provider)
        agent_registry = AgentRegistry()
        multilang = MultiLanguageService(provider=provider)

        _state["workflow_engine"] = workflow_engine
        _state["extractor"] = extractor
        _state["agent_registry"] = agent_registry
        _state["multilang"] = multilang

        # ── Workflow Endpoints ──
        @app.get("/v1/workflows/templates")
        async def list_workflow_templates() -> Any:
            return {"templates": workflow_engine.list_templates()}

        @app.post("/v1/workflows/run")
        async def run_workflow(request: Request) -> Any:
            body = await request.json()
            result = await workflow_engine.run(
                template_id=body.get("template_id"),
                steps=body.get("steps"),
                variables=body.get("variables", {}),
            )
            return {
                "workflow_id": result.workflow_id,
                "steps_completed": result.steps_completed,
                "outputs": result.outputs,
                "tokens_used": result.tokens_used,
                "duration_ms": result.duration_ms,
            }

        # ── Data Extraction Endpoints ──
        @app.get("/v1/extract/schemas")
        async def list_extraction_schemas() -> Any:
            return {"schemas": extractor.list_schemas()}

        @app.post("/v1/extract")
        async def extract_data(
            request: Request, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            body = await request.json()
            result = await extractor.extract(
                text=body["text"],
                schema_id=body.get("schema_id"),
                schema=body.get("schema"),
                tenant_id=tenant_id,
            )
            return {
                "schema_id": result.schema_id,
                "data": result.data,
                "confidence": result.confidence,
                "tokens_used": result.tokens_used,
            }

        @app.post("/v1/classify")
        async def classify_text(request: Request) -> Any:
            body = await request.json()
            return await extractor.classify(
                text=body["text"],
                categories=body["categories"],
                multi_label=body.get("multi_label", False),
            )

        # ── Agent Endpoints ──
        @app.post("/v1/agents")
        async def create_agent(
            request: Request, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            body = await request.json()
            agent = agent_registry.create_agent(
                tenant_id=tenant_id,
                name=body["name"],
                system_prompt=body["system_prompt"],
                tools=body.get("tools", []),
            )
            return {"agent_id": agent.agent_id, "name": agent.name}

        @app.get("/v1/agents")
        async def list_agents(tenant_id: str = Depends(require_authenticated_tenant)) -> Any:
            agents = agent_registry.list_agents(tenant_id)
            return {"agents": [{"agent_id": a.agent_id, "name": a.name} for a in agents]}

        @app.get("/v1/agents/tools")
        async def list_agent_tools(
            tenant_id: str = Depends(require_authenticated_tenant),
        ) -> Any:
            return {"tools": agent_registry.list_tools(tenant_id)}

        @app.post("/v1/agents/{agent_id}/run")
        async def run_agent(
            agent_id: str,
            request: Request,
            tenant_id: str = Depends(require_authenticated_tenant),
        ) -> Any:
            body = await request.json()
            context = {
                "vector_store": _state.get("vector_store"),
                "embeddings": _state.get("embeddings"),
                "tenant_id": tenant_id,
            }
            result = await agent_registry.run_agent(
                agent_id=agent_id,
                user_message=body["message"],
                provider=provider,
                context=context,
            )
            return {
                "response": result.response,
                "tool_calls": result.tool_calls,
                "iterations": result.iterations,
                "tokens_used": result.tokens_used,
            }

        @app.post("/v1/agents/tools")
        async def register_tool(
            request: Request, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            body = await request.json()
            tool = agent_registry.register_webhook_tool(
                tenant_id=tenant_id,
                name=body["name"],
                description=body["description"],
                webhook_url=body["webhook_url"],
                parameters=body.get("parameters"),
            )
            return {"name": tool.name, "registered": True}

        # ── Multi-language Endpoints ──
        @app.post("/v1/detect-language")
        async def detect_language(request: Request) -> Any:
            body = await request.json()
            lang = await multilang.detect_language(body["text"])
            return {"language": lang, "name": multilang.SUPPORTED_LANGUAGES.get(lang, lang)}

        @app.post("/v1/translate")
        async def translate_text(request: Request) -> Any:
            body = await request.json()
            result = await multilang.translate(
                text=body["text"],
                target_lang=body["target_lang"],
                source_lang=body.get("source_lang"),
            )
            return {
                "translated": result.translated,
                "source_lang": result.source_lang,
                "target_lang": result.target_lang,
                "tokens_used": result.tokens_used,
            }

        @app.get("/v1/languages")
        async def list_languages() -> Any:
            return {"languages": multilang.list_languages()}

        # ── Embeddable Widget ──
        import hbllm_cloud.widget as _widget_pkg  # type: ignore[import-not-found]
        from fastapi.responses import FileResponse

        widget_path = Path(_widget_pkg.__file__).parent / "hbllm-widget.js"

        @app.get("/widget/hbllm-widget.js")
        async def serve_widget() -> Any:
            return FileResponse(
                str(widget_path),
                media_type="application/javascript",
                headers={
                    "Cache-Control": "public, max-age=3600",
                    "Access-Control-Allow-Origin": "*",
                },
            )

        logger.info(
            "🚀 Platform features enabled (workflows, extraction, agents, multilang, widget)"
        )
    except ImportError as e:
        logger.info("Platform features not available: %s", e)

    # ── AGI Differentiators: Multi-Perspective Analysis + XAI ──
    try:
        from hbllm_cloud.multi_perspective import (  # type: ignore[import-not-found]
            MultiPerspectiveAnalyzer,
        )
        from hbllm_cloud.xai import ExplainabilityEngine  # type: ignore[import-not-found]

        provider = _state.get("provider")
        mpa = MultiPerspectiveAnalyzer(provider=provider)
        xai = ExplainabilityEngine(db_path="data/xai.db")

        _state["multi_perspective"] = mpa
        _state["xai"] = xai

        # ── Multi-Perspective Analysis ──
        @app.get("/v1/analyze/lenses")
        async def list_lenses() -> Any:
            return {"lenses": mpa.list_lenses()}

        @app.post("/v1/analyze")
        async def multi_perspective_analyze(
            request: Request, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            body = await request.json()
            result = await mpa.analyze(
                query=body["query"],
                lenses=body.get("lenses"),
                context=body.get("context", ""),
                tenant_id=tenant_id,
            )
            return {
                "request_id": result.request_id,
                "synthesis": result.synthesis,
                "consensus_confidence": result.consensus_confidence,
                "perspectives": [
                    {
                        "lens": p.lens_id,
                        "name": p.lens_name,
                        "icon": p.icon,
                        "node_analog": p.node_analog,
                        "analysis": p.analysis,
                        "confidence": p.confidence,
                        "processing_time_ms": p.processing_time_ms,
                    }
                    for p in result.perspectives
                ],
                "lenses_used": result.lenses_used,
                "total_tokens": result.total_tokens,
                "total_duration_ms": result.total_duration_ms,
            }

        @app.post("/v1/analyze/quick")
        async def quick_analyze(request: Request) -> Any:
            body = await request.json()
            return await mpa.quick_analyze(
                query=body["query"],
                context=body.get("context", ""),
            )

        # ── Explainable AI (XAI) ──
        @app.get("/v1/xai/traces")
        async def get_traces(
            limit: int = 50, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            return {"traces": xai.get_tenant_traces(tenant_id, limit)}

        @app.get("/v1/xai/trace/{trace_id}")
        async def get_trace(trace_id: str) -> Any:
            trace = xai.get_trace(trace_id)
            if not trace:
                raise HTTPException(status_code=404, detail="Trace not found")
            return trace

        @app.get("/v1/xai/audit")
        async def get_audit_log(
            limit: int = 100, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            return {"audit_log": xai.get_audit_log(tenant_id, limit)}

        @app.get("/v1/xai/compliance")
        async def compliance_report(
            days: int = 30, tenant_id: str = Depends(require_authenticated_tenant)
        ) -> Any:
            return xai.get_compliance_report(tenant_id, days)

        logger.info("🧠 AGI features enabled (multi-perspective analysis, explainable AI)")
    except ImportError as e:
        logger.info("AGI features not available: %s", e)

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
from hbllm.serving.routes import health_router, memory_router, notification_router
from hbllm.serving.studio import router as studio_router

app.include_router(studio_router)
app.include_router(health_router)
app.include_router(memory_router)
app.include_router(notification_router)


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

    # 3. Context compression (if recalled_context > ~300 tokens / 1200 chars)
    if len(ctx.recalled_context) > 1200:
        provider = None
        if _state.get("provider"):
            provider = _state["provider"]
        elif _state.get("brain") and hasattr(_state["brain"], "provider"):
            provider = _state["brain"].provider

        if provider:
            original_recalled = ctx.recalled_context
            try:
                compress_resp = await provider.generate(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Compress the following recalled memories into a concise "
                                "bullet-point list of key facts relevant to the user's query. "
                                "Keep only essential information. Be extremely concise."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"User query: {user_text}\n\nRecalled memories:\n{ctx.recalled_context}"
                            ),
                        },
                    ]
                )
                ctx.recalled_context = compress_resp.content
                logger.debug(
                    "[ContextLayer] Compressed recalled context: %d → %d chars",
                    len(original_recalled),
                    len(ctx.recalled_context),
                )
            except Exception as e:
                # Strict fallback: truncate oldest memories instead of using raw
                logger.warning("Context compression failed — truncating oldest: %s", e)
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


# ─── Provider-based Chat (lightweight) ────────────────────────────────────────


async def _chat_via_provider(request: ChatRequest) -> ChatResponse:
    """Handle chat using the LLM provider abstraction (no brain pipeline)."""
    from hbllm.serving.provider import get_provider

    correlation_id = str(uuid.uuid4())

    # Resolve provider: request override → state default
    if request.provider:
        if (
            request.provider == "local"
            and _state.get("brain")
            and hasattr(_state["brain"], "provider")
        ):
            provider = _state["brain"].provider
        else:
            provider = get_provider(request.provider)
    elif "provider" in _state:
        provider = _state["provider"]
    elif _state.get("brain") and hasattr(_state["brain"], "provider"):
        provider = _state["brain"].provider
    else:
        raise HTTPException(status_code=503, detail="No LLM provider configured")

    # Build messages
    messages = []

    bus = _state.get("bus")
    system_content = request.system_prompt
    if not system_content:
        if bus:
            try:
                from hbllm.serving.prompt_context import get_dynamic_system_prompt

                system_content = await get_dynamic_system_prompt(
                    bus, request.tenant_id, "api_server"
                )
            except Exception as e:
                logger.warning("Failed to generate dynamic system prompt: %s", e)
        if not system_content:
            system_content = (
                "You are Sentra, an advanced cognitive AI assistant powered by the HBLLM modular architecture. "
                "You have access to various cognitive and tool modules, including a BrowserNode (which allows "
                "you to browse the web and search for real-time information), an ExecutionNode (for running "
                "Python code in a secure sandbox), a LogicNode (powered by Z3 for symbolic reasoning), and a "
                "persistent memory node. Be helpful, precise, and accurate."
            )

    # ── RAG: inject relevant knowledge base context ──
    rag_context = ""
    vector_store = _state.get("vector_store")
    embeddings_svc = _state.get("embeddings")
    if vector_store and embeddings_svc:
        try:
            query_embedding = await embeddings_svc.embed_single(request.text)
            results = vector_store.search(
                tenant_id=request.tenant_id,
                query_embedding=query_embedding,
                top_k=3,
                min_score=0.4,
            )
            if results:
                context_parts = []
                for r in results:
                    context_parts.append(f"[{r['filename']}]: {r['content']}")
                rag_context = "\n\n".join(context_parts)
                system_content += (
                    "\n\n--- Relevant Knowledge Base Documents ---\n"
                    + rag_context
                    + "\n--- End of Documents ---\n"
                    "Use the above documents to inform your answer when relevant."
                )
        except Exception as e:
            logger.warning("RAG retrieval failed: %s", e)

    # ── Shared context layer: retrieve history + memory recall ──
    filtered_history: list[dict[str, Any]] = []
    ctx = None
    if bus:
        filtered_history, ctx = await _prepare_chat_context(
            bus,
            request.tenant_id,
            request.session_id,
            request.text,
            request.user_id,
            request.device_id,
            correlation_id,
        )

    # Inject memory context into system prompt
    if ctx and ctx.summary_context:
        system_content += (
            "\n\n--- Sleep Summaries ---\n" + ctx.summary_context + "\n--- End Summaries ---"
        )
    if ctx and ctx.recalled_context:
        system_content += (
            "\n\n--- Recalled Memories ---\n" + ctx.recalled_context + "\n--- End Memories ---\n"
            "Use the above recalled memories to inform your answer when relevant."
        )

    messages.append({"role": "system", "content": system_content})

    # Append history turns in chronological order
    for turn in filtered_history:
        messages.append({"role": turn.get("role"), "content": turn.get("content", "")})

    messages.append({"role": "user", "content": sanitize_input(request.text)})

    # Apply policy engine if available
    policy_engine = _state.get("policy_engine")
    if policy_engine:
        violation = policy_engine.check(request.text, tenant_id=request.tenant_id)
        if violation and violation.get("action") == "block":
            return ChatResponse(
                tenant_id=request.tenant_id,
                session_id=request.session_id,
                correlation_id=correlation_id,
                response_text=f"Request blocked by policy: {violation.get('reason', 'policy violation')}",
                source_node="policy_engine",
                provider_used=provider.name,
            )

    # Call provider
    try:
        response = await provider.generate(messages)
    except Exception as e:
        logger.error("Provider %s failed: %s", provider.name, e)
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e}")

    # ── Track usage ──
    usage_tracker = _state.get("usage_tracker")
    if usage_tracker:
        usage_tracker.record_chat(
            tenant_id=request.tenant_id,
            prompt_tokens=response.usage.get("prompt_tokens", 0),
            completion_tokens=response.usage.get("completion_tokens", 0),
            provider=provider.name,
        )

    return ChatResponse(
        tenant_id=request.tenant_id,
        session_id=request.session_id,
        correlation_id=correlation_id,
        response_text=response.content,
        source_node="provider",
        provider_used=provider.name,
        usage=response.usage,
    )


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


async def _try_pure_hcir_chat(
    tenant_id: str,
    text: str,
    *,
    session_id: str = "default_session",
    principal: Any | None = None,
) -> tuple[str, float] | None:
    """Attempt a deterministic Pure-HCIR turn via the per-tenant `CognitiveSystemRegistry`."""
    from starlette.concurrency import run_in_threadpool

    from hbllm.serving.cognitive_registry import get_cognitive_registry

    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    _state.setdefault("cognitive_registry", registry)
    try:
        override_system = _state.get("cognitive_system")
        if override_system is not None:
            hcir_result = await run_in_threadpool(
                lambda: override_system.process_dialogue(text, principal=principal)
            )
            hcir_ok = bool(getattr(hcir_result, "is_success", False))
            hcir_text = str(getattr(hcir_result, "response_text", "") or "")
            if hcir_ok and hcir_text:
                registry.record_session_turn(tenant_id, session_id, "user", text)
                registry.record_session_turn(tenant_id, session_id, "assistant", hcir_text)
        else:
            hcir_result = await registry.process_dialogue(
                tenant_id, text, session_id=session_id, principal=principal
            )
            hcir_ok = bool(getattr(hcir_result, "is_success", False))
            hcir_text = str(getattr(hcir_result, "response_text", "") or "")
        if str(getattr(hcir_result, "error_type", "") or "") == "persistence_failed":
            raise HTTPException(status_code=503, detail="persistence_unavailable")
        if hcir_ok and hcir_text:
            conf = float(getattr(hcir_result, "confidence", 1.0) or 1.0)
            return hcir_text, conf
        logger.debug(
            "HCIR fallback to brain pipeline: %s",
            getattr(hcir_result, "error_type", type(hcir_result).__name__),
        )
    except HTTPException:
        raise
    except Exception:
        fallbacks = registry.record_fallback()
        logger.warning(
            "Pure-HCIR fast path failed (fallbacks=%d); falling back to brain pipeline",
            fallbacks,
            exc_info=True,
        )
    return None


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

    # Explicit provider override always uses provider path
    if request.provider:
        return await _chat_via_provider(request)

    lio = await _get_tenant_large_io_service(request.tenant_id)
    if lio.should_route_large_io(request.text):
        lio_res = await lio.process_large_turn(
            tenant_id=request.tenant_id,
            text=request.text,
            session_id=request.session_id,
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

    hcir_hit = await _try_pure_hcir_chat(
        request.tenant_id,
        request.text,
        session_id=request.session_id,
        principal=extract_principal_context(api_req),
    )
    if hcir_hit is not None:
        resp_text, conf = hcir_hit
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
            usage={
                "prompt_tokens": len(request.text.split()),
                "completion_tokens": len(resp_text.split()),
                "total_tokens": 0,
            },
        )

    if _state.get("brain") is not None:
        return await _chat_via_brain(request)
    return await _chat_via_provider(request)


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

    hcir_hit = await _try_pure_hcir_chat(
        request.tenant_id,
        request.text,
        session_id=request.session_id,
        principal=extract_principal_context(api_req),
    )
    if hcir_hit is not None:
        hcir_text, _ = hcir_hit

        async def hcir_event_generator() -> Any:
            import json as _json

            tokens = hcir_text.split(" ")
            for idx, tok in enumerate(tokens):
                piece = tok if idx == 0 else " " + tok
                yield f"data: {_json.dumps({'token': piece, 'done': False})}\n\n"
            yield f"data: {_json.dumps({'token': '', 'done': True, 'correlation_id': correlation_id, 'source_node': 'pure-hcir'})}\n\n"

        return StreamingResponse(
            hcir_event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-HBLLM-Engine": "pure-hcir",
            },
        )

    brain = _state.get("brain")
    bus = getattr(brain, "bus", None)
    if not bus:
        if _state.get("provider") is not None or request.provider:
            prov_resp = await _chat_via_provider(request)

            async def _prov_stream() -> Any:
                import json as _json

                for idx, tok in enumerate(prov_resp.response_text.split(" ")):
                    piece = tok if idx == 0 else " " + tok
                    yield f"data: {_json.dumps({'token': piece, 'done': False})}\n\n"
                yield f"data: {_json.dumps({'token': '', 'done': True, 'correlation_id': correlation_id, 'source_node': 'provider'})}\n\n"

            return StreamingResponse(
                _prov_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        raise HTTPException(
            status_code=503,
            detail="Turn unresolved by Pure-HCIR and no external provider or brain bus configured",
        )

    token_queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def fragment_handler(msg: Message) -> None:
        """Handle real-time fragment events from ExpressionStream."""
        if msg.correlation_id == correlation_id:
            text = msg.payload.get("text", "")
            if text:
                await token_queue.put(text)

    async def output_handler(msg: Message) -> None:
        """Handle final complete output — signals stream end."""
        if msg.correlation_id == correlation_id:
            text = msg.payload.get("text", "")
            # If no fragments were streamed, emit the full text as fallback
            if token_queue.empty() and text:
                await token_queue.put(text)
            await token_queue.put(None)  # Signal completion

    async def interrupt_handler(msg: Message) -> None:
        """Handle barge-in interruption — terminate stream immediately."""
        # Signal the SSE stream to end with an interruption marker
        await token_queue.put("__INTERRUPTED__")

    await bus.subscribe("sensory.output.fragment", fragment_handler)
    await bus.subscribe("sensory.output", output_handler)
    await bus.subscribe("sensory.output.interrupted", interrupt_handler)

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

                if chunk is None:
                    yield f"data: {_json.dumps({'token': '', 'done': True, 'correlation_id': correlation_id})}\n\n"
                    break
                elif chunk == "__INTERRUPTED__":
                    yield f"data: {_json.dumps({'token': '', 'done': True, 'interrupted': True, 'correlation_id': correlation_id})}\n\n"
                    break
                else:
                    yield f"data: {_json.dumps({'token': chunk, 'done': False})}\n\n"
        except asyncio.CancelledError:
            pass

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
    session_id = str(uuid.uuid4())
    correlation_id = str(uuid.uuid4())

    # ── Large-I/O & Pure-HCIR fast path (non-streaming & streaming) ──
    last_user_msg = next(
        (m.content for m in reversed(request.messages) if m.role == "user"),
        None,
    )
    if last_user_msg:
        lio = await _get_tenant_large_io_service(tenant_id)
        if lio.should_route_large_io(last_user_msg) and not request.stream:
            from fastapi.responses import JSONResponse

            lio_res = await lio.process_large_turn(
                tenant_id=tenant_id,
                text=last_user_msg,
                session_id=session_id,
            )
            lio_ans = str(lio_res["answer"])
            return JSONResponse(
                content={
                    "id": f"chatcmpl-{correlation_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "hbllm-large-io",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": lio_ans},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": int(lio_res.get("ingest", {}).get("total_tokens_est", 0)),
                        "completion_tokens": len(lio_ans.split()),
                        "total_tokens": int(lio_res["llm_tokens_used"]),
                    },
                },
                headers={"X-HBLLM-Engine": "hcir-large-io"},
            )
        hcir_hit = await _try_pure_hcir_chat(
            tenant_id,
            last_user_msg,
            session_id=session_id,
            principal=extract_principal_context(api_req),
        )
        if hcir_hit is not None:
            hcir_text, _ = hcir_hit
            logger.info(
                "HCIR autonomy: success for tenant=%s input=%s",
                tenant_id,
                last_user_msg[:80],
            )
            if not request.stream:
                from fastapi.responses import JSONResponse

                return JSONResponse(
                    content={
                        "id": f"chatcmpl-{correlation_id}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": "hbllm-pure-hcir",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": hcir_text,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(last_user_msg.split()),
                            "completion_tokens": len(hcir_text.split()),
                            "total_tokens": 0,
                        },
                    },
                    headers={"X-HBLLM-Engine": "pure-hcir"},
                )

            async def hcir_completion_stream() -> Any:
                import json as _json

                yield f"data: {_json.dumps({'id': f'chatcmpl-{correlation_id}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': 'hbllm-pure-hcir', 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
                for idx, tok in enumerate(hcir_text.split(" ")):
                    piece = tok if idx == 0 else " " + tok
                    yield f"data: {_json.dumps({'id': f'chatcmpl-{correlation_id}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': 'hbllm-pure-hcir', 'choices': [{'index': 0, 'delta': {'content': piece}, 'finish_reason': None}]})}\n\n"
                yield f"data: {_json.dumps({'id': f'chatcmpl-{correlation_id}', 'object': 'chat.completion.chunk', 'created': int(time.time()), 'model': 'hbllm-pure-hcir', 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                hcir_completion_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                    "X-HBLLM-Engine": "pure-hcir",
                },
            )

    # ── Brain pipeline path (existing) ───────────────────────────────
    # Flatten the messages list into a single prompt for HBLLM
    text_prompt = ""
    for msg in request.messages:
        text_prompt += f"{msg.role.capitalize()}: {msg.content}\n\n"

    text_prompt += "Assistant:"

    brain = _state.get("brain")
    bus = getattr(brain, "bus", None)
    if not bus:
        provider = _state.get("provider")
        if provider is not None and not request.stream:
            prov_msgs = [{"role": m.role, "content": m.content} for m in request.messages]
            prov_res = await provider.generate(prov_msgs)
            return {
                "id": f"chatcmpl-{correlation_id}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": prov_res.content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": prov_res.usage,
            }
        raise HTTPException(
            status_code=503,
            detail="Turn unresolved by Pure-HCIR and no external provider or brain bus configured",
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

        await bus.subscribe("sensory.output", stream_handler)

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

    from hbllm.security.tenant_guard import TenantContext

    # ── 1. Extract and verify JWT ──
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
        except pyjwt.ExpiredSignatureError:
            await ws.close(code=1008, reason="Token expired")
            return
        except pyjwt.InvalidTokenError:
            await ws.close(code=1008, reason="Invalid token")
            return

    await ws.accept()
    import json as _json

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
                hcir_hit = await _try_pure_hcir_chat(tenant_id, text, session_id=session_id)
                if hcir_hit is not None:
                    response_text, _ = hcir_hit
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
                        }
                    )
                    continue

                brain = _state.get("brain")
                bus = getattr(brain, "bus", None)
                if not bus:
                    await ws.send_json({"error": "Brain pipeline not initialized"})
                    await ws.close(code=1011)
                    return

                response_future: asyncio.Future[Message] = asyncio.get_event_loop().create_future()

                async def output_handler(msg: Message) -> None:
                    if msg.correlation_id == correlation_id and not response_future.done():
                        response_future.set_result(msg)

                await bus.subscribe("sensory.output", output_handler)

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

                # Wait for response and stream it
                try:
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

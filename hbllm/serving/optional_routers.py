"""Optional `hbllm_cloud` SaaS, knowledge/billing, portal, platform, and XAI routers."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request

from hbllm.serving.auth import require_authenticated_tenant

logger = logging.getLogger(__name__)


def _register_cloud_saas(app: FastAPI, state: dict[str, Any]) -> None:
    try:
        from fastapi.staticfiles import StaticFiles
        from hbllm_cloud.admin_api import create_admin_router  # type: ignore[import-not-found]
        from hbllm_cloud.api_middleware import (  # type: ignore[import-not-found]
            ApiSecurityMiddleware,
        )
        from hbllm_cloud.dashboard import (  # type: ignore[import-not-found]
            __file__ as _dash_init_file,
        )
        from hbllm_cloud.dashboard.auth import (  # type: ignore[import-not-found]
            DashboardAuthMiddleware,
        )
        from hbllm_cloud.dashboard.routes import (  # type: ignore[import-not-found]
            create_dashboard_router,
        )
        from hbllm_cloud.tenant_manager import TenantManager  # type: ignore[import-not-found]

        from hbllm.hcir.kernel.governance.policies.policy_engine import PolicyEngine
        from hbllm.serving.security import ApiKeyManager, SecurityRateLimiter

        tm = TenantManager(db_path="data/tenants.db")
        pe = PolicyEngine()
        pe.load_from_yaml("config/policies.yaml")
        akm = ApiKeyManager()
        akm.load_from_env()

        state["tenant_manager"] = tm
        state["policy_engine"] = pe
        state["api_key_manager"] = akm

        app.include_router(create_admin_router(tm, pe, akm), prefix="/v1/admin")
        app.include_router(create_dashboard_router(tm, pe, akm), prefix="/admin")

        static_dir = Path(_dash_init_file).parent / "static"
        if static_dir.exists():
            app.mount("/admin/static", StaticFiles(directory=str(static_dir)), name="admin-static")

        app.add_middleware(DashboardAuthMiddleware)

        rate_limiter = SecurityRateLimiter(requests_per_minute=60.0, burst_size=10.0)
        state["rate_limiter"] = rate_limiter
        app.add_middleware(
            ApiSecurityMiddleware,
            api_key_manager=akm,
            rate_limiter=rate_limiter,
            usage_tracker=state.get("usage_tracker"),
            billing=state.get("billing"),
        )
        logger.info("Cloud features enabled (admin API, dashboard, auth, rate limiting)")
    except ImportError:
        logger.info("Running in open-source mode (no cloud features)")


def _register_knowledge_billing(app: FastAPI, state: dict[str, Any]) -> None:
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

        state["embeddings"] = embeddings_svc
        state["vector_store"] = vector_store
        state["processor"] = processor
        state["usage_tracker"] = usage_tracker
        state["billing"] = billing

        app.include_router(
            create_knowledge_router(vector_store, embeddings_svc, processor, usage_tracker)
        )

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

        logger.info("Knowledge base, usage tracking, and billing enabled")
    except ImportError as exc:
        logger.info("Knowledge/billing modules not available: %s", exc)


def _register_portal(app: FastAPI, state: dict[str, Any]) -> None:
    try:
        from fastapi.staticfiles import StaticFiles
        from hbllm_cloud.portal import (  # type: ignore[import-not-found]
            __file__ as _portal_init_file,
        )
        from hbllm_cloud.portal.routes import create_portal_router  # type: ignore[import-not-found]

        portal_router = create_portal_router(
            tenant_manager=state.get("tenant_manager"),
            api_key_manager=state.get("api_key_manager"),
            vector_store=state.get("vector_store"),
            usage_tracker=state.get("usage_tracker"),
            billing=state.get("billing"),
            embeddings_service=state.get("embeddings"),
            processor=state.get("processor"),
        )
        app.include_router(portal_router, prefix="/portal")

        portal_static = Path(_portal_init_file).parent / "static"
        if portal_static.exists():
            app.mount(
                "/portal/static", StaticFiles(directory=str(portal_static)), name="portal-static"
            )

        logger.info("Tenant portal enabled at /portal/")
    except ImportError as exc:
        logger.info("Tenant portal not available: %s", exc)


def _register_platform_features(app: FastAPI, state: dict[str, Any]) -> None:
    try:
        from fastapi.responses import FileResponse
        from hbllm_cloud.agents import AgentRegistry  # type: ignore[import-not-found]
        from hbllm_cloud.extraction import DataExtractor  # type: ignore[import-not-found]
        from hbllm_cloud.multilang import MultiLanguageService  # type: ignore[import-not-found]
        from hbllm_cloud.widget import (  # type: ignore[import-not-found]
            __file__ as _widget_init_file,
        )
        from hbllm_cloud.workflows import WorkflowEngine  # type: ignore[import-not-found]

        provider = state.get("provider")
        workflow_engine = WorkflowEngine(provider=provider)
        extractor = DataExtractor(provider=provider)
        agent_registry = AgentRegistry()
        multilang = MultiLanguageService(provider=provider)

        state["workflow_engine"] = workflow_engine
        state["extractor"] = extractor
        state["agent_registry"] = agent_registry
        state["multilang"] = multilang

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
                "vector_store": state.get("vector_store"),
                "embeddings": state.get("embeddings"),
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

        widget_path = Path(_widget_init_file).parent / "hbllm-widget.js"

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

        logger.info("Platform features enabled (workflows, extraction, agents, multilang, widget)")
    except ImportError as exc:
        logger.info("Platform features not available: %s", exc)


def _register_agi_features(app: FastAPI, state: dict[str, Any]) -> None:
    try:
        from hbllm_cloud.multi_perspective import (  # type: ignore[import-not-found]
            MultiPerspectiveAnalyzer,
        )
        from hbllm_cloud.xai import ExplainabilityEngine  # type: ignore[import-not-found]

        provider = state.get("provider")
        mpa = MultiPerspectiveAnalyzer(provider=provider)
        xai = ExplainabilityEngine(db_path="data/xai.db")

        state["multi_perspective"] = mpa
        state["xai"] = xai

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

        logger.info("AGI features enabled (multi-perspective analysis, explainable AI)")
    except ImportError as exc:
        logger.info("AGI features not available: %s", exc)


def register_optional_routers(app: FastAPI, state: dict[str, Any]) -> None:
    """Register optional `hbllm_cloud` SaaS, knowledge/billing, portal, platform, and XAI routers."""
    _register_cloud_saas(app, state)
    _register_knowledge_billing(app, state)
    _register_portal(app, state)
    _register_platform_features(app, state)
    _register_agi_features(app, state)

"""
RBAC Middleware — Route-Level Permission Enforcement.

Extracts user identity from JWT claims and checks permissions against
the RBACGuard before allowing requests to proceed.

Protected paths are mapped to required permissions. Unprotected paths
(health checks, docs) pass through without checks.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from hbllm.security.rbac import Permission, RBACGuard

logger = logging.getLogger(__name__)

# ── Route → Permission Mapping ────────────────────────────────────────

# Maps (method, path_prefix) to required Permission.
# Order matters: first match wins. More specific paths MUST come before prefixes.
ROUTE_PERMISSIONS: list[tuple[str, str, Permission]] = [
    # Admin & RBAC endpoints
    ("GET", "/v1/admin/audit", Permission.ADMIN_VIEW_AUDIT),
    ("POST", "/v1/admin/users", Permission.ADMIN_MANAGE_USERS),
    ("PUT", "/v1/admin/users", Permission.ADMIN_MANAGE_USERS),
    ("DELETE", "/v1/admin/users", Permission.ADMIN_MANAGE_USERS),
    ("POST", "/v1/admin/config", Permission.ADMIN_MANAGE_CONFIG),
    ("PUT", "/v1/admin/config", Permission.ADMIN_MANAGE_CONFIG),
    ("GET", "/studio/rbac/audit", Permission.ADMIN_VIEW_AUDIT),
    ("GET", "/studio/rbac/users", Permission.ADMIN_MANAGE_USERS),
    ("POST", "/studio/rbac/assign", Permission.ADMIN_MANAGE_USERS),
    ("POST", "/studio/rbac/revoke", Permission.ADMIN_MANAGE_USERS),
    ("GET", "/studio/rbac/status", Permission.ADMIN_VIEW_AUDIT),
    ("POST", "/studio/rbac/check", Permission.ADMIN_VIEW_AUDIT),
    ("POST", "/api/plugins/install", Permission.ADMIN_MANAGE_CONFIG),
    ("DELETE", "/api/plugins/uninstall", Permission.ADMIN_MANAGE_CONFIG),
    ("POST", "/api/plugins", Permission.ADMIN_MANAGE_CONFIG),
    ("GET", "/api/plugins", Permission.ADMIN_VIEW_AUDIT),
    ("GET", "/v1/xai/audit", Permission.ADMIN_VIEW_AUDIT),
    ("GET", "/v1/xai/compliance", Permission.ADMIN_VIEW_AUDIT),
    ("GET", "/v1/xai", Permission.CHAT_READ),
    ("GET", "/v1/usage", Permission.ADMIN_VIEW_AUDIT),
    ("GET", "/v1/billing", Permission.ADMIN_MANAGE_TENANT),
    # Data operations
    ("POST", "/v1/data/export", Permission.DATA_EXPORT),
    ("DELETE", "/v1/data", Permission.DATA_DELETE),
    ("GET", "/api/memory/export", Permission.DATA_EXPORT),
    # Tool, agent, workflow, kernel & device actuation
    ("POST", "/v1/tools/shell", Permission.TOOL_SHELL),
    ("POST", "/v1/tools", Permission.TOOL_EXECUTE),
    ("POST", "/v1/workflows/run", Permission.TOOL_EXECUTE),
    ("GET", "/v1/workflows", Permission.CHAT_READ),
    ("POST", "/v1/agents", Permission.TOOL_EXECUTE),
    ("GET", "/v1/agents", Permission.CHAT_READ),
    ("POST", "/v1/large-io/ingest", Permission.MEMORY_WRITE),
    ("POST", "/v1/large-io/query", Permission.MEMORY_READ),
    ("POST", "/v1/large-io/compile", Permission.TOOL_EXECUTE),
    ("POST", "/v1/large-io/discover-math", Permission.TOOL_EXECUTE),
    ("POST", "/v1/math/eval", Permission.TOOL_EXECUTE),
    ("GET", "/v1/kernel/agents", Permission.CHAT_READ),
    ("POST", "/v1/kernel/agents", Permission.ADMIN_MANAGE_CONFIG),
    ("DELETE", "/v1/kernel/agents", Permission.ADMIN_MANAGE_CONFIG),
    ("POST", "/v1/benchmarks/run", Permission.TOOL_EXECUTE),
    ("GET", "/v1/cognitive/telemetry", Permission.CHAT_READ),
    ("POST", "/v1/devices", Permission.TOOL_EXECUTE),
    ("DELETE", "/v1/devices", Permission.ADMIN_MANAGE_CONFIG),
    ("GET", "/v1/devices", Permission.CHAT_READ),
    ("GET", "/v1/synapse/ws", Permission.CHAT_SEND),
    ("POST", "/v1/synapse", Permission.TOOL_EXECUTE),
    ("POST", "/v1/federation/mailbox", Permission.ADMIN_MANAGE_CONFIG),
    # Collections, evidence & interventions
    ("POST", "/collections", Permission.MEMORY_WRITE),
    ("GET", "/collections", Permission.MEMORY_READ),
    ("POST", "/conflicts", Permission.MEMORY_WRITE),
    ("GET", "/executions", Permission.CHAT_READ),
    ("GET", "/evidence", Permission.MEMORY_READ),
    ("GET", "/interventions/stream", Permission.CHAT_READ),
    ("GET", "/interventions", Permission.CHAT_READ),
    ("POST", "/interventions", Permission.ADMIN_MANAGE_CONFIG),
    ("DELETE", "/interventions", Permission.ADMIN_MANAGE_CONFIG),
    # Memory & knowledge graph
    ("POST", "/v1/memory", Permission.MEMORY_WRITE),
    ("PUT", "/v1/memory", Permission.MEMORY_WRITE),
    ("DELETE", "/v1/memory", Permission.MEMORY_WRITE),
    ("GET", "/v1/memory", Permission.MEMORY_READ),
    ("GET", "/memory", Permission.MEMORY_READ),
    ("POST", "/sync/episodic", Permission.MEMORY_WRITE),
    ("POST", "/sync/semantic", Permission.MEMORY_WRITE),
    ("POST", "/feedback", Permission.MEMORY_WRITE),
    ("GET", "/knowledge", Permission.MEMORY_READ),
    ("GET", "/rules", Permission.MEMORY_READ),
    ("POST", "/api/memory/search", Permission.MEMORY_READ),
    ("POST", "/api/memory/browse", Permission.MEMORY_READ),
    ("POST", "/api/memory/forget", Permission.MEMORY_WRITE),
    ("GET", "/api/memory", Permission.MEMORY_READ),
    ("GET", "/api/knowledge-graph", Permission.MEMORY_READ),
    ("POST", "/api/knowledge-graph", Permission.MEMORY_READ),
    # Personalization & Persona
    ("GET", "/personalization/profile", Permission.MEMORY_READ),
    ("PATCH", "/personalization/profile", Permission.MEMORY_WRITE),
    ("DELETE", "/personalization/profile", Permission.MEMORY_WRITE),
    ("GET", "/api/persona", Permission.MEMORY_READ),
    ("PUT", "/api/persona", Permission.MEMORY_WRITE),
    ("POST", "/api/persona", Permission.MEMORY_WRITE),
    ("DELETE", "/api/persona", Permission.MEMORY_WRITE),
    # Chat, audio, analysis & notifications
    ("POST", "/v1/chat", Permission.CHAT_SEND),
    ("GET", "/v1/chat", Permission.CHAT_READ),
    ("GET", "/v1/conversations", Permission.CHAT_READ),
    ("POST", "/v1/audio", Permission.CHAT_SEND),
    ("GET", "/v1/audio", Permission.CHAT_READ),
    ("POST", "/v1/extract", Permission.CHAT_SEND),
    ("GET", "/v1/extract", Permission.CHAT_READ),
    ("POST", "/v1/classify", Permission.CHAT_SEND),
    ("POST", "/v1/detect-language", Permission.CHAT_SEND),
    ("POST", "/v1/translate", Permission.CHAT_SEND),
    ("GET", "/v1/languages", Permission.CHAT_READ),
    ("POST", "/v1/analyze", Permission.CHAT_SEND),
    ("GET", "/v1/analyze", Permission.CHAT_READ),
    ("POST", "/v1/notifications", Permission.CHAT_SEND),
    ("GET", "/v1/notifications", Permission.CHAT_READ),
    ("GET", "/v1/autonomy/status", Permission.CHAT_READ),
    # Studio / SNN / Emotion / Diagnostics
    ("POST", "/studio/learning/reset_weights", Permission.ADMIN_MANAGE_CONFIG),
    ("POST", "/studio", Permission.TOOL_EXECUTE),
    ("PUT", "/studio", Permission.MEMORY_WRITE),
    ("DELETE", "/studio", Permission.MEMORY_WRITE),
    ("GET", "/studio", Permission.CHAT_READ),
    ("POST", "/api/snn", Permission.TOOL_EXECUTE),
    ("GET", "/api/snn", Permission.CHAT_READ),
    ("GET", "/api/emotion", Permission.CHAT_READ),
    ("GET", "/routing/stats", Permission.CHAT_READ),
    ("GET", "/widget/hbllm-widget.js", Permission.CHAT_READ),
]

# Exact public paths that skip RBAC checks
UNPROTECTED_PATHS = frozenset(
    {
        "/health",
        "/health/live",
        "/health/ready",
        "/metrics",
        "/metrics/prometheus",
        "/docs",
        "/openapi.json",
        "/redoc",
        "/",
    }
)


class RBACMiddleware(BaseHTTPMiddleware):
    """ASGI middleware for route-level permission enforcement.

    Expects JWT claims to be present in ``request.state`` with:
      - ``tenant_id``: The tenant ID
      - ``user_id``: The user ID
      - ``role``: (Optional) pre-resolved role from JWT

    Enforces fail-closed default-deny on unmapped routes unless ``default_deny=False``.
    """

    def __init__(self, app: object, rbac_guard: RBACGuard, *, default_deny: bool = True) -> None:
        super().__init__(app)  # type: ignore[arg-type]
        self.guard = rbac_guard
        self.default_deny = default_deny

    @staticmethod
    def _normalize_path(path: str) -> str:
        if path != "/" and path.endswith("/"):
            return path.rstrip("/") or "/"
        return path

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        normalized_path = self._normalize_path(request.url.path)
        method = request.method.upper()

        # Skip exact unprotected health/docs paths (never broad prefix match)
        if normalized_path in UNPROTECTED_PATHS:
            return await call_next(request)

        # Find required permission for this route
        required_permission = self._match_permission(method, normalized_path)
        if required_permission is None and not self.default_deny:
            return await call_next(request)

        # Extract identity from request state (set by auth middleware)
        tenant_id = getattr(request.state, "tenant_id", None)
        user_id = getattr(request.state, "user_id", None)

        if not tenant_id or not user_id:
            return JSONResponse(
                status_code=401,
                content={
                    "error": "unauthorized",
                    "message": "Authentication required for this endpoint",
                },
            )

        if required_permission is None:
            logger.warning(
                "RBAC default-deny: unmapped route %s %s for user=%s tenant=%s",
                method,
                normalized_path,
                user_id,
                tenant_id,
            )
            return JSONResponse(
                status_code=403,
                content={
                    "error": "forbidden",
                    "message": "No RBAC policy covers this route",
                },
            )

        # Check permission
        if not self.guard.check(tenant_id, user_id, required_permission):
            role = self.guard.get_role(tenant_id, user_id)
            logger.warning(
                "RBAC denied: user=%s role=%s tenant=%s needs=%s path=%s",
                user_id,
                role.value,
                tenant_id,
                required_permission.value,
                normalized_path,
            )
            return JSONResponse(
                status_code=403,
                content={
                    "error": "forbidden",
                    "message": f"Insufficient permissions. Required: {required_permission.value}",
                    "role": role.value,
                    "required_permission": required_permission.value,
                },
            )

        return await call_next(request)

    @staticmethod
    def _match_permission(method: str, path: str) -> Permission | None:
        """Find the required permission for a given method+path on segment boundaries."""
        norm_method = method.upper()
        norm_path = path.rstrip("/") or "/"
        for rule_method, rule_prefix, permission in ROUTE_PERMISSIONS:
            if norm_method != rule_method:
                continue
            if norm_path == rule_prefix or norm_path.startswith(rule_prefix + "/"):
                return permission
        return None

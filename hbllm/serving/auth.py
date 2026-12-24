"""
FastAPI Middleware for JWT-based Tenant Authentication.

Ensures that all requests to the API are authenticated with a valid JWT.
The resolved `tenant_id` is securely injected into `request.state.tenant_id`.
"""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Awaitable, Callable
from typing import Any

import jwt
from fastapi import HTTPException, Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.types import TrustTier

logger = logging.getLogger(__name__)

_ROLE_TRUST_MAP: dict[str, TrustTier] = {
    "system": TrustTier.SYSTEM,
    "admin": TrustTier.ADMIN,
    "owner": TrustTier.ADMIN,
    "member": TrustTier.MEMBER,
    "family": TrustTier.MEMBER,
    "user": TrustTier.MEMBER,
    "guest": TrustTier.GUEST,
    "visitor": TrustTier.GUEST,
    "untrusted": TrustTier.UNTRUSTED,
    "unknown": TrustTier.UNTRUSTED,
    "intruder": TrustTier.UNTRUSTED,
}


def _role_to_trust_tier(role: str, raw_tier: Any = None) -> TrustTier:
    """Resolve a fail-closed ``TrustTier`` from verified JWT role and optional numeric tier."""
    role_tier = _ROLE_TRUST_MAP.get(str(role or "").strip().lower(), TrustTier.UNTRUSTED)
    if raw_tier is not None and not isinstance(raw_tier, bool):
        try:
            numeric = max(0, min(int(TrustTier.SYSTEM), int(raw_tier)))
            return TrustTier(numeric)
        except (TypeError, ValueError):
            return role_tier
    return role_tier


def extract_principal_context(request: Request) -> PrincipalContext:
    """Return the verified ``PrincipalContext`` attached to *request*, failing closed."""
    existing = getattr(getattr(request, "state", None), "principal", None)
    if isinstance(existing, PrincipalContext):
        return existing
    return PrincipalContext(
        principal_id="anonymous",
        role_tag="unknown",
        trust_tier=TrustTier.UNTRUSTED,
        auth_method="none",
        auth_confidence=0.0,
    )


def require_authenticated_tenant(request: Request) -> str:
    """Resolve authenticated tenant_id from request.state or fail closed with 401."""
    tenant_id = getattr(request.state, "tenant_id", None)
    if not tenant_id or not isinstance(tenant_id, str):
        raise HTTPException(status_code=401, detail="Authenticated tenant context required")
    return tenant_id


def resolve_authenticated_principal(request: Request, tenant_id: str) -> str:
    """Resolve verified principal_id from authenticated request state (fail closed with 401)."""
    req_state = getattr(request, "state", None)
    req_tenant = getattr(req_state, "tenant_id", None) if req_state is not None else None
    if not isinstance(req_tenant, str) or not req_tenant.strip() or req_tenant.strip() != tenant_id:
        raise HTTPException(status_code=401, detail="Authenticated tenant mismatch")
    principal = extract_principal_context(request)
    if (
        principal.auth_method != "none"
        and isinstance(principal.principal_id, str)
        and principal.principal_id.strip()
        and principal.principal_id.strip().lower() != "anonymous"
    ):
        return principal.principal_id.strip()
    user_id = getattr(req_state, "user_id", None)
    if isinstance(user_id, str) and user_id.strip() and user_id.strip().lower() != "anonymous":
        return user_id.strip()
    raise HTTPException(status_code=401, detail="Authenticated principal context required")


def extract_authorized_project_ids(request: Request) -> tuple[str, ...] | None:
    """Return optional project-scope tuple from verified JWT claims, or ``None`` if unscoped."""
    raw = getattr(getattr(request, "state", None), "authorized_project_ids", None)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple, set, frozenset)):
        return tuple(str(p).strip() for p in raw if str(p).strip())
    raise HTTPException(status_code=401, detail="Invalid project authorization context")


def enforce_project_access(request: Request, project_id: str) -> tuple[str, ...] | None:
    """Fail closed with HTTP 403 when token specifies ``project_ids`` excluding *project_id*."""
    allowed = extract_authorized_project_ids(request)
    if allowed is not None and project_id not in allowed:
        raise HTTPException(
            status_code=403,
            detail=f"Project '{project_id}' is not authorized for this token",
        )
    return allowed


class JWTAuthMiddleware(BaseHTTPMiddleware):
    def __init__(self, app: Any, secret_key: str | None = None) -> None:
        super().__init__(app)
        self._explicit_secret: str | None = secret_key
        self.secret_key = secret_key or os.environ.get("HBLLM_JWT_SECRET", "")

        if not self.secret_key:
            # In production (HBLLM_ENV=production), refuse to start without
            # an explicit secret to prevent accidental insecure deployments.
            if os.environ.get("HBLLM_ENV", "").lower() == "production":
                raise ValueError(
                    "HBLLM_JWT_SECRET must be set in production. "
                    'Generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))"'
                )
            # In development, generate a random ephemeral secret per boot.
            self.secret_key = secrets.token_urlsafe(32)
            logger.warning(
                "⚠️  HBLLM_JWT_SECRET is not set — using a random ephemeral secret. "
                "JWTs will NOT survive server restarts. Set HBLLM_JWT_SECRET for persistence."
            )

        self.algorithms: list[str] = ["HS256"]

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        # Pass-through for health probes, static files, and CORS preflight; /metrics and
        # /v1/federation/mailbox require valid JWT authentication.
        _bypass_paths = [
            "/health",
            "/health/live",
            "/health/ready",
            "/evidence",
        ]
        # Only expose /docs and /openapi.json in non-production environments
        if os.environ.get("HBLLM_ENV", "").lower() != "production":
            _bypass_paths.extend(["/docs", "/openapi.json"])

        if (
            request.method == "OPTIONS"
            or request.url.path in _bypass_paths
            or request.url.path.startswith(("/admin/static", "/studio/static", "/portal/static"))
        ):
            return await call_next(request)

        # 1. If an upstream cloud middleware (e.g. ApiSecurityMiddleware) has already
        # authenticated the request and injected the tenant context, skip JWT verification.
        if hasattr(request.state, "tenant_id") and request.state.tenant_id:
            tenant_id = request.state.tenant_id
            user_id = getattr(request.state, "user_id", "default")
            device_id = getattr(request.state, "device_id", "default")
            role_tag = str(getattr(request.state, "role", "member") or "member")
            if not isinstance(getattr(request.state, "principal", None), PrincipalContext):
                request.state.principal = PrincipalContext(
                    principal_id=str(user_id),
                    role_tag=role_tag,
                    trust_tier=_role_to_trust_tier(role_tag),
                    auth_method="upstream_middleware",
                    auth_confidence=0.9,
                )
            if not hasattr(request.state, "site_scope"):
                request.state.site_scope = None
            if not hasattr(request.state, "authorized_site_scopes"):
                request.state.authorized_site_scopes = None
            if not hasattr(request.state, "actor_ref"):
                request.state.actor_ref = None
            if not hasattr(request.state, "delegated_actor_refs"):
                request.state.delegated_actor_refs = None
            from hbllm.security.tenant_guard import TenantContext

            async with TenantContext(tenant_id, user_id=user_id, device_id=device_id):
                return await call_next(request)

        auth_header = request.headers.get("Authorization")
        if not auth_header or not auth_header.startswith("Bearer "):
            # Fail closed by default: unauthenticated sovereign fallback requires explicit opt-in
            # via HBLLM_UNSAFE_DEV_AUTH=1 in non-production environments.
            unsafe_dev_auth = os.environ.get("HBLLM_UNSAFE_DEV_AUTH", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            if os.environ.get("HBLLM_ENV", "").lower() != "production" and unsafe_dev_auth:
                from hbllm.security.identity_resolver import resolve_sovereign_identity
                from hbllm.security.tenant_guard import TenantContext

                tenant_id, device_id = resolve_sovereign_identity()
                user_id = "default"
                request.state.tenant_id = tenant_id
                request.state.user_id = user_id
                request.state.device_id = device_id
                request.state.role = "dev_local"
                request.state.principal = PrincipalContext(
                    principal_id=user_id,
                    role_tag="dev_local",
                    trust_tier=TrustTier.MEMBER,
                    auth_method="dev_local",
                    auth_confidence=0.5,
                )

                async with TenantContext(tenant_id, user_id=user_id, device_id=device_id):
                    return await call_next(request)

            return JSONResponse(
                status_code=401, content={"detail": "Missing or invalid Authorization header"}
            )

        token = auth_header.split(" ")[1]
        active_secret = (
            getattr(self, "_explicit_secret", None)
            or os.environ.get("HBLLM_JWT_SECRET", "")
            or self.secret_key
        )
        try:
            payload = jwt.decode(
                token,
                active_secret,
                algorithms=self.algorithms,
                options={"require": ["tenant_id"]},
            )

            # Enforce expiration: reject tokens that lack an 'exp' claim in production
            if os.environ.get("HBLLM_ENV", "").lower() == "production" and "exp" not in payload:
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Token missing required 'exp' claim for production"},
                )
            if not payload.get("tenant_id"):
                return JSONResponse(
                    status_code=401, content={"detail": "Token payload missing 'tenant_id'"}
                )
            tenant_id = payload["tenant_id"]

            # Securely inject the verified identity triplet and PrincipalContext into request.state
            request.state.tenant_id = tenant_id
            request.state.user_id = str(
                payload.get("principal_id")
                or payload.get("user_id")
                or payload.get("sub")
                or "default"
            )
            request.state.device_id = payload.get("device_id", "default")
            role_tag = str(payload.get("role", "member") or "member")
            request.state.role = role_tag

            has_proj_claim = "authorized_project_ids" in payload or "project_ids" in payload
            raw_proj_claim = (
                payload["authorized_project_ids"]
                if "authorized_project_ids" in payload
                else payload.get("project_ids")
            )
            if has_proj_claim and raw_proj_claim is not None:
                if not isinstance(raw_proj_claim, list) or not all(
                    isinstance(item, str) and item.strip() for item in raw_proj_claim
                ):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Invalid 'project_ids' claim in token"},
                    )
                request.state.authorized_project_ids = tuple(
                    item.strip() for item in raw_proj_claim
                )
            else:
                request.state.authorized_project_ids = None

            raw_site_scope = payload.get("site_scope")
            if raw_site_scope is not None:
                if not isinstance(raw_site_scope, str) or not raw_site_scope.strip():
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Invalid 'site_scope' claim in token"},
                    )
                request.state.site_scope = raw_site_scope.strip()
            else:
                request.state.site_scope = None

            has_site_claim = "authorized_site_scopes" in payload or "site_scopes" in payload
            raw_sites_claim = (
                payload["authorized_site_scopes"]
                if "authorized_site_scopes" in payload
                else payload.get("site_scopes")
            )
            if has_site_claim and raw_sites_claim is not None:
                if not isinstance(raw_sites_claim, list) or not all(
                    isinstance(item, str) and item.strip() for item in raw_sites_claim
                ):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Invalid 'site_scopes' claim in token"},
                    )
                request.state.authorized_site_scopes = tuple(
                    item.strip() for item in raw_sites_claim
                )
            else:
                request.state.authorized_site_scopes = None

            raw_actor = payload.get("actor_ref")
            if raw_actor is not None:
                if not isinstance(raw_actor, str) or not raw_actor.strip():
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Invalid 'actor_ref' claim in token"},
                    )
                request.state.actor_ref = raw_actor.strip()
            else:
                request.state.actor_ref = None

            has_deleg_claim = "delegated_actor_refs" in payload or "act_as" in payload
            raw_deleg = (
                payload["delegated_actor_refs"]
                if "delegated_actor_refs" in payload
                else payload.get("act_as")
            )
            if has_deleg_claim and raw_deleg is not None:
                if not isinstance(raw_deleg, list) or not all(
                    isinstance(item, str) and item.strip() for item in raw_deleg
                ):
                    return JSONResponse(
                        status_code=401,
                        content={"detail": "Invalid 'delegated_actor_refs' claim in token"},
                    )
                request.state.delegated_actor_refs = tuple(item.strip() for item in raw_deleg)
            else:
                request.state.delegated_actor_refs = None

            raw_exp = payload.get("exp")
            expires_at: float | None = None
            if raw_exp is not None:
                try:
                    expires_at = float(raw_exp)
                except (TypeError, ValueError):
                    expires_at = None
            request.state.principal = PrincipalContext(
                principal_id=str(request.state.user_id),
                role_tag=role_tag,
                trust_tier=_role_to_trust_tier(role_tag, payload.get("trust_tier")),
                auth_method="jwt",
                auth_confidence=1.0,
                expires_at=expires_at,
            )

        except jwt.ExpiredSignatureError:
            return JSONResponse(status_code=401, content={"detail": "Token has expired"})
        except jwt.InvalidTokenError:
            return JSONResponse(status_code=401, content={"detail": "Invalid token signature"})

        from hbllm.security.tenant_guard import TenantContext

        async with TenantContext(
            request.state.tenant_id,
            user_id=request.state.user_id,
            device_id=request.state.device_id,
        ):
            response = await call_next(request)
            return response

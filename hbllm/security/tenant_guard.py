"""
Tenant Guard — Defense-in-depth for multi-tenant data isolation.

Provides configurable enforcement levels:
  - OFF:    No enforcement (development only)
  - WARN:   Log violations but allow operations to proceed
  - STRICT: Raise TenantIsolationError on any violation

Features:
  - @require_tenant decorator: validates tenant_id is non-empty
  - @require_identity decorator: validates full (tenant_id, user_id, device_id) triplet
  - TenantContext: async-safe context manager for cross-tenant detection
  - IsolationLevel: configurable data separation strategy

Usage::

    from hbllm.security.tenant_guard import require_tenant, TenantContext

    @require_tenant
    def store(self, tenant_id: str, data: dict): ...

    async with TenantContext("acme", user_id="alice"):
        await store(tenant_id="acme", data={...})   # OK
        await store(tenant_id="other", data={...})   # Blocked/warned
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import logging
import os
from collections.abc import Callable
from enum import Enum
from typing import Any, NoReturn, ParamSpec, TypeVar, overload

logger = logging.getLogger(__name__)


# ─── Enums ──────────────────────────────────────────────────────────────────


class TenantGuardMode(str, Enum):
    """Enforcement level for tenant isolation checks."""

    OFF = "off"  # No enforcement (dev only)
    WARN = "warn"  # Log violations, don't block
    DEVELOPMENT = "warn"  # Alias for dev
    STRICT = "strict"  # Raise on violation


class IsolationLevel(str, Enum):
    """Data separation strategy for multi-tenant storage."""

    SHARED = "shared"  # Logical separation (WHERE tenant_id = ?)
    NAMESPACE = "namespace"  # Per-tenant database files
    DEDICATED = "dedicated"  # Fully isolated storage backends


# ─── Exceptions ─────────────────────────────────────────────────────────────


class TenantIsolationError(Exception):
    """Raised when a tenant isolation violation is detected."""

    def __init__(
        self,
        message: str,
        tenant_id: str = "",
        user_id: str = "",
        device_id: str = "",
        operation: str = "",
    ):
        self.tenant_id = tenant_id
        self.user_id = user_id
        self.device_id = device_id
        self.operation = operation
        super().__init__(message)


# ─── Async-safe Context (contextvars) ───────────────────────────────────────

_ctx_tenant_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tenant_id", default=None
)
_ctx_user_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("user_id", default=None)
_ctx_device_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "device_id", default=None
)
_ctx_guard_mode: contextvars.ContextVar[TenantGuardMode] = contextvars.ContextVar("guard_mode")
_ctx_system: contextvars.ContextVar[bool] = contextvars.ContextVar("system", default=False)
_ctx_system_capabilities: contextvars.ContextVar[frozenset[str] | None] = contextvars.ContextVar(
    "system_capabilities", default=None
)


def _get_guard_mode() -> TenantGuardMode:
    """Get the current guard mode from context or environment."""
    try:
        return _ctx_guard_mode.get()
    except LookupError:
        pass

    # Default to 'strict' in production, 'warn' in development
    hbllm_env = os.environ.get("HBLLM_ENV", "development").lower()
    default_mode = "strict" if hbllm_env == "production" else "warn"
    env_mode = os.environ.get("HBLLM_TENANT_GUARD_MODE", default_mode).lower()
    try:
        return TenantGuardMode(env_mode)
    except ValueError:
        return TenantGuardMode.WARN


class TenantContext:
    """
    Async-safe tenant context manager using contextvars.

    Sets the current identity scope for a block of operations.
    All guarded operations within this block validate against the set identity.
    """

    tenant_id: str
    user_id: str | None
    device_id: str | None
    mode: TenantGuardMode | None
    _tokens: list[contextvars.Token[Any]]
    _entered: bool

    def __init__(
        self,
        tenant_id: str,
        user_id: str | None = None,
        device_id: str | None = None,
        *,
        mode: TenantGuardMode | None = None,
    ):
        super().__setattr__("tenant_id", tenant_id)
        super().__setattr__("user_id", user_id)
        super().__setattr__("device_id", device_id)
        super().__setattr__("mode", mode)
        super().__setattr__("_tokens", [])
        super().__setattr__("_entered", False)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_entered", False):
            raise AttributeError("TenantContext is immutable after entering")
        super().__setattr__(name, value)

    def __enter__(self) -> TenantContext:
        super().__setattr__("_entered", True)
        self._tokens.append(_ctx_tenant_id.set(self.tenant_id))
        if self.user_id is not None:
            self._tokens.append(_ctx_user_id.set(self.user_id))
        if self.device_id is not None:
            self._tokens.append(_ctx_device_id.set(self.device_id))
        if self.mode is not None:
            self._tokens.append(_ctx_guard_mode.set(self.mode))
        return self

    def __exit__(self, *exc: Any) -> None:
        for token in reversed(self._tokens):
            token.var.reset(token)
        self._tokens.clear()
        super().__setattr__("_entered", False)

    async def __aenter__(self) -> TenantContext:
        return self.__enter__()

    async def __aexit__(self, *exc: Any) -> None:
        self.__exit__()


class SystemContext:
    """
    Async-safe system context manager using contextvars.
    Bypasses normal tenant check when executing maintenance tasks.
    """

    capabilities: frozenset[str]
    _tokens: list[Any]
    _entered: bool

    def __init__(self, capabilities: set[str] | list[str] | None = None):
        caps = frozenset(capabilities) if capabilities is not None else frozenset(["*"])
        super().__setattr__("capabilities", caps)
        super().__setattr__("_tokens", [])
        super().__setattr__("_entered", False)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_entered", False):
            raise AttributeError("SystemContext is immutable after entering")
        super().__setattr__(name, value)

    def __enter__(self) -> SystemContext:
        super().__setattr__("_entered", True)
        self._tokens.append(_ctx_system.set(True))
        self._tokens.append(_ctx_system_capabilities.set(self.capabilities))
        # Clear active tenant context when in SystemContext
        self._tokens.append(_ctx_tenant_id.set(None))
        return self

    def __exit__(self, *exc: Any) -> None:
        for token in reversed(self._tokens):
            token.var.reset(token)
        self._tokens.clear()
        super().__setattr__("_entered", False)

    async def __aenter__(self) -> SystemContext:
        return self.__enter__()

    async def __aexit__(self, *exc: Any) -> None:
        self.__exit__()


def require_capability(capability: str) -> None:
    """Enforce that the current execution is within a SystemContext with the given capability."""
    if not _ctx_system.get(False):
        # We also raise TenantIsolationError with a detailed message to prevent silent leaks
        _log_and_raise_violation(
            message=f"Operation requires capability '{capability}' but no SystemContext is active.",
            tenant_id="None",
            operation=f"require_capability({capability})",
            reason="missing_system_context",
        )
    caps = _ctx_system_capabilities.get(None)
    if caps is not None and "*" not in caps and capability not in caps:
        _log_and_raise_violation(
            message=f"Operation requires capability '{capability}' but active SystemContext only has: {list(caps)}",
            tenant_id="None",
            operation=f"require_capability({capability})",
            reason="missing_capability",
        )


def get_current_tenant() -> str | None:
    """Get the current tenant_id from context, or None if not set."""
    return _ctx_tenant_id.get(None)


def get_current_identity() -> tuple[str | None, str | None, str | None]:
    """Get the current (tenant_id, user_id, device_id) from context."""
    return (
        _ctx_tenant_id.get(None),
        _ctx_user_id.get(None),
        _ctx_device_id.get(None),
    )


# ─── Decorators ─────────────────────────────────────────────────────────────


_P = ParamSpec("_P")
_R = TypeVar("_R")


@overload
def require_tenant(func: Callable[_P, _R]) -> Callable[_P, _R]: ...


@overload
def require_tenant(
    func: None = None, *, param: str = "tenant_id"
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...


def require_tenant(
    func: Callable[_P, _R] | None = None, *, param: str = "tenant_id"
) -> Callable[_P, _R] | Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """
    Decorator that enforces tenant_id is present and valid.

    Validates:
      1. tenant_id argument is not empty, None, or whitespace
      2. If inside a TenantContext, tenant_id matches the context

    Behavior depends on TenantGuardMode:
      - OFF:    skip all checks
      - WARN:   log violations, allow through
      - STRICT: raise TenantIsolationError

    Usage::

        @require_tenant
        def search(self, tenant_id: str, query: str): ...

        @require_tenant(param="tid")
        def find(self, tid: str, query: str): ...
    """

    def decorator(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                _validate_tenant(fn, args, kwargs, param)
                return await fn(*args, **kwargs)  # type: ignore[misc]

            return async_wrapper  # type: ignore[return-value]
        else:

            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                _validate_tenant(fn, args, kwargs, param)
                return fn(*args, **kwargs)

            return sync_wrapper  # type: ignore[return-value]

    if func is not None:
        return decorator(func)
    return decorator


@overload
def require_identity(func: Callable[_P, _R]) -> Callable[_P, _R]: ...


@overload
def require_identity(
    func: None = None,
    *,
    tenant_param: str = "tenant_id",
    user_param: str = "user_id",
    device_param: str = "device_id",
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...


def require_identity(
    func: Callable[_P, _R] | None = None,
    *,
    tenant_param: str = "tenant_id",
    user_param: str = "user_id",
    device_param: str = "device_id",
) -> Callable[_P, _R] | Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """
    Decorator that enforces the full identity triplet.

    Validates all three identity components are present and match context.
    """

    def decorator(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                _validate_tenant(fn, args, kwargs, tenant_param)
                _validate_identity_field(fn, args, kwargs, user_param, _ctx_user_id)
                _validate_identity_field(fn, args, kwargs, device_param, _ctx_device_id)
                return await fn(*args, **kwargs)  # type: ignore[misc]

            return async_wrapper  # type: ignore[return-value]
        else:

            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                _validate_tenant(fn, args, kwargs, tenant_param)
                _validate_identity_field(fn, args, kwargs, user_param, _ctx_user_id)
                _validate_identity_field(fn, args, kwargs, device_param, _ctx_device_id)
                return fn(*args, **kwargs)

            return sync_wrapper  # type: ignore[return-value]

    if func is not None:
        return decorator(func)
    return decorator


# ─── Internal Validation ────────────────────────────────────────────────────


def _log_and_raise_violation(
    message: str,
    tenant_id: str,
    operation: str,
    reason: str,
) -> NoReturn:
    """Log structured security audit event and raise TenantIsolationError."""
    import json
    import time

    # Extract caller using inspect
    caller = "unknown"
    try:
        stack = inspect.stack()
        # Find the first frame outside tenant_guard.py
        for frame in stack[1:]:
            if "tenant_guard.py" not in frame.filename:
                caller = f"{frame.function} at {frame.filename}:{frame.lineno}"
                break
    except Exception:
        pass

    event = {
        "timestamp": time.time(),
        "event_type": "tenant_isolation_violation",
        "tenant_id": tenant_id,
        "system_capabilities": list(_ctx_system_capabilities.get(frozenset()) or []),
        "operation": operation,
        "resource": "unknown",
        "caller": caller,
        "decision": "deny",
        "reason": reason,
    }

    logger.error("AUDIT_LOG: %s", json.dumps(event))
    raise TenantIsolationError(message, tenant_id=tenant_id, operation=operation)


def _validate_tenant(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    param: str,
) -> None:
    """Core validation logic for tenant_id."""
    mode = _get_guard_mode()
    if mode == TenantGuardMode.OFF:
        return

    # 1. System Context bypass
    if _ctx_system.get(False):
        return

    tid = _extract_param(fn, args, kwargs, param)

    # Validate not empty
    if not tid or not str(tid).strip():
        msg = f"{fn.__qualname__}() requires a non-empty '{param}' argument"
        if mode == TenantGuardMode.STRICT:
            _log_and_raise_violation(
                message=msg,
                tenant_id=str(tid),
                operation=fn.__qualname__,
                reason="missing_tenant_argument",
            )
        else:
            logger.warning("TENANT_GUARD_WARN: %s", msg)
            return

    # Cross-tenant context check
    ctx_tenant = _ctx_tenant_id.get(None)
    if ctx_tenant is None:
        # Fail-secure check: in STRICT mode, missing tenant context is denied!
        msg = (
            f"Access denied in {fn.__qualname__}(): "
            f"No active TenantContext (attempted access to tenant '{tid}')"
        )
        if mode == TenantGuardMode.STRICT:
            _log_and_raise_violation(
                message=msg,
                tenant_id=str(tid),
                operation=fn.__qualname__,
                reason="missing_context",
            )
        else:
            logger.warning("TENANT_GUARD_WARN: %s", msg)
        return

    assert ctx_tenant is not None
    if str(tid) != ctx_tenant:
        try:
            from hbllm.security.tenant_registry import get_tenant_registry

            registry = get_tenant_registry()

            # Perform deep recursive ancestor-descendant relation path check (supports DAGs)
            if _is_hierarchically_related(registry, ctx_tenant, str(tid)):
                return
        except Exception as e:
            logger.debug("Recursive hierarchy check failed for %s -> %s: %s", ctx_tenant, tid, e)

        msg = (
            f"Cross-tenant access denied in {fn.__qualname__}(): "
            f"context={ctx_tenant}, requested={tid}"
        )
        if mode == TenantGuardMode.STRICT:
            _log_and_raise_violation(
                message=msg,
                tenant_id=str(tid),
                operation=fn.__qualname__,
                reason="tenant_mismatch",
            )
        else:
            logger.warning("TENANT_GUARD_WARN: %s", msg)


def _get_all_ancestors(registry: Any, tenant_id: str) -> set[str]:
    """Perform a bounded iterative cycle-checked DFS walk up the DAG hierarchy, failing closed."""
    ancestors: set[str] = set()
    state: dict[str, int] = {}  # 1 = visiting (on active stack), 2 = done
    max_nodes = 1024

    get_parents_fn = getattr(
        registry,
        "get_parents",
        lambda t: [registry.get_parent_id(t)] if registry.get_parent_id(t) else [],
    )

    stack: list[tuple[str, int]] = [(tenant_id, 0)]
    while stack:
        node, phase = stack.pop()
        if phase == 1:
            state[node] = 2
            continue
        cur_state = state.get(node, 0)
        if cur_state == 2:
            continue
        if len(state) >= max_nodes:
            logger.error(
                "Tenant ancestor traversal exceeded max_nodes=%d; failing closed", max_nodes
            )
            return set()
        state[node] = 1
        stack.append((node, 1))
        try:
            parents = get_parents_fn(node)
        except Exception as exc:
            logger.error("Tenant ancestor lookup failed for '%s'; failing closed: %s", node, exc)
            return set()
        for p in parents:
            if not p:
                continue
            p_state = state.get(p, 0)
            if p_state == 1:
                logger.error("Cycle detected in tenant hierarchy involving '%s'; failing closed", p)
                return set()
            ancestors.add(p)
            if p_state == 0:
                stack.append((p, 0))

    ancestors.discard(tenant_id)
    return ancestors


def _is_hierarchically_related(registry: Any, ctx_tenant: str, req_tenant: str) -> bool:
    """Verify if two tenants are related along any multi-parent DAG lineage path.

    1. Enforces strict sibling-level isolation.
    2. Allows deep upward/downward path clearances (Platform -> Org -> Device -> Project -> Task).
    3. Natively acts as a flat multi-tenant model if no parent hierarchies exist.
    """
    if ctx_tenant == req_tenant:
        return True

    # 1. Downward path (Is req_tenant a parent/ancestor of ctx_tenant?)
    if req_tenant in _get_all_ancestors(registry, ctx_tenant):
        return True

    # 2. Upward path (Is ctx_tenant a parent/ancestor of req_tenant?)
    if ctx_tenant in _get_all_ancestors(registry, req_tenant):
        return True

    return False


def _validate_identity_field(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    param: str,
    ctx_var: contextvars.ContextVar[str | None],
) -> None:
    """Validate a single identity field against its context var."""
    mode = _get_guard_mode()
    if mode == TenantGuardMode.OFF:
        return

    value = _extract_param(fn, args, kwargs, param)
    ctx_value = ctx_var.get(None)

    if ctx_value is not None and value and str(value) != ctx_value:
        msg = (
            f"Cross-identity access denied in {fn.__qualname__}(): "
            f"context {param}={ctx_value}, requested={value}"
        )
        if mode == TenantGuardMode.STRICT:
            raise TenantIsolationError(msg, operation=fn.__qualname__)
        else:
            logger.warning("TENANT_GUARD_WARN: %s", msg)


def _extract_param(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    param: str,
) -> str | None:
    """Extract a named parameter from function arguments."""
    if param in kwargs:
        val = kwargs[param]
        return str(val) if val is not None else None

    sig = inspect.signature(fn)
    params = list(sig.parameters.keys())

    if param in params:
        idx = params.index(param)
        if idx < len(args):
            val = args[idx]
            return str(val) if val is not None else None

    # Special handling: if we are looking for tenant/user/device identifier,
    # and one of the arguments is a Message-like object, extract from it.
    for arg in list(args) + list(kwargs.values()):
        if hasattr(arg, "tenant_id") and hasattr(arg, "topic"):
            # This is a Message-like object
            if "tenant" in param:
                val = getattr(arg, "tenant_id", None)
                return str(val) if val is not None else None
            elif "user" in param:
                val = getattr(arg, "user_id", None)
                return str(val) if val is not None else None
            elif "device" in param:
                val = getattr(arg, "device_id", None)
                return str(val) if val is not None else None

    return None

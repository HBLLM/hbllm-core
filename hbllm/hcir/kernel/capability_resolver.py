"""
Capability Resolver — declarative action dispatch.

Planners never pick plugins or specific tools.  They declare
a need for a *Capability* (e.g., ``execute_python``,
``image_segmentation``).  The ``CapabilityResolver`` maps these
requests to concrete registered implementations at runtime.

    Capability → Implementation → Executor

Multiple implementations can serve the same capability.
Selection is based on priority, availability, and resource cost.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from hbllm.hcir.kernel.capability_sandboxing import CapabilitySandboxManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CapabilityExecutionContext:
    """Non-user-forgeable execution context propagated through capability dispatch (CU-R07)."""

    tenant_id: str
    principal_id: str
    mode: str = "live"
    read_only: bool = False
    cancel_event: Any | None = None
    deadline_mono: float | None = None
    grant_token: str | None = None
    idempotency_key: str | None = None

    def is_cancelled(self) -> bool:
        return self.cancel_event is not None and bool(self.cancel_event.is_set())

    def is_expired(self) -> bool:
        return self.deadline_mono is not None and time.monotonic() >= float(self.deadline_mono)


# ═══════════════════════════════════════════════════════════════════════════
# Capability Executor Interface
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class ICapabilityExecutor(Protocol):
    """Interface for concrete capability implementations.

    Implementations can be local Python, Docker containers,
    remote APIs, MCP servers, or other HBLLM nodes.
    """

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """Execute the capability with given parameters."""
        ...

    @property
    def is_available(self) -> bool:
        """Whether this executor is currently available."""
        ...


# ═══════════════════════════════════════════════════════════════════════════
# Capability Metadata & Performance Profiles
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ResourceRequirements:
    """Hardware/software requirements for a capability provider."""

    gpu: bool = False
    gpu_memory_gb: float = 0.0
    cpu_cores: int = 0
    memory_gb: float = 0.0
    network: bool = False
    battery_ok: bool = True


@dataclass
class PerformanceProfile:
    """Performance characteristics of a capability provider."""

    cost_per_call: float = 0.0
    avg_latency_ms: int = 0
    max_latency_ms: int = 0
    accuracy: float = 0.0
    reliability: float = 1.0
    throughput_rps: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Capability Implementation Registration
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class CapabilityDescriptor:
    """Declarative metadata descriptor for external/plugin capabilities."""

    name: str
    provider_id: str
    purpose: str = ""
    prerequisites: list[str] = field(default_factory=list)
    estimated_cost: float = 0.0
    latency_ms: float = 1000.0
    confidence: float = 0.5
    required_permissions: list[str] = field(default_factory=list)
    side_effects: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    supported_modalities: list[str] = field(default_factory=lambda: ["text"])
    version: str = "v1"
    enabled: bool = True
    provider: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CapabilityImplementation:
    """A concrete implementation that satisfies a capability.

    Multiple implementations can serve the same capability.
    The resolver selects based on priority, availability, and resource constraints.
    """

    capability_name: str
    implementation_id: str
    executor: ICapabilityExecutor
    priority: int = 0  # Higher = preferred
    estimated_cost: int = 0  # Tokens
    estimated_latency_ms: int = 0  # Expected latency
    description: str = ""
    version: str = "1.0.0"
    tags: list[str] = field(default_factory=list)
    required_permissions: set[str] = field(default_factory=set)
    requirements: ResourceRequirements = field(default_factory=ResourceRequirements)
    performance: PerformanceProfile = field(default_factory=PerformanceProfile)


# ═══════════════════════════════════════════════════════════════════════════
# Capability Resolver
# ═══════════════════════════════════════════════════════════════════════════


class CapabilityResolver:
    """Resolves declarative action capabilities to concrete executors.

    Usage::

        resolver = CapabilityResolver()
        resolver.register(CapabilityImplementation(
            capability_name="execute_python",
            implementation_id="local_sandbox",
            executor=LocalPythonExecutor(),
            priority=10,
        ))

        executor = await resolver.resolve("execute_python")
        result = await executor.execute({"code": "print('hello')"})
    """

    def __init__(
        self,
        sandbox_manager: CapabilitySandboxManager | None = None,
        health_registry: Any | None = None,
        strict_sandbox: bool = False,
    ) -> None:
        # capability_name → list of implementations (sorted by priority desc)
        self._registry: dict[str, list[CapabilityImplementation]] = {}
        self._total_cost: int = 0
        self.sandbox_manager = sandbox_manager
        self.health_registry = health_registry
        self._strict_sandbox = strict_sandbox

    def register(self, impl: CapabilityImplementation) -> None:
        """Register a capability implementation.

        If a sandbox policy is already bound to this provider, the
        implementation's manifest permissions must all be granted by it —
        otherwise the registration is denied (WP6.1 least-privilege).
        """
        if self.sandbox_manager is not None and impl.required_permissions:
            policy = self.sandbox_manager.get_policy(impl.capability_name, impl.implementation_id)
            if policy is not None:
                denied = [p for p in impl.required_permissions if not policy.grants(p)]
                if denied:
                    raise PermissionError(
                        f"capability '{impl.capability_name}:{impl.implementation_id}' "
                        f"requires permissions {sorted(denied)} that its sandbox "
                        "policy does not grant"
                    )
        impls = self._registry.setdefault(impl.capability_name, [])
        impls.append(impl)
        # Sort by priority descending (highest first)
        impls.sort(key=lambda x: x.priority, reverse=True)
        logger.info(
            "Registered capability '%s' implementation '%s' (priority=%d)",
            impl.capability_name,
            impl.implementation_id,
            impl.priority,
        )

    def unregister(self, capability_name: str, implementation_id: str) -> bool:
        """Unregister a specific implementation."""
        impls = self._registry.get(capability_name, [])
        for i, impl in enumerate(impls):
            if impl.implementation_id == implementation_id:
                impls.pop(i)
                return True
        return False

    def resolve_implementation(self, capability_name: str) -> CapabilityImplementation | None:
        """Resolve a capability to its best available implementation object."""
        if self.health_registry is not None:
            health = self.health_registry.get_health(capability_name)
            if health is not None and getattr(health, "status", "") == "UNAVAILABLE":
                logger.warning(
                    "Capability '%s' marked UNAVAILABLE by health registry", capability_name
                )
                return None

        impls = self._registry.get(capability_name, [])
        for impl in impls:
            if impl.executor.is_available:
                return impl
        return None

    def find_best(
        self,
        capability_name: str,
        strategy: str = "priority",
        max_cost: float | None = None,
        max_latency_ms: int | None = None,
        min_accuracy: float | None = None,
        require_gpu: bool | None = None,
    ) -> CapabilityImplementation | None:
        """Find the best provider matching constraints.

        Strategies:
            "priority"  — highest priority (default)
            "cheapest"  — lowest cost_per_call / estimated_cost
            "fastest"   — lowest avg_latency_ms / estimated_latency_ms
            "accurate"  — highest accuracy
        """
        if self.health_registry is not None:
            health = self.health_registry.get_health(capability_name)
            if health is not None and getattr(health, "status", "") == "UNAVAILABLE":
                return None

        specs = self._registry.get(capability_name, [])
        candidates: list[CapabilityImplementation] = []
        for spec in specs:
            if not spec.executor.is_available:
                continue
            cost = spec.performance.cost_per_call or float(spec.estimated_cost)
            if max_cost is not None and cost > max_cost:
                continue
            lat = spec.performance.avg_latency_ms or spec.estimated_latency_ms
            if max_latency_ms is not None and lat > max_latency_ms:
                continue
            if min_accuracy is not None and spec.performance.accuracy < min_accuracy:
                continue
            if require_gpu is not None and spec.requirements.gpu != require_gpu:
                continue
            candidates.append(spec)

        if not candidates:
            return None

        if strategy == "cheapest":
            return min(
                candidates, key=lambda s: s.performance.cost_per_call or float(s.estimated_cost)
            )
        elif strategy == "fastest":
            return min(
                candidates, key=lambda s: s.performance.avg_latency_ms or s.estimated_latency_ms
            )
        elif strategy == "accurate":
            return max(candidates, key=lambda s: s.performance.accuracy)
        else:
            return candidates[0]

    async def resolve(self, capability_name: str) -> ICapabilityExecutor | None:
        """Resolve a capability to its best available executor.

        Selects the highest-priority implementation that reports
        itself as available.
        """
        impl = self.resolve_implementation(capability_name)
        if impl is not None:
            logger.debug(
                "Resolved capability '%s' → '%s'",
                capability_name,
                impl.implementation_id,
            )
            return impl.executor

        logger.warning("No available executor for capability '%s'", capability_name)
        return None

    async def resolve_cheapest(
        self,
        capability_name: str,
        max_cost: int | None = None,
        max_latency_ms: int | None = None,
    ) -> CapabilityImplementation | None:
        """Resolve to the cheapest available implementation within constraints.

        Market-based selection: sort by estimated_cost (ascending),
        filter by max_cost and max_latency_ms if provided.
        """
        impls = self._registry.get(capability_name, [])
        candidates = [
            impl
            for impl in impls
            if impl.executor.is_available
            and (max_cost is None or impl.estimated_cost <= max_cost)
            and (max_latency_ms is None or impl.estimated_latency_ms <= max_latency_ms)
        ]
        if not candidates:
            return None
        # Sort by cost ascending (cheapest first)
        candidates.sort(key=lambda x: x.estimated_cost)
        return candidates[0]

    async def resolve_and_execute(
        self,
        capability_name: str,
        params: dict[str, Any],
        budget: int | None = None,
        required_permissions: set[str] | list[str] | None = None,
        timeout_override: float | None = None,
        execution_context: CapabilityExecutionContext | None = None,
    ) -> dict[str, Any]:
        """Resolve and execute a capability in a single call with sandbox enforcement.

        Combines resolution + sandbox policy checks + execution timeout +
        pre-dispatch cancel/deadline guard (CU-R07). Tracks budget consumption
        if a budget is provided.

        Returns:
            The executor result dict, or {"status": ..., "error": ...} on failure.
        """
        # Strip any caller-injected _kernel_* keys defensively (CU-R07).
        clean_params = {
            k: v
            for k, v in (params or {}).items()
            if not (isinstance(k, str) and k.startswith("_kernel_"))
        }
        ctx = execution_context
        if ctx is not None:
            if ctx.is_cancelled():
                return {"status": "cancelled", "error": "cancelled_before_resolution"}
            if ctx.is_expired():
                return {"status": "budget_exceeded", "error": "deadline_exceeded_before_resolution"}

        if budget is not None:
            impl = await self.resolve_cheapest(capability_name, max_cost=budget)
            if impl is None:
                return {
                    "status": "error",
                    "error": f"No implementation for '{capability_name}' within budget {budget}",
                }
        else:
            impl = self.resolve_implementation(capability_name)
            if impl is None:
                return {
                    "status": "error",
                    "error": f"No available executor for '{capability_name}'",
                }

        # Re-check cancel/deadline immediately before dispatch (CU-R07).
        if ctx is not None:
            if ctx.is_cancelled():
                return {"status": "cancelled", "error": "cancelled_before_dispatch"}
            if ctx.is_expired():
                return {"status": "budget_exceeded", "error": "deadline_exceeded_before_dispatch"}
            if ctx.deadline_mono is not None:
                rem = max(0.001, float(ctx.deadline_mono) - time.monotonic())
                timeout_override = (
                    min(timeout_override, rem) if timeout_override is not None else rem
                )

        params = clean_params

        # ── Sandbox Policy Enforcement ──
        timeout = timeout_override
        policy: Any | None = None
        if self.sandbox_manager is None:
            if self._strict_sandbox:
                logger.warning(
                    "Sandbox policy violation: strict mode blocked '%s:%s' without SandboxManager",
                    capability_name,
                    impl.implementation_id,
                )
                return {
                    "status": "denied",
                    "error": (
                        f"Sandbox policy violation: strict mode requires CapabilitySandboxManager "
                        f"for '{capability_name}'"
                    ),
                }
        else:
            policy = self.sandbox_manager.get_policy(capability_name, impl.implementation_id)
            effective_perms: set[str] = {str(p).lower() for p in impl.required_permissions}
            if required_permissions:
                effective_perms.update(str(p).lower() for p in required_permissions)
            param_keys = {str(k).lower() for k in params} if isinstance(params, dict) else set()
            if {"cmd", "command", "argv"} & param_keys:
                effective_perms.add("subprocess")
            if {"url", "uri"} & param_keys:
                effective_perms.add("network")
            if {"path", "file", "file_path", "filename", "directory", "dir"} & param_keys:
                effective_perms.add("filesystem")
            if {"host", "hostname", "port"} & param_keys or (
                "endpoint" in param_keys and not capability_name.startswith("agents.")
            ):
                effective_perms.add("network")
            if {"sql", "dsn", "database_url"} & param_keys:
                effective_perms.add("db_write")
            if "code" in param_keys and (
                capability_name.startswith("code.") or "python" in capability_name
            ):
                effective_perms.add("subprocess")

            if policy is None:
                logger.warning(
                    "Sandbox policy violation: unverified capability '%s:%s' has no registered security policy",
                    capability_name,
                    impl.implementation_id,
                )
                return {
                    "status": "denied",
                    "error": (
                        f"Sandbox policy violation: unverified capability '{capability_name}' "
                        "has no registered security policy"
                    ),
                }

            for perm in effective_perms:
                if not self.sandbox_manager.check_permission(
                    capability_name, impl.implementation_id, perm
                ):
                    logger.warning(
                        "Sandbox violation: permission '%s' denied for '%s:%s'",
                        perm,
                        capability_name,
                        impl.implementation_id,
                    )
                    return {
                        "status": "denied",
                        "error": f"Sandbox policy violation: permission '{perm}' denied for '{capability_name}:{impl.implementation_id}'",
                    }

            # Extract resource limit timeout if not explicitly overridden
            if (
                timeout is None
                and policy is not None
                and policy.resource_limits.timeout_seconds > 0
            ):
                timeout = policy.resource_limits.timeout_seconds

        try:
            # Tier 2 physical process isolation enforcement (evaluated before SandboxedExecutor
            # so SUBPROCESS + code requests never fall through without strict isolation).
            isolation_val = (
                getattr(
                    getattr(policy, "isolation_mode", None),
                    "value",
                    getattr(policy, "isolation_mode", None),
                )
                if policy is not None
                else None
            )
            is_raw_python_cap = bool(
                getattr(impl.executor, "executes_raw_python", False)
                or capability_name in ("code.runner", "execution.python_sandbox", "code.execute")
            )
            if (
                policy is not None
                and isolation_val == "subprocess"
                and is_raw_python_cap
                and isinstance(params, dict)
                and isinstance(params.get("code"), str)
            ):
                from hbllm.hcir.kernel.capability_sandboxing import TrustLevel
                from hbllm.hcir.kernel.subprocess_sandbox import run_sandboxed_python

                val_fn = getattr(impl.executor, "validate_params", None)
                if callable(val_fn):
                    val_fn(params)

                limits = policy.resource_limits
                perms = policy.permissions
                sandbox_timeout = timeout or limits.timeout_seconds or 5.0
                strict_limits = bool(getattr(limits, "strict_resource_limits", False))
                strict_net_iso = strict_limits or (policy.trust_level != TrustLevel.SYSTEM)
                res = await run_sandboxed_python(
                    params["code"],
                    timeout=sandbox_timeout,
                    max_memory_mb=limits.max_memory_mb,
                    max_cpu_seconds=max(1, int(limits.max_cpu_seconds)),
                    allow_filesystem=bool(getattr(perms, "allow_filesystem", False)),
                    allow_subprocess=bool(getattr(perms, "allow_subprocess", False)),
                    disable_network=not getattr(perms, "allow_network", False),
                    strict_isolation=strict_net_iso,
                    strict_rlimits=strict_limits,
                )
                result = {
                    "status": res.status,
                    "output": res.output,
                    "error": res.error,
                    "sandboxed": True,
                }
            elif policy is not None:
                from hbllm.hcir.kernel.capability_sandboxing import (
                    SandboxedExecutor,
                    TrustLevel,
                )

                if policy.trust_level != TrustLevel.SYSTEM:
                    if ctx is not None:
                        if ctx.is_cancelled():
                            return {"status": "cancelled", "error": "cancelled_before_sandbox"}
                        if ctx.is_expired():
                            return {
                                "status": "budget_exceeded",
                                "error": "deadline_exceeded_before_sandbox",
                            }
                    sandbox_exec = SandboxedExecutor(
                        inner_executor=impl.executor,
                        permissions=policy.permissions,
                        resource_limits=policy.resource_limits,
                    )
                    if timeout is not None and timeout > 0:
                        result = await asyncio.wait_for(
                            sandbox_exec.execute(params), timeout=timeout
                        )
                    else:
                        result = await sandbox_exec.execute(params)
                    if budget is not None:
                        self._total_cost += impl.estimated_cost
                    return result
                if timeout is not None and timeout > 0:
                    result = await asyncio.wait_for(
                        self._call_executor(impl.executor, params, ctx), timeout=timeout
                    )
                else:
                    result = await self._call_executor(impl.executor, params, ctx)
            elif timeout is not None and timeout > 0:
                result = await asyncio.wait_for(
                    self._call_executor(impl.executor, params, ctx), timeout=timeout
                )
            else:
                result = await self._call_executor(impl.executor, params, ctx)

            if budget is not None:
                self._total_cost += impl.estimated_cost
            return result
        except (TimeoutError, asyncio.TimeoutError):
            logger.warning(
                "Execution of '%s:%s' timed out after %.1fs",
                capability_name,
                impl.implementation_id,
                timeout or 0.0,
            )
            return {
                "status": "timeout",
                "error": f"Capability execution timed out after {timeout}s",
            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {"status": "error", "error": f"Execution failed: {exc}"}

    @staticmethod
    async def _call_executor(
        executor: ICapabilityExecutor,
        params: dict[str, Any],
        execution_context: CapabilityExecutionContext | None,
    ) -> dict[str, Any]:
        """Invoke executor, forwarding ``execution_context`` if its signature accepts it."""
        if execution_context is not None:
            try:
                sig = inspect.signature(executor.execute)
                if "execution_context" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    return await executor.execute(params, execution_context=execution_context)  # type: ignore[call-arg]
            except (TypeError, ValueError):
                pass
        return await executor.execute(params)

    def list_capabilities(self) -> list[str]:
        """Return all registered capability names."""
        return list(self._registry.keys())

    def list_implementations(self, capability_name: str) -> list[CapabilityImplementation]:
        """Return all implementations for a capability."""
        return list(self._registry.get(capability_name, []))

    def has_capability(self, capability_name: str) -> bool:
        """Check if any implementation is registered for a capability."""
        return bool(self._registry.get(capability_name))

    @property
    def total_cost(self) -> int:
        """Total estimated cost consumed across all executions."""
        return self._total_cost

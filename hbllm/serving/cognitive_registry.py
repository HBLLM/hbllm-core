"""Per-tenant CognitiveSystem registry for HTTP/serving endpoints.

Provides thread-safe, tenant-isolated Pure-HCIR runtimes constructed via the
single canonical composition root (`build_cognitive_system`).

Each tenant owns a dedicated single-worker ``ThreadPoolExecutor``: the
system is *built* on it (so its SQLite connection belongs to that thread)
and every dialogue turn runs on it.  Turns for the same tenant serialize;
different tenants run in parallel.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_UNSET = object()
_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _sanitize_tenant_slug(tenant_id: str) -> str:
    """Return a path-safe, collision-resistant directory/world slug for *tenant_id*."""
    cleaned = _SAFE_SLUG_RE.sub("_", tenant_id.strip()).strip("_") or "tenant"
    digest = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:32]}_{digest}"


@dataclass
class _TenantRuntime:
    """A tenant's system plus the single thread that owns its resources."""

    ready: Future[Any]
    executor: ThreadPoolExecutor

    def run(self, operation: Callable[[Any], Any]) -> Any:
        return operation(self.ready.result())

    def close(self) -> None:
        if self.ready.exception() is None:
            self.ready.result().close()


def _resolve_principal_key(
    principal: Any | None = None,
    principal_id: str | None = None,
) -> str:
    """Extract canonical principal identifier for session/capability scoping."""
    if isinstance(principal_id, str) and principal_id.strip():
        return principal_id.strip()
    if principal is not None:
        pid = getattr(principal, "principal_id", None)
        if isinstance(pid, str) and pid.strip():
            return pid.strip()
        if isinstance(principal, str) and principal.strip():
            return principal.strip()
    return "anonymous"


_FORBIDDEN_AUTHORITY_KEYS = frozenset(
    {
        "tenant_id",
        "principal_id",
        "principal",
        "read_only",
        "mode",
        "capability",
        "system_grant",
        "grant",
        "admin_export",
        "admin_wildcard",
    }
)


def _deep_sanitize_params(obj: Any) -> Any:
    """Recursively strip spoofed authority and kernel-sideband keys from params (CU-R07)."""
    if isinstance(obj, dict):
        return {
            k: _deep_sanitize_params(v)
            for k, v in obj.items()
            if k not in _FORBIDDEN_AUTHORITY_KEYS
            and not (isinstance(k, str) and k.startswith("_kernel_"))
        }
    if isinstance(obj, list):
        return [_deep_sanitize_params(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_deep_sanitize_params(v) for v in obj)
    return obj


def _is_capability_allowed_read_only(capability: str) -> bool:
    """Fail-closed allowlist check for pure/read-only capability execution (CU-R07)."""
    if capability in ("math.discover", "memory.store", "memory.forget", "knowledge.ingest"):
        return False
    from hbllm.hcir.replay_debugger import _TRUSTED_PURE_MATH_CAPABILITIES

    if capability in _TRUSTED_PURE_MATH_CAPABILITIES:
        return True
    return capability in {
        "memory.recall",
        "knowledge.explain",
        "knowledge.explain_how",
        "knowledge.explain_why",
        "world.query_state",
        "planning.generate_candidates",
        "planning.validate",
        "planning.expand",
        "agents.list",
        "agents.status",
    }


class CognitiveSystemRegistry:
    """Thread-safe LRU registry of per-tenant `CognitiveSystem` runtimes."""

    def __init__(
        self,
        base_memory_dir: Path | str | None | object = _UNSET,
        *,
        max_tenants: int = 64,
        enable_grounding: bool = True,
        max_sessions: int = 1024,
        postgres_dsn: str | None | object = _UNSET,
    ) -> None:
        self._lock = threading.RLock()
        self._systems: OrderedDict[str, _TenantRuntime] = OrderedDict()
        self._retiring: dict[str, Future[None]] = {}
        self._closing = False
        self._max_sessions = max(1, max_sessions)
        self._session_turns: OrderedDict[tuple[str, str, str], list[dict[str, Any]]] = OrderedDict()
        self._max_tenants = max(1, max_tenants)
        self._enable_grounding = enable_grounding
        self.hcir_fallback_count: int = 0
        self._large_io_services: dict[str, Any] = {}

        if base_memory_dir is _UNSET:
            env_dir = os.environ.get("HBLLM_TENANT_MEMORY_DIR", "").strip()
            if env_dir == ":memory:":
                self._base_dir: Path | None = None
            elif env_dir:
                self._base_dir = Path(env_dir).resolve()
            else:
                self._base_dir = Path.home() / ".hbllm" / "tenants"
        elif base_memory_dir is None or str(base_memory_dir) == ":memory:":
            self._base_dir = None
        else:
            self._base_dir = Path(str(base_memory_dir)).resolve()

        if postgres_dsn is _UNSET:
            env_dsn = os.environ.get("HBLLM_DATABASE_URL", "").strip()
            self._postgres_dsn: str | None = (
                env_dsn if env_dsn.startswith(("postgres://", "postgresql://")) else None
            )
        elif isinstance(postgres_dsn, str) and postgres_dsn.strip():
            self._postgres_dsn = postgres_dsn.strip()
        else:
            self._postgres_dsn = None

    def _build(self, tenant_id: str, previous: Future[None] | None) -> Any:
        from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

        if previous is not None:
            previous.result()
        slug = _sanitize_tenant_slug(tenant_id)
        return build_cognitive_system(
            CognitiveSystemConfig(
                world_id=f"tenant_{slug}",
                memory_dir=self._base_dir / slug if self._base_dir is not None else None,
                tenant_id=tenant_id,
                enable_logging=False,
                enable_grounding=self._enable_grounding,
                enable_brain_llm=False,
                postgres_dsn=self._postgres_dsn,
            )
        )

    def _retire(self, tenant_id: str, runtime: _TenantRuntime) -> None:
        """Called under the registry lock, after the last accepted submission."""
        self._large_io_services.pop(tenant_id, None)
        try:
            from hbllm.serving.studio.helpers import detach_studio_hubs_for_tenant

            detach_studio_hubs_for_tenant(tenant_id)
        except Exception as exc:
            logger.debug("Studio hub detach skipped for tenant=%s: %s", tenant_id, exc)
        closed = runtime.executor.submit(runtime.close)
        self._retiring[tenant_id] = closed

        def finished(future: Future[None]) -> None:
            with self._lock:
                if self._retiring.get(tenant_id) is future:
                    del self._retiring[tenant_id]
            if future.exception() is not None:
                logger.error("Tenant runtime close failed: %s", future.exception())

        closed.add_done_callback(finished)

    def _submit(self, tenant_id: str, operation: Callable[[Any], Any]) -> Future[Any]:
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("tenant_id must be a non-empty string")
        with self._lock:
            if self._closing:
                raise RuntimeError("Tenant registry is draining")
            rt = self._systems.get(tenant_id)
            if rt is None or (rt.ready.done() and rt.ready.exception() is not None):
                if rt is not None:
                    old_key, old = tenant_id, self._systems.pop(tenant_id)
                elif len(self._systems) >= self._max_tenants:
                    old_key, old = self._systems.popitem(last=False)
                else:
                    old_key, old = tenant_id, None
                if old is None:
                    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hcir-tenant")
                else:
                    # FIFO on the same worker drains accepted work and closes its
                    # SQLite connection before starting the next tenant.
                    executor = old.executor
                    self._retire(old_key, old)
                ready = executor.submit(self._build, tenant_id, self._retiring.get(tenant_id))
                rt = _TenantRuntime(ready, executor)
                self._systems[tenant_id] = rt
            self._systems.move_to_end(tenant_id)
            return rt.executor.submit(rt.run, operation)

    async def run_on_tenant(self, tenant_id: str, operation: Callable[[Any], Any]) -> Any:
        """Queue work on the tenant owner without blocking the serving event loop."""
        return await asyncio.wrap_future(self._submit(tenant_id, operation))

    def get_or_create(self, tenant_id: str) -> Any:
        return self._submit(tenant_id, lambda system: system).result()

    def record_session_turn(
        self,
        tenant_id: str,
        session_id: str,
        role: str,
        content: str,
        *,
        principal_id: str | None = None,
        principal: Any | None = None,
    ) -> None:
        """Record a dialogue turn scoped to ``(tenant_id, principal_id, session_id)`` (bounded)."""
        if not tenant_id or not session_id or not content:
            return
        pkey = _resolve_principal_key(principal=principal, principal_id=principal_id)
        key = (tenant_id, pkey, session_id)
        with self._lock:
            turns = self._session_turns.setdefault(key, [])
            self._session_turns.move_to_end(key)
            if len(self._session_turns) > self._max_sessions:
                self._session_turns.popitem(last=False)
            turns.append({"role": role, "content": content})
            if len(turns) > 100:
                del turns[:-100]

    def get_session_turns(
        self,
        tenant_id: str,
        session_id: str,
        limit: int = 20,
        *,
        principal_id: str | None = None,
        principal: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent conversation turns for ``(tenant_id, principal_id, session_id)``."""
        pkey = _resolve_principal_key(principal=principal, principal_id=principal_id)
        with self._lock:
            turns = list(self._session_turns.get((tenant_id, pkey, session_id), ()))
        if limit <= 0:
            return []
        return turns[-limit:]

    def list_tenant_rules(self, tenant_id: str) -> list[dict[str, Any]]:
        """Return learned symbolic rules and innate rule priors for *tenant_id*."""
        from hbllm.hcir.graph import HCIRNodeType

        def _read_rules(system: Any) -> list[dict[str, Any]]:
            seen: set[str] = set()
            rules: list[dict[str, Any]] = []
            for ws in (system.tiered_workspace.brain, system.tiered_workspace.persistent):
                for node in ws.graph.nodes_by_type(HCIRNodeType.LEARNED_RULE):
                    if node.id in seen:
                        continue
                    node_tenant = str(getattr(getattr(node, "scope", None), "tenant_id", "") or "")
                    sec_lvl = str(
                        getattr(getattr(node, "scope", None), "security_level", "") or ""
                    ).lower()
                    if node_tenant != tenant_id and sec_lvl not in ("system", "public"):
                        continue
                    seen.add(node.id)
                    rules.append(
                        {
                            "id": node.id,
                            "condition": str(getattr(node, "condition", "")),
                            "prediction": str(getattr(node, "prediction", "")),
                            "domain": str(getattr(node, "domain", "general")),
                            "confidence": float(getattr(node, "confidence", 0.5) or 0.5),
                        }
                    )
            return rules

        # Graph reads run on the tenant's owner thread too.
        return self._submit(tenant_id, _read_rules).result()

    async def process_dialogue(
        self,
        tenant_id: str,
        text: str,
        *,
        session_id: str = "default_session",
        speaker_id: str = "human",
        principal: Any | None = None,
        read_only: bool = False,
        deadline_mono: float | None = None,
        max_steps: int | None = None,
        cancel_event: Any | None = None,
        ephemeral_evidence: list[dict[str, Any]] | None = None,
    ) -> Any:
        """Execute a synchronous HCIR dialogue turn on the tenant's owner thread.

        When ``read_only=True`` (proposal-only boundary), fails closed if the
        underlying runtime does not declare ``read_only`` support, never records
        session turns, and verifies payload-aware graph/memory/learning isolation
        across every tier before and after evaluation (including on exceptions).
        """
        import inspect

        pkey = _resolve_principal_key(principal=principal)

        def _snapshot_isolation_state(system: Any) -> dict[str, Any]:
            snap: dict[str, Any] = {}
            tw = getattr(system, "tiered_workspace", None)
            for tier_name in ("working_state", "brain", "persistent"):
                ws = getattr(tw, tier_name, None) if tw is not None else None
                graph = getattr(ws, "graph", None) if ws is not None else None
                if graph is None:
                    continue
                if hasattr(graph, "content_hash"):
                    snap[f"graph:{tier_name}"] = str(graph.content_hash())
                else:
                    snap[f"graph:{tier_name}"] = (
                        int(getattr(graph, "node_count", 0)),
                        int(getattr(graph, "edge_count", 0)),
                    )
            services = getattr(system, "services", None)
            resolver = getattr(services, "capability_resolver", None)
            exec_count = getattr(resolver, "execution_count", None)
            if isinstance(exec_count, int):
                snap["tool_exec_count"] = exec_count
            engine = getattr(system, "engine", None)
            learner = getattr(engine, "library_learner", None) if engine is not None else None
            if learner is not None and hasattr(learner, "telemetry_snapshot"):
                try:
                    t = learner.telemetry_snapshot()
                    snap["learner_traces"] = int(t.get("wake_traces_seen", 0))
                    snap["learner_skills"] = int(t.get("skills_committed", 0))
                except Exception:
                    pass
            with self._lock:
                snap["session_turns"] = len(
                    self._session_turns.get((tenant_id, pkey, session_id), ())
                )
            return snap

        def _invoke(system: Any) -> Any:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("cancelled")

            sig = inspect.signature(system.process_dialogue)
            params = sig.parameters
            if (
                deadline_mono is not None
                and "deadline_mono" not in params
                and time.monotonic() > deadline_mono
            ):
                raise TimeoutError("turn_deadline_exceeded")
            if not read_only:
                kw_live: dict[str, Any] = {
                    "speaker_id": speaker_id,
                    "session_id": session_id,
                    "principal": principal,
                }
                if "deadline_mono" in params and deadline_mono is not None:
                    kw_live["deadline_mono"] = deadline_mono
                if "max_steps" in params and max_steps is not None:
                    kw_live["max_steps"] = max_steps
                if "cancel_event" in params and cancel_event is not None:
                    kw_live["cancel_event"] = cancel_event
                if "ephemeral_evidence" in params and ephemeral_evidence:
                    kw_live["ephemeral_evidence"] = ephemeral_evidence
                return system.process_dialogue(text, **kw_live)

            if "read_only" not in params:
                raise PermissionError("read_only_pathway_unavailable")

            kw: dict[str, Any] = {
                "speaker_id": speaker_id,
                "session_id": session_id,
                "principal": principal,
                "read_only": True,
            }
            if "deadline_mono" in params and deadline_mono is not None:
                kw["deadline_mono"] = deadline_mono
            if "max_steps" in params and max_steps is not None:
                kw["max_steps"] = max_steps
            if "cancel_event" in params and cancel_event is not None:
                kw["cancel_event"] = cancel_event
            if "ephemeral_evidence" in params and ephemeral_evidence:
                kw["ephemeral_evidence"] = ephemeral_evidence

            before = _snapshot_isolation_state(system)
            try:
                res = system.process_dialogue(text, **kw)
            finally:
                after = _snapshot_isolation_state(system)
                changed = sorted(
                    k for k in set(before) | set(after) if before.get(k) != after.get(k)
                )
                if changed:
                    raise RuntimeError(f"read_only_violation:{','.join(changed)}")
            return res

        result = await asyncio.wrap_future(self._submit(tenant_id, _invoke))
        if not read_only and bool(getattr(result, "is_success", False)):
            resp_text = str(getattr(result, "response_text", "") or "")
            if resp_text:
                self.record_session_turn(tenant_id, session_id, "user", text, principal_id=pkey)
                self.record_session_turn(
                    tenant_id, session_id, "assistant", resp_text, principal_id=pkey
                )
        return result

    async def execute_capability(
        self,
        tenant_id: str,
        capability: str,
        params: dict[str, Any] | None = None,
        *,
        principal: Any | None = None,
        read_only: bool = False,
        mode: Any | None = None,
        deadline_mono: float | None = None,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """Execute a governed kernel capability on the tenant's dedicated owner thread."""
        from hbllm.hcir.types import BranchMode

        if cancel_event is not None and cancel_event.is_set():
            return {"status": "cancelled", "error": "cancelled"}
        if deadline_mono is not None and time.monotonic() > deadline_mono:
            return {"status": "budget_exceeded", "error": "deadline_exceeded"}

        non_live = read_only or mode in (BranchMode.SIMULATION, BranchMode.REPLAY)
        if non_live and not _is_capability_allowed_read_only(capability):
            return {
                "status": "denied",
                "error": f"Capability '{capability}' denied in read_only/non-live mode",
            }

        pkey = _resolve_principal_key(principal=principal)
        if not non_live and pkey == "anonymous":
            return {
                "status": "denied",
                "error": "Authenticated non-anonymous principal required for mutating capability",
            }
        from hbllm.hcir.kernel.capability_resolver import CapabilityExecutionContext

        eff_mode = (
            str(mode.value)
            if mode is not None and hasattr(mode, "value")
            else ("read_only" if non_live else "live")
        )
        exec_ctx = CapabilityExecutionContext(
            tenant_id=tenant_id,
            principal_id=pkey,
            mode=eff_mode,
            read_only=non_live,
            cancel_event=cancel_event,
            deadline_mono=deadline_mono,
        )
        sanitized = _deep_sanitize_params(params or {})
        payload: dict[str, Any] = {
            **(sanitized if isinstance(sanitized, dict) else {}),
            "capability": capability,
            "tenant_id": tenant_id,
            "principal_id": pkey,
        }
        if non_live:
            payload["read_only"] = True

        async def _execute_with_cancel(system: Any, timeout_override: float | None) -> Any:
            resolver = system.services.capability_resolver
            sig = inspect.signature(resolver.resolve_and_execute)
            call_kw: dict[str, Any] = {"timeout_override": timeout_override}
            if "execution_context" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                call_kw["execution_context"] = exec_ctx
            dispatched = True
            exec_task = asyncio.create_task(
                resolver.resolve_and_execute(capability, payload, **call_kw)
            )
            if cancel_event is None:
                try:
                    return await exec_task
                except asyncio.CancelledError:
                    if dispatched and not non_live:
                        return {
                            "status": "cancelled_after_dispatch",
                            "reconciliation_required": True,
                            "receipt_unknown": True,
                            "dispatched": True,
                            "error": "cancelled_after_dispatch",
                        }
                    return {"status": "cancelled", "error": "cancelled_in_flight"}

            async def _watch_cancel() -> None:
                while not cancel_event.is_set() and not exec_task.done():
                    await asyncio.sleep(0.01)

            watch_task = asyncio.create_task(_watch_cancel())
            try:
                done, _ = await asyncio.wait(
                    {exec_task, watch_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if exec_task in done:
                    return await exec_task
                exec_task.cancel()
                try:
                    return await exec_task
                except asyncio.CancelledError:
                    if dispatched and not non_live:
                        return {
                            "status": "cancelled_after_dispatch",
                            "reconciliation_required": True,
                            "receipt_unknown": True,
                            "dispatched": True,
                            "error": "cancelled_after_dispatch",
                        }
                    return {"status": "cancelled", "error": "cancelled_in_flight"}
            finally:
                if not watch_task.done():
                    watch_task.cancel()
                if not exec_task.done():
                    exec_task.cancel()

        def _run(system: Any) -> dict[str, Any]:
            if cancel_event is not None and cancel_event.is_set():
                return {"status": "cancelled", "error": "cancelled"}
            if deadline_mono is not None and time.monotonic() > deadline_mono:
                return {"status": "budget_exceeded", "error": "deadline_exceeded"}
            timeout_override = (
                max(0.001, deadline_mono - time.monotonic()) if deadline_mono is not None else None
            )
            res = asyncio.run(_execute_with_cancel(system, timeout_override))
            if cancel_event is not None and cancel_event.is_set():
                if not non_live and isinstance(res, dict) and res.get("status") != "cancelled":
                    return {
                        "status": "cancelled_after_dispatch",
                        "reconciliation_required": True,
                        "dispatched_result": res,
                        "error": "cancelled_after_dispatch",
                    }
                return {"status": "cancelled", "error": "cancelled_in_flight"}
            if deadline_mono is not None and time.monotonic() > deadline_mono:
                if (
                    not non_live
                    and isinstance(res, dict)
                    and res.get("status") != "budget_exceeded"
                ):
                    return {
                        "status": "budget_exceeded_after_dispatch",
                        "reconciliation_required": True,
                        "dispatched_result": res,
                        "error": "deadline_exceeded_after_dispatch",
                    }
                return {"status": "budget_exceeded", "error": "deadline_exceeded_in_flight"}
            return res

        return await asyncio.wrap_future(self._submit(tenant_id, _run))

    async def get_large_io_service(self, tenant_id: str) -> Any:
        """Return (or lazily bind) the `LargeIOService` backed by *tenant_id*'s `CognitiveSystem`."""
        with self._lock:
            existing = self._large_io_services.get(tenant_id)
            if existing is not None and tenant_id in self._systems:
                return existing

        def _bind(system: Any) -> Any:
            from hbllm.serving.large_io_service import LargeIOService

            return LargeIOService.from_cognitive_system(system)

        svc = await self.run_on_tenant(tenant_id, _bind)
        with self._lock:
            self._large_io_services[tenant_id] = svc
        return svc

    def record_fallback(self) -> int:
        """Increment and return the count of Pure-HCIR fast-path exceptions."""
        with self._lock:
            self.hcir_fallback_count += 1
            return self.hcir_fallback_count

    def close_all(self) -> None:
        """Close every tenant system on its own executor and wait for completion."""
        with self._lock:
            if self._closing:
                raise RuntimeError("Tenant registry is already draining")
            self._closing = True
            executors = [rt.executor for rt in self._systems.values()]
            while self._systems:
                self._retire(*self._systems.popitem())
            futures = list(self._retiring.values())
        try:
            for future in futures:
                future.result()
        finally:
            for executor in executors:
                executor.shutdown(wait=True)
            with self._lock:
                self._closing = False

    def clear(self) -> None:
        """Drop all cached per-tenant runtimes (primarily for test isolation)."""
        self.close_all()
        with self._lock:
            self._large_io_services.clear()
            self._session_turns.clear()
            self.hcir_fallback_count = 0


_default_registry_lock = threading.Lock()
_default_registry: CognitiveSystemRegistry | None = None


def get_cognitive_registry() -> CognitiveSystemRegistry:
    """Return the process-wide default `CognitiveSystemRegistry`."""
    global _default_registry
    with _default_registry_lock:
        if _default_registry is None:
            _default_registry = CognitiveSystemRegistry()
        return _default_registry

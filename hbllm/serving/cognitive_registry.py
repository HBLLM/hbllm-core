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
import logging
import os
import re
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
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

    system: Any
    executor: ThreadPoolExecutor

    def close_async(self) -> None:
        """Queue ``system.close()`` behind any pending turns, then retire the executor."""
        try:
            future = self.executor.submit(self._close_and_shutdown)
        except RuntimeError:  # executor already shut down
            return

        def _log_close_failure(fut: Any) -> None:
            exc = fut.exception()
            if exc is not None:
                logger.warning("Tenant system close failed: %s", exc)

        future.add_done_callback(_log_close_failure)

    def _close_and_shutdown(self) -> None:
        try:
            self.system.close()
        finally:
            self.executor.shutdown(wait=False)


class CognitiveSystemRegistry:
    """Thread-safe LRU registry of per-tenant `CognitiveSystem` runtimes."""

    def __init__(
        self,
        base_memory_dir: Path | str | None | object = _UNSET,
        *,
        max_tenants: int = 64,
        enable_grounding: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._systems: OrderedDict[str, _TenantRuntime] = OrderedDict()
        self._creation_guards: dict[str, threading.Lock] = {}
        self._session_turns: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._max_tenants = max(1, max_tenants)
        self._enable_grounding = enable_grounding
        self.hcir_fallback_count: int = 0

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

    def _runtime_for(self, tenant_id: str) -> _TenantRuntime:
        """Return the ``_TenantRuntime`` for *tenant_id*, building it once if needed.

        The system build runs ON the tenant executor so the SQLite connection
        belongs to the owning thread.  ``self._lock`` is never held during the
        build; a per-tenant guard serializes concurrent first requests.
        """
        if not tenant_id or not isinstance(tenant_id, str):
            raise ValueError("tenant_id must be a non-empty string")

        with self._lock:
            rt = self._systems.get(tenant_id)
            if rt is not None:
                self._systems.move_to_end(tenant_id)
                return rt
            guard = self._creation_guards.setdefault(tenant_id, threading.Lock())

        with guard:
            with self._lock:
                rt = self._systems.get(tenant_id)
                if rt is not None:
                    self._systems.move_to_end(tenant_id)
                    return rt

            from hbllm.runtime.bootstrap import (
                CognitiveSystemConfig,
                build_cognitive_system,
            )

            slug = _sanitize_tenant_slug(tenant_id)
            mem_dir = (self._base_dir / slug) if self._base_dir is not None else None
            cfg = CognitiveSystemConfig(
                world_id=f"tenant_{slug}",
                memory_dir=mem_dir,
                tenant_id=tenant_id,
                enable_logging=False,
                enable_grounding=self._enable_grounding,
                enable_brain_llm=False,
            )
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"hcir-tenant-{slug}")
            try:
                system = executor.submit(build_cognitive_system, cfg).result()
            except Exception:
                executor.shutdown(wait=False)
                raise
            rt = _TenantRuntime(system=system, executor=executor)

            evicted: list[_TenantRuntime] = []
            with self._lock:
                self._systems[tenant_id] = rt
                self._systems.move_to_end(tenant_id)
                while len(self._systems) > self._max_tenants:
                    _, evicted_rt = self._systems.popitem(last=False)
                    evicted.append(evicted_rt)
            for ev in evicted:
                ev.close_async()
            return rt

    def get_or_create(self, tenant_id: str) -> Any:
        """Return the isolated `CognitiveSystem` bound to *tenant_id*."""
        return self._runtime_for(tenant_id).system

    def record_session_turn(self, tenant_id: str, session_id: str, role: str, content: str) -> None:
        """Record a dialogue turn scoped to `(tenant_id, session_id)` (bounded to 100 turns)."""
        if not tenant_id or not session_id or not content:
            return
        with self._lock:
            turns = self._session_turns.setdefault((tenant_id, session_id), [])
            turns.append({"role": role, "content": content})
            if len(turns) > 100:
                del turns[:-100]

    def get_session_turns(
        self, tenant_id: str, session_id: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Return recent conversation turns for `(tenant_id, session_id)`."""
        with self._lock:
            turns = list(self._session_turns.get((tenant_id, session_id), ()))
        if limit <= 0:
            return []
        return turns[-limit:]

    def list_tenant_rules(self, tenant_id: str) -> list[dict[str, Any]]:
        """Return learned symbolic rules and innate rule priors for *tenant_id*."""
        from hbllm.hcir.graph import HCIRNodeType

        rt = self._runtime_for(tenant_id)

        def _read_rules() -> list[dict[str, Any]]:
            system = rt.system
            seen: set[str] = set()
            rules: list[dict[str, Any]] = []
            for ws in (system.tiered_workspace.brain, system.tiered_workspace.persistent):
                for node in ws.graph.nodes_by_type(HCIRNodeType.LEARNED_RULE):
                    if node.id in seen:
                        continue
                    node_tenant = getattr(getattr(node, "scope", None), "tenant_id", tenant_id)
                    sec_lvl = str(getattr(getattr(node, "scope", None), "security_level", "") or "")
                    if node_tenant not in (tenant_id, "default") and sec_lvl.lower() != "system":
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
        return rt.executor.submit(_read_rules).result()

    async def process_dialogue(
        self,
        tenant_id: str,
        text: str,
        *,
        session_id: str = "default_session",
        speaker_id: str = "human",
    ) -> Any:
        """Execute a synchronous HCIR dialogue turn on the tenant's owner thread."""
        rt = self._runtime_for(tenant_id)
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            rt.executor,
            partial(rt.system.process_dialogue, text, speaker_id=speaker_id),
        )
        if bool(getattr(result, "is_success", False)):
            resp_text = str(getattr(result, "response_text", "") or "")
            if resp_text:
                self.record_session_turn(tenant_id, session_id, "user", text)
                self.record_session_turn(tenant_id, session_id, "assistant", resp_text)
        return result

    def record_fallback(self) -> int:
        """Increment and return the count of Pure-HCIR fast-path exceptions."""
        with self._lock:
            self.hcir_fallback_count += 1
            return self.hcir_fallback_count

    def close_all(self) -> None:
        """Close every tenant system on its own executor and wait for completion."""
        with self._lock:
            runtimes = list(self._systems.values())
            self._systems.clear()
        futures = []
        for rt in runtimes:
            try:
                futures.append(rt.executor.submit(rt.system.close))
            except RuntimeError:
                continue
        for fut in futures:
            try:
                fut.result()
            except Exception as exc:
                logger.warning("Tenant system close failed during close_all: %s", exc)
        for rt in runtimes:
            rt.executor.shutdown(wait=True)

    def clear(self) -> None:
        """Drop all cached per-tenant runtimes (primarily for test isolation)."""
        self.close_all()
        with self._lock:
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

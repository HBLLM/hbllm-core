"""Governed Multi-Agent Capability Executors — HCIR Kernel bridge to MultiAgentCoordinator.

Exposes ``agents.register``, ``agents.list``, ``agents.status``, ``agents.delegate``,
and ``agents.remove`` through ``CapabilityResolver`` and ``CommandDispatcher`` so
text commands and API calls can inspect, register, and delegate work to peer agents
with tenant scoping and transactional HCIR audit commits.
"""

from __future__ import annotations

import inspect
import logging
import re
import time
import uuid
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from hbllm.hcir.graph import ConceptNode, EvidenceNode
from hbllm.hcir.kernel.cognitive_abi import CapabilityManifest
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.network.multi_agent.coordinator import MultiAgentCoordinator
from hbllm.network.multi_agent.protocol import AgentIdentity, DelegationTask

if TYPE_CHECKING:
    from hbllm.hcir.kernel.capability_resolver import CapabilityResolver

logger = logging.getLogger(__name__)

AGENT_CAPABILITIES: tuple[str, ...] = (
    "agents.register",
    "agents.list",
    "agents.status",
    "agents.delegate",
    "agents.remove",
)

AGENT_MANIFESTS: list[CapabilityManifest] = [
    CapabilityManifest(name=cap, owner="HCIR.Agents") for cap in AGENT_CAPABILITIES
]

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _normalize_capabilities(raw: Any) -> list[str]:
    if raw is None:
        return ["general"]
    if isinstance(raw, str):
        parts = [p.strip().lower() for p in re.split(r"[,\s]+", raw) if p.strip()]
        return parts or ["general"]
    if isinstance(raw, Sequence):
        parts = [str(p).strip().lower() for p in raw if str(p).strip()]
        return parts or ["general"]
    return ["general"]


def _resolve_tenant_id(params: dict[str, Any], workspace: Any | None) -> str:
    ws_tenant = getattr(workspace, "tenant_id", None)
    if ws_tenant:
        return str(ws_tenant)
    explicit = params.get("tenant_id")
    if explicit:
        return str(explicit)
    return "default"


def _peer_visible_to_tenant(peer: AgentIdentity, tenant_id: str) -> bool:
    peer_tenant = str((peer.metadata or {}).get("tenant_id") or "default")
    return peer_tenant == tenant_id


class AgentCapabilityExecutor:
    """Governed kernel executor exposing ``agents.*`` orchestration via ``MultiAgentCoordinator``."""

    def __init__(
        self,
        coordinator: MultiAgentCoordinator | None = None,
        *,
        workspace: Any | None = None,
        capability_resolver: CapabilityResolver | None = None,
        default_capability: str = "agents.list",
        local_handlers: dict[str, Callable[[DelegationTask], Any]] | None = None,
    ) -> None:
        self._coordinator = coordinator or MultiAgentCoordinator()
        self._workspace = workspace
        self._capability_resolver = capability_resolver
        self._default_capability = default_capability
        self._local_handlers: dict[str, Callable[[DelegationTask], Any]] = (
            local_handlers if local_handlers is not None else {}
        )

    @property
    def coordinator(self) -> MultiAgentCoordinator:
        return self._coordinator

    @property
    def is_available(self) -> bool:
        return True

    def register_local_handler(
        self, agent_id: str, handler: Callable[[DelegationTask], Any]
    ) -> None:
        """Attach an in-process callable executed when delegating to *agent_id*."""
        self._local_handlers[agent_id] = handler

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch an ``agents.*`` capability request."""
        cap = str(
            params.get("capability") or params.get("capability_name") or self._default_capability
        )
        tenant_id = _resolve_tenant_id(params, self._workspace)

        if cap == "agents.register":
            return await self._exec_register(params, tenant_id=tenant_id)
        if cap == "agents.list":
            return self._exec_list(tenant_id=tenant_id)
        if cap == "agents.status":
            return self._exec_status(params, tenant_id=tenant_id)
        if cap == "agents.delegate":
            return await self._exec_delegate(params, tenant_id=tenant_id)
        if cap == "agents.remove":
            return self._exec_remove(params, tenant_id=tenant_id)
        return {"ok": False, "error": f"Unknown agent capability: {cap}"}

    def _find_peer_by_ref(self, ref: str, *, tenant_id: str) -> AgentIdentity | None:
        clean = str(ref or "").strip()
        if not clean:
            return None
        clean_low = clean.lower()
        for peer in self._coordinator._peers.values():
            if not _peer_visible_to_tenant(peer, tenant_id):
                continue
            if peer.agent_id.lower() == clean_low or peer.name.lower() == clean_low:
                return peer
        return None

    def _commit_node_tx(self, node: Any, *, tenant_id: str, reason: str) -> None:
        if self._workspace is None or not hasattr(self._workspace, "commit_operations"):
            return
        try:
            self._workspace.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=node.id,
                        node_data=node.model_dump(),
                    )
                ],
                author="agent_capability",
                metadata={"reason": reason},
                tenant_id=tenant_id,
            )
        except Exception as exc:
            logger.debug("AgentCapabilityExecutor HCIR commit skipped (%s): %s", reason, exc)

    async def _exec_register(self, params: dict[str, Any], *, tenant_id: str) -> dict[str, Any]:
        raw_name = str(
            params.get("name") or params.get("agent_name") or params.get("target") or ""
        ).strip()
        if not raw_name:
            raw_name = f"agent_{uuid.uuid4().hex[:6]}"
        slug = _SLUG_RE.sub("_", raw_name).strip("_").lower() or uuid.uuid4().hex[:8]
        agent_id = str(params.get("agent_id") or slug)
        existing_peer = self._coordinator._peers.get(agent_id)
        if existing_peer is not None and not _peer_visible_to_tenant(existing_peer, tenant_id):
            return {
                "ok": False,
                "error": f"Agent ID '{agent_id}' is already registered to another tenant.",
            }
        capabilities = _normalize_capabilities(
            params.get("capabilities") or params.get("required_capabilities")
        )
        endpoint = str(params.get("endpoint") or "local://in-process")
        metadata = dict(params.get("metadata") or {})
        metadata["tenant_id"] = tenant_id

        peer = AgentIdentity(
            agent_id=agent_id,
            name=raw_name,
            capabilities=capabilities,
            endpoint=endpoint,
            load=float(params.get("load", 0.0)),
            max_concurrent=int(params.get("max_concurrent", 5)),
            metadata=metadata,
        )
        self._coordinator.register_peer(peer)

        handler = params.get("handler")
        if callable(handler):
            self._local_handlers[agent_id] = handler

        node = ConceptNode(
            id=f"peer_agent_{agent_id}",
            label=f"agent:{raw_name}",
            definition=f"Peer agent {raw_name} ({agent_id}) with capabilities {', '.join(capabilities)}",
            domain="multi_agent",
            tags=["peer_agent", *capabilities],
            properties={
                "agent_id": agent_id,
                "name": raw_name,
                "capabilities": capabilities,
                "endpoint": endpoint,
            },
            scope=Scope(tenant_id=tenant_id),
            provenance=Provenance(created_by="agent_capability"),
        )
        self._commit_node_tx(node, tenant_id=tenant_id, reason="agents.register")

        return {
            "ok": True,
            "agent_id": peer.agent_id,
            "name": peer.name,
            "capabilities": list(peer.capabilities),
            "endpoint": peer.endpoint,
            "content": (
                f"Registered agent '{peer.name}' (id={peer.agent_id}, "
                f"capabilities={', '.join(peer.capabilities)})."
            ),
        }

    def _exec_list(self, *, tenant_id: str) -> dict[str, Any]:
        all_peers = self._coordinator.get_peer_list()
        visible = [
            p
            for p in all_peers
            if str((p.get("metadata") or {}).get("tenant_id") or "default") == tenant_id
        ]
        if not visible:
            return {
                "ok": True,
                "agents": [],
                "count": 0,
                "content": "No peer agents registered.",
            }
        lines = [
            f"- {p['name']} (id={p['agent_id']}, capabilities={p.get('capabilities', [])}, "
            f"alive={p.get('alive', True)}, load={p.get('load', 0.0)})"
            for p in visible
        ]
        return {
            "ok": True,
            "agents": visible,
            "count": len(visible),
            "content": f"Registered agents ({len(visible)}):\n" + "\n".join(lines),
        }

    def _exec_status(self, params: dict[str, Any], *, tenant_id: str) -> dict[str, Any]:
        target_ref = str(
            params.get("agent_id") or params.get("name") or params.get("target") or ""
        ).strip()
        stats = self._coordinator.stats()
        if target_ref and target_ref.lower() not in ("agent", "agents", "peer", "peers", "all"):
            peer = self._find_peer_by_ref(target_ref, tenant_id=tenant_id)
            if peer is None:
                return {"ok": False, "error": f"Agent '{target_ref}' not found.", "stats": stats}
            last_seen = self._coordinator._peer_last_seen.get(peer.agent_id, 0.0)
            alive = (time.time() - last_seen) < self._coordinator.peer_timeout_s
            return {
                "ok": True,
                "agent": peer.to_dict(),
                "alive": alive,
                "stats": stats,
                "content": (
                    f"Agent '{peer.name}' ({peer.agent_id}): alive={alive}, "
                    f"load={peer.load}, capabilities={peer.capabilities}."
                ),
            }
        list_res = self._exec_list(tenant_id=tenant_id)
        return {
            "ok": True,
            "stats": stats,
            "agents": list_res["agents"],
            "count": list_res["count"],
            "content": (
                f"Coordinator {stats['agent_id']}: {list_res['count']} visible agents, "
                f"{stats['tasks_delegated']} delegated, {stats['tasks_completed']} completed."
            ),
        }

    def _exec_remove(self, params: dict[str, Any], *, tenant_id: str) -> dict[str, Any]:
        ref = str(
            params.get("agent_id") or params.get("name") or params.get("target") or ""
        ).strip()
        peer = self._find_peer_by_ref(ref, tenant_id=tenant_id)
        if peer is None:
            return {"ok": False, "error": f"Agent '{ref}' not found."}
        self._coordinator.remove_peer(peer.agent_id)
        self._local_handlers.pop(peer.agent_id, None)
        return {
            "ok": True,
            "agent_id": peer.agent_id,
            "name": peer.name,
            "content": f"Removed agent '{peer.name}' ({peer.agent_id}).",
        }

    async def _run_local_subcommand(
        self,
        peer: AgentIdentity,
        description: str,
        *,
        tenant_id: str,
    ) -> dict[str, Any] | None:
        """Execute a natural-language subtask through *peer*'s authorized local capabilities."""
        if self._capability_resolver is None or not description.strip():
            return None
        from hbllm.hcir.kernel.command_dispatcher import CommandDispatcher
        from hbllm.hcir.language.english.parser import EnglishParser
        from hbllm.hcir.seed.loader import load_constructions_spec

        parser = EnglishParser()
        rules = load_constructions_spec("en").get("lexical_rules", {})
        verb_map = rules.get("verb_capability_map") or {}
        if verb_map:
            parser.set_dynamic_vocabulary(sorted(verb_map.keys()))
            parser.register_command_verbs(verb_map.keys())
        frame = parser.parse(description)
        if not frame.predicate or frame.frame_type.value != "command":
            return None

        dispatcher = CommandDispatcher(self._capability_resolver, workspace=self._workspace)
        cap = dispatcher._resolve_capability(frame.predicate, frame=frame)
        if cap is None or cap == "agents.delegate":
            return None

        declared = {c.lower() for c in peer.capabilities}
        cap_ns = cap.split(".", 1)[0].lower()
        if "general" not in declared and cap.lower() not in declared and cap_ns not in declared:
            return {
                "ok": False,
                "error": f"Agent '{peer.name}' lacks permission for capability '{cap}'.",
                "capability": cap,
            }

        receipt = await dispatcher.dispatch(frame)
        out = dict(receipt.result)
        out["delegated_capability"] = receipt.capability
        out["ok"] = receipt.success
        if not receipt.success and receipt.error and "error" not in out:
            out["error"] = receipt.error
        return out

    async def _exec_delegate(self, params: dict[str, Any], *, tenant_id: str) -> dict[str, Any]:
        description = str(
            params.get("description")
            or params.get("task")
            or params.get("content")
            or params.get("target")
            or ""
        ).strip()
        if not description:
            return {"ok": False, "error": "No task description provided for delegation."}

        target_ref = str(
            params.get("agent_id") or params.get("destination") or params.get("agent") or ""
        ).strip()
        reqs_raw = params.get("required_capabilities") or params.get("capabilities")
        req_caps = _normalize_capabilities(reqs_raw) if reqs_raw else []

        target_peer = (
            self._find_peer_by_ref(target_ref, tenant_id=tenant_id) if target_ref else None
        )
        if target_peer is None:
            if target_ref and not req_caps:
                req_caps = [target_ref.lower()]
            candidates = [
                p
                for p in self._coordinator.find_capable_peers(req_caps)
                if _peer_visible_to_tenant(p, tenant_id)
            ]
            if not candidates and not req_caps:
                candidates = [
                    p
                    for p in self._coordinator.find_capable_peers([])
                    if _peer_visible_to_tenant(p, tenant_id)
                ]
            if not candidates:
                return {
                    "ok": False,
                    "error": (
                        f"No capable peer agent available for target={target_ref!r}, "
                        f"capabilities={req_caps}."
                    ),
                }
            target_peer = candidates[0]

        task = DelegationTask(
            description=description,
            required_capabilities=req_caps,
            input_data=dict(params.get("input_data") or {"tenant_id": tenant_id}),
            max_duration_s=float(params.get("timeout_s", 30.0)),
            priority=int(params.get("priority", 0)),
        )

        # 1. Explicit in-process handler registered for peer
        handler = self._local_handlers.get(target_peer.agent_id)
        result_payload: dict[str, Any]
        if handler is not None:
            self._coordinator._tasks_delegated += 1
            raw_res = handler(task)
            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
            result_payload = raw_res if isinstance(raw_res, dict) else {"output": raw_res}
            task.delegated_to = target_peer.agent_id
            task.status = "completed"
            task.result = result_payload
            self._coordinator._delegations[task.task_id] = task
            self._coordinator._tasks_completed += 1
        # 2. Remote transport attached to MultiAgentCoordinator
        elif self._coordinator._transport is not None:
            task.required_capabilities = (
                list(target_peer.capabilities) if not req_caps else req_caps
            )
            result_payload = await self._coordinator.delegate_task(
                task, timeout_s=task.max_duration_s
            )
        # 3. Local capability execution bounded by peer's declared capabilities
        else:
            self._coordinator._tasks_delegated += 1
            local_res = await self._run_local_subcommand(
                target_peer, description, tenant_id=tenant_id
            )
            if local_res is not None:
                result_payload = local_res
            else:
                result_payload = await self._coordinator._execute_delegated_task(task.to_dict())
            task.delegated_to = target_peer.agent_id
            task.status = "completed" if result_payload.get("ok", True) else "failed"
            task.result = result_payload
            self._coordinator._delegations[task.task_id] = task
            if task.status == "completed":
                self._coordinator._tasks_completed += 1
            else:
                self._coordinator._tasks_failed += 1

        ok = bool(result_payload.get("ok", "error" not in result_payload))
        receipt_node = EvidenceNode(
            claim_id=f"delegation:{task.task_id}:{target_peer.agent_id}:{'ok' if ok else 'err'}",
            methodology="agents.delegate",
            confidence=0.95 if ok else 0.2,
            source_uri=f"agent://{target_peer.agent_id}/{task.task_id}",
            tags=["agent_delegation", target_peer.name],
            properties={
                "task_id": task.task_id,
                "agent_id": target_peer.agent_id,
                "agent_name": target_peer.name,
                "description": description,
                "status": task.status,
            },
            scope=Scope(tenant_id=tenant_id),
        )
        self._commit_node_tx(receipt_node, tenant_id=tenant_id, reason="agents.delegate")

        inner_text = str(
            result_payload.get("content") or result_payload.get("message") or ""
        ).strip()
        summary = (
            f"Agent '{target_peer.name}' completed '{description}': {inner_text}"
            if (ok and inner_text)
            else (
                f"Delegated '{description}' to '{target_peer.name}' (task={task.task_id}, status={task.status})."
                if ok
                else f"Delegation to '{target_peer.name}' failed: {result_payload.get('error', 'unknown error')}"
            )
        )
        return {
            "ok": ok,
            "task_id": task.task_id,
            "agent_id": target_peer.agent_id,
            "agent_name": target_peer.name,
            "status": task.status,
            "result": result_payload,
            "error": "" if ok else str(result_payload.get("error", "")),
            "content": summary,
        }


__all__ = [
    "AGENT_CAPABILITIES",
    "AGENT_MANIFESTS",
    "AgentCapabilityExecutor",
]

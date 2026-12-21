"""
Memory, Knowledge & Sync Routes.

Endpoints:
  GET  /v1/memory/{session_id}       — Retrieve conversation history
  POST /v1/sync/episodic             — Sync episodic memories from edge
  POST /v1/sync/semantic             — Sync semantic knowledge from edge
  POST /v1/feedback                  — Submit RLHF feedback
  GET  /v1/knowledge/{entity}        — Knowledge graph neighbors
  GET  /v1/knowledge/path            — Shortest path between entities
  GET  /v1/knowledge/subgraph/{entity} — Subgraph extraction
  GET  /v1/knowledge/stats           — Knowledge graph statistics
  GET  /v1/rules                     — List extracted rules
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from hbllm.network.messages import Message, MessageType
from hbllm.serving.deps import get_tenant_id
from hbllm.serving.schemas import FeedbackRequest
from hbllm.serving.state import _get_node_map, _state

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["memory"])


# ─── Schemas ─────────────────────────────────────────────────────────────────


class SyncEpisodicRequest(BaseModel):
    """Batch of episodic memories to sync upstream."""

    memories: list[dict[str, Any]] = Field(
        ..., description="List of episodic memory dictionaries to append"
    )


class SyncSemanticRequest(BaseModel):
    """Batch of semantic knowledge items to sync upstream."""

    knowledge_items: list[dict[str, Any]] = Field(
        ..., description="List of knowledge items to append"
    )


# ─── Dedup Cache ─────────────────────────────────────────────────────────────

_sync_dedup_cache: set[str] = set()


# ─── Helper ──────────────────────────────────────────────────────────────────


async def _bus_request(
    bus: Any, topic: str, payload: dict, response_topic: str, timeout: float = 5.0
) -> dict:
    """Send a bus query and wait for response on a specific topic."""
    correlation_id = str(uuid.uuid4())
    response_future: asyncio.Future[Message] = asyncio.get_event_loop().create_future()

    async def handler(msg: Message) -> None:
        if msg.correlation_id == correlation_id and not response_future.done():
            response_future.set_result(msg)

    sub = await bus.subscribe(response_topic, handler)

    query = Message(
        type=MessageType.QUERY,
        source_node_id="api_server",
        topic=topic,
        payload=payload,
        correlation_id=correlation_id,
    )
    await bus.publish(topic, query)

    try:
        result = await asyncio.wait_for(response_future, timeout=timeout)
        return result.payload
    except (TimeoutError, asyncio.TimeoutError):
        return {}
    finally:
        await bus.unsubscribe(sub)


def _optional_brain_bus() -> Any:
    """Return an explicitly attached brain MessageBus, or None in Pure-HCIR mode."""
    brain = _state.get("brain")
    return getattr(brain, "bus", None)


async def _run_on_tenant_system(tenant_id: str, op: Any) -> Any:
    """Run synchronous graph/workspace *op(system)* on *tenant_id*'s `CognitiveSystem`."""
    override_sys = _state.get("cognitive_system")
    if override_sys is not None:
        return await asyncio.to_thread(op, override_sys)
    from hbllm.serving.cognitive_registry import get_cognitive_registry

    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    _state.setdefault("cognitive_registry", registry)
    return await registry.run_on_tenant(tenant_id, op)


def _node_label(node: Any) -> str:
    return str(
        getattr(node, "label", "")
        or getattr(node, "concept_name", "")
        or getattr(node, "claim", "")
        or getattr(node, "summary", "")
        or getattr(node, "id", "")
    )


def _node_visible_to_tenant(node: Any, tenant_id: str) -> bool:
    """Enforce strict tenant isolation; only explicitly marked system/public priors are shared (HBWEB-005)."""
    node_tenant = str(getattr(getattr(node, "scope", None), "tenant_id", "") or "")
    sec_lvl = str(getattr(getattr(node, "scope", None), "security_level", "") or "").lower()
    return node_tenant == tenant_id or sec_lvl in ("system", "public")


def _collect_tenant_graph(system: Any, tenant_id: str) -> tuple[dict[str, Any], list[Any]]:
    """Collect visible nodes and edges across persistent, brain, and working_state tiers."""
    nodes: dict[str, Any] = {}
    edges: dict[str, Any] = {}
    tw = getattr(system, "tiered_workspace", None)
    tiers = (tw.persistent, tw.brain, tw.working_state) if tw is not None else (system.workspace,)
    for ws in tiers:
        g = getattr(ws, "graph", None)
        if g is None:
            continue
        for node in g.all_nodes():
            if _node_visible_to_tenant(node, tenant_id):
                nodes[str(node.id)] = node
        for edge in g.edges.values():
            edges[str(edge.id)] = edge
    visible_edges = [
        e
        for e in edges.values()
        if all(s in nodes for s in (e.sources or ())) and all(t in nodes for t in (e.targets or ()))
    ]
    return nodes, visible_edges


def _match_entity_ids(nodes: dict[str, Any], query_name: str) -> set[str]:
    q = query_name.strip().lower()
    hits: set[str] = set()
    if query_name in nodes:
        hits.add(query_name)
    for nid, node in nodes.items():
        if nid.lower() == q or _node_label(node).lower() == q:
            hits.add(nid)
    return hits


# ─── Memory Endpoints ────────────────────────────────────────────────────────


@router.get("/memory/{session_id}")
async def get_memory(request: Request, session_id: str, limit: int = 20) -> Any:
    """Retrieve recent conversation history for a tenant's authenticated principal & session."""
    from hbllm.serving.auth import extract_principal_context
    from hbllm.serving.cognitive_registry import get_cognitive_registry

    tenant_id = get_tenant_id(request)
    principal = extract_principal_context(request)
    registry = _state.get("cognitive_registry") or get_cognitive_registry()
    brain = _state.get("brain")
    bus = getattr(brain, "bus", None)
    if not bus:
        return {
            "session_id": session_id,
            "tenant_id": tenant_id,
            "turns": registry.get_session_turns(
                tenant_id, session_id, limit=limit, principal=principal
            ),
        }

    correlation_id = str(uuid.uuid4())
    response_future: asyncio.Future[Message] = asyncio.get_event_loop().create_future()

    async def memory_handler(msg: Message) -> None:
        if msg.correlation_id == correlation_id and not response_future.done():
            response_future.set_result(msg)

    sub = await bus.subscribe("memory.retrieve_recent.response", memory_handler)

    query = Message(
        type=MessageType.QUERY,
        source_node_id="api_server",
        tenant_id=tenant_id,
        session_id=session_id,
        topic="memory.retrieve_recent",
        payload={"session_id": session_id, "tenant_id": tenant_id, "limit": limit},
        correlation_id=correlation_id,
    )
    await bus.publish("memory.retrieve_recent", query)

    try:
        result = await asyncio.wait_for(response_future, timeout=5.0)
        payload = dict(result.payload)
        if not payload.get("turns"):
            local_turns = registry.get_session_turns(
                tenant_id, session_id, limit=limit, principal=principal
            )
            if local_turns:
                payload["turns"] = local_turns
        return payload
    except (TimeoutError, asyncio.TimeoutError):
        return {
            "session_id": session_id,
            "turns": registry.get_session_turns(
                tenant_id, session_id, limit=limit, principal=principal
            ),
        }
    finally:
        await bus.unsubscribe(sub)


@router.post("/sync/episodic")
async def sync_episodic(api_req: Request, request: SyncEpisodicRequest) -> Any:
    """Sync a batch of episodic memories from an edge device (append strategy)."""
    tenant_id = get_tenant_id(api_req)
    user_id = getattr(api_req.state, "user_id", None) or tenant_id
    device_id = getattr(api_req.state, "device_id", None) or "unknown"
    bus = _optional_brain_bus()

    staged_items: list[dict[str, Any]] = []
    for mem in request.memories:
        payload = dict(mem)
        payload["tenant_id"] = tenant_id
        payload["user_id"] = user_id
        payload["device_id"] = device_id
        content_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if content_hash in _sync_dedup_cache:
            continue

        _sync_dedup_cache.add(content_hash)
        if len(_sync_dedup_cache) > 10000:
            _sync_dedup_cache.pop()

        staged_items.append(payload)

    if bus is not None:
        for payload in staged_items:
            msg = Message(
                type=MessageType.EVENT,
                source_node_id=f"edge_sync_{device_id}",
                tenant_id=tenant_id,
                user_id=user_id,
                device_id=device_id,
                session_id=str(payload.get("session_id", "sync_session")),
                topic="memory.store",
                payload=payload,
            )
            await bus.publish("memory.store", msg)
    elif staged_items:
        from hbllm.hcir.nodes import EpisodeNode
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
        from hbllm.hcir.types import Scope

        def _commit_episodes(system: Any) -> None:
            ops: list[TransactionOperation] = []
            for item in staged_items:
                ep = EpisodeNode(
                    id=f"ep_sync_{uuid.uuid4().hex[:12]}",
                    summary=str(item.get("content") or item.get("summary") or json.dumps(item)),
                    outcome=str(item.get("outcome", "")),
                    reward=float(item.get("reward", 0.0) or 0.0),
                    properties=item,
                    scope=Scope(tenant_id=tenant_id),
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE, node_id=ep.id, node_data=ep.model_dump()
                    )
                )
            from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations
            from hbllm.serving.auth import resolve_authenticated_principal

            principal_id = resolve_authenticated_principal(api_req, tenant_id)
            tx = commit_authenticated_operations(
                system.workspace,
                ops,
                tenant_id=tenant_id,
                principal_id=principal_id,
                author="edge_sync",
                capability_name="memory.sync_episodic",
                metadata={"reason": "sync_episodic"},
                authority_registry=getattr(system.services, "commit_authority_registry", None),
            )
            if not tx.is_committed:
                raise HTTPException(
                    status_code=403, detail="Episodic sync commit rejected by kernel authority"
                )

        await _run_on_tenant_system(tenant_id, _commit_episodes)

    synced_count = len(staged_items)
    return {
        "status": "success",
        "synced": synced_count,
        "skipped": len(request.memories) - synced_count,
    }


@router.post("/sync/semantic")
async def sync_semantic(api_req: Request, request: SyncSemanticRequest) -> Any:
    """Sync a batch of semantic knowledge items from an edge device (append strategy)."""
    tenant_id = get_tenant_id(api_req)
    user_id = getattr(api_req.state, "user_id", None) or tenant_id
    device_id = getattr(api_req.state, "device_id", None) or "unknown"
    bus = _optional_brain_bus()

    staged_items: list[dict[str, Any]] = []
    for item in request.knowledge_items:
        payload = dict(item)
        payload["tenant_id"] = tenant_id
        payload["user_id"] = user_id
        payload["device_id"] = device_id
        content_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if content_hash in _sync_dedup_cache:
            continue

        _sync_dedup_cache.add(content_hash)
        if len(_sync_dedup_cache) > 10000:
            _sync_dedup_cache.pop()

        staged_items.append(payload)

    if bus is not None:
        for payload in staged_items:
            msg = Message(
                type=MessageType.EVENT,
                source_node_id=f"edge_sync_{device_id}",
                tenant_id=tenant_id,
                user_id=user_id,
                device_id=device_id,
                session_id="sync_session",
                topic="knowledge.store",
                payload=payload,
            )
            await bus.publish("knowledge.store", msg)
    elif staged_items:
        from hbllm.hcir.nodes import BeliefNode
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
        from hbllm.hcir.types import Scope

        def _commit_beliefs(system: Any) -> None:
            ops: list[TransactionOperation] = []
            for item in staged_items:
                claim = str(
                    item.get("claim")
                    or item.get("statement")
                    or item.get("content")
                    or item.get("subject")
                    or json.dumps(item)
                )
                bn = BeliefNode(
                    id=f"belief_sync_{uuid.uuid4().hex[:12]}",
                    claim=claim,
                    statement=claim,
                    properties=item,
                    scope=Scope(tenant_id=tenant_id),
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE, node_id=bn.id, node_data=bn.model_dump()
                    )
                )
            from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations
            from hbllm.serving.auth import resolve_authenticated_principal

            principal_id = resolve_authenticated_principal(api_req, tenant_id)
            tx = commit_authenticated_operations(
                system.workspace,
                ops,
                tenant_id=tenant_id,
                principal_id=principal_id,
                author="edge_sync",
                capability_name="memory.sync_semantic",
                metadata={"reason": "sync_semantic"},
                authority_registry=getattr(system.services, "commit_authority_registry", None),
            )
            if not tx.is_committed:
                raise HTTPException(
                    status_code=403, detail="Semantic sync commit rejected by kernel authority"
                )

        await _run_on_tenant_system(tenant_id, _commit_beliefs)

    synced_count = len(staged_items)
    return {
        "status": "success",
        "synced": synced_count,
        "skipped": len(request.knowledge_items) - synced_count,
    }


@router.post("/feedback")
async def submit_feedback(api_req: Request, request: FeedbackRequest) -> Any:
    """Submit closed-loop human feedback for continuous HCIR assimilation."""
    from fastapi import HTTPException

    from hbllm.hcir.feedback import FeedbackAssimilator, FeedbackSignal, FeedbackType
    from hbllm.serving.auth import extract_principal_context

    tenant_id = get_tenant_id(api_req)
    principal = extract_principal_context(api_req)
    try:
        fb_type = FeedbackType(str(request.feedback_type or "reward").strip().lower())
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid feedback_type '{request.feedback_type}'"
        ) from exc

    bus = _optional_brain_bus()
    if bus is not None:
        feedback_msg = Message(
            type=MessageType.FEEDBACK,
            source_node_id="api_server",
            tenant_id=tenant_id,
            topic="system.feedback",
            payload={
                "message_id": request.message_id,
                "rating": request.rating,
                "feedback_type": fb_type.value,
                "execution_id": request.execution_id,
                "skill_id": request.skill_id,
                "rule_id": request.rule_id,
                "intervention_id": request.intervention_id,
                "prompt": request.prompt,
                "response": request.response,
                "comment": request.comment,
            },
        )
        await bus.publish("system.feedback", feedback_msg)

    signal = FeedbackSignal(
        tenant_id=tenant_id,
        message_id=request.message_id,
        rating=float(request.rating),
        feedback_type=fb_type,
        execution_id=request.execution_id,
        skill_id=request.skill_id,
        rule_id=request.rule_id,
        intervention_id=request.intervention_id,
        prompt=request.prompt,
        response=request.response,
        comment=request.comment,
        corrected_action=request.corrected_action,
        corrected_response=request.corrected_response,
        preference_dimension=request.preference_dimension,
        preference_weight=request.preference_weight,
        scope_level=request.scope_level,
        device_id=request.device_id or str(getattr(api_req.state, "device_id", None) or "default"),
        fuzzy_target=request.fuzzy_target,
        hard_policy=request.hard_policy,
        clarification=request.clarification,
        principal=principal,
    )

    def _assimilate_feedback(system: Any) -> Any:
        assimilator = getattr(system.services, "feedback_assimilator", None)
        if assimilator is None:
            assimilator = FeedbackAssimilator(
                workspace=system.workspace,
                tiered_workspace=getattr(system, "tiered_workspace", None),
                event_bus=getattr(system.services, "event_bus", None),
                library_learner=getattr(getattr(system, "engine", None), "library_learner", None),
                personalization_service=getattr(system.services, "personalization_service", None),
            )
            system.services.feedback_assimilator = assimilator
        return assimilator.assimilate(signal)

    res = await _run_on_tenant_system(tenant_id, _assimilate_feedback)
    if not res.accepted and res.trust_gated:
        raise HTTPException(status_code=403, detail=res.reason)

    return {
        "status": "accepted",
        "message_id": request.message_id,
        "rating": request.rating,
        "feedback_id": res.feedback_id,
        "evidence_node_id": res.evidence_node_id,
        "trust_gated": res.trust_gated,
        "updated_node_ids": res.updated_node_ids,
        "created_skill_id": res.created_skill_id,
        "created_value_id": res.created_value_id,
        "created_fuzzy_id": res.created_fuzzy_id,
        "created_constraint_id": res.created_constraint_id,
        "created_concept_id": res.created_concept_id,
    }


# ─── Knowledge Graph Endpoints ───────────────────────────────────────────────


@router.get("/knowledge/path")
async def knowledge_path(
    api_req: Request, from_entity: str, to_entity: str, max_depth: int = 5
) -> Any:
    """Find shortest path between two entities in the tenant's HCIR knowledge graph."""
    bus = _optional_brain_bus()
    if bus is not None:
        result = await _bus_request(
            bus,
            "knowledge.query",
            {"action": "path", "from": from_entity, "to": to_entity, "max_depth": max_depth},
            "knowledge.response",
        )
        return result or {"path": None, "from": from_entity, "to": to_entity}

    from collections import deque

    tenant_id = get_tenant_id(api_req)

    def _find_path(system: Any) -> dict[str, Any]:
        nodes, edges = _collect_tenant_graph(system, tenant_id)
        starts = _match_entity_ids(nodes, from_entity)
        goals = _match_entity_ids(nodes, to_entity)
        if not starts or not goals:
            return {"path": None, "from": from_entity, "to": to_entity}
        adj: dict[str, list[tuple[str, str]]] = {}
        for e in edges:
            rel = e.edge_type.value if hasattr(e.edge_type, "value") else str(e.edge_type)
            for s in e.sources or ():
                for t in e.targets or ():
                    adj.setdefault(s, []).append((t, rel))
                    adj.setdefault(t, []).append((s, rel))
        queue: deque[tuple[str, list[dict[str, str]]]] = deque((s, []) for s in starts)
        visited = set(starts)
        while queue:
            cur, trail = queue.popleft()
            if cur in goals:
                return {"path": trail, "from": from_entity, "to": to_entity}
            if len(trail) >= max_depth:
                continue
            for nxt, rel in adj.get(cur, ()):
                if nxt in visited:
                    continue
                visited.add(nxt)
                step = {
                    "from": _node_label(nodes[cur]),
                    "relation": rel,
                    "to": _node_label(nodes[nxt]),
                }
                queue.append((nxt, [*trail, step]))
        return {"path": None, "from": from_entity, "to": to_entity}

    return await _run_on_tenant_system(tenant_id, _find_path)


@router.get("/knowledge/stats")
async def knowledge_stats(api_req: Request) -> Any:
    """Get tenant HCIR knowledge graph statistics."""
    bus = _optional_brain_bus()
    if bus is not None:
        result = await _bus_request(
            bus,
            "knowledge.query",
            {"action": "stats"},
            "knowledge.response",
        )
        return result or {"entity_count": 0, "relation_count": 0}

    tenant_id = get_tenant_id(api_req)

    def _stats(system: Any) -> dict[str, Any]:
        nodes, edges = _collect_tenant_graph(system, tenant_id)
        return {"entity_count": len(nodes), "relation_count": len(edges), "tenant_id": tenant_id}

    return await _run_on_tenant_system(tenant_id, _stats)


@router.get("/knowledge/subgraph/{entity}")
async def knowledge_subgraph(api_req: Request, entity: str, depth: int = 2) -> Any:
    """Extract a subgraph around an entity from the tenant's HCIR graph."""
    bus = _optional_brain_bus()
    if bus is not None:
        result = await _bus_request(
            bus,
            "knowledge.query",
            {"action": "subgraph", "entity": entity, "depth": depth},
            "knowledge.response",
        )
        return result or {"subgraph": {"entities": [], "relations": []}, "entity": entity}

    from collections import deque

    tenant_id = get_tenant_id(api_req)

    def _subgraph(system: Any) -> dict[str, Any]:
        nodes, edges = _collect_tenant_graph(system, tenant_id)
        seeds = _match_entity_ids(nodes, entity)
        if not seeds:
            return {"subgraph": {"entities": [], "relations": []}, "entity": entity}
        seen_nodes = set(seeds)
        seen_edges: list[dict[str, Any]] = []
        queue: deque[tuple[str, int]] = deque((sid, 0) for sid in seeds)
        while queue:
            cur, d = queue.popleft()
            if d >= depth:
                continue
            for e in edges:
                srcs = e.sources or ()
                tgts = e.targets or ()
                if cur in srcs or cur in tgts:
                    rel = e.edge_type.value if hasattr(e.edge_type, "value") else str(e.edge_type)
                    seen_edges.append(
                        {"id": e.id, "sources": list(srcs), "targets": list(tgts), "relation": rel}
                    )
                    for nxt in (*srcs, *tgts):
                        if nxt not in seen_nodes and nxt in nodes:
                            seen_nodes.add(nxt)
                            queue.append((nxt, d + 1))
        entities_out = [
            {"id": nid, "label": _node_label(nodes[nid]), "node_type": str(nodes[nid].node_type)}
            for nid in sorted(seen_nodes)
        ]
        return {
            "entity": entity,
            "subgraph": {"entities": entities_out, "relations": seen_edges},
        }

    return await _run_on_tenant_system(tenant_id, _subgraph)


@router.get("/knowledge/{entity}")
async def knowledge_neighbors(
    api_req: Request, entity: str, direction: str = "both", relation_type: str | None = None
) -> Any:
    """Query HCIR graph neighbors for an entity."""
    bus = _optional_brain_bus()
    if bus is not None:
        result = await _bus_request(
            bus,
            "knowledge.query",
            {
                "action": "neighbors",
                "entity": entity,
                "direction": direction,
                "relation_type": relation_type,
            },
            "knowledge.response",
        )
        return result or {"neighbors": [], "entity": entity}

    tenant_id = get_tenant_id(api_req)

    def _neighbors(system: Any) -> dict[str, Any]:
        nodes, edges = _collect_tenant_graph(system, tenant_id)
        seeds = _match_entity_ids(nodes, entity)
        if not seeds:
            return {"neighbors": [], "entity": entity}
        neighbors: list[dict[str, Any]] = []
        for e in edges:
            rel = e.edge_type.value if hasattr(e.edge_type, "value") else str(e.edge_type)
            if relation_type and rel.lower() != relation_type.lower():
                continue
            srcs = e.sources or ()
            tgts = e.targets or ()
            if direction in ("out", "both") and any(s in seeds for s in srcs):
                for t in tgts:
                    if t in nodes:
                        neighbors.append(
                            {
                                "id": t,
                                "label": _node_label(nodes[t]),
                                "relation": rel,
                                "direction": "out",
                            }
                        )
            if direction in ("in", "both") and any(t in seeds for t in tgts):
                for s in srcs:
                    if s in nodes:
                        neighbors.append(
                            {
                                "id": s,
                                "label": _node_label(nodes[s]),
                                "relation": rel,
                                "direction": "in",
                            }
                        )
        return {"entity": entity, "neighbors": neighbors}

    return await _run_on_tenant_system(tenant_id, _neighbors)


# ─── Rules ───────────────────────────────────────────────────────────────────


@router.get("/rules")
async def list_rules(request: Request) -> Any:
    """List extracted symbolic rules from the tenant's CognitiveSystem and any RuleExtractorNode."""
    from hbllm.serving.cognitive_registry import get_cognitive_registry

    rules: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    tenant_id = getattr(request.state, "tenant_id", None)
    if tenant_id and isinstance(tenant_id, str):
        registry = _state.get("cognitive_registry") or get_cognitive_registry()
        for rule in await asyncio.to_thread(registry.list_tenant_rules, tenant_id):
            rid = str(rule.get("id", ""))
            if rid and rid not in seen_ids:
                seen_ids.add(rid)
                rules.append(rule)

    brain = _state.get("brain")
    node_map = _get_node_map(brain)
    for node in node_map.values():
        if hasattr(node, "rules"):
            for r in node.rules:
                d = r.to_dict()
                rid = str(d.get("id", ""))
                if not rid or rid not in seen_ids:
                    if rid:
                        seen_ids.add(rid)
                    rules.append(d)
            break
    return {"rules": rules, "total": len(rules)}

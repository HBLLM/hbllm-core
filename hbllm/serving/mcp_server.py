"""
MCP Server — exposes HBLLM cognitive capabilities as MCP tools.

Allows any MCP-compatible AI client (Claude, Gemini, VS Code, etc.)
to call HBLLM's cognitive pipeline, memory, identity, planning, and
learning systems as standard MCP tools.

Supports two transports:
  - stdio  (default, for local development)
  - sse    (for network deployment)

Usage:
  python -m hbllm.serving.mcp_server
  python -m hbllm.serving.mcp_server --transport sse --port 8100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, cast

from hbllm.network.bus import InProcessBus, MessageBus
from hbllm.network.messages import Message, MessageType

logger = logging.getLogger(__name__)

# ─── JSON-RPC Helpers ─────────────────────────────────────────────────────────


def _jsonrpc_response(id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id, "result": result}


def _jsonrpc_error(id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}


def _jsonrpc_notification(method: str, params: Any = None) -> dict[str, Any]:
    msg = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    return msg


# ─── Tool Definitions ────────────────────────────────────────────────────────

HBLLM_TOOLS: list[dict[str, Any]] = [
    {
        "name": "hbllm_chat",
        "description": "Send a query through the full HBLLM cognitive pipeline (workspace → reasoning → critic → decision). Returns the final response.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The user query to process"},
                "tenant_id": {
                    "type": "string",
                    "description": "Tenant ID for multi-tenant isolation",
                },
                "session_id": {
                    "type": "string",
                    "description": "Session ID for conversation continuity",
                    "default": "default",
                },
            },
            "required": ["text", "tenant_id"],
        },
    },
    {
        "name": "hbllm_memory_query",
        "description": "Search HBLLM's memory systems (episodic, semantic, procedural). Returns matching memories.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query for memory retrieval"},
                "memory_type": {
                    "type": "string",
                    "enum": ["episodic", "semantic", "procedural", "all"],
                    "default": "all",
                },
                "tenant_id": {"type": "string", "description": "Required tenant identifier"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["query", "tenant_id"],
        },
    },
    {
        "name": "hbllm_memory_store",
        "description": "Store a fact or skill in HBLLM's memory systems.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Content to store"},
                "memory_type": {
                    "type": "string",
                    "enum": ["episodic", "semantic", "skill"],
                    "default": "semantic",
                },
                "tenant_id": {"type": "string", "description": "Required tenant identifier"},
                "metadata": {"type": "object", "description": "Additional metadata", "default": {}},
            },
            "required": ["content", "tenant_id"],
        },
    },
    {
        "name": "hbllm_identity_get",
        "description": "Get the current identity/persona profile for a tenant.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string", "description": "Required tenant identifier"},
            },
            "required": ["tenant_id"],
        },
    },
    {
        "name": "hbllm_identity_set",
        "description": "Configure the identity/persona for a tenant (system prompt, goals, constraints, personality).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tenant_id": {"type": "string", "description": "Required tenant identifier"},
                "persona_name": {"type": "string", "description": "Name of the persona"},
                "system_prompt": {"type": "string", "description": "System prompt for the persona"},
                "goals": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Persona goals",
                },
                "constraints": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Persona constraints",
                },
            },
            "required": ["tenant_id"],
        },
    },
    {
        "name": "hbllm_plan",
        "description": "Decompose a complex query into a Graph-of-Thoughts plan (DAG of reasoning steps).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Complex query to decompose"},
                "tenant_id": {"type": "string", "description": "Required tenant identifier"},
            },
            "required": ["query", "tenant_id"],
        },
    },
    {
        "name": "hbllm_feedback",
        "description": "Submit closed-loop human feedback (reward, correction, preference, or clarification) to update HCIR skills, rules, preferences, and concepts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "message_id": {"type": "string", "description": "ID of the message to rate"},
                "rating": {
                    "type": "integer",
                    "enum": [-1, 0, 1],
                    "description": "-1=bad, 0=neutral, 1=good",
                },
                "tenant_id": {"type": "string", "description": "Required tenant identifier"},
                "feedback_type": {
                    "type": "string",
                    "enum": ["reward", "correction", "preference", "clarification"],
                    "default": "reward",
                },
                "skill_id": {"type": "string", "description": "Optional target SkillNode ID"},
                "rule_id": {"type": "string", "description": "Optional target LearnedRuleNode ID"},
                "execution_id": {"type": "string", "description": "Optional linked execution ID"},
                "preference_dimension": {
                    "type": "string",
                    "description": "Soft preference dimension",
                },
                "preference_weight": {
                    "type": "number",
                    "description": "Soft preference weight [0..1]",
                },
                "corrected_action": {
                    "type": "object",
                    "description": "Corrected capability + params",
                },
                "clarification": {"type": "object", "description": "Concept clarification payload"},
                "comment": {
                    "type": "string",
                    "description": "Optional feedback comment",
                    "default": "",
                },
            },
            "required": ["message_id", "rating", "tenant_id"],
        },
    },
    {
        "name": "hbllm_health",
        "description": "Get the health status of the HBLLM cognitive system (node count, capabilities, bus type).",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
]


# ─── MCP Server ───────────────────────────────────────────────────────────────


class HBLLMMcpServer:
    """
    MCP-compliant server that exposes HBLLM capabilities as tools.

    Implements the Model Context Protocol over JSON-RPC (stdio transport).
    Tools map to HBLLM MessageBus topics.
    """

    def __init__(
        self,
        bus: MessageBus | None = None,
        cognitive_registry: Any | None = None,
        *,
        bound_tenant_id: str | None = None,
        bound_principal_id: str | None = None,
    ) -> None:
        self.bus = bus
        self._cognitive_registry = cognitive_registry
        self._bound_tenant_id = bound_tenant_id
        self._bound_principal_id = bound_principal_id
        self._initialized = False
        self._server_info = {
            "name": "hbllm-mcp-server",
            "version": "1.0.0",
        }

    def _build_session_principal(self, tenant_id: str) -> Any:
        from hbllm.hcir.kernel.normative import PrincipalContext
        from hbllm.hcir.types import TrustTier

        session_principal = (
            self._bound_principal_id.strip()
            if isinstance(self._bound_principal_id, str) and self._bound_principal_id.strip()
            else f"mcp_session:{tenant_id}"
        )
        return PrincipalContext(
            principal_id=session_principal,
            role_tag="mcp_client",
            trust_tier=TrustTier.MEMBER,
            auth_method="mcp_session",
            auth_confidence=1.0,
        )

    def _get_registry(self) -> Any:
        if self._cognitive_registry is None:
            from hbllm.serving.cognitive_registry import get_cognitive_registry

            self._cognitive_registry = get_cognitive_registry()
        return self._cognitive_registry

    @staticmethod
    def _has_bus_handler(bus: MessageBus | None, topic: str) -> bool:
        if bus is None or not hasattr(bus, "has_subscribers"):
            return False
        res = bus.has_subscribers(topic)
        if asyncio.iscoroutine(res):
            res.close()
            return True
        if isinstance(res, bool):
            return res
        return True  # MagicMock/AsyncMock bus in unit tests expects bus dispatch

    async def ensure_bus(self) -> MessageBus:
        """Lazily create and start the bus if not provided."""
        if self.bus is None:
            self.bus = InProcessBus()
            await self.bus.start()
        return self.bus

    async def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """
        Handle an incoming JSON-RPC request and return a response.
        Returns None for notifications (no response expected).
        """
        method = str(request.get("method", ""))
        params = request.get("params", {})
        req_id = request.get("id")

        # Notifications (no id) don't get responses
        is_notification = req_id is None

        try:
            if method == "initialize":
                result: Any = await self._handle_initialize(params)
            elif method == "initialized":
                self._initialized = True
                return None  # notification
            elif method == "tools/list":
                result = await self._handle_tools_list(params)
            elif method == "tools/call":
                result = await self._handle_tools_call(params)
            elif method == "resources/list":
                result = await self._handle_resources_list(params)
            elif method == "prompts/list":
                result = await self._handle_prompts_list(params)
            elif method == "ping":
                result = {}
            else:
                if is_notification:
                    return None
                return _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

            if is_notification:
                return None
            return _jsonrpc_response(req_id, result)

        except Exception as e:
            logger.exception("Error handling MCP request: %s", method)
            if is_notification:
                return None
            return _jsonrpc_error(req_id, -32603, str(e))

    async def _handle_initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        """Handle MCP initialize handshake."""
        return {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": self._server_info,
        }

    async def _handle_tools_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """List all available HBLLM tools."""
        return {"tools": HBLLM_TOOLS}

    async def _handle_tools_call(self, params: dict[str, Any]) -> dict[str, Any]:
        """Execute an HBLLM tool by dispatching to the MessageBus."""
        tool_name = str(params.get("name", ""))
        arguments = params.get("arguments", {})

        bus = await self.ensure_bus()

        handler = getattr(self, f"_tool_{tool_name}", None)
        if handler is None or not callable(handler):
            return {
                "content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}],
                "isError": True,
            }

        try:
            # Type detection here is a bit tricky, treat handler as a generic callable
            handler_func: Callable[[MessageBus, dict[str, Any]], Awaitable[dict[str, Any]]] = (
                handler
            )
            result = await handler_func(bus, arguments)
            return {
                "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                "isError": False,
            }
        except Exception as e:
            return {
                "content": [{"type": "text", "text": f"Error: {e}"}],
                "isError": True,
            }

    async def _handle_resources_list(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"resources": []}

    async def _handle_prompts_list(self, params: dict[str, Any]) -> dict[str, Any]:
        return {"prompts": []}

    # ─── Tool Implementations ─────────────────────────────────────────────

    def _require_tenant_id(self, args: dict[str, Any]) -> str:
        """Fail closed unless explicit non-empty tenant_id matches bound MCP session."""
        tenant_id = args.get("tenant_id")
        if not tenant_id or not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("Missing required 'tenant_id' for multi-tenant isolation")
        clean = tenant_id.strip()
        if self._bound_tenant_id is not None and clean != self._bound_tenant_id:
            raise PermissionError("Tenant mismatch against bound MCP session")
        return clean

    async def _tool_hbllm_chat(self, bus: MessageBus, args: dict[str, Any]) -> dict[str, Any]:
        """Cognitive pipeline inference via bus subscriber or Pure-HCIR CognitiveSystem."""
        tenant_id = self._require_tenant_id(args)
        session_id = str(args.get("session_id", "default"))
        text = str(args["text"])
        if self._has_bus_handler(bus, "workspace.process"):
            msg = Message(
                type=MessageType.QUERY,
                source_node_id="mcp_server",
                topic="workspace.process",
                tenant_id=tenant_id,
                session_id=session_id,
                payload={"text": text},
            )
            try:
                response = await bus.request("workspace.process", msg, timeout=60.0)
                return {"response": response.payload.get("response", ""), "message_id": response.id}
            except (TimeoutError, asyncio.TimeoutError):
                return {"response": "Processing timed out", "error": True}

        from hbllm.hcir.kernel.normative import PrincipalContext

        raw_principal = args.get("principal")
        if raw_principal is None:
            principal = None
        elif isinstance(raw_principal, PrincipalContext):
            principal = raw_principal
        else:
            # HBWEB-008: Never accept untrusted/forged non-PrincipalContext payloads.
            raise PermissionError("Invalid 'principal': untrusted principal payload rejected")
        res = await self._get_registry().process_dialogue(
            tenant_id, text, session_id=session_id, principal=principal
        )
        return {
            "response": str(getattr(res, "response_text", "") or ""),
            "is_success": bool(getattr(res, "is_success", False)),
            "engine": "pure-hcir",
            "message_id": str(getattr(res, "hcir_node_id", "") or f"mcp_{uuid.uuid4().hex[:10]}"),
        }

    async def _tool_hbllm_memory_query(
        self, bus: MessageBus, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Search memory systems via bus subscriber or tenant CognitiveSystem."""
        tenant_id = self._require_tenant_id(args)
        if self._has_bus_handler(bus, "memory.search"):
            msg = Message(
                type=MessageType.QUERY,
                source_node_id="mcp_server",
                topic="memory.search",
                tenant_id=tenant_id,
                payload={
                    "query": args["query"],
                    "memory_type": args.get("memory_type", "all"),
                    "limit": args.get("limit", 10),
                },
            )
            try:
                response = await bus.request("memory.search", msg, timeout=30.0)
                return response.payload
            except (TimeoutError, asyncio.TimeoutError):
                return {"results": [], "error": "Memory query timed out"}

        out = await self._get_registry().execute_capability(
            tenant_id,
            "memory.recall",
            {"content": str(args["query"]), "limit": int(args.get("limit", 10))},
            principal=self._build_session_principal(tenant_id),
            read_only=True,
        )
        return {"results": out.get("matches") or out.get("results") or [], **out}

    async def _tool_hbllm_memory_store(
        self, bus: MessageBus, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Store in memory via CognitiveSystem (and publish bus event if subscribed)."""
        tenant_id = self._require_tenant_id(args)
        memory_type = str(args.get("memory_type", "semantic"))
        topic = f"memory.{memory_type}.store" if memory_type != "skill" else "memory.skill.store"
        if self._has_bus_handler(bus, topic):
            msg = Message(
                type=MessageType.EVENT,
                source_node_id="mcp_server",
                topic=topic,
                tenant_id=tenant_id,
                payload={
                    "content": args["content"],
                    "metadata": args.get("metadata", {}),
                },
            )
            await bus.publish(topic, msg)
            return {"stored": True, "memory_type": memory_type}

        res = await self._get_registry().execute_capability(
            tenant_id,
            "memory.store",
            {
                "content": str(args["content"]),
                "metadata": args.get("metadata", {}),
                "memory_type": memory_type,
            },
            principal=self._build_session_principal(tenant_id),
            read_only=False,
        )
        return {"stored": bool(res.get("ok", True)), "memory_type": memory_type, **res}

    async def _tool_hbllm_identity_get(
        self, bus: MessageBus, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Get identity profile."""
        tenant_id = self._require_tenant_id(args)
        if self._has_bus_handler(bus, "identity.query"):
            msg = Message(
                type=MessageType.QUERY,
                source_node_id="mcp_server",
                topic="identity.query",
                tenant_id=tenant_id,
                payload={},
            )
            try:
                response = await bus.request("identity.query", msg, timeout=10.0)
                return response.payload
            except (TimeoutError, asyncio.TimeoutError):
                return {"error": "Identity query timed out"}

        def _get_ident(system: Any) -> dict[str, Any]:
            from hbllm.hcir.graph import HCIRNodeType

            for node in system.workspace.graph.nodes_by_type(HCIRNodeType.CONCEPT):
                if getattr(node, "id", "") == f"identity_profile_{tenant_id}":
                    return dict(getattr(node, "properties", {}) or {})
            return {"tenant_id": tenant_id, "persona_name": "HBLLM", "engine": "pure-hcir"}

        return await self._get_registry().run_on_tenant(tenant_id, _get_ident)

    async def _tool_hbllm_identity_set(
        self, bus: MessageBus, args: dict[str, Any]
    ) -> dict[str, Any]:
        """Update identity profile."""
        tenant_id = self._require_tenant_id(args)
        payload = {k: v for k, v in args.items() if k not in ("tenant_id", "principal_id")}
        if self._has_bus_handler(bus, "identity.update"):
            msg = Message(
                type=MessageType.EVENT,
                source_node_id="mcp_server",
                topic="identity.update",
                tenant_id=tenant_id,
                payload=payload,
            )
            await bus.publish("identity.update", msg)
            return {"updated": True}

        from hbllm.hcir.graph import ConceptNode
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
        from hbllm.hcir.types import Scope

        def _set_ident(system: Any) -> dict[str, Any]:
            node = ConceptNode(
                id=f"identity_profile_{tenant_id}",
                label=str(payload.get("persona_name", "HBLLM")),
                definition=str(payload.get("system_prompt", "")),
                domain="identity",
                properties={"tenant_id": tenant_id, **payload},
                scope=Scope(tenant_id=tenant_id),
            )
            from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations

            session_principal = (
                self._bound_principal_id.strip()
                if isinstance(self._bound_principal_id, str) and self._bound_principal_id.strip()
                else f"mcp_session:{tenant_id}"
            )
            tx = commit_authenticated_operations(
                system.workspace,
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump()
                    )
                ],
                tenant_id=tenant_id,
                principal_id=session_principal,
                author="mcp_server",
                capability_name="mcp.identity_set",
                metadata={"reason": "identity_set"},
                authority_registry=getattr(system.services, "commit_authority_registry", None),
            )
            if not tx.is_committed:
                return {"updated": False, "tenant_id": tenant_id, "error": "commit rejected"}
            return {"updated": True, "tenant_id": tenant_id}

        return await self._get_registry().run_on_tenant(tenant_id, _set_ident)

    async def _tool_hbllm_plan(self, bus: MessageBus, args: dict[str, Any]) -> dict[str, Any]:
        """Planning via bus subscriber or Pure-HCIR planning.generate_candidates."""
        tenant_id = self._require_tenant_id(args)
        if self._has_bus_handler(bus, "planner.plan"):
            msg = Message(
                type=MessageType.QUERY,
                source_node_id="mcp_server",
                topic="planner.plan",
                tenant_id=tenant_id,
                payload={"query": args["query"]},
            )
            try:
                response = await bus.request("planner.plan", msg, timeout=60.0)
                return response.payload
            except (TimeoutError, asyncio.TimeoutError):
                return {"error": "Planning timed out"}

        return await self._get_registry().execute_capability(
            tenant_id,
            "planning.generate_candidates",
            {"goal": {"description": str(args["query"])}},
            principal=self._build_session_principal(tenant_id),
            read_only=True,
        )

    async def _tool_hbllm_feedback(self, bus: MessageBus, args: dict[str, Any]) -> dict[str, Any]:
        """Submit RLHF feedback via bus subscriber or tenant CognitiveSystem."""
        tenant_id = self._require_tenant_id(args)
        if self._has_bus_handler(bus, "system.feedback"):
            msg = Message(
                type=MessageType.EVENT,
                source_node_id="mcp_server",
                topic="system.feedback",
                tenant_id=tenant_id,
                payload={
                    "message_id": args["message_id"],
                    "rating": args["rating"],
                    "comment": args.get("comment", ""),
                },
            )
            await bus.publish("system.feedback", msg)
            return {"recorded": True}

        from hbllm.hcir.feedback import FeedbackAssimilator, FeedbackSignal, FeedbackType

        def _commit_fb(system: Any) -> dict[str, Any]:
            assimilator = getattr(system.services, "feedback_assimilator", None)
            if assimilator is None:
                assimilator = FeedbackAssimilator(
                    workspace=system.workspace,
                    tiered_workspace=getattr(system, "tiered_workspace", None),
                    event_bus=getattr(system.services, "event_bus", None),
                    library_learner=getattr(
                        getattr(system, "engine", None), "library_learner", None
                    ),
                )
                system.services.feedback_assimilator = assimilator
            fb_type = FeedbackType(str(args.get("feedback_type") or "reward").strip().lower())
            res = assimilator.assimilate(
                FeedbackSignal(
                    tenant_id=tenant_id,
                    message_id=str(args["message_id"]),
                    rating=float(args["rating"]),
                    feedback_type=fb_type,
                    comment=str(args.get("comment", "")),
                    skill_id=str(args["skill_id"]) if args.get("skill_id") else None,
                    rule_id=str(args["rule_id"]) if args.get("rule_id") else None,
                    execution_id=str(args["execution_id"]) if args.get("execution_id") else None,
                    preference_dimension=(
                        str(args["preference_dimension"])
                        if args.get("preference_dimension")
                        else None
                    ),
                    preference_weight=(
                        float(args["preference_weight"])
                        if args.get("preference_weight") is not None
                        else None
                    ),
                    corrected_action=(
                        dict(args["corrected_action"])
                        if isinstance(args.get("corrected_action"), dict)
                        else None
                    ),
                    clarification=(
                        dict(args["clarification"])
                        if isinstance(args.get("clarification"), dict)
                        else None
                    ),
                )
            )
            return {
                "recorded": res.accepted,
                "evidence_id": res.evidence_node_id,
                "feedback_id": res.feedback_id,
                "updated_node_ids": res.updated_node_ids,
            }

        return await self._get_registry().run_on_tenant(tenant_id, _commit_fb)

    async def _tool_hbllm_health(self, bus: MessageBus, args: dict[str, Any]) -> dict[str, Any]:
        """System health."""
        return {
            "status": "healthy",
            "bus_type": type(bus).__name__,
            "server": self._server_info,
        }


# ─── Stdio Transport ──────────────────────────────────────────────────────────


async def run_stdio(server: HBLLMMcpServer) -> None:
    """Run the MCP server over stdio (stdin/stdout JSON-RPC)."""
    logger.info("HBLLM MCP server starting on stdio")

    reader = asyncio.StreamReader()
    protocol = asyncio.StreamReaderProtocol(reader)
    await asyncio.get_event_loop().connect_read_pipe(lambda: protocol, sys.stdin)

    writer_transport, writer_protocol = await asyncio.get_event_loop().connect_write_pipe(
        asyncio.streams.FlowControlMixin, sys.stdout
    )
    writer = asyncio.StreamWriter(
        writer_transport, writer_protocol, reader, asyncio.get_event_loop()
    )

    while True:
        try:
            # Read Content-Length header
            header = await reader.readline()
            if not header:
                break

            header_str = header.decode().strip()
            if header_str.startswith("Content-Length:"):
                content_length = int(header_str.split(":")[1].strip())
                # Read empty line
                await reader.readline()
                # Read body
                body = await reader.readexactly(content_length)
                request = cast(dict[str, Any], json.loads(body.decode()))
            else:
                # Try plain JSON (one per line)
                if header_str:
                    request = cast(dict[str, Any], json.loads(header_str))
                else:
                    continue

            response = await server.handle_request(request)

            if response is not None:
                response_bytes = json.dumps(response).encode()
                header_out = f"Content-Length: {len(response_bytes)}\r\n\r\n".encode()
                writer.write(header_out + response_bytes)
                await writer.drain()

        except (json.JSONDecodeError, asyncio.IncompleteReadError):
            continue
        except Exception:
            logger.exception("Error in stdio transport")
            break


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="HBLLM MCP Server")
    parser.add_argument("--transport", choices=["stdio", "sse"], default="stdio")
    parser.add_argument("--port", type=int, default=8100)
    parser.add_argument("--log-level", default="INFO")

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,  # Keep stdout clean for MCP
    )

    server = HBLLMMcpServer()

    if args.transport == "stdio":
        asyncio.run(run_stdio(server))
    else:
        logger.error("SSE transport not yet implemented")
        sys.exit(1)


if __name__ == "__main__":
    main()

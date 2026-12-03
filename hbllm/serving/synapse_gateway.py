"""
Synapse Gateway — Bi-directional WebSocket communication for edge devices.

Allows edge devices (e.g., mobile apps) to connect, register local capabilities,
and execute tools remotely on behalf of the central Hub's cognition engine.
"""

import asyncio
import logging
from typing import TYPE_CHECKING, Any

try:
    import orjson

    def _json_dumps(obj: Any) -> str:
        return orjson.dumps(obj).decode("utf-8")

    _json_loads = orjson.loads
    _JSONDecodeError = orjson.JSONDecodeError
except ImportError:
    import json as _json_stdlib

    def _json_dumps(obj: Any) -> str:  # type: ignore[misc]
        return _json_stdlib.dumps(obj)

    _json_loads = _json_stdlib.loads
    _JSONDecodeError = _json_stdlib.JSONDecodeError  # type: ignore[assignment]
from fastapi import WebSocket

from hbllm.network.bus import MessageBus, Subscription
from hbllm.network.messages import Message, MessageType
from hbllm.security.audit_trail import AuditTrail

if TYPE_CHECKING:
    from hbllm.actions.tool_registry import RemoteToolNode

logger = logging.getLogger(__name__)


class SynapseGateway:
    """
    Manages WebSocket connections and bridges them to the internal MessageBus.
    Tracks active devices by (tenant_id, user_id, device_id).
    """

    def __init__(self, bus: MessageBus | None = None, audit_log: AuditTrail | None = None):
        self.bus = bus
        self.audit_log = audit_log
        # Map: (tenant_id, user_id, device_id) -> WebSocket
        self.active_connections: dict[tuple[str, str, str], WebSocket] = {}
        # Map: (tenant_id, user_id, device_id) -> list[str] (tool names)
        self.device_capabilities: dict[tuple[str, str, str], list[str]] = {}
        # Map: (tenant_id, user_id, device_id) -> dict[str, Any] (capability metadata)
        self.device_metadata: dict[tuple[str, str, str], dict[str, Any]] = {}
        # Map: (tenant_id, user_id, device_id) -> list[RemoteToolNode]
        self.device_nodes: dict[tuple[str, str, str], list[RemoteToolNode]] = {}
        # Map: (tenant_id, user_id, device_id) -> list[dict] (outbound messages)
        self._outbound_queues: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        # Set of devices that have connected in this session
        self.known_devices: set[tuple[str, str, str]] = set()

        self._bus_task: asyncio.Task[Any] | None = None
        self._subs: list[Subscription] = []

    async def start(self) -> None:
        """Start listening to the internal MessageBus for outbound edge commands."""
        if not self.bus:
            logger.warning(
                "SynapseGateway started without a MessageBus. Outbound messages won't work."
            )
            return

        # Subscribe to topics that handle outbound communication to edge devices
        self._subs.append(
            await self.bus.subscribe("edge.tool_call", self._handle_outbound_bridged_message)
        )
        self._subs.append(
            await self.bus.subscribe("edge.instruction", self._handle_outbound_bridged_message)
        )
        self._subs.append(
            await self.bus.subscribe("edge.task_assignment", self._handle_outbound_bridged_message)
        )
        self._subs.append(
            await self.bus.subscribe("edge.command", self._handle_outbound_bridged_message)
        )
        self._subs.append(
            await self.bus.subscribe("system.security.revocation", self._handle_revocation_event)
        )

        logger.info("SynapseGateway started and subscribed to edge.* topics")

    async def stop(self) -> None:
        """Stop the gateway and clean up subscriptions."""
        for key in list(self.active_connections.keys()):
            self.disconnect(*key)
        self.active_connections.clear()
        self.device_capabilities.clear()
        self.device_nodes.clear()

        for sub in self._subs:
            await self.bus.unsubscribe(sub)
        self._subs.clear()

        logger.info("SynapseGateway stopped")

    async def connect(
        self,
        websocket: WebSocket,
        tenant_id: str,
        user_id: str,
        device_id: str,
    ) -> None:
        """Accept a new WebSocket connection from an edge device."""
        await websocket.accept()
        key = (tenant_id, user_id, device_id)

        # Close existing connection if reconnecting
        if key in self.active_connections:
            old_ws = self.active_connections[key]
            try:
                await old_ws.close(code=1008, reason="Concurrent login detected")
            except Exception as e:
                logger.debug("[SynapseGateway] non-critical error: %s", e)
        self.active_connections[key] = websocket
        self.device_capabilities[key] = []
        self.known_devices.add(key)
        logger.info(
            "Edge device connected: tenant=%s user=%s device=%s", tenant_id, user_id, device_id
        )

        if self.bus:
            reg_msg = Message(
                type=MessageType.EVENT,
                source_node_id="synapse_gateway",
                tenant_id=tenant_id,
                user_id=user_id,
                device_id=device_id,
                topic="device.register",
                payload={
                    "device_id": device_id,
                    "tenant_id": tenant_id,
                    "user_id": user_id,
                    "device_type": "mobile",
                    "capabilities": [],
                },
            )
            await self.bus.publish("device.register", reg_msg)

        if self.audit_log:
            self.audit_log.log(
                action="auth.ws_connect",
                tenant_id=tenant_id,
                user_id=user_id,
                device_id=device_id,
                resource=f"device:{device_id}",
            )

        # Flush any pending outbound messages (QoS 1)
        pending_msgs = self._outbound_queues.pop(key, [])
        if pending_msgs:
            logger.info("Flushing %d pending messages to %s", len(pending_msgs), device_id)
            for msg in pending_msgs:
                try:
                    await websocket.send_text(_json_dumps(msg))
                except Exception as e:
                    logger.error("Failed to flush message to %s: %s", device_id, e)
                    self.disconnect(tenant_id, user_id, device_id)
                    break

    def disconnect(self, tenant_id: str, user_id: str, device_id: str) -> None:
        """Handle a disconnected edge device."""
        key = (tenant_id, user_id, device_id)

        ws = self.active_connections.pop(key, None)
        if ws:
            try:
                import asyncio

                asyncio.create_task(ws.close(code=1000, reason="Disconnected"))
            except Exception as e:
                logger.debug("[SynapseGateway] non-critical error: %s", e)
        self.device_capabilities.pop(key, None)

        nodes = self.device_nodes.pop(key, [])
        for node in nodes:
            try:
                import asyncio

                asyncio.create_task(node.stop())
            except Exception as e:
                logger.debug("[SynapseGateway] non-critical error: %s", e)
        logger.info(
            "Edge device disconnected: tenant=%s user=%s device=%s", tenant_id, user_id, device_id
        )

        if self.bus:

            async def _pub_unreg() -> None:
                try:
                    await self.bus.publish(
                        "device.unregister",
                        Message(
                            type=MessageType.EVENT,
                            source_node_id="synapse_gateway",
                            tenant_id=tenant_id,
                            user_id=user_id,
                            device_id=device_id,
                            topic="device.unregister",
                            payload={"device_id": device_id, "tenant_id": tenant_id},
                        ),
                    )
                except Exception as err:
                    logger.debug("Failed to publish device.unregister: %s", err)

            asyncio.create_task(_pub_unreg())

        if self.audit_log:
            self.audit_log.log(
                action="auth.ws_disconnect",
                tenant_id=tenant_id,
                user_id=user_id,
                device_id=device_id,
                resource=f"device:{device_id}",
            )

    async def broadcast_to_tenant(self, tenant_id: str, message: dict[str, Any]) -> None:
        """Broadcast a message to all connected devices in a tenant."""
        message_str = _json_dumps(message)
        tasks = []
        for key, ws in self.active_connections.items():
            if key[0] == tenant_id:
                tasks.append(ws.send_text(message_str))

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def send_to_device(
        self,
        tenant_id: str,
        user_id: str,
        device_id: str,
        message: dict[str, Any],
    ) -> bool:
        """Send a targeted message to a specific device."""
        key = (tenant_id, user_id, device_id)
        ws = self.active_connections.get(key)
        if not ws:
            # Only buffer if the device is known to have connected before in this session
            if key not in self.known_devices:
                logger.warning("Targeting unknown device %s, cannot buffer.", device_id)
                return False

            # Device offline: buffer the message for when it reconnects
            if key not in self._outbound_queues:
                self._outbound_queues[key] = []

            # Prevent unbounded memory growth (keep last 100 messages)
            if len(self._outbound_queues[key]) < 100:
                self._outbound_queues[key].append(message)
                logger.info("Buffered message for disconnected device %s", device_id)
                return True
            else:
                logger.warning("Outbound queue full for device %s, dropping message", device_id)
                return False

        try:
            await ws.send_text(_json_dumps(message))
            return True
        except Exception as e:
            logger.error("Failed to send message to device %s: %s", device_id, e)
            self.disconnect(tenant_id, user_id, device_id)

            # Re-queue the failed message if not full
            if key not in self._outbound_queues:
                self._outbound_queues[key] = []
            if len(self._outbound_queues[key]) < 100:
                self._outbound_queues[key].append(message)

            return False

    async def _handle_revocation_event(self, message: Message) -> None:
        """Disconnect and drop queues for a revoked node (tenant-scoped)."""
        revoked_node_id = message.payload.get("revoked_node_id")
        if not revoked_node_id:
            return
        msg_tenant = getattr(message, "tenant_id", None)
        if not msg_tenant:
            logger.warning(
                "SynapseGateway ignored revocation without tenant_id for %s", revoked_node_id
            )
            return

        keys_to_disconnect = [
            k for k in self.active_connections if k[0] == msg_tenant and k[2] == revoked_node_id
        ]

        for key in keys_to_disconnect:
            ws = self.active_connections[key]
            try:
                await ws.close(code=1008, reason="Identity revoked")
            except Exception as e:
                logger.debug("[SynapseGateway] non-critical error: %s", e)
            self.disconnect(*key)
            logger.critical("SynapseGateway disconnected revoked node: %s", revoked_node_id)

            # Clear outbound queues for the revoked node
            if key in self._outbound_queues:
                del self._outbound_queues[key]

    async def _handle_outbound_bridged_message(self, message: Message) -> None:
        """Handle outbound messages directed to edge devices (tools, tasks, commands)."""
        # Only forward types that make sense for edge delegation
        forwardable_types = {
            MessageType.QUERY,
            MessageType.EVENT,
            MessageType.COMMAND,
            MessageType.INSTRUCTION,
            MessageType.TASK_ASSIGNMENT,
            MessageType.TASK_DECOMPOSE,
            MessageType.SYSTEM_IMPROVE,
        }

        if message.type not in forwardable_types:
            return

        tenant_id = message.tenant_id
        user_id = message.user_id
        device_id = message.device_id

        if not device_id or device_id == "default":
            logger.warning("Received edge message without specific device_id: %s", message.topic)
            return

        # Forward to the specific device
        outbound_msg: dict[str, Any] = {
            "type": "bridge_message",
            "correlation_id": message.correlation_id or message.id,
            "topic": message.topic,
            "msg_type": message.type,
            "payload": message.payload,
        }

        # Backwards compatibility for legacy clients expecting "tool_call" type
        if message.topic == "edge.tool_call" or "tool_name" in message.payload:
            outbound_msg["type"] = "tool_call"
            outbound_msg["tool_name"] = str(message.payload.get("tool_name", "unknown"))
            outbound_msg["args"] = message.payload.get("args") or message.payload.get(
                "arguments", {}
            )

        success = await self.send_to_device(tenant_id, user_id, device_id, outbound_msg)
        if not success:
            logger.warning("Failed to route %s to disconnected device %s", message.type, device_id)

    async def handle_inbound_message(
        self,
        tenant_id: str,
        user_id: str,
        device_id: str,
        text_data: str,
    ) -> None:
        """Process messages received from an edge device via WebSocket."""
        try:
            data = _json_loads(text_data)
            msg_type = data.get("type")

            if msg_type == "register_capabilities":
                # The device is telling us what local tools it has
                tools = data.get("tools", [])
                metadata = data.get("metadata", {})
                device_tier = data.get("device_tier")
                self.device_capabilities[(tenant_id, user_id, device_id)] = tools
                self.device_metadata[(tenant_id, user_id, device_id)] = metadata

                # Stop existing remote nodes for this device if any
                old_nodes = self.device_nodes.get((tenant_id, user_id, device_id), [])
                for node in old_nodes:
                    await node.stop()

                # Create and start a RemoteToolNode for each capability
                new_nodes = []
                from hbllm.actions.tool_registry import RemoteToolNode

                for tool_name in tools:
                    node = RemoteToolNode(
                        tool_name,
                        tenant_id,
                        user_id,
                        device_id,
                        capability_metadata=metadata,
                        device_tier=device_tier,
                    )
                    if self.bus:
                        await node.start(self.bus)
                    new_nodes.append(node)

                self.device_nodes[(tenant_id, user_id, device_id)] = new_nodes
                logger.info("Device %s registered tools: %s", device_id, tools)

                if self.bus:
                    reg_msg = Message(
                        type=MessageType.EVENT,
                        source_node_id="synapse_gateway",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        topic="device.register",
                        payload={
                            "device_id": device_id,
                            "tenant_id": tenant_id,
                            "user_id": user_id,
                            "device_type": metadata.get("device_type", "mobile"),
                            "capabilities": tools,
                            "metadata": metadata,
                        },
                    )
                    await self.bus.publish("device.register", reg_msg)

                if self.audit_log:
                    self.audit_log.log(
                        action="edge.capability_registered",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        resource=f"device:{device_id}",
                        details={"tools": tools},
                    )

            elif msg_type == "heartbeat":
                # Presence keepalive
                if self.bus:
                    hb_msg = Message(
                        type=MessageType.EVENT,
                        source_node_id=f"edge_{device_id}",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        topic="device.heartbeat",
                        payload={"device_id": device_id, "tenant_id": tenant_id},
                    )
                    await self.bus.publish("device.heartbeat", hb_msg)

                ws = self.active_connections.get((tenant_id, user_id, device_id))
                if ws:
                    import time

                    await ws.send_text(
                        _json_dumps({"type": "heartbeat_ack", "timestamp": time.time()})
                    )

            elif msg_type == "tool_result":
                # The device finished running a tool
                if self.bus:
                    tool_msg = Message(
                        type=MessageType.EVENT,
                        source_node_id=f"edge_{device_id}",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        topic="edge.tool_result",
                        correlation_id=data.get("correlation_id"),
                        payload={
                            "tool_name": data.get("tool_name"),
                            "result": data.get("result"),
                            "error": data.get("error"),
                        },
                    )
                    await self.bus.publish("edge.tool_result", tool_msg)

            elif msg_type in {"bridge_message", "instruction", "task_assignment", "command"}:
                # High-level instruction/assignment from an edge HBLLM instance (topic-allowlisted)
                if self.bus:
                    target_topic = str(data.get("topic", "edge.inbound") or "edge.inbound")
                    _ALLOWED_EDGE_TOPICS = {"edge.inbound", "edge.tool_result", "router.query"}
                    if not (
                        target_topic in _ALLOWED_EDGE_TOPICS or target_topic.startswith("edge.")
                    ):
                        logger.warning(
                            "SynapseGateway blocked disallowed edge topic %r from device %s",
                            target_topic,
                            device_id,
                        )
                        return
                    bridged_msg = Message(
                        type=data.get("msg_type", MessageType.INSTRUCTION),
                        source_node_id=f"edge_{device_id}",
                        tenant_id=tenant_id,
                        user_id=user_id,
                        device_id=device_id,
                        topic=target_topic,
                        correlation_id=data.get("correlation_id"),
                        payload=data.get("payload", {}),
                    )
                    await self.bus.publish(target_topic, bridged_msg)
            else:
                logger.debug("Unknown message type from edge device %s: %s", device_id, msg_type)

        except _JSONDecodeError:
            logger.warning("Invalid JSON from device %s: %s", device_id, text_data[:200])
        except Exception as e:
            logger.error("Error handling edge message from %s: %s", device_id, e)

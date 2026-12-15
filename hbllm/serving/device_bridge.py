"""
Device Bridge — cross-device session continuity and presence tracking.

Enables seamless conversation handoff between devices:
    - Start a conversation on your phone, continue on your laptop
    - Receive push notifications on the nearest active device
    - Automatic presence detection via heartbeat

Architecture:
    1. Each client device registers with a unique device_id and capabilities
    2. Devices send periodic heartbeats to maintain presence
    3. When a session migrates, context is transferred to the new device
    4. Notifications route to the most appropriate active device
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from hbllm.network.messages import Message, MessageType

logger = logging.getLogger(__name__)


@dataclass
class DeviceInfo:
    """Registered device with capabilities and presence state."""

    device_id: str
    tenant_id: str
    device_type: str = "unknown"  # "mobile", "desktop", "speaker", "browser"
    capabilities: list[str] = field(default_factory=list)  # ["audio", "display", "keyboard"]
    last_heartbeat: float = field(default_factory=time.time)
    is_active: bool = True
    current_session_id: str | None = None
    push_token: str | None = None  # FCM/APNs token for push notifications
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def age_seconds(self) -> float:
        return time.time() - self.last_heartbeat

    @property
    def is_stale(self) -> bool:
        """Device is considered stale after 5 minutes without heartbeat."""
        return self.age_seconds > 300

    @property
    def modalities(self) -> list[str]:
        """Infers sensory modality capabilities for SGE grounding."""
        mods: list[str] = []
        caps = {c.lower() for c in self.capabilities}
        if "audio" in caps or "microphone" in caps or self.device_type == "speaker":
            mods.append("audio")
        if "display" in caps or "camera" in caps:
            mods.append("vision")
        if (
            "keyboard" in caps
            or "text" in caps
            or self.device_type in ("desktop", "mobile", "browser")
        ):
            mods.append("text")
        if "kinesthetic" in caps or "imu" in caps or "touch" in caps:
            mods.append("kinesthetic")
        if not mods:
            mods.append("environmental_sensor")
        return mods


@dataclass
class SessionHandoff:
    """Record of a session migrating between devices."""

    session_id: str
    from_device: str
    to_device: str
    timestamp: float = field(default_factory=time.time)
    context_transferred: bool = False


class DeviceBridge:
    """
    Manages cross-device session continuity and presence tracking.

    Usage:
        bridge = DeviceBridge(bus=message_bus)
        await bridge.start()
        bridge.register_device(DeviceInfo(device_id="phone-1", tenant_id="user1", ...))
    """

    HEARTBEAT_TIMEOUT_S = 300.0  # 5 minutes
    PRESENCE_CHECK_INTERVAL_S = 60.0

    def __init__(self, bus: Any | None = None) -> None:
        self.bus = bus
        self._scoped_devices: dict[tuple[str, str], DeviceInfo] = {}
        self._devices: dict[str, DeviceInfo] = {}  # unambiguous compatibility view
        self._tenant_devices: dict[str, set[str]] = {}  # tenant_id → {device_ids}
        self._subscriptions: list[Any] = []
        self._handoff_log: deque[SessionHandoff] = deque(maxlen=1000)
        self._running = False
        self._presence_task: asyncio.Task[Any] | None = None

    async def start(self) -> None:
        """Start the device bridge."""
        self._running = True
        self._presence_task = asyncio.create_task(self._presence_loop())

        if self.bus:
            self._subscriptions = [
                await self.bus.subscribe("device.register", self._on_device_register),
                await self.bus.subscribe("device.heartbeat", self._on_heartbeat),
                await self.bus.subscribe("device.handoff", self._on_handoff_request),
                await self.bus.subscribe("device.unregister", self._on_device_unregister),
            ]

        logger.info("DeviceBridge started")

    async def stop(self) -> None:
        """Stop the device bridge."""
        self._running = False
        if self._presence_task:
            self._presence_task.cancel()
            try:
                await self._presence_task
            except asyncio.CancelledError:
                pass
        if self.bus and hasattr(self.bus, "unsubscribe"):
            for sub in self._subscriptions:
                try:
                    await self.bus.unsubscribe(sub)
                except Exception as exc:
                    logger.debug("DeviceBridge unsubscribe failed during stop: %s", exc)
        self._subscriptions.clear()
        logger.info("DeviceBridge stopped (%d devices tracked)", len(self._scoped_devices))

    def _sync_unambiguous_view(self, device_id: str) -> None:
        """Keep legacy bare-ID map populated ONLY when a single tenant owns device_id."""
        owners = [dev for (_, did), dev in self._scoped_devices.items() if did == device_id]
        if len(owners) == 1:
            self._devices[device_id] = owners[0]
        else:
            self._devices.pop(device_id, None)

    def _resolve_device(self, device_id: str, tenant_id: str | None = None) -> DeviceInfo | None:
        if not device_id or not device_id.strip():
            return None
        if tenant_id is not None:
            cleaned_tenant = tenant_id.strip()
            if not cleaned_tenant:
                return None
            return self._scoped_devices.get((cleaned_tenant, device_id))
        matches = [dev for (_, did), dev in self._scoped_devices.items() if did == device_id]
        return matches[0] if len(matches) == 1 else None

    # ── Device Management ────────────────────────────────────────────────

    def register_device(self, device: DeviceInfo) -> None:
        """Register a new device or update an existing one within its tenant scope."""
        did = device.device_id.strip() if isinstance(device.device_id, str) else ""
        tid = device.tenant_id.strip() if isinstance(device.tenant_id, str) else ""
        if not did or not tid:
            raise ValueError("DeviceInfo requires non-empty device_id and tenant_id")

        self._scoped_devices[(tid, did)] = device
        self._tenant_devices.setdefault(tid, set()).add(did)
        self._sync_unambiguous_view(did)

        logger.info(
            "Device registered: %s (type=%s, tenant=%s, caps=%s)",
            did,
            device.device_type,
            tid,
            device.capabilities,
        )

    def unregister_device(self, device_id: str, *, tenant_id: str | None = None) -> bool:
        """Remove a device from tracking within an authorized tenant scope."""
        device = self._resolve_device(device_id, tenant_id)
        if device is None:
            return False
        self._scoped_devices.pop((device.tenant_id, device_id), None)
        tset = self._tenant_devices.get(device.tenant_id)
        if tset is not None:
            tset.discard(device_id)
            if not tset:
                self._tenant_devices.pop(device.tenant_id, None)
        self._sync_unambiguous_view(device_id)
        return True

    def heartbeat(self, device_id: str, *, tenant_id: str | None = None) -> bool:
        """Update device presence."""
        device = self._resolve_device(device_id, tenant_id)
        if device is None:
            return False
        device.last_heartbeat = time.time()
        device.is_active = True
        return True

    # ── Session Handoff ──────────────────────────────────────────────────

    async def handoff_session(
        self,
        session_id: str,
        from_device: str,
        to_device: str,
        *,
        tenant_id: str | None = None,
    ) -> bool:
        """Transfer an active bound session between same-tenant active devices."""
        if not session_id or not session_id.strip() or from_device == to_device:
            return False
        from_dev = self._resolve_device(from_device, tenant_id)
        to_dev = self._resolve_device(to_device, tenant_id)

        if not from_dev or not to_dev:
            logger.warning("Handoff failed: device not found (%s → %s)", from_device, to_device)
            return False

        if from_dev.tenant_id != to_dev.tenant_id:
            logger.warning("Handoff denied: cross-tenant handoff not allowed")
            return False
        if not from_dev.is_active or not to_dev.is_active:
            logger.warning("Handoff denied: inactive device (%s → %s)", from_device, to_device)
            return False
        if from_dev.current_session_id != session_id:
            logger.warning(
                "Handoff denied: unbound or mismatched session %r on %s (active=%r)",
                session_id,
                from_device,
                from_dev.current_session_id,
            )
            return False

        # Notify devices first; abort state transfer if bus rejects or fails delivery
        if self.bus:
            handoff_msg = Message(
                type=MessageType.EVENT,
                source_node_id="device_bridge",
                tenant_id=from_dev.tenant_id,
                session_id=session_id,
                topic="device.handoff.complete",
                payload={
                    "tenant_id": from_dev.tenant_id,
                    "session_id": session_id,
                    "from_device": from_device,
                    "to_device": to_device,
                    "to_device_type": to_dev.device_type,
                    "to_device_capabilities": to_dev.capabilities,
                },
            )
            try:
                if hasattr(self.bus, "_publish_admitted"):
                    admitted = await self.bus._publish_admitted(
                        "device.handoff.complete", handoff_msg
                    )
                    if admitted is None:
                        return False
                else:
                    ack = await self.bus.publish("device.handoff.complete", handoff_msg)
                    if ack is False:
                        return False
            except Exception as exc:
                logger.error("Handoff aborted due to bus delivery failure: %s", exc)
                return False

        from_dev.current_session_id = None
        to_dev.current_session_id = session_id

        handoff = SessionHandoff(
            session_id=session_id,
            from_device=from_device,
            to_device=to_device,
            context_transferred=True,
        )
        self._handoff_log.append(handoff)

        logger.info(
            "Session %s handed off: %s (%s) → %s (%s)",
            session_id,
            from_device,
            from_dev.device_type,
            to_device,
            to_dev.device_type,
        )
        return True

    # ── Device Selection ─────────────────────────────────────────────────

    def get_best_device(
        self,
        tenant_id: str,
        required_capabilities: list[str] | None = None,
    ) -> DeviceInfo | None:
        """Select the best active device for a tenant."""
        active = self.get_active_devices(tenant_id)
        if not active:
            return None

        if required_capabilities:
            active = [
                d for d in active if all(cap in d.capabilities for cap in required_capabilities)
            ]
            if not active:
                return None

        active.sort(key=lambda d: d.last_heartbeat, reverse=True)
        return active[0]

    def get_active_devices(self, tenant_id: str) -> list[DeviceInfo]:
        """Get all active devices owned strictly by *tenant_id*."""
        device_ids = self._tenant_devices.get(tenant_id, set())
        out: list[DeviceInfo] = []
        for did in device_ids:
            dev = self._scoped_devices.get((tenant_id, did))
            if dev is not None and dev.is_active and dev.tenant_id == tenant_id:
                out.append(dev)
        return out

    def get_device_modalities(self, device_id: str, *, tenant_id: str | None = None) -> list[str]:
        """Retrieve inferred sensory modalities for a device for SGE grounding."""
        device = self._resolve_device(device_id, tenant_id)
        if not device:
            return []
        return device.modalities

    # ── Bus Event Handlers ───────────────────────────────────────────────

    async def _on_device_register(self, msg: Message) -> None:
        payload = msg.payload if isinstance(msg.payload, dict) else {}
        msg_tenant = msg.tenant_id.strip() if isinstance(msg.tenant_id, str) else ""
        payload_tenant = str(payload.get("tenant_id", "") or "").strip()
        resolved_tenant = (
            msg_tenant
            if (msg_tenant and msg_tenant != "default")
            else (payload_tenant or msg_tenant or "default")
        )
        device = DeviceInfo(
            device_id=str(payload.get("device_id", "") or ""),
            tenant_id=resolved_tenant,
            device_type=str(payload.get("device_type", "unknown") or "unknown"),
            capabilities=list(payload.get("capabilities", []) or []),
            current_session_id=payload.get("current_session_id"),
            push_token=payload.get("push_token"),
            metadata=dict(payload.get("metadata", {}) or {}),
        )
        if device.device_id.strip():
            self.register_device(device)

    async def _on_heartbeat(self, msg: Message) -> None:
        payload = msg.payload if isinstance(msg.payload, dict) else {}
        device_id = str(payload.get("device_id", "") or "")
        msg_tenant = (
            msg.tenant_id.strip()
            if isinstance(msg.tenant_id, str) and msg.tenant_id.strip()
            else None
        )
        if device_id:
            self.heartbeat(device_id, tenant_id=msg_tenant)

    async def _on_handoff_request(self, msg: Message) -> None:
        payload = msg.payload if isinstance(msg.payload, dict) else {}
        msg_tenant = (
            msg.tenant_id.strip()
            if isinstance(msg.tenant_id, str) and msg.tenant_id.strip()
            else None
        )
        await self.handoff_session(
            session_id=str(payload.get("session_id", "") or ""),
            from_device=str(payload.get("from_device", "") or ""),
            to_device=str(payload.get("to_device", "") or ""),
            tenant_id=msg_tenant,
        )

    async def _on_device_unregister(self, msg: Message) -> None:
        payload = msg.payload if isinstance(msg.payload, dict) else {}
        device_id = str(payload.get("device_id", "") or "")
        msg_tenant = (
            msg.tenant_id.strip()
            if isinstance(msg.tenant_id, str) and msg.tenant_id.strip()
            else None
        )
        if device_id:
            self.unregister_device(device_id, tenant_id=msg_tenant)

    # ── Presence Loop ────────────────────────────────────────────────────

    async def _presence_loop(self) -> None:
        """Periodically check device presence and mark stale devices."""
        while self._running:
            try:
                await asyncio.sleep(self.PRESENCE_CHECK_INTERVAL_S)

                stale_devices: list[DeviceInfo] = []
                for device in list(self._scoped_devices.values()):
                    if device.is_stale and device.is_active:
                        device.is_active = False
                        stale_devices.append(device)

                if stale_devices:
                    logger.info("Devices went inactive: %s", [d.device_id for d in stale_devices])

                    if self.bus:
                        for device in stale_devices:
                            await self.bus.publish(
                                "device.inactive",
                                Message(
                                    type=MessageType.EVENT,
                                    source_node_id="device_bridge",
                                    tenant_id=device.tenant_id,
                                    topic="device.inactive",
                                    payload={
                                        "device_id": device.device_id,
                                        "tenant_id": device.tenant_id,
                                    },
                                ),
                            )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Presence loop error: %s", e)

    # ── Stats ────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        return {
            "total_devices": len(self._scoped_devices),
            "active_devices": sum(1 for d in self._scoped_devices.values() if d.is_active),
            "tenants": len(self._tenant_devices),
            "handoffs": len(self._handoff_log),
        }

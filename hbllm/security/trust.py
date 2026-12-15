from __future__ import annotations

import hmac
import logging
import time
from collections import OrderedDict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hbllm.network.bus import MessageBus
    from hbllm.network.messages import Message
    from hbllm.network.registry import ServiceRegistry

logger = logging.getLogger(__name__)


class TrustInterceptor:
    """
    MessageBus interceptor that enforces the Trust Model.
    Verifies signatures, prevents replay attacks, checks revocation,
    and forwards malicious/invalid messages to the DLQ.
    """

    def __init__(
        self,
        registry: ServiceRegistry,
        bus: MessageBus | None = None,
        *,
        trusted_local_sources: frozenset[str] = frozenset(),
        local_bus_secret: str | None = None,
        allow_unsigned_registered: bool = False,
        unsafe_allow_unauthenticated_local: bool = False,
    ):
        self.registry = registry
        self.bus = bus
        self._trusted_local_sources = frozenset(trusted_local_sources)
        if (
            self._trusted_local_sources
            and local_bus_secret is None
            and not unsafe_allow_unauthenticated_local
        ):
            raise ValueError(
                "trusted_local_sources requires local_bus_secret unless "
                "unsafe_allow_unauthenticated_local=True"
            )
        self._local_bus_secret = local_bus_secret
        self._allow_unsigned_registered = allow_unsigned_registered
        self._seen_messages: OrderedDict[str, float] = OrderedDict()
        self._max_seen = 10000

    async def __call__(self, message: Message) -> Message | None:
        """
        Intercepts message and verifies trust.
        Always strips caller-supplied clearance first and only stamps it after verification.
        """
        message.is_security_cleared = False
        source = message.source_node_id

        # 1. Replay Protection applies to ALL messages (no source bypass)
        if message.id in self._seen_messages:
            logger.warning(
                "[TrustInterceptor] Replay attack detected! Dropping message %s", message.id
            )
            await self._send_to_dlq(message, "replay_attack")
            return None

        self._seen_messages[message.id] = time.time()
        if len(self._seen_messages) > self._max_seen:
            self._seen_messages.popitem(last=False)

        # 2. Revocation Check applies to ALL messages
        if await self.registry.is_revoked(source):
            logger.warning(
                "[TrustInterceptor] Message from revoked node! Dropping message %s", message.id
            )
            await self._send_to_dlq(message, "node_revoked")
            return None

        # 3. Explicitly authorized local-process system sources (must match pinned
        # allowlist and local bus secret when configured; never bare source strings).
        if source in self._trusted_local_sources:
            if self._local_bus_secret is not None:
                provided = (
                    str(message.headers.get("x-hbllm-local-secret", ""))
                    if getattr(message, "headers", None)
                    else ""
                )
                if provided and hmac.compare_digest(provided, self._local_bus_secret):
                    message.is_security_cleared = True
                    return message
                logger.warning(
                    "[TrustInterceptor] Local source '%s' missing valid bus secret; dropping %s",
                    source,
                    message.id,
                )
                await self._send_to_dlq(message, "invalid_local_secret")
                return None
            message.is_security_cleared = True
            return message

        # 4. Exact registered node without signature (only if explicitly permitted for internal bus)
        if (
            self._allow_unsigned_registered
            and source in self.registry._nodes
            and not message.signature
        ):
            message.is_security_cleared = True
            return message

        # 5. Cryptographic Signature Verification (fail-closed)
        is_valid = await self.registry.verify_message(message)
        if not is_valid:
            logger.warning(
                "[TrustInterceptor] Untrusted message detected! Dropping message %s from node '%s'",
                message.id,
                source,
            )
            await self._send_to_dlq(message, "invalid_signature")
            return None

        message.is_security_cleared = True
        return message

    async def _send_to_dlq(self, message: Message, reason: str) -> None:
        """Forward untrusted message to the Dead Letter Queue."""
        if not self.bus:
            return

        if hasattr(self.bus, "_route_to_dlq"):
            await self.bus._route_to_dlq(message, reason)

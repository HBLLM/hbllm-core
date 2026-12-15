"""
Fallback Chain — routes to alternative nodes when primary is unavailable.

Each capability has an ordered list of nodes to try. If the primary is down
(circuit open), the next node in the chain handles the request with a
degraded-mode disclaimer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from hbllm.network.circuit_breaker import CircuitBreakerRegistry, CircuitState
from hbllm.network.registry import ServiceRegistry

logger = logging.getLogger(__name__)


@dataclass
class FallbackResult:
    """Result of a fallback chain resolution."""

    target_node_id: str
    is_fallback: bool  # True if not the primary node
    primary_node_id: str | None  # The preferred node (if different from target)
    degraded_message: str | None  # Warning message for the user
    chain_position: int  # 0 = primary, 1+ = fallback


@dataclass
class FallbackChainConfig:
    """Configuration for a single fallback chain."""

    capability: str
    chain: list[str]  # Ordered list of node capabilities to try
    degraded_messages: dict[str, str] = field(default_factory=dict)


class FallbackManager:
    """
    Manages fallback chains for graceful degradation.

    When a node is unavailable (circuit open or not registered),
    resolves to the next available node in the fallback chain.
    """

    def __init__(
        self,
        registry: ServiceRegistry,
        circuit_breakers: CircuitBreakerRegistry,
    ):
        self._registry = registry
        self._circuit_breakers = circuit_breakers
        self._chains: dict[str, FallbackChainConfig] = {}

        # Default degraded messages
        self._default_messages: dict[str, str] = {
            "coding": "⚠️ Code module offline — General may have reduced accuracy for code",
            "math": "⚠️ Math specialist offline — using general reasoning",
            "science": "⚠️ Science module offline — using general knowledge",
            "creative": "⚠️ Creative module offline — using general capabilities",
            "general": "⚠️ Running in minimal mode — limited capabilities",
        }

    def register_chain(
        self,
        capability: str,
        chain: list[str],
        degraded_messages: dict[str, str] | None = None,
    ) -> None:
        """Register a fallback chain for a capability."""
        clean_chain = list(chain)
        if not clean_chain:
            raise ValueError(f"Fallback chain for '{capability}' cannot be empty")
        self._chains[capability] = FallbackChainConfig(
            capability=capability,
            chain=clean_chain,
            degraded_messages=dict(degraded_messages or {}),
        )
        logger.info("Registered fallback chain for '%s': %s", capability, clean_chain)

    def _is_breaker_admissible(self, node_id: str, *, consume_probe: bool) -> bool:
        breaker = self._circuit_breakers.get(node_id)
        if consume_probe:
            return breaker.can_execute()
        return breaker.state != CircuitState.OPEN

    async def _resolve_internal(
        self, capability: str, *, consume_probe: bool
    ) -> FallbackResult | None:
        chain_config = self._chains.get(capability)
        if not chain_config:
            # No chain configured — enforce same circuit-breaker admission across healthy nodes
            nodes = await self._registry.discover(capability=capability, healthy_only=True)
            primary_id = nodes[0].node_id if nodes else None
            for idx, node_info in enumerate(nodes):
                if not self._is_breaker_admissible(node_info.node_id, consume_probe=consume_probe):
                    continue
                is_fb = idx > 0
                return FallbackResult(
                    target_node_id=node_info.node_id,
                    is_fallback=is_fb,
                    primary_node_id=primary_id if is_fb else None,
                    degraded_message=(
                        f"⚠️ Primary {capability} node unavailable — using alternate node"
                        if is_fb
                        else None
                    ),
                    chain_position=idx,
                )
            return None

        primary_node_id: str | None = None
        for position, cap in enumerate(chain_config.chain):
            nodes = await self._registry.discover(capability=cap, healthy_only=True)
            if position == 0 and nodes and primary_node_id is None:
                primary_node_id = nodes[0].node_id

            for node_info in nodes:
                if not self._is_breaker_admissible(node_info.node_id, consume_probe=consume_probe):
                    continue

                is_fallback = position > 0
                degraded_msg = None
                if is_fallback:
                    degraded_msg = (
                        chain_config.degraded_messages.get(capability)
                        or self._default_messages.get(capability)
                        or f"⚠️ {capability} module offline — using {cap} as fallback"
                    )

                return FallbackResult(
                    target_node_id=node_info.node_id,
                    is_fallback=is_fallback,
                    primary_node_id=primary_node_id if is_fallback else node_info.node_id,
                    degraded_message=degraded_msg,
                    chain_position=position,
                )

        logger.warning("No available node found in fallback chain for '%s'", capability)
        return None

    async def resolve(self, capability: str) -> FallbackResult | None:
        """Resolve a capability to an available node while enforcing circuit breakers."""
        return await self._resolve_internal(capability, consume_probe=True)

    async def get_system_status(self) -> dict[str, dict[str, str]]:
        """Inspect capability and fallback status without mutating circuit probe budgets."""
        status: dict[str, dict[str, str]] = {}

        for capability in self._chains:
            result = await self._resolve_internal(capability, consume_probe=False)
            if result is None:
                status[capability] = {
                    "status": "offline",
                    "active_node": "none",
                    "message": f"❌ {capability} — no available nodes",
                }
            elif result.is_fallback:
                status[capability] = {
                    "status": "degraded",
                    "active_node": result.target_node_id,
                    "message": result.degraded_message or "Running on fallback",
                }
            else:
                status[capability] = {
                    "status": "healthy",
                    "active_node": result.target_node_id,
                    "message": f"✅ {capability} — operating normally",
                }

        return status

"""Home Assistant REST/MQTT bridge, ADR 009 governance & smart-home JARVIS plugin."""

from __future__ import annotations

from plugins.hbllm_home_assistant.bridge import (
    HAHttpTransport,
    HomeActionOutcome,
    HomeAssistantBridge,
    HomeAssistantConfig,
    HomeAssistantPlugin,
    HomeSyncOutcome,
)
from plugins.hbllm_home_assistant.conversation import (
    ConversationReply,
    HomeConversationPlugin,
)
from plugins.hbllm_home_assistant.home_pack import (
    HOME_DOMAIN_CAPABILITY_MAP,
    HomeBootstrapResult,
    admin_role_seed_pack,
    bootstrap_home_assistant,
    capability_for_ha_service,
    learn_home_routine,
    resident_role_seed_pack,
)

__plugin__ = {
    "name": "hbllm_home_assistant",
    "version": "0.1.0",
    "description": (
        "Governed Home Assistant & MQTT device bridge, manual/telemetry verification, "
        "bottom-up routine learning, and en/si/ta + optional read-only casual conversation."
    ),
}

__all__ = [
    "HOME_DOMAIN_CAPABILITY_MAP",
    "ConversationReply",
    "HAHttpTransport",
    "HomeActionOutcome",
    "HomeAssistantBridge",
    "HomeAssistantConfig",
    "HomeAssistantPlugin",
    "HomeBootstrapResult",
    "HomeConversationPlugin",
    "HomeSyncOutcome",
    "__plugin__",
    "admin_role_seed_pack",
    "bootstrap_home_assistant",
    "capability_for_ha_service",
    "learn_home_routine",
    "resident_role_seed_pack",
]

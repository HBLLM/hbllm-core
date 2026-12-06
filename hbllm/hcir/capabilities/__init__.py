"""HCIR Capabilities — Domain capability backends and executors for the Cognitive OS."""

from __future__ import annotations

from hbllm.hcir.capabilities.agent_capabilities import (
    AGENT_CAPABILITIES,
    AGENT_MANIFESTS,
    AgentCapabilityExecutor,
)
from hbllm.hcir.capabilities.planning_capabilities import (
    PLANNING_MANIFESTS,
    PlanningCapabilityExecutor,
    execute_planning_capability,
)
from hbllm.hcir.capabilities.process_execution import (
    SANDBOXED_WORKSPACE_CAPABILITIES,
    SandboxedProcessToolExecutor,
    register_sandboxed_process_tools,
)
from hbllm.hcir.capabilities.routing_capabilities import (
    ROUTING_MANIFESTS,
    RoutingCapabilityExecutor,
    execute_routing_capability,
)
from hbllm.hcir.capabilities.web_capabilities import (
    WEB_CAPABILITIES,
    WebCapabilityExecutor,
    is_safe_url,
)
from hbllm.hcir.capabilities.world_capabilities import (
    WORLD_MANIFESTS,
    WorldKernelCapabilityExecutor,
    execute_world_capability,
)

__all__ = [
    # Agents
    "AGENT_CAPABILITIES",
    "AGENT_MANIFESTS",
    "AgentCapabilityExecutor",
    # World
    "WORLD_MANIFESTS",
    "WorldKernelCapabilityExecutor",
    "execute_world_capability",
    # Planning
    "PLANNING_MANIFESTS",
    "PlanningCapabilityExecutor",
    "execute_planning_capability",
    # Sandboxed Workspace Execution
    "SANDBOXED_WORKSPACE_CAPABILITIES",
    "SandboxedProcessToolExecutor",
    "register_sandboxed_process_tools",
    # Routing & Execution
    "ROUTING_MANIFESTS",
    "RoutingCapabilityExecutor",
    "execute_routing_capability",
    # Web
    "WEB_CAPABILITIES",
    "WebCapabilityExecutor",
    "is_safe_url",
]

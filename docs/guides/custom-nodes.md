---
title: "Custom Nodes — Extending the Brain"
description: "Step-by-step guide to creating custom cognitive nodes for HBLLM's async message bus architecture."
---

# Writing Custom Nodes

!!! info "Core Cognition Uses `KernelEventBus` — Not `MessageBus` Nodes"
    Pure-HCIR core modules communicate via `TransactionOperation` commits and `KernelEventBus` (`hbllm.hcir.kernel.event_bus`). Subclass `hbllm.network.node.Node` (or use the [Plugin SDK](plugins.md)) for outer **perception adapters**, **edge bridges**, and **external plugins** connected to `MessageBus`.

Any outer capability — sensors, device adapters, external APIs — can be added as a **Node**.

## Node Anatomy

Every node inherits from `hbllm.network.node.Node` and communicates via the message bus:

```python
from hbllm.network.node import Node, NodeType
from hbllm.network.messages import Message, MessageType


class WeatherNode(Node):
    """Fetches weather data and publishes to the cognitive stream."""

    def __init__(self, api_key: str):
        super().__init__(
            node_id="weather-sensor",
            node_type=NodeType.DETECTOR,
            capabilities=["weather", "temperature", "forecast"],
        )
        self.api_key = api_key

    async def on_start(self) -> None:
        """Called when the node joins the bus. Set up subscriptions."""
        await self.bus.subscribe("query.weather", self._on_weather_query)

    async def on_stop(self) -> None:
        """Called when the node is stopping. Clean up resources."""
        pass

    async def handle_message(self, message: Message) -> Message | None:
        """Handle an incoming message."""
        if message.type == MessageType.QUERY:
            return await self._process_query(message)
        return None

    async def _on_weather_query(self, topic: str, message: Message):
        """Respond to weather queries from the bus."""
        city = message.payload.get("city", "London")
        weather = await self._fetch_weather(city)

        # Create a correlated response
        response = message.create_response(payload=weather)
        await self.publish("response.weather", response)
```

## Node Types

| Constant | Value | Examples |
|---|---|---|
| `NodeType.ROUTER` | `router` | Routing adapters |
| `NodeType.CORE` | `core` | Outer serving / bridge coordinator nodes |
| `NodeType.DOMAIN_MODULE` | `domain_module` | Specialized plugin domain adapters |
| `NodeType.MEMORY` | `memory` | External memory / plugin bridges |
| `NodeType.PLANNER` | `planner` | External planning adapters |
| `NodeType.LEARNER` | `learner` | Role / curriculum training adapters |
| `NodeType.DETECTOR` | `detector` | Telemetry / threshold sensors |
| `NodeType.SPAWNER` | `spawner` | Dynamic worker launchers |
| `NodeType.META` | `meta` | Telemetry & diagnostic collectors |
| `NodeType.PERCEPTION` | `perception` | `VisionNode`, `AudioInputNode`, `AudioOutputNode`, `SpeakerIDNode`, `LocationAdapterNode` |

## Registering Your Node

There are two primary ways to register your custom node.

### 1. Via `InProcessBus` (Legacy MessageBus Nodes)

Attach your node directly to a running `InProcessBus`:

```python
from hbllm.network.bus import InProcessBus

bus = InProcessBus()
await bus.start()

weather = WeatherNode(api_key="your-key")
await weather.start(bus)
```

### 2. Via the Dynamic Plugin Registry

For production environments, you can automatically load your Custom Node by dropping it into the `plugins/` directory. 

While you can still use the legacy `async def register()` hook (see below), we recommend using the `HBLLMPlugin` SDK for most use cases:

```python
# plugins/my_weather/__init__.py
from hbllm.plugin.sdk import HBLLMPlugin, subscribe
from my_weather import WeatherNode


class WeatherPlugin(HBLLMPlugin):
    @subscribe("query.weather")
    async def on_query(self, message):
        # ... handle weather logic ...
        pass
```

#### Legacy Registration Hook
If you need manual control over the registration process, you can use a `register` function:

```python
async def register(bus, registry, app):
    node = WeatherNode(api_key="your-key")
    await node.start(bus)
    return node
```

You can view installed plugins natively via the CLI using `hbllm plugin list`.

## Best Practices

!!! tip "Keep Nodes Focused"
    Each node should do **one thing well**. If your node is growing complex, split it into multiple nodes that communicate via the bus.

!!! warning "Never Call Nodes Directly"
    Nodes must communicate **only** through published messages. Direct function calls break the architecture's decoupling guarantees.

!!! info "Use Correlation IDs"
    When responding to a query, always set `correlation_id` to link the response back to the original request.

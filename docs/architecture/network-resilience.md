---
title: "Network Resilience — Load Balancing, Circuit Breakers & Fault Tolerance"
description: "Architecture deep-dive into HBLLM's outer network resilience layer — load balancing strategies, circuit breakers, cluster configuration, and distributed tracing."
---

# Network Resilience

Beyond `InProcessBus` and `RedisBus`, `hbllm.network` provides resilience primitives for outer serving, edge, and plugin topologies.

---

## Module Index

| File | Class | Purpose |
|---|---|---|
| `load_balancer.py` | `LoadBalancer` | Distribute requests across healthy nodes (round-robin, least-loaded, capability-match) |
| `fallback.py` | Fallback chain | Graceful failover when primary provider/node is unavailable |
| `health.py` | Health monitoring | Node health checks and status aggregation |
| `circuit_breaker.py` | `CircuitBreakerRegistry` | Per-node circuit breakers with half-open recovery |
| `cognition_router.py` | `CognitionRouter` | Routing based on complexity and node availability |
| `cluster_config.py` | `ClusterConfig` | Multi-node cluster topology configuration |
| `metrics.py` | Network metrics | Bus throughput, latency histograms, node activation counters |
| `tracing.py` | Distributed tracing | OpenTelemetry spans for cross-node message flows |
| `serialization.py` | Message serialization | JSON + msgpack codecs for bus messages |
| `plugin_manager.py` | Plugin system | Dynamic plugin/node loading and lifecycle management |

---

## Load Balancer

**Module:** `hbllm.network.load_balancer.LoadBalancer`

Distributes requests across multiple nodes providing the same capability. Integrates with `ServiceRegistry` for discovery and `CircuitBreakerRegistry` to skip unhealthy nodes.

### Strategies

| Strategy | Algorithm | Best For |
|---|---|---|
| `round_robin` | Cycle through healthy nodes | Even distribution, stateless |
| `least_loaded` | Weighted score: latency × 0.3 + health × 0.7 | Heterogeneous hardware |
| `capability_match` | Prefer exact capability match, fallback to round-robin | Specialized nodes |

### Usage

```python
from hbllm.network.load_balancer import LoadBalancer

lb = LoadBalancer(
    registry=registry,
    circuit_breakers=breaker_registry,
    strategy="least_loaded",
)

# Select best node for a capability
node = await lb.select("reasoning")
if node:
    await bus.publish(f"node.{node.node_id}", message)
```

---

## Cluster Configuration

**Module:** `hbllm.network.cluster_config.ClusterConfig`

Pydantic model for multi-node cluster topology, configurable via environment variables or YAML (`hbllm.yaml.example`):

```yaml
cluster:
  node_id: "node-1"
  role: "primary"           # primary | worker | observer
  bus_type: "redis"         # inprocess | redis | durable
  redis_url: "redis://localhost:6379"
  redis_hmac_key: "secret"
  heartbeat_interval_s: 10
  discovery_method: "static"  # static | dns | consul
```

---

## Additional Modules

### Cognition Router

Intelligently routes queries based on complexity analysis, available node health, and historical performance data.

### Distributed Tracing

OpenTelemetry instrumentation (`OTEL_ENABLED=1`) and metrics for cross-node message flows live in `hbllm.network.tracing` (with ASGI/HTTP tracing via `hbllm.observability.middleware.TracingMiddleware`):

```python
from hbllm.network.tracing import BusMetrics, trace_span

metrics = BusMetrics()
with trace_span("bus.dispatch", attributes={"topic": "query.route"}):
    metrics.record_publish("query.route")
```

### Plugin Manager

Dynamic node loading and lifecycle management for extending the brain at runtime without restarting.

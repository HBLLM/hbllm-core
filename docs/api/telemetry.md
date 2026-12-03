---
title: "API Reference — Observability & Telemetry"
description: "API reference for KernelTelemetry, ReplayDebugger, CognitiveTelemetry, MetricsCollector, TracingMiddleware, and OpenTelemetry tracing helpers."
---

# Observability & Telemetry API

The **Observability Subsystem** provides microsecond latency tracking, deterministic instruction replay, distributed tracing, and Prometheus metrics export.

**Packages:** `hbllm.observability`, `hbllm.hcir.kernel.telemetry`, `hbllm.hcir.replay_debugger`, `hbllm.network.metrics`

---

## Subsystem Index

| Class / Function | Module | Role |
|---|---|---|
| `KernelTelemetry` | `hbllm.hcir.kernel.telemetry` | Kernel verification, transaction latency, and tier-health metrics |
| `ReplayDebugger` | `hbllm.hcir.replay_debugger` | Step-by-step deterministic replay over HCIR `InstructionStream`s with breakpoints |
| `MetricsCollector` | `hbllm.network.metrics` | Prometheus-compatible pipeline, latency, and SNN spike/potential ring buffers |
| `init_tracing` / `get_tracer` / `trace_span` | `hbllm.observability.tracing` | OpenTelemetry-compatible distributed trace span helpers |
| `TracingMiddleware` | `hbllm.observability.middleware` | HTTP request telemetry and trace instrumentation |

---

## `KernelTelemetry` & `ReplayDebugger`

```python
from hbllm.hcir.kernel.telemetry import KernelTelemetry
from hbllm.hcir.replay_debugger import ReplayDebugger
```

---

## `MetricsCollector` (`hbllm.network.metrics`)

```python
from hbllm.network.metrics import MetricsCollector

collector = MetricsCollector.get_instance()
collector.record_snn_potential("neuron_0", 0.42)
```

---

## Distributed Tracing (`hbllm.observability.tracing`)

**Module:** `hbllm.observability.tracing`

```python
from hbllm.observability.tracing import get_tracer, init_tracing, trace_span

init_tracing(service_name="hbllm-core")
tracer = get_tracer("hbllm-core")

with trace_span("cognitive_cycle", attributes={"tenant.id": "acme-corp"}) as span:
    span.set_attribute("snn.spikes", 142)
```

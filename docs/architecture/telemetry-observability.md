# Telemetry & Observability Architecture

> [!NOTE]
> For the formal design decisions, see **[ADR 002: Operational Architecture](../adr/0002-operational-architecture-and-governance.md)**.

## Overview

HBLLM implements a first-class observability subsystem that captures the full decision context of every cognitive event — not just *what* happened, but *why*.

The telemetry layer is **strictly observational**: it has no influence on cognitive states or decisions.

## Architecture

```mermaid
graph TB
    subgraph COGNITIVE["🧠 Cognitive Core (hbllm.hcir)"]
        ER["ExecutiveRuntime"]
        PIPE["CorticalPipeline (5 Stages)"]
        VM["HCIRInterpreter (ISA v2)"]
    end

    subgraph TELEMETRY["📊 Observability & Replay Layer"]
        KT["KernelTelemetry<br/>Verification & tier probes"]
        RD["ReplayDebugger<br/>Deterministic instruction replay"]
        MC["MetricsCollector & Tracing<br/>hbllm.network.metrics / hbllm.observability"]
    end

    ER --> KT
    PIPE --> KT
    VM --> RD
    KT --> MC
```

## Components

### 1. Kernel Telemetry & Serving Cognitive Telemetry (`hbllm/hcir/kernel/telemetry.py`)

Tracks Pure-HCIR kernel execution invariants, transaction commit counts, verification stage timings, and per-tier workspace statistics.

### 2. Deterministic Instruction Replay (`hbllm/hcir/replay_debugger.py`)

Captures and steps through deterministic HCIR `InstructionStream` execution (`ReplayDebugger`), enabling breakpoint inspection, register state diffs (`$r0..$r7`), and post-hoc replay.

### 3. Universal Causal Provenance (`hbllm/hcir/types.py`)

Every HCIR graph node carries standardized **`Provenance`** (`hbllm.hcir.types`), recording source subsystem, transaction/event linkage, timestamp, epistemic confidence, and verification state across all four `TieredWorkspace` tiers.

### 4. Enterprise Metrics & Distributed Tracing (`hbllm/network/metrics.py` & `hbllm/observability/tracing.py`)

Provides production-grade Prometheus metrics and OpenTelemetry tracing with graceful zero-dependency fallback:

| Metric Category | Metrics | Purpose |
|---|---|---|
| **Cognitive Pipeline** | `hbllm_requests_total`, `hbllm_request_duration_seconds`, `hbllm_node_latency_seconds` | Request latency and throughput |
| **SNN Dynamics** | `hbllm_snn_potentials`, `hbllm_snn_spikes_total` | Real-time membrane potentials and spike rates |
| **Developmental Learning** | `hbllm_developmental_hypotheses_total`, `hbllm_developmental_concepts_total`, `hbllm_developmental_interventions_total`, `hbllm_developmental_entropy`, `hbllm_developmental_learning_duration_seconds` | Real-time tracking of causal discovery, belief entropy, and curriculum acquisition |

The developmental learning plugin exposes `DevelopmentalTelemetryEmitter` (`plugins/developmental_adapter/metrics.py`) which automatically bridges to `MetricsCollector` when available and falls back to local in-memory ring buffers.

## Design Invariants

1. **Telemetry must remain strictly observational** — no influence on cognitive states or decisions.
2. **All cognitive events carry provenance** — no untracked decisions.
3. **Decision replay is deterministic** — same records → same behavior.
4. **JSONL export** is always available for offline analysis.
5. **Graceful degradation** — telemetry and distributed tracing become silent zero-overhead no-ops if external libraries (`opentelemetry`, `prometheus_client`) are absent.

## Cross-References

- [HCIR Kernel OS](./hcir-kernel-os.md) — `KernelTelemetry` health probes, `AutonomyTracker`, and `ExecutiveRuntime` instrumentation
- [Cortical World Model](./cortical-world-model.md) — per-stage `CorticalPipeline` timing (`stage_timings_ms`) and `hbllm bench profile`
- [Developmental Learning](./developmental-learning.md) — active causal discovery and curriculum telemetry
- [Self-Model](./self-model.md) — persistent competence identity vs. ephemeral runtime telemetry
- [Packaging & Boundaries](./packaging-and-boundaries.md) — core-runtime vs optional extras segregation
- [ADR 002: Operational Architecture](../adr/0002-operational-architecture-and-governance.md) — design decisions

"""
Prometheus Metrics Collector for HBLLM.

Provides counters, histograms, and gauges for monitoring the cognitive
pipeline in production. Falls back to in-memory counters when the
prometheus_client library is not installed.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Generator
from typing import Any

logger = logging.getLogger(__name__)

# Try to import prometheus_client, fall back to in-memory
try:
    from prometheus_client import (  # type: ignore
        REGISTRY,
        CollectorRegistry,
        Counter,
        Gauge,
        Histogram,
        Info,
        generate_latest,
    )

    HAS_PROMETHEUS = True
except ImportError:
    HAS_PROMETHEUS = False


class MetricsCollector:
    """
    Enterprise metrics collection for HBLLM.

    Uses Prometheus client when available, falls back to in-memory
    counters for environments without the dependency.

    Thread-safe singleton.
    """

    _instance: MetricsCollector | None = None
    _lock = threading.RLock()

    def __init__(self, registry: Any | None = None) -> None:
        self._backend: str = "unknown"
        self._registry: Any = (
            registry if registry is not None else (REGISTRY if HAS_PROMETHEUS else None)
        )
        self._prom_collectors: list[Any] = []
        self._closed: bool = False
        # In-memory storage
        self._mem_counters: dict[str, float] = defaultdict(float)
        self._mem_histograms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=1000))
        self._mem_gauges: dict[str, float] = defaultdict(float)
        # Thread lock for in-memory mutations (Prometheus handles its own thread safety)
        self._mem_lock = threading.Lock()
        # SNN Telemetry history cache (rolling deque of max 100 entries per neuron)
        self._snn_history: dict[str, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=100)
        )
        self._snn_last_active: dict[str, float] = {}
        self._max_snn_neurons: int = 5000  # LRU cap on tracked neurons

        # Prometheus metrics (initialized in _init_prometheus)
        self._requests_total: Any = None
        self._messages_total: Any = None
        self._errors_total: Any = None
        self._request_duration: Any = None
        self._node_latency: Any = None
        self._active_nodes: Any = None
        self._healthy_nodes: Any = None
        self._active_requests: Any = None
        self._snn_potentials: Any = None
        self._snn_spikes_total: Any = None
        self._info: Any = None
        # Developmental Learning Metrics (initialized in _init_prometheus)
        self._dev_learning_duration: Any = None
        self._dev_hypotheses_total: Any = None
        self._dev_concepts_total: Any = None
        self._dev_interventions_total: Any = None
        self._dev_entropy: Any = None

        if HAS_PROMETHEUS:
            self._init_prometheus()
        else:
            self._init_inmemory()

    @classmethod
    def get_instance(cls) -> MetricsCollector:
        """Get or create the singleton metrics collector."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset singleton and release registered Prometheus collectors (for testing)."""
        with cls._lock:
            inst = cls._instance
            cls._instance = None
        if inst is not None:
            inst.close()

    def close(self) -> None:
        """Unregister owned Prometheus collectors from their registry idempotently."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            registry = self._registry
            collectors = list(self._prom_collectors)
            self._prom_collectors.clear()
        if HAS_PROMETHEUS and registry is not None:
            for coll in collectors:
                try:
                    registry.unregister(coll)
                except KeyError:
                    pass

    @staticmethod
    def _unregister_metric_name(registry: Any, metric_name: str) -> None:
        names_map = getattr(registry, "_names_to_collectors", None)
        if not isinstance(names_map, dict):
            return
        candidates = [
            names_map.get(metric_name),
            names_map.get(f"{metric_name}_total"),
            names_map.get(f"{metric_name}_info"),
        ]
        seen: set[int] = set()
        for existing in candidates:
            if existing is None or id(existing) in seen:
                continue
            seen.add(id(existing))
            try:
                registry.unregister(existing)
            except KeyError:
                pass

    def _register_collector(self, factory: Any, name: str, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            self._unregister_metric_name(self._registry, name)
            coll = factory(name, *args, registry=self._registry, **kwargs)
            self._prom_collectors.append(coll)
            return coll

    # ─── Prometheus Backend ───────────────────────────────────────────────

    def _init_prometheus(self) -> None:
        self._backend = "prometheus"
        if self._registry is None:
            self._registry = CollectorRegistry()

        self._requests_total = self._register_collector(
            Counter,
            "hbllm_requests_total",
            "Total requests processed",
            ["topic", "tenant_id", "status"],
        )
        self._messages_total = self._register_collector(
            Counter,
            "hbllm_messages_total",
            "Total messages published on the bus",
            ["topic", "message_type"],
        )
        self._errors_total = self._register_collector(
            Counter,
            "hbllm_errors_total",
            "Total errors by node",
            ["node_id", "error_type"],
        )
        self._request_duration = self._register_collector(
            Histogram,
            "hbllm_request_duration_seconds",
            "Request processing duration",
            ["stage"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
        )
        self._node_latency = self._register_collector(
            Histogram,
            "hbllm_node_latency_seconds",
            "Per-node processing latency",
            ["node_id"],
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
        )
        self._active_nodes = self._register_collector(
            Gauge,
            "hbllm_active_nodes",
            "Number of active nodes",
        )
        self._healthy_nodes = self._register_collector(
            Gauge,
            "hbllm_healthy_nodes",
            "Number of healthy nodes",
        )
        self._active_requests = self._register_collector(
            Gauge,
            "hbllm_active_requests",
            "Currently in-flight requests",
        )
        self._snn_potentials = self._register_collector(
            Gauge,
            "hbllm_snn_potentials",
            "Active membrane potentials of SNN neurons",
            ["neuron_id"],
        )
        self._snn_spikes_total = self._register_collector(
            Counter,
            "hbllm_snn_spikes_total",
            "Total SNN spikes fired by neuron",
            ["neuron_id"],
        )
        self._dev_learning_duration = self._register_collector(
            Histogram,
            "hbllm_developmental_learning_duration_seconds",
            "Developmental learning stage execution latency",
            ["stage"],
            buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
        )
        self._dev_hypotheses_total = self._register_collector(
            Counter,
            "hbllm_developmental_hypotheses_total",
            "Total developmental causal hypotheses generated, falsified, or confirmed",
            ["outcome"],
        )
        self._dev_concepts_total = self._register_collector(
            Counter,
            "hbllm_developmental_concepts_total",
            "Total developmental concepts acquired by domain",
            ["domain"],
        )
        self._dev_interventions_total = self._register_collector(
            Counter,
            "hbllm_developmental_interventions_total",
            "Total developmental interventions executed",
            ["action_type", "result"],
        )
        self._dev_entropy = self._register_collector(
            Gauge,
            "hbllm_developmental_entropy",
            "Current entropy of developmental belief distributions",
            ["system"],
        )
        self._info = self._register_collector(
            Info,
            "hbllm_build",
            "Build information",
        )
        self._info.info({"version": "1.0.0", "bus": "unknown"})

        logger.info("MetricsCollector initialized with Prometheus backend")

    # ─── In-Memory Backend ────────────────────────────────────────────────

    def _init_inmemory(self) -> None:
        self._backend = "inmemory"
        logger.info(
            "MetricsCollector initialized with in-memory backend (install prometheus_client for full metrics)"
        )

    # ─── Public API ───────────────────────────────────────────────────────

    @property
    def backend(self) -> str:
        return self._backend

    def record_request(
        self,
        topic: str,
        tenant_id: str = "default",
        status: str = "success",
    ) -> None:
        """Record a request (counter increment)."""
        if HAS_PROMETHEUS and self._requests_total:
            self._requests_total.labels(topic=topic, tenant_id=tenant_id, status=status).inc()
        else:
            with self._mem_lock:
                self._mem_counters[f"requests:{topic}:{status}"] += 1

    def record_message(self, topic: str, message_type: str = "event") -> None:
        """Record a bus message (counter increment)."""
        if HAS_PROMETHEUS and self._messages_total:
            self._messages_total.labels(topic=topic, message_type=message_type).inc()
        else:
            with self._mem_lock:
                self._mem_counters[f"messages:{topic}:{message_type}"] += 1

    def record_error(self, node_id: str, error_type: str = "exception") -> None:
        """Record an error (counter increment)."""
        if HAS_PROMETHEUS and self._errors_total:
            self._errors_total.labels(node_id=node_id, error_type=error_type).inc()
        else:
            with self._mem_lock:
                self._mem_counters[f"errors:{node_id}:{error_type}"] += 1

    def observe_duration(self, stage: str, duration_seconds: float) -> None:
        """Record a request duration (histogram observation)."""
        if HAS_PROMETHEUS and self._request_duration:
            self._request_duration.labels(stage=stage).observe(duration_seconds)
        else:
            with self._mem_lock:
                self._mem_histograms[f"duration:{stage}"].append(duration_seconds)

    def observe_node_latency(self, node_id: str, latency_seconds: float) -> None:
        """Record per-node latency (histogram observation)."""
        if HAS_PROMETHEUS and self._node_latency:
            self._node_latency.labels(node_id=node_id).observe(latency_seconds)
        else:
            with self._mem_lock:
                self._mem_histograms[f"latency:{node_id}"].append(latency_seconds)

    def set_active_nodes(self, count: int) -> None:
        """Set the active node count (gauge)."""
        if HAS_PROMETHEUS and self._active_nodes:
            self._active_nodes.set(count)
        else:
            with self._mem_lock:
                self._mem_gauges["active_nodes"] = float(count)

    def set_healthy_nodes(self, count: int) -> None:
        """Set the healthy node count (gauge)."""
        if HAS_PROMETHEUS and self._healthy_nodes:
            self._healthy_nodes.set(count)
        else:
            with self._mem_lock:
                self._mem_gauges["healthy_nodes"] = float(count)

    def inc_active_requests(self) -> None:
        """Increment active requests gauge."""
        if HAS_PROMETHEUS and self._active_requests:
            self._active_requests.inc()
        else:
            with self._mem_lock:
                self._mem_gauges["active_requests"] += 1

    def dec_active_requests(self) -> None:
        """Decrement active requests gauge."""
        if HAS_PROMETHEUS and self._active_requests:
            self._active_requests.dec()
        else:
            with self._mem_lock:
                self._mem_gauges["active_requests"] = max(
                    0.0, self._mem_gauges["active_requests"] - 1.0
                )

    def record_snn_potential(self, neuron_id: str, potential: float) -> None:
        """Record SNN neuron membrane potential (gauge)."""
        now = time.time()
        # Record history with a real timestamp
        self._snn_history[neuron_id].append((now, potential))
        self._snn_last_active[neuron_id] = now
        with self._mem_lock:
            self._mem_gauges[f"snn_potential:{neuron_id}"] = potential

        if HAS_PROMETHEUS and self._snn_potentials:
            self._snn_potentials.labels(neuron_id=neuron_id).set(potential)

        # Evict neurons inactive for >60 minutes to prevent unbounded growth
        if len(self._snn_history) > self._max_snn_neurons:
            self._evict_inactive_neurons()

    def _evict_inactive_neurons(self, max_age_seconds: float = 3600.0) -> None:
        """Remove SNN history for neurons that haven't reported in >60 minutes."""
        now = time.time()
        to_evict = [
            nid for nid, last in self._snn_last_active.items() if now - last > max_age_seconds
        ]
        for nid in to_evict:
            self._snn_history.pop(nid, None)
            self._snn_last_active.pop(nid, None)
            with self._mem_lock:
                self._mem_gauges.pop(f"snn_potential:{nid}", None)

    def get_snn_history(self, neuron_id: str) -> list[dict[str, float]]:
        """Retrieve the rolling potential history for a specific neuron."""
        history = self._snn_history.get(neuron_id)
        if not history:
            return []
        return [{"timestamp": t, "potential": v} for t, v in list(history)]

    def record_snn_spike(self, neuron_id: str, strength: float = 1.0) -> None:
        """Record SNN neuron spike (counter increment)."""
        if HAS_PROMETHEUS and self._snn_spikes_total:
            self._snn_spikes_total.labels(neuron_id=neuron_id).inc(strength)
        else:
            with self._mem_lock:
                self._mem_counters[f"snn_spikes:{neuron_id}"] += strength

    @contextlib.contextmanager
    def measure_latency(self, stage: str) -> Generator[None, None, None]:
        """Context manager to measure and record stage latency."""
        start = time.monotonic()
        try:
            yield
        finally:
            duration = time.monotonic() - start
            self.observe_duration(stage, duration)

    # ─── Developmental Learning Metrics API ───────────────────────────────

    def record_developmental_intervention(self, action_type: str, result: str = "success") -> None:
        """Record an active developmental intervention."""
        if HAS_PROMETHEUS and self._dev_interventions_total:
            self._dev_interventions_total.labels(action_type=action_type, result=result).inc()
        else:
            with self._mem_lock:
                self._mem_counters[f"dev_intervention:{action_type}:{result}"] += 1

    def record_developmental_hypothesis(self, outcome: str) -> None:
        """Record hypothesis formulation, falsification, or confirmation."""
        if HAS_PROMETHEUS and self._dev_hypotheses_total:
            self._dev_hypotheses_total.labels(outcome=outcome).inc()
        else:
            with self._mem_lock:
                self._mem_counters[f"dev_hypothesis:{outcome}"] += 1

    def record_developmental_concept(self, domain: str) -> None:
        """Record schema/concept acquisition."""
        if HAS_PROMETHEUS and self._dev_concepts_total:
            self._dev_concepts_total.labels(domain=domain).inc()
        else:
            with self._mem_lock:
                self._mem_counters[f"dev_concept:{domain}"] += 1

    def set_developmental_entropy(self, system: str, entropy_val: float) -> None:
        """Set belief entropy level."""
        if HAS_PROMETHEUS and self._dev_entropy:
            self._dev_entropy.labels(system=system).set(entropy_val)
        else:
            with self._mem_lock:
                self._mem_gauges[f"dev_entropy:{system}"] = float(entropy_val)

    def observe_developmental_duration(self, stage: str, duration_seconds: float) -> None:
        """Record latency of a developmental processing phase."""
        if HAS_PROMETHEUS and self._dev_learning_duration:
            self._dev_learning_duration.labels(stage=stage).observe(duration_seconds)
        else:
            with self._mem_lock:
                self._mem_histograms[f"dev_duration:{stage}"].append(duration_seconds)

    @contextlib.contextmanager
    def measure_developmental_latency(self, stage: str) -> Generator[None, None, None]:
        """Context manager to measure and record developmental stage latency."""
        start = time.monotonic()
        try:
            yield
        finally:
            duration = time.monotonic() - start
            self.observe_developmental_duration(stage, duration)

    def get_metrics_text(self) -> str:
        """Generate Prometheus-format metrics text."""
        if HAS_PROMETHEUS:
            target_reg = self._registry if self._registry is not None else REGISTRY
            return str(generate_latest(target_reg).decode())
        else:
            lines: list[str] = []
            for key, val in sorted(self._mem_counters.items()):
                lines.append(f"# COUNTER {key} {val}")
            for key, vals in sorted(self._mem_histograms.items()):
                if vals:
                    avg = sum(vals) / len(vals)
                    lines.append(f"# HISTOGRAM {key} count={len(vals)} avg={avg:.4f}")
            for key, val in sorted(self._mem_gauges.items()):
                lines.append(f"# GAUGE {key} {val}")
            return "\n".join(lines)

    def snapshot(self) -> dict[str, Any]:
        """Get a JSON-friendly snapshot of all metrics."""
        if not HAS_PROMETHEUS:
            return {
                "backend": "inmemory",
                "counters": dict(self._mem_counters),
                "gauges": dict(self._mem_gauges),
                "histograms": {
                    k: {"count": len(v), "avg": sum(v) / len(v) if v else 0}
                    for k, v in self._mem_histograms.items()
                },
            }
        return {"backend": "prometheus", "note": "Use /metrics endpoint for full data"}

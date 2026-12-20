"""
Performance Profiler — measures memory, throughput, and pipeline latency.

Complements the benchmark runner by profiling real resource usage rather
than comparing architectures. Answers: "how does HBLLM perform under load?"

Usage::

    python -m hbllm.benchmarks.profiler --suite all
    python -m hbllm.benchmarks.profiler --suite memory
    python -m hbllm.benchmarks.profiler --suite throughput
    python -m hbllm.benchmarks.profiler --output profile.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from hbllm.benchmarks.runner import BenchmarkReport, BenchmarkResult

logger = logging.getLogger(__name__)


# ── Memory Profiler ──────────────────────────────────────────────────────────


async def profile_memory() -> BenchmarkReport:
    """Measure throughput and storage footprint of Pure-HCIR TieredWorkspace + SpanStore."""
    import tempfile

    from hbllm.hcir.graph import BeliefNode, SkillNode
    from hbllm.hcir.stores.span_store import SQLiteSpanStore, ingest_text
    from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    report = BenchmarkReport(suite="profile_memory")

    for n in (100, 1_000):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hcir_events.db"
            ev_store = SQLiteEventStore(db_path)
            tw = TieredWorkspace(persistent_store=ev_store, tenant_id="prof")
            t0 = time.perf_counter()
            ops = [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=f"b_{i}",
                    node_data=BeliefNode(
                        id=f"b_{i}",
                        claim=f"fact_{i}: observation number {i}",
                        belief_type="episodic_turn",
                    ).model_dump(),
                )
                for i in range(n)
            ]
            tw.persistent.commit_operations(
                ops, author="profiler", grant=tw.system_grant, tenant_id="prof"
            )
            elapsed = time.perf_counter() - t0
            ev_store.close()
            db_size = db_path.stat().st_size if db_path.exists() else 0
            report.add(
                BenchmarkResult(
                    name=f"TieredWorkspace — {n} beliefs commit",
                    metric=f"hcir_write_{n}",
                    value=round(elapsed * 1000, 2),
                    unit="ms",
                    metadata={"db_size_kb": round(db_size / 1024, 1)},
                )
            )

    with tempfile.TemporaryDirectory() as tmp:
        span_db = Path(tmp) / "spans.db"
        span_store = SQLiteSpanStore(span_db)
        corpus_text = "\n".join(
            f"Paragraph {i}: thermodynamic entropy increases in isolated systems."
            for i in range(500)
        ).encode("utf-8")
        t0 = time.perf_counter()
        ingest_text(span_store, corpus_text, tenant_id="prof", doc_id="doc_prof")
        ingest_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        _ = span_store.list_document_spans("prof", "doc_prof")
        read_ms = (time.perf_counter() - t0) * 1000
        span_store.close()
        report.add(
            BenchmarkResult(
                name="SQLiteSpanStore — 500 lines ingest",
                metric="span_ingest_500",
                value=round(ingest_ms, 2),
                unit="ms",
            )
        )
        report.add(
            BenchmarkResult(
                name="SQLiteSpanStore — spans enumerate",
                metric="span_list",
                value=round(read_ms, 3),
                unit="ms",
            )
        )

    with tempfile.TemporaryDirectory() as tmp:
        ev_store = SQLiteEventStore(Path(tmp) / "skills.db")
        tw = TieredWorkspace(persistent_store=ev_store, tenant_id="prof")
        t0 = time.perf_counter()
        s_ops = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=f"sk_{i}",
                node_data=SkillNode(
                    id=f"sk_{i}",
                    skill_name=f"skill_{i}",
                    description=f"procedure {i}",
                ).model_dump(),
            )
            for i in range(250)
        ]
        tw.persistent.commit_operations(
            s_ops, author="profiler", grant=tw.system_grant, tenant_id="prof"
        )
        elapsed = time.perf_counter() - t0
        ev_store.close()
        report.add(
            BenchmarkResult(
                name="TieredWorkspace — 250 skills commit",
                metric="hcir_skills_250",
                value=round(elapsed * 1000, 2),
                unit="ms",
            )
        )

    return report


# ── Bus Throughput ───────────────────────────────────────────────────────────


async def profile_throughput() -> BenchmarkReport:
    """Measure sustained bus throughput with varying payload sizes."""
    from hbllm.network.bus import InProcessBus
    from hbllm.network.messages import Message, MessageType

    report = BenchmarkReport(suite="profile_throughput")

    payload_sizes = {
        "tiny (10B)": {"x": "y"},
        "small (1KB)": {"text": "x" * 1024},
        "medium (10KB)": {"text": "x" * 10240},
        "large (100KB)": {"text": "x" * 102400},
    }

    for label, payload in payload_sizes.items():
        bus = InProcessBus()
        await bus.start()

        count = 0
        n_messages = 5000
        all_delivered = asyncio.Event()

        async def counter(msg: Message) -> None:
            nonlocal count
            count += 1
            if count >= n_messages:
                all_delivered.set()

        await bus.subscribe("perf.throughput", counter)

        t0 = time.perf_counter()

        for _ in range(n_messages):
            msg = Message(
                type=MessageType.EVENT,
                source_node_id="profiler",
                topic="perf.throughput",
                payload=payload,
            )
            await bus.publish("perf.throughput", msg)

        try:
            await asyncio.wait_for(all_delivered.wait(), timeout=5.0)
        except TimeoutError:
            pass
        elapsed = time.perf_counter() - t0

        throughput = count / elapsed if elapsed > 0 else 0

        report.add(
            BenchmarkResult(
                name=f"Bus throughput — {label}",
                metric=f"throughput_{label.split()[0]}",
                value=round(throughput),
                unit="msg/s",
                metadata={"messages_delivered": count, "elapsed_s": round(elapsed, 3)},
            )
        )

        await bus.stop()

    return report


# ── Node Startup ─────────────────────────────────────────────────────────────


async def profile_startup() -> BenchmarkReport:
    """Time to start/stop core HCIR nodes."""
    from hbllm.network.bus import InProcessBus
    from hbllm.serving.launcher import HCIRCognitiveNode

    report = BenchmarkReport(suite="profile_startup")

    node_classes: list[tuple[str, type[Any]]] = [
        ("HCIRCognitiveNode", HCIRCognitiveNode),
    ]

    bus = InProcessBus()
    await bus.start()

    for name, cls in node_classes:
        # Measure start
        node = cls(node_id=f"perf_{name.lower()}")
        t0 = time.perf_counter()
        await node.start(bus)
        start_time = time.perf_counter() - t0

        # Measure stop
        t0 = time.perf_counter()
        await node.stop()
        stop_time = time.perf_counter() - t0

        report.add(
            BenchmarkResult(
                name=f"{name} start",
                metric=f"start_{name.lower()}",
                value=round(start_time * 1000, 3),
                unit="ms",
            )
        )
        report.add(
            BenchmarkResult(
                name=f"{name} stop",
                metric=f"stop_{name.lower()}",
                value=round(stop_time * 1000, 3),
                unit="ms",
            )
        )

    await bus.stop()
    return report


# ── Pipeline Latency ─────────────────────────────────────────────────────────


async def profile_pipeline(
    message_count: int = 1000,
    timeout_seconds: float = 5.0,
    bus: Any | None = None,
) -> BenchmarkReport:
    """End-to-end message flow latency: publish → subscribe → callback with delivery gates."""
    import statistics

    from hbllm.network.bus import InProcessBus
    from hbllm.network.messages import Message, MessageType

    if isinstance(message_count, bool) or not isinstance(message_count, int) or message_count < 1:
        raise ValueError(f"message_count must be int >= 1, got {message_count!r}")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or timeout_seconds <= 0.0
    ):
        raise ValueError(f"timeout_seconds must be float > 0, got {timeout_seconds!r}")

    report = BenchmarkReport(suite="profile_pipeline")

    owns_bus = bus is None
    active_bus = bus if bus is not None else InProcessBus()
    if owns_bus:
        await active_bus.start()

    latencies: list[float] = []
    received = asyncio.Event()

    async def measure(msg: Message) -> None:
        sent_at = msg.payload.get("sent_at", 0)
        latencies.append(time.perf_counter() - sent_at)
        if len(latencies) >= message_count:
            received.set()

    sub = await active_bus.subscribe("pipeline.perf", measure)

    try:
        for _ in range(message_count):
            msg = Message(
                type=MessageType.EVENT,
                source_node_id="profiler",
                topic="pipeline.perf",
                payload={"sent_at": time.perf_counter()},
            )
            await active_bus.publish("pipeline.perf", msg)

        timed_out = False
        try:
            await asyncio.wait_for(received.wait(), timeout=float(timeout_seconds))
        except (TimeoutError, asyncio.TimeoutError):
            timed_out = True
    finally:
        await active_bus.unsubscribe(sub)
        if owns_bus:
            await active_bus.stop()

    received_count = len(latencies)
    dropped_count = max(0, message_count - received_count)
    complete = (received_count == message_count) and (not timed_out)
    completeness_pct = round((received_count / message_count) * 100.0, 2)

    report.add(
        BenchmarkResult(
            name="Pipeline Delivery Completeness",
            metric="pipeline_completeness",
            value=completeness_pct,
            unit="%",
            metadata={
                "sent": message_count,
                "received": received_count,
                "dropped": dropped_count,
                "timed_out": timed_out,
                "complete": complete,
                "eligible_for_gate": complete,
            },
        )
    )

    if complete and latencies:
        latencies_ms = sorted(lat * 1000.0 for lat in latencies)
        p99_idx = min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.99))

        gate_meta = {
            "sent": message_count,
            "received": received_count,
            "dropped": 0,
            "timed_out": False,
            "complete": True,
            "eligible_for_gate": True,
        }
        report.add(
            BenchmarkResult(
                name="Pipeline p50",
                metric="pipeline_p50",
                value=round(latencies_ms[len(latencies_ms) // 2], 4),
                unit="ms",
                metadata=dict(gate_meta),
            )
        )
        report.add(
            BenchmarkResult(
                name="Pipeline p99",
                metric="pipeline_p99",
                value=round(latencies_ms[p99_idx], 4),
                unit="ms",
                metadata=dict(gate_meta),
            )
        )
        report.add(
            BenchmarkResult(
                name="Pipeline mean",
                metric="pipeline_mean",
                value=round(statistics.mean(latencies_ms), 4),
                unit="ms",
                metadata=dict(gate_meta),
            )
        )
        report.add(
            BenchmarkResult(
                name="Pipeline stdev",
                metric="pipeline_stdev",
                value=round(statistics.stdev(latencies_ms), 4) if len(latencies_ms) > 1 else 0.0,
                unit="ms",
                metadata=dict(gate_meta),
            )
        )

    return report


# ── Suite Registry ───────────────────────────────────────────────────────────

PROFILE_SUITES = {
    "memory": profile_memory,
    "throughput": profile_throughput,
    "startup": profile_startup,
    "pipeline": profile_pipeline,
}


async def run_profile(suite: str) -> BenchmarkReport:
    if suite not in PROFILE_SUITES:
        raise ValueError(f"Unknown suite: {suite}. Available: {list(PROFILE_SUITES.keys())}")
    return await PROFILE_SUITES[suite]()


# ── CLI ──────────────────────────────────────────────────────────────────────


def _print_report(report: BenchmarkReport) -> None:
    """Human-readable profile report."""
    print(f"\n{'=' * 70}")
    print(f"  HBLLM Performance Profile — {report.suite}")
    print(f"{'=' * 70}\n")

    for r in report.results:
        val = f"{r.value:,.2f}" if isinstance(r.value, float) else str(r.value)
        print(f"  {r.name:<45} {val:>12} {r.unit}")
        if r.metadata:
            for k, v in r.metadata.items():
                print(f"    └ {k}: {v}")

    print(f"\n{'=' * 70}\n")


async def main() -> None:
    parser = argparse.ArgumentParser(description="HBLLM Performance Profiler")
    parser.add_argument("--suite", default="all", choices=list(PROFILE_SUITES.keys()) + ["all"])
    parser.add_argument("--output", type=str, help="Save JSON to file")
    args = parser.parse_args()

    suites_to_run = list(PROFILE_SUITES.keys()) if args.suite == "all" else [args.suite]
    all_reports = []

    for suite in suites_to_run:
        report = await run_profile(suite)
        _print_report(report)
        all_reports.append(report)

    if args.output:
        path = Path(args.output)
        combined = {"profiles": [r.to_dict() for r in all_reports]}
        path.write_text(json.dumps(combined, indent=2))
        print(f"Saved results to {path}")


if __name__ == "__main__":
    asyncio.run(main())

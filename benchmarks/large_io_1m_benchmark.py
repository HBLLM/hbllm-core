"""Phase P2.5 Deterministic 1M+ Token Benchmark Suite (Zero LLM Dependence).

Exercises the P0–P2 out-of-core cognitive substrate end-to-end at 1M+ token scale:
1. ``multi_needle_1m``: Exact recall & provenance across distant spans (~1M+ tokens apart).
2. ``global_enumeration_1m``: Exhaustive partition sweep with zero ``top_k`` truncation.
3. ``global_aggregation_1m``: Deterministic map-reduce count/sum/group metrics across corpus.
4. ``contradiction_audit_1m``: Conflict detection across 700k+ token separation.
5. ``needle_chain_1m``: Multi-hop ``DEFINES -> REFERENCES -> DEPENDS_ON`` traversal.

Run directly::

    python -m benchmarks.large_io_1m_benchmark --tokens 1050000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from hbllm.hcir.memory import HierarchicalCorpusIndex
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.stores import HybridSpanIndex, SQLiteSpanStore, ingest_stream


def _stream_1m_mixed_corpus(
    *,
    num_chunks: int,
    num_planted_routes: int,
    stream_hash: Any,
) -> tuple[Iterator[bytes], dict[str, Any]]:
    filler = (
        "Telemetry block: deterministic kernel invariant check passed cleanly across shard "
        "without dropping signed ledger entries or exceeding step latency budgets.\n"
    ) * 195  # ~29.6 KB -> ~7,400 tokens per chunk

    expected_sum = 0.0
    expected_groups: dict[str, int] = {"alpha": 0, "beta": 0}
    total_bytes = 0

    def _gen() -> Iterator[bytes]:
        nonlocal expected_sum, total_bytes
        route_step = max(1, (num_chunks - 6) // max(1, num_planted_routes))
        routes_emitted = 0

        for idx in range(num_chunks):
            lines: list[str] = [f"## Section Chunk {idx:04d}\n"]
            if idx == 1:
                lines.append(
                    "# Chapter 1: Core Ledger Rules\n"
                    "def verify_quorum_root_p25(ledger_digest: str) -> bool:\n"
                    "    # NEEDLE_EARLY_QUORUM_101\n"
                    "    return len(ledger_digest) == 64\n"
                    "audit_fail_closed is enabled across gateway nodes.\n"
                )
            elif idx == num_chunks // 2:
                lines.append(
                    "# Chapter Mid: Bridge Adapter\n"
                    "from core.ledger import verify_quorum_root_p25\n"
                    "class QuorumBridgeAdapter:\n"
                    "    # NEEDLE_MIDDLE_BRIDGE_202\n"
                    "    pass\n"
                    "RoutingService depends on QuorumBridgeAdapter.\n"
                )
            elif idx == num_chunks - 2:
                lines.append(
                    "# Chapter End: Settlement Override\n"
                    "from bridge.adapter import QuorumBridgeAdapter\n"
                    "def finalize_settlement(root_id: str) -> bool:\n"
                    "    # NEEDLE_LATE_FINALIZE_303\n"
                    "    return verify_quorum_root_p25(root_id)\n"
                    "audit_fail_closed is not enabled across gateway nodes.\n"
                )

            if idx % route_step == 0 and routes_emitted < num_planted_routes:
                grp = "alpha" if routes_emitted % 2 == 0 else "beta"
                val = 10 + (routes_emitted % 7) * 5
                expected_sum += float(val)
                expected_groups[grp] += 1
                lines.append(
                    f"API_ROUTE /v2/svc_{routes_emitted:04d} quota_units={val} cohort={grp}\n"
                )
                routes_emitted += 1

            lines.append(filler)
            payload = "".join(lines).encode("utf-8")
            stream_hash.update(payload)
            total_bytes += len(payload)
            yield payload

    meta = {
        "expected_routes": num_planted_routes,
        "expected_sum_fn": lambda: expected_sum,
        "expected_groups_fn": lambda: expected_groups,
        "total_bytes_fn": lambda: total_bytes,
    }
    return _gen(), meta


def run_large_io_1m_benchmark(
    *,
    target_tokens: int = 1_050_000,
    num_planted_routes: int = 48,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the 5 deterministic P2.5 benchmark suites against a streamed 1M+ corpus."""
    tokens_per_chunk = 7_500
    num_chunks = max(16, (int(target_tokens) + tokens_per_chunk - 1) // tokens_per_chunk)

    with tempfile.TemporaryDirectory(dir=str(work_dir) if work_dir else None) as td:
        db_path = Path(td) / "p25_1m.db"
        store = SQLiteSpanStore(db_path)
        hybrid_index = HybridSpanIndex(use_native=True)
        hier_index = HierarchicalCorpusIndex(use_native_graph=True)

        tracemalloc.start()
        t_ingest_0 = time.perf_counter()
        stream_sha = hashlib.sha256()
        chunk_iter, meta = _stream_1m_mixed_corpus(
            num_chunks=num_chunks,
            num_planted_routes=num_planted_routes,
            stream_hash=stream_sha,
        )
        manifest = ingest_stream(
            store,
            chunk_iter,
            tenant_id="bench_1m",
            doc_id="p25_corpus",
            target_span_bytes=6144,
            min_span_bytes=2048,
            overlap_bytes=256,
            commit_batch_size=128,
            hybrid_index=hybrid_index,
        )
        ingest_s = max(1e-6, time.perf_counter() - t_ingest_0)
        _, peak_ingest_bytes = tracemalloc.get_traced_memory()

        t_hier_0 = time.perf_counter()
        cmap = hier_index.build_from_span_store(
            store,
            tenant_id="bench_1m",
            doc_id="p25_corpus",
            max_spans_per_section=12,
            min_spans_per_section=6,
            use_discourse_propositions=False,
        )
        hier_s = max(1e-6, time.perf_counter() - t_hier_0)

        nav = ContextNavigatorOperator(
            span_store=store,
            hybrid_index=hybrid_index,
            hierarchical_index=hier_index,
        )

        # 1. multi_needle_1m
        needle_queries = [
            "NEEDLE_EARLY_QUORUM_101",
            "NEEDLE_MIDDLE_BRIDGE_202",
            "NEEDLE_LATE_FINALIZE_303",
        ]
        needle_lat_ms: list[float] = []
        needles_found = 0
        for nq in needle_queries:
            tq0 = time.perf_counter()
            bnd, _ = nav.navigate(
                tenant_id="bench_1m",
                doc_id="p25_corpus",
                query=nq,
                mode=NavigatorTaskMode.LOCAL,
                top_k=5,
                max_bundle_tokens=2048,
            )
            needle_lat_ms.append((time.perf_counter() - tq0) * 1000.0)
            if any(nq in it.text_excerpt for it in bnd.items):
                needles_found += 1

        # 2. global_enumeration_1m (zero top_k truncation)
        te0 = time.perf_counter()
        bnd_enum, _ = nav.navigate(
            tenant_id="bench_1m",
            doc_id="p25_corpus",
            mode=NavigatorTaskMode.GLOBAL_ENUMERATION,
            top_k=3,
            max_items=6,
            partition_size=32,
            enum_pattern=r"API_ROUTE\s+(?P<route>/v2/\S+)",
        )
        enum_ms = (time.perf_counter() - te0) * 1000.0

        # 3. global_aggregation_1m (deterministic map-reduce)
        ta0 = time.perf_counter()
        bnd_agg, _ = nav.navigate(
            tenant_id="bench_1m",
            doc_id="p25_corpus",
            mode=NavigatorTaskMode.GLOBAL_AGGREGATION,
            partition_size=32,
            agg_pattern=r"quota_units=(?P<value>\d+)\s+cohort=(?P<group>\w+)",
        )
        agg_ms = (time.perf_counter() - ta0) * 1000.0

        # 4. contradiction_audit_1m (distant policy conflict)
        tca0 = time.perf_counter()
        bnd_audit, _ = nav.navigate(
            tenant_id="bench_1m",
            doc_id="p25_corpus",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            partition_size=32,
        )
        audit_ms = (time.perf_counter() - tca0) * 1000.0

        # 5. needle_chain_1m (multi-hop graph chain)
        tnc0 = time.perf_counter()
        bnd_chain, _ = nav.navigate(
            tenant_id="bench_1m",
            doc_id="p25_corpus",
            query="verify_quorum_root_p25",
            seed_symbols=("verify_quorum_root_p25", "QuorumBridgeAdapter"),
            mode=NavigatorTaskMode.MULTI_HOP,
            max_hops=3,
        )
        chain_ms = (time.perf_counter() - tnc0) * 1000.0

        _, peak_overall_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        expected_sum = meta["expected_sum_fn"]()
        expected_groups = meta["expected_groups_fn"]()
        metrics = bnd_agg.aggregated_metrics

        report: dict[str, Any] = {
            "llm_tokens_used": 0,
            "total_bytes": manifest.total_bytes,
            "total_tokens_est": manifest.total_tokens_est,
            "span_count": manifest.span_count,
            "section_count": cmap.total_sections,
            "ingest_seconds": round(ingest_s, 4),
            "ingest_tokens_per_sec": round(manifest.total_tokens_est / ingest_s, 1),
            "hierarchy_seconds": round(hier_s, 4),
            "peak_tracemalloc_mb": round(peak_overall_bytes / (1024 * 1024), 2),
            "peak_ingest_tracemalloc_mb": round(peak_ingest_bytes / (1024 * 1024), 2),
            "tasks": {
                "multi_needle_1m": {
                    "found": needles_found,
                    "total": len(needle_queries),
                    "passed": needles_found == len(needle_queries),
                    "p50_ms": round(statistics.median(needle_lat_ms), 2),
                    "max_ms": round(max(needle_lat_ms), 2),
                },
                "global_enumeration_1m": {
                    "enumerated": len(bnd_enum.enumerated_records),
                    "expected": num_planted_routes,
                    "passed": (
                        len(bnd_enum.enumerated_records) == num_planted_routes
                        and bnd_enum.completeness_satisfied
                    ),
                    "elapsed_ms": round(enum_ms, 2),
                },
                "global_aggregation_1m": {
                    "numeric_sum": metrics.get("numeric_sum"),
                    "expected_sum": expected_sum,
                    "group_counts": metrics.get("group_counts"),
                    "expected_groups": expected_groups,
                    "passed": (
                        math.isclose(
                            float(metrics.get("numeric_sum", 0.0)), expected_sum, rel_tol=1e-9
                        )
                        and metrics.get("group_counts") == expected_groups
                    ),
                    "elapsed_ms": round(agg_ms, 2),
                },
                "contradiction_audit_1m": {
                    "contradictions": len(bnd_audit.contradictions),
                    "passed": len(bnd_audit.contradictions) >= 1
                    and bnd_audit.completeness_satisfied,
                    "elapsed_ms": round(audit_ms, 2),
                },
                "needle_chain_1m": {
                    "graph_paths": len(bnd_chain.graph_paths),
                    "bundle_items": len(bnd_chain.items),
                    "passed": len(bnd_chain.graph_paths) >= 1 and len(bnd_chain.items) >= 2,
                    "elapsed_ms": round(chain_ms, 2),
                },
            },
        }
        report["all_passed"] = all(t["passed"] for t in report["tasks"].values())
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="HBLLM Phase P2.5 1M Deterministic Benchmark")
    parser.add_argument("--tokens", type=int, default=1_050_000)
    parser.add_argument("--routes", type=int, default=48)
    args = parser.parse_args()
    result = run_large_io_1m_benchmark(target_tokens=args.tokens, num_planted_routes=args.routes)
    print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""CLI Runner & Comparative Scorecard for HBLLM Evidence vs. Conventional RAG.

Usage::

    python -m benchmarks.evidence.runner --dataset all --systems rag,hcir_current
    python -m benchmarks.evidence.runner --dataset aec_project_pilot_v1 --systems rag,hcir_current --json-out reports/evidence/baseline_day0.json
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from benchmarks.evidence.datasets import get_benchmark_collections
from benchmarks.evidence.hcir_adapter import (
    CurrentHCIRBaselineAdapter,
    Step2HCIRAdapter,
    Step3AHCIRAdapter,
)
from benchmarks.evidence.messy_suite import run_messy_enterprise_benchmark
from benchmarks.evidence.rag_baseline import ConventionalChunkedRAGBaseline
from benchmarks.evidence.schema import (
    BenchmarkCollection,
    CollectionScore,
    SystemPrediction,
    score_collection,
)
from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.reasoning.quantitative_conflicts import (
    AcceptanceTolerancePolicy,
    CollectionConflictAnalyzer,
    index_collection_claims,
)
from hbllm.hcir.stores.claim_store import SQLiteClaimStore
from hbllm.hcir.stores.span_store import ApprovalStatus, InMemorySpanStore, ingest_text


class EvidenceBenchmarkRunner(Protocol):
    system_name: str

    def run_collection(self, collection: BenchmarkCollection) -> dict[str, SystemPrediction]: ...


_SYSTEM_FACTORIES: dict[str, Any] = {
    "rag": ConventionalChunkedRAGBaseline,
    "hcir_current": CurrentHCIRBaselineAdapter,
    "hcir_step2": Step2HCIRAdapter,
    "hcir_step3a": Step3AHCIRAdapter,
}

_METHODOLOGY_AND_LIMITATIONS: dict[str, Any] = {
    "methodology": (
        "All systems are evaluated on identical multi-document collections with deterministic "
        "exact-substring ground-truth anchors, 4-way conflict taxonomy labels, and temporal as-of queries."
    ),
    "limitations": [
        "Conventional RAG baseline uses fixed 600-char overlapping chunks with L2 TF-IDF cosine vectors "
        "(zero external API dependency); an embed_fn hook is provided for external dense models.",
        "Current datasets (8 docs / 10 questions each) use clean structured Markdown and do not yet "
        "measure noisy OCR PDF table extraction or multilingual paraphrase recall.",
        "hcir_current reflects the pre-Foundation-Milestone single-document LargeIOService baseline "
        "before multi-document collections, cross-doc graph edges, and unit/temporal conflict reasoning.",
    ],
}


def evaluate_system(
    runner: EvidenceBenchmarkRunner,
    collection: BenchmarkCollection,
) -> CollectionScore:
    """Run *runner* on *collection* while measuring peak Python memory allocation."""
    tracemalloc.start()
    try:
        preds = runner.run_collection(collection)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return score_collection(
        system_name=runner.system_name,
        collection=collection,
        predictions=preds,
        peak_memory_mb=peak_bytes / (1024.0 * 1024.0),
    )


def format_comparison_table(scores: Sequence[CollectionScore]) -> str:
    """Render a concise Markdown scorecard comparing systems across collections."""
    lines = [
        "| Collection | System | AnsRecall | EvidRecall | CitePrec | ConflictF1 | NonContrFP | LineageAcc | Mean(ms) | PeakMB | LLMTokens |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scores:
        lines.append(
            f"| {s.collection_id} | {s.system_name} | {s.answer_term_recall:.4f} | "
            f"{s.evidence_recall:.4f} | {s.citation_precision:.4f} | {s.conflict_f1:.4f} | "
            f"{s.non_contradiction_fp} | {s.lineage_classification_accuracy:.4f} | "
            f"{s.mean_latency_ms:.2f} | {s.peak_memory_mb:.2f} | {s.total_llm_tokens} |"
        )
    return "\n".join(lines)


def run_scale_benchmark(doc_count: int = 100) -> dict[str, Any]:
    """Benchmark cold (on-the-fly) vs. warm (``hcir_claims``) GLOBAL_AUDIT at *doc_count* scale."""
    n_docs = max(4, int(doc_count))
    store = InMemorySpanStore()
    hier = HierarchicalCorpusIndex(use_native_graph=True)
    claim_store = SQLiteClaimStore(":memory:")
    tenant_id = "scale_tenant"
    project_id = "proj_scale"
    collection_id = "col_scale"

    try:
        for i in range(n_docs):
            doc_id = f"spec-{i:04d}"
            rate = 100 + (i % 5) * 10
            ttl = 15 + (i % 3) * 5
            pressure = 40 if i % 20 == 0 else 35
            text = (
                f"# Specification {i:04d}\n\n"
                f"## Performance Limits\n"
                f"Maximum request throughput limit: {rate} req/s.\n"
                f"Token session validity window: {ttl} min.\n\n"
                f"## Structural Design Criteria\n"
                f"Specified design strength parameter f'c = {pressure} MPa.\n"
                f"Inspection response SLA: {24 + (i % 4)} hours.\n"
            )
            ingest_text(
                store,
                text,
                tenant_id=tenant_id,
                doc_id=doc_id,
                claim_store=claim_store,
                project_id=project_id,
                collection_id=collection_id,
                revision_id="rev-1",
                doc_lineage_id=f"lin-{i:04d}",
                effective_from="2026-01-01",
                approval_status=ApprovalStatus.APPROVED,
            )

        hier.build_collection_from_span_store(
            store,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
        )

        analyzer = CollectionConflictAnalyzer()
        policy = AcceptanceTolerancePolicy()

        t_cold0 = time.perf_counter()
        cold_claims, cold_conflicts = analyzer.analyze_collection(
            store,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            hierarchical_index=hier,
            claim_store=None,
            tolerance_policy=policy,
        )
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0

        t_idx0 = time.perf_counter()
        indexed_count = index_collection_claims(
            store,
            claim_store,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
        )
        index_ms = (time.perf_counter() - t_idx0) * 1000.0

        t_warm0 = time.perf_counter()
        warm_claims, warm_conflicts = analyzer.analyze_collection(
            store,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            hierarchical_index=hier,
            claim_store=claim_store,
            tolerance_policy=policy,
        )
        warm_ms = (time.perf_counter() - t_warm0) * 1000.0

        nav = ContextNavigatorOperator(span_store=store, hierarchical_index=hier)
        t_nav0 = time.perf_counter()
        bundle, _ = nav.navigate_collection(
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            query="Audit numerical conflicts across active specifications.",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            claim_store=claim_store,
            tolerance_policy=policy,
        )
        navigator_warm_ms = (time.perf_counter() - t_nav0) * 1000.0

        return {
            "doc_count": n_docs,
            "cold_claims": len(cold_claims),
            "warm_claims": len(warm_claims),
            "indexed_claims": indexed_count,
            "cold_conflicts": len(cold_conflicts),
            "warm_conflicts": len(warm_conflicts),
            "cold_audit_ms": round(cold_ms, 3),
            "index_claims_ms": round(index_ms, 3),
            "warm_audit_ms": round(warm_ms, 3),
            "navigator_warm_audit_ms": round(navigator_warm_ms, 3),
            "speedup_ratio": round(cold_ms / max(warm_ms, 1e-6), 2),
            "bundle_items": len(bundle.items),
        }
    finally:
        claim_store.close()


def run_benchmark(
    *,
    dataset: str = "all",
    systems: Sequence[str] = ("rag", "hcir_current"),
    json_out: str | Path | None = None,
    scale_docs: int = 0,
    messy: bool = False,
) -> dict[str, Any]:
    """Execute requested systems across selected benchmark datasets."""
    collections = get_benchmark_collections()
    if dataset == "all":
        selected_cols = list(collections.values())
    elif dataset in collections:
        selected_cols = [collections[dataset]]
    else:
        available = ", ".join(sorted(collections))
        raise ValueError(f"Unknown dataset '{dataset}'. Available: all, {available}")

    scores: list[CollectionScore] = []
    for sys_key in systems:
        factory = _SYSTEM_FACTORIES.get(sys_key)
        if factory is None:
            raise ValueError(
                f"Unknown system '{sys_key}'. Available: {', '.join(sorted(_SYSTEM_FACTORIES))}"
            )
        runner = factory()
        for col in selected_cols:
            scores.append(evaluate_system(runner, col))

    report: dict[str, Any] = {
        "scores": [asdict(s) for s in scores],
        **_METHODOLOGY_AND_LIMITATIONS,
    }
    if scale_docs > 0:
        report["scale_benchmark"] = run_scale_benchmark(scale_docs)
    if messy:
        report["messy_benchmark"] = run_messy_enterprise_benchmark()
    if json_out is not None:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HBLLM Evidence vs. Conventional RAG Benchmark")
    parser.add_argument(
        "--dataset", default="all", help="all | sw_arch_pilot_v1 | aec_project_pilot_v1"
    )
    parser.add_argument(
        "--systems",
        default="rag,hcir_current",
        help="Comma-separated: rag,hcir_current,hcir_step2,hcir_step3a",
    )
    parser.add_argument(
        "--scale-docs",
        type=int,
        default=0,
        help="Run cold vs warm GLOBAL_AUDIT scale benchmark for N docs",
    )
    parser.add_argument(
        "--messy",
        action="store_true",
        help="Run 30-doc 5-format messy enterprise benchmark v2",
    )
    parser.add_argument("--json-out", default="", help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    report = run_benchmark(
        dataset=args.dataset,
        systems=systems,
        json_out=args.json_out or None,
        scale_docs=args.scale_docs,
        messy=args.messy,
    )
    score_objs = [
        CollectionScore(
            system_name=item["system_name"],
            collection_id=item["collection_id"],
            question_count=item["question_count"],
            answer_term_recall=item["answer_term_recall"],
            evidence_recall=item["evidence_recall"],
            citation_precision=item["citation_precision"],
            conflict_precision=item["conflict_precision"],
            conflict_recall=item["conflict_recall"],
            conflict_f1=item["conflict_f1"],
            non_contradiction_fp=item["non_contradiction_fp"],
            lineage_classification_accuracy=item["lineage_classification_accuracy"],
            mean_latency_ms=item["mean_latency_ms"],
            p95_latency_ms=item["p95_latency_ms"],
            peak_memory_mb=item["peak_memory_mb"],
            total_llm_tokens=item["total_llm_tokens"],
            category_breakdown=item["category_breakdown"],
        )
        for item in report["scores"]
    ]
    print(format_comparison_table(score_objs))
    if "scale_benchmark" in report:
        sb = report["scale_benchmark"]
        print(
            f"\nScale Benchmark ({sb['doc_count']} docs, {sb['indexed_claims']} indexed claims, "
            f"{sb['warm_conflicts']} conflicts): cold={sb['cold_audit_ms']} ms, "
            f"index={sb['index_claims_ms']} ms, warm={sb['warm_audit_ms']} ms, "
            f"navigator_warm={sb['navigator_warm_audit_ms']} ms, speedup={sb['speedup_ratio']}x"
        )
    if "messy_benchmark" in report:
        mb = report["messy_benchmark"]
        print(
            f"\nMessy Multi-Format Benchmark v2 ({mb['doc_count']} docs {mb['format_counts']}, "
            f"{mb['query_count']} queries): answer_recall={mb['answer_recall']}, "
            f"evidence_recall={mb['evidence_recall']}, conflict_accuracy={mb['conflict_accuracy']}, "
            f"abstention_accuracy={mb['abstention_accuracy']}, "
            f"page_attribution={mb['page_attribution_accuracy']}, "
            f"mean_latency={mb['mean_latency_ms']} ms, p95={mb['p95_latency_ms']} ms, "
            f"llm_tokens={mb['llm_tokens_used']}"
        )
    if args.json_out:
        print(f"\nReport written to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

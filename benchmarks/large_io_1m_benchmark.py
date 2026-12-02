"""Phase P2.5 / P3 / P4 Large-Scale Input & Output Benchmark Suite.

Runs natively in deterministic ``no_llm`` mode (0 LLM tokens) and optional
``bounded_llm`` mode (strictly ``<= 16,384`` tokens per transducer call):

Input suites (1M+ streamed tokens):
1. ``multi_needle_1m``: Exact recall & provenance across distant spans (~1M+ tokens apart).
2. ``global_enumeration_1m``: Exhaustive partition sweep with zero ``top_k`` truncation.
3. ``global_aggregation_1m``: Deterministic map-reduce count/sum/group metrics across corpus.
4. ``contradiction_audit_1m``: Conflict detection across 700k+ token separation.
5. ``needle_chain_1m``: Multi-hop ``DEFINES -> REFERENCES -> DEPENDS_ON`` traversal.

Output suites (P3/P4):
6. ``repo_synthesis_50k``: Multi-module Python + JSON + Markdown DAG with all contract
   validation, compiler check, and targeted single-unit local repair.
7. ``large_output_500k_plus``: Checkpoint/resume 500k+ token out-of-core compilation +
   streaming serialization without holding full text buffers in memory.

Run directly::

    python -m benchmarks.large_io_1m_benchmark --tokens 1050000 --mode no_llm
    python -m benchmarks.large_io_1m_benchmark --tokens 1050000 --mode compare --simulated-transducer
"""

from __future__ import annotations

import argparse
import ast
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
from hbllm.hcir.planning import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    ContractKind,
    ContractRegistry,
    DeterministicArtifactSynthesizer,
    OutputCompiler,
    OutputContract,
    SynthesisContext,
    serialize_files,
    stream_serialize,
)
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.stores import HybridSpanIndex, SQLiteSpanStore, ingest_stream
from plugins.llm_scaffold import (
    BoundedArtifactUnitSynthesizer,
    BoundedEvidenceRealizer,
    BoundedLLMTransducerProvider,
)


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


class _RepairProbeSynthesizer(DeterministicArtifactSynthesizer):
    """Injects a single localized fault on attempt 1 of module 3 to benchmark P3 local repair."""

    def synthesize(self, context: SynthesisContext) -> str:
        if context.unit.unit_id == "mod_03" and context.attempt_number == 1:
            return "# Broken attempt 1 missing required symbol and using legacy_alias\n"
        return super().synthesize(context)


def _run_repo_synthesis_50k(
    store: SQLiteSpanStore,
    *,
    transducer: BoundedLLMTransducerProvider | None = None,
) -> dict[str, Any]:
    """Synthesize a ~52k-token multi-module Python/JSON/Markdown repo with repair & verification."""
    t0 = time.perf_counter()
    reg = ContractRegistry()
    tenant = "bench_p3"
    reg.register(
        OutputContract(
            contract_id="glob_term",
            tenant_id=tenant,
            kind=ContractKind.TERMINOLOGY,
            target_unit_ids=(),
            spec={"canonical": "session_token", "forbidden_aliases": ["legacy_alias"]},
        )
    )
    specs: list[ArtifactUnitSpec] = []
    # 12 Python modules (~4,200 tokens each = ~50,400 tokens) + 1 JSON + 1 Markdown summary
    for i in range(12):
        uid = f"mod_{i:02d}"
        sym = f"execute_stage_{i:02d}"
        deps = (f"mod_{i - 1:02d}",) if i > 0 else ()
        specs.append(
            ArtifactUnitSpec(
                unit_id=uid,
                title=f"Pipeline Stage {i:02d}",
                ordinal=i,
                artifact_format=ArtifactFormat.PYTHON,
                dependencies=deps,
                target_tokens_est=4200,
                exported_symbols=(sym,),
                file_path=f"src/stage_{i:02d}.py",
            )
        )
        reg.register(
            OutputContract(
                contract_id=f"sym_{uid}",
                tenant_id=tenant,
                kind=ContractKind.SYMBOL,
                target_unit_ids=(uid,),
                spec={"required_symbols": [sym]},
            )
        )
    specs.append(
        ArtifactUnitSpec(
            unit_id="manifest_json",
            title="Manifest",
            ordinal=12,
            artifact_format=ArtifactFormat.JSON,
            dependencies=("mod_11",),
            file_path="manifest.json",
        )
    )
    specs.append(
        ArtifactUnitSpec(
            unit_id="repo_readme",
            title="Architecture Summary",
            ordinal=13,
            artifact_format=ArtifactFormat.MARKDOWN,
            dependencies=("manifest_json",),
            target_tokens_est=1500,
            file_path="README.md",
        )
    )
    bp = ArtifactBlueprint(
        blueprint_id="bp_repo_50k",
        tenant_id=tenant,
        doc_id="repo_50k",
        title="50k Multi-File Verified Repo",
        target_format=ArtifactFormat.PYTHON,
        units=tuple(specs),
    )

    synth: Any = (
        BoundedArtifactUnitSynthesizer(transducer)
        if transducer is not None
        else _RepairProbeSynthesizer()
    )
    compiler = OutputCompiler(
        contract_registry=reg, synthesizer=synth, max_workers=4, max_repairs_per_unit=2
    )
    res = compiler.compile_blueprint(bp, span_store=store, keep_in_memory=False)
    files = serialize_files(res, span_store=store)
    ast_ok = all(
        (ast.parse(body) is not None) if path.endswith(".py") else True
        for path, body in files.items()
    )
    json_ok = isinstance(json.loads(files["manifest.json"]), dict)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "total_tokens_est": res.total_tokens_est,
        "files_count": len(files),
        "verified_count": res.verified_count,
        "repairs": res.total_repairs,
        "ast_and_json_valid": ast_ok and json_ok,
        "passed": res.passed and res.total_tokens_est >= 50_000 and ast_ok and json_ok,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _run_large_output_500k_plus(store: SQLiteSpanStore) -> dict[str, Any]:
    """Compile and stream a 520k+ token output out-of-core via checkpoint/resume."""
    t0 = time.perf_counter()
    reg = ContractRegistry()
    tenant = "bench_500k"
    specs: list[ArtifactUnitSpec] = []
    for i in range(56):
        deps = (f"sec_{i - 14:02d}",) if i >= 14 else ()
        specs.append(
            ArtifactUnitSpec(
                unit_id=f"sec_{i:02d}",
                title=f"Monograph Section {i:02d}",
                ordinal=i,
                artifact_format=ArtifactFormat.MARKDOWN,
                dependencies=deps,
                target_tokens_est=9500,
            )
        )
        reg.register(
            OutputContract(
                contract_id=f"md_{i:02d}",
                tenant_id=tenant,
                kind=ContractKind.FORMAT,
                target_unit_ids=(f"sec_{i:02d}",),
                spec={"format": "markdown", "require_heading": True},
            )
        )
    bp = ArtifactBlueprint(
        blueprint_id="bp_out_500k",
        tenant_id=tenant,
        doc_id="monograph_500k_bench",
        title="500k+ Out-of-Core Monograph",
        target_format=ArtifactFormat.MARKDOWN,
        units=tuple(specs),
    )
    compiler = OutputCompiler(contract_registry=reg, max_workers=4, max_repairs_per_unit=1)
    partial = compiler.compile_blueprint(
        bp, span_store=store, stop_after_wave=1, keep_in_memory=False
    )
    final = compiler.compile_blueprint(
        bp, span_store=store, resume_from=partial, keep_in_memory=False
    )
    streamed_chars = sum(len(chunk) for chunk in stream_serialize(final, span_store=store))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "total_tokens_est": final.total_tokens_est,
        "verified_count": final.verified_count,
        "resumed_count": final.resumed_count,
        "streamed_chars": streamed_chars,
        "passed": final.passed
        and final.total_tokens_est >= 500_000
        and streamed_chars >= 2_000_000,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _make_simulated_transducer() -> BoundedLLMTransducerProvider:
    def _sim_transport(messages: list[dict[str, str]], max_tokens: int, temperature: float) -> str:
        payload = json.loads(messages[1]["content"])
        state = payload.get("state") or {}
        if "unit_id" in state:
            uid = str(state["unit_id"])
            fmt = str(state.get("format", "markdown"))
            if fmt == "json":
                return json.dumps({"unit_id": uid, "status": "ok"})
            if fmt == "python":
                # Deterministic transducer stub ensuring contract satisfaction cleanly
                ctx = SynthesisContext(
                    blueprint_id="sim",
                    tenant_id="sim",
                    unit=ArtifactUnitSpec(
                        unit_id=uid,
                        title=str(state.get("title", uid)),
                        ordinal=0,
                        artifact_format=ArtifactFormat.PYTHON,
                        target_tokens_est=4200,
                        exported_symbols=(f"execute_stage_{uid.split('_')[-1]}",)
                        if uid.startswith("mod_")
                        else (),
                    ),
                    contract_slice="",
                    upstream_exports={},
                    seam_tail="",
                    evidence_brief="",
                )
                return DeterministicArtifactSynthesizer().synthesize(ctx)
            return f"# {state.get('title', uid)}\n\nVerified bounded synthesis for `{uid}`.\n"
        query = state.get("query", "")
        brief = state.get("brief", "")
        return f"Grounded summary for '{query}': {brief[:400]}"

    return BoundedLLMTransducerProvider(max_context_tokens=8192, transport_fn=_sim_transport)


def run_large_io_1m_benchmark(
    *,
    target_tokens: int = 1_050_000,
    num_planted_routes: int = 48,
    work_dir: Path | None = None,
    mode: str = "no_llm",
    base_url: str | None = None,
    model: str | None = None,
    simulated_transducer: bool = False,
    include_outputs: bool = True,
) -> dict[str, Any]:
    """Run P2.5 input + P3 output suites under ``no_llm`` or ``bounded_llm`` mode."""
    tokens_per_chunk = 7_500
    num_chunks = max(16, (int(target_tokens) + tokens_per_chunk - 1) // tokens_per_chunk)

    transducer: BoundedLLMTransducerProvider | None = None
    if mode == "bounded_llm":
        if simulated_transducer or not base_url:
            transducer = _make_simulated_transducer()
        else:
            transducer = BoundedLLMTransducerProvider(
                base_url=base_url, model=model, max_context_tokens=8192
            )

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
        realizer = BoundedEvidenceRealizer(transducer)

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
            thought = realizer.realize(bnd)
            needle_lat_ms.append((time.perf_counter() - tq0) * 1000.0)
            if any(nq in it.text_excerpt for it in bnd.items) and thought.conclusion:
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

        tasks: dict[str, Any] = {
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
                "numeric_sum": bnd_agg.aggregated_metrics.get("numeric_sum"),
                "expected_sum": meta["expected_sum_fn"](),
                "group_counts": bnd_agg.aggregated_metrics.get("group_counts"),
                "expected_groups": meta["expected_groups_fn"](),
                "passed": (
                    math.isclose(
                        float(bnd_agg.aggregated_metrics.get("numeric_sum", 0.0)),
                        meta["expected_sum_fn"](),
                        rel_tol=1e-9,
                    )
                    and bnd_agg.aggregated_metrics.get("group_counts")
                    == meta["expected_groups_fn"]()
                ),
                "elapsed_ms": round(agg_ms, 2),
            },
            "contradiction_audit_1m": {
                "contradictions": len(bnd_audit.contradictions),
                "passed": len(bnd_audit.contradictions) >= 1 and bnd_audit.completeness_satisfied,
                "elapsed_ms": round(audit_ms, 2),
            },
            "needle_chain_1m": {
                "graph_paths": len(bnd_chain.graph_paths),
                "bundle_items": len(bnd_chain.items),
                "passed": len(bnd_chain.graph_paths) >= 1 and len(bnd_chain.items) >= 2,
                "elapsed_ms": round(chain_ms, 2),
            },
        }

        if include_outputs:
            tasks["repo_synthesis_50k"] = _run_repo_synthesis_50k(store, transducer=transducer)
            tasks["large_output_500k_plus"] = _run_large_output_500k_plus(store)

        _, peak_overall_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        report: dict[str, Any] = {
            "mode": mode,
            "llm_tokens_used": transducer.total_tokens_consumed if transducer is not None else 0,
            "max_prompt_tokens_observed": transducer.last_prompt_tokens
            if transducer is not None
            else 0,
            "total_bytes": manifest.total_bytes,
            "total_tokens_est": manifest.total_tokens_est,
            "span_count": manifest.span_count,
            "section_count": cmap.total_sections,
            "ingest_seconds": round(ingest_s, 4),
            "ingest_tokens_per_sec": round(manifest.total_tokens_est / ingest_s, 1),
            "hierarchy_seconds": round(hier_s, 4),
            "peak_tracemalloc_mb": round(peak_overall_bytes / (1024 * 1024), 2),
            "peak_ingest_tracemalloc_mb": round(peak_ingest_bytes / (1024 * 1024), 2),
            "tasks": tasks,
        }
        report["all_passed"] = all(t["passed"] for t in tasks.values())
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="HBLLM Large-I/O Benchmark (P2.5 / P3 / P4)")
    parser.add_argument("--tokens", type=int, default=1_050_000)
    parser.add_argument("--routes", type=int, default=48)
    parser.add_argument("--mode", choices=("no_llm", "bounded_llm", "compare"), default="no_llm")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--simulated-transducer", action="store_true")
    parser.add_argument("--skip-outputs", action="store_true")
    args = parser.parse_args()

    modes = ["no_llm", "bounded_llm"] if args.mode == "compare" else [args.mode]
    reports = [
        run_large_io_1m_benchmark(
            target_tokens=args.tokens,
            num_planted_routes=args.routes,
            mode=m,
            base_url=args.base_url,
            model=args.model,
            simulated_transducer=args.simulated_transducer,
            include_outputs=not args.skip_outputs,
        )
        for m in modes
    ]
    payload: Any = reports[0] if len(reports) == 1 else {"comparison": reports}
    print(json.dumps(payload, indent=2))
    if not all(r["all_passed"] for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Live 1,000-doc Hugging Face Multi-Dataset Pilot Benchmark (0 LLM tokens).

Streams a ~1,000-document curriculum across curated Hugging Face datasets
(`openstax_books`, `cosmopedia_openstax`, `wikipedia_simple`, `fineweb_edu`,
`sciq`, `gsm8k`, `hendrycks_math`) into Pure-HCIR memory, then evaluates:
1. Ingestion throughput & proposition consolidation across all 4 families
2. Cross-dataset SciQ grounded support retrieval & QA accuracy
3. HybridSpanIndex multi-signal retrieval across OpenStax / Wikipedia / FineWeb-Edu
4. Contradiction auditing and zero external LLM token usage

Run:
    HBLLM_DATABASE_URL="" .venv/bin/python -m benchmarks.hf_curriculum_pilot_benchmark
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_hf_trainer import (
    HFHCIRTrainer,
    HFTrainingStats,
    config_from_preset,
)

# Balanced ~1,000-doc allocation across all 4 chosen HF curriculum families:
_PILOT_QUOTAS: tuple[tuple[str, int], ...] = (
    ("openstax_books", 150),
    ("cosmopedia_openstax", 150),
    ("wikipedia_simple", 200),
    ("fineweb_edu", 200),
    ("sciq", 150),
    ("gsm8k", 75),
    ("hendrycks_math", 75),
)


def run_pilot(*, persist_dir: str | None = None, verbose: bool = True) -> dict[str, Any]:
    """Stream ~1,000 live HF records into HCIR and evaluate SciQ QA + span retrieval."""
    t0 = time.perf_counter()
    world_id = "hf_pilot_1k"
    tenant_id = "pilot"
    trainer = HFHCIRTrainer()

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id=world_id,
            tenant_id=tenant_id,
            memory_dir=persist_dir,
            enable_grounding=False,
            enable_brain_llm=False,
            enable_logging=False,
        )
    )
    try:
        # Collect 25 SciQ support+question probes alongside the SciQ training rows via fast HTTP streaming.
        sciq_eval_pairs: list[dict[str, str]] = []
        sciq_raw_rows: list[dict[str, Any]] = []
        for row in trainer.iter_raw_rows(config_from_preset("sciq", max_docs=250)):
            support = str(row.get("support") or "").strip()
            q = str(row.get("question") or "").strip()
            ans = str(row.get("correct_answer") or "").strip()
            if not support or len(support) < 40:
                continue
            sciq_raw_rows.append(row)
            if len(sciq_eval_pairs) < 25 and q and ans:
                sciq_eval_pairs.append({"question": q, "answer": ans, "support": support})
            if len(sciq_raw_rows) >= 220:
                break

        configs = [
            config_from_preset(
                name,
                max_docs=quota,
                max_chars=25_000,
                max_propositions=8_000,
                batch_size=250,
                max_sections_per_doc=30 if name == "openstax_books" else None,
                world_id=world_id,
                tenant_id=tenant_id,
                audit_contradictions=(idx == len(_PILOT_QUOTAS) - 1),
            )
            for idx, (name, quota) in enumerate(_PILOT_QUOTAS)
        ]
        sources = [sciq_raw_rows if name == "sciq" else None for name, _ in _PILOT_QUOTAS]

        def _on_done(st: HFTrainingStats) -> None:
            if verbose:
                print(
                    f"  [hf-pilot] {st.dataset_name:35s} docs={st.docs_ingested:3d} "
                    f"spans={st.spans_indexed:4d} props={st.propositions_committed:4d} "
                    f"nodes={st.concepts_created:4d}",
                    flush=True,
                )

        report = trainer.train_curriculum(
            configs,
            system=sys_obj,
            record_sources=sources,
            on_dataset_done=_on_done,
        )

        # Evaluate grounded retrieval & QA over the 25 SciQ probes
        hybrid_idx = sys_obj.services.hybrid_span_index
        span_store = sys_obj.services.span_store
        span_hits = 0
        answer_in_top_spans = 0
        dialogue_answered = 0
        for item in sciq_eval_pairs:
            q = item["question"]
            ans_toks = [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", item["answer"])] or [
                item["answer"].lower()
            ]
            if hybrid_idx is not None:
                hits = hybrid_idx.query(tenant_id=tenant_id, query_text=q, top_k=5)
                if hits:
                    span_hits += 1
                    joined = " ".join(
                        span_store.read_span_text(tenant_id, h.span_id, include_overlap=False) or ""
                        for h in hits
                    ).lower()
                    if any(tok in joined for tok in ans_toks):
                        answer_in_top_spans += 1
            turn = sys_obj.process_dialogue(q)
            if getattr(turn, "is_success", False) and (turn.response_text or "").strip():
                if any(tok in turn.response_text.lower() for tok in ans_toks):
                    dialogue_answered += 1

        # Cross-family keyword probes over Unified HybridSpanIndex
        cross_family_queries = (
            "electric potential capacitance",
            "photosynthesis chloroplast",
            "roman empire wikipedia",
            "equation algebra solve",
        )
        cross_family_hits = 0
        if hybrid_idx is not None:
            for cq in cross_family_queries:
                if hybrid_idx.query(tenant_id=tenant_id, query_text=cq, top_k=3):
                    cross_family_hits += 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        n_sciq = max(1, len(sciq_eval_pairs))
        return {
            "world_id": world_id,
            "total_docs_ingested": report.total_docs_ingested,
            "total_spans_indexed": report.total_spans_indexed,
            "total_sentences_scanned": report.total_sentences_scanned,
            "total_propositions_committed": report.total_propositions_committed,
            "total_concepts_created": report.total_concepts_created,
            "sciq_eval_count": len(sciq_eval_pairs),
            "sciq_span_hit_rate": round(span_hits / n_sciq, 4),
            "sciq_answer_in_top5_spans_rate": round(answer_in_top_spans / n_sciq, 4),
            "sciq_dialogue_answer_rate": round(dialogue_answered / n_sciq, 4),
            "cross_family_retrieval_hits": f"{cross_family_hits}/{len(cross_family_queries)}",
            "elapsed_ms": elapsed_ms,
            "llm_tokens": 0,
            "per_dataset": [
                {
                    "dataset": s.dataset_name,
                    "docs": s.docs_ingested,
                    "spans": s.spans_indexed,
                    "sentences": s.sentences_scanned,
                    "propositions": s.propositions_committed,
                    "nodes_committed": s.concepts_created,
                }
                for s in report.per_dataset
            ],
        }
    finally:
        sys_obj.close()


def main() -> int:
    summary = run_pilot()
    print(json.dumps(summary, indent=2))
    return 0 if summary["total_docs_ingested"] >= 900 else 1


if __name__ == "__main__":
    raise SystemExit(main())

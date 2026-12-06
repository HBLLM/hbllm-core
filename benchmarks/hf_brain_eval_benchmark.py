"""Held-Out LLM-Benchmark Evaluation for the Trained HF Pure-HCIR Brain (`0` LLM tokens).

Evaluates a persisted `memory_dir` (default: `data/hf_trained_brain`) strictly on
UNSEEN held-out `test` splits (`sciq`, `ARC-Challenge`, `gsm8k`, `hendrycks_math`, `mmlu`)
without touching or mutating the trained knowledge stores.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.stores.span_store import SQLiteSpanStore
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

_DS_SERVER_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_WORD_RE = re.compile(r"[a-z0-9]{3,}")


def _fetch_hf_test_rows(dataset: str, subset: str, split: str, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    offset = 0
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        while len(rows) < limit:
            page_len = min(100, limit - len(rows))
            resp = client.get(
                _DS_SERVER_ROWS_URL,
                params={
                    "dataset": dataset,
                    "config": subset,
                    "split": split,
                    "offset": offset,
                    "length": page_len,
                },
            )
            if resp.status_code >= 400:
                break
            batch = resp.json().get("rows") or []
            if not batch:
                break
            rows.extend(item["row"] for item in batch if isinstance(item, dict) and "row" in item)
            offset += len(batch)
            if len(batch) < page_len:
                break
    return rows


def _token_overlap(a: str, b: str) -> float:
    ta = set(_WORD_RE.findall(a.lower()))
    tb = set(_WORD_RE.findall(b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta))


def _score_mc_choices(
    *,
    question: str,
    choice_texts: Sequence[str],
    gold_idx: int,
    hybrid_idx: HybridSpanIndex,
    span_store: SQLiteSpanStore,
    tenant_id: str,
) -> tuple[bool, bool, bool]:
    """Score one multiple-choice item against retrieved evidence spans."""
    hits = hybrid_idx.query(tenant_id=tenant_id, query_text=question, top_k=5)
    if not hits:
        return False, False, False

    joined = " ".join(
        span_store.read_span_text(tenant_id, h.span_id, include_overlap=False) or "" for h in hits
    ).lower()
    gold_text = choice_texts[gold_idx].strip()
    gold_toks = _WORD_RE.findall(gold_text.lower()) or [gold_text.lower()]
    answer_in_top5 = any(tok in joined for tok in gold_toks)

    best_idx = 0
    best_score = -1.0
    for c_i, c_text in enumerate(choice_texts):
        c_hits = hybrid_idx.query(
            tenant_id=tenant_id,
            query_text=f"{question} {c_text}",
            top_k=3,
        )
        c_joined = " ".join(
            span_store.read_span_text(tenant_id, h.span_id, include_overlap=False) or ""
            for h in c_hits
        )
        rrf_top = float(c_hits[0].score) if c_hits else 0.0
        cov = _token_overlap(c_text, c_joined)
        score = cov * 2.0 + rrf_top
        if score > best_score:
            best_score = score
            best_idx = c_i
    return True, answer_in_top5, (best_idx == gold_idx)


def evaluate_trained_brain(
    *,
    memory_dir: str | Path = "data/hf_trained_brain",
    world_id: str = "hf_full_brain",
    tenant_id: str = "default",
    n_sciq: int = 40,
    n_arc: int = 40,
    n_mmlu: int = 40,
    n_math: int = 25,
    include_dialogue: bool = True,
) -> dict[str, Any]:
    """Evaluate held-out `test` splits over persisted `spans.db` + `span_index.db` (+ dialogue)."""
    t0 = time.perf_counter()
    mem_path = Path(memory_dir)
    if not (mem_path / "span_index.db").is_file() or not (mem_path / "spans.db").is_file():
        raise FileNotFoundError(f"Trained brain stores not found in {mem_path}")

    span_store = SQLiteSpanStore(mem_path / "spans.db", profile="semantic_memory")
    hybrid_idx = HybridSpanIndex(disk_index_path=mem_path / "span_index.db")
    try:
        total_spans = hybrid_idx.span_count(tenant_id)

        # 1. SciQ held-out test split (4-way MC + answer-in-top5 span rate)
        sciq_rows = _fetch_hf_test_rows("allenai/sciq", "default", "test", n_sciq)
        sciq_hits = sciq_top5 = sciq_mc_ok = 0
        for row in sciq_rows:
            choices = [
                str(row.get("correct_answer") or ""),
                str(row.get("distractor1") or ""),
                str(row.get("distractor2") or ""),
                str(row.get("distractor3") or ""),
            ]
            hit, in_top5, mc_ok = _score_mc_choices(
                question=str(row.get("question") or ""),
                choice_texts=choices,
                gold_idx=0,
                hybrid_idx=hybrid_idx,
                span_store=span_store,
                tenant_id=tenant_id,
            )
            sciq_hits += int(hit)
            sciq_top5 += int(in_top5)
            sciq_mc_ok += int(mc_ok)
        print(f"[eval] sciq_test n={len(sciq_rows)} mc={sciq_mc_ok}", flush=True)

        # 2. ARC-Challenge held-out test split
        arc_rows = _fetch_hf_test_rows("allenai/ai2_arc", "ARC-Challenge", "test", n_arc)
        arc_hits = arc_top5 = arc_mc_ok = arc_valid = 0
        for row in arc_rows:
            ch = row.get("choices") or {}
            labels = [str(x).strip() for x in (ch.get("label") or [])]
            texts = [str(x).strip() for x in (ch.get("text") or [])]
            ans_key = str(row.get("answerKey") or "").strip()
            if ans_key not in labels or not texts:
                continue
            arc_valid += 1
            hit, in_top5, mc_ok = _score_mc_choices(
                question=str(row.get("question") or ""),
                choice_texts=texts,
                gold_idx=labels.index(ans_key),
                hybrid_idx=hybrid_idx,
                span_store=span_store,
                tenant_id=tenant_id,
            )
            arc_hits += int(hit)
            arc_top5 += int(in_top5)
            arc_mc_ok += int(mc_ok)
        print(f"[eval] arc_challenge n={arc_valid} mc={arc_mc_ok}", flush=True)

        # 3. MMLU held-out test split (strictly unseen zero-shot benchmark)
        mmlu_rows = _fetch_hf_test_rows("cais/mmlu", "all", "test", n_mmlu)
        mmlu_hits = mmlu_top5 = mmlu_mc_ok = mmlu_valid = 0
        for row in mmlu_rows:
            texts = [str(x).strip() for x in (row.get("choices") or [])]
            ans_raw = row.get("answer")
            if not isinstance(ans_raw, int) or not (0 <= ans_raw < len(texts)):
                continue
            mmlu_valid += 1
            hit, in_top5, mc_ok = _score_mc_choices(
                question=str(row.get("question") or ""),
                choice_texts=texts,
                gold_idx=ans_raw,
                hybrid_idx=hybrid_idx,
                span_store=span_store,
                tenant_id=tenant_id,
            )
            mmlu_hits += int(hit)
            mmlu_top5 += int(in_top5)
            mmlu_mc_ok += int(mc_ok)
        print(f"[eval] mmlu_test n={mmlu_valid} mc={mmlu_mc_ok}", flush=True)

        # 4. GSM8K + Hendrycks MATH retrieval coverage on held-out test splits
        gsm_rows = _fetch_hf_test_rows("openai/gsm8k", "main", "test", n_math)
        gsm_hits = sum(
            1
            for r in gsm_rows
            if hybrid_idx.query(
                tenant_id=tenant_id, query_text=str(r.get("question") or ""), top_k=5
            )
        )
        math_rows = _fetch_hf_test_rows("EleutherAI/hendrycks_math", "algebra", "test", n_math)
        math_hits = sum(
            1
            for r in math_rows
            if hybrid_idx.query(
                tenant_id=tenant_id, query_text=str(r.get("problem") or ""), top_k=5
            )
        )

        dialogue_qa_ok = 0
        dialogue_eval_n = 0
        if include_dialogue and sciq_rows:
            sys_obj = build_cognitive_system(
                CognitiveSystemConfig(
                    world_id=world_id,
                    tenant_id=tenant_id,
                    memory_dir=str(mem_path),
                    enable_grounding=False,
                    enable_brain_llm=False,
                    enable_logging=False,
                    max_events_per_store=25_000,
                )
            )
            try:
                sample = sciq_rows[:15]
                dialogue_eval_n = len(sample)
                for row in sample:
                    ans = str(row.get("correct_answer") or "").strip().lower()
                    ans_toks = _WORD_RE.findall(ans) or ([ans] if ans else [])
                    turn = sys_obj.process_dialogue(str(row.get("question") or ""))
                    if getattr(turn, "is_success", False) and (turn.response_text or "").strip():
                        resp_low = turn.response_text.lower()
                        if any(t in resp_low for t in ans_toks):
                            dialogue_qa_ok += 1
            finally:
                sys_obj.close()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "memory_dir": str(mem_path),
            "indexed_spans": total_spans,
            "llm_tokens": 0,
            "elapsed_ms": elapsed_ms,
            "sciq_test": {
                "n": len(sciq_rows),
                "span_hit_rate": round(sciq_hits / max(1, len(sciq_rows)), 4),
                "answer_in_top5_rate": round(sciq_top5 / max(1, len(sciq_rows)), 4),
                "mc_accuracy": round(sciq_mc_ok / max(1, len(sciq_rows)), 4),
                "random_baseline": 0.25,
            },
            "arc_challenge_test": {
                "n": arc_valid,
                "span_hit_rate": round(arc_hits / max(1, arc_valid), 4),
                "answer_in_top5_rate": round(arc_top5 / max(1, arc_valid), 4),
                "mc_accuracy": round(arc_mc_ok / max(1, arc_valid), 4),
                "random_baseline": 0.25,
            },
            "mmlu_test_zero_shot": {
                "n": mmlu_valid,
                "span_hit_rate": round(mmlu_hits / max(1, mmlu_valid), 4),
                "answer_in_top5_rate": round(mmlu_top5 / max(1, mmlu_valid), 4),
                "mc_accuracy": round(mmlu_mc_ok / max(1, mmlu_valid), 4),
                "random_baseline": 0.25,
            },
            "gsm8k_test_span_hit_rate": round(gsm_hits / max(1, len(gsm_rows)), 4),
            "hendrycks_math_test_span_hit_rate": round(math_hits / max(1, len(math_rows)), 4),
            "sciq_dialogue_eval": {
                "n": dialogue_eval_n,
                "answer_rate": round(dialogue_qa_ok / max(1, dialogue_eval_n), 4),
            },
        }
    finally:
        span_store.close()
        hybrid_idx.close()


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(
        description="Evaluate trained Pure-HCIR brain on held-out test splits."
    )
    p.add_argument("--memory-dir", default="data/hf_trained_brain")
    p.add_argument("--skip-dialogue", action="store_true")
    args = p.parse_args()
    summary = evaluate_trained_brain(
        memory_dir=args.memory_dir,
        include_dialogue=not args.skip_dialogue,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

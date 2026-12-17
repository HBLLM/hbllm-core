"""Independent Exit Gate D Retrieval & Response Generation Benchmark Evaluator (LICC-024 / LICC-025)."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from hbllm.hcir.capabilities.discourse_composer import DiscourseComposer
from hbllm.hcir.language.core.epistemic_policy import TruthState
from hbllm.hcir.language.core.evidence_retrieval import (
    VerifiedEvidenceRetriever,
    compute_retrieval_metrics,
)
from hbllm.hcir.language.core.response_planner import (
    AtomicClaim,
    OutputFormat,
    OutputMode,
    ResponsePlanner,
    ResponseVerifier,
    TargetAudience,
)
from hbllm.hcir.stores import HybridSpanIndex, InMemorySpanStore, ingest_text
from hbllm.hcir.stores.span_store import ApprovalStatus
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _ingest_bench_doc(
    store: InMemorySpanStore,
    *,
    tenant_id: str,
    doc_id: str,
    text: str,
    project_id: str = "default",
    effective_from: str | None = None,
    doc_metadata: dict[str, Any] | None = None,
) -> None:
    ingest_text(
        store,
        text,
        tenant_id=tenant_id,
        doc_id=doc_id,
        project_id=project_id,
        effective_from=effective_from,
        doc_metadata=doc_metadata,
        target_span_bytes=512,
        min_span_bytes=32,
        overlap_bytes=0,
    )


def run_response_generation_eval() -> dict[str, Any]:
    """Run independent Package D Exit Gate benchmark covering LICC-024 & LICC-025."""
    t0 = time.monotonic()
    checks: list[tuple[str, str, bool]] = []

    # ------------------------------------------------------------------
    # Track 1: Support-Calibrated Evidence Retrieval (LICC-025)
    # ------------------------------------------------------------------
    store = InMemorySpanStore()
    idx = HybridSpanIndex(use_native=True)

    _ingest_bench_doc(
        store,
        tenant_id="bench_d",
        doc_id="metal_alu",
        text="The melting point of aluminum is 660 C under standard atmospheric pressure.",
    )
    _ingest_bench_doc(
        store,
        tenant_id="bench_d",
        doc_id="metal_ti",
        text="The melting point of titanium is 1668 C in vacuum metallurgy.",
    )
    _ingest_bench_doc(
        store,
        tenant_id="bench_d",
        doc_id="stale_v1",
        text="Cluster heartbeat interval is 120 seconds in legacy v1 configs.",
        effective_from="2020-01-01",
    )
    store.update_document_governance("bench_d", "stale_v1", approval_status=ApprovalStatus.APPROVED)
    store.update_document_governance(
        "bench_d", "stale_v1", approval_status=ApprovalStatus.SUPERSEDED
    )
    _ingest_bench_doc(
        store,
        tenant_id="bench_d",
        doc_id="fresh_v2",
        text="Cluster heartbeat interval is 15 seconds in current v2 configs.",
        effective_from="2026-11-15",
    )
    _ingest_bench_doc(
        store,
        tenant_id="bench_d",
        doc_id="restricted_doc",
        text="Vault rotation master cipher uses ChaCha20-Poly1305.",
        project_id="secret_proj",
    )
    _ingest_bench_doc(
        store,
        tenant_id="bench_d",
        doc_id="si_kandy",
        text="මහනුවර ශ්‍රී ලංකාවේ ඓතිහාසික කඳුකර නගරයකි.",
    )
    _ingest_bench_doc(
        store,
        tenant_id="bench_d",
        doc_id="ta_madurai",
        text="மதுரை தமிழ்நாட்டின் பழமையான பண்பாட்டு நகரம் ஆகும்.",
    )

    retriever = VerifiedEvidenceRetriever(span_store=store, hybrid_index=idx)

    # 1a. Supported factual lookup vs distractor unanswerable lookup
    b_ti = retriever.retrieve("What is the melting point of titanium?", tenant_id="bench_d")
    m_ti = compute_retrieval_metrics(b_ti, relevant_doc_ids=["metal_ti"], expected_answerable=True)
    checks.append(
        (
            "retrieval",
            "supported_factual_citation",
            b_ti.is_known
            and m_ti["recall@5"] == 1.0
            and "[Source: metal_ti" in b_ti.synthesized_answer,
        )
    )

    b_unans = retriever.retrieve("What is the melting point of vanadium?", tenant_id="bench_d")
    m_unans = compute_retrieval_metrics(b_unans, expected_answerable=False)
    checks.append(
        (
            "retrieval",
            "distractor_calibrated_abstention",
            (not b_unans.is_known)
            and m_unans["calibrated_abstention"] == 1.0
            and b_unans.calibrated_confidence <= 0.25,
        )
    )

    # Baseline comparison: naive keyword bag without entity anchor would match metal_alu/metal_ti ("melting", "point")
    naive_false_positive = len(b_unans.rejected_distractors) > 0 and (not b_unans.is_known)
    checks.append(("retrieval", "distractor_rejected_vs_naive_hits", naive_false_positive))

    # 1b. Freshness / Superseded gating & ACL isolation
    b_fresh = retriever.retrieve("What is the cluster heartbeat interval?", tenant_id="bench_d")
    checks.append(
        (
            "retrieval",
            "superseded_excluded_fresh_selected",
            b_fresh.is_known and {h.doc_id for h in b_fresh.supporting_hits} == {"fresh_v2"},
        )
    )
    b_acl = retriever.retrieve(
        "What cipher does vault rotation use?",
        tenant_id="bench_d",
        authorized_project_ids=["default"],
    )
    checks.append(("retrieval", "acl_fail_closed", not b_acl.is_known))

    # 1c. Sinhala & Tamil multilingual retrieval
    b_si = retriever.retrieve("මහනුවර නගරය මොකක්ද?", tenant_id="bench_d", language="si")
    b_ta = retriever.retrieve("மதுரை நகரம் என்ன?", tenant_id="bench_d", language="ta")
    checks.append(
        (
            "retrieval",
            "multilingual_si_ta_retrieval",
            b_si.is_known
            and b_si.supporting_hits[0].doc_id == "si_kandy"
            and b_ta.is_known
            and b_ta.supporting_hits[0].doc_id == "ta_madurai",
        )
    )

    # 1d. Contradiction handling via full CognitiveSystem
    sys_c = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="bench_d_conflict",
            tenant_id="bench_c",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        c_store = sys_c.services.span_store
        assert c_store is not None
        _ingest_bench_doc(
            c_store,
            tenant_id="bench_c",
            doc_id="src_1",
            text="Max worker queue size is 64 tasks in cluster mode.",
        )
        _ingest_bench_doc(
            c_store,
            tenant_id="bench_c",
            doc_id="src_2",
            text="Max worker queue size is 256 tasks in cluster mode.",
        )
        c_turn = sys_c.process_dialogue("What is the max worker queue size?")
        checks.append(
            (
                "retrieval",
                "contradiction_calibrates_conflicted_truth",
                c_turn.epistemic_state is not None
                and c_turn.epistemic_state.truth_state == TruthState.CONFLICTED
                and (not c_turn.epistemic_state.is_known)
                and c_turn.epistemic_state.confidence <= 0.40,
            )
        )
    finally:
        sys_c.close()

    # ------------------------------------------------------------------
    # Track 2: Response Planning, Multi-Modal & Verifier (LICC-024)
    # ------------------------------------------------------------------
    planner = ResponsePlanner()
    claims = [
        AtomicClaim(
            "dc1",
            "Photosynthesis",
            "definition",
            "light-driven conversion of carbon dioxide and water into glucose",
            "Photosynthesis is the light-driven conversion of carbon dioxide and water into glucose.",
            evidence_ids=("bio_doc (s1)",),
            confidence=0.95,
        ),
        AtomicClaim(
            "dc2",
            "Photosynthesis",
            "requires",
            "chlorophyll pigments inside thylakoid membranes",
            "Photosynthesis requires chlorophyll pigments inside thylakoid membranes.",
            evidence_ids=("bio_doc (s2)",),
            confidence=0.92,
        ),
        AtomicClaim(
            "dc3",
            "Photosynthesis",
            "causes",
            "oxygen release and ATP synthesis during light reactions",
            "Photosynthesis causes oxygen release and ATP synthesis during light reactions.",
            evidence_ids=("bio_doc (s3)",),
            confidence=0.93,
        ),
        AtomicClaim(
            "dc4",
            "Calvin cycle",
            "enables",
            "carbon fixation into triose phosphates inside the stroma",
            "The Calvin cycle enables carbon fixation into triose phosphates inside the stroma.",
            evidence_ids=("bio_doc (s4)",),
            confidence=0.91,
        ),
    ]

    # 2a. Grounded output fidelity under 100 / 500 / 1000-word budgets (no boilerplate padding)
    length_scores: dict[int, float] = {}
    for target_wc in (100, 500, 1000):
        res = planner.generate(
            topic="Photosynthesis",
            claims=claims,
            mode=OutputMode.DOCUMENT_DRAFT,
            output_format=OutputFormat.PROSE,
            audience=TargetAudience.GENERAL,
            target_word_count=target_wc,
            seed=21,
        )
        wc = len(res.text.split())
        length_scores[target_wc] = res.verification.claim_precision
        ok_len = (
            res.verification.passed
            and res.verification.claim_precision >= 0.99
            and res.verification.claim_coverage >= 0.75
            and wc <= int(target_wc * 1.45)
            and "Analytically, connecting" not in res.text
        )
        checks.append(("generation", f"long_form_{target_wc}_words", ok_len))

    # 2b. Format fidelity: json, table, bullets, code_explanation, instructions
    j_res = planner.generate(topic="Photosynthesis", claims=claims, output_format=OutputFormat.JSON)
    t_res = planner.generate(
        topic="Photosynthesis", claims=claims, output_format=OutputFormat.TABLE
    )
    b_res = planner.generate(
        topic="Photosynthesis", claims=claims, output_format=OutputFormat.BULLETS
    )
    json_ok = j_res.verification.passed and json.loads(j_res.text)["topic"] == "Photosynthesis"
    table_ok = t_res.verification.passed and "| Subject | Relation |" in t_res.text
    bullets_ok = b_res.verification.passed and sum(
        1 for ln in b_res.text.splitlines() if ln.startswith("- ")
    ) >= len(claims)
    checks.append(
        ("generation", "structured_formats_json_table_bullets", json_ok and table_ok and bullets_ok)
    )

    # 2c. Code & instructions formatting
    code_res = planner.generate(
        topic="build_index()",
        claims=[
            AtomicClaim(
                "cd1",
                "build_index()",
                "requires",
                "HybridSpanIndex",
                "`build_index()` delegates sparse and dense writes to `HybridSpanIndex.upsert_spans_batch()`.",
            )
        ],
        output_format=OutputFormat.CODE_EXPLANATION,
    )
    inst_res = planner.generate(
        topic="index setup",
        claims=[
            AtomicClaim("in1", "user", "step", "1", "Initialize `InMemorySpanStore`."),
            AtomicClaim("in2", "user", "step", "2", "Ingest UTF-8 documents via `ingest_text()`."),
        ],
        output_format=OutputFormat.INSTRUCTIONS,
    )
    checks.append(
        (
            "generation",
            "code_and_instructions",
            code_res.verification.passed
            and "`HybridSpanIndex.upsert_spans_batch()`" in code_res.text
            and inst_res.verification.passed
            and bool(re.search(r"(?m)^1\.\s+", inst_res.text))
            and bool(re.search(r"(?m)^2\.\s+", inst_res.text)),
        )
    )

    # 2d. Creative separation & Verifier defect repair
    cr_res = planner.generate(
        topic="Photosynthesis",
        claims=[
            claims[0],
            AtomicClaim(
                "ic1",
                "Photosynthesis",
                "creative_scene",
                "",
                "Golden afternoon rays threaded through emerald leaves.",
                grounded=False,
                invented=True,
            ),
        ],
        mode=OutputMode.CREATIVE,
        creative_mode=True,
    )
    checks.append(
        (
            "generation",
            "creative_vs_factual_marking",
            cr_res.verification.passed
            and "[Grounded Facts]" in cr_res.text
            and "[Creative / Invented Narrative]" in cr_res.text,
        )
    )

    # Independent verifier blind defect test
    bad_plan = planner.content_planner.build_plan(topic="Photosynthesis", claims=claims[:1])
    bad_txt = (
        f"{claims[0].text}\n\n{claims[0].text}\n\n"
        "Photosynthesis does not use carbon dioxide. Jupiter emits violet neutrons."
    )
    repaired_txt, rep = ResponseVerifier().verify(bad_txt, bad_plan, auto_repair=True)
    checks.append(
        (
            "generation",
            "verifier_repairs_unsupported_dup_contradiction",
            rep.repaired
            and bool(rep.duplicate_segments)
            and bool(rep.unsupported_claims)
            and bool(rep.contradictions)
            and "Jupiter" not in repaired_txt,
        )
    )

    # 2e. Tool receipt honesty & DiscourseComposer integration
    tr_res = planner.generate(
        topic="external_deploy",
        claims=[
            AtomicClaim(
                "tr1",
                "external_deploy",
                "receipt_status",
                "local check ok",
                "Local preflight checks passed.",
            )
        ],
        mode=OutputMode.TOOL_RECEIPT,
        unsupported_portions=("remote rollout skipped offline",),
    )
    dc = DiscourseComposer(span_store=store, hybrid_span_index=idx)
    dc_out = dc.compose(topic="titanium", tenant_id="bench_d", output_format="bullets")
    checks.append(
        (
            "generation",
            "tool_receipt_and_composer_integration",
            tr_res.verification.passed
            and "Unsupported / pending portions" in tr_res.text
            and dc_out["ok"] is True
            and "[Grounded in: metal_ti]" in dc_out["content"],
        )
    )

    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    passed_cnt = sum(1 for _, _, ok in checks if ok)
    total_cnt = len(checks)
    return {
        "all_passed": passed_cnt == total_cnt,
        "passed": passed_cnt,
        "total": total_cnt,
        "score": round(passed_cnt / float(max(1, total_cnt)), 4),
        "elapsed_ms": elapsed_ms,
        "retrieval_metrics": {
            "supported_recall@5": m_ti["recall@5"],
            "supported_mrr": m_ti["mrr"],
            "supported_evidence_precision": m_ti["evidence_precision"],
            "supported_entailment": m_ti["claim_entailment"],
            "distractor_abstention": m_unans["calibrated_abstention"],
        },
        "generation_metrics": {
            "length_claim_precision": length_scores,
            "json_valid": json_ok,
            "table_valid": table_ok,
            "bullets_valid": bullets_ok,
        },
        "baseline_comparison": {
            "distractor_rejected_vs_naive_hits": naive_false_positive,
            "verifier_repaired_injected_hallucinations": rep.repaired,
        },
        "checks": [{"track": trk, "name": name, "passed": ok} for trk, name, ok in checks],
    }


__all__ = ["run_response_generation_eval"]

"""Unit tests for the HBLLM Evidence ground-truth datasets, scoring, and Day-0 baselines."""

from __future__ import annotations

from benchmarks.evidence.datasets import (
    build_aec_project_pilot_v1,
    build_sw_arch_pilot_v1,
    get_benchmark_collections,
)
from benchmarks.evidence.hcir_adapter import CurrentHCIRBaselineAdapter
from benchmarks.evidence.rag_baseline import ConventionalChunkedRAGBaseline
from benchmarks.evidence.runner import run_benchmark
from benchmarks.evidence.schema import (
    ConflictClass,
    PredictedConflict,
    RetrievedEvidence,
    SystemPrediction,
    score_prediction,
)


def test_datasets_verbatim_anchors_and_taxonomy_coverage() -> None:
    collections = get_benchmark_collections()
    assert set(collections.keys()) == {"sw_arch_pilot_v1", "aec_project_pilot_v1"}

    for cid, col in collections.items():
        docs_by_id = {d.doc_id: d for d in col.documents}
        assert len(docs_by_id) == 8, cid
        assert len(col.questions) == 10, cid

        observed_classes: set[ConflictClass] = set()
        for doc in col.documents:
            if doc.supersedes_doc_id is not None:
                assert doc.supersedes_doc_id in docs_by_id

        for q in col.questions:
            for anchor in q.expected_evidence:
                assert anchor.doc_id in docs_by_id, f"{cid}:{q.question_id} missing {anchor.doc_id}"
                assert anchor.exact_substring in docs_by_id[anchor.doc_id].content, (
                    f"{cid}:{q.question_id} anchor not verbatim in {anchor.doc_id}: "
                    f"{anchor.exact_substring!r}"
                )
            for c in (*q.expected_conflicts, *q.expected_non_contradictions):
                assert c.doc_a in docs_by_id
                assert c.doc_b in docs_by_id
                observed_classes.add(c.conflict_class)

        core_taxonomy = {
            ConflictClass.GENUINE_CONTRADICTION,
            ConflictClass.LEGITIMATE_SUPERSESSION,
            ConflictClass.STALE_REFERENCE_CONFLICT,
            ConflictClass.SCOPED_DIFFERENCE,
        }
        assert core_taxonomy <= observed_classes, f"{cid} missing conflict classes"


def test_scoring_perfect_fp_and_hallucinated_citation() -> None:
    col = build_aec_project_pilot_v1()
    docs_by_id = {d.doc_id: d for d in col.documents}

    # 1. Perfect prediction on legitimate supersession question
    q_sup = next(q for q in col.questions if q.question_id == "aec_q03_legitimate_supersession")
    perfect_pred = SystemPrediction(
        question_id=q_sup.question_id,
        answer="CR-014-Approved legitimately supersedes SPEC-033000-RevA upgrading concrete to 40 MPa.",
        evidence=tuple(
            RetrievedEvidence(doc_id=a.doc_id, excerpt=a.exact_substring)
            for a in q_sup.expected_evidence
        ),
        conflicts=(
            PredictedConflict(
                doc_a="SPEC-033000-RevA",
                doc_b="CR-014-Approved",
                conflict_class=ConflictClass.LEGITIMATE_SUPERSESSION,
            ),
        ),
    )
    sc_ok = score_prediction(q_sup, perfect_pred, docs_by_id)
    assert sc_ok.answer_term_recall == 1.0
    assert sc_ok.evidence_recall == 1.0
    assert sc_ok.citation_precision == 1.0
    assert sc_ok.non_contradiction_fp == 0
    assert sc_ok.lineage_classification_accuracy == 1.0

    # 2. Misclassifying legitimate supersession as genuine contradiction causes non_contradiction_fp
    fp_pred = SystemPrediction(
        question_id=q_sup.question_id,
        answer="Conflict between 35 MPa and 40 MPa.",
        evidence=(
            RetrievedEvidence(
                doc_id="SPEC-033000-RevA", excerpt="Totally fabricated quote not in file"
            ),
        ),
        conflicts=(
            PredictedConflict(
                doc_a="SPEC-033000-RevA",
                doc_b="CR-014-Approved",
                conflict_class=ConflictClass.GENUINE_CONTRADICTION,
            ),
        ),
    )
    sc_bad = score_prediction(q_sup, fp_pred, docs_by_id)
    assert sc_bad.non_contradiction_fp == 1
    assert sc_bad.lineage_classification_accuracy == 0.0
    assert sc_bad.citation_precision == 0.0


def test_rag_and_day0_hcir_baselines_smoke_zero_llm() -> None:
    sw = build_sw_arch_pilot_v1()
    aec = build_aec_project_pilot_v1()

    rag = ConventionalChunkedRAGBaseline()
    hcir = CurrentHCIRBaselineAdapter()

    for col in (sw, aec):
        rag_preds = rag.run_collection(col)
        hcir_preds = hcir.run_collection(col)
        assert len(rag_preds) == len(col.questions)
        assert len(hcir_preds) == len(col.questions)
        assert all(p.llm_tokens_used == 0 for p in rag_preds.values())
        assert all(p.llm_tokens_used == 0 for p in hcir_preds.values())

    report = run_benchmark(dataset="all", systems=("rag", "hcir_current"))
    assert len(report["scores"]) == 4
    for entry in report["scores"]:
        assert entry["total_llm_tokens"] == 0
        assert entry["question_count"] == 10

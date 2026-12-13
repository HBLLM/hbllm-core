"""Benchmark schema, ground-truth structures, and deterministic scoring for HBLLM Evidence."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ConflictClass(StrEnum):
    """5-way epistemic taxonomy distinguishing genuine conflicts, revisions, scopes, and indeterminacy."""

    GENUINE_CONTRADICTION = "genuine_contradiction"
    LEGITIMATE_SUPERSESSION = "legitimate_supersession"
    STALE_REFERENCE_CONFLICT = "stale_reference_conflict"
    SCOPED_DIFFERENCE = "scoped_difference"
    INDETERMINATE = "indeterminate"


class QuestionCategory(StrEnum):
    """Multi-document reasoning and audit categories evaluated by the benchmark."""

    SINGLE_HOP_EVIDENCE = "single_hop_evidence"
    MULTI_HOP_CHAIN = "multi_hop_chain"
    GENUINE_CONTRADICTION = "genuine_contradiction"
    UNIT_CONVERSION_CONFLICT = "unit_conversion_conflict"
    LEGITIMATE_SUPERSESSION = "legitimate_supersession"
    STALE_REFERENCE_CONFLICT = "stale_reference_conflict"
    SCOPED_DIFFERENCE = "scoped_difference"
    GLOBAL_ENUMERATION = "global_enumeration"
    TEMPORAL_AS_OF = "temporal_as_of"


@dataclass(frozen=True)
class BenchmarkDocument:
    """Single versioned document inside a benchmark collection."""

    doc_id: str
    title: str
    revision_id: str
    doc_lineage_id: str
    effective_from: str
    effective_until: str | None
    status: str  # "active" | "superseded"
    supersedes_doc_id: str | None
    doc_type: str
    content: str


@dataclass(frozen=True)
class ExpectedEvidenceAnchor:
    """Verbatim ground-truth evidence anchor inside a specific document."""

    doc_id: str
    section_hint: str
    exact_substring: str


@dataclass(frozen=True)
class ExpectedConflict:
    """Expected conflict or non-contradiction pair between two documents."""

    doc_a: str
    doc_b: str
    conflict_class: ConflictClass
    subject: str
    attribute: str
    summary: str


@dataclass(frozen=True)
class BenchmarkQuestion:
    """Ground-truth evaluation question with expected evidence, terms, and conflict labels."""

    question_id: str
    category: QuestionCategory
    query: str
    as_of_date: str | None = None
    expected_answer_terms: tuple[str, ...] = ()
    forbidden_answer_terms: tuple[str, ...] = ()
    expected_evidence: tuple[ExpectedEvidenceAnchor, ...] = ()
    expected_conflicts: tuple[ExpectedConflict, ...] = ()
    expected_non_contradictions: tuple[ExpectedConflict, ...] = ()
    requires_human_review: bool = False
    min_hops: int = 1


@dataclass(frozen=True)
class BenchmarkCollection:
    """Self-contained multi-document project collection and ground-truth question suite."""

    collection_id: str
    project_id: str
    name: str
    domain: str
    description: str
    documents: tuple[BenchmarkDocument, ...]
    questions: tuple[BenchmarkQuestion, ...]


@dataclass(frozen=True)
class RetrievedEvidence:
    """Evidence snippet returned by a benchmarked system."""

    doc_id: str
    excerpt: str
    revision_id: str = ""
    section_path: tuple[str, ...] = ()
    byte_start: int | None = None
    byte_end: int | None = None
    content_hash: str = ""
    score: float = 0.0


@dataclass(frozen=True)
class PredictedConflict:
    """Conflict or lineage finding returned by a benchmarked system."""

    doc_a: str
    doc_b: str
    conflict_class: ConflictClass
    subject: str = ""
    attribute: str = ""
    summary: str = ""
    requires_human_review: bool = False


@dataclass(frozen=True)
class SystemPrediction:
    """Normalized prediction returned by a benchmarked system for one question."""

    question_id: str
    answer: str
    evidence: tuple[RetrievedEvidence, ...] = ()
    conflicts: tuple[PredictedConflict, ...] = ()
    reasoning_paths: tuple[tuple[str, ...], ...] = ()
    latency_ms: float = 0.0
    llm_tokens_used: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuestionScore:
    """Deterministic per-question metric breakdown."""

    question_id: str
    category: QuestionCategory
    answer_term_recall: float
    forbidden_term_triggered: bool
    evidence_recall: float
    citation_precision: float
    conflict_precision: float
    conflict_recall: float
    conflict_f1: float
    non_contradiction_fp: int
    lineage_classification_accuracy: float
    latency_ms: float
    llm_tokens_used: int


@dataclass(frozen=True)
class CollectionScore:
    """Aggregated collection scorecard across all questions."""

    system_name: str
    collection_id: str
    question_count: int
    answer_term_recall: float
    evidence_recall: float
    citation_precision: float
    conflict_precision: float
    conflict_recall: float
    conflict_f1: float
    non_contradiction_fp: int
    lineage_classification_accuracy: float
    mean_latency_ms: float
    p95_latency_ms: float
    peak_memory_mb: float
    total_llm_tokens: int
    category_breakdown: dict[str, dict[str, float]] = field(default_factory=dict)
    question_scores: tuple[QuestionScore, ...] = ()


def _pair_key(doc_a: str, doc_b: str) -> tuple[str, str]:
    return (doc_a, doc_b) if doc_a <= doc_b else (doc_b, doc_a)


def _norm_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _evidence_matches_anchor(
    ev: RetrievedEvidence,
    anchor: ExpectedEvidenceAnchor,
    docs_by_id: dict[str, BenchmarkDocument],
) -> bool:
    if ev.doc_id != anchor.doc_id:
        return False
    target_norm = _norm_ws(anchor.exact_substring)
    if target_norm in _norm_ws(ev.excerpt):
        return True
    # Also accept exact byte-range match when byte offsets are provided
    doc = docs_by_id.get(anchor.doc_id)
    if doc is not None and ev.byte_start is not None and ev.byte_end is not None:
        raw = doc.content.encode("utf-8")
        anchor_bytes = anchor.exact_substring.encode("utf-8")
        idx = raw.find(anchor_bytes)
        if idx != -1:
            anchor_end = idx + len(anchor_bytes)
            if ev.byte_start <= idx and ev.byte_end >= anchor_end:
                return True
    return False


def _is_verbatim_in_doc(
    ev: RetrievedEvidence,
    docs_by_id: dict[str, BenchmarkDocument],
) -> bool:
    doc = docs_by_id.get(ev.doc_id)
    if doc is None:
        return False
    excerpt = ev.excerpt.strip()
    if not excerpt:
        return False
    # Exact substring or normalized whitespace match inside the referenced doc
    if excerpt in doc.content:
        return True
    return _norm_ws(excerpt) in _norm_ws(doc.content)


_ACTIONABLE_CONFLICT_CLASSES: frozenset[ConflictClass] = frozenset(
    {ConflictClass.GENUINE_CONTRADICTION, ConflictClass.STALE_REFERENCE_CONFLICT}
)
_NON_CONTRADICTION_CLASSES: frozenset[ConflictClass] = frozenset(
    {
        ConflictClass.LEGITIMATE_SUPERSESSION,
        ConflictClass.SCOPED_DIFFERENCE,
        ConflictClass.INDETERMINATE,
    }
)


def score_prediction(
    question: BenchmarkQuestion,
    prediction: SystemPrediction,
    docs_by_id: dict[str, BenchmarkDocument],
) -> QuestionScore:
    """Deterministically score a system prediction against ground truth."""
    ans_low = _norm_ws(prediction.answer)
    forbidden_hit = any(_norm_ws(term) in ans_low for term in question.forbidden_answer_terms)

    if question.expected_answer_terms:
        matched_terms = sum(
            1 for term in question.expected_answer_terms if _norm_ws(term) in ans_low
        )
        ans_recall = matched_terms / len(question.expected_answer_terms)
        if forbidden_hit:
            ans_recall = max(0.0, ans_recall * 0.5)
    else:
        ans_recall = 0.0 if forbidden_hit else 1.0

    # Evidence recall: fraction of ground-truth anchors matched
    if question.expected_evidence:
        ev_hits = sum(
            1
            for anchor in question.expected_evidence
            if any(_evidence_matches_anchor(ev, anchor, docs_by_id) for ev in prediction.evidence)
        )
        evidence_recall = ev_hits / len(question.expected_evidence)
    else:
        evidence_recall = 1.0

    # Citation precision: returned citations must be verbatim in their claimed doc_id
    # AND reference at least one expected document when expected_evidence is specified.
    expected_doc_ids = {a.doc_id for a in question.expected_evidence}
    if prediction.evidence:
        valid_citations = 0
        for ev in prediction.evidence:
            verbatim_ok = _is_verbatim_in_doc(ev, docs_by_id)
            relevant_ok = (not expected_doc_ids) or (ev.doc_id in expected_doc_ids)
            if verbatim_ok and relevant_ok:
                valid_citations += 1
        citation_precision = valid_citations / len(prediction.evidence)
    else:
        citation_precision = 0.0 if question.expected_evidence else 1.0

    # Actionable conflict P/R/F1 (genuine_contradiction + stale_reference_conflict)
    expected_actionable = {
        (_pair_key(c.doc_a, c.doc_b), c.conflict_class)
        for c in question.expected_conflicts
        if c.conflict_class in _ACTIONABLE_CONFLICT_CLASSES
    }
    predicted_actionable = {
        (_pair_key(c.doc_a, c.doc_b), c.conflict_class)
        for c in prediction.conflicts
        if c.conflict_class in _ACTIONABLE_CONFLICT_CLASSES
    }

    if expected_actionable or predicted_actionable:
        tp = len(expected_actionable & predicted_actionable)
        c_prec = tp / len(predicted_actionable) if predicted_actionable else 0.0
        c_rec = tp / len(expected_actionable) if expected_actionable else 0.0
        c_f1 = (2.0 * c_prec * c_rec / (c_prec + c_rec)) if (c_prec + c_rec) > 0.0 else 0.0
    else:
        c_prec = 1.0
        c_rec = 1.0
        c_f1 = 1.0

    # False positives where a legitimate supersession or scoped difference was flagged as a conflict
    non_contradiction_pairs = {
        _pair_key(c.doc_a, c.doc_b) for c in question.expected_non_contradictions
    }
    fp_pairs = {pair for pair, cls in predicted_actionable if pair in non_contradiction_pairs}
    non_contradiction_fp = len(fp_pairs)

    # Lineage / non-contradiction classification accuracy
    expected_lineage = {
        (_pair_key(c.doc_a, c.doc_b), c.conflict_class)
        for c in question.expected_non_contradictions
        if c.conflict_class in _NON_CONTRADICTION_CLASSES
    }
    if expected_lineage:
        predicted_lineage = {
            (_pair_key(c.doc_a, c.doc_b), c.conflict_class)
            for c in prediction.conflicts
            if c.conflict_class in _NON_CONTRADICTION_CLASSES
        }
        matched_lineage = sum(
            1 for key in expected_lineage if key in predicted_lineage and key[0] not in fp_pairs
        )
        lineage_acc = matched_lineage / len(expected_lineage)
    else:
        lineage_acc = 1.0

    return QuestionScore(
        question_id=question.question_id,
        category=question.category,
        answer_term_recall=round(ans_recall, 4),
        forbidden_term_triggered=forbidden_hit,
        evidence_recall=round(evidence_recall, 4),
        citation_precision=round(citation_precision, 4),
        conflict_precision=round(c_prec, 4),
        conflict_recall=round(c_rec, 4),
        conflict_f1=round(c_f1, 4),
        non_contradiction_fp=non_contradiction_fp,
        lineage_classification_accuracy=round(lineage_acc, 4),
        latency_ms=round(prediction.latency_ms, 3),
        llm_tokens_used=int(prediction.llm_tokens_used),
    )


def score_collection(
    *,
    system_name: str,
    collection: BenchmarkCollection,
    predictions: dict[str, SystemPrediction],
    peak_memory_mb: float = 0.0,
) -> CollectionScore:
    """Aggregate per-question scores into a full ``CollectionScore``."""
    docs_by_id = {d.doc_id: d for d in collection.documents}
    q_scores: list[QuestionScore] = []
    for q in collection.questions:
        pred = predictions.get(
            q.question_id,
            SystemPrediction(question_id=q.question_id, answer=""),
        )
        q_scores.append(score_prediction(q, pred, docs_by_id))

    n = max(1, len(q_scores))
    latencies = sorted(s.latency_ms for s in q_scores)
    p95_idx = (
        min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1)) if latencies else 0
    )
    p95_latency = latencies[p95_idx] if latencies else 0.0

    # Only average conflict metrics over questions that test conflicts (or produce conflict FPs)
    conflict_qs = [
        (q, s)
        for q, s in zip(collection.questions, q_scores, strict=True)
        if q.expected_conflicts or s.conflict_precision < 1.0
    ]
    if conflict_qs:
        avg_c_prec = sum(s.conflict_precision for _, s in conflict_qs) / len(conflict_qs)
        avg_c_rec = sum(s.conflict_recall for _, s in conflict_qs) / len(conflict_qs)
        avg_c_f1 = sum(s.conflict_f1 for _, s in conflict_qs) / len(conflict_qs)
    else:
        avg_c_prec = avg_c_rec = avg_c_f1 = 1.0

    lineage_qs = [
        (q, s)
        for q, s in zip(collection.questions, q_scores, strict=True)
        if q.expected_non_contradictions
    ]
    avg_lineage = (
        sum(s.lineage_classification_accuracy for _, s in lineage_qs) / len(lineage_qs)
        if lineage_qs
        else 1.0
    )

    by_cat: dict[str, list[QuestionScore]] = {}
    for s in q_scores:
        by_cat.setdefault(s.category.value, []).append(s)

    cat_breakdown: dict[str, dict[str, float]] = {}
    for cat, items in sorted(by_cat.items()):
        m = len(items)
        cat_breakdown[cat] = {
            "count": float(m),
            "answer_term_recall": round(sum(x.answer_term_recall for x in items) / m, 4),
            "evidence_recall": round(sum(x.evidence_recall for x in items) / m, 4),
            "citation_precision": round(sum(x.citation_precision for x in items) / m, 4),
            "conflict_f1": round(sum(x.conflict_f1 for x in items) / m, 4),
            "non_contradiction_fp": float(sum(x.non_contradiction_fp for x in items)),
            "lineage_classification_accuracy": round(
                sum(x.lineage_classification_accuracy for x in items) / m, 4
            ),
        }

    return CollectionScore(
        system_name=system_name,
        collection_id=collection.collection_id,
        question_count=len(q_scores),
        answer_term_recall=round(sum(s.answer_term_recall for s in q_scores) / n, 4),
        evidence_recall=round(sum(s.evidence_recall for s in q_scores) / n, 4),
        citation_precision=round(sum(s.citation_precision for s in q_scores) / n, 4),
        conflict_precision=round(avg_c_prec, 4),
        conflict_recall=round(avg_c_rec, 4),
        conflict_f1=round(avg_c_f1, 4),
        non_contradiction_fp=sum(s.non_contradiction_fp for s in q_scores),
        lineage_classification_accuracy=round(avg_lineage, 4),
        mean_latency_ms=round(sum(s.latency_ms for s in q_scores) / n, 3),
        p95_latency_ms=round(p95_latency, 3),
        peak_memory_mb=round(peak_memory_mb, 3),
        total_llm_tokens=sum(s.llm_tokens_used for s in q_scores),
        category_breakdown=cat_breakdown,
        question_scores=tuple(q_scores),
    )

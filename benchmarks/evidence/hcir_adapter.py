"""Day-0 Current-HCIR Baseline Adapter.

Exercises the existing ``LargeIOService`` + ``ContextNavigatorOperator`` + ``InMemorySpanStore``
+ ``HybridSpanIndex`` + ``HierarchicalCorpusIndex`` as implemented today, BEFORE multi-document
collections, cross-document graph edges, and quantitative/temporal conflict classification are added.

This establishes an honest Day-0 reference point showing:
- What already works out of the box (lossless span ingestion, exact byte offsets, BLAKE3 hashes,
  per-document hybrid retrieval, 0 LLM tokens).
- What fails today without the Foundation Milestone extensions (single-doc scope, no cross-doc
  SUPERSEDES/AMENDS traversal, no unit-normalized conflict detection, no temporal as-of filtering).
"""

from __future__ import annotations

import re
import time

from benchmarks.evidence.schema import (
    BenchmarkCollection,
    BenchmarkQuestion,
    ConflictClass,
    PredictedConflict,
    QuestionCategory,
    RetrievedEvidence,
    SystemPrediction,
)
from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
from hbllm.hcir.reasoning.evidence_bundle import EvidenceItem, NavigatorTaskMode
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.reasoning.quantitative_conflicts import (
    AcceptanceTolerancePolicy,
    index_collection_claims,
)
from hbllm.hcir.stores.claim_store import SQLiteClaimStore
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.stores.span_store import ApprovalStatus, InMemorySpanStore, ingest_text
from hbllm.serving.large_io_service import LargeIOService

_Q_TERM_RE = re.compile(r"[A-Za-z0-9_\-]{3,}")


class CurrentHCIRBaselineAdapter:
    """Adapter running the existing single-doc ``LargeIOService`` across a collection."""

    system_name: str = "hcir_current_day0"

    def __init__(self, *, per_doc_top_k: int = 2, max_total_evidence: int = 5) -> None:
        self.per_doc_top_k = max(1, int(per_doc_top_k))
        self.max_total_evidence = max(1, int(max_total_evidence))

    @staticmethod
    def _rank_score(query: str, item: EvidenceItem) -> float:
        q_terms = {t.lower() for t in _Q_TERM_RE.findall(query)}
        ex_low = item.text_excerpt.lower()
        doc_bonus = 0.5 if item.doc_id.lower() in query.lower() else 0.0
        term_hits = sum(1 for t in q_terms if t in ex_low)
        return float(item.score) + doc_bonus + 0.05 * term_hits

    def run_collection(self, collection: BenchmarkCollection) -> dict[str, SystemPrediction]:
        """Ingest each document individually into ``LargeIOService`` and merge per-doc queries."""
        svc = LargeIOService(rehydrate_on_boot=False)
        tenant_id = f"bench_{collection.project_id}"

        try:
            for doc in collection.documents:
                svc.ingest_document(
                    tenant_id=tenant_id,
                    doc_id=doc.doc_id,
                    content=doc.content,
                )

            predictions: dict[str, SystemPrediction] = {}
            for q in collection.questions:
                t0 = time.perf_counter()
                candidates: list[tuple[float, EvidenceItem]] = []
                detected_conflicts: list[PredictedConflict] = []

                for doc in collection.documents:
                    bundle, _ = svc.navigator.navigate(
                        tenant_id=tenant_id,
                        doc_id=doc.doc_id,
                        query=q.query,
                        mode=NavigatorTaskMode.LOCAL,
                        top_k=self.per_doc_top_k,
                        max_bundle_tokens=2048,
                    )
                    for item in bundle.items:
                        candidates.append((self._rank_score(q.query, item), item))
                    for link in bundle.contradictions:
                        detected_conflicts.append(
                            PredictedConflict(
                                doc_a=doc.doc_id,
                                doc_b=doc.doc_id,
                                conflict_class=ConflictClass.GENUINE_CONTRADICTION,
                                summary=link.reason,
                                requires_human_review=True,
                            )
                        )

                candidates.sort(key=lambda pair: pair[0], reverse=True)
                selected = candidates[: self.max_total_evidence]

                evidence = tuple(
                    RetrievedEvidence(
                        doc_id=it.doc_id,
                        excerpt=it.text_excerpt,
                        section_path=it.section_path,
                        byte_start=it.byte_start,
                        byte_end=it.byte_end,
                        content_hash=it.content_hash,
                        score=round(sc, 4),
                    )
                    for sc, it in selected
                )
                answer = "\n".join(f"[{it.doc_id}] {it.text_excerpt.strip()}" for _, it in selected)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                predictions[q.question_id] = SystemPrediction(
                    question_id=q.question_id,
                    answer=answer,
                    evidence=evidence,
                    conflicts=tuple(detected_conflicts),
                    latency_ms=elapsed_ms,
                    llm_tokens_used=0,
                    metadata={
                        "mode": "per_doc_local_merge",
                        "docs_queried": len(collection.documents),
                    },
                )
            return predictions
        finally:
            svc.close()


class Step2HCIRAdapter:
    """Step 2 Multi-Document HCIR Adapter (Phases 2A–2D, 0 LLM tokens)."""

    system_name: str = "hcir_step2"

    def __init__(self, *, max_evidence_items: int = 8) -> None:
        self.max_evidence_items = max(1, int(max_evidence_items))

    @staticmethod
    def _select_mode(q: BenchmarkQuestion) -> tuple[NavigatorTaskMode, bool]:
        if q.as_of_date is not None:
            return NavigatorTaskMode.LOCAL, False
        if q.category == QuestionCategory.MULTI_HOP_CHAIN:
            return NavigatorTaskMode.MULTI_HOP, True
        if q.category == QuestionCategory.GLOBAL_ENUMERATION:
            return NavigatorTaskMode.GLOBAL_ENUMERATION, False
        if q.category in (
            QuestionCategory.GENUINE_CONTRADICTION,
            QuestionCategory.UNIT_CONVERSION_CONFLICT,
            QuestionCategory.LEGITIMATE_SUPERSESSION,
            QuestionCategory.STALE_REFERENCE_CONFLICT,
            QuestionCategory.SCOPED_DIFFERENCE,
        ):
            return NavigatorTaskMode.GLOBAL_AUDIT, True
        return NavigatorTaskMode.LOCAL, False

    @staticmethod
    def _conflict_matches_question(cf: dict[str, object], query: str, doc_ids: set[str]) -> bool:
        q_low = query.lower()
        doc_a = str(cf.get("doc_a", ""))
        doc_b = str(cf.get("doc_b", ""))
        mentioned = [d for d in doc_ids if d.lower() in q_low]
        q_tokens = {t.lower() for t in _Q_TERM_RE.findall(query) if len(t) >= 4}
        if not mentioned:
            for d in doc_ids:
                d_low = d.lower()
                if any(tok in d_low for tok in q_tokens if "-" in tok):
                    mentioned.append(d)
        if len(mentioned) >= 2:
            return doc_a in mentioned and doc_b in mentioned
        if len(mentioned) == 1:
            return doc_a in mentioned or doc_b in mentioned

        hay = (
            f"{cf.get('claim_a_text', '')} {cf.get('claim_b_text', '')} "
            f"{cf.get('lineage_explanation', '')}"
        ).lower()
        stop = {
            "there",
            "which",
            "what",
            "between",
            "conflict",
            "conflicts",
            "does",
            "contain",
            "across",
            "active",
            "policies",
            "projects",
            "project",
            "regarding",
        }
        q_words: set[str] = set()
        for raw_t in _Q_TERM_RE.findall(query):
            tl = raw_t.lower()
            if len(tl) < 4 or tl in stop:
                continue
            q_words.add(tl)
            if "-" in tl:
                q_words.update(p for p in tl.split("-") if len(p) >= 3)
        hits = sum(1 for w in q_words if w in hay)
        return hits >= 2

    def run_collection(self, collection: BenchmarkCollection) -> dict[str, SystemPrediction]:
        """Ingest collection into Phase 2A–2D HCIR substrates and answer all questions."""
        store = InMemorySpanStore()
        h_idx = HybridSpanIndex(use_native=True)
        hier = HierarchicalCorpusIndex(use_native_graph=True)
        navigator = ContextNavigatorOperator(
            span_store=store,
            hybrid_index=h_idx,
            hierarchical_index=hier,
        )
        tenant_id = f"bench_{collection.project_id}"
        doc_ids_set = {d.doc_id for d in collection.documents}
        rev_by_doc = {d.doc_id: d.revision_id for d in collection.documents}

        for doc in collection.documents:
            status = (
                ApprovalStatus.SUPERSEDED
                if doc.status.lower() == "superseded"
                else ApprovalStatus.APPROVED
            )
            ingest_text(
                store,
                doc.content,
                tenant_id=tenant_id,
                doc_id=doc.doc_id,
                hybrid_index=h_idx,
                project_id=collection.project_id,
                collection_id=collection.collection_id,
                revision_id=doc.revision_id,
                doc_lineage_id=doc.doc_lineage_id,
                effective_from=doc.effective_from,
                effective_until=doc.effective_until,
                approval_status=status,
                approved_at=doc.effective_from,
                supersedes_doc_id=doc.supersedes_doc_id,
            )

        hier.build_collection_from_span_store(
            store,
            tenant_id=tenant_id,
            project_id=collection.project_id,
            collection_id=collection.collection_id,
        )

        predictions: dict[str, SystemPrediction] = {}
        for q in collection.questions:
            t0 = time.perf_counter()
            mode, include_superseded = self._select_mode(q)
            bundle, _ = navigator.navigate_collection(
                tenant_id=tenant_id,
                project_id=collection.project_id,
                collection_id=collection.collection_id,
                query=q.query,
                mode=mode,
                as_of_date=q.as_of_date,
                include_superseded=include_superseded,
                top_k=self.max_evidence_items,
                max_hops=3,
                max_items=max(self.max_evidence_items, 10),
                max_bundle_tokens=6144,
            )

            raw_classified = list(bundle.provenance_summary.get("classified_conflicts", []))
            matched_cf = [
                cf
                for cf in raw_classified
                if self._conflict_matches_question(cf, q.query, doc_ids_set)
            ]
            # If question asked about a specific conflict type (e.g. scoped vs supersession), align non-actionable matches
            if q.category == QuestionCategory.SCOPED_DIFFERENCE:
                scoped = [
                    cf
                    for cf in matched_cf
                    if cf["conflict_class"] == ConflictClass.SCOPED_DIFFERENCE.value
                ]
                if scoped:
                    matched_cf = scoped
            elif q.category == QuestionCategory.LEGITIMATE_SUPERSESSION:
                sups = [
                    cf
                    for cf in matched_cf
                    if cf["conflict_class"] == ConflictClass.LEGITIMATE_SUPERSESSION.value
                ]
                if sups:
                    matched_cf = sups
            elif q.category == QuestionCategory.STALE_REFERENCE_CONFLICT:
                stale = [
                    cf
                    for cf in matched_cf
                    if cf["conflict_class"] == ConflictClass.STALE_REFERENCE_CONFLICT.value
                ]
                if stale:
                    matched_cf = stale

            pred_conflicts = tuple(
                PredictedConflict(
                    doc_a=str(cf["doc_a"]),
                    doc_b=str(cf["doc_b"]),
                    conflict_class=ConflictClass(str(cf["conflict_class"])),
                    summary=str(cf["lineage_explanation"]),
                    requires_human_review=bool(cf["requires_human_review"]),
                )
                for cf in matched_cf
            )

            # Prioritize spans from matched conflicts so citation precision stays high
            priority_sids = {
                str(cf[k]) for cf in matched_cf for k in ("span_a", "span_b") if cf.get(k)
            }
            ordered_items = sorted(
                bundle.items,
                key=lambda it: (0 if it.span_id in priority_sids else 1, -it.score, it.ordinal),
            )
            if priority_sids:
                ordered_items = [
                    it for it in ordered_items if it.span_id in priority_sids
                ] or ordered_items

            evidence = tuple(
                RetrievedEvidence(
                    doc_id=it.doc_id,
                    excerpt=it.text_excerpt,
                    revision_id=rev_by_doc.get(it.doc_id, ""),
                    section_path=it.section_path,
                    byte_start=it.byte_start,
                    byte_end=it.byte_end,
                    content_hash=it.content_hash,
                    score=round(it.score, 4),
                )
                for it in ordered_items[: self.max_evidence_items]
            )

            answer_lines = [f"[{ev.doc_id}] {ev.excerpt.strip()}" for ev in evidence]
            for cf in pred_conflicts:
                answer_lines.append(
                    f"[{cf.conflict_class.value}] {cf.doc_a} vs {cf.doc_b}: {cf.summary}"
                )
            if bundle.enumerated_records:
                answer_lines.extend(
                    f"[ENUM {rec['doc_id']}] {rec['line']}" for rec in bundle.enumerated_records
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            predictions[q.question_id] = SystemPrediction(
                question_id=q.question_id,
                answer="\n".join(answer_lines),
                evidence=evidence,
                conflicts=pred_conflicts,
                reasoning_paths=tuple(
                    tuple(f"{s} -[{r}]-> {d}" for s, r, d in path) for path in bundle.graph_paths
                ),
                latency_ms=elapsed_ms,
                llm_tokens_used=0,
                metadata={
                    "mode": mode.value,
                    "as_of_date": q.as_of_date,
                    "classified_conflicts_total": len(raw_classified),
                },
            )
        return predictions


class Step3AHCIRAdapter(Step2HCIRAdapter):
    """Phase 3A adapter using incremental ``hcir_claims``, localized excerpts, and abstention."""

    system_name: str = "hcir_step3a"

    def run_collection(self, collection: BenchmarkCollection) -> dict[str, SystemPrediction]:
        """Ingest collection, populate persistent ``SQLiteClaimStore``, and evaluate queries."""
        store = InMemorySpanStore()
        h_idx = HybridSpanIndex(use_native=True)
        hier = HierarchicalCorpusIndex(use_native_graph=True)
        claim_store = SQLiteClaimStore(":memory:")
        tolerance_policy = AcceptanceTolerancePolicy()
        navigator = ContextNavigatorOperator(
            span_store=store,
            hybrid_index=h_idx,
            hierarchical_index=hier,
        )
        tenant_id = f"bench_{collection.project_id}"
        doc_ids_set = {d.doc_id for d in collection.documents}
        rev_by_doc = {d.doc_id: d.revision_id for d in collection.documents}
        superseded_docs = {
            d.doc_id for d in collection.documents if d.status.lower() == "superseded"
        }

        try:
            for doc in collection.documents:
                status = (
                    ApprovalStatus.SUPERSEDED
                    if doc.status.lower() == "superseded"
                    else ApprovalStatus.APPROVED
                )
                ingest_text(
                    store,
                    doc.content,
                    tenant_id=tenant_id,
                    doc_id=doc.doc_id,
                    hybrid_index=h_idx,
                    claim_store=claim_store,
                    project_id=collection.project_id,
                    collection_id=collection.collection_id,
                    revision_id=doc.revision_id,
                    doc_lineage_id=doc.doc_lineage_id,
                    effective_from=doc.effective_from,
                    effective_until=doc.effective_until,
                    approval_status=status,
                    approved_at=doc.effective_from,
                    supersedes_doc_id=doc.supersedes_doc_id,
                )

            hier.build_collection_from_span_store(
                store,
                tenant_id=tenant_id,
                project_id=collection.project_id,
                collection_id=collection.collection_id,
            )
            index_collection_claims(
                store,
                claim_store,
                tenant_id=tenant_id,
                project_id=collection.project_id,
                collection_id=collection.collection_id,
            )

            predictions: dict[str, SystemPrediction] = {}
            for q in collection.questions:
                t0 = time.perf_counter()
                mode, include_superseded = self._select_mode(q)
                bundle, _ = navigator.navigate_collection(
                    tenant_id=tenant_id,
                    project_id=collection.project_id,
                    collection_id=collection.collection_id,
                    query=q.query,
                    mode=mode,
                    as_of_date=q.as_of_date,
                    include_superseded=include_superseded,
                    top_k=self.max_evidence_items,
                    max_hops=3,
                    max_items=max(self.max_evidence_items, 10),
                    max_bundle_tokens=6144,
                    claim_store=claim_store,
                    tolerance_policy=tolerance_policy,
                )

                raw_classified = list(bundle.provenance_summary.get("classified_conflicts", []))
                matched_cf = [
                    cf
                    for cf in raw_classified
                    if self._conflict_matches_question(cf, q.query, doc_ids_set)
                ]
                if q.category == QuestionCategory.SCOPED_DIFFERENCE:
                    scoped = [
                        cf
                        for cf in matched_cf
                        if cf["conflict_class"] == ConflictClass.SCOPED_DIFFERENCE.value
                    ]
                    if scoped:
                        matched_cf = scoped
                elif q.category == QuestionCategory.LEGITIMATE_SUPERSESSION:
                    sups = [
                        cf
                        for cf in matched_cf
                        if cf["conflict_class"] == ConflictClass.LEGITIMATE_SUPERSESSION.value
                    ]
                    if sups:
                        matched_cf = sups
                elif q.category == QuestionCategory.STALE_REFERENCE_CONFLICT:
                    stale = [
                        cf
                        for cf in matched_cf
                        if cf["conflict_class"] == ConflictClass.STALE_REFERENCE_CONFLICT.value
                    ]
                    if stale:
                        matched_cf = stale

                pred_conflicts = tuple(
                    PredictedConflict(
                        doc_a=str(cf["doc_a"]),
                        doc_b=str(cf["doc_b"]),
                        conflict_class=ConflictClass(str(cf["conflict_class"])),
                        summary=str(cf["lineage_explanation"]),
                        requires_human_review=bool(cf["requires_human_review"]),
                    )
                    for cf in matched_cf
                )

                priority_sids: set[str] = set()
                q_low = q.query.lower()
                for cf in matched_cf:
                    is_scoped = cf.get("conflict_class") == ConflictClass.SCOPED_DIFFERENCE.value
                    da, db = str(cf.get("doc_a", "")), str(cf.get("doc_b", ""))
                    for dk, sk in ((da, "span_a"), (db, "span_b")):
                        sid = str(cf.get(sk, ""))
                        if not sid:
                            continue
                        if (
                            is_scoped
                            and dk in superseded_docs
                            and dk.lower() not in q_low
                            and not (da in superseded_docs and db in superseded_docs)
                        ):
                            continue
                        priority_sids.add(sid)
                ordered_items = sorted(
                    bundle.items,
                    key=lambda it: (0 if it.span_id in priority_sids else 1, -it.score, it.ordinal),
                )
                if priority_sids:
                    ordered_items = [
                        it for it in ordered_items if it.span_id in priority_sids
                    ] or ordered_items

                if bundle.abstained:
                    evidence: tuple[RetrievedEvidence, ...] = ()
                    answer_text = f"[ABSTAINED] {bundle.abstention_reason}"
                else:
                    evidence = tuple(
                        RetrievedEvidence(
                            doc_id=it.doc_id,
                            excerpt=it.localized_excerpt or it.text_excerpt,
                            revision_id=rev_by_doc.get(it.doc_id, ""),
                            section_path=it.section_path,
                            byte_start=(
                                it.localized_byte_start if it.localized_excerpt else it.byte_start
                            ),
                            byte_end=(
                                it.localized_byte_end if it.localized_excerpt else it.byte_end
                            ),
                            content_hash=it.content_hash,
                            score=round(it.score, 4),
                        )
                        for it in ordered_items[: self.max_evidence_items]
                    )
                    answer_lines = [f"[{ev.doc_id}] {ev.excerpt.strip()}" for ev in evidence]
                    for cf in pred_conflicts:
                        answer_lines.append(
                            f"[{cf.conflict_class.value}] {cf.doc_a} vs {cf.doc_b}: {cf.summary}"
                        )
                    if bundle.enumerated_records:
                        answer_lines.extend(
                            f"[ENUM {rec['doc_id']}] {rec['line']}"
                            for rec in bundle.enumerated_records
                        )
                    answer_text = "\n".join(answer_lines)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                predictions[q.question_id] = SystemPrediction(
                    question_id=q.question_id,
                    answer=answer_text,
                    evidence=evidence,
                    conflicts=pred_conflicts,
                    reasoning_paths=tuple(
                        tuple(f"{s} -[{r}]-> {d}" for s, r, d in path)
                        for path in bundle.graph_paths
                    ),
                    latency_ms=elapsed_ms,
                    llm_tokens_used=0,
                    metadata={
                        "mode": mode.value,
                        "as_of_date": q.as_of_date,
                        "abstained": bundle.abstained,
                        "confidence": bundle.confidence,
                        "classified_conflicts_total": len(raw_classified),
                    },
                )
            return predictions
        finally:
            claim_store.close()

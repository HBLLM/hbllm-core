"""Explicit HCIR EvidenceBundle & CandidateSpan Contracts (Phase P2-C).

Separates potentially relevant search hits (``CandidateSpan``) from verified,
deduplicated, provenance-preserved, budget-bounded working evidence
(``EvidenceBundle``) shared cleanly across HCIR operators and optional Phase P4
bounded linguistic realization without ever materializing 1M-token prompts.
"""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.graph import EvidenceNode, HCIREdge, HCIREdgeType
from hbllm.hcir.memory.hierarchical_index import ContradictionLink, EdgeTriple
from hbllm.hcir.stores.hybrid_span_index import SpanSearchHit
from hbllm.hcir.stores.span_store import ISpanStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


class NavigatorTaskMode(StrEnum):
    """Supported large-scale reasoning strategies over out-of-core HCIR state (Phase P2-B)."""

    LOCAL = "local"
    MULTI_HOP = "multi_hop"
    GLOBAL_ENUMERATION = "global_enumeration"
    GLOBAL_AGGREGATION = "global_aggregation"
    GLOBAL_AUDIT = "global_audit"
    GRAPH_REASONING = "graph_reasoning"


@dataclass(frozen=True)
class CandidateSpan:
    """Potentially relevant retrieval or graph-traversal span candidate before verification."""

    span_id: str
    tenant_id: str
    doc_id: str
    ordinal: int
    score: float
    signals: dict[str, float] = field(default_factory=dict)
    section_path: tuple[str, ...] = ()
    exact_offset: int | None = None
    retrieval_mode: str = "hybrid"
    reasons: tuple[str, ...] = ()

    @classmethod
    def from_search_hit(
        cls,
        hit: SpanSearchHit,
        *,
        retrieval_mode: str = "hybrid",
        reasons: tuple[str, ...] = (),
    ) -> CandidateSpan:
        return cls(
            span_id=hit.span_id,
            tenant_id=hit.tenant_id,
            doc_id=hit.doc_id,
            ordinal=hit.ordinal,
            score=float(hit.score),
            signals=dict(hit.signals),
            section_path=tuple(hit.section_path),
            exact_offset=hit.exact_offset,
            retrieval_mode=retrieval_mode,
            reasons=reasons or (f"retrieval:{retrieval_mode}",),
        )


@dataclass(frozen=True)
class EvidenceItem:
    """Selected, verified, provenance-preserving span slice inside an ``EvidenceBundle``."""

    span_id: str
    tenant_id: str
    doc_id: str
    ordinal: int
    byte_start: int
    byte_end: int
    content_hash: str
    section_path: tuple[str, ...]
    text_excerpt: str
    token_estimate: int
    score: float
    exact_offset: int | None = None
    claim_ids: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvidenceBundle:
    """Immutable, bounded working-set evidence contract (never requires a full neural prompt)."""

    bundle_id: str
    tenant_id: str
    doc_id: str
    query: str
    task_mode: NavigatorTaskMode
    items: tuple[EvidenceItem, ...]
    total_tokens: int
    budget_max_tokens: int
    coverage_score: float
    completeness_satisfied: bool
    partitions_scanned: int = 0
    total_partitions: int = 0
    contradictions: tuple[ContradictionLink, ...] = ()
    graph_paths: tuple[tuple[EdgeTriple, ...], ...] = ()
    aggregated_metrics: dict[str, Any] = field(default_factory=dict)
    enumerated_records: tuple[dict[str, Any], ...] = ()
    audit_findings: tuple[dict[str, Any], ...] = ()
    provenance_summary: dict[str, Any] = field(default_factory=dict)

    def to_evidence_node(self) -> EvidenceNode:
        """Project compact bundle metadata & digest as a commit-ready ``EvidenceNode``."""
        source_hashes = "|".join(it.content_hash for it in self.items)
        bundle_digest = hashlib.sha256(
            f"{self.tenant_id}|{self.doc_id}|{self.task_mode.value}|{source_hashes}".encode()
        ).hexdigest()
        return EvidenceNode(
            id=f"ev_bundle_{self.bundle_id}",
            claim_id=self.doc_id,
            source_uri=f"bundle://{self.tenant_id}/{self.doc_id}/{self.bundle_id}#{bundle_digest[:16]}",
            methodology=f"context_navigator:{self.task_mode.value}",
            reproducible=True,
            sample_size=self.partitions_scanned or len(self.items),
            scope=Scope(tenant_id=self.tenant_id),
            provenance=Provenance(
                created_by="context_navigator",
                source_type="observed",
                reason=(
                    f"EvidenceBundle ({self.task_mode.value}): {len(self.items)} spans, "
                    f"coverage={self.coverage_score:.3f}"
                ),
            ),
            properties={
                "bundle_id": self.bundle_id,
                "doc_id": self.doc_id,
                "task_mode": self.task_mode.value,
                "query": self.query[:240],
                "span_ids": [it.span_id for it in self.items],
                "total_tokens": self.total_tokens,
                "budget_max_tokens": self.budget_max_tokens,
                "coverage_score": self.coverage_score,
                "completeness_satisfied": self.completeness_satisfied,
                "partitions_scanned": self.partitions_scanned,
                "total_partitions": self.total_partitions,
                "contradiction_count": len(self.contradictions),
                "enumerated_count": len(self.enumerated_records),
                "bundle_digest": bundle_digest,
            },
        )

    def to_transaction_operations(
        self,
        *,
        existing_node_ids: frozenset[str] = frozenset(),
    ) -> list[TransactionOperation]:
        """Build transaction ops committing this bundle + DERIVED_FROM links to present spans."""
        bnode = self.to_evidence_node()
        ops: list[TransactionOperation] = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=bnode.id,
                node_data=bnode.model_dump(),
            )
        ]
        for item in self.items:
            ev_id = f"ev_{item.span_id}"
            if ev_id in existing_node_ids:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_EDGE,
                        edge_data=HCIREdge(
                            id=f"e::bundle::{self.bundle_id}::{item.span_id}",
                            edge_type=HCIREdgeType.DERIVED_FROM,
                            sources=[bnode.id],
                            targets=[ev_id],
                            provenance=Provenance(
                                created_by="context_navigator",
                                source_type="observed",
                                reason="EvidenceBundle verified from verbatim span",
                            ),
                        ).model_dump(),
                    )
                )
        return ops

    def render_compact_brief(self, *, max_chars: int = 4000) -> str:
        """Render a bounded deterministic digest suitable for CLI or optional P4 transduction."""
        lines: list[str] = [
            f"[EvidenceBundle mode={self.task_mode.value} doc={self.doc_id} "
            f"coverage={self.coverage_score:.2f} complete={self.completeness_satisfied}]",
        ]
        if self.aggregated_metrics:
            lines.append(f"Aggregates: {self.aggregated_metrics}")
        if self.enumerated_records:
            lines.append(
                f"Enumerated ({len(self.enumerated_records)}): {self.enumerated_records[:10]}"
            )
        if self.contradictions:
            lines.append(
                f"Contradictions ({len(self.contradictions)}): "
                + "; ".join(c.reason for c in self.contradictions[:5])
            )
        if self.graph_paths:
            lines.append(f"Graph Paths ({len(self.graph_paths)}): {self.graph_paths[:4]}")
        for item in self.items:
            sec = " > ".join(item.section_path) if item.section_path else f"ord:{item.ordinal}"
            raw_clean = " ".join(item.text_excerpt.splitlines()).strip()
            snip_budget = 480
            if len(raw_clean) <= snip_budget:
                snippet = raw_clean
            else:
                anchor: int | None = None
                if self.query:
                    low_clean = raw_clean.lower()
                    q_strip = self.query.strip().lower()
                    if len(q_strip) >= 3:
                        pos_q = low_clean.find(q_strip)
                        if pos_q >= 0:
                            anchor = pos_q
                    if anchor is None:
                        for tok in sorted(
                            (
                                t.strip(".,?!:;\"'`").lower()
                                for t in self.query.split()
                                if len(t) >= 3
                            ),
                            key=len,
                            reverse=True,
                        ):
                            if not tok:
                                continue
                            pos = low_clean.find(tok)
                            if pos >= 0:
                                anchor = pos
                                break
                if (
                    anchor is None
                    and item.exact_offset is not None
                    and 0 <= item.exact_offset < len(raw_clean)
                ):
                    anchor = item.exact_offset
                if anchor is not None:
                    w_start = max(0, anchor - 140)
                    w_end = min(len(raw_clean), w_start + snip_budget)
                    snippet = raw_clean[w_start:w_end]
                else:
                    snippet = raw_clean[:snip_budget]
            lines.append(f"- {item.span_id} [{sec}] (score={item.score:.3f}): {snippet}")
            if sum(len(ln) + 1 for ln in lines) >= max_chars:
                break
        joined = "\n".join(lines)
        return joined[:max_chars]


class EvidenceBundleBuilder:
    """Assembles deduplicated, budget-bounded ``EvidenceBundle`` instances from ``ISpanStore``."""

    @staticmethod
    def _digest_bytes(raw: bytes) -> str:
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def build(
        cls,
        span_store: ISpanStore,
        candidates: Sequence[CandidateSpan],
        *,
        tenant_id: str,
        doc_id: str,
        query: str,
        task_mode: NavigatorTaskMode,
        max_bundle_tokens: int = 4096,
        max_items: int = 16,
        max_excerpt_chars: int = 2048,
        verify_hashes: bool = True,
        contradictions: Sequence[ContradictionLink] = (),
        graph_paths: Sequence[Sequence[EdgeTriple]] = (),
        enumerated_records: Sequence[dict[str, Any]] = (),
        aggregated_metrics: dict[str, Any] | None = None,
        audit_findings: Sequence[dict[str, Any]] = (),
        partitions_scanned: int = 0,
        total_partitions: int = 0,
        coverage_score: float | None = None,
        completeness_satisfied: bool | None = None,
    ) -> EvidenceBundle:
        """Deduplicate, verify, and pack top-scoring candidates within token & item budgets."""
        merged: dict[tuple[str, str], CandidateSpan] = {}
        for cand in candidates:
            if cand.tenant_id != tenant_id:
                continue
            key = (cand.doc_id, cand.span_id)
            prev = merged.get(key)
            if prev is None:
                merged[key] = cand
            else:
                reasons = tuple(dict.fromkeys((*prev.reasons, *cand.reasons)))
                signals = dict(prev.signals)
                for sk, sv in cand.signals.items():
                    signals[sk] = max(float(signals.get(sk, 0.0)), float(sv))
                merged[key] = CandidateSpan(
                    span_id=cand.span_id,
                    tenant_id=tenant_id,
                    doc_id=cand.doc_id,
                    ordinal=cand.ordinal,
                    score=max(prev.score, cand.score),
                    signals=signals,
                    section_path=prev.section_path or cand.section_path,
                    exact_offset=(
                        cand.exact_offset if cand.exact_offset is not None else prev.exact_offset
                    ),
                    retrieval_mode=prev.retrieval_mode,
                    reasons=reasons,
                )

        ordered = sorted(
            merged.values(),
            key=lambda c: (-c.score, c.ordinal, c.span_id),
        )

        budget_tok = max(128, int(max_bundle_tokens))
        cap_items = max(1, int(max_items))
        cap_chars = max(128, int(max_excerpt_chars))

        items: list[EvidenceItem] = []
        used_tokens = 0
        verified_hashes = 0

        for cand in ordered:
            if len(items) >= cap_items:
                break
            sp = span_store.get_span(tenant_id, cand.span_id)
            if sp is None:
                continue

            if verify_hashes:
                raw_b = span_store.read_span_bytes(tenant_id, sp.span_id, include_overlap=False)
                if raw_b is None:
                    continue
                if sp.content_hash and len(sp.content_hash) == 64:
                    # Verify against store integrity lazily via iter/blake3 or SHA-256 fallback
                    try:
                        from hbllm_hcir_graph import blake3_hash  # type: ignore[import-not-found]

                        digest = str(blake3_hash(raw_b))
                    except (ImportError, AttributeError):
                        digest = cls._digest_bytes(raw_b)
                    if digest != sp.content_hash:
                        raise ValueError(
                            f"Integrity hash mismatch building EvidenceBundle for {sp.span_id!r}"
                        )
                text_full = raw_b.decode("utf-8", errors="replace")
                verified_hashes += 1
            else:
                text_full = (
                    span_store.read_span_text(tenant_id, sp.span_id, include_overlap=False) or ""
                )

            excerpt = text_full
            rel_offset: int | None = None
            anchor_pos: int | None = None
            if query:
                low_full = text_full.lower()
                q_strip = query.strip().lower()
                if len(q_strip) >= 3:
                    pos_full = low_full.find(q_strip)
                    if pos_full >= 0:
                        anchor_pos = pos_full
                if anchor_pos is None:
                    for tok in sorted(
                        (t.strip(".,?!:;\"'`").lower() for t in query.split() if len(t) >= 3),
                        key=len,
                        reverse=True,
                    ):
                        if not tok:
                            continue
                        found = low_full.find(tok)
                        if found >= 0:
                            anchor_pos = found
                            break
            if anchor_pos is None and cand.exact_offset is not None:
                overlap_shift = max(0, sp.byte_start - sp.context_byte_start)
                adjusted = cand.exact_offset - overlap_shift
                if 0 <= adjusted < len(text_full):
                    anchor_pos = adjusted

            if len(excerpt) > cap_chars:
                if anchor_pos is not None:
                    half = cap_chars // 2
                    start = max(0, anchor_pos - half)
                    end = min(len(text_full), start + cap_chars)
                    excerpt = text_full[start:end]
                    rel_offset = max(0, anchor_pos - start)
                else:
                    excerpt = text_full[:cap_chars]
            else:
                rel_offset = anchor_pos

            tok_est = max(1, (len(excerpt) + 3) // 4)
            if items and used_tokens + tok_est > budget_tok:
                continue

            items.append(
                EvidenceItem(
                    span_id=sp.span_id,
                    tenant_id=tenant_id,
                    doc_id=sp.doc_id,
                    ordinal=sp.ordinal,
                    byte_start=sp.byte_start,
                    byte_end=sp.byte_end,
                    content_hash=sp.content_hash,
                    section_path=sp.section_path,
                    text_excerpt=excerpt,
                    token_estimate=tok_est,
                    score=cand.score,
                    exact_offset=rel_offset,
                    reasons=cand.reasons,
                )
            )
            used_tokens += tok_est
            if used_tokens >= budget_tok:
                break

        cov = (
            float(coverage_score)
            if coverage_score is not None
            else (
                float(partitions_scanned) / float(total_partitions)
                if total_partitions > 0
                else (1.0 if items else 0.0)
            )
        )
        cov = max(0.0, min(1.0, cov))
        complete = (
            bool(completeness_satisfied)
            if completeness_satisfied is not None
            else (
                partitions_scanned >= total_partitions
                if total_partitions > 0
                else bool(items or enumerated_records or aggregated_metrics or contradictions)
            )
        )

        return EvidenceBundle(
            bundle_id=f"bnd_{uuid.uuid4().hex[:12]}",
            tenant_id=tenant_id,
            doc_id=doc_id,
            query=query,
            task_mode=task_mode,
            items=tuple(items),
            total_tokens=used_tokens,
            budget_max_tokens=budget_tok,
            coverage_score=cov,
            completeness_satisfied=complete,
            partitions_scanned=partitions_scanned,
            total_partitions=total_partitions,
            contradictions=tuple(contradictions),
            graph_paths=tuple(tuple(p) for p in graph_paths),
            aggregated_metrics=dict(aggregated_metrics or {}),
            enumerated_records=tuple(enumerated_records),
            audit_findings=tuple(audit_findings),
            provenance_summary={
                "candidate_count": len(merged),
                "selected_count": len(items),
                "verified_hashes": verified_hashes,
                "verify_hashes_enabled": verify_hashes,
            },
        )

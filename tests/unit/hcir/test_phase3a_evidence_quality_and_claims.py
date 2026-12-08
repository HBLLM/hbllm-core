"""Phase 3A tests: tolerance separation, INDETERMINATE, hcir_claims parity, localization & precision."""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from benchmarks.evidence.datasets import get_benchmark_collections
from benchmarks.evidence.hcir_adapter import Step3AHCIRAdapter
from benchmarks.evidence.schema import score_collection
from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
from hbllm.hcir.reasoning.evidence_bundle import (
    CandidateSpan,
    EvidenceBundleBuilder,
    NavigatorTaskMode,
    localize_span_excerpt,
)
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.reasoning.quantitative_conflicts import (
    AcceptanceTolerancePolicy,
    CollectionConflictAnalyzer,
    ConflictClassification,
    dimensions_compatible,
    index_collection_claims,
    index_document_claims,
    intervals_compatible,
)
from hbllm.hcir.stores.claim_store import (
    IClaimStore,
    InMemoryClaimStore,
    PostgresClaimStore,
    SQLiteClaimStore,
)
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.stores.span_store import (
    ApprovalStatus,
    InMemorySpanStore,
    ingest_text,
)

_PG_DDL_RE = re.compile(r"\b(?:BIGSERIAL|DOUBLE PRECISION|BYTEA|BIGINT)\b")


def _pg_to_sqlite_sql(sql: str) -> str:
    out = sql.replace("%s", "?")
    out = out.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
    return _PG_DDL_RE.sub(
        lambda m: {
            "BIGSERIAL": "INTEGER",
            "BIGINT": "INTEGER",
            "DOUBLE PRECISION": "REAL",
            "BYTEA": "BLOB",
        }[m.group(0)],
        out,
    )


class _HermeticPgCursor:
    def __init__(self, inner: sqlite3.Cursor) -> None:
        self._inner = inner

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        return self._inner.execute(_pg_to_sqlite_sql(sql), params)

    def executemany(self, sql: str, seq: Iterable[tuple[Any, ...]]) -> Any:
        return self._inner.executemany(_pg_to_sqlite_sql(sql), seq)

    def fetchone(self) -> Any:
        return self._inner.fetchone()

    def fetchall(self) -> list[Any]:
        return self._inner.fetchall()

    @property
    def rowcount(self) -> int:
        return self._inner.rowcount

    def close(self) -> None:
        self._inner.close()


class _HermeticPgConn:
    def __init__(self) -> None:
        self._inner = sqlite3.connect(":memory:", check_same_thread=False)

    def cursor(self) -> _HermeticPgCursor:
        return _HermeticPgCursor(self._inner.cursor())

    def commit(self) -> None:
        self._inner.commit()

    def rollback(self) -> None:
        self._inner.rollback()

    def close(self) -> None:
        self._inner.close()


def _make_claim_store(kind: str, tmp_path: Path) -> IClaimStore:
    if kind == "memory":
        return InMemoryClaimStore()
    if kind == "sqlite":
        return SQLiteClaimStore(tmp_path / "claims.db")
    if kind == "postgres":
        return PostgresClaimStore(connection=_HermeticPgConn())
    raise ValueError(kind)


def test_tolerance_and_dimensional_separation() -> None:
    """Default comparison is exact (rel_tol=1e-6); ± uncertainty and AcceptanceTolerancePolicy stay separate."""
    # Dimensional checks
    assert dimensions_compatible("mm", "m") is True
    assert dimensions_compatible("MPa", "psi") is True
    assert dimensions_compatible("mm", "s") is False

    # 100.0 mm (0.1000 m) vs 100.5 mm (0.1005 m) MUST conflict under exact numeric comparison
    assert intervals_compatible("eq", 0.1000, 0.1000, "eq", 0.1005, 0.1005) is False
    # 100.0 ± 1.0 mm ([0.0990, 0.1010] m) IS compatible via physical measurement uncertainty interval
    assert intervals_compatible("tolerance", 0.0990, 0.1010, "eq", 0.1005, 0.1005) is True

    # Explicit domain AcceptanceTolerancePolicy overrides comparison tolerance cleanly
    policy = AcceptanceTolerancePolicy(per_unit_abs_tol={"m": 0.001})
    rel_tol, abs_tol = policy.tolerances_for("m")
    assert (
        intervals_compatible(
            "eq",
            0.1000,
            0.1000,
            "eq",
            0.1005,
            0.1005,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        is True
    )


def test_indeterminate_classification_on_scope_asymmetry() -> None:
    """One scoped assertion vs one unscoped incompatible assertion yields INDETERMINATE for human review."""
    store = InMemorySpanStore()
    ingest_text(
        store,
        "# Doc Alpha\nExterior foundation footings require minimum compressive strength of 40 MPa.\n",
        tenant_id="t_indet",
        doc_id="DOC-A",
        project_id="p1",
        collection_id="c1",
        approval_status=ApprovalStatus.APPROVED,
    )
    ingest_text(
        store,
        "# Doc Beta\nConcrete foundation structural compressive strength is 32 MPa.\n",
        tenant_id="t_indet",
        doc_id="DOC-B",
        project_id="p1",
        collection_id="c1",
        approval_status=ApprovalStatus.APPROVED,
    )

    analyzer = CollectionConflictAnalyzer()
    _, classified = analyzer.analyze_collection(
        store,
        tenant_id="t_indet",
        project_id="p1",
        collection_id="c1",
    )
    indet = [c for c in classified if c.conflict_class == ConflictClassification.INDETERMINATE]
    assert len(indet) == 1
    assert indet[0].requires_human_review is True


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_claim_store_three_backend_parity_and_invalidation(
    backend: str,
    tmp_path: Path,
) -> None:
    """InMemoryClaimStore, SQLiteClaimStore, and PostgresClaimStore share exact semantics & draft invalidation."""
    span_store = InMemorySpanStore()
    claim_store = _make_claim_store(backend, tmp_path)
    try:
        ingest_text(
            span_store,
            "# Rate Limit Policy\nMaximum request rate limit: 100 req/s.\n",
            tenant_id="tenant_a",
            doc_id="POL-1",
            project_id="p1",
            collection_id="c1",
            approval_status=ApprovalStatus.DRAFT,
            claim_store=claim_store,
        )
        ingest_text(
            span_store,
            "# Other Tenant Policy\nMaximum request rate limit: 500 req/s.\n",
            tenant_id="tenant_b",
            doc_id="POL-1",
            project_id="p1",
            collection_id="c1",
            approval_status=ApprovalStatus.APPROVED,
            claim_store=claim_store,
        )

        # Incremental indexing picks up POL-1 for tenant_a cleanly
        indexed_first = index_collection_claims(
            span_store,
            claim_store,
            tenant_id="tenant_a",
            project_id="p1",
            collection_id="c1",
        )
        assert indexed_first == 1
        # Second pass skips unchanged doc via manifest content_hash
        indexed_second = index_collection_claims(
            span_store,
            claim_store,
            tenant_id="tenant_a",
            project_id="p1",
            collection_id="c1",
        )
        assert indexed_second == 0

        claims_a = claim_store.list_claims_for_docs("tenant_a", ["POL-1"])
        assert len(claims_a) == 1
        assert claims_a[0].canonical_unit == "rate_hz"
        assert claims_a[0].canonical_low == pytest.approx(100.0)
        # Strict tenant isolation: tenant_b claims absent until indexed for tenant_b
        assert claim_store.list_claims_for_docs("tenant_b", ["POL-1"]) == []
        assert claim_store.get_indexed_doc_hashes("tenant_a", ["POL-1"]).get("POL-1")

        # Re-ingesting draft POL-1 automatically invalidates stale cached claims in claim_store
        ingest_text(
            span_store,
            "# Rate Limit Policy\nMaximum request rate limit: 250 req/s.\n",
            tenant_id="tenant_a",
            doc_id="POL-1",
            project_id="p1",
            collection_id="c1",
            approval_status=ApprovalStatus.DRAFT,
            claim_store=claim_store,
        )
        assert claim_store.list_claims_for_docs("tenant_a", ["POL-1"]) == []
        assert claim_store.get_indexed_doc_hashes("tenant_a", ["POL-1"]) == {}

        # Re-indexing restores updated claim value
        re_recs = index_document_claims(
            span_store, claim_store, tenant_id="tenant_a", doc_id="POL-1"
        )
        assert len(re_recs) == 1
        assert re_recs[0].canonical_low == pytest.approx(250.0)

        # Deletion removes claims cleanly
        assert claim_store.delete_document_claims("tenant_a", "POL-1") == 1
        assert claim_store.list_claims_for_docs("tenant_a", ["POL-1"]) == []
    finally:
        claim_store.close()


def test_verbatim_localization_and_clause_ref() -> None:
    """localize_span_excerpt and EvidenceBundleBuilder extract exact UTF-8 byte slices & clause_ref."""
    doc_text = (
        "# Infrastructure Standards Manual\n\n"
        "## Section 1.1 Overview\n"
        "General architectural guidance applies across internal services.\n"
        + ("Additional background boilerplate paragraph without payload limits.\n" * 12)
        + "\n## Section 2.4 Gateway Payload Cap\n"
        "Maximum JSON request body size is capped at 10 MB per tenant endpoint.\n\n"
        "## Section 3.0 Health Checks\n"
        "Health endpoints MUST respond within 200 ms.\n"
    )
    store = InMemorySpanStore()
    ingest_text(
        store,
        doc_text,
        tenant_id="t_loc",
        doc_id="INFRA-STD",
        project_id="p1",
        collection_id="c1",
        approval_status=ApprovalStatus.APPROVED,
    )
    spans = store.list_document_spans("t_loc", "INFRA-STD")
    assert len(spans) >= 1
    target_span = next(
        sp for sp in spans if "Section 2.4" in (store.read_span_text("t_loc", sp.span_id) or "")
    )
    span_raw = store.read_span_bytes("t_loc", target_span.span_id, include_overlap=False)
    assert span_raw is not None
    loc_text, loc_bs, loc_be, clause_ref = localize_span_excerpt(
        span_raw.decode("utf-8"),
        "What is the maximum JSON request body size?",
        span_byte_start=target_span.byte_start,
    )
    assert "Maximum JSON request body size is capped at 10 MB" in loc_text
    assert clause_ref == "2.4"
    full_bytes = doc_text.encode("utf-8")
    assert full_bytes[loc_bs:loc_be].decode("utf-8") == loc_text

    bundle = EvidenceBundleBuilder.build(
        store,
        [
            CandidateSpan(
                span_id=target_span.span_id,
                tenant_id="t_loc",
                doc_id="INFRA-STD",
                ordinal=target_span.ordinal,
                score=0.9,
                section_path=target_span.section_path,
            )
        ],
        tenant_id="t_loc",
        doc_id="INFRA-STD",
        query="What is the maximum JSON request body size?",
        task_mode=NavigatorTaskMode.LOCAL,
    )
    assert len(bundle.items) == 1
    assert bundle.items[0].localized_excerpt == loc_text
    assert bundle.items[0].localized_byte_start == loc_bs
    assert bundle.items[0].localized_byte_end == loc_be
    assert bundle.items[0].clause_ref == "2.4"


def test_explicit_abstention_on_unrelated_query() -> None:
    """Off-topic queries below min_relevance_score trigger abstention instead of false citations."""
    store = InMemorySpanStore()
    h_idx = HybridSpanIndex(use_native=True)
    hier = HierarchicalCorpusIndex(use_native_graph=True)
    ingest_text(
        store,
        "# Service Policy\nJWT tokens MUST use ES256 signing and expire after 15 minutes.\n",
        tenant_id="t_abs",
        doc_id="AUTH-DOC",
        hybrid_index=h_idx,
        project_id="p1",
        collection_id="c1",
        approval_status=ApprovalStatus.APPROVED,
    )
    hier.build_collection_from_span_store(
        store, tenant_id="t_abs", project_id="p1", collection_id="c1"
    )

    nav = ContextNavigatorOperator(span_store=store, hybrid_index=h_idx, hierarchical_index=hier)
    bundle, _ = nav.navigate_collection(
        tenant_id="t_abs",
        project_id="p1",
        collection_id="c1",
        query="What is the Martian atmospheric methane concentration on Olympus Mons?",
        mode=NavigatorTaskMode.LOCAL,
    )
    assert bundle.abstained is True
    assert bundle.items == ()
    assert bundle.confidence == 0.0
    assert "insufficient_evidence" in bundle.abstention_reason


def test_warm_claim_index_audit_parity_and_speedup() -> None:
    """50-doc warm GLOBAL_AUDIT via SQLiteClaimStore preserves parity and is faster than cold scan."""
    store = InMemorySpanStore()
    claim_store = SQLiteClaimStore(":memory:")
    try:
        boilerplate = (
            "General technical procedures and governance clauses govern routine operation "
            "across regional zones without overriding numeric performance limits.\n"
        ) * 18
        for i in range(50):
            rate = 100 + (i % 4) * 10
            pressure = 40 if i % 10 == 0 else 35
            ingest_text(
                store,
                (
                    f"# Spec {i:03d}\n\n"
                    f"## Section 1 General Clauses\n{boilerplate}\n"
                    f"## Section 2 Limits\n"
                    f"Maximum request throughput limit: {rate} req/s.\n"
                    f"Specified design compressive strength: {pressure} MPa.\n"
                ),
                tenant_id="t_scale",
                doc_id=f"SPEC-{i:03d}",
                project_id="p_scale",
                collection_id="c_scale",
                approval_status=ApprovalStatus.APPROVED,
                claim_store=claim_store,
            )

        index_collection_claims(
            store,
            claim_store,
            tenant_id="t_scale",
            project_id="p_scale",
            collection_id="c_scale",
        )
        analyzer = CollectionConflictAnalyzer()

        t_cold = time.perf_counter()
        cold_claims, cold_conflicts = analyzer.analyze_collection(
            store,
            tenant_id="t_scale",
            project_id="p_scale",
            collection_id="c_scale",
            claim_store=None,
        )
        cold_ms = (time.perf_counter() - t_cold) * 1000.0

        t_warm = time.perf_counter()
        warm_claims, warm_conflicts = analyzer.analyze_collection(
            store,
            tenant_id="t_scale",
            project_id="p_scale",
            collection_id="c_scale",
            claim_store=claim_store,
        )
        warm_ms = (time.perf_counter() - t_warm) * 1000.0

        assert len(warm_claims) == len(cold_claims)
        assert len(warm_conflicts) == len(cold_conflicts)
        assert warm_ms < cold_ms
    finally:
        claim_store.close()


def test_step3a_benchmark_acceptance_gates() -> None:
    """Step3AHCIRAdapter achieves >= 0.95 citation precision with 1.0 recall & 0 FPs on both pilots."""
    collections = get_benchmark_collections()
    adapter = Step3AHCIRAdapter()
    for cid in ("sw_arch_pilot_v1", "aec_project_pilot_v1"):
        col = collections[cid]
        preds = adapter.run_collection(col)
        sc = score_collection(system_name=adapter.system_name, collection=col, predictions=preds)
        assert sc.answer_term_recall == pytest.approx(1.0)
        assert sc.evidence_recall == pytest.approx(1.0)
        assert sc.citation_precision >= 0.95
        assert sc.conflict_f1 == pytest.approx(1.0)
        assert sc.non_contradiction_fp == 0
        assert sc.lineage_classification_accuracy == pytest.approx(1.0)
        assert sc.total_llm_tokens == 0

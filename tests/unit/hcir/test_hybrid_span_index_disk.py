"""Unit tests for HybridSpanIndex compaction and SQLite on-disk inverted postings."""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex, PythonHybridSpanIndex


def test_python_in_memory_compact_reclaims_tombstoned_slots() -> None:
    """In-memory PythonHybridSpanIndex and HybridSpanIndex(use_native=False) compact cleanly."""
    idx = HybridSpanIndex(use_native=False)
    idx.upsert_span(
        tenant_id="t1",
        span_id="s1",
        doc_id="d1",
        ordinal=0,
        text="alpha verification token",
        symbols=["verify_token"],
        section_path=("sec", "one"),
    )
    idx.upsert_span(
        tenant_id="t1",
        span_id="s2",
        doc_id="d1",
        ordinal=1,
        text="obsolete temporary entry",
    )
    assert idx.remove_span("t1", "s2") is True
    assert idx.span_count("t1") == 1
    assert idx.compact("t1") == 1
    assert idx.compact("t1") == 0

    hits = idx.query(tenant_id="t1", query_text="verify_token", top_k=5)
    assert [h.span_id for h in hits] == ["s1"]
    assert hits[0].section_path == ("sec", "one")


def test_disk_hybrid_span_index_persistence_isolation_dense_and_compact(
    tmp_path: Path,
) -> None:
    """Disk-backed HybridSpanIndex persists across reopens, isolates tenants, and compacts tombstones."""
    db_path = tmp_path / "hybrid_index.db"
    idx = HybridSpanIndex(disk_index_path=db_path)
    assert idx.is_native is False
    try:
        idx.upsert_span(
            tenant_id="tenant_a",
            span_id="s1",
            doc_id="doc_1",
            ordinal=0,
            text="def validate_signature(payload): return True",
            symbols=["validate_signature"],
            section_path=("auth", "verify"),
            dense_vec=[1.0, 0.0, 0.0],
        )
        idx.upsert_span(
            tenant_id="tenant_a",
            span_id="s2",
            doc_id="doc_2",
            ordinal=0,
            text="def compute_digest(blob): return blob",
            symbols=["compute_digest"],
            section_path=("crypto", "hash"),
            dense_vec=[0.0, 1.0, 0.0],
        )
        idx.upsert_span(
            tenant_id="tenant_b",
            span_id="s_b",
            doc_id="doc_1",
            ordinal=0,
            text="def validate_signature(other): return False",
            symbols=["validate_signature"],
            section_path=("tenant_b", "auth"),
            dense_vec=[0.0, 0.0, 1.0],
        )
        assert idx.span_count("tenant_a") == 2
        assert idx.span_count("tenant_b") == 1

        # Exact + symbol + doc_filter
        hits = idx.query(
            tenant_id="tenant_a",
            query_text="validate_signature",
            doc_filter="doc_1",
            top_k=5,
        )
        assert [h.span_id for h in hits] == ["s1"]
        assert hits[0].section_path == ("auth", "verify")

        # Dense similarity fallback across large batching paths
        dense_hits = idx.query(
            tenant_id="tenant_a",
            query_text="",
            query_vec=[0.0, 1.0, 0.0],
            top_k=2,
        )
        assert dense_hits[0].span_id == "s2"
        assert dense_hits[0].signals["dense"] > 0.99
    finally:
        idx.close()

    # Reopen from disk without re-indexing
    reopened = HybridSpanIndex(disk_index_path=db_path)
    try:
        assert reopened.span_count("tenant_a") == 2
        assert reopened.span_count("tenant_b") == 1

        re_hits = reopened.query(tenant_id="tenant_a", query_text="validate_signature", top_k=5)
        assert [h.span_id for h in re_hits] == ["s1"]
        assert re_hits[0].section_path == ("auth", "verify")

        # Multi-tenant isolation
        b_hits = reopened.query(tenant_id="tenant_b", query_text="compute_digest", top_k=5)
        assert b_hits == []

        # Deletion + compact() reclamation
        assert reopened.remove_span("tenant_a", "s1") is True
        assert reopened.remove_document("tenant_b", "doc_1") == 1
        assert reopened.span_count("tenant_a") == 1
        assert reopened.span_count("tenant_b") == 0
        assert reopened.compact() == 2
        assert reopened.compact() == 0

        assert reopened.query(tenant_id="tenant_a", query_text="validate_signature", top_k=5) == []
        remaining = reopened.query(tenant_id="tenant_a", query_text="compute_digest", top_k=5)
        assert [h.span_id for h in remaining] == ["s2"]
    finally:
        reopened.close()


def test_disk_hybrid_span_index_handles_over_400_spans_batching(tmp_path: Path) -> None:
    """Queries and document deletions with >400 candidates respect SQLite parameter chunking."""
    db_path = tmp_path / "large_disk_idx.db"
    py_idx = PythonHybridSpanIndex(disk_index_path=db_path)
    try:
        for i in range(450):
            py_idx.upsert_span(
                tenant_id="t_bulk",
                span_id=f"s_{i:04d}",
                doc_id="bulk_doc",
                ordinal=i,
                text=f"shared_token item_{i}",
                dense_vec=[1.0, 0.0] if i != 425 else [0.0, 1.0],
            )
        rows = py_idx.query("t_bulk", "shared_token", top_k=5)
        assert len(rows) == 5
        removed = py_idx.remove_document("t_bulk", "bulk_doc")
        assert removed == 450
        assert py_idx.compact("t_bulk") == 450
        assert py_idx.span_count("t_bulk") == 0
    finally:
        py_idx.close()

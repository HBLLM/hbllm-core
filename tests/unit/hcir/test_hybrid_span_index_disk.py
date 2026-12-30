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


def test_native_rust_hybrid_span_index_batch_and_snapshot_roundtrip(tmp_path: Path) -> None:
    """Native Rust HybridSpanIndex supports batch upsert and atomic `.hbhs` snapshot roundtrip."""
    snap_path = tmp_path / "native_index.hbhs"
    idx = HybridSpanIndex(use_native=True)
    if not idx.is_native:
        return
    idx.upsert_spans_batch(
        [
            (
                "tenant_r",
                "sr_1",
                "doc_r1",
                0,
                "Photosynthesis converts solar photons into glucose inside chloroplasts.",
                ["photosynthesis"],
                ("bio", "plants"),
            ),
            (
                "tenant_r",
                "sr_2",
                "doc_r2",
                0,
                "Compilers transform source programs into machine instructions.",
                ["compiler"],
                ("cs", "compilers"),
            ),
        ],
        dense_vecs=[[1.0, 0.0], [0.0, 1.0]],
    )
    saved = idx.save_native_snapshot(snap_path)
    assert saved == 2
    assert snap_path.is_file()

    restored = HybridSpanIndex(use_native=True)
    loaded = restored.load_native_snapshot(snap_path)
    assert loaded == 2
    assert restored.span_count("tenant_r") == 2

    hits = restored.query(tenant_id="tenant_r", query_text="photosynthesis", top_k=3)
    assert hits and hits[0].span_id == "sr_1"
    assert hits[0].section_path == ("bio", "plants")


def test_redb_native_hybrid_span_index_persistence_isolation_and_compact(
    tmp_path: Path,
) -> None:
    """Native Rust HybridSpanIndex backed by redb persists, isolates tenants, and compacts."""
    redb_path = tmp_path / "hybrid.redb"
    probe = HybridSpanIndex(use_native=True)
    if not probe.is_native:
        return

    idx = HybridSpanIndex(redb_path=redb_path)
    assert idx.is_native is True
    assert idx.is_redb_backed is True

    py_idx = HybridSpanIndex(use_native=False)
    items = [
        (
            "tenant_a",
            "s1",
            "doc_1",
            0,
            "def validate_signature(payload): return True",
            ["validate_signature"],
            ("auth", "verify"),
        ),
        (
            "tenant_a",
            "s2",
            "doc_2",
            0,
            "def compute_digest(blob): return blob",
            ["compute_digest"],
            ("crypto", "hash"),
        ),
        (
            "tenant_b",
            "s1",
            "doc_1",
            0,
            "def validate_signature(other): return False",
            ["validate_signature"],
            ("tenant_b", "auth"),
        ),
    ]
    dense = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    idx.upsert_spans_batch(items, dense_vecs=dense)
    py_idx.upsert_spans_batch(items, dense_vecs=dense)
    assert idx.span_count("tenant_a") == 2
    assert idx.span_count("tenant_b") == 1
    idx.close()
    del idx

    # Reopen from redb without re-indexing
    reopened = HybridSpanIndex(redb_path=redb_path)
    assert reopened.is_redb_backed is True
    assert reopened.span_count("tenant_a") == 2
    assert reopened.span_count("tenant_b") == 1

    re_hits = reopened.query(tenant_id="tenant_a", query_text="validate_signature", top_k=5)
    py_hits = py_idx.query(tenant_id="tenant_a", query_text="validate_signature", top_k=5)
    assert [h.span_id for h in re_hits] == [h.span_id for h in py_hits] == ["s1"]
    assert re_hits[0].section_path == ("auth", "verify")

    # Tenant isolation
    assert reopened.query(tenant_id="tenant_b", query_text="compute_digest", top_k=5) == []

    # Dense query parity
    d_hits = reopened.query(tenant_id="tenant_a", query_text="", query_vec=[0.0, 1.0, 0.0], top_k=2)
    assert d_hits and d_hits[0].span_id == "s2"
    assert d_hits[0].signals["dense"] > 0.99

    # Delete + compact + verify persistence after reopen
    assert reopened.remove_span("tenant_a", "s1") is True
    assert reopened.remove_document("tenant_b", "doc_1") == 1
    assert reopened.compact() in (0, 1)
    reopened.close()
    del reopened

    final = HybridSpanIndex(redb_path=redb_path)
    try:
        assert final.span_count("tenant_a") == 1
        assert final.span_count("tenant_b") == 0
        assert final.query(tenant_id="tenant_a", query_text="validate_signature", top_k=5) == []
    finally:
        final.close()
        del final


def test_native_hybrid_index_hnsw_ann_and_roaring_filter_pushdown() -> None:
    """Native index activates quantized HNSW ANN above threshold with Roaring filter pushdown."""
    idx = HybridSpanIndex(use_native=True)
    if not idx.is_native:
        return

    n = 700
    dim = 32
    items: list[tuple[str, str, str, int, str, list[str], tuple[str, ...]]] = []
    vecs: list[list[float]] = []
    for i in range(n):
        vec = [0.0] * dim
        vec[i % dim] = 1.0
        vec[(i * 5) % dim] += 0.3
        # Slight unique perturbation so each slot is distinct
        vec[(i * 11 + 3) % dim] += 0.05 * ((i % 7) + 1)
        items.append(
            (
                "t_ann",
                f"s_{i:04d}",
                f"doc_{i % 7}",
                i,
                f"dense record item {i}",
                [],
                (),
            )
        )
        vecs.append(vec)

    idx.upsert_spans_batch(items, dense_vecs=vecs)
    d_cnt, d_layers, uses_ann = idx.dense_stats("t_ann")
    assert d_cnt == n
    assert d_layers >= 1
    assert uses_ann is True

    target_idx = 213  # belongs to doc_3 (213 % 7 == 3)
    query_vec = vecs[target_idx]
    unfiltered = idx.query(tenant_id="t_ann", query_text="", query_vec=query_vec, top_k=5)
    assert unfiltered
    assert any(h.span_id == f"s_{target_idx:04d}" for h in unfiltered)

    filtered = idx.query(
        tenant_id="t_ann",
        query_text="",
        query_vec=query_vec,
        doc_filter="doc_3",
        doc_ids=["doc_1", "doc_3"],
        top_k=5,
    )
    assert filtered
    assert all(h.doc_id == "doc_3" for h in filtered)
    assert filtered[0].span_id == f"s_{target_idx:04d}"

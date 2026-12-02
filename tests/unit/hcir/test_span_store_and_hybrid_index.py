"""Phase P0 tests: Lossless VerbatimSpan store, 1M+ token streaming ingestion,
and Rust/Python parity for NativeHybridSpanIndex / HybridSpanIndex."""

from __future__ import annotations

import hashlib
import math
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from hbllm.hcir.graph import EvidenceNode
from hbllm.hcir.stores import (
    DocumentManifest,
    HybridSpanIndex,
    InMemorySpanStore,
    PythonHybridSpanIndex,
    SpanSearchHit,
    SQLiteSpanStore,
    VerbatimSpan,
    ingest_stream,
    ingest_text,
)
from hbllm.hcir.workspace import HCIRWorkspaceState


def _sample_multilingual_code_corpus() -> str:
    return (
        "# Chapter 1: Core Substrate\n"
        "def compute_orbital_invariant(state_vector: list[float]) -> float:\n"
        "    # Sinhala: සිංහල පරිගණක පද්ධතිය සහ දත්ත ගබඩාව\n"
        "    # Tamil: தமிழ் கணினி அமைப்பு மற்றும் தரவுத்தளம்\n"
        "    # Emoji markers: 🚀🧠🔬⚙️\n"
        "    return sum(x * x for x in state_vector)\n\n"
        "## Section 1.1: Graph Verification\n"
        "class ConstitutionalGuardKernel:\n"
        "    def verify_merkle_quorum(self, root_hash: str) -> bool:\n"
        "        return len(root_hash) == 64 and 'deadbeef' not in root_hash\n\n"
        + "\n".join(
            f"Paragraph {i}: Deterministic HCIR evidence node indexing guarantees "
            f"lossless provenance at offset band {i * 37} with symbol tag "
            f"sym_band_{i} -> state_node_{i}."
            for i in range(40)
        )
        + "\n# Chapter 2: Recovery Protocol\n"
        "def restore_canonical_stream(doc_id: str) -> bytes:\n"
        "    return doc_id.encode('utf-8')\n"
    )


class TestLosslessVerbatimSpanStore:
    @pytest.mark.parametrize("use_sqlite", [False, True])
    def test_exact_unicode_and_overlap_reconstruction(
        self, tmp_path: Path, use_sqlite: bool
    ) -> None:
        corpus = _sample_multilingual_code_corpus()
        store = SQLiteSpanStore(tmp_path / "spans.db") if use_sqlite else InMemorySpanStore()
        ws = HCIRWorkspaceState()
        idx = HybridSpanIndex(use_native=True)

        manifest = ingest_text(
            store,
            corpus,
            tenant_id="tenant_a",
            doc_id="doc_unicode",
            target_span_bytes=768,
            min_span_bytes=300,
            overlap_bytes=256,
            source_uri="file:///corpus/multilingual.md",
            workspace=ws,
            hybrid_index=idx,
        )

        assert isinstance(manifest, DocumentManifest)
        assert manifest.span_count >= 3
        assert manifest.total_bytes == len(corpus.encode("utf-8"))
        assert manifest.total_chars == len(corpus)

        spans = store.list_document_spans("tenant_a", "doc_unicode")
        assert len(spans) == manifest.span_count
        assert all(isinstance(sp, VerbatimSpan) for sp in spans)

        # Canonical byte intervals must be strictly contiguous and disjoint.
        prev_end = 0
        for i, sp in enumerate(spans):
            assert sp.ordinal == i
            assert sp.byte_start == prev_end
            assert sp.byte_end > sp.byte_start
            if i > 0:
                assert sp.context_byte_start <= sp.byte_start
                # Context bytes include overlap prefix while canonical stays disjoint.
                ctx_b = store.read_span_bytes("tenant_a", sp.span_id, include_overlap=True)
                can_b = store.read_span_bytes("tenant_a", sp.span_id, include_overlap=False)
                assert ctx_b is not None
                assert can_b is not None
                assert len(ctx_b) >= len(can_b)
                assert ctx_b.endswith(can_b)
            prev_end = sp.byte_end
        assert prev_end == manifest.total_bytes

        # Reconstructing from canonical slices matches exact original string & bytes.
        reconstructed_text = store.reconstruct_text("tenant_a", "doc_unicode")
        reconstructed_bytes = store.reconstruct_bytes("tenant_a", "doc_unicode")
        assert reconstructed_text == corpus
        assert reconstructed_bytes == corpus.encode("utf-8")

        # Workspace committed lightweight EvidenceNodes without full raw blob bloat.
        ev_nodes = [node for node in ws.graph.nodes.values() if isinstance(node, EvidenceNode)]
        assert len(ev_nodes) == manifest.span_count
        for n in ev_nodes:
            serialized = n.model_dump_json()
            assert isinstance(n.properties.get("content_ref"), str)
            assert len(serialized) < 2500
            assert "Deterministic HCIR evidence node indexing" not in serialized

        # Hybrid index seeded during ingest finds multilingual & code spans.
        hits = idx.query(
            tenant_id="tenant_a",
            query_text="verify_merkle_quorum",
            top_k=3,
        )
        assert hits
        assert hits[0].doc_id == "doc_unicode"
        assert "verify_merkle_quorum" in store.read_span_text("tenant_a", hits[0].span_id)

        uni_hits = idx.query(tenant_id="tenant_a", query_text="සිංහල", top_k=3)
        assert uni_hits
        assert "සිංහල" in store.read_span_text("tenant_a", uni_hits[0].span_id)

    def test_hash_tamper_detection_and_tenant_isolation_sqlite(self, tmp_path: Path) -> None:
        db_path = tmp_path / "tamper.db"
        store = SQLiteSpanStore(db_path)
        corpus = _sample_multilingual_code_corpus()

        m_a = ingest_text(
            store,
            corpus,
            tenant_id="tenant_alpha",
            doc_id="shared_id",
            target_span_bytes=700,
            min_span_bytes=256,
            overlap_bytes=128,
        )
        m_b = ingest_text(
            store,
            "Tenant Beta isolated payload only.\n",
            tenant_id="tenant_beta",
            doc_id="shared_id",
            target_span_bytes=700,
            min_span_bytes=256,
            overlap_bytes=128,
        )
        assert m_a.content_hash != m_b.content_hash
        assert store.reconstruct_text("tenant_beta", "shared_id") == (
            "Tenant Beta isolated payload only.\n"
        )
        assert store.get_document_manifest("tenant_gamma", "shared_id") is None

        # Deleting tenant_beta must not touch tenant_alpha.
        deleted = store.delete_document("tenant_beta", "shared_id")
        assert deleted == m_b.span_count
        assert store.get_document_manifest("tenant_beta", "shared_id") is None
        assert store.reconstruct_text("tenant_alpha", "shared_id") == corpus

        # Tampering canonical bytes in SQLite triggers cryptographic hash mismatch.
        spans = store.list_document_spans("tenant_alpha", "shared_id")
        target_span = spans[0]
        raw_orig = store.read_span_bytes("tenant_alpha", target_span.span_id)
        corrupted = b"X" + raw_orig[1:]
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE hcir_spans SET canonical_bytes = ? WHERE tenant_id = ? AND span_id = ?",
                (sqlite3.Binary(corrupted), "tenant_alpha", target_span.span_id),
            )
            conn.commit()

        with pytest.raises(ValueError, match="Integrity hash mismatch"):
            store.reconstruct_bytes("tenant_alpha", "shared_id", verify_hashes=True)

    def test_deterministic_replay_identical_manifests(self, tmp_path: Path) -> None:
        corpus = _sample_multilingual_code_corpus()
        s1 = SQLiteSpanStore(tmp_path / "r1.db")
        s2 = SQLiteSpanStore(tmp_path / "r2.db")
        m1 = ingest_text(
            s1, corpus, tenant_id="t1", doc_id="doc1", target_span_bytes=768, min_span_bytes=300
        )
        m2 = ingest_text(
            s2, corpus, tenant_id="t1", doc_id="doc1", target_span_bytes=768, min_span_bytes=300
        )
        assert m1.content_hash == m2.content_hash
        assert m1.span_count == m2.span_count
        assert m1.total_bytes == m2.total_bytes
        assert [sp.span_id for sp in s1.list_document_spans("t1", "doc1")] == [
            sp.span_id for sp in s2.list_document_spans("t1", "doc1")
        ]


class TestOneMillionTokenStreamingIngest:
    def test_stream_one_million_tokens_out_of_core_and_retrieve(self, tmp_path: Path) -> None:
        """Ingest >= 1M tokens via bounded streaming chunks without holding the full
        corpus as one resident string, verify lossless streaming reconstruction, and
        benchmark incremental hybrid retrieval across distant needles."""
        db_path = tmp_path / "one_million.db"
        store = SQLiteSpanStore(db_path)
        idx = HybridSpanIndex(use_native=True)
        assert idx.is_native is True
        ws = HCIRWorkspaceState()

        # Build ~140 chunks of ~32 KB (~4.48 MB, > 1.05M estimated tokens at 4 chars/tok)
        filler_line = (
            "Record block telemetry: deterministic state transition verification "
            "across partitioned HCIR subgraphs remains invariant under replay.\n"
        )
        block = (filler_line * 240).encode("utf-8")  # ~31.7 KB per chunk
        num_chunks = 140

        stream_sha = hashlib.sha256()
        total_stream_bytes = 0

        def _chunk_generator() -> Iterator[bytes]:
            nonlocal total_stream_bytes
            for c in range(num_chunks):
                if c == 3:
                    piece = (
                        b"# Section Early Telemetry\n"
                        b"def calc_eigen_tensor_flux(alpha: float) -> float:\n"
                        b"    # NEEDLE_EARLY_ALPHA_99182 -> invariant_flux_anchor\n"
                        b"    return alpha * 3.14159\n\n"
                    ) + block
                elif c == 71:
                    piece = (
                        b"# Section Middle Quorum\n"
                        b"class VerifyMerkleQuorumV9:\n"
                        b"    # NEEDLE_MIDDLE_BETA_44719 exact_marker::bridge_77\n"
                        b"    pass\n\n"
                    ) + block
                elif c == 135:
                    piece = (
                        b"# Section Late Audit\n"
                        b"def reconcile_distant_ledger(tx_root: str) -> str:\n"
                        b"    # NEEDLE_LATE_GAMMA_88301 audit_terminal_checkpoint\n"
                        b"    return tx_root\n\n"
                    ) + block
                else:
                    piece = f"## Chunk {c:04d}\n".encode() + block
                stream_sha.update(piece)
                total_stream_bytes += len(piece)
                yield piece

        manifest = ingest_stream(
            store,
            _chunk_generator(),
            tenant_id="tenant_1m",
            doc_id="corpus_1m",
            target_span_bytes=6144,
            min_span_bytes=2048,
            overlap_bytes=256,
            commit_batch_size=128,
            workspace=ws,
            hybrid_index=idx,
        )

        assert manifest.total_bytes == total_stream_bytes
        assert manifest.total_tokens_est >= 1_000_000
        assert manifest.span_count > 600
        assert idx.span_count("tenant_1m") == manifest.span_count

        # Verify workspace holds only lightweight EvidenceNodes (not 4.5MB strings).
        ev_nodes = [n for n in ws.graph.nodes.values() if isinstance(n, EvidenceNode)]
        assert len(ev_nodes) == manifest.span_count

        # Verify exact byte reconstruction chunk-by-chunk without one giant buffer.
        recon_sha = hashlib.sha256()
        recon_bytes = 0
        for raw_slice in store.iter_document_canonical_bytes(
            "tenant_1m", "corpus_1m", verify_hashes=True
        ):
            recon_sha.update(raw_slice)
            recon_bytes += len(raw_slice)
        assert recon_bytes == total_stream_bytes
        assert recon_sha.hexdigest() == stream_sha.hexdigest()

        # Verify distant needle queries across early, middle, and late spans + latency.
        queries = [
            ("NEEDLE_EARLY_ALPHA_99182", "NEEDLE_EARLY_ALPHA_99182"),
            ("exact_marker::bridge_77", "NEEDLE_MIDDLE_BETA_44719"),
            ("VerifyMerkleQuorumV9", "VerifyMerkleQuorumV9"),
            ("NEEDLE_LATE_GAMMA_88301", "NEEDLE_LATE_GAMMA_88301"),
            ("reconcile_distant_ledger", "audit_terminal_checkpoint"),
        ]
        latencies_ms: list[float] = []
        for q_text, expected_substr in queries:
            t0 = time.perf_counter()
            hits = idx.query(tenant_id="tenant_1m", query_text=q_text, top_k=5)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert hits, f"Expected hits for query {q_text!r}"
            top_text = store.read_span_text("tenant_1m", hits[0].span_id)
            assert expected_substr in top_text

        # Incremental single-span append without full rebuild.
        idx.upsert_span(
            tenant_id="tenant_1m",
            span_id="corpus_1m::s_inc_001",
            doc_id="corpus_1m_patch",
            ordinal=0,
            text="def incremental_zero_rebuild_probe(): return 'NEEDLE_INCREMENTAL_777'",
            symbols=("incremental_zero_rebuild_probe",),
            section_path=("Patch",),
        )
        inc_hits = idx.query(tenant_id="tenant_1m", query_text="NEEDLE_INCREMENTAL_777", top_k=3)
        assert inc_hits and inc_hits[0].span_id == "corpus_1m::s_inc_001"
        assert max(latencies_ms) < 250.0


class TestRustPythonHybridParity:
    def test_rust_and_python_backends_match_semantics(self) -> None:
        rust_idx = HybridSpanIndex(use_native=True)
        py_idx = HybridSpanIndex(use_native=False)
        assert rust_idx.is_native is True
        assert py_idx.is_native is False
        assert isinstance(py_idx._backend, PythonHybridSpanIndex)

        corpus_items = [
            (
                "t1",
                "s1",
                "doc_a",
                0,
                "🚀 සිංහල prefix def resolveTensorFlowBridge(x): return x->value + 1",
                ("resolveTensorFlowBridge", "value"),
                ("Section A",),
                [1.0, 0.0, 0.0],
            ),
            (
                "t1",
                "s2",
                "doc_a",
                1,
                "Constitutional verifier rollback ensures transaction safety invariant.",
                ("ConstitutionalVerifier", "rollback"),
                ("Section B",),
                [0.0, 1.0, 0.0],
            ),
            (
                "t1",
                "s3",
                "doc_b",
                0,
                "Exact punctuation arrow operator x->value vs pipe filter | and tensor bridge.",
                ("arrow_operator",),
                ("Section C",),
                [0.7, 0.7, 0.0],
            ),
            (
                "t2",
                "s4",
                "doc_a",
                0,
                "Tenant 2 isolated x->value resolveTensorFlowBridge rollback.",
                ("resolveTensorFlowBridge",),
                ("Tenant2",),
                [1.0, 0.0, 0.0],
            ),
        ]

        for idx in (rust_idx, py_idx):
            for tid, sid, did, ord_, txt, syms, sec, vec in corpus_items:
                idx.upsert_span(
                    tenant_id=tid,
                    span_id=sid,
                    doc_id=did,
                    ordinal=ord_,
                    text=txt,
                    symbols=syms,
                    section_path=sec,
                    dense_vec=vec,
                )

        assert rust_idx.span_count("t1") == py_idx.span_count("t1") == 3
        assert rust_idx.span_count("t2") == py_idx.span_count("t2") == 1

        def _assert_parity(
            tenant_id: str,
            query_text: str,
            *,
            query_vec: list[float] | None = None,
            doc_filter: str | None = None,
        ) -> list[SpanSearchHit]:
            r_hits = rust_idx.query(
                tenant_id=tenant_id,
                query_text=query_text,
                top_k=5,
                query_vec=query_vec,
                doc_filter=doc_filter,
            )
            p_hits = py_idx.query(
                tenant_id=tenant_id,
                query_text=query_text,
                top_k=5,
                query_vec=query_vec,
                doc_filter=doc_filter,
            )
            assert [h.span_id for h in r_hits] == [h.span_id for h in p_hits]
            for rh, ph in zip(r_hits, p_hits, strict=True):
                assert rh.exact_offset == ph.exact_offset
                assert rh.doc_id == ph.doc_id
                assert rh.ordinal == ph.ordinal
                assert math.isclose(rh.score, ph.score, rel_tol=1e-5, abs_tol=1e-5)
                for sig_k in ("exact", "symbol", "bm25", "sparse", "dense"):
                    assert math.isclose(
                        rh.signals[sig_k],
                        ph.signals[sig_k],
                        rel_tol=1e-5,
                        abs_tol=1e-5,
                    )
            return r_hits

        # 1. Exact substring with multi-byte Unicode prefix checks UTF-8 char offset parity.
        hits_uni = _assert_parity("t1", "x->value")
        assert hits_uni[0].exact_offset is not None

        # 2. CamelCase/snake_case symbol query.
        hits_sym = _assert_parity("t1", "resolveTensorFlowBridge")
        assert hits_sym[0].span_id == "s1"

        # 3. Lexical BM25 query.
        hits_lex = _assert_parity("t1", "Constitutional verifier safety")
        assert hits_lex[0].span_id == "s2"

        # 4. Optional dense vector + doc_filter parity.
        hits_dense = _assert_parity("t1", "safety", query_vec=[0.0, 1.0, 0.0], doc_filter="doc_a")
        assert all(h.doc_id == "doc_a" for h in hits_dense)
        assert hits_dense[0].span_id == "s2"

        # 5. Tenant isolation: t2 query never returns t1 spans and vice versa.
        hits_t2 = _assert_parity("t2", "Constitutional verifier")
        assert hits_t2 == []
        hits_t2_match = _assert_parity("t2", "Tenant 2 isolated")
        assert [h.span_id for h in hits_t2_match] == ["s4"]

        # 6. Incremental overwrite + span/document removal parity.
        for idx in (rust_idx, py_idx):
            idx.upsert_span(
                tenant_id="t1",
                span_id="s1",
                doc_id="doc_a",
                ordinal=0,
                text="Updated s1 replaced with quantum_anchor_key_99",
                symbols=("quantum_anchor_key_99",),
            )
        hits_upd = _assert_parity("t1", "quantum_anchor_key_99")
        assert [h.span_id for h in hits_upd] == ["s1"]
        assert _assert_parity("t1", "resolveTensorFlowBridge") == []

        for idx in (rust_idx, py_idx):
            assert idx.remove_span("t1", "s2") is True
            assert idx.remove_span("t1", "s2") is False
            assert idx.span_count("t1") == 2
            removed_doc = idx.remove_document("t1", "doc_a")
            assert removed_doc == 1
            assert idx.span_count("t1") == 1
        _assert_parity("t1", "arrow_operator")


class TestNativeSpanOpsAndCompressionParity:
    def test_rust_and_python_chunking_parity_batch_reads_and_compression(
        self, tmp_path: Path
    ) -> None:
        from hbllm.hcir.stores import (
            has_native_span_ops,
            parallel_filter_matching_indices,
            parallel_scan_terms_lines,
        )

        sample = (
            "# Header One\n"
            "def compute_metric(x):\n"
            "    # Unicode check αβγδε 🚀\n"
            "    return x * 2\n\n"
            + ("Repeated provenance telemetry payload line.\n" * 60)
            + "\n## Subsection Two\nclass LedgerEngine:\n    pass\n"
        ).encode("utf-8")

        rust_store = SQLiteSpanStore(tmp_path / "rust_spans.db", compress_blobs=True)
        py_store = SQLiteSpanStore(tmp_path / "py_spans.db", compress_blobs=False)
        try:
            m_rust = ingest_text(
                rust_store,
                sample,
                tenant_id="t_par",
                doc_id="par_doc",
                target_span_bytes=768,
                min_span_bytes=256,
                overlap_bytes=96,
                use_native=True,
            )
            m_py = ingest_text(
                py_store,
                sample,
                tenant_id="t_par",
                doc_id="par_doc",
                target_span_bytes=768,
                min_span_bytes=256,
                overlap_bytes=96,
                use_native=False,
            )

            assert has_native_span_ops() is True
            assert m_rust.span_count == m_py.span_count
            assert m_rust.total_bytes == m_py.total_bytes == len(sample)
            assert m_rust.content_hash == m_py.content_hash

            sp_rust = rust_store.list_document_spans("t_par", "par_doc")
            sp_py = py_store.list_document_spans("t_par", "par_doc")
            assert [
                (s.byte_start, s.byte_end, s.context_byte_start, s.content_hash, s.section_path)
                for s in sp_rust
            ] == [
                (s.byte_start, s.byte_end, s.context_byte_start, s.content_hash, s.section_path)
                for s in sp_py
            ]

            # Exact lossless reconstruction despite HBZ1 compression on disk
            assert rust_store.reconstruct_bytes("t_par", "par_doc") == sample
            assert py_store.reconstruct_bytes("t_par", "par_doc") == sample

            # Verify batch reads return exact decoded texts cleanly
            sids = [s.span_id for s in sp_rust]
            batch_texts = rust_store.read_spans_text_batch("t_par", sids, include_overlap=False)
            assert len(batch_texts) == len(sids)
            assert "LedgerEngine" in batch_texts[sids[-1]]

            # Verify compressed DB stores smaller raw BLOBs when repetitive text compresses cleanly
            compressed_size = (tmp_path / "rust_spans.db").stat().st_size
            uncompressed_size = (tmp_path / "py_spans.db").stat().st_size
            assert compressed_size <= uncompressed_size

            # Verify Rayon regex filter and term line scanner parity
            texts_list = [batch_texts[sid] for sid in sids]
            matched_idx = parallel_filter_matching_indices(texts_list, r"LedgerEngine")
            assert matched_idx == [len(sids) - 1]
            term_hits = parallel_scan_terms_lines(
                [(sp.span_id, sp.ordinal, batch_texts[sp.span_id]) for sp in sp_rust],
                ["provenance", "telemetry"],
            )
            assert len(term_hits) >= 30
        finally:
            rust_store.close()
            py_store.close()

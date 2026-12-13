"""Comprehensive Step 2 verification tests: Authoritative Registry, Storage Parity,
Legacy Migration, Cross-Project/Tenant Isolation, Cross-Doc Graph Traversal,
Quantitative/Unit Normalization, Temporal Validity, Partial Amendments, and 4-Way Conflicts.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
from hbllm.hcir.nodes import HCIREdgeType
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.reasoning.quantitative_conflicts import (
    CollectionConflictAnalyzer,
    ConflictClassification,
    intervals_compatible,
    normalize_quantity,
)
from hbllm.hcir.stores import (
    ApprovalStatus,
    HybridSpanIndex,
    InMemorySpanStore,
    ISpanStore,
    PostgresSpanStore,
    RevisionImmutabilityError,
    SQLiteSpanStore,
    ingest_text,
)
from hbllm.serving.large_io_service import LargeIOService

_DDL_TYPE_RE = re.compile(r"\b(?:BIGSERIAL|DOUBLE PRECISION|BYTEA|BIGINT)\b")


def _translate_pg_sql(sql: str) -> str:
    translated = sql.replace("%s", "?")
    translated = translated.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
    return _DDL_TYPE_RE.sub(
        lambda m: {
            "BIGSERIAL": "INTEGER",
            "BIGINT": "INTEGER",
            "DOUBLE PRECISION": "REAL",
            "BYTEA": "BLOB",
        }[m.group(0)],
        translated,
    )


class _HermeticPgCursor:
    def __init__(self, inner: sqlite3.Cursor) -> None:
        self._inner = inner

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> Any:
        return self._inner.execute(_translate_pg_sql(sql), params)

    def executemany(self, sql: str, seq_of_params: Iterable[tuple[Any, ...]]) -> Any:
        return self._inner.executemany(_translate_pg_sql(sql), seq_of_params)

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
    """Hermetic DB-API 2.0 PostgreSQL adapter over SQLite for store parity tests."""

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


def _make_store(kind: str, tmp_path: Path) -> ISpanStore:
    if kind == "memory":
        return InMemorySpanStore()
    if kind == "sqlite":
        return SQLiteSpanStore(tmp_path / "spans_parity.db")
    if kind == "postgres":
        return PostgresSpanStore(connection=_HermeticPgConn())
    raise ValueError(kind)


@pytest.mark.parametrize("backend_kind", ["memory", "sqlite", "postgres"])
def test_store_parity_registry_lineage_immutability_and_isolation(
    backend_kind: str, tmp_path: Path
) -> None:
    store = _make_store(backend_kind, tmp_path)
    try:
        # 1. Draft ingestion is mutable and can be updated before approval
        m_draft = ingest_text(
            store,
            "Draft payload v0.",
            tenant_id="tenant_1",
            doc_id="DOC-A",
            project_id="proj_alpha",
            collection_id="col_main",
            revision_id="rev-1",
            doc_lineage_id="lin-doc-a",
            effective_from="2026-01-01",
            approval_status=ApprovalStatus.DRAFT,
        )
        assert m_draft.approval_status == ApprovalStatus.DRAFT
        assert not m_draft.is_immutable
        assert m_draft.ingested_at > 0.0
        assert m_draft.approved_at is None

        m_draft2 = ingest_text(
            store,
            "Finalized policy text: limit is 100 MB.",
            tenant_id="tenant_1",
            doc_id="DOC-A",
            project_id="proj_alpha",
            collection_id="col_main",
            revision_id="rev-1",
            doc_lineage_id="lin-doc-a",
            effective_from="2026-01-01",
            approval_status=ApprovalStatus.DRAFT,
        )
        assert m_draft2.content_hash != m_draft.content_hash

        # 2. Governance transition to APPROVED locks content & identity immutably
        m_approved = store.update_document_governance(
            "tenant_1",
            "DOC-A",
            approval_status=ApprovalStatus.APPROVED,
            approved_at="2026-01-02T09:30:00Z",
        )
        assert m_approved.is_immutable
        assert m_approved.approved_at == "2026-01-02T09:30:00Z"
        assert m_approved.effective_from == "2026-01-01"
        assert m_approved.ingested_at == m_draft2.ingested_at
        assert m_approved.content_hash == m_draft2.content_hash

        # Attempting to overwrite content, revision, or project fails closed
        with pytest.raises(RevisionImmutabilityError):
            ingest_text(
                store,
                "Tampered content",
                tenant_id="tenant_1",
                doc_id="DOC-A",
                project_id="proj_alpha",
                collection_id="col_main",
            )
        with pytest.raises(RevisionImmutabilityError):
            store.update_document_governance(
                "tenant_1", "DOC-A", approval_status=ApprovalStatus.DRAFT
            )

        # 3. Superseding revision in another doc_id within the same lineage
        ingest_text(
            store,
            "Amended policy text: limit is 200 MB.",
            tenant_id="tenant_1",
            doc_id="DOC-A-Rev2",
            project_id="proj_alpha",
            collection_id="col_main",
            revision_id="rev-2",
            doc_lineage_id="lin-doc-a",
            effective_from="2026-03-01",
            approval_status=ApprovalStatus.APPROVED,
            approved_at="2026-02-28T12:00:00Z",
            supersedes_doc_id="DOC-A",
        )
        store.update_document_governance(
            "tenant_1",
            "DOC-A",
            approval_status=ApprovalStatus.SUPERSEDED,
            effective_until="2026-02-28",
        )

        # Other project + other tenant documents
        ingest_text(
            store,
            "Secret project beta document.",
            tenant_id="tenant_1",
            doc_id="DOC-BETA",
            project_id="proj_beta",
            collection_id="col_beta",
            approval_status=ApprovalStatus.APPROVED,
        )
        ingest_text(
            store,
            "Other tenant document.",
            tenant_id="tenant_2",
            doc_id="DOC-T2",
            project_id="proj_alpha",
            collection_id="col_main",
            approval_status=ApprovalStatus.APPROVED,
        )

        # Cross-tenant & cross-project isolation checks
        t1_alpha = store.list_documents(
            "tenant_1", project_id="proj_alpha", collection_id="col_main"
        )
        assert [m.doc_id for m in t1_alpha] == ["DOC-A", "DOC-A-Rev2"]

        with pytest.raises(PermissionError):
            store.list_documents(
                "tenant_1",
                project_id="proj_beta",
                authorized_project_ids=["proj_alpha"],
            )
        auth_only_alpha = store.list_documents("tenant_1", authorized_project_ids=["proj_alpha"])
        assert {m.doc_id for m in auth_only_alpha} == {"DOC-A", "DOC-A-Rev2"}

        # Temporal as-of filtering
        as_of_jan = store.list_documents(
            "tenant_1", project_id="proj_alpha", as_of_date="2026-01-15", include_superseded=False
        )
        assert [m.doc_id for m in as_of_jan] == ["DOC-A"]

        as_of_mar = store.list_documents(
            "tenant_1", project_id="proj_alpha", as_of_date="2026-03-15", include_superseded=False
        )
        assert [m.doc_id for m in as_of_mar] == ["DOC-A-Rev2"]

        lineage = store.get_revision_lineage("tenant_1", "DOC-A-Rev2")
        assert [m.doc_id for m in lineage] == ["DOC-A", "DOC-A-Rev2"]
        assert (
            len(
                store.list_collection_spans(
                    "tenant_1", project_id="proj_alpha", collection_id="col_main"
                )
            )
            == 2
        )
    finally:
        close_fn = getattr(store, "close", None)
        if callable(close_fn):
            close_fn()


def test_idempotent_legacy_schema_migrations_sqlite_and_postgres(tmp_path: Path) -> None:
    # 1. Legacy SQLite schema (only original 9 columns)
    db_file = tmp_path / "legacy_v1.db"
    raw_sqlite = sqlite3.connect(db_file)
    raw_sqlite.execute(
        """
        CREATE TABLE hcir_documents (
            tenant_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            span_count INTEGER NOT NULL DEFAULT 0,
            total_bytes INTEGER NOT NULL DEFAULT 0,
            total_chars INTEGER NOT NULL DEFAULT 0,
            total_tokens_est INTEGER NOT NULL DEFAULT 0,
            content_hash TEXT NOT NULL,
            source_uri TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            PRIMARY KEY (tenant_id, doc_id)
        )
        """
    )
    raw_sqlite.execute(
        "INSERT INTO hcir_documents VALUES ('t_leg', 'legacy_doc', 1, 12, 12, 3, 'abc123', 'file://x', 1700000000.0)"
    )
    raw_sqlite.commit()
    raw_sqlite.close()

    sqlite_store = SQLiteSpanStore(db_file)
    try:
        m = sqlite_store.get_document_manifest("t_leg", "legacy_doc")
        assert m is not None
        assert m.project_id == "default"
        assert m.collection_id == "default"
        assert m.revision_id == "rev-1"
        assert m.approval_status == ApprovalStatus.DRAFT
        assert m.ingested_at == 1700000000.0
    finally:
        sqlite_store.close()

    # 2. Legacy Postgres schema (via hermetic adapter)
    pg_conn = _HermeticPgConn()
    cur = pg_conn.cursor()
    cur.execute(
        """
        CREATE TABLE hcir_documents (
            tenant_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            span_count INTEGER NOT NULL,
            total_bytes INTEGER NOT NULL,
            total_chars INTEGER NOT NULL,
            total_tokens_est INTEGER NOT NULL,
            content_hash TEXT NOT NULL,
            source_uri TEXT NOT NULL DEFAULT '',
            created_at DOUBLE PRECISION NOT NULL,
            PRIMARY KEY (tenant_id, doc_id)
        )
        """
    )
    cur.execute(
        "INSERT INTO hcir_documents VALUES ('t_leg', 'legacy_pg', 1, 10, 10, 3, 'xyz', '', 1700000100.0)"
    )
    pg_conn.commit()
    cur.close()

    pg_store = PostgresSpanStore(connection=pg_conn)
    m_pg = pg_store.get_document_manifest("t_leg", "legacy_pg")
    assert m_pg is not None
    assert m_pg.project_id == "default"
    assert m_pg.ingested_at == 1700000100.0


@pytest.mark.parametrize("use_native", [True, False])
def test_hybrid_index_and_cross_span_graph_project_isolation_parity(
    use_native: bool, tmp_path: Path
) -> None:
    store = SQLiteSpanStore(tmp_path / f"iso_{use_native}.db")
    idx = HybridSpanIndex(
        use_native=use_native,
        disk_index_path=(tmp_path / "disk_idx.db") if not use_native else None,
    )
    hier = HierarchicalCorpusIndex(use_native_graph=use_native)
    nav = ContextNavigatorOperator(span_store=store, hybrid_index=idx, hierarchical_index=hier)

    try:
        ingest_text(
            store,
            "# Spec Alpha\nAlpha Gateway depends on AlphaAuth.\nPayload ceiling is 10 MB.\n",
            tenant_id="t1",
            doc_id="ALPHA-GW",
            hybrid_index=idx,
            project_id="proj_alpha",
            collection_id="col_1",
            approval_status=ApprovalStatus.APPROVED,
        )
        ingest_text(
            store,
            "# Auth Alpha\nAlphaAuth enforces 15 minutes timeout.\n",
            tenant_id="t1",
            doc_id="ALPHA-AUTH",
            hybrid_index=idx,
            project_id="proj_alpha",
            collection_id="col_1",
            approval_status=ApprovalStatus.APPROVED,
        )
        ingest_text(
            store,
            "# Secret Beta\nBeta service allows 999 MB payload and cites ALPHA-GW.\n",
            tenant_id="t1",
            doc_id="BETA-SVC",
            hybrid_index=idx,
            project_id="proj_beta",
            collection_id="col_beta",
            approval_status=ApprovalStatus.APPROVED,
        )

        # Build collection graphs independently
        hier.build_collection_from_span_store(
            store, tenant_id="t1", project_id="proj_alpha", collection_id="col_1"
        )
        hier.build_collection_from_span_store(
            store, tenant_id="t1", project_id="proj_beta", collection_id="col_beta"
        )

        # HybridSpanIndex enforces project scope and fails closed on missing span_store or unauthorized project
        with pytest.raises(ValueError):
            idx.query(tenant_id="t1", query_text="payload", project_id="proj_alpha")
        with pytest.raises(PermissionError):
            idx.query(
                tenant_id="t1",
                query_text="payload",
                project_id="proj_beta",
                authorized_project_ids=["proj_alpha"],
                span_store=store,
            )
        hits = idx.query(
            tenant_id="t1",
            query_text="payload",
            authorized_project_ids=["proj_alpha"],
            span_store=store,
        )
        assert [h.doc_id for h in hits] == ["ALPHA-GW"]

        # Graph traversal respects allowed_docs boundary
        assert (
            hier.trace_document_connection("t1", "BETA-SVC", "ALPHA-GW", allowed_docs=["BETA-SVC"])
            == []
        )
        assert hier.cross_span_graph.neighbors("t1", "doc::t1::ALPHA-GW", allowed_docs=[]) == []

        # Navigator respects project authorization
        with pytest.raises(PermissionError):
            nav.navigate_collection(
                tenant_id="t1",
                project_id="proj_beta",
                collection_id="col_beta",
                query="payload",
                authorized_project_ids=["proj_alpha"],
            )
        bundle, _ = nav.navigate_collection(
            tenant_id="t1",
            project_id="proj_alpha",
            collection_id="col_1",
            query="ALPHA-GW payload",
            mode=NavigatorTaskMode.LOCAL,
            authorized_project_ids=["proj_alpha"],
        )
        assert {it.doc_id for it in bundle.items} <= {"ALPHA-GW", "ALPHA-AUTH"}
    finally:
        idx.close()
        store.close()


def test_rust_and_python_quantity_alu_parity() -> None:
    pairs = [
        (120.0, "mm"),
        (0.10, "m"),
        (10.0, "MB"),
        (4096.0, "KB"),
        (35.0, "MPa"),
        (5076.32, "psi"),
        (7.0, "days"),
        (365.0, "days"),
        (100.0, "C"),
        (50.0, "%"),
        (10.0, "unknown_unit"),
    ]
    for val, unit in pairs:
        r_res = normalize_quantity(val, unit, use_native=True)
        p_res = normalize_quantity(val, unit, use_native=False)
        assert r_res == pytest.approx(p_res) if r_res is not None else p_res is None

    cases = [
        ("eq", 0.12, 0.12, "eq", 0.10, 0.10, 0.01, False),
        ("lte", 10485760.0, 10485760.0, "lte", 4194304.0, 4194304.0, 0.01, False),
        ("tolerance", 38.0, 42.0, "eq", 41.0, 41.0, 0.01, True),
        ("tolerance", 38.0, 42.0, "eq", 45.0, 45.0, 0.01, False),
        ("range", 38.0, 42.0, "eq", 40.0, 40.0, 0.01, True),
        ("gte", 31536000.0, 31536000.0, "lte", 7776000.0, 7776000.0, 0.01, False),
    ]
    for oa, la, ha, ob, lb, hb, tol, expected in cases:
        assert intervals_compatible(oa, la, ha, ob, lb, hb, tol, use_native=True) is expected
        assert intervals_compatible(oa, la, ha, ob, lb, hb, tol, use_native=False) is expected


def test_supersedes_amends_partial_amendment_and_four_way_conflicts() -> None:
    store = InMemorySpanStore()
    h_idx = HybridSpanIndex(use_native=True)
    hier = HierarchicalCorpusIndex(use_native_graph=True)

    # Base spec has Clause 3.1 (strength 35 MPa) and Clause 3.4 (curing 7 days) + interior scope
    ingest_text(
        store,
        "# Base Spec\n"
        "## Section 3.1 Strength\n"
        "Exterior structural units MUST achieve 35 MPa.\n"
        "Interior non-load-bearing units MUST achieve 30 MPa.\n\n"
        "## Section 3.4 Curing\n"
        "Exterior structural units require a minimum wet curing period of 7 days.\n",
        tenant_id="t1",
        doc_id="DOC-BASE",
        hybrid_index=h_idx,
        project_id="proj_1",
        collection_id="col_1",
        revision_id="rev-1",
        doc_lineage_id="lin-base",
        effective_from="2026-01-01",
        approval_status=ApprovalStatus.APPROVED,
    )
    # Partial amendment: AMENDS ONLY Section 3.4 (7 days -> 14 days), leaving Section 3.1 (35 MPa) active!
    ingest_text(
        store,
        "# Amendment 1\n"
        "## Section 3.4 Curing\n"
        "Amendment AM-01 amends DOC-BASE Section 3.4: exterior structural units require a "
        "minimum wet curing period of 14 days.\n",
        tenant_id="t1",
        doc_id="DOC-AMEND-34",
        hybrid_index=h_idx,
        project_id="proj_1",
        collection_id="col_1",
        revision_id="rev-2",
        doc_lineage_id="lin-amend-34",
        effective_from="2026-02-01",
        approval_status=ApprovalStatus.APPROVED,
        amends_doc_id="DOC-BASE",
        amended_clauses=("3.4",),
    )
    # Independent doc contradicting UN-AMENDED Section 3.1 (35 MPa vs 50 MPa) -> GENUINE_CONTRADICTION
    ingest_text(
        store,
        "# Independent Calc\n## Section 1.1\nExterior structural units require 50 MPa.\n",
        tenant_id="t1",
        doc_id="DOC-CALC",
        hybrid_index=h_idx,
        project_id="proj_1",
        collection_id="col_1",
        effective_from="2026-01-15",
        approval_status=ApprovalStatus.APPROVED,
    )
    # Field QA doc still referencing DOC-BASE Section 3.4 (7 days) -> STALE_REFERENCE_CONFLICT with DOC-AMEND-34
    ingest_text(
        store,
        "# Field QA\n"
        "## Section 2.0\n"
        "Inspectors verify exterior structural units wet curing for 7 days per DOC-BASE Section 3.4.\n",
        tenant_id="t1",
        doc_id="DOC-QA",
        hybrid_index=h_idx,
        project_id="proj_1",
        collection_id="col_1",
        effective_from="2026-01-20",
        approval_status=ApprovalStatus.APPROVED,
    )

    hier.build_collection_from_span_store(
        store, tenant_id="t1", project_id="proj_1", collection_id="col_1"
    )

    # Verify HCIREdgeType.AMENDS in graph
    amend_edges = hier.cross_span_graph.neighbors(
        "t1", "doc::t1::DOC-AMEND-34", relation_filter=HCIREdgeType.AMENDS.value, direction="out"
    )
    assert ("doc::t1::DOC-AMEND-34", "amends", "doc::t1::DOC-BASE") in amend_edges

    # 3-hop path DOC-QA -> DOC-BASE <- DOC-AMEND-34
    path = hier.trace_document_connection("t1", "DOC-QA", "DOC-AMEND-34", max_depth=4)
    assert len(path) >= 2

    analyzer = CollectionConflictAnalyzer()
    _claims, conflicts = analyzer.analyze_collection(
        store, tenant_id="t1", project_id="proj_1", collection_id="col_1"
    )
    classes = {(c.doc_a, c.doc_b, c.conflict_class) for c in conflicts}
    class_only = {c.conflict_class for c in conflicts}

    assert ConflictClassification.LEGITIMATE_SUPERSESSION in class_only
    assert ConflictClassification.STALE_REFERENCE_CONFLICT in class_only
    assert ConflictClassification.SCOPED_DIFFERENCE in class_only
    # Partial amendment: Section 3.1 of DOC-BASE remained active, so DOC-BASE vs DOC-CALC is GENUINE_CONTRADICTION
    assert ("DOC-BASE", "DOC-CALC", ConflictClassification.GENUINE_CONTRADICTION) in classes or (
        "DOC-CALC",
        "DOC-BASE",
        ConflictClassification.GENUINE_CONTRADICTION,
    ) in classes


@pytest.mark.asyncio
async def test_single_document_api_regression() -> None:
    svc = LargeIOService(rehydrate_on_boot=False)
    try:
        res = svc.ingest_document(
            tenant_id="t_reg",
            doc_id="single_doc",
            content="# Title\nThe single-document pipeline preserves backward compatibility cleanly.\n",
        )
        assert res["doc_id"] == "single_doc"
        assert res["span_count"] == 1
        q = await svc.query_document(
            tenant_id="t_reg",
            doc_id="single_doc",
            query="backward compatibility",
            mode=NavigatorTaskMode.LOCAL,
            use_transducer=False,
        )
        assert q["llm_tokens_used"] == 0
        assert "backward compatibility" in q["answer"]
    finally:
        svc.close()

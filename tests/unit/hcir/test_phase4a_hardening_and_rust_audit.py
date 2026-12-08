"""Phase 4A tests: Rust batch audit parity, durable IEvidenceAuditStore, restart persistence, and messy suite."""

from __future__ import annotations

import random
import re
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from benchmarks.evidence.messy_suite import run_messy_enterprise_benchmark
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.quantitative_conflicts import (
    _py_find_incompatible_claim_pairs,
    _rust_find_incompatible_claim_pairs,
    find_incompatible_claim_pairs,
)
from hbllm.hcir.stores.evidence_audit_store import (
    IEvidenceAuditStore,
    InMemoryEvidenceAuditStore,
    PostgresEvidenceAuditStore,
    SQLiteEvidenceAuditStore,
)
from hbllm.serving.large_io_service import LargeIOService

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


def _make_audit_store(kind: str, tmp_path: Path) -> IEvidenceAuditStore:
    if kind == "memory":
        return InMemoryEvidenceAuditStore()
    if kind == "sqlite":
        return SQLiteEvidenceAuditStore(tmp_path / "evidence_audit.db")
    if kind == "postgres":
        return PostgresEvidenceAuditStore(connection=_HermeticPgConn())
    raise ValueError(kind)


def test_rust_and_python_find_incompatible_claim_pairs_parity() -> None:
    """Rust inverted-index batch ALU matches Python reference across edge cases and 200-claim stress."""
    assert _rust_find_incompatible_claim_pairs is not None

    # Empty & single-element edge cases
    assert find_incompatible_claim_pairs([], [], [], []) == []
    assert _rust_find_incompatible_claim_pairs(["eq"], [1.0], [1.0], [["roof", "slope"]]) == []

    ops = ["eq", "eq", "gte", "lte", "eq", "range"]
    lows = [100.0, 120.0, 100.0, 95.0, 100.2, 105.0]
    highs = [100.0, 120.0, 100.0, 95.0, 100.2, 115.0]
    tokens = [
        ["roof", "insulation", "thickness"],  # 0: eq 100
        ["roof", "insulation", "thickness"],  # 1: eq 120
        ["roof", "insulation", "thickness"],  # 2: >= 100
        ["roof", "insulation", "thickness"],  # 3: <= 95
        ["roof", "insulation", "thickness"],  # 4: eq 100.2
        ["soil", "bearing"],  # 5: < min_shared_tokens with roof
    ]

    py_exact = sorted(_py_find_incompatible_claim_pairs(ops, lows, highs, tokens))
    rust_exact = sorted(_rust_find_incompatible_claim_pairs(ops, lows, highs, tokens))
    assert rust_exact == py_exact
    # Claim 5 shares 0 tokens with claims 0..4, so it never appears in any pair
    assert all(5 not in pair for pair in rust_exact)
    # Tight tolerance absorbs 100.0 vs 100.2 (pairs (0,4) and (2,4)) while keeping true conflicts
    py_tol = sorted(
        _py_find_incompatible_claim_pairs(ops, lows, highs, tokens, rel_tol=0.0, abs_tol=0.5)
    )
    rust_tol = sorted(
        _rust_find_incompatible_claim_pairs(ops, lows, highs, tokens, rel_tol=0.0, abs_tol=0.5)
    )
    assert rust_tol == py_tol
    assert (0, 4) not in rust_tol

    # 200-claim deterministic stress parity across mixed operators & sparse topics
    rng = random.Random(20261208)
    vocab = [f"topic_{k}" for k in range(18)]
    s_ops: list[str] = []
    s_lows: list[float] = []
    s_highs: list[float] = []
    s_tokens: list[list[str]] = []
    for _ in range(200):
        op = rng.choice(["eq", "gte", "lte", "gt", "lt", "range"])
        base = float(rng.choice([30, 35, 40, 100, 120]))
        span = 10.0 if op == "range" else 0.0
        s_ops.append(op)
        s_lows.append(base)
        s_highs.append(base + span)
        s_tokens.append(rng.sample(vocab, k=3))

    assert sorted(
        _rust_find_incompatible_claim_pairs(
            s_ops, s_lows, s_highs, s_tokens, rel_tol=1e-6, abs_tol=0.0, min_shared_tokens=2
        )
    ) == sorted(
        _py_find_incompatible_claim_pairs(
            s_ops, s_lows, s_highs, s_tokens, rel_tol=1e-6, abs_tol=0.0, min_shared_tokens=2
        )
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_evidence_audit_store_three_backend_parity_and_isolation(
    backend: str, tmp_path: Path
) -> None:
    """InMemory, SQLite, and Postgres evidence audit stores preserve exact semantics & tenancy."""
    store = _make_audit_store(backend, tmp_path)
    try:
        store.upsert_collection("tenant_a", "p1", "c1", "Alpha", {"v": 1}, 1000.0, 1000.0)
        store.upsert_collection("tenant_a", "p2", "c2", "Beta", {}, 1001.0, 1001.0)
        store.upsert_collection("tenant_b", "p1", "c1", "OtherTenant", {}, 1002.0, 1002.0)

        cols_a = store.list_collections("tenant_a")
        assert {c["collection_id"] for c in cols_a} == {"c1", "c2"}
        assert (
            store.list_collections("tenant_a", authorized_project_ids=["p1"])[0]["collection_id"]
            == "c1"
        )
        assert len(store.list_collections("tenant_a", authorized_project_ids=["p1"])) == 1
        assert store.list_collections("tenant_b")[0]["name"] == "OtherTenant"

        store.save_execution(
            "tenant_a",
            "exec_01",
            "p1",
            "c1",
            "Audit roof",
            "global_audit",
            1003.0,
            {
                "execution_id": "exec_01",
                "project_id": "p1",
                "collection_id": "c1",
                "query": "Audit roof",
                "mode": "global_audit",
                "abstained": False,
                "conflicts": [{"conflict_id": "cf_123"}],
            },
        )
        got_exec = store.get_execution("tenant_a", "exec_01")
        assert got_exec is not None
        assert got_exec["project_id"] == "p1"
        assert got_exec["conflicts"][0]["conflict_id"] == "cf_123"
        assert store.get_execution("tenant_b", "exec_01") is None

        conflict_rec = {
            "conflict_id": "cf_123",
            "conflict_class": "genuine_contradiction",
            "doc_a": "DOC-1",
            "doc_b": "DOC-2",
            "span_a": "s1",
            "span_b": "s2",
            "claim_a_text": "120 mm",
            "claim_b_text": "0.10 m",
            "canonical_unit": "m",
            "value_a_canonical": [0.12, 0.12],
            "value_b_canonical": [0.10, 0.10],
            "lineage_explanation": "Mismatch",
            "reasoning_path": [],
            "requires_human_review": True,
            "project_id": "p1",
            "collection_id": "c1",
            "execution_id": "exec_01",
        }
        store.upsert_conflict("tenant_a", conflict_rec)
        assert store.attach_conflict_intervention("tenant_b", "cf_123", "int_bad") is False
        assert store.attach_conflict_intervention("tenant_a", "cf_123", "int_good_1") is True
        got = store.get_conflict("tenant_a", "cf_123")
        assert got is not None and got["intervention_id"] == "int_good_1"

        # Re-upserting the conflict without intervention_id MUST preserve existing escalation link
        store.upsert_conflict("tenant_a", conflict_rec)
        got_after = store.get_conflict("tenant_a", "cf_123")
        assert got_after is not None and got_after["intervention_id"] == "int_good_1"
        assert store.get_conflict("tenant_b", "cf_123") is None
    finally:
        store.close()


@pytest.mark.asyncio
async def test_large_io_service_restart_persistence_and_escalation(tmp_path: Path) -> None:
    """Collections, executions, conflicts, and HITL intervention links survive full restart."""
    db_file = tmp_path / "persistent_evidence.db"

    svc1 = LargeIOService(db_path=db_file, rehydrate_on_boot=True)
    try:
        svc1.register_collection(
            tenant_id="tenant_persist",
            project_id="proj_p",
            collection_id="col_p",
            name="Persistent Spec Pack",
        )
        svc1.ingest_collection_document(
            tenant_id="tenant_persist",
            project_id="proj_p",
            collection_id="col_p",
            doc_id="A-SPEC",
            effective_from="2026-01-01",
            content="# Roof Assembly\nRoof thermal insulation thickness is 120 mm.\n",
        )
        svc1.ingest_collection_document(
            tenant_id="tenant_persist",
            project_id="proj_p",
            collection_id="col_p",
            doc_id="B-MEP",
            effective_from="2026-01-10",
            content="# Mechanical Load\nRoof thermal insulation thickness is 0.10 m.\n",
        )
        res = await svc1.query_collection(
            tenant_id="tenant_persist",
            project_id="proj_p",
            collection_id="col_p",
            query="Audit roof thermal insulation thickness",
            mode=NavigatorTaskMode.GLOBAL_AUDIT,
            use_transducer=False,
        )
        exec_id = str(res["execution_id"])
        genuine = [cf for cf in res["conflicts"] if cf["conflict_class"] == "genuine_contradiction"]
        assert len(genuine) == 1
        cf_id = str(genuine[0]["conflict_id"])
        assert svc1.attach_conflict_intervention(
            tenant_id="tenant_persist", conflict_id=cf_id, intervention_id="int_persist_42"
        )
    finally:
        svc1.close()

    # Reopen brand-new LargeIOService instance from disk only
    svc2 = LargeIOService(db_path=db_file, rehydrate_on_boot=True)
    try:
        cols = svc2.list_collections(tenant_id="tenant_persist", project_id="proj_p")
        assert len(cols) == 1
        assert cols[0]["collection_id"] == "col_p"
        assert cols[0]["document_count"] == 2

        rec = svc2.get_execution_record(tenant_id="tenant_persist", execution_id=exec_id)
        assert rec is not None
        assert rec["collection_id"] == "col_p"
        assert any(c["conflict_id"] == cf_id for c in rec["conflicts"])

        cf_loaded = svc2.get_known_conflict(tenant_id="tenant_persist", conflict_id=cf_id)
        assert cf_loaded is not None
        assert cf_loaded["intervention_id"] == "int_persist_42"
        # Strict cross-tenant isolation after restart
        assert svc2.get_known_conflict(tenant_id="other_tenant", conflict_id=cf_id) is None
        assert svc2.get_execution_record(tenant_id="other_tenant", execution_id=exec_id) is None
    finally:
        svc2.close()


def test_messy_enterprise_benchmark_v2_gates() -> None:
    """30-doc 5-format messy enterprise benchmark v2 meets strict accuracy, abstention, and zero-LLM gates."""
    report = run_messy_enterprise_benchmark()
    assert report["doc_count"] == 30
    assert set(report["format_counts"].keys()) == {"csv", "docx", "md", "pdf", "xlsx"}
    assert report["query_count"] == 12
    assert report["answerable_queries"] == 8
    assert report["unanswerable_queries"] == 4
    assert report["abstention_accuracy"] == 1.0
    assert report["page_attribution_accuracy"] == 1.0
    assert report["conflict_accuracy"] >= 0.9
    assert report["answer_recall"] >= 0.9
    assert report["evidence_recall"] >= 0.9
    assert report["llm_tokens_used"] == 0

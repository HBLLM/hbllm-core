"""Phase P2 tests: EvidenceBundle, ContextNavigatorOperator (all 6 modes),
deterministic map-reduce, zero-truncation global sweeps, and OperatorRegistry wiring."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pytest

from hbllm.hcir.memory import HierarchicalCorpusIndex
from hbllm.hcir.reasoning.evidence_bundle import (
    CandidateSpan,
    EvidenceBundle,
    EvidenceBundleBuilder,
    NavigatorTaskMode,
)
from hbllm.hcir.reasoning.operators import (
    CognitiveContext,
    ContextNavigatorOperator,
    FrozenGraphView,
    ProblemType,
    ReasoningBudget,
    ReasoningProblem,
    ResultStatus,
    create_default_operator_registry,
)
from hbllm.hcir.stores import HybridSpanIndex, InMemorySpanStore, SQLiteSpanStore, ingest_text
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState


class TestEvidenceBundle:
    def test_dedup_budget_bounds_and_hash_integrity(self, tmp_path: Path) -> None:
        db_path = tmp_path / "bundle_test.db"
        store = SQLiteSpanStore(db_path)
        text = "\n".join(
            f"# Sec {i}\nContent block {i} with distinct anchor token_block_{i:03d}.\n"
            + ("filler payload line\n" * 12)
            for i in range(10)
        )
        manifest = ingest_text(
            store,
            text,
            tenant_id="t_bnd",
            doc_id="doc_bnd",
            target_span_bytes=400,
            min_span_bytes=150,
            overlap_bytes=0,
        )
        spans = store.list_document_spans("t_bnd", "doc_bnd")
        assert len(spans) >= 4

        # Supply duplicate candidates + cross-tenant noise + varying scores
        cands = [
            CandidateSpan(
                span_id=spans[0].span_id,
                tenant_id="t_bnd",
                doc_id="doc_bnd",
                ordinal=spans[0].ordinal,
                score=0.4,
                reasons=("map",),
            ),
            CandidateSpan(
                span_id=spans[0].span_id,
                tenant_id="t_bnd",
                doc_id="doc_bnd",
                ordinal=spans[0].ordinal,
                score=0.9,
                reasons=("exact",),
            ),
            CandidateSpan(
                span_id=spans[-1].span_id,
                tenant_id="t_bnd",
                doc_id="doc_bnd",
                ordinal=spans[-1].ordinal,
                score=0.8,
                reasons=("symbol",),
            ),
            CandidateSpan(
                span_id=spans[1].span_id,
                tenant_id="other_tenant",
                doc_id="doc_bnd",
                ordinal=spans[1].ordinal,
                score=9.9,
                reasons=("leaked",),
            ),
        ]

        bundle = EvidenceBundleBuilder.build(
            store,
            cands,
            tenant_id="t_bnd",
            doc_id="doc_bnd",
            query="token_block",
            task_mode=NavigatorTaskMode.LOCAL,
            max_bundle_tokens=220,
            max_items=5,
            max_excerpt_chars=300,
            verify_hashes=True,
        )
        assert isinstance(bundle, EvidenceBundle)
        # Cross-tenant candidate excluded; duplicate merged to highest score + both reasons.
        assert all(it.tenant_id == "t_bnd" for it in bundle.items)
        assert bundle.items[0].span_id == spans[0].span_id
        assert bundle.items[0].score == 0.9
        assert set(bundle.items[0].reasons) == {"map", "exact"}
        assert bundle.total_tokens <= 220 or len(bundle.items) == 1
        assert "EvidenceBundle" in bundle.render_compact_brief()

        # Commit bundle node cleanly into HCIRWorkspaceState via ConstitutionalVerifier.
        ws = HCIRWorkspaceState()
        ops = bundle.to_transaction_operations(existing_node_ids=frozenset(ws.graph.nodes.keys()))
        tx = ws.commit_operations(ops, author="context_navigator", tenant_id="t_bnd")
        assert tx.is_committed is True
        assert f"ev_bundle_{bundle.bundle_id}" in ws.graph.nodes

        # Tampering span triggers integrity error during bundle assembly.
        orig = store.read_span_bytes("t_bnd", spans[0].span_id)
        assert orig is not None
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE hcir_spans SET canonical_bytes = ? WHERE tenant_id = ? AND span_id = ?",
                (sqlite3.Binary(b"Z" + orig[1:]), "t_bnd", spans[0].span_id),
            )
            conn.commit()
        with pytest.raises(ValueError, match="Integrity hash mismatch"):
            EvidenceBundleBuilder.build(
                store,
                cands[:1],
                tenant_id="t_bnd",
                doc_id="doc_bnd",
                query="token_block",
                task_mode=NavigatorTaskMode.LOCAL,
                verify_hashes=True,
            )
        assert manifest.span_count == len(spans)


class TestContextNavigatorAllModes:
    @staticmethod
    def _build_rich_corpus() -> tuple[
        InMemorySpanStore, HybridSpanIndex, HierarchicalCorpusIndex, HCIRWorkspaceState
    ]:
        store = InMemorySpanStore()
        h_idx = HybridSpanIndex(use_native=True)
        ws = HCIRWorkspaceState()

        parts: list[str] = [
            "# Policy & Core Definitions\n"
            "def resolve_quorum_epoch(epoch_id: int) -> str:\n"
            "    return f'epoch_{epoch_id}'\n"
            "strict_wal_mode is enabled across all storage partitions.\n"
            "ENDPOINT /v1/health metric_latency=12ms region=us_east\n",
        ]
        # Build 46 endpoints + structured metrics + filler spanning dozens of spans
        for i in range(1, 47):
            region = "us_east" if i % 2 == 0 else "eu_west"
            lat = 10 + (i % 5) * 5
            parts.append(
                f"# Shard {i:02d}: Telemetry\n"
                f"Service shard {i} status nominal without conflict.\n"
                f"ENDPOINT /v1/shard_{i:02d}/status metric_latency={lat}ms region={region}\n"
            )
        parts.append(
            "# Late Service Integration & Override\n"
            "from core.defs import resolve_quorum_epoch\n"
            "def dispatch_late_epoch(n: int) -> str:\n"
            "    return resolve_quorum_epoch(n)\n"
            "strict_wal_mode is not enabled across all storage partitions.\n"
        )

        ingest_text(
            store,
            "\n".join(parts),
            tenant_id="t_nav",
            doc_id="mixed_spec",
            target_span_bytes=360,
            min_span_bytes=128,
            overlap_bytes=0,
            workspace=ws,
            hybrid_index=h_idx,
        )
        hier = HierarchicalCorpusIndex(use_native_graph=True)
        hier.build_from_span_store(
            store,
            tenant_id="t_nav",
            doc_id="mixed_spec",
            workspace=ws,
            max_spans_per_section=5,
            min_spans_per_section=2,
            use_discourse_propositions=False,
        )
        return store, h_idx, hier, ws

    def test_registry_selection_and_local_multihop_graph_modes(self) -> None:
        store, h_idx, hier, ws = self._build_rich_corpus()
        registry = create_default_operator_registry()
        assert "context_navigator" in registry.operator_ids

        view = FrozenGraphView.from_graph(ws.graph)

        # Unrelated problem must score 0.0 so standard reasoning tests stay unaffected.
        unrelated = ReasoningProblem(
            problem_type=ProblemType.DEDUCTION
            if hasattr(ProblemType, "DEDUCTION")
            else ProblemType.CONSTRAINT,
            description="A implies B",
        )
        nav_op = registry.get("context_navigator")
        assert isinstance(nav_op, ContextNavigatorOperator)
        assert (
            nav_op.can_handle(unrelated, CognitiveContext(graph_view=view, problem=unrelated))
            == 0.0
        )

        # 1. LOCAL mode via OperatorRegistry + execute()
        local_prob = ReasoningProblem(
            problem_type=ProblemType.EXPLANATION,
            description="Find resolve_quorum_epoch definition",
            parameters=(
                ("navigator_mode", "local"),
                ("doc_id", "mixed_spec"),
                ("query", "resolve_quorum_epoch"),
                ("span_store", store),
                ("hybrid_index", h_idx),
                ("hierarchical_index", hier),
                ("max_bundle_tokens", 1200),
            ),
        )
        local_ctx = CognitiveContext(
            graph_view=view,
            problem=local_prob,
            budget=ReasoningBudget(compute_ms=2000),
            scope=Scope(tenant_id="t_nav"),
        )
        scores = registry.select(local_prob, local_ctx)
        assert any(s.operator_id == "context_navigator" and s.composite_score > 0.0 for s in scores)
        res_local = nav_op.execute(local_prob, local_ctx)
        assert res_local.status == ResultStatus.SUCCESS
        bnd_local: EvidenceBundle = res_local.conclusions["bundle"]
        assert bnd_local.items
        assert any("resolve_quorum_epoch" in it.text_excerpt for it in bnd_local.items)
        assert res_local.proposed_transitions
        tx = ws.commit_operations(
            res_local.proposed_transitions, author="context_navigator", tenant_id="t_nav"
        )
        assert tx.is_committed is True

        # 2. MULTI_HOP mode connects early def to late usage
        hop_prob = ReasoningProblem(
            problem_type=ProblemType.EXPLANATION,
            parameters=(
                ("navigator_mode", NavigatorTaskMode.MULTI_HOP.value),
                ("doc_id", "mixed_spec"),
                ("query", "resolve_quorum_epoch"),
                ("seed_symbols", ("resolve_quorum_epoch",)),
                ("span_store", store),
                ("hybrid_index", h_idx),
                ("hierarchical_index", hier),
                ("max_hops", 3),
            ),
        )
        res_hop = nav_op.execute(
            hop_prob,
            CognitiveContext(graph_view=view, problem=hop_prob, scope=Scope(tenant_id="t_nav")),
        )
        assert res_hop.status == ResultStatus.SUCCESS
        bnd_hop: EvidenceBundle = res_hop.conclusions["bundle"]
        assert len(bnd_hop.graph_paths) >= 1
        assert len(bnd_hop.items) >= 2

        # 3. GRAPH_REASONING mode
        graph_prob = ReasoningProblem(
            problem_type=ProblemType.CAUSAL,
            parameters=(
                ("navigator_mode", NavigatorTaskMode.GRAPH_REASONING.value),
                ("doc_id", "mixed_spec"),
                ("seed_symbols", ("resolve_quorum_epoch",)),
                ("span_store", store),
                ("hierarchical_index", hier),
            ),
        )
        res_graph = nav_op.execute(
            graph_prob,
            CognitiveContext(graph_view=view, problem=graph_prob, scope=Scope(tenant_id="t_nav")),
        )
        assert res_graph.status == ResultStatus.SUCCESS
        assert res_graph.conclusions["graph_path_count"] >= 1

    def test_global_enumeration_aggregation_and_audit_modes(self) -> None:
        store, h_idx, hier, ws = self._build_rich_corpus()
        nav = ContextNavigatorOperator(
            span_store=store, hybrid_index=h_idx, hierarchical_index=hier
        )
        view = FrozenGraphView.from_graph(ws.graph)
        total_spans = len(store.list_document_spans("t_nav", "mixed_spec"))

        # 4. GLOBAL_ENUMERATION finds ALL 47 ENDPOINT entries despite top_k=3 and max_items=4
        enum_prob = ReasoningProblem(
            parameters=(
                ("navigator_mode", "global_enumeration"),
                ("doc_id", "mixed_spec"),
                ("top_k", 3),
                ("max_items", 4),
                ("partition_size", 5),
                ("enum_pattern", r"ENDPOINT\s+(?P<path>/v1/\S+)"),
            ),
        )
        res_enum = nav.execute(
            enum_prob,
            CognitiveContext(graph_view=view, problem=enum_prob, scope=Scope(tenant_id="t_nav")),
        )
        assert res_enum.status == ResultStatus.SUCCESS
        bnd_enum: EvidenceBundle = res_enum.conclusions["bundle"]
        assert bnd_enum.completeness_satisfied is True
        assert bnd_enum.coverage_score == 1.0
        assert len(bnd_enum.enumerated_records) == 47
        assert len(bnd_enum.items) <= 4  # Evidence bundle stayed strictly bounded!

        # 5. GLOBAL_AGGREGATION deterministic map-reduce independent of partition_size
        agg_probs = [
            ReasoningProblem(
                parameters=(
                    ("navigator_mode", "global_aggregation"),
                    ("doc_id", "mixed_spec"),
                    ("partition_size", p_sz),
                    ("agg_pattern", r"metric_latency=(?P<value>\d+)ms\s+region=(?P<group>\w+)"),
                ),
            )
            for p_sz in (3, 11)
        ]
        res_a = nav.execute(
            agg_probs[0],
            CognitiveContext(graph_view=view, problem=agg_probs[0], scope=Scope(tenant_id="t_nav")),
        )
        res_b = nav.execute(
            agg_probs[1],
            CognitiveContext(graph_view=view, problem=agg_probs[1], scope=Scope(tenant_id="t_nav")),
        )
        assert res_a.status == ResultStatus.SUCCESS
        m_a = res_a.conclusions["aggregated_metrics"]
        m_b = res_b.conclusions["aggregated_metrics"]
        assert m_a == m_b
        assert m_a["spans_scanned"] == total_spans
        assert m_a["numeric_count"] == 47
        assert m_a["numeric_min"] == 10.0
        assert m_a["numeric_max"] == 30.0
        expected_sum = 12.0 + sum(10.0 + (i % 5) * 5.0 for i in range(1, 47))
        assert math.isclose(m_a["numeric_sum"], expected_sum, rel_tol=1e-9)
        assert m_a["group_counts"] == {"eu_west": 23, "us_east": 24}

        # 6. GLOBAL_AUDIT discovers distant strict_wal_mode contradiction + rule hits
        audit_prob = ReasoningProblem(
            parameters=(
                ("navigator_mode", "global_audit"),
                ("doc_id", "mixed_spec"),
                ("partition_size", 7),
                ("audit_rules", (("wal_rule", r"strict_wal_mode is (?:not )?enabled"),)),
            ),
        )
        res_audit = nav.execute(
            audit_prob,
            CognitiveContext(graph_view=view, problem=audit_prob, scope=Scope(tenant_id="t_nav")),
        )
        assert res_audit.status == ResultStatus.SUCCESS
        bnd_audit: EvidenceBundle = res_audit.conclusions["bundle"]
        assert len(bnd_audit.contradictions) >= 1
        assert any(f["kind"] == "rule_match" for f in bnd_audit.audit_findings)
        assert bnd_audit.completeness_satisfied is True

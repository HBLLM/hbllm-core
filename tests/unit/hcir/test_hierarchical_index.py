"""Phase P1 tests: Three-level HCIR hierarchy, DEFINES/REFERENCES edges,
cross-span Rust/Python graph parity, and deterministic/candidate extraction."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from hbllm.hcir.graph import ClaimNode, ConceptNode, HCIREdgeType
from hbllm.hcir.memory import (
    CandidateClaim,
    CrossSpanGraph,
    HierarchicalCorpusIndex,
    PythonCrossSpanGraph,
)
from hbllm.hcir.stores import (
    InMemorySpanStore,
    SQLiteSpanStore,
    VerbatimSpan,
    ingest_stream,
    ingest_text,
)
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.workspace_tiers import TieredWorkspace


class _StubCandidateExtractor:
    """Simulated optional bounded neural extractor emitting valid + invalid candidates."""

    def extract_candidates(self, span: VerbatimSpan, text: str) -> list[CandidateClaim]:
        out: list[CandidateClaim] = []
        if "protocol_v2 rollout" in text:
            out.append(
                CandidateClaim(
                    subject="protocol_v2",
                    predicate="is",
                    object_value="enabled",
                    statement="protocol_v2 is enabled in cluster gateway.",
                    polarity=1,
                )
            )
        if "deprecate protocol_v2" in text:
            out.append(
                CandidateClaim(
                    subject="protocol_v2",
                    predicate="is",
                    object_value="disabled",
                    statement="protocol_v2 is disabled in cluster gateway.",
                    polarity=1,
                )
            )
            # Malformed candidate must be rejected safely by validation.
            out.append(
                CandidateClaim(
                    subject="",
                    predicate="is",
                    object_value="broken",
                    statement="",
                    polarity=1,
                )
            )
        return out


class TestCrossSpanGraphParity:
    def test_rust_and_python_cross_span_graphs_match_semantics(self) -> None:
        rust_g = CrossSpanGraph(use_native=True)
        py_g = CrossSpanGraph(use_native=False)
        assert rust_g.is_native is True
        assert py_g.is_native is False
        assert isinstance(py_g._backend, PythonCrossSpanGraph)

        for g in (rust_g, py_g):
            g.put_node("t1", "span_early", '{"ord": 1}')
            g.put_node("t1", "span_mid", '{"ord": 200}')
            g.put_node("t1", "span_late", '{"ord": 590}')
            added = g.link_edges_batch(
                "t1",
                [
                    (
                        "span_early",
                        HCIREdgeType.DEFINES.value,
                        "sym::FluxGate",
                        "doc_1",
                        "span_early",
                    ),
                    (
                        "span_mid",
                        HCIREdgeType.DEPENDS_ON.value,
                        "sym::FluxGate",
                        "doc_1",
                        "span_mid",
                    ),
                    (
                        "span_late",
                        HCIREdgeType.REFERENCES.value,
                        "sym::FluxGate",
                        "doc_2",
                        "span_late",
                    ),
                    (
                        "span_early",
                        HCIREdgeType.DEFINES.value,
                        "sym::FluxGate",
                        "doc_1",
                        "span_early",
                    ),
                ],
            )
            assert added == 3  # Duplicate edge ignored cleanly.
            g.link_edge(
                "t2", "span_t2", HCIREdgeType.DEFINES.value, "sym::FluxGate", doc_id="doc_1"
            )

        assert rust_g.stats("t1") == py_g.stats("t1") == (4, 3)
        assert rust_g.stats("t2") == py_g.stats("t2") == (2, 1)
        assert rust_g.get_node_meta("t1", "span_early") == py_g.get_node_meta("t1", "span_early")
        assert rust_g.get_node_meta("t2", "span_early") is None

        # Neighbor direction & filter parity
        for direction in ("in", "out", "both"):
            r_nbrs = rust_g.neighbors("t1", "sym::FluxGate", direction=direction)
            p_nbrs = py_g.neighbors("t1", "sym::FluxGate", direction=direction)
            assert r_nbrs == p_nbrs

        r_refs = rust_g.neighbors(
            "t1", "sym::FluxGate", relation_filter=HCIREdgeType.REFERENCES.value, direction="in"
        )
        p_refs = py_g.neighbors(
            "t1", "sym::FluxGate", relation_filter=HCIREdgeType.REFERENCES.value, direction="in"
        )
        assert r_refs == p_refs == [("span_late", "references", "sym::FluxGate")]

        # BFS shortest path (undirected connects early def <-> symbol <-> late usage)
        r_path = rust_g.bfs_shortest_path(
            "t1", "span_late", "span_early", max_depth=4, undirected=True
        )
        p_path = py_g.bfs_shortest_path(
            "t1", "span_late", "span_early", max_depth=4, undirected=True
        )
        assert r_path == p_path
        assert len(r_path) == 2

        # Directed shortest path should NOT cross backward against arrow
        assert (
            rust_g.bfs_shortest_path("t1", "span_late", "span_early", max_depth=4, undirected=False)
            == []
        )
        assert (
            py_g.bfs_shortest_path("t1", "span_late", "span_early", max_depth=4, undirected=False)
            == []
        )

        # Extract subgraph parity (including max_nodes cap)
        assert rust_g.extract_subgraph("t1", "sym::FluxGate", depth=1, max_nodes=10) == (
            py_g.extract_subgraph("t1", "sym::FluxGate", depth=1, max_nodes=10)
        )
        r_cap, _ = rust_g.extract_subgraph("t1", "sym::FluxGate", depth=2, max_nodes=2)
        p_cap, _ = py_g.extract_subgraph("t1", "sym::FluxGate", depth=2, max_nodes=2)
        assert len(r_cap) == len(p_cap) == 2

        # Tenant-scoped doc deletion removes doc_2 only
        assert rust_g.remove_document("t1", "doc_2") == py_g.remove_document("t1", "doc_2") == 1
        assert rust_g.stats("t1")[1] == py_g.stats("t1")[1] == 2
        assert rust_g.stats("t2")[1] == py_g.stats("t2")[1] == 1


class TestThreeLevelHierarchyAndExtraction:
    def test_tiered_workspace_hierarchy_and_symbol_navigation(self) -> None:
        store = InMemorySpanStore()
        tiered = TieredWorkspace()
        docs: list[str] = [
            "# Section 0: Auth Core\n"
            "def validate_tenant_token(token_str: str) -> bool:\n"
            "    return bool(token_str)\n\n"
            "**TenantScope**: Partition boundary invariant for HCIR memory.\n"
            "AuditEngine depends on TenantScope.\n",
            *[
                f"# Section {i}: Telemetry Stream\n"
                f"Metric entry {i} logs heartbeat counter without altering quorum.\n"
                for i in range(1, 20)
            ],
            "# Section 20: Gateway Dispatch\n"
            "from auth.core import validate_tenant_token\n"
            "def handle_request(tok: str) -> bool:\n"
            "    return validate_tenant_token(tok)\n",
        ]
        ingest_text(
            store,
            "\n".join(docs),
            tenant_id="tenant_arch",
            doc_id="system_codebase",
            target_span_bytes=320,
            min_span_bytes=128,
            overlap_bytes=0,
        )

        hier = HierarchicalCorpusIndex(use_native_graph=True)
        cmap = hier.build_from_span_store(
            store,
            tenant_id="tenant_arch",
            doc_id="system_codebase",
            tiered_workspace=tiered,
            target_tier=WorkspaceTier.PERSISTENT,
            max_spans_per_section=5,
            min_spans_per_section=2,
        )

        assert cmap.total_spans >= 4
        assert cmap.total_sections >= 2
        assert "validate_tenant_token" in cmap.symbol_definitions
        assert "validate_tenant_token" in cmap.symbol_references

        # Verify Level-1 sections and Level-2 map committed to TieredWorkspace persistent tier.
        persistent_ws = tiered.persistent
        assert persistent_ws.get_node(cmap.map_id) is not None
        assert isinstance(persistent_ws.get_node(cmap.map_id), ConceptNode)
        sec_nodes = [persistent_ws.get_node(sid) for sid in cmap.section_ids]
        assert all(isinstance(n, ConceptNode) for n in sec_nodes)

        edge_types = {e.edge_type for e in persistent_ws.graph.all_edges()}
        assert HCIREdgeType.CONTAINS in edge_types
        assert HCIREdgeType.PART_OF in edge_types
        assert HCIREdgeType.DEFINES in edge_types
        assert HCIREdgeType.REFERENCES in edge_types

        # Global map locates target section without reading Level-0 spans.
        located = hier.locate_sections(
            "tenant_arch", "system_codebase", query_symbols=("validate_tenant_token",)
        )
        assert len(located) >= 2
        def_spans = hier.find_symbol_definitions(
            "tenant_arch", "system_codebase", "validate_tenant_token"
        )
        ref_spans = hier.find_symbol_references(
            "tenant_arch", "system_codebase", "validate_tenant_token"
        )
        assert def_spans and ref_spans
        path = hier.trace_span_connection("tenant_arch", def_spans[0], ref_spans[0])
        assert len(path) == 2

    def test_distant_symbol_linking_and_contradiction_across_large_corpus(
        self, tmp_path: Path
    ) -> None:
        """Across 600+ spans (~900k tokens), link early definition to late usage and
        detect contradictory policy claims separated by the full corpus distance."""
        store = SQLiteSpanStore(tmp_path / "p1_large.db")
        ws = HCIRWorkspaceState()

        filler = (
            "Telemetry log chunk: deterministic frame check passed without structural drift "
            "or pending migration work inside steady pipeline segment.\n"
        ) * 75  # ~10.3 KB

        def _gen() -> Iterator[bytes]:
            yield (
                b"# Chapter 1: Ledger Spec\n"
                b"def verify_quorum_ledger_v9(tx_root: str) -> bool:\n"
                b"    return len(tx_root) == 64\n"
                b"max_retry_window is enabled across gateway nodes.\n"
            )
            for idx in range(110):
                yield f"## Filler Block {idx:03d}\n{filler}".encode()
            yield (
                b"# Chapter 99: Late Override\n"
                b"from ledger.spec import verify_quorum_ledger_v9\n"
                b"def execute_late_audit(tx: str) -> bool:\n"
                b"    return verify_quorum_ledger_v9(tx)\n"
                b"max_retry_window is not enabled across gateway nodes.\n"
            )

        manifest = ingest_stream(
            store,
            _gen(),
            tenant_id="tenant_scale",
            doc_id="policy_and_code",
            target_span_bytes=6144,
            min_span_bytes=2048,
            overlap_bytes=0,
            workspace=ws,
        )
        assert manifest.span_count >= 180

        hier = HierarchicalCorpusIndex(use_native_graph=True)
        cmap = hier.build_from_span_store(
            store,
            tenant_id="tenant_scale",
            doc_id="policy_and_code",
            workspace=ws,
            max_spans_per_section=12,
            min_spans_per_section=6,
            use_discourse_propositions=False,
        )

        assert cmap.total_sections >= 15
        defs = hier.find_symbol_definitions(
            "tenant_scale", "policy_and_code", "verify_quorum_ledger_v9"
        )
        refs = hier.find_symbol_references(
            "tenant_scale", "policy_and_code", "verify_quorum_ledger_v9"
        )
        assert defs == ["policy_and_code::s000000"]
        assert refs and refs[-1] != defs[0]

        path = hier.trace_span_connection("tenant_scale", defs[0], refs[-1])
        assert len(path) == 2

        contras = hier.find_contradictions("tenant_scale", "policy_and_code")
        assert len(contras) >= 1
        c = contras[0]
        assert c.span_a_id == "policy_and_code::s000000"
        assert c.span_b_id != c.span_a_id
        assert any(e.edge_type == HCIREdgeType.CONTRADICTS for e in ws.graph.all_edges())

    def test_optional_candidate_claim_extractor_commits_verified_claims(self) -> None:
        store = InMemorySpanStore()
        ws = HCIRWorkspaceState()
        ingest_text(
            store,
            "# Stage 1\nBegin protocol_v2 rollout on staging shard.\n\n"
            + ("Neutral status observation line.\n" * 40)
            + "\n# Stage 2\nNotice to deprecate protocol_v2 immediately.\n",
            tenant_id="tenant_cand",
            doc_id="rollout_doc",
            target_span_bytes=300,
            min_span_bytes=128,
            overlap_bytes=0,
        )

        hier = HierarchicalCorpusIndex(use_native_graph=True)
        cmap = hier.build_from_span_store(
            store,
            tenant_id="tenant_cand",
            doc_id="rollout_doc",
            workspace=ws,
            max_spans_per_section=8,
            min_spans_per_section=2,
            candidate_extractor=_StubCandidateExtractor(),
        )
        assert cmap.claim_count >= 2
        assert len(cmap.contradiction_pairs) >= 1
        claims = [n for n in ws.graph.all_nodes() if isinstance(n, ClaimNode)]
        assert any(c.source_type == "neural_candidate" for c in claims)
        assert any(e.edge_type == HCIREdgeType.CONTRADICTS for e in ws.graph.all_edges())
        assert any(e.edge_type == HCIREdgeType.DERIVED_FROM for e in ws.graph.all_edges())

"""Unit tests for HCIRWorkspaceState — graph ops, resources, forking, queries."""

import pytest

from hbllm.hcir.graph import (
    BeliefNode,
    FactNode,
    GoalNode,
    HCIREdge,
    HCIREdgeType,
    HCIRNodeType,
    NodeLifecycle,
)
from hbllm.hcir.query import GraphQuery
from hbllm.hcir.workspace import HCIRWorkspaceState, ResourceBudget


class TestWorkspaceNodeOperations:
    """Test event-logged graph operations."""

    def test_add_and_get_node(self):
        ws = HCIRWorkspaceState()
        node = GoalNode(id="g1", description="Test goal")
        ws.add_node(node)
        assert ws.get_node("g1") is not None
        assert ws.graph.node_count == 1

    def test_upsert_node(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="v1"))
        ws.upsert_node(GoalNode(id="g1", description="v2"))
        node = ws.get_node("g1")
        assert isinstance(node, GoalNode)
        assert node.description == "v2"

    def test_remove_node(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="a"))
        removed = ws.remove_node("g1")
        assert removed is not None
        assert ws.get_node("g1") is None

    def test_add_and_remove_edge(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="a"))
        ws.add_node(FactNode(id="f1", claim="b"))
        edge = HCIREdge(id="e1", edge_type=HCIREdgeType.SUPPORTS, sources=["f1"], targets=["g1"])
        ws.add_edge(edge)
        assert ws.get_edge("e1") is not None
        ws.remove_edge("e1")
        assert ws.get_edge("e1") is None


class TestWorkspaceEventLogging:
    """Test that operations produce events in the event store."""

    def test_events_recorded(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="a"))
        ws.add_node(FactNode(id="f1", claim="b"))
        ws.add_edge(
            HCIREdge(id="e1", edge_type=HCIREdgeType.SUPPORTS, sources=["f1"], targets=["g1"])
        )
        ws.remove_node("g1")
        # Should have: snapshot_created(bootstrap) + node_added + node_added + edge_added + node_removed
        events = ws.event_store.get_events()
        assert len(events) >= 3  # At least the three graph mutation events


class TestWorkspaceQuery:
    """Test declarative query API."""

    def test_query_by_type(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="a"))
        ws.add_node(GoalNode(id="g2", description="b"))
        ws.add_node(BeliefNode(id="b1", claim="c"))
        result = ws.query(GraphQuery(node_type=HCIRNodeType.GOAL))
        assert result.total_matches == 2

    def test_query_empty(self):
        ws = HCIRWorkspaceState()
        result = ws.query(GraphQuery(node_type=HCIRNodeType.SKILL))
        assert result.total_matches == 0


class TestWorkspaceResources:
    """Test resource budget tracking."""

    def test_register_and_consume(self):
        ws = HCIRWorkspaceState()
        budget = ResourceBudget(name="tokens", limit=1000.0, is_hard=True)
        ws.register_resource(budget)
        assert ws.consume_resource("tokens", 500.0) is True
        assert ws.get_resource("tokens").remaining == 500.0

    def test_hard_budget_exceeds(self):
        ws = HCIRWorkspaceState()
        budget = ResourceBudget(name="tokens", limit=100.0, is_hard=True)
        ws.register_resource(budget)
        assert ws.consume_resource("tokens", 150.0) is False

    def test_unknown_resource_unconstrained(self):
        ws = HCIRWorkspaceState()
        assert ws.consume_resource("nonexistent", 99999.0) is True


class TestWorkspaceForking:
    """Test simulation branch forking."""

    def test_fork_creates_independent_copy(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="main goal"))
        forked = ws.fork("simulation_1")
        # Add node to fork, should not appear in main
        forked.add_node(GoalNode(id="g2", description="sim goal"))
        assert forked.get_node("g2") is not None
        assert ws.get_node("g2") is None

    def test_fork_preserves_original_nodes(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="main goal"))
        forked = ws.fork("sim")
        assert forked.get_node("g1") is not None

    def test_fork_duplicate_name_raises(self):
        ws = HCIRWorkspaceState()
        ws.fork("sim")
        with pytest.raises(ValueError, match="already exists"):
            ws.fork("sim")

    def test_drop_branch(self):
        ws = HCIRWorkspaceState()
        ws.fork("sim")
        assert ws.drop_branch("sim") is True
        assert ws.drop_branch("nonexistent") is False

    def test_branch_names(self):
        ws = HCIRWorkspaceState()
        ws.fork("a")
        ws.fork("b")
        assert set(ws.branch_names) == {"a", "b"}


class TestWorkspaceActiveGoals:
    """Test convenience view for active goals."""

    def test_active_goals(self):
        ws = HCIRWorkspaceState()
        ws.add_node(GoalNode(id="g1", description="active", lifecycle=NodeLifecycle.ACTIVE))
        ws.add_node(GoalNode(id="g2", description="archived", lifecycle=NodeLifecycle.ARCHIVED))
        ws.add_node(GoalNode(id="g3", description="created"))
        active = ws.active_goals()
        ids = [g.id for g in active]
        assert "g1" in ids
        assert "g3" in ids
        assert "g2" not in ids


class TestWorkspaceSnapshots:
    """Test snapshot creation and versioning."""

    def test_initial_version(self):
        ws = HCIRWorkspaceState()
        assert ws.current_version == 1  # Bootstrap snapshot

    def test_create_snapshot_increments_version(self):
        ws = HCIRWorkspaceState()
        v0 = ws.current_version
        ws.add_node(GoalNode(id="g1", description="a"))
        assert ws.current_version >= v0 + 1
        v1 = ws.current_version
        snap = ws.create_snapshot()
        assert snap.version == v1 + 1
        assert ws.current_version == v1 + 1


class TestQueryBoundaryAndDeterminismLA04:
    """LA-04 regression tests for nonpositive limits, exact capacity vs truncation, and seed determinism."""

    def test_la04_node_and_edge_limits_and_truncation(self) -> None:
        from hbllm.hcir.query import EdgeQuery

        ws = HCIRWorkspaceState()
        for idx in range(3):
            ws.add_node(GoalNode(id=f"g_{idx}", description=f"Goal {idx}"))
        ws.add_edge(
            HCIREdge(
                id="e_2",
                sources=["g_0"],
                targets=["g_2"],
                edge_type=HCIREdgeType.SUPPORTS,
            )
        )
        ws.add_edge(
            HCIREdge(
                id="e_1",
                sources=["g_0"],
                targets=["g_1"],
                edge_type=HCIREdgeType.SUPPORTS,
            )
        )

        # Negative limits rejected cleanly at construction and query time
        with pytest.raises(ValueError, match="non-negative"):
            GraphQuery(limit=-1)
        with pytest.raises(ValueError, match="non-negative"):
            EdgeQuery(limit=-2)
        q_mut = GraphQuery(limit=1)
        q_mut.limit = -1
        with pytest.raises(ValueError, match="non-negative"):
            ws.query(q_mut)

        # limit=0 returns 0 results, truncated iff matches exist
        n0_match = ws.query(GraphQuery(node_type=HCIRNodeType.GOAL, limit=0))
        assert n0_match.nodes == [] and n0_match.total_matches == 0 and n0_match.truncated is True
        n0_empty = ws.query(GraphQuery(node_type=HCIRNodeType.FACT, limit=0))
        assert n0_empty.nodes == [] and n0_empty.total_matches == 0 and n0_empty.truncated is False

        e0_match = ws._query_engine.query_edges(EdgeQuery(source_id="g_0", limit=0))
        assert e0_match.edges == [] and e0_match.total_matches == 0 and e0_match.truncated is True
        e0_empty = ws._query_engine.query_edges(EdgeQuery(source_id="missing", limit=0))
        assert e0_empty.edges == [] and e0_empty.total_matches == 0 and e0_empty.truncated is False

        # Exact capacity (N matches at limit=N) is NOT truncated
        n_exact = ws.query(GraphQuery(node_type=HCIRNodeType.GOAL, limit=3))
        assert [n.id for n in n_exact.nodes] == ["g_0", "g_1", "g_2"]
        assert n_exact.total_matches == 3
        assert n_exact.truncated is False

        e_exact = ws._query_engine.query_edges(EdgeQuery(source_id="g_0", limit=2))
        assert [e.id for e in e_exact.edges] == ["e_1", "e_2"]
        assert e_exact.total_matches == 2
        assert e_exact.truncated is False

        # limit + 1 (3 matches at limit=2; 2 edges at limit=1) sets truncated=True
        n_trunc = ws.query(GraphQuery(node_type=HCIRNodeType.GOAL, limit=2))
        assert [n.id for n in n_trunc.nodes] == ["g_0", "g_1"]
        assert n_trunc.total_matches == 2
        assert n_trunc.truncated is True

        e_trunc = ws._query_engine.query_edges(EdgeQuery(source_id="g_0", limit=1))
        assert [e.id for e in e_trunc.edges] == ["e_1"]
        assert e_trunc.total_matches == 1
        assert e_trunc.truncated is True

    def test_la04_hash_seed_determinism(self) -> None:
        import os
        import subprocess
        import sys

        script = (
            "import json; "
            "from hbllm.hcir.graph import GoalNode, HCIREdge, HCIREdgeType, HCIRNodeType; "
            "from hbllm.hcir.query import EdgeQuery, GraphQuery; "
            "from hbllm.hcir.workspace import HCIRWorkspaceState; "
            "ws = HCIRWorkspaceState(); "
            "[ws.add_node(GoalNode(id=f'z_{i}', description='d')) for i in range(8)]; "
            "[ws.add_edge(HCIREdge(id=f'ed_{i}', sources=['z_0'], targets=[f'z_{i}'], "
            "edge_type=HCIREdgeType.SUPPORTS)) for i in range(1, 6)]; "
            "nr = ws.query(GraphQuery(node_type=HCIRNodeType.GOAL, limit=4)); "
            "er = ws._query_engine.query_edges(EdgeQuery(source_id='z_0', limit=3)); "
            "print(json.dumps({'nodes': [n.id for n in nr.nodes], 'edges': [e.id for e in er.edges]}))"
        )
        outputs: list[str] = []
        for seed in ("1", "42", "99999"):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout.strip())
        assert len(set(outputs)) == 1

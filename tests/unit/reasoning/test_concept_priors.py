"""W3: ConceptPredictionBridge → PredictionOperator wiring tests."""

from __future__ import annotations

import pytest

from hbllm.hcir.graph import CognitiveGraph, HCIREdge, HCIREdgeType
from hbllm.hcir.nodes import FactNode, GroundedConceptNode
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningProblem,
    ResultStatus,
)
from hbllm.hcir.reasoning.operators.prediction import PredictionOperator
from hbllm.hcir.reasoning.operators.registry import (
    create_default_operator_registry,
)


def _concept_graph() -> CognitiveGraph:
    """One concept, two members, one behavioral regularity."""
    g = CognitiveGraph()
    e1 = FactNode(id="entity-a", claim="box a")
    e2 = FactNode(id="entity-b", claim="box b")
    concept = GroundedConceptNode(
        concept_name="C-supports",
        behavioral_regularities=["supports_objects"],
        confidence=0.8,
        domain="spatial",
    )
    for node in (e1, e2, concept):
        g.add_node(node)
    for member in (e1.id, e2.id):
        g.add_edge(
            HCIREdge(
                edge_type=HCIREdgeType.INSTANCE_OF,
                sources=[member],
                targets=[concept.id],
            )
        )
    return g


def _context(g: CognitiveGraph) -> CognitiveContext:
    view = FrozenGraphView.from_graph(g)
    return CognitiveContext(
        graph_view=view,
        problem=ReasoningProblem(problem_type=ProblemType.PREDICTION),
    )


def _concept_prior_nodes(result) -> list[dict]:
    return [
        op.node_data
        for op in result.proposed_transitions
        if op.node_data
        and op.node_data.get("node_type") == "prediction"
        and op.node_data.get("properties", {}).get("source") == "concept_prior"
    ]


class TestConceptPriors:
    def test_flag_on_yields_two_prediction_nodes(self) -> None:
        op = PredictionOperator(use_concept_priors=True)
        result = op.execute(_context(_concept_graph()).problem, _context(_concept_graph()))
        assert result.status == ResultStatus.SUCCESS
        nodes = _concept_prior_nodes(result)
        assert len(nodes) == 2
        entities = {n["properties"]["target_entity_id"] for n in nodes}
        assert entities == {"entity-a", "entity-b"}
        for n in nodes:
            assert n["predicted_outcome"] == "supports_objects"
            assert n["properties"]["predicted_behavior"] == "supports_objects"
            assert n["provenance"]["created_by"] == "concept_prior"
            assert n["uncertainty"]["confidence"] == pytest.approx(0.8)

    def test_flag_off_yields_no_concept_prior_nodes(self) -> None:
        g = _concept_graph()
        ctx = _context(g)
        op = PredictionOperator()  # default: disabled
        result = op.execute(ctx.problem, ctx)
        # <2 events, flag off → NO_RESULT, no concept-prior ops
        assert result.status == ResultStatus.NO_RESULT
        assert _concept_prior_nodes(result) == []

    def test_operator_does_not_mutate_view(self) -> None:
        g = _concept_graph()
        view = FrozenGraphView.from_graph(g)
        before = view.content_hash
        ctx = CognitiveContext(
            graph_view=view,
            problem=ReasoningProblem(problem_type=ProblemType.PREDICTION),
        )
        PredictionOperator(use_concept_priors=True).execute(ctx.problem, ctx)
        assert view.content_hash == before
        assert view.node_count == 3

    def test_registry_plumbs_flag(self) -> None:
        reg = create_default_operator_registry(enable_concept_predictions=True)
        assert reg.get("prediction")._use_concept_priors is True
        reg2 = create_default_operator_registry()
        assert reg2.get("prediction")._use_concept_priors is False

from __future__ import annotations

import pytest

from hbllm.hcir.graph import CognitiveGraph, ConceptNode, HCIREdge, HCIREdgeType
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    GroundedSemanticFrame,
    LanguageMetadata,
    SemanticFrame,
    ThematicRole,
)


@pytest.mark.parametrize("language", ["en", "si", "ta"])
def test_upstream_query_uses_language_neutral_frame(language: str) -> None:
    graph = CognitiveGraph()
    for label in ("heat", "melting"):
        graph.add_node(ConceptNode(id=label, label=label))
    graph.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["heat"], targets=["melting"]))
    frame = SemanticFrame(
        frame_type=FrameType.QUERY,
        query_target="cause",
        arguments={ThematicRole.PATIENT: EntityReference(concept_name="melting")},
        metadata=LanguageMetadata(language=language),
    )
    answer = HCIRGateway(graph).process_query(GroundedSemanticFrame(frame))
    assert answer.is_known
    assert answer.raw_belief_value == "heat"


def test_gateway_executes_graph_resident_query_parameters() -> None:
    from hbllm.hcir.graph import SkillNode
    from hbllm.hcir.workspace_tiers import TieredWorkspace

    tiers = TieredWorkspace()
    graph = tiers.working_state.graph
    for label in ("heat", "melting"):
        graph.add_node(ConceptNode(id=label, label=label))
    graph.add_edge(HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["heat"], targets=["melting"]))
    tiers.brain.graph.add_node(
        SkillNode(
            id="prior_query_cause",
            skill_name="query",
            bytecode_stream={
                "instructions": [
                    {
                        "opcode": "QUERY",
                        "params": {
                            "edge_projection": "outgoing",
                            "anchors": "$r0",
                            "match_relation": "causes",
                        },
                    }
                ]
            },
        )
    )
    frame = SemanticFrame(
        frame_type=FrameType.QUERY,
        query_target="cause",
        arguments={ThematicRole.PATIENT: EntityReference(concept_name="heat")},
    )
    gateway = HCIRGateway(graph, workspace=tiers.working_state, tiered_workspace=tiers)
    assert gateway.process_query(GroundedSemanticFrame(frame)).raw_belief_value == "melting"

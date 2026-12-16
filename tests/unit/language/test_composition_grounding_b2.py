"""Package B2 tests: Ranked coreference, fuzzy multi-type collision safety, and ambiguity gating."""

from __future__ import annotations

from hbllm.hcir.graph import CognitiveGraph, PhysicalEntityNode
from hbllm.hcir.language.core.grounding import GroundingResolver
from hbllm.hcir.language.core.reference import ReferenceResolver
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    LanguageErrorType,
    SemanticFrame,
    ThematicRole,
)


def test_b2_fuzzy_equal_distance_multi_type_raises_ambiguous() -> None:
    """Equidistant typo candidates across distinct entity types must fail closed as AMBIGUOUS_REFERENCE."""
    graph = CognitiveGraph()
    graph.add_node(PhysicalEntityNode(id="ent_lamp", entity_type="lamp"))
    graph.add_node(PhysicalEntityNode(id="ent_camp", entity_type="camp"))

    resolver = GroundingResolver(graph)
    frame = SemanticFrame(
        frame_type=FrameType.QUERY,
        predicate="located_on",
        query_target="location",
    )
    frame.set_role(
        ThematicRole.THEME,
        EntityReference(concept_name="xamp", specifier="definite", raw_text="the xamp"),
    )
    grounded = resolver.ground_frame(frame)
    assert not grounded.grounding_success
    assert grounded.grounding_error == LanguageErrorType.AMBIGUOUS_REFERENCE
    assert set(grounded.candidate_entities[ThematicRole.THEME]) == {"ent_lamp", "ent_camp"}
    assert len(grounded.grounding_candidates[ThematicRole.THEME]) == 2


def test_b2_ranked_coreference_traits_role_salience_and_ambiguity() -> None:
    """Ranked coreference checks animacy/gender, plurality, subject salience, and close ambiguity."""
    ref_res = ReferenceResolver()
    ref_res.next_turn()
    ref_res.register_mention("p_alice", "alice", grammatical_role="mention")
    ref_res.register_mention("p_bob", "bob", grammatical_role="mention")
    ref_res.register_mention("objs_blocks", "blocks", grammatical_role="mention")

    # Gender & animacy filter deterministically
    res_he = ref_res.resolve_anaphor_ranked(EntityReference(specifier="anaphoric", raw_text="he"))
    assert res_he.resolved is not None and res_he.resolved.entity_id == "p_bob"

    res_they = ref_res.resolve_anaphor_ranked(
        EntityReference(specifier="anaphoric", raw_text="they")
    )
    assert res_they.resolved is not None and res_they.resolved.entity_id == "objs_blocks"

    # Subject/theme prominence beats oblique location in same turn
    ref_res2 = ReferenceResolver()
    ref_res2.next_turn()
    ref_res2.register_mention("e_desk", "desk", grammatical_role="location")
    ref_res2.register_mention("e_compass", "compass", grammatical_role="theme")
    res_it = ref_res2.resolve_anaphor_ranked(EntityReference(specifier="anaphoric", raw_text="it"))
    assert not res_it.is_ambiguous
    assert res_it.resolved is not None and res_it.resolved.entity_id == "e_compass"

    # Equal-role same-turn inanimate mentions raise ambiguity cleanly instead of silent guess
    ref_res3 = ReferenceResolver()
    ref_res3.next_turn()
    ref_res3.register_mention("e_cup", "cup", grammatical_role="mention")
    ref_res3.register_mention("e_bowl", "bowl", grammatical_role="mention")
    res_amb = ref_res3.resolve_anaphor_ranked(EntityReference(specifier="anaphoric", raw_text="it"))
    assert res_amb.is_ambiguous
    assert res_amb.resolved is None
    assert len(res_amb.candidates) == 2


def test_b2_indefinite_command_refuses_multiple_matching_targets() -> None:
    """High-risk indefinite COMMAND target with multiple matches requires clarification."""
    graph = CognitiveGraph()
    graph.add_node(
        PhysicalEntityNode(id="b1", entity_type="ball", observed_properties={"color": "red"})
    )
    graph.add_node(
        PhysicalEntityNode(id="b2", entity_type="ball", observed_properties={"color": "red"})
    )

    resolver = GroundingResolver(graph)
    frame = SemanticFrame(frame_type=FrameType.COMMAND, predicate="move")
    frame.set_role(
        ThematicRole.PATIENT,
        EntityReference(
            concept_name="ball",
            properties={"color": "red"},
            specifier="indefinite",
            raw_text="a red ball",
        ),
    )
    grounded = resolver.ground_frame(frame)
    assert not grounded.grounding_success
    assert grounded.grounding_error == LanguageErrorType.AMBIGUOUS_REFERENCE
    assert len(grounded.grounding_candidates[ThematicRole.PATIENT]) == 2

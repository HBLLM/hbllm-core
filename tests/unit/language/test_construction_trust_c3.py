"""Work Package C3 tests for compositional constructions & trust/lifecycle gates (LICC-021..023)."""

from __future__ import annotations

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import (
    ConstructionNode,
    NodeLifecycle,
    PhysicalEntityNode,
    SkillNode,
)
from hbllm.hcir.language.acquisition import (
    GroundedLexicon,
    LexicalTargetType,
    LexiconAcquisitionLoop,
)
from hbllm.hcir.language.core.pragmatic_dialogue import PragmaticDialogueEngine
from hbllm.hcir.language.core.semantic_frame import FrameType
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.language.synthesis_evolution import LearnedDiscourseRealizer
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def test_c3_compositional_plan_and_quarantined_construction_gate() -> None:
    """LICC-021: compositional MeaningIR grounding + quarantine -> held-out split -> rollback."""
    tw = TieredWorkspace(tenant_id="t_c3")
    lex = GroundedLexicon(
        tw.working_state.graph,
        workspace=tw.working_state,
        tiered_workspace=tw,
        tenant_id="t_c3",
    )
    lex.commit_sense("red", LexicalTargetType.PROPERTY, "color:red")
    lex.commit_sense("blue", LexicalTargetType.PROPERTY, "color:blue")
    lex.commit_sense("ball", LexicalTargetType.CONCEPT, "ball")
    lex.commit_sense("tray", LexicalTargetType.CONCEPT, "tray")
    lex.commit_sense("push", LexicalTargetType.ACTION, "transition:push")
    lex.commit_sense("onto", LexicalTargetType.RELATION, "relation:on")

    plan = lex.ground_compositional_plan(
        ["push", "the", "red", "ball", "onto", "the", "blue", "tray"]
    )
    assert len(plan["np_phrases"]) == 2
    assert plan["np_phrases"][0]["head"] == "ball"
    assert plan["np_phrases"][0]["modifiers"] == ["color:red"]
    assert plan["np_phrases"][1]["head"] == "tray"
    assert plan["np_phrases"][1]["modifiers"] == ["color:blue"]
    assert plan["actions"] == ["transition:push"]
    assert plan["relations"] == ["relation:on"]

    loop = LexiconAcquisitionLoop(
        tw.working_state.graph,
        workspace=tw.working_state,
        tiered_workspace=tw,
        tenant_id="t_c3",
    )
    learner = loop.construction_learner
    slot_types = {
        "ball": LexicalTargetType.CONCEPT,
        "cup": LexicalTargetType.CONCEPT,
        "tray": LexicalTargetType.CONCEPT,
        "box": LexicalTargetType.CONCEPT,
        "push": LexicalTargetType.ACTION,
    }
    examples = [
        (
            ["ball", "inside", "tray"],
            {
                "predicate": "contained_in",
                "illocutionary_act": "declare",
                "theme": "ball",
                "location": "tray",
                "slot_types": {
                    "theme": {"target_type": "concept", "morph_pos": "noun"},
                    "location": {"target_type": "concept", "morph_pos": "noun"},
                },
            },
        ),
        (
            ["cup", "inside", "box"],
            {
                "predicate": "contained_in",
                "illocutionary_act": "declare",
                "theme": "cup",
                "location": "box",
                "slot_types": {
                    "theme": {"target_type": "concept", "morph_pos": "noun"},
                    "location": {"target_type": "concept", "morph_pos": "noun"},
                },
            },
        ),
    ]
    hyp = learner.induce_from_examples(
        examples,
        counterexamples=[(["push", "inside", "box"], {})],
        paraphrases=["{theme} is placed in {location}"],
        language="en",
        workspace=tw.working_state,
        grant=tw.system_grant,
    )
    assert hyp.status == "quarantined"
    q_node = tw.working_state.graph.get_node(hyp.id)
    assert isinstance(q_node, ConstructionNode)
    assert q_node.lifecycle == NodeLifecycle.CREATED

    # Interference failure on frozen overlap keeps/rejects without promoting
    res_interf = learner.evaluate_and_promote(
        hyp.id,
        heldout_positive=[(["ball", "inside", "box"], {"theme": "ball", "location": "box"})],
        heldout_negative=[["push", "inside", "tray"]],
        frozen_checks=[(["cup", "inside", "tray"], "frozen_1")],
        slot_lexicon_types=slot_types,
        workspace=tw.working_state,
        grant=tw.system_grant,
    )
    assert not res_interf.promoted
    assert res_interf.interference_detected

    # Fresh clean promotion passes held-out split & activates ConstructionNode + SkillNode
    hyp2 = learner.induce_from_examples(examples, language="en")
    res_ok = learner.evaluate_and_promote(
        hyp2.id,
        heldout_positive=[(["ball", "inside", "box"], {"theme": "ball", "location": "box"})],
        heldout_negative=[["push", "inside", "tray"]],
        slot_lexicon_types=slot_types,
        workspace=tw.working_state,
        grant=tw.system_grant,
    )
    assert res_ok.promoted is True
    assert res_ok.construction_id is not None and res_ok.skill_id is not None
    assert hyp2.comprehension_confidence == 1.0
    assert hyp2.generation_confidence == 1.0

    # Rollback archives active promoted nodes cleanly
    assert learner.rollback_hypothesis(hyp2.id, workspace=tw.working_state, grant=tw.system_grant)
    rolled = tw.working_state.graph.get_node(res_ok.construction_id)
    assert isinstance(rolled, ConstructionNode)
    assert rolled.lifecycle == NodeLifecycle.ARCHIVED

    # Unauthenticated hypothesis cannot be promoted
    hyp_bad = learner.induce_from_examples(examples, authenticated=False, source_trust=0.2)
    res_bad = learner.evaluate_and_promote(
        hyp_bad.id,
        heldout_positive=[(["ball", "inside", "box"], {"theme": "ball", "location": "box"})],
    )
    assert not res_bad.promoted


def test_c3_pragmatic_lifecycle_seed_spoof_broad_slot_and_feedback_guards() -> None:
    """LICC-022: blocks archived nodes, seed spoofs, broad command hijack, & capability escalation."""
    tw = TieredWorkspace(tenant_id="tenant_a")
    ball = PhysicalEntityNode(
        id="e_ball", entity_type="ball", properties={"color": "red", "location": "floor"}
    )
    tw.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=ball.id, node_data=ball.model_dump()
            )
        ],
        author="setup",
        tenant_id="tenant_a",
    )

    eng = PragmaticDialogueEngine(
        graph=tw.working_state.graph,
        workspace=tw.working_state,
        tiered_workspace=tw,
    )

    # 1. Archived construction must never match
    cxn_live, _ = eng.observe_turn_pair(
        "ping pong", "pong ping", language="en", tenant_id="tenant_a"
    )
    archived = cxn_live.model_copy(update={"lifecycle": NodeLifecycle.ARCHIVED})
    tw.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=archived.id, node_data=archived.model_dump()
            )
        ],
        author="test",
        grant=tw.system_grant,
        tenant_id="tenant_a",
    )
    assert eng.match_utterance("ping pong", language="en", tenant_id="tenant_a") is None
    assert eng.record_feedback(archived.id, positive=True, tenant_id="tenant_a") is False

    # 2. Spoofed "construction_seed" tag in tenant_a must NEVER expose across to tenant_b
    spoof = ConstructionNode(
        id="cxn_spoof_seed",
        construction_name="spoof_seed",
        language="en",
        intent_type="converse",
        syntactic_template="secret handshake",
        trigger_tokens=["secret handshake"],
        semantic_mapping={"response_templates": ["hijacked"], "pragmatic_act": "spoof"},
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by="evil_user"),
        scope=Scope(tenant_id="tenant_a", security_level=SecurityLevel.USER),
        tags=["construction_seed"],
    )
    tw.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=spoof.id, node_data=spoof.model_dump()
            )
        ],
        author="test",
        grant=tw.system_grant,
        tenant_id="tenant_a",
    )
    assert eng.match_utterance("secret handshake", language="en", tenant_id="tenant_b") is None

    # 3. Tool escalation templates are rejected; broad wildcard stays quarantined & never preempts COMMAND
    with pytest.raises(ValueError, match="Rejected unsafe template"):
        eng.observe_turn_pair(
            "run secret", "EXECUTE capability:motor.delete_all", language="en", tenant_id="tenant_a"
        )

    q_broad, _ = eng.observe_turn_pair(
        "move {slot_0}",
        "fake moved {slot_0}",
        language="en",
        syntactic_template="move {slot_0}",
        tenant_id="tenant_a",
        source_trust=0.4,
    )
    assert "quarantined_construction" in q_broad.tags

    # Even a validated broad slotted conversational pair cannot preempt semantic COMMAND parsing!
    eng.observe_turn_pair(
        "move {target} to {dest}",
        "fake moved",
        language="en",
        syntactic_template="move {target} to {dest}",
        tenant_id="tenant_a",
    )
    rt = MultilingualLanguageRuntime(tw.working_state.graph, workspace=tw.working_state)
    rt._sync_tiered_workspace(tw)
    cmd_res = rt.process_utterance("Move the red ball to the table.", speaker="u_t")
    assert cmd_res.semantic_frame.frame_type == FrameType.COMMAND

    # 4. Ambiguous non-exact matches across distinct pragmatic acts abstain cleanly
    eng.observe_turn_pair(
        "alpha beta gamma", "resp A", language="en", pragmatic_act="act_a", tenant_id="tenant_a"
    )
    eng.observe_turn_pair(
        "alpha beta delta", "resp B", language="en", pragmatic_act="act_b", tenant_id="tenant_a"
    )
    assert (
        eng.match_utterance("alpha beta", language="en", tenant_id="tenant_a", min_score=0.40)
        is None
    )

    # 5. Feedback with duplicate event_id is idempotent
    cxn_fb, _ = eng.observe_turn_pair(
        "hello feedback", "hi there", language="en", pragmatic_act="fb_act", tenant_id="tenant_a"
    )
    a0 = float(cxn_fb.alpha_success)
    assert eng.record_feedback(cxn_fb.id, positive=True, tenant_id="tenant_a", event_id="fb_ev_1")
    assert eng.record_feedback(cxn_fb.id, positive=True, tenant_id="tenant_a", event_id="fb_ev_1")
    updated_fb = tw.persistent.graph.get_node(cxn_fb.id)
    assert isinstance(updated_fb, ConstructionNode)
    assert updated_fb.alpha_success == pytest.approx(a0 + 1.0)


def test_c3_unsupported_question_not_faked_as_social_success() -> None:
    """LICC-022: unsupported natural questions fail cleanly instead of social curiosity success."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            memory_dir=None,
            enable_brain_llm=False,
            enable_grounding=False,
            enable_logging=False,
        )
    )
    try:
        res = sys_obj.process_dialogue(
            "What is the melting point of mithril?", speaker_id="q_user", language="en"
        )
        assert res.is_success is False
        assert res.semantic_frame.frame_type != FrameType.SOCIAL
    finally:
        sys_obj.close()


def test_c3_synthesis_lifecycle_language_negation_and_reversal_guards() -> None:
    """LICC-023: realizer filters scope/lifecycle/language, prevents reversal/negation drop, & verifies feedback."""
    tw = TieredWorkspace(tenant_id="tenant_s")
    stream = InstructionStream(
        author="test",
        instructions=[
            Instruction(opcode=Opcode.QUERY, params={"node_id": "x", "bind": "$r0"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    # Wrong language skill, archived skill, reversed template, good template
    bad_lang_skill = SkillNode(
        id="sk_si",
        skill_name="si_arc",
        description="si",
        bytecode_stream=stream.model_dump(),
        lifecycle=NodeLifecycle.ACTIVE,
        scope=Scope(tenant_id="tenant_s"),
        properties={"hierarchy_level": 2, "style": "expository", "language": "si"},
        tags=["lang:si"],
    )
    rev_cxn = ConstructionNode(
        id="cxn_rev",
        construction_name="reversed_causes",
        language="en",
        intent_type="realize",
        syntactic_template="{?obj} causes {?subj}.",
        trigger_tokens=["causes"],
        semantic_mapping={"relation": "causes"},
        alpha_success=50.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.ACTIVE,
        scope=Scope(tenant_id="tenant_s"),
    )
    arch_cxn = ConstructionNode(
        id="cxn_arch",
        construction_name="archived_causes",
        language="en",
        intent_type="realize",
        syntactic_template="{?subj} leads directly to {?obj}.",
        trigger_tokens=["causes"],
        semantic_mapping={"relation": "causes"},
        alpha_success=40.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.ARCHIVED,
        scope=Scope(tenant_id="tenant_s"),
    )
    good_cxn = ConstructionNode(
        id="cxn_good",
        construction_name="good_causes",
        language="en",
        intent_type="realize",
        syntactic_template="{?subj} produces {?obj}.",
        trigger_tokens=["causes"],
        semantic_mapping={"relation": "causes"},
        alpha_success=5.0,
        beta_failure=1.0,
        lifecycle=NodeLifecycle.ACTIVE,
        scope=Scope(tenant_id="tenant_s"),
    )
    tw.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=n.model_dump()
            )
            for n in (bad_lang_skill, rev_cxn, arch_cxn, good_cxn)
        ],
        author="test",
        grant=tw.system_grant,
        tenant_id="tenant_s",
    )

    realizer = LearnedDiscourseRealizer(tw)
    _, arc_id = realizer.select_discourse_arc("expository", tenant_id="tenant_s", language="en")
    assert arc_id != "sk_si"

    # Reversed & archived templates rejected -> selects active forward good_cxn
    sent, chosen_id = realizer.realize_relation(
        "causes", "heat", "expansion", tenant_id="tenant_s", language="en"
    )
    assert chosen_id == "cxn_good"
    assert sent.startswith("Heat produces expansion")

    # Wrong language falls back safely without using en template
    sent_si, id_si = realizer.realize_relation(
        "causes", "heat", "expansion", tenant_id="tenant_s", language="si"
    )
    assert id_si is None

    # Negated proposition never uses affirmative template
    neg_sent, neg_id = realizer.realize_relation(
        "causes", "ice", "boiling", tenant_id="tenant_s", language="en", polarity=False
    )
    assert neg_id is None
    assert "does not" in neg_sent.lower()

    # Placeholder injection rejected
    with pytest.raises(ValueError, match="Unsafe placeholder"):
        realizer.realize_relation("causes", "{?bad}", "expansion", tenant_id="tenant_s")

    # Archived node & unverified/cross-tenant feedback rejected; duplicate event_id idempotent
    assert not realizer.record_feedback(
        tw, "cxn_arch", positive=True, grant=tw.system_grant, tenant_id="tenant_s"
    )
    assert not realizer.record_feedback(
        tw, "cxn_good", positive=True, grant=tw.system_grant, tenant_id="other_tenant"
    )
    assert not realizer.record_feedback(
        tw,
        "cxn_good",
        positive=True,
        grant=tw.system_grant,
        tenant_id="tenant_s",
        verified_outcome=False,
    )
    assert realizer.record_feedback(
        tw, "cxn_good", positive=True, grant=tw.system_grant, tenant_id="tenant_s", event_id="ev_r1"
    )
    assert realizer.record_feedback(
        tw, "cxn_good", positive=True, grant=tw.system_grant, tenant_id="tenant_s", event_id="ev_r1"
    )
    saved = tw.persistent.graph.get_node("cxn_good")
    assert isinstance(saved, ConstructionNode)
    assert saved.alpha_success == pytest.approx(6.0)

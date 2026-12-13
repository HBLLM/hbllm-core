"""Comprehensive Pure-HCIR Casual Conversation Tests (Phases C0–C5).

Verifies:
1. Zero-seed invented nonsense language bottom-up learning (no pre-seeded words).
2. Multilingual (en / si / ta) starter seed conversations, speaker slots, anti-repetition.
3. Graceful curiosity fallback without regressing assertions, queries, or commands.
4. Multi-tenant isolation & ADR 009 epistemic taint isolation (never overwrites beliefs).
5. Beta-posterior feedback adaptation on ConstructionNodes.
6. Offline multi-turn DialogueConstructionInducer + HF conversation presets.
"""

from __future__ import annotations

from hbllm.hcir.graph import ConstructionNode, HCIRNodeType, SkillNode
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.language.core.dialogue_state import DialogueStateManager
from hbllm.hcir.language.core.pragmatic_dialogue import PragmaticDialogueEngine
from hbllm.hcir.language.core.semantic_frame import FrameType
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.nodes import BeliefNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_hf_trainer.dialogue_inducer import (
    DialogueConstructionInducer,
    extract_turn_pairs,
)
from plugins.hbllm_hf_trainer.presets import (
    CONVERSATIONAL_CURRICULUM_PRESETS,
    HF_DATASET_PRESETS,
    adapt_hf_row,
)


def test_zero_seed_invented_language_bottom_up_learning() -> None:
    """Zero hardcoded words & zero seeds: teach an invented language bottom-up."""
    tw = TieredWorkspace()
    KernelServices.create_default(tw.working_state, tiered_workspace=tw)

    rt = MultilingualLanguageRuntime(tw.working_state.graph, workspace=tw.working_state)
    rt._sync_tiered_workspace(tw)

    # Before teaching: invented utterance fails cleanly
    before = rt.process_utterance("zorp!", language="x-glorb", speaker="glorb_user")
    assert before.is_success is False

    # Teach 1 exact pair and 2 generalized surface examples (Anti-Unification -> "blim {slot_0}")
    cxn_exact, skill_exact = rt.observe_conversation_pair(
        "zorp!",
        "krax!",
        language="x-glorb",
        pragmatic_act="glorb_open",
    )
    assert cxn_exact.intent_type == "converse"
    assert skill_exact.bytecode_stream is not None
    assert len(skill_exact.bytecode_stream.get("instructions", [])) >= 2

    induced = rt.observe_conversation_examples(
        [
            ("blim koro?", "floo koro!"),
            ("blim tara?", "floo tara!"),
        ],
        language="x-glorb",
        pragmatic_act="glorb_inquiry",
        min_support=2,
    )
    assert any(c.syntactic_template == "blim {slot_0}" for c, _ in induced)

    # Now both the exact phrase and an UNSEEN novel slot filler generalize!
    t1 = rt.process_utterance("zorp!", language="x-glorb", speaker="glorb_user")
    assert t1.is_success is True
    assert t1.semantic_frame.frame_type == FrameType.SOCIAL
    assert t1.response_text == "krax!"

    t2 = rt.process_utterance("blim vexo?", language="x-glorb", speaker="glorb_user")
    assert t2.is_success is True
    assert t2.semantic_frame.frame_type == FrameType.SOCIAL
    assert t2.response_text == "floo vexo!"


def test_multilingual_seeded_casual_conversation_and_memory() -> None:
    """Seeded en/si/ta conversations preserve speaker slots & avoid verbatim repetition."""
    system = build_cognitive_system(
        CognitiveSystemConfig(memory_dir=None, enable_brain_llm=False, enable_logging=False)
    )
    try:
        # English multi-turn flow with speaker slot retention & anti-repetition
        r1 = system.process_dialogue("Hello!", speaker_id="alice_u", language="en")
        r2 = system.process_dialogue("Hello!", speaker_id="alice_u", language="en")
        assert r1.is_success and r1.semantic_frame.frame_type == FrameType.SOCIAL
        assert r2.is_success and r2.semantic_frame.frame_type == FrameType.SOCIAL
        assert r1.response_text and r2.response_text
        assert r1.response_text != r2.response_text

        r_intro = system.process_dialogue("My name is Alice.", speaker_id="alice_u", language="en")
        assert r_intro.is_success and "Alice" in r_intro.response_text

        r_mood = system.process_dialogue(
            "I am feeling curious!", speaker_id="alice_u", language="en"
        )
        assert r_mood.is_success and "curious" in r_mood.response_text.lower()

        r_thanks = system.process_dialogue("Thank you!", speaker_id="alice_u", language="en")
        assert r_thanks.is_success and r_thanks.semantic_frame.frame_type == FrameType.SOCIAL

        r_bye = system.process_dialogue("Goodbye!", speaker_id="alice_u", language="en")
        assert r_bye.is_success and r_bye.semantic_frame.frame_type == FrameType.SOCIAL

        # Verify episodic memory recorded all conversational turns with speaker slot
        lang_rt = system.services.language_runtime
        assert lang_rt is not None
        snap = lang_rt._dialogue_state.get_context(tenant_id="default", speaker_id="alice_u")
        assert snap.speaker_slots.get("speaker_name") == "Alice"
        assert snap.speaker_slots.get("speaker_mood") == "curious"
        assert snap.turn_index >= 6
        eps = lang_rt._dialogue_state.recall_speaker_episodes(
            tenant_id="default", speaker_id="alice_u", limit=10
        )
        assert len(eps) >= 6
        assert all(ep.properties.get("modality") == "conversational_context" for ep in eps)

        # Sinhala seeded casual turns (tests Unicode combining marks)
        si1 = system.process_dialogue("ආයුබෝවන්!", speaker_id="si_user", language="si")
        si2 = system.process_dialogue("කොහොමද?", speaker_id="si_user", language="si")
        si3 = system.process_dialogue("ස්තූතියි", speaker_id="si_user", language="si")
        assert (
            si1.is_success
            and si1.semantic_frame.frame_type == FrameType.SOCIAL
            and si1.response_text
        )
        assert (
            si2.is_success
            and si2.semantic_frame.frame_type == FrameType.SOCIAL
            and si2.response_text
        )
        assert (
            si3.is_success
            and si3.semantic_frame.frame_type == FrameType.SOCIAL
            and si3.response_text
        )

        # Tamil seeded casual turns
        ta1 = system.process_dialogue("வணக்கம்!", speaker_id="ta_user", language="ta")
        ta2 = system.process_dialogue("நன்றி", speaker_id="ta_user", language="ta")
        assert (
            ta1.is_success
            and ta1.semantic_frame.frame_type == FrameType.SOCIAL
            and ta1.response_text
        )
        assert (
            ta2.is_success
            and ta2.semantic_frame.frame_type == FrameType.SOCIAL
            and ta2.response_text
        )
    finally:
        system.close()


def test_curiosity_fallback_and_core_paths_unharmed() -> None:
    """Graceful curiosity probe handles unknown smalltalk while assertions/queries/math stay intact."""
    system = build_cognitive_system(
        CognitiveSystemConfig(memory_dir=None, enable_brain_llm=False, enable_logging=False)
    )
    try:
        # Unknown short casual phrase uses seeded curiosity_probe ConstructionNode
        unknown_turn = system.process_dialogue("qwerty blorp", speaker_id="u1", language="en")
        assert unknown_turn.is_success is True
        assert unknown_turn.semantic_frame.frame_type == FrameType.SOCIAL
        assert "qwerty blorp" in unknown_turn.response_text

        # Missing entity in factual query still preserves GROUNDING_FAILED error contract!
        missing_q = system.process_dialogue(
            "Where is the red ball?", speaker_id="u1", language="en"
        )
        assert not getattr(missing_q, "is_success", False)

        # Core assertion -> query -> math paths remain untouched
        a = system.process_dialogue("The red ball is on the table.", speaker_id="u1", language="en")
        assert a.is_success and a.semantic_frame.frame_type == FrameType.ASSERTION

        q = system.process_dialogue("Where is the red ball?", speaker_id="u1", language="en")
        assert q.is_success and "table" in q.response_text.lower()

        m = system.process_dialogue("calculate 2 + 3 * 4", speaker_id="u1", language="en")
        assert m.is_success and "14" in m.response_text
    finally:
        system.close()


def test_multi_tenant_isolation_and_adr009_belief_protection() -> None:
    """Tenant A's casual constructions & speaker episodes never leak or overwrite verified beliefs."""
    tw = TieredWorkspace()
    KernelServices.create_default(tw.working_state, tiered_workspace=tw)

    # Seed a verified factual belief
    belief = BeliefNode(
        id="belief_water_boil",
        claim="Water boils at 100C",
        belief_type="factual",
        confidence=0.99,
        provenance=Provenance(created_by="verified_sensor"),
        scope=Scope(tenant_id="tenant_a", security_level=SecurityLevel.USER),
    )
    tw.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=belief.id, node_data=belief.model_dump()
            )
        ],
        author="test_setup",
        grant=tw.system_grant,
        tenant_id="tenant_a",
    )

    state_mgr = DialogueStateManager(graph=tw.working_state.graph, tiered_workspace=tw)
    eng = PragmaticDialogueEngine(
        graph=tw.working_state.graph,
        workspace=tw.working_state,
        tiered_workspace=tw,
        dialogue_state=state_mgr,
    )

    eng.observe_turn_pair(
        "secret knock",
        "welcome agent alpha",
        language="en",
        pragmatic_act="tenant_greeting",
        tenant_id="tenant_a",
    )

    # Tenant A sees the construction & creates an episode
    res_a = eng.handle_turn("secret knock", language="en", speaker_id="alice", tenant_id="tenant_a")
    assert res_a is not None and res_a.response_text == "welcome agent alpha"

    # Tenant B must NOT see Tenant A's construction or Tenant A's episode history
    res_b = eng.handle_turn("secret knock", language="en", speaker_id="alice", tenant_id="tenant_b")
    assert res_b is None
    assert state_mgr.recall_speaker_episodes(tenant_id="tenant_b", speaker_id="alice") == []
    assert len(state_mgr.recall_speaker_episodes(tenant_id="tenant_a", speaker_id="alice")) == 1

    # Verified factual belief remains completely untouched
    stored_belief = tw.persistent.graph.get_node("belief_water_boil")
    assert isinstance(stored_belief, BeliefNode)
    assert stored_belief.claim == "Water boils at 100C"
    assert stored_belief.confidence == 0.99


def test_beta_posterior_feedback_adaptation() -> None:
    """Positive/negative feedback transactionally updates ConstructionNode Beta posteriors."""
    system = build_cognitive_system(
        CognitiveSystemConfig(memory_dir=None, enable_brain_llm=False, enable_logging=False)
    )
    try:
        cxn, _ = system.dialogue_service.observe_conversation_pair(
            "mornin friend",
            "Top of the morning!",
            language="en",
            pragmatic_act="warm_greeting",
        )
        alpha0 = float(cxn.alpha_success)
        assert system.dialogue_service.record_conversation_feedback(cxn.id, positive=True) is True
        lang_rt = system.services.language_runtime
        assert lang_rt is not None
        updated = lang_rt._pragmatic_dialogue.match_utterance("mornin friend", language="en")
        assert updated is not None
        assert updated.construction.alpha_success == alpha0 + 1.0
    finally:
        system.close()


def test_offline_dialogue_inducer_and_hf_conversation_presets() -> None:
    """DialogueConstructionInducer induces ConstructionNodes + Skills from HF-shaped rows."""
    assert set(CONVERSATIONAL_CURRICULUM_PRESETS) <= set(HF_DATASET_PRESETS)

    dd_row = {"dialog": ["How is your weekend going?", "Pretty relaxing, just reading a book."]}
    assert extract_turn_pairs(dd_row, "daily_dialog") == [
        ("How is your weekend going?", "Pretty relaxing, just reading a book.")
    ]
    assert list(adapt_hf_row(dd_row, doc_prefix="dd", row_index=0, record_adapter="daily_dialog"))

    bst_row = {
        "previous_utterance": ["Hi there!"],
        "free_messages": ["Do you enjoy music?"],
        "guided_messages": ["Yes, especially acoustic guitar!"],
    }
    assert len(extract_turn_pairs(bst_row, "blended_skill_talk")) == 2

    system = build_cognitive_system(
        CognitiveSystemConfig(memory_dir=None, enable_brain_llm=False, enable_logging=False)
    )
    try:
        inducer = DialogueConstructionInducer(
            graph=system.workspace.graph,
            workspace=system.workspace,
            tiered_workspace=system.tiered_workspace,
        )
        rows = [
            {"dialog": ["glimmer morning coffee?", "Fresh brew coming right up!"]},
            {"dialog": ["glimmer morning tea?", "Fresh brew coming right up!"]},
            {"dialog": ["glimmer morning matcha?", "Fresh brew coming right up!"]},
        ]
        stats = inducer.induce_from_rows(rows, adapter="daily_dialog", language="en", min_support=2)
        assert stats.dialogues_scanned == 3
        assert stats.turn_pairs_extracted == 3
        assert stats.constructions_induced >= 1

        # Induced generalized construction answers an unseen 4th variant live!
        live = system.process_dialogue("glimmer morning espresso?", speaker_id="bob", language="en")
        assert live.is_success is True
        assert live.semantic_frame.frame_type == FrameType.SOCIAL
        assert "Fresh brew" in live.response_text

        # Confirm induced persistent ConstructionNode and SkillNode both carry executable streams
        p_graph = system.tiered_workspace.persistent.graph
        conv_skills = [
            n
            for n in p_graph.nodes_by_type(HCIRNodeType.SKILL)
            if isinstance(n, SkillNode) and "conversational_skill" in n.tags
        ]
        assert conv_skills and all(
            bool((s.bytecode_stream or {}).get("instructions")) for s in conv_skills
        )
        conv_cxns = [
            n
            for n in p_graph.nodes_by_type(HCIRNodeType.CONSTRUCTION)
            if isinstance(n, ConstructionNode) and n.intent_type == "converse"
        ]
        assert conv_cxns
    finally:
        system.close()

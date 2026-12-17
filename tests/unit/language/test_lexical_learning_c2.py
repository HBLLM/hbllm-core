"""Work Package C2 tests for durable lexical revision & evidence calibration (LICC-019, LICC-020)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from hbllm.hcir.graph import CognitiveGraph, PhysicalEntityNode
from hbllm.hcir.language.acquisition import (
    ContrastiveLearner,
    GroundedLexicon,
    LexicalCandidateStatus,
    LexicalEvidence,
    LexicalHypothesisSet,
    LexicalTargetType,
    LexiconAcquisitionLoop,
    apply_evidence_to_candidate,
)
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def test_c2_correct_mistake_revises_committed_sense_and_blocks_realization() -> None:
    """LICC-019: correcting a committed sense disables both ground_token and realize_target."""
    tw = TieredWorkspace(tenant_id="t_lex")
    box1 = PhysicalEntityNode(id="b1", entity_type="box", properties={"color": "brown"})
    box2 = PhysicalEntityNode(id="b2", entity_type="box", properties={"color": "tan"})
    box3 = PhysicalEntityNode(id="b3", entity_type="box", properties={"color": "black"})
    cyl1 = PhysicalEntityNode(id="c1", entity_type="cylinder", properties={"color": "blue"})
    for node in (box1, box2, box3, cyl1):
        tw.working_state.graph.add_node(node)

    loop = LexiconAcquisitionLoop(
        tw.working_state.graph,
        workspace=tw.working_state,
        tiered_workspace=tw,
        tenant_id="t_lex",
    )
    loop.observe_scene(["dax"], visible_entity_ids=[box1.id], timestamp=1.0)
    loop.observe_scene(["dax"], visible_entity_ids=[box2.id], timestamp=2.0)
    loop.observe_scene(["dax"], visible_entity_ids=[box3.id], timestamp=3.0)

    assert loop.understand("dax").is_grounded
    assert loop.understand("dax").target_id == "box"
    assert loop.produce("box").is_produced
    assert loop.produce("box").token == "dax"

    # Deprecate wrong committed sense without supplying replacement yet
    loop.correct_mistake("dax", incorrect_target="box", timestamp=4.0)
    after_corr = loop.understand("dax")
    assert after_corr.target_id != "box"
    assert not after_corr.is_grounded
    assert not loop.produce("box").is_produced

    # Supplying alternative replacement activates new grounding & keeps revision audit
    loop.correct_mistake("dax", incorrect_target="box", correct_target="cylinder", timestamp=5.0)
    loop.teach_ostensive("dax", entity_id=cyl1.id, timestamp=6.0)
    res_new = loop.understand("dax")
    assert res_new.is_grounded
    assert res_new.target_id == "cylinder"
    assert loop.produce("cylinder").token == "dax"
    assert not loop.produce("box").is_produced

    old_sense = loop.lexicon.get_committed_sense("dax", LexicalTargetType.CONCEPT, "box")
    assert old_sense is not None
    assert old_sense.status == LexicalCandidateStatus.DEPRECATED
    assert old_sense.revision >= 2
    assert len(old_sense.version_history) >= 1


def test_c2_polysemy_preserved_and_idempotent_commit_dedup() -> None:
    """LICC-019: revising one sense of a polysemous word preserves unrelated senses."""
    graph = CognitiveGraph()
    lex = GroundedLexicon(graph, tenant_id="t_poly")

    s1 = lex.commit_sense(
        "bat", LexicalTargetType.CONCEPT, "mammal", generation_confidence=0.85, timestamp=1.0
    )
    # Identical commit must not duplicate active senses or bump revision needlessly
    s1_dup = lex.commit_sense(
        "bat", LexicalTargetType.CONCEPT, "mammal", generation_confidence=0.85, timestamp=1.0
    )
    assert s1_dup.id == s1.id
    assert s1_dup.revision == 1
    assert len(lex.all_committed_senses()) == 1

    lex.commit_sense(
        "bat",
        LexicalTargetType.CONCEPT,
        "sports_equipment",
        generation_confidence=0.90,
        timestamp=2.0,
    )
    assert len(lex.all_committed_senses()) == 2

    # Deprecate mammal sense -> sports_equipment stays authoritative!
    lex.revise_sense(token="bat", target_id="mammal", timestamp=3.0)
    g = lex.ground_token("bat", context_sense="sports_equipment")
    assert g.is_grounded
    assert g.target_id == "sports_equipment"
    assert not lex.realize_target("mammal").is_produced
    assert lex.realize_target("sports_equipment").is_produced


def test_c2_lexicon_revision_persists_across_restart(tmp_path: Path) -> None:
    """LICC-019: grounded & corrected senses survive full reboot cleanly."""
    mem_dir = tmp_path / "c2_restart"
    sys1 = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="c2_lex",
            tenant_id="tenant_c2",
            memory_dir=mem_dir,
            enable_brain_llm=False,
            enable_logging=False,
        )
    )
    try:
        loop1 = sys1.services.lexicon_acquisition
        assert loop1 is not None
        loop1.lexicon.commit_sense(
            "zog", LexicalTargetType.CONCEPT, "wrong_box", generation_confidence=0.9, timestamp=1.0
        )
        loop1.lexicon.commit_sense(
            "zog", LexicalTargetType.CONCEPT, "lever", generation_confidence=0.92, timestamp=2.0
        )
        loop1.correct_mistake("zog", incorrect_target="wrong_box", timestamp=3.0)
    finally:
        sys1.close()

    sys2 = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="c2_lex",
            tenant_id="tenant_c2",
            memory_dir=mem_dir,
            enable_brain_llm=False,
            enable_logging=False,
        )
    )
    try:
        loop2 = sys2.services.lexicon_acquisition
        assert loop2 is not None
        assert not loop2.produce("wrong_box").is_produced
        assert loop2.produce("lever").is_produced
        assert loop2.produce("lever").token == "zog"
        res = loop2.understand("zog")
        assert res.is_grounded
        assert res.target_id == "lever"
        rev_old = loop2.lexicon.get_committed_sense("zog", LexicalTargetType.CONCEPT, "wrong_box")
        assert rev_old is not None
        assert rev_old.status == LexicalCandidateStatus.DEPRECATED
    finally:
        sys2.close()


def test_c2_evidence_replay_dedup_same_scene_and_ess_vs_independent_sources() -> None:
    """LICC-020: replays & correlated copies saturate via ESS; independent sources ground."""
    graph = CognitiveGraph()
    c1 = PhysicalEntityNode(id="cyl_1", entity_type="cylinder", properties={"color": "red"})
    c2 = PhysicalEntityNode(id="cyl_2", entity_type="cylinder", properties={"color": "red"})
    graph.add_node(c1)
    graph.add_node(c2)

    # 1. Replaying identical explicit scene_id OR identical entities in same scene gives 0 inflation
    loop = LexiconAcquisitionLoop(graph)
    loop.observe_scene(
        ["glim"], visible_entity_ids=[c1.id, c1.id, c2.id], scene_id="s_fixed", timestamp=1.0
    )
    cand = loop.lexicon.get_or_create_hypothesis_set("glim").get_candidate(
        LexicalTargetType.CONCEPT, "cylinder"
    )
    assert cand is not None
    w_once = cand.support_weight
    assert w_once == pytest.approx(0.4, abs=1e-6)  # 2 cylinders in 1 scene = 1 credit, not 2!

    # Replay same explicit scene_id -> idempotent 0 weight gain
    loop.observe_scene(["glim"], visible_entity_ids=[c1.id], scene_id="s_fixed", timestamp=2.0)
    assert cand.support_weight == pytest.approx(w_once, abs=1e-6)

    # 2. Correlated repeat spam from single observer on same scene fails to reach GROUNDED
    loop_spam = LexiconAcquisitionLoop(graph)
    for t in range(1, 12):
        loop_spam.observe_scene(
            ["spamword"],
            visible_entity_ids=[c1.id],
            speaker="bot_1",
            correlation_group="mirror_feed",
            scene_id=f"rep_{t}",
            timestamp=float(t),
        )
    spam_cand = loop_spam.lexicon.get_or_create_hypothesis_set("spamword").get_candidate(
        LexicalTargetType.CONCEPT, "cylinder"
    )
    assert spam_cand is not None
    assert spam_cand.status != LexicalCandidateStatus.GROUNDED
    assert spam_cand.effective_sample_size < 2.0

    # 3. 3 Independent sources observing even a shared physical object legitimately ground!
    loop_ind = LexiconAcquisitionLoop(graph)
    for idx, spk in enumerate(["teacher_a", "teacher_b", "teacher_c"], start=1):
        loop_ind.observe_scene(
            ["trueword"],
            visible_entity_ids=[c1.id],
            speaker=spk,
            scene_id=f"ind_scene_{idx}",
            timestamp=float(idx),
        )
    ind_res = loop_ind.understand("trueword")
    assert ind_res.is_grounded
    assert ind_res.target_id == "cylinder"

    # 4. Low-trust poisoning source capped below GROUNDED even across many scenes
    loop_poison = LexiconAcquisitionLoop(graph)
    for idx in range(1, 10):
        ent = PhysicalEntityNode(entity_type="poison_rock")
        graph.add_node(ent)
        loop_poison.observe_scene(
            ["glorp"],
            visible_entity_ids=[ent.id],
            speaker="untrusted_bot",
            source_trust=0.3,
            timestamp=float(idx),
        )
    assert not loop_poison.understand("glorp").is_grounded


def test_c2_target_validation_weights_and_cross_language_contrast() -> None:
    """LICC-020 + HB-073: validates targets/weights/windows and scopes contrasts by language."""
    cand = LexicalHypothesisSet(token="cup", language="en").add_or_get_candidate(
        LexicalTargetType.CONCEPT, "cup"
    )

    with pytest.raises(ValueError, match="target_id"):
        apply_evidence_to_candidate(
            cand,
            LexicalEvidence(
                token="cup",
                target_type=LexicalTargetType.CONCEPT,
                target_id="bowl",
                target_value="bowl",
            ),
        )

    for bad_w in (math.nan, math.inf, -0.5, True):
        with pytest.raises(ValueError):
            apply_evidence_to_candidate(
                cand,
                LexicalEvidence(
                    token="cup",
                    target_type=LexicalTargetType.CONCEPT,
                    target_id="cup",
                    custom_weight=bad_w,  # type: ignore[arg-type]
                ),
            )

    with pytest.raises(ValueError, match="expired"):
        apply_evidence_to_candidate(
            cand,
            LexicalEvidence(
                token="cup",
                target_type=LexicalTargetType.CONCEPT,
                target_id="cup",
                valid_from=1.0,
                valid_until=5.0,
                timestamp=9.0,
            ),
        )

    learner = ContrastiveLearner()
    hyp_en = LexicalHypothesisSet(token="cup", language="en")
    hyp_si = LexicalHypothesisSet(token="කෝප්පය", language="si")
    with pytest.raises(ValueError, match="Cross-language"):
        learner.learn_contrast(
            "cup",
            "කෝප්පය",
            {"has_handle": True},
            {"has_handle": False},
            hyp_set_a=hyp_en,
            hyp_set_b=hyp_si,
        )

    learner.learn_contrast(
        "cup", "bowl", {"has_handle": True}, {"has_handle": False}, language="en"
    )
    assert len(learner.get_contrasts_for_token("cup", language="en")) == 1
    assert learner.get_contrasts_for_token("cup", language="si") == []

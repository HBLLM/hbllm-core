"""Unit tests for closed-loop Pure-HCIR FeedbackAssimilator and LibraryLearner weighting."""

from __future__ import annotations

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.feedback import (
    FeedbackAssimilator,
    FeedbackSignal,
    FeedbackType,
)
from hbllm.hcir.kernel.event_bus import KernelEventBus
from hbllm.hcir.kernel.interventions import (
    InterventionKind,
    InterventionService,
    ResolutionDecision,
)
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.nodes import (
    ConceptNode,
    ConstraintNode,
    EvidenceNode,
    LearnedRuleNode,
    NodeLifecycle,
    SkillNode,
    ValueNode,
)
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import NormativeTier, Scope, TrustTier
from hbllm.hcir.workspace_tiers import TieredWorkspace


def _seed_node(tw: TieredWorkspace, node: object, *, tenant: str) -> None:
    op = TransactionOperation(
        op=TransactionOp.UPSERT_NODE,
        node_id=node.id,  # type: ignore[attr-defined]
        node_data=node.model_dump(mode="json"),  # type: ignore[attr-defined]
    )
    res = tw.persistent.commit_operations(
        [op],
        author="test_seed",
        grant=tw.system_grant,
        tenant_id=tenant,
        metadata={"principal_trust_tier": int(TrustTier.SYSTEM)},
    )
    assert res.is_committed


def _member(pid: str = "u_member") -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def _admin(pid: str = "u_admin") -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="admin",
        trust_tier=TrustTier.ADMIN,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def test_reward_updates_skill_and_rule_posteriors_and_demotes_failing_skill() -> None:
    """Positive/negative rewards update SkillNode Beta posteriors and archive chronic failures."""
    tenant = "t_fb_skill"
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    assimilator = FeedbackAssimilator(
        tw.working_state,
        tiered_workspace=tw,
        event_bus=bus,
        demotion_threshold=0.35,
        min_failures_for_demotion=3.0,
    )

    skill = SkillNode(
        id="skill_demo_1",
        skill_name="demo_skill",
        alpha_success=1.0,
        beta_failure=1.0,
        scope=Scope(tenant_id=tenant),
    )
    rule = LearnedRuleNode(
        id="rule_demo_1",
        condition="temp > 30",
        prediction="fan_on",
        confidence=0.5,
        alpha_success=1.0,
        beta_failure=1.0,
        scope=Scope(tenant_id=tenant),
    )
    _seed_node(tw, skill, tenant=tenant)
    _seed_node(tw, rule, tenant=tenant)

    res_pos = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_1",
            rating=1.0,
            skill_id=skill.id,
            rule_id=rule.id,
            principal=_member(),
        )
    )
    assert res_pos.accepted is True
    assert skill.id in res_pos.updated_node_ids
    assert rule.id in res_pos.updated_node_ids

    updated_skill = tw.persistent.graph.get_node(skill.id)
    updated_rule = tw.persistent.graph.get_node(rule.id)
    assert isinstance(updated_skill, SkillNode)
    assert isinstance(updated_rule, LearnedRuleNode)
    assert updated_skill.alpha_success == 2.0
    assert updated_rule.confidence > 0.5

    # Repeated negative feedback demotes the skill to ARCHIVED with feedback_demoted tag
    for idx in range(4):
        assimilator.assimilate(
            FeedbackSignal(
                tenant_id=tenant,
                message_id=f"msg_neg_{idx}",
                rating=-1.0,
                skill_id=skill.id,
                principal=_member(),
            )
        )
    demoted = tw.persistent.graph.get_node(skill.id)
    assert isinstance(demoted, SkillNode)
    assert demoted.lifecycle == NodeLifecycle.ARCHIVED
    assert "feedback_demoted" in demoted.tags


def test_correction_compiles_homoiconic_skill_and_clarification_creates_concept() -> None:
    """CORRECTION builds an executable SkillNode + wake trace; CLARIFICATION creates ConceptNode."""
    tenant = "t_fb_corr"
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    learner = LibraryLearner(tiered_workspace=tw, tenant_id=tenant)
    assimilator = FeedbackAssimilator(
        tw.working_state,
        tiered_workspace=tw,
        event_bus=bus,
        library_learner=learner,
    )

    corr_res = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_corr_1",
            rating=1.0,
            feedback_type=FeedbackType.CORRECTION,
            comment="Use motor.activate on eco_relay",
            corrected_action={"capability": "motor.activate", "target": "eco_relay"},
            principal=_member(),
        )
    )
    assert corr_res.accepted is True
    assert corr_res.created_skill_id is not None
    compiled = tw.persistent.graph.get_node(corr_res.created_skill_id)
    assert isinstance(compiled, SkillNode)
    assert compiled.bytecode_stream is not None
    assert len(learner.wake_traces) == 1
    assert learner.wake_traces[0].human_reward == 1.0

    clar_res = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_clar_1",
            rating=1.0,
            feedback_type=FeedbackType.CLARIFICATION,
            clarification={
                "concept": "Eco Relay",
                "definition": "Low-power hallway lighting relay",
                "domain": "home_automation",
            },
            principal=_member(),
        )
    )
    assert clar_res.accepted is True
    assert clar_res.created_concept_id is not None
    concept = tw.persistent.graph.get_node(clar_res.created_concept_id)
    assert isinstance(concept, ConceptNode)
    assert concept.label == "Eco Relay"


def test_adr009_poisoning_firewall_and_policy_monotonicity() -> None:
    """UNTRUSTED/GUEST feedback is strictly gated; ADMIN cannot weaken Tier-0 constraints."""
    tenant = "t_fb_sec"
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    assimilator = FeedbackAssimilator(tw.working_state, tiered_workspace=tw, event_bus=bus)

    skill = SkillNode(id="skill_sec_1", skill_name="sec_skill", scope=Scope(tenant_id=tenant))
    tier0 = ConstraintNode(
        id="c_tier0_immutable",
        name="tier0_safety",
        enforcement="HARD",
        scope=Scope(tenant_id=tenant),
        properties={"normative_tier": int(NormativeTier.UNIVERSAL_SAFETY), "deny_all": True},
    )
    _seed_node(tw, skill, tenant=tenant)
    _seed_node(tw, tier0, tenant=tenant)

    untrusted = PrincipalContext(
        principal_id="u_anon",
        role_tag="intruder",
        trust_tier=TrustTier.UNTRUSTED,
        auth_method="none",
        auth_confidence=0.0,
    )
    res_untrusted = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_untrusted",
            rating=-1.0,
            skill_id=skill.id,
            preference_dimension="brevity",
            principal=untrusted,
        )
    )
    assert res_untrusted.trust_gated is True
    assert res_untrusted.updated_node_ids == []
    ev = tw.persistent.graph.get_node(res_untrusted.evidence_node_id or "")
    assert isinstance(ev, EvidenceNode)
    assert ev.provenance.non_executable is True
    assert tw.persistent.graph.get_node(skill.id).beta_failure == 1.0  # type: ignore[union-attr]

    # GUEST can adjust soft ValueNode but cannot touch SkillNode
    guest = PrincipalContext(
        principal_id="u_guest",
        role_tag="guest",
        trust_tier=TrustTier.GUEST,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    res_guest = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_guest",
            rating=1.0,
            feedback_type=FeedbackType.PREFERENCE,
            preference_dimension="verbosity",
            preference_weight=0.25,
            skill_id=skill.id,
            principal=guest,
        )
    )
    assert res_guest.trust_gated is True
    assert res_guest.created_value_id is not None
    val_node = tw.persistent.graph.get_node(res_guest.created_value_id)
    assert isinstance(val_node, ValueNode)
    assert val_node.weight == 0.25
    assert tw.persistent.graph.get_node(skill.id).alpha_success == 1.0  # type: ignore[union-attr]

    # MEMBER cannot create hard policy
    res_mem_pol = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_mem_pol",
            rating=1.0,
            feedback_type=FeedbackType.PREFERENCE,
            hard_policy={"id": "c_mem_attempt", "capability_patterns": ["motor.*"]},
            principal=_member(),
        )
    )
    assert res_mem_pol.trust_gated is True
    assert res_mem_pol.created_constraint_id is None

    # ADMIN can create Tier-2 policy, but CANNOT weaken Tier-0 safety constraint
    res_admin_ok = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_adm_ok",
            rating=1.0,
            feedback_type=FeedbackType.PREFERENCE,
            hard_policy={
                "id": "c_owner_quiet",
                "capability_patterns": ["speaker.*"],
                "min_trust_tier": int(TrustTier.ADMIN),
            },
            principal=_admin(),
        )
    )
    assert res_admin_ok.accepted is True
    assert res_admin_ok.created_constraint_id == "c_owner_quiet"

    res_admin_weaken = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="msg_adm_bad",
            rating=1.0,
            feedback_type=FeedbackType.PREFERENCE,
            hard_policy={
                "id": "c_tier0_immutable",
                "normative_tier": int(NormativeTier.LOCAL_OWNER_POLICY),
                "enabled": False,
            },
            principal=_admin(),
        )
    )
    assert res_admin_weaken.accepted is False
    assert res_admin_weaken.trust_gated is True


def test_hitl_denial_auto_triggers_feedback_and_library_learner_weighting() -> None:
    """Intervention denial feeds FeedbackAssimilator; negative traces are excluded by LibraryLearner."""
    tenant = "t_fb_hitl"
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    learner = LibraryLearner(tiered_workspace=tw, tenant_id=tenant)
    assimilator = FeedbackAssimilator(
        tw.working_state,
        tiered_workspace=tw,
        event_bus=bus,
        library_learner=learner,
    )
    assimilator.attach_event_bus(bus)
    svc = InterventionService(tw.working_state, bus, tiered_workspace=tw)

    intv = svc.request_intervention(
        kind=InterventionKind.CONFIRMATION,
        tenant_id=tenant,
        capability="motor.activate",
        target="gate",
        reason="Needs confirmation",
        required_trust_tier=TrustTier.ADMIN,
        execution_id="exec_hitl_1",
    )
    res = svc.resolve_intervention(
        intv.intervention_id,
        decision=ResolutionDecision.DENY,
        resolver=_admin(),
        tenant_id=tenant,
        comment="Not now",
    )
    assert res.accepted is True

    fb_nodes = [
        n
        for n in tw.persistent.graph.nodes.values()
        if isinstance(n, EvidenceNode)
        and n.methodology.startswith("human_feedback")
        and (n.properties or {}).get("intervention_id") == intv.intervention_id
    ]
    assert len(fb_nodes) == 1
    assert fb_nodes[0].properties["rating"] == -0.5

    # LibraryLearner excludes negatively-rated traces and promotes positively-rated pairs
    good_stream = InstructionStream(
        author="test",
        instructions=[
            Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "?t"}, "bind": "$r0"}),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.navigate", "params": {"target": "$r0"}},
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.interact", "params": {"target": "$r0"}},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    bad_stream = InstructionStream(
        author="test",
        instructions=[
            Instruction(opcode=Opcode.UNIFY, params={"pattern": {"id": "?t"}, "bind": "$r0"}),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.drop", "params": {"target": "$r0"}},
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.manipulate", "params": {"target": "$r0"}},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    learner.record_stream(good_stream, tenant_id=tenant, human_reward=1.0)
    learner.record_stream(good_stream, tenant_id=tenant, human_reward=1.0)
    learner.record_stream(bad_stream, tenant_id=tenant, human_reward=-1.0)
    learner.record_stream(bad_stream, tenant_id=tenant, human_reward=-1.0)

    summary = learner.sleep_consolidation(tw, tenant_id=tenant)
    assert summary["traces_processed"] == 2
    assert summary["promoted_count"] >= 1
    for sk in learner.promoted_skills.values():
        caps = [
            ins["params"].get("capability")
            for ins in (sk.bytecode_stream or {}).get("instructions", [])
        ]
        assert "motor.drop" not in caps

    # Resolving an intervention with CLARIFY auto-grounds a ConceptNode via FeedbackAssimilator
    intv_clar = svc.request_intervention(
        kind=InterventionKind.GROUNDING_CLARIFICATION,
        tenant_id=tenant,
        capability="knowledge.explain",
        target="frobnicator",
        reason="Unknown term 'frobnicator'",
        required_trust_tier=TrustTier.MEMBER,
    )
    clar_res = svc.resolve_intervention(
        intv_clar.intervention_id,
        decision=ResolutionDecision.CLARIFY,
        resolver=_member(),
        tenant_id=tenant,
        clarification={
            "concept": "frobnicator",
            "definition": "Diagnostic test valve",
            "domain": "hardware",
        },
        comment="Clarified unknown entity",
    )
    assert clar_res.accepted is True
    concepts = [
        n
        for n in tw.persistent.graph.nodes.values()
        if isinstance(n, ConceptNode) and n.label == "frobnicator"
    ]
    assert len(concepts) == 1
    assert concepts[0].definition == "Diagnostic test valve"

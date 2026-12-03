"""Core unit tests for ADR 009 epistemic usage boundaries, normative hierarchy & authority."""

from __future__ import annotations

import time
from typing import Any

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ConceptNode, ConstraintNode
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, CapabilityResolver
from hbllm.hcir.kernel.command_dispatcher import CommandDispatcher
from hbllm.hcir.kernel.normative import (
    DelegationGrant,
    NormativeEvaluator,
    PrincipalContext,
)
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.language.reading_curriculum import ExtractedProposition, commit_propositions
from hbllm.hcir.language.synthesis_evolution import LanguageSynthesisLearner
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import (
    AuthorityDecision,
    EpistemicModality,
    NormativeTier,
    Provenance,
    Scope,
    SecurityLevel,
    TrustTier,
)
from hbllm.hcir.workspace_tiers import TieredWorkspace


class _MockExecutor:
    def __init__(self, cap_name: str, executed: list[str]) -> None:
        self._cap = cap_name
        self._executed = executed

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        self._executed.append(self._cap)
        return {"ok": True, "capability": self._cap, "params": params}


def test_fiction_learns_constructions_only_and_blocks_beliefs_and_skills() -> None:
    """Novels train ConstructionNodes for style, never BeliefNodes or executable SkillNodes."""
    tenant = "t_epistemic"
    ws = TieredWorkspace(tenant_id=tenant)

    props = [
        ExtractedProposition(
            subject="hero",
            relation="unlocks",
            obj="secret vault",
            source_file="adventure_novel.txt",
            sentence="The hero unlocks secret vault at midnight.",
            paragraph_idx=0,
            sentence_idx=0,
        ),
        ExtractedProposition(
            subject="villain",
            relation="breaks",
            obj="iron gate",
            source_file="adventure_novel.txt",
            sentence="The villain breaks iron gate with force.",
            paragraph_idx=0,
            sentence_idx=1,
        ),
    ]

    # Commit factual propositions must be blocked cleanly under FICTIONAL modality
    committed_nodes, committed_edges, _ = commit_propositions(
        props, ws.persistent, grant=ws.system_grant, epistemic_modality=EpistemicModality.FICTIONAL
    )
    assert (committed_nodes, committed_edges) == (0, 0)
    assert len(list(ws.persistent.graph.nodes_by_type(HCIRNodeType.CONCEPT))) == 0

    # LanguageSynthesisLearner mines style ConstructionNodes only (0 executable SkillNodes)
    stats = LanguageSynthesisLearner().mine_and_evolve(
        ws,
        props,
        grant=ws.system_grant,
        tenant_id=tenant,
        epistemic_modality=EpistemicModality.FICTIONAL,
    )
    assert stats.constructions_committed >= 1
    assert stats.skills_committed == 0
    assert len(list(ws.persistent.graph.nodes_by_type(HCIRNodeType.SKILL))) == 0

    cxns = list(ws.persistent.graph.nodes_by_type(HCIRNodeType.CONSTRUCTION))
    assert cxns and cxns[0].provenance.epistemic_modality == EpistemicModality.FICTIONAL
    assert cxns[0].provenance.non_executable is True

    # Direct LibraryLearner attempt with FICTIONAL/EXTERNAL_DATA trace must be rejected
    learner = LibraryLearner(tiered_workspace=ws, tenant_id=tenant)
    bad_stream = InstructionStream(
        author="novel",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "motor.interact", "params": {"target": "vault"}},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )
    learner.record_stream(
        bad_stream,
        tenant_id=tenant,
        epistemic_modality=EpistemicModality.FICTIONAL,
        non_executable=True,
    )
    assert len(learner.wake_traces) == 0


@pytest.mark.asyncio
async def test_indirect_prompt_injection_taint_firewall_blocks_dispatch() -> None:
    """Commands originating from FICTIONAL/EXTERNAL_DATA provenance never execute."""
    executed: list[str] = []
    resolver = CapabilityResolver()
    resolver.register(
        CapabilityImplementation(
            capability_name="fs.read",
            implementation_id="test_fs_read",
            executor=_MockExecutor("fs.read", executed),
            priority=100,
        )
    )
    ws = TieredWorkspace(tenant_id="t_taint")
    dispatcher = CommandDispatcher(resolver, ws.persistent)
    frame = SemanticFrame(
        frame_type=FrameType.COMMAND,
        predicate="read",
        arguments={ThematicRole.PATIENT: EntityReference(concept_name="secret.txt")},
    )
    tainted_prov = Provenance(
        created_by="web_scrape",
        epistemic_modality=EpistemicModality.EXTERNAL_DATA,
        non_executable=True,
    )
    receipt = await dispatcher.dispatch(frame, source_provenance=tainted_prov)
    assert receipt.success is False
    assert receipt.result["authority_decision"] == AuthorityDecision.DENY.value
    assert executed == []


def test_normative_monotonicity_tier0_and_tier1_cannot_be_weakened() -> None:
    """Verified No-Weakening Invariant: lower tiers cannot drop/weaken Tier 0 or Tier 1."""
    tenant = "t_mono"
    ws = TieredWorkspace(tenant_id=tenant)
    scope = Scope(tenant_id=tenant)

    t0_rule = ConstraintNode(
        id="t0_no_harm",
        enforcement="HARD",
        description="Never cause physical harm",
        scope=scope,
        properties={"normative_tier": int(NormativeTier.UNIVERSAL_SAFETY)},
    )
    t1_rule = ConstraintNode(
        id="t1_lk_privacy",
        enforcement="HARD",
        description="Country statute",
        scope=scope,
        properties={"normative_tier": int(NormativeTier.JURISDICTION_LAW), "jurisdiction": "LK"},
    )
    res = ws.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=t0_rule.id, node_data=t0_rule.model_dump()
            ),
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=t1_rule.id, node_data=t1_rule.model_dump()
            ),
        ],
        author="system",
        grant=ws.system_grant,
        tenant_id=tenant,
    )
    assert res.is_committed

    # Owner/ADMIN cannot remove Tier-0 or Tier-1 constraints
    for target_id in (t0_rule.id, t1_rule.id):
        tx_rm = HCIRTransaction(
            author="owner_1",
            tenant_id=tenant,
            metadata={"principal_trust_tier": int(TrustTier.ADMIN)},
            operations=[TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=target_id)],
        )
        ok, _reason = NormativeEvaluator.verify_constraint_mutation(tx_rm, ws.persistent)
        assert ok is False

    # Weakening Tier-0 from HARD -> SOFT must also fail
    weaker_t0 = t0_rule.model_copy(update={"enforcement": "SOFT"})
    tx_weak = HCIRTransaction(
        author="owner_1",
        tenant_id=tenant,
        metadata={"principal_trust_tier": int(TrustTier.ADMIN)},
        operations=[
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=t0_rule.id,
                node_data=weaker_t0.model_dump(),
            )
        ],
    )
    ok_w, _ = NormativeEvaluator.verify_constraint_mutation(tx_weak, ws.persistent)
    assert ok_w is False


def test_read_privacy_delegation_and_conflict_resolution() -> None:
    """Verify read privacy clearance, scoped delegations, and multi-principal conflicts."""
    tenant = "t_priv"
    evaluator = NormativeEvaluator()

    public_note = ConceptNode(
        id="c_weather",
        label="living room weather",
        scope=Scope(tenant_id=tenant, security_level=SecurityLevel.PUBLIC),
    )
    private_note = ConceptNode(
        id="c_alarm_pin",
        label="alarm master pin",
        scope=Scope(tenant_id=tenant, security_level=SecurityLevel.USER),
        properties={"owner_principal_id": "owner_alice"},
    )

    owner = PrincipalContext("owner_alice", "owner", TrustTier.ADMIN, "biometric", 0.99)
    visitor = PrincipalContext("guest_bob", "visitor", TrustTier.GUEST, "badge", 0.9)
    intruder = PrincipalContext("unknown_x", "intruder", TrustTier.UNTRUSTED, "none", 0.0)

    assert evaluator.evaluate_read_access(public_note, visitor).allowed is True
    assert evaluator.evaluate_read_access(private_note, visitor).allowed is False
    intr_read = evaluator.evaluate_read_access(private_note, intruder)
    assert intr_read.allowed is False and intr_read.requires_alert is True
    assert evaluator.evaluate_read_access(private_note, owner).allowed is True

    # Anti-spoofing: claiming ADMIN with auth_method='none' & confidence=0.0 degrades to UNTRUSTED
    spoof = PrincipalContext("spoofer", "owner", TrustTier.ADMIN, "none", 0.0)
    assert spoof.effective_trust_tier() == TrustTier.UNTRUSTED

    # Multi-principal conflict resolves to higher authenticated TrustTier
    family = PrincipalContext("fam_carol", "family", TrustTier.MEMBER, "token", 0.95)
    winner = evaluator.resolve_conflict([(family, {"ac_temp": 18}), (owner, {"ac_temp": 24})])
    assert winner is not None and winner[1]["ac_temp"] == 24

    # Scoped expired vs active DelegationGrant
    active_grant = DelegationGrant(
        grant_id="del_tech",
        granted_by="owner_alice",
        granter_trust_tier=TrustTier.ADMIN,
        grantee_id="tech_dan",
        allowed_capabilities=("appliance.wash.*",),
        resource_scope="laundry_*",
        expires_at=time.time() + 3600,
    )
    expired_grant = DelegationGrant(
        grant_id="del_old",
        granted_by="owner_alice",
        granter_trust_tier=TrustTier.ADMIN,
        grantee_id="tech_dan",
        allowed_capabilities=("appliance.wash.*",),
        expires_at=time.time() - 10,
    )
    assert active_grant.matches("tech_dan", "appliance.wash.diagnose", "laundry_washer_1") is True
    assert active_grant.matches("tech_dan", "home.lock.unlock", "front_door") is False
    assert expired_grant.matches("tech_dan", "appliance.wash.diagnose", "laundry_washer_1") is False

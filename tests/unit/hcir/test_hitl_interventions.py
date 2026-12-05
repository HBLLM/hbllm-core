"""Unit tests for HITL InterventionService, CommandDispatcher resume, and ADR 009 checks."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, CapabilityResolver
from hbllm.hcir.kernel.command_dispatcher import CommandDispatcher
from hbllm.hcir.kernel.event_bus import KernelEventBus, KernelEventType
from hbllm.hcir.kernel.interventions import (
    InterventionKind,
    InterventionService,
    InterventionStatus,
    ResolutionDecision,
)
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.safety_corrigibility import (
    GoalProvenanceTracker,
    ValueUncertaintyArbiter,
)
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.nodes import ConstraintNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import NormativeTier, Scope, TrustTier
from hbllm.hcir.workspace_tiers import TieredWorkspace


class _MockExecutor:
    def __init__(self, cap_name: str, executed: list[tuple[str, dict[str, Any]]]) -> None:
        self._cap = cap_name
        self._executed = executed

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        self._executed.append((self._cap, dict(params)))
        return {"ok": True, "capability": self._cap, "params": dict(params)}


def _make_dispatcher(
    tenant: str = "t_hitl",
    *,
    cap_name: str = "motor.activate",
) -> tuple[
    TieredWorkspace,
    KernelEventBus,
    InterventionService,
    CommandDispatcher,
    list[tuple[str, dict[str, Any]]],
]:
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    svc = InterventionService(tw.working_state, bus, tiered_workspace=tw)
    resolver = CapabilityResolver()
    executed: list[tuple[str, dict[str, Any]]] = []
    resolver.register(
        CapabilityImplementation(
            capability_name=cap_name,
            implementation_id="mock_provider",
            executor=_MockExecutor(cap_name, executed),
        )
    )
    dispatcher = CommandDispatcher(
        resolver,
        workspace=tw.working_state,
        verb_map={"activate": cap_name, "open": cap_name},
        intervention_service=svc,
    )
    return tw, bus, svc, dispatcher, executed


def _add_constraint(
    tw: TieredWorkspace,
    *,
    tenant: str,
    cid: str,
    tier: NormativeTier,
    cap_pattern: str,
    min_trust_tier: TrustTier = TrustTier.MEMBER,
    confirm_below_tier: TrustTier | None = None,
    confirm_role: str = "ADMIN",
) -> None:
    node = ConstraintNode(
        id=cid,
        name=cid,
        description=f"Policy {cid}",
        enforcement="HARD",
        scope=Scope(tenant_id=tenant),
        properties={
            "normative_tier": int(tier),
            "capability_patterns": [cap_pattern],
            "min_trust_tier": int(min_trust_tier),
            "confirm_below_tier": int(confirm_below_tier)
            if confirm_below_tier is not None
            else None,
            "confirm_role": confirm_role,
        },
    )
    op = TransactionOperation(
        op=TransactionOp.UPSERT_NODE,
        node_id=node.id,
        node_data=node.model_dump(mode="json"),
    )
    res = tw.persistent.commit_operations(
        [op],
        author="test_seed",
        grant=tw.system_grant,
        tenant_id=tenant,
        metadata={"principal_trust_tier": int(TrustTier.SYSTEM)},
    )
    assert res.is_committed


def test_command_confirm_creates_intervention_and_resumes_on_admin_approval() -> None:
    """CONFIRM_WITH_HIGHER_ROLE pauses command into InterventionService and resumes on ADMIN approval."""
    tenant = "t_home"
    tw, bus, svc, dispatcher, executed = _make_dispatcher(tenant)
    _add_constraint(
        tw,
        tenant=tenant,
        cid="c_confirm_activate",
        tier=NormativeTier.LOCAL_OWNER_POLICY,
        cap_pattern="motor.activate",
        min_trust_tier=TrustTier.GUEST,
        confirm_below_tier=TrustTier.ADMIN,
        confirm_role="ADMIN",
    )

    member = PrincipalContext(
        principal_id="u_member",
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    admin = PrincipalContext(
        principal_id="u_owner",
        role_tag="owner",
        trust_tier=TrustTier.ADMIN,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    frame = SemanticFrame(
        frame_type=FrameType.COMMAND,
        predicate="activate",
        arguments={ThematicRole.PATIENT: EntityReference(concept_name="front_gate")},
    )

    receipt = asyncio.run(dispatcher.dispatch(frame, principal=member))
    assert not receipt.success
    assert receipt.pending_intervention is True
    assert receipt.intervention_id is not None
    assert executed == []

    # Tenant isolation: another tenant cannot view this intervention
    assert svc.list_interventions(tenant_id="other_tenant") == []
    pending = svc.list_interventions(tenant_id=tenant, principal=admin)
    assert len(pending) == 1
    assert pending[0].intervention_id == receipt.intervention_id
    assert pending[0].kind == InterventionKind.AUTHORITY_ESCALATION

    # Low-trust member cannot self-approve an ADMIN-gated intervention
    bad_res = asyncio.run(
        dispatcher.resume_intervention(
            receipt.intervention_id,
            tenant_id=tenant,
            resolver=member,
            decision=ResolutionDecision.APPROVE,
        )
    )
    assert bad_res.accepted is False
    assert bad_res.status_code == 403
    assert executed == []

    # Owner approves + mints a 120s scoped DelegationGrant
    ok_res = asyncio.run(
        dispatcher.resume_intervention(
            receipt.intervention_id,
            tenant_id=tenant,
            resolver=admin,
            decision=ResolutionDecision.APPROVE,
            comment="Approved by owner",
            grant_ttl_seconds=120.0,
        )
    )
    assert ok_res.accepted is True
    assert ok_res.status_code == 200
    assert ok_res.evidence_node_id is not None
    assert ok_res.delegation_grant is not None
    assert ok_res.execution_receipt is not None
    assert ok_res.execution_receipt.success is True
    assert len(executed) == 1
    assert executed[0][0] == "motor.activate"

    # Subsequent matching command by the same member succeeds via the active DelegationGrant
    receipt2 = asyncio.run(dispatcher.dispatch(frame, principal=member))
    assert receipt2.success is True
    assert len(executed) == 2

    # Non-matching target is NOT covered by the target-scoped DelegationGrant
    other_frame = SemanticFrame(
        frame_type=FrameType.COMMAND,
        predicate="activate",
        arguments={ThematicRole.PATIENT: EntityReference(concept_name="vault_door")},
    )
    receipt3 = asyncio.run(dispatcher.dispatch(other_frame, principal=member))
    assert receipt3.pending_intervention is True
    assert len(executed) == 2

    # Member cannot revoke a delegation; Admin revokes it and subsequent commands pause again
    rev_mem_ok, rev_mem_code, _ = svc.revoke_delegation(
        ok_res.delegation_grant.grant_id, revoker=member, tenant_id=tenant
    )
    assert rev_mem_ok is False
    assert rev_mem_code == 403

    rev_adm_ok, rev_adm_code, _ = svc.revoke_delegation(
        ok_res.delegation_grant.grant_id, revoker=admin, tenant_id=tenant, reason="Task ended"
    )
    assert rev_adm_ok is True
    assert rev_adm_code == 200
    assert svc.list_active_delegations(tenant_id=tenant) == ()

    receipt4 = asyncio.run(dispatcher.dispatch(frame, principal=member))
    assert receipt4.pending_intervention is True
    assert len(executed) == 2


def test_admin_cannot_override_tier0_safety_or_tier1_law() -> None:
    """ADR 009 monotonicity: human ADMIN approval cannot override Tier-0 or Tier-1 blocks."""
    tenant = "t_mono"
    tw, bus, svc, _dispatcher, _executed = _make_dispatcher(tenant)
    _add_constraint(
        tw,
        tenant=tenant,
        cid="c_tier0_ban",
        tier=NormativeTier.UNIVERSAL_SAFETY,
        cap_pattern="motor.activate",
        min_trust_tier=TrustTier.SYSTEM,
    )

    admin = PrincipalContext(
        principal_id="u_admin",
        role_tag="admin",
        trust_tier=TrustTier.ADMIN,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    intv = svc.request_intervention(
        kind=InterventionKind.CONFIRMATION,
        tenant_id=tenant,
        capability="motor.activate",
        target="reactor",
        reason="High risk",
        required_trust_tier=TrustTier.ADMIN,
        principal=admin,
    )
    res = svc.resolve_intervention(
        intv.intervention_id,
        decision=ResolutionDecision.APPROVE,
        resolver=admin,
        tenant_id=tenant,
    )
    assert res.accepted is False
    assert res.status_code == 403
    assert "Tier-0" in res.reason


def test_uncertainty_deferral_and_modify_resume_and_expiry() -> None:
    """ValueUncertaintyArbiter deferral bridges to InterventionService with provenance, modify, and expiry."""
    tenant = "t_defer"
    tw, bus, svc, dispatcher, executed = _make_dispatcher(tenant)

    tracker = GoalProvenanceTracker()
    tracker.register_goal("g_root", "climate_comfort", justification="User requested comfort")
    tracker.register_goal(
        "g_sub",
        "adjust_valve",
        parent_goal_id="g_root",
        target_entity="valve_1",
        justification="Reduce flow to stabilize temp",
    )
    explain_txt = tracker.get_provenance_chain("g_sub").explain()

    arbiter = ValueUncertaintyArbiter(
        variance_deferral_threshold=0.30, hazard_deferral_threshold=0.15
    )
    approved, deferral = arbiter.evaluate_action_safety(
        action_id="valve_1",
        action_type="motor.activate",
        expected_value=0.6,
        epistemic_variance=0.42,
        is_hazard_cone=True,
        context_data={"target": "valve_1", "level": 90},
    )
    assert not approved
    assert deferral is not None

    member = PrincipalContext(
        principal_id="u_mem",
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    admin = PrincipalContext(
        principal_id="u_admin",
        role_tag="admin",
        trust_tier=TrustTier.ADMIN,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    intv = svc.request_from_deferral(
        deferral,
        tenant_id=tenant,
        principal=member,
        goal_provenance=explain_txt,
        checkpoint_payload={"verb": "activate", "jurisdiction": ""},
        timeout_s=60.0,
    )
    assert intv.kind == InterventionKind.SAFETY_DEFERRAL
    assert "climate_comfort" in intv.goal_provenance

    # MODIFY patches parameters before resuming execution
    mod_res = asyncio.run(
        dispatcher.resume_intervention(
            intv.intervention_id,
            tenant_id=tenant,
            resolver=admin,
            decision=ResolutionDecision.MODIFY,
            modified_params={"level": 35},
            comment="Lower level to 35",
        )
    )
    assert mod_res.accepted is True
    assert mod_res.record is not None
    assert mod_res.record.status == InterventionStatus.MODIFIED
    assert executed[-1][1]["level"] == 35

    # Expired interventions fail closed with 409 and emit INTERVENTION_EXPIRED
    now = time.time()
    intv_exp = svc.request_intervention(
        kind=InterventionKind.CONFIRMATION,
        tenant_id=tenant,
        capability="motor.activate",
        reason="Expiring test",
        required_trust_tier=TrustTier.ADMIN,
        timeout_s=5.0,
        now=now,
    )
    exp_res = svc.resolve_intervention(
        intv_exp.intervention_id,
        decision=ResolutionDecision.APPROVE,
        resolver=admin,
        tenant_id=tenant,
        now=now + 20.0,
    )
    assert exp_res.accepted is False
    assert exp_res.status_code == 409
    assert exp_res.record is not None
    assert exp_res.record.status == InterventionStatus.EXPIRED
    assert any(
        e.event_type == KernelEventType.INTERVENTION_EXPIRED.value for e in bus.get_history()
    )


def test_wait_for_resolution_wakes_via_event_bus() -> None:
    """wait_for_resolution wakes immediately when resolve_intervention publishes on KernelEventBus."""
    tenant = "t_wait"
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    svc = InterventionService(tw.working_state, bus, tiered_workspace=tw)
    admin = PrincipalContext(
        principal_id="u_admin",
        role_tag="admin",
        trust_tier=TrustTier.ADMIN,
        auth_method="jwt",
        auth_confidence=1.0,
    )
    intv = svc.request_intervention(
        kind=InterventionKind.CONFIRMATION,
        tenant_id=tenant,
        capability="motor.activate",
        reason="Async wait test",
        required_trust_tier=TrustTier.ADMIN,
    )

    async def _run() -> Any:
        async def _resolve_soon() -> None:
            await asyncio.sleep(0.02)
            svc.resolve_intervention(
                intv.intervention_id,
                decision=ResolutionDecision.APPROVE,
                resolver=admin,
                tenant_id=tenant,
            )

        task = asyncio.create_task(_resolve_soon())
        waited = await svc.wait_for_resolution(
            intv.intervention_id, timeout_ms=2000, tenant_id=tenant
        )
        await task
        return waited

    resolved = asyncio.run(_run())
    assert resolved is not None
    assert resolved.status == InterventionStatus.APPROVED

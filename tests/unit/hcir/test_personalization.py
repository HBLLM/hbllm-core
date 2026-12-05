"""Unit tests for Pure-HCIR Layered PersonalizationService and HITL implicit adaptation."""

from __future__ import annotations

from hbllm.hcir.feedback import FeedbackAssimilator, FeedbackSignal, FeedbackType
from hbllm.hcir.kernel.event_bus import KernelEventBus
from hbllm.hcir.kernel.interventions import (
    InterventionKind,
    InterventionService,
    ResolutionDecision,
)
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.personalization import PersonalizationService
from hbllm.hcir.types import SecurityLevel, TrustTier
from hbllm.hcir.workspace_tiers import TieredWorkspace


def _admin(pid: str = "owner_1") -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="owner",
        trust_tier=TrustTier.ADMIN,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def _member(pid: str = "member_a") -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def _guest(pid: str = "guest_1") -> PrincipalContext:
    return PrincipalContext(
        principal_id=pid,
        role_tag="guest",
        trust_tier=TrustTier.GUEST,
        auth_method="jwt",
        auth_confidence=1.0,
    )


def _untrusted() -> PrincipalContext:
    return PrincipalContext(
        principal_id="anon",
        role_tag="unknown",
        trust_tier=TrustTier.UNTRUSTED,
        auth_method="none",
        auth_confidence=0.0,
    )


def test_layered_precedence_and_adr009_isolation() -> None:
    """Device > User > Tenant > Default precedence with strict cross-user & UNTRUSTED isolation."""
    tenant = "t_pers_layers"
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    svc = PersonalizationService(tw.working_state, tiered_workspace=tw, event_bus=bus)

    owner = _admin()
    user_a = _member("alice")
    user_b = _member("bob")
    guest = _guest()
    untrusted = _untrusted()

    # Non-ADMIN cannot set TENANT default
    ok_mem_t, code_mem_t, _, _ = svc.set_preference(
        tenant_id=tenant,
        dimension="verbosity",
        weight=0.2,
        principal=user_a,
        scope_level=SecurityLevel.TENANT,
    )
    assert ok_mem_t is False
    assert code_mem_t == 403

    # ADMIN sets TENANT default verbosity=0.7
    ok_adm_t, _, _, _ = svc.set_preference(
        tenant_id=tenant,
        dimension="verbosity",
        weight=0.7,
        principal=owner,
        scope_level=SecurityLevel.TENANT,
    )
    assert ok_adm_t is True

    # Alice sets USER verbosity=0.25 and DEVICE verbosity=0.10 on phone_1
    ok_u, _, _, _ = svc.set_preference(
        tenant_id=tenant,
        dimension="verbosity",
        weight=0.25,
        principal=user_a,
        scope_level=SecurityLevel.USER,
    )
    ok_d, _, _, _ = svc.set_preference(
        tenant_id=tenant,
        dimension="verbosity",
        weight=0.10,
        principal=user_a,
        scope_level=SecurityLevel.DEVICE,
        device_id="phone_1",
    )
    assert ok_u and ok_d

    # Alice on phone_1 gets DEVICE (0.10); on tablet_2 gets USER (0.25)
    prof_phone = svc.resolve_profile(tenant_id=tenant, principal=user_a, device_id="phone_1")
    assert prof_phone.verbosity == 0.10
    assert prof_phone.preferences["verbosity"].source_scope == "device"

    prof_tablet = svc.resolve_profile(tenant_id=tenant, principal=user_a, device_id="tablet_2")
    assert prof_tablet.verbosity == 0.25
    assert prof_tablet.preferences["verbosity"].source_scope == "user"

    # Bob inherits TENANT default (0.70) and does NOT see Alice's personal override
    prof_bob = svc.resolve_profile(tenant_id=tenant, principal=user_b, device_id="phone_1")
    assert prof_bob.verbosity == 0.70
    assert prof_bob.preferences["verbosity"].source_scope == "tenant"

    # Guest inherits TENANT default; UNTRUSTED sees built-in defaults only (0.50)
    prof_guest = svc.resolve_profile(tenant_id=tenant, principal=guest)
    assert prof_guest.verbosity == 0.70
    prof_untrusted = svc.resolve_profile(tenant_id=tenant, principal=untrusted)
    assert prof_untrusted.verbosity == 0.50
    assert prof_untrusted.preferences["verbosity"].source_scope == "default"

    # Reset Alice's USER verbosity -> falls back to TENANT (0.70) on tablet_2
    ok_rst, _, removed, _ = svc.reset_preferences(
        tenant_id=tenant,
        principal=user_a,
        dimension="verbosity",
        scope_level=SecurityLevel.USER,
    )
    assert ok_rst is True
    assert removed == 1
    prof_after = svc.resolve_profile(tenant_id=tenant, principal=user_a, device_id="tablet_2")
    assert prof_after.verbosity == 0.70


def test_adaptive_fuzzy_thresholds_and_hitl_implicit_learning() -> None:
    """EWMA fuzzy thresholds, HITL MODIFY/DENY/APPROVE adaptation, style & deferral scaling."""
    tenant = "t_pers_hitl"
    tw = TieredWorkspace(tenant_id=tenant)
    bus = KernelEventBus()
    pers_svc = PersonalizationService(tw.working_state, tiered_workspace=tw, event_bus=bus)
    assimilator = FeedbackAssimilator(
        tw.working_state,
        tiered_workspace=tw,
        event_bus=bus,
        personalization_service=pers_svc,
    )
    assimilator.attach_event_bus(bus)
    intv_svc = InterventionService(tw.working_state, bus, tiered_workspace=tw)

    alice = _member("alice")
    owner = _admin("owner")

    # 1. Explicit fuzzy feedback via FeedbackAssimilator updates AdaptiveMembershipNode with versioning
    r1 = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="m_f1",
            rating=1.0,
            feedback_type=FeedbackType.PREFERENCE,
            fuzzy_target={"target_id": "thermostat.set_temp:target_c", "value": 21.0},
            principal=alice,
        )
    )
    assert r1.accepted is True
    assert r1.created_fuzzy_id is not None

    r2 = assimilator.assimilate(
        FeedbackSignal(
            tenant_id=tenant,
            message_id="m_f2",
            rating=1.0,
            feedback_type=FeedbackType.PREFERENCE,
            fuzzy_target={"target_id": "thermostat.set_temp:target_c", "value": 23.0},
            principal=alice,
        )
    )
    assert r2.created_fuzzy_id == r1.created_fuzzy_id
    prof_alice = pers_svc.resolve_profile(tenant_id=tenant, principal=alice)
    ft = prof_alice.fuzzy_thresholds["thermostat.set_temp:target_c:default"]
    assert ft.version == 2
    assert ft.sample_count == 2
    assert 21.0 < ft.learned_parameters["center"] < 23.0

    # 2. HITL MODIFY implicitly learns personal fuzzy threshold for the resolver
    intv_mod = intv_svc.request_intervention(
        kind=InterventionKind.SAFETY_DEFERRAL,
        tenant_id=tenant,
        capability="motor.activate",
        target="valve_1",
        params={"level": 90},
        reason="High variance",
        required_trust_tier=TrustTier.ADMIN,
    )
    res_mod = intv_svc.resolve_intervention(
        intv_mod.intervention_id,
        decision=ResolutionDecision.MODIFY,
        resolver=owner,
        tenant_id=tenant,
        modified_params={"level": 40},
    )
    assert res_mod.accepted is True
    prof_owner = pers_svc.resolve_profile(tenant_id=tenant, principal=owner)
    assert "motor.activate:level:valve_1" in prof_owner.fuzzy_thresholds
    assert (
        prof_owner.fuzzy_thresholds["motor.activate:level:valve_1"].learned_parameters["center"]
        == 40.0
    )

    # 3. HITL DENY raises confirmation_caution; APPROVE gently lowers it
    intv_deny = intv_svc.request_intervention(
        kind=InterventionKind.CONFIRMATION,
        tenant_id=tenant,
        capability="motor.activate",
        target="valve_2",
        reason="Confirm",
        required_trust_tier=TrustTier.ADMIN,
    )
    intv_svc.resolve_intervention(
        intv_deny.intervention_id,
        decision=ResolutionDecision.DENY,
        resolver=owner,
        tenant_id=tenant,
    )
    prof_after_deny = pers_svc.resolve_profile(tenant_id=tenant, principal=owner)
    assert prof_after_deny.confirmation_caution > 0.5
    assert pers_svc.adjust_deferral_threshold(0.35, prof_after_deny) < 0.35

    # 4. Response style adaptation preserves provenance footer when concise
    pers_svc.set_preference(
        tenant_id=tenant,
        dimension="verbosity",
        weight=0.15,
        principal=alice,
        scope_level=SecurityLevel.USER,
    )
    concise_prof = pers_svc.resolve_profile(tenant_id=tenant, principal=alice)
    styled = pers_svc.apply_response_style(
        "Sentence one. Sentence two. Sentence three.\n\n[Grounded in: doc_1]",
        concise_prof,
    )
    assert styled == "Sentence one. Sentence two.\n\n[Grounded in: doc_1]"

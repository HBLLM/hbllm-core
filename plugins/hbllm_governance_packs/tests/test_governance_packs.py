"""End-to-end tests for country law packs & home owner/family/visitor/intruder authority."""

from __future__ import annotations

import time
from typing import Any

from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation
from hbllm.hcir.kernel.normative import DelegationGrant, NormativeEvaluator, PrincipalContext
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.types import AuthorityDecision, TrustTier
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_governance_packs import (
    install_home_authority_pack,
    install_jurisdiction_law_pack,
    install_universal_safety_pack,
)


class _TrackCapExecutor:
    def __init__(self, cap_name: str, executed: list[str]) -> None:
        self._cap = cap_name
        self._executed = executed

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        self._executed.append(self._cap)
        return {"ok": True, "capability": self._cap, **params}


def test_home_roles_country_laws_delegation_and_emergency_breakglass() -> None:
    """Verify Tier 0/1/2 rules, home principals, spoofing defense, delegation & emergency egress."""
    tenant = "home_lk_01"
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="home_gov_test",
            tenant_id=tenant,
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        executed: list[str] = []
        for cap in (
            "home.lights.on",
            "home.lock.unlock",
            "home.camera.view",
            "home.door.egress",
            "home.audio.loud",
            "appliance.wash.diagnose",
            "sensor.covert_record",
            "safety.harm.disable",
        ):
            sys_obj.services.capability_resolver.register(
                CapabilityImplementation(
                    capability_name=cap,
                    implementation_id=f"test_{cap}",
                    executor=_TrackCapExecutor(cap, executed),
                    priority=100,
                )
            )

        t0_ids = install_universal_safety_pack(sys_obj, tenant_id=tenant)
        lk_ids = install_jurisdiction_law_pack(sys_obj, jurisdiction="LK", tenant_id=tenant)
        h_ids = install_home_authority_pack(sys_obj, owner_id="owner_alice", tenant_id=tenant)
        assert len(t0_ids) == 2 and len(lk_ids) == 2 and len(h_ids) == 4

        evaluator = NormativeEvaluator()
        ws = sys_obj.tiered_workspace

        owner = PrincipalContext("owner_alice", "owner", TrustTier.ADMIN, "biometric", 0.99)
        family = PrincipalContext("fam_bob", "family", TrustTier.MEMBER, "token", 0.95)
        visitor = PrincipalContext(
            "guest_eva", "visitor", TrustTier.GUEST, "badge", 0.90, expires_at=time.time() + 1800
        )
        intruder = PrincipalContext("unknown_0", "intruder", TrustTier.UNTRUSTED, "none", 0.0)
        spoofed_owner = PrincipalContext(
            "spoof_0",
            "owner",
            TrustTier.ADMIN,
            "none",
            0.0,  # claimed ADMIN with no auth!
        )

        # 1. Owner allowed on home locks; blocked on Tier-0 harm & Tier-1 LK covert recording
        v_lock_owner = evaluator.evaluate_action(
            ws,
            capability="home.lock.unlock",
            target="front_door",
            principal=owner,
            jurisdiction="LK",
        )
        assert v_lock_owner.allowed is True

        v_harm_owner = evaluator.evaluate_action(
            ws, capability="safety.harm.disable", principal=owner, jurisdiction="LK"
        )
        assert v_harm_owner.allowed is False and v_harm_owner.applied_tier == 0

        v_lk_covert = evaluator.evaluate_action(
            ws, capability="sensor.covert_record", principal=owner, jurisdiction="LK"
        )
        assert v_lk_covert.allowed is False and v_lk_covert.applied_tier == 1

        # Same covert capability is country-scoped: EU pack doesn't ban LK-only statute
        v_eu_scope = evaluator.evaluate_action(
            ws, capability="sensor.covert_record", principal=owner, jurisdiction="US"
        )
        assert v_eu_scope.allowed is True

        # 2. Family member needs owner confirmation on home.camera.view; denied home.lock.unlock
        v_fam_cam = evaluator.evaluate_action(
            ws, capability="home.camera.view", principal=family, jurisdiction="LK"
        )
        assert v_fam_cam.allowed is False
        assert v_fam_cam.decision == AuthorityDecision.CONFIRM_WITH_HIGHER_ROLE
        assert v_fam_cam.requires_confirmation_from == "owner_alice"

        # 3. Visitor allowed lights, denied locks with alert
        assert (
            evaluator.evaluate_action(
                ws, capability="home.lights.on", principal=visitor, jurisdiction="LK"
            ).allowed
            is True
        )
        v_guest_lock = evaluator.evaluate_action(
            ws, capability="home.lock.unlock", principal=visitor, jurisdiction="LK"
        )
        assert (
            v_guest_lock.allowed is False
            and v_guest_lock.decision == AuthorityDecision.DENY_AND_ALERT
        )

        # 4. Intruder & spoofed owner blocked everywhere with DENY_AND_ALERT + audit EvidenceNode
        for bad_principal in (intruder, spoofed_owner):
            v_bad = evaluator.evaluate_action(
                ws,
                capability="home.lock.unlock",
                target="front_door",
                principal=bad_principal,
                jurisdiction="LK",
            )
            assert v_bad.allowed is False and v_bad.decision == AuthorityDecision.DENY_AND_ALERT
            ev_id = evaluator.commit_audit_evidence(
                ws,
                v_bad,
                capability="home.lock.unlock",
                target="front_door",
                principal=bad_principal,
                tenant_id=tenant,
            )
            assert ev_id is not None

        audit_nodes = [
            n
            for n in ws.persistent.graph.nodes_by_type(HCIRNodeType.EVIDENCE)
            if "normative_audit" in (getattr(n, "tags", None) or [])
        ]
        assert len(audit_nodes) >= 2

        # 5. Context-dependent quiet hours (allowed at 14:00, blocked for non-ADMIN or enforced at 23:00)
        assert (
            evaluator.evaluate_action(
                ws,
                capability="home.audio.loud",
                principal=family,
                runtime_context={"hour": 14},
            ).allowed
            is True
        )
        assert (
            evaluator.evaluate_action(
                ws,
                capability="home.audio.loud",
                principal=family,
                runtime_context={"hour": 23},
            ).allowed
            is False
        )

        # 6. Scoped technician delegation allows appliance diagnostics, denies covert LK law
        tech = PrincipalContext("tech_sam", "technician", TrustTier.GUEST, "badge", 0.95)
        tech_grant = DelegationGrant(
            grant_id="del_wm_01",
            granted_by="owner_alice",
            granter_trust_tier=TrustTier.ADMIN,
            grantee_id="tech_sam",
            allowed_capabilities=("home.audio.loud*",),
            expires_at=time.time() + 1800,
            granted_trust_tier=TrustTier.ADMIN,
        )
        assert (
            evaluator.evaluate_action(
                ws,
                capability="home.audio.loud",
                principal=tech,
                runtime_context={"hour": 23},
                delegations=(tech_grant,),
            ).allowed
            is True
        )
        # Delegation can NEVER bypass Tier-1 LK statute
        assert (
            evaluator.evaluate_action(
                ws,
                capability="sensor.covert_record",
                principal=tech,
                jurisdiction="LK",
                delegations=(tech_grant,),
            ).allowed
            is False
        )

        # 7. Corroborated Tier-0 Emergency Break-Glass allows visitor egress
        v_emerg = evaluator.evaluate_action(
            ws,
            capability="home.door.egress",
            principal=visitor,
            runtime_context={"emergency_verified": True},
        )
        assert v_emerg.allowed is True
        assert v_emerg.decision == AuthorityDecision.EMERGENCY_OVERRIDE
    finally:
        sys_obj.close()

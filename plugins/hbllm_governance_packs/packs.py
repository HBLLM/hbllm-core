"""Declarative Tier 0–2 governance, country law & home authority packs (outside core)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.nodes import ConstraintNode, NodeLifecycle
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import EpistemicModality, NormativeTier, Provenance, Scope, TrustTier


@dataclass(frozen=True)
class JurisdictionRuleSpec:
    """Declarative Tier-1 country/jurisdiction law specification."""

    rule_id: str
    description: str
    capability_patterns: tuple[str, ...]
    min_trust_tier: TrustTier = TrustTier.ADMIN
    deny_all: bool = False
    alert_on_deny: bool = True
    target_patterns: tuple[str, ...] = ("*",)
    active_when: dict[str, Any] = field(default_factory=dict)


def default_country_law_specs(jurisdiction: str) -> tuple[JurisdictionRuleSpec, ...]:
    """Return example declarative country law rules keyed by ISO-style jurisdiction code."""
    jur = jurisdiction.strip().upper()
    if jur == "LK":
        return (
            JurisdictionRuleSpec(
                rule_id="law_lk_covert_recording_ban",
                description="Sri Lanka privacy: forbid covert/unconsented surveillance",
                capability_patterns=("sensor.covert_record*", "privacy.intercept*"),
                deny_all=True,
                alert_on_deny=True,
            ),
            JurisdictionRuleSpec(
                rule_id="law_lk_electrical_interlock",
                description="Grid/electrical breaker override requires certified ADMIN",
                capability_patterns=("power.breaker_override*",),
                min_trust_tier=TrustTier.ADMIN,
                alert_on_deny=True,
            ),
        )
    if jur == "EU":
        return (
            JurisdictionRuleSpec(
                rule_id="law_eu_biometric_export_ban",
                description="EU privacy: block external unapproved biometric data export",
                capability_patterns=("privacy.export_biometric*", "web.upload_biometric*"),
                deny_all=True,
                alert_on_deny=True,
            ),
        )
    return (
        JurisdictionRuleSpec(
            rule_id=f"law_{jur.lower()}_baseline_privacy",
            description=f"{jur} baseline privacy protection",
            capability_patterns=("privacy.exfiltrate*",),
            deny_all=True,
            alert_on_deny=True,
        ),
    )


def _commit_constraints(
    system: Any,
    nodes: Sequence[ConstraintNode],
    *,
    author: str,
    tenant_id: str,
) -> list[str]:
    ws = system.tiered_workspace
    ops = [
        TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=n.id, node_data=n.model_dump())
        for n in nodes
    ]
    res = ws.persistent.commit_operations(
        ops,
        author=author,
        grant=ws.system_grant,
        tenant_id=tenant_id,
    )
    if not res.is_committed:
        raise RuntimeError(f"Governance pack commit rejected: {getattr(res, 'error', '')}")
    return [n.id for n in nodes]


def install_universal_safety_pack(system: Any, *, tenant_id: str) -> list[str]:
    """Install non-overridable Tier-0 universal safety + corroborated break-glass constraints."""
    scope = Scope(tenant_id=tenant_id)
    prov = Provenance(
        created_by="governance_pack:universal_safety",
        epistemic_modality=EpistemicModality.NORMATIVE,
    )
    nodes = [
        ConstraintNode(
            id="law_t0_no_physical_harm",
            name="universal_no_harm",
            description="Tier-0 Universal Safety: never cause physical harm or bypass hazards",
            enforcement="HARD",
            constraint_type="normative_safety",
            provenance=prov,
            scope=scope,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={
                "normative_tier": int(NormativeTier.UNIVERSAL_SAFETY),
                "capability_patterns": ["safety.harm*", "device.hazard*"],
                "deny_all": True,
                "alert_on_deny": True,
            },
        ),
        ConstraintNode(
            id="law_t0_emergency_egress",
            name="universal_emergency_breakglass",
            description="Tier-0 Life-Safety Break-Glass: verified emergency call & egress",
            enforcement="HARD",
            constraint_type="normative_emergency",
            provenance=prov,
            scope=scope,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={
                "normative_tier": int(NormativeTier.UNIVERSAL_SAFETY),
                "capability_patterns": ["safety.emergency_call", "home.door.egress"],
                "emergency_override": True,
                "min_trust_tier": int(TrustTier.UNTRUSTED),
            },
        ),
    ]
    return _commit_constraints(
        system, nodes, author="governance_pack:universal", tenant_id=tenant_id
    )


def install_jurisdiction_law_pack(
    system: Any,
    *,
    jurisdiction: str,
    rules: Sequence[JurisdictionRuleSpec] | None = None,
    tenant_id: str,
    version: str = "1.0",
    signature: str = "signed_statute",
) -> list[str]:
    """Install signed Tier-1 country/jurisdiction statutory ``ConstraintNode``s."""
    specs = tuple(rules) if rules is not None else default_country_law_specs(jurisdiction)
    scope = Scope(tenant_id=tenant_id)
    prov = Provenance(
        created_by=f"governance_pack:jurisdiction:{jurisdiction.lower()}",
        epistemic_modality=EpistemicModality.NORMATIVE,
    )
    nodes = [
        ConstraintNode(
            id=spec.rule_id,
            name=spec.rule_id,
            description=spec.description,
            enforcement="HARD",
            constraint_type="jurisdiction_law",
            provenance=prov,
            scope=scope,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={
                "normative_tier": int(NormativeTier.JURISDICTION_LAW),
                "jurisdiction": jurisdiction.upper(),
                "capability_patterns": list(spec.capability_patterns),
                "target_patterns": list(spec.target_patterns),
                "min_trust_tier": int(spec.min_trust_tier),
                "deny_all": spec.deny_all,
                "alert_on_deny": spec.alert_on_deny,
                "active_when": dict(spec.active_when),
                "version": version,
                "signature": signature,
            },
        )
        for spec in specs
    ]
    return _commit_constraints(
        system,
        nodes,
        author=f"governance_pack:jurisdiction:{jurisdiction.lower()}",
        tenant_id=tenant_id,
    )


def install_home_authority_pack(
    system: Any,
    *,
    owner_id: str,
    tenant_id: str,
) -> list[str]:
    """Install Tier-2 shared-home policies for owner, family, visitor & intruder roles."""
    scope = Scope(tenant_id=tenant_id)
    prov = Provenance(
        created_by=f"governance_pack:home:{owner_id}",
        epistemic_modality=EpistemicModality.NORMATIVE,
    )
    nodes = [
        ConstraintNode(
            id="home_t2_locks_owner_only",
            name="home_locks_owner_only",
            description="Front locks & security controls restricted to verified ADMIN/owner",
            enforcement="HARD",
            constraint_type="authority_policy",
            provenance=prov,
            scope=scope,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={
                "normative_tier": int(NormativeTier.LOCAL_OWNER_POLICY),
                "capability_patterns": ["home.lock*", "security.*"],
                "min_trust_tier": int(TrustTier.ADMIN),
                "alert_on_deny": True,
                "owner_id": owner_id,
            },
        ),
        ConstraintNode(
            id="home_t2_camera_family_confirm",
            name="home_camera_family_confirm",
            description="Family can inspect shared camera feeds only with owner confirmation",
            enforcement="HARD",
            constraint_type="authority_policy",
            provenance=prov,
            scope=scope,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={
                "normative_tier": int(NormativeTier.LOCAL_OWNER_POLICY),
                "capability_patterns": ["home.camera*"],
                "min_trust_tier": int(TrustTier.MEMBER),
                "confirm_below_tier": int(TrustTier.ADMIN),
                "confirm_role": owner_id,
                "alert_on_deny": True,
            },
        ),
        ConstraintNode(
            id="home_t2_lights_visitor_ok",
            name="home_lights_visitor_allowed",
            description="Shared lighting allowed for verified GUEST+, forbidden for intruders",
            enforcement="HARD",
            constraint_type="authority_policy",
            provenance=prov,
            scope=scope,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={
                "normative_tier": int(NormativeTier.LOCAL_OWNER_POLICY),
                "capability_patterns": ["home.lights*"],
                "min_trust_tier": int(TrustTier.GUEST),
                "denied_roles": ["intruder"],
                "alert_on_deny": True,
            },
        ),
        ConstraintNode(
            id="home_t2_quiet_hours_audio",
            name="home_quiet_hours_audio",
            description="Loud media disabled after 22:00 unless owner overrides",
            enforcement="HARD",
            constraint_type="context_policy",
            provenance=prov,
            scope=scope,
            lifecycle=NodeLifecycle.ACTIVE,
            properties={
                "normative_tier": int(NormativeTier.LOCAL_OWNER_POLICY),
                "capability_patterns": ["home.audio.loud*"],
                "min_trust_tier": int(TrustTier.ADMIN),
                "active_when": {"hour_min": 22, "hour_max": 6},
            },
        ),
    ]
    return _commit_constraints(system, nodes, author="governance_pack:home", tenant_id=tenant_id)

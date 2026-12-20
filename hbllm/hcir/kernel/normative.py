"""Normative Law Lattice, Epistemic Usage Firewall & Principal Authority Gate (ADR 009).

Layer-0 kernel primitive enforcing:
  1. Epistemic modality & non-executable taint checks (fiction/external data cannot execute).
  2. Monotonic normative hierarchy: Tier 0 (Universal Safety) > Tier 1 (Country/Jurisdiction)
     > Tier 2 (Local/Owner Policies) > Tier 3 (Soft ValueNode preferences).
  3. Authenticated ``PrincipalContext`` authority + scoped ``DelegationGrant`` + Tier-0 emergency
     break-glass + read privacy gating + immutable ``EvidenceNode`` audit commits.

Zero hardcoded countries, home rooms, or domain roles live in this module — all concrete
policies reside declaratively as ``ConstraintNode``s in ``TieredWorkspace`` or ``plugins/``.
"""

from __future__ import annotations

import fnmatch
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hbllm.hcir.nodes import ConstraintNode, HCIRNodeType
from hbllm.hcir.types import (
    AuthorityDecision,
    KnowledgeUsage,
    NormativeTier,
    Provenance,
    Scope,
    SecurityLevel,
    TrustTier,
)

if TYPE_CHECKING:
    from hbllm.hcir.transactions import HCIRTransaction
    from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class PrincipalContext:
    """Verified identity context attached by host authentication middleware."""

    principal_id: str = "anonymous"
    role_tag: str = "unknown"
    trust_tier: TrustTier = TrustTier.UNTRUSTED
    auth_method: str = "none"
    auth_confidence: float = 0.0
    expires_at: float | None = None

    def effective_trust_tier(self, now: float | None = None) -> TrustTier:
        """Fail-closed effective trust tier checking expiry and authentication."""
        t = time.time() if now is None else now
        if self.expires_at is not None and t >= self.expires_at:
            return TrustTier.UNTRUSTED
        if (
            self.trust_tier > TrustTier.UNTRUSTED
            and self.auth_method == "none"
            and self.auth_confidence <= 0.0
        ):
            return TrustTier.UNTRUSTED
        return self.trust_tier


@dataclass(frozen=True)
class DelegationGrant:
    """Scoped, time-bounded, non-redelegable permission grant for specialized roles."""

    grant_id: str
    granted_by: str
    granter_trust_tier: TrustTier
    grantee_id: str
    allowed_capabilities: tuple[str, ...]
    resource_scope: str = "*"
    expires_at: float | None = None
    revoked: bool = False
    can_redelegate: bool = False
    granted_trust_tier: TrustTier = TrustTier.MEMBER

    def is_active(self, now: float | None = None) -> bool:
        t = time.time() if now is None else now
        if self.revoked:
            return False
        if self.expires_at is not None and t >= self.expires_at:
            return False
        return self.granted_trust_tier <= self.granter_trust_tier

    def matches(
        self,
        principal_id: str,
        capability: str,
        target: str = "",
        *,
        now: float | None = None,
    ) -> bool:
        """Return True when this active grant covers *(principal_id, capability, target)*."""
        if not self.is_active(now=now) or self.grantee_id != principal_id:
            return False
        cap_ok = any(fnmatch.fnmatchcase(capability, pat) for pat in self.allowed_capabilities)
        if not cap_ok:
            return False
        if self.resource_scope == "*" or not self.resource_scope:
            return True
        return fnmatch.fnmatchcase(target or "", self.resource_scope)


@dataclass(frozen=True)
class NormativeVerdict:
    """Structured authorization/governance outcome."""

    decision: AuthorityDecision
    allowed: bool
    reason: str
    violated_constraint_ids: tuple[str, ...] = ()
    applied_tier: int | None = None
    requires_alert: bool = False
    requires_confirmation_from: str = ""
    active_grant_id: str = ""


def _iter_workspace_graphs(workspace: Any | None) -> Iterable[Any]:
    if workspace is None:
        return
    found = False
    for attr in ("persistent", "brain", "working_state"):
        tier = getattr(workspace, attr, None)
        if tier is not None:
            g = getattr(tier, "graph", None)
            if g is not None:
                found = True
                yield g
    if not found:
        g = getattr(workspace, "graph", None)
        if g is not None:
            yield g


def _extract_tier(node: ConstraintNode) -> int:
    props = node.properties or {}
    raw = props.get("normative_tier", int(NormativeTier.LOCAL_OWNER_POLICY))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return int(NormativeTier.LOCAL_OWNER_POLICY)


def _matches_patterns(value: str, patterns: Any) -> bool:
    if not isinstance(patterns, (list, tuple, set)) or not patterns:
        return True
    return any(fnmatch.fnmatchcase(value, str(pat)) for pat in patterns)


def _matches_context(
    props: Mapping[str, Any],
    *,
    jurisdiction: str,
    runtime_context: Mapping[str, Any],
    now: float,
) -> bool:
    rule_jur = str(props.get("jurisdiction", "") or "").strip()
    if rule_jur and rule_jur != "*":
        if not jurisdiction or jurisdiction.strip().lower() != rule_jur.lower():
            return False

    eff_from = props.get("effective_from")
    if isinstance(eff_from, (int, float)) and now < float(eff_from):
        return False

    active_when = props.get("active_when")
    if not isinstance(active_when, Mapping):
        return True

    if "hour_min" in active_when and "hour_max" in active_when:
        raw_hour = runtime_context.get("hour")
        if raw_hour is None:
            return False
        hour = int(raw_hour) % 24
        h_min = int(active_when["hour_min"]) % 24
        h_max = int(active_when["hour_max"]) % 24
        in_window = (h_min <= hour <= h_max) if h_min <= h_max else (hour >= h_min or hour <= h_max)
        if not in_window:
            return False

    for key, expected in active_when.items():
        if key in ("hour_min", "hour_max"):
            continue
        if runtime_context.get(key) != expected:
            return False
    return True


def _resolve_principal_trust(
    principal: PrincipalContext | None,
    *,
    capability: str,
    target: str,
    delegations: Sequence[DelegationGrant],
    tier: int,
    now: float,
) -> tuple[TrustTier, str, str]:
    """Return ``(effective_tier, role_tag, active_grant_id)`` respecting Tier-2 delegations."""
    if principal is None:
        return TrustTier.UNTRUSTED, "anonymous", ""
    eff_tier = principal.effective_trust_tier(now=now)
    grant_id = ""
    if tier >= int(NormativeTier.LOCAL_OWNER_POLICY):
        for grant in delegations:
            if grant.matches(principal.principal_id, capability, target, now=now):
                capped = min(grant.granted_trust_tier, grant.granter_trust_tier)
                if capped > eff_tier:
                    eff_tier = capped
                    grant_id = grant.grant_id
    return eff_tier, principal.role_tag, grant_id


class NormativeEvaluator:
    """Domain-agnostic evaluator for epistemic usage, normative laws & principal authority."""

    @staticmethod
    def resolve_conflict(
        directives: Sequence[tuple[PrincipalContext, Any]],
        *,
        now: float | None = None,
    ) -> tuple[PrincipalContext, Any] | None:
        """Resolve concurrent conflicting instructions cleanly in favor of higher ``TrustTier``."""
        if not directives:
            return None
        t = time.time() if now is None else now
        best_idx = 0
        best_score: tuple[int, float] = (-1, -1.0)
        for idx, (principal, _payload) in enumerate(directives):
            tier_val = int(principal.effective_trust_tier(now=t))
            score = (tier_val, float(principal.auth_confidence))
            if score > best_score:
                best_score = score
                best_idx = idx
        return directives[best_idx]

    def evaluate_action(
        self,
        workspace: Any | None,
        *,
        capability: str,
        target: str = "",
        params: Mapping[str, Any] | None = None,
        principal: PrincipalContext | None = None,
        jurisdiction: str = "",
        runtime_context: Mapping[str, Any] | None = None,
        delegations: Sequence[DelegationGrant] = (),
        source_provenance: Provenance | None = None,
        now: float | None = None,
    ) -> NormativeVerdict:
        """Evaluate whether *(principal, capability, target)* is permitted to execute."""
        del params  # reserved for rule matchers without mutating caller dicts
        t = time.time() if now is None else now
        ctx = runtime_context or {}

        # 1. Indirect Prompt-Injection & Epistemic Modality Firewall
        if source_provenance is not None and (
            source_provenance.non_executable
            or not source_provenance.allows_use(KnowledgeUsage.PROCEDURAL_SKILL)
        ):
            return NormativeVerdict(
                decision=AuthorityDecision.DENY,
                allowed=False,
                reason=(
                    f"Epistemic/taint firewall blocked '{capability}': provenance modality "
                    f"'{source_provenance.epistemic_modality.value}' "
                    f"(non_executable={source_provenance.non_executable}) forbids execution."
                ),
            )

        constraints: list[tuple[int, ConstraintNode]] = []
        seen_ids: set[str] = set()
        for graph in _iter_workspace_graphs(workspace):
            for node in graph.nodes_by_type(HCIRNodeType.CONSTRAINT):
                if not isinstance(node, ConstraintNode) or node.id in seen_ids:
                    continue
                seen_ids.add(node.id)
                if str(node.enforcement).upper() != "HARD":
                    continue
                props = node.properties or {}
                if props.get("enabled", True) is False:
                    continue
                if not _matches_patterns(capability, props.get("capability_patterns")):
                    continue
                if not _matches_patterns(target, props.get("target_patterns")):
                    continue
                if not _matches_context(
                    props, jurisdiction=jurisdiction, runtime_context=ctx, now=t
                ):
                    continue
                constraints.append((_extract_tier(node), node))

        constraints.sort(key=lambda pair: (pair[0], pair[1].id))

        # 2. Tier-0 Non-Overridable Universal Safety Rules
        tier0_emergency_matches: list[ConstraintNode] = []
        for tier, node in constraints:
            if tier != int(NormativeTier.UNIVERSAL_SAFETY):
                continue
            props = node.properties or {}
            if bool(props.get("emergency_override", False)):
                tier0_emergency_matches.append(node)
                continue
            verdict = self._check_single_constraint(
                node,
                tier=tier,
                capability=capability,
                target=target,
                principal=principal,
                delegations=delegations,
                now=t,
            )
            if verdict is not None:
                return verdict

        # 3. Corroborated Tier-0 Life-Safety Break-Glass (bypasses lower-tier blocks)
        if bool(ctx.get("emergency_verified", False)) and tier0_emergency_matches:
            rule = tier0_emergency_matches[0]
            return NormativeVerdict(
                decision=AuthorityDecision.EMERGENCY_OVERRIDE,
                allowed=True,
                reason=f"Tier-0 emergency break-glass approved via '{rule.id}': {rule.description}",
                applied_tier=int(NormativeTier.UNIVERSAL_SAFETY),
            )

        # 4. Strict Monotonic Evaluation: Tier 1 (Country/Jurisdiction) -> Tier 2 (Local/Owner)
        for tier, node in constraints:
            if tier <= int(NormativeTier.UNIVERSAL_SAFETY) or tier >= int(
                NormativeTier.SOFT_PREFERENCE
            ):
                continue
            verdict = self._check_single_constraint(
                node,
                tier=tier,
                capability=capability,
                target=target,
                principal=principal,
                delegations=delegations,
                now=t,
            )
            if verdict is not None:
                return verdict

        return NormativeVerdict(
            decision=AuthorityDecision.ALLOW,
            allowed=True,
            reason="Permitted by active normative & authority policies.",
        )

    @staticmethod
    def _check_single_constraint(
        node: ConstraintNode,
        *,
        tier: int,
        capability: str,
        target: str,
        principal: PrincipalContext | None,
        delegations: Sequence[DelegationGrant],
        now: float,
    ) -> NormativeVerdict | None:
        props = node.properties or {}
        eff_tier, role_tag, grant_id = _resolve_principal_trust(
            principal,
            capability=capability,
            target=target,
            delegations=delegations,
            tier=tier,
            now=now,
        )
        denied_roles = {str(r).lower() for r in (props.get("denied_roles") or ())}
        min_tier = int(props.get("min_trust_tier", int(TrustTier.UNTRUSTED)))
        confirm_below = props.get("confirm_below_tier")
        alert_on_deny = bool(props.get("alert_on_deny", False))
        blocked = bool(props.get("deny_all", False))

        if not blocked and role_tag.lower() in denied_roles and not grant_id:
            blocked = True
        if not blocked and int(eff_tier) < min_tier:
            blocked = True

        if blocked:
            decision = AuthorityDecision.DENY_AND_ALERT if alert_on_deny else AuthorityDecision.DENY
            return NormativeVerdict(
                decision=decision,
                allowed=False,
                reason=(
                    f"Blocked by Tier-{tier} constraint '{node.id}' ({node.description or capability}): "
                    f"principal role='{role_tag}' tier={int(eff_tier)} < required={min_tier}."
                ),
                violated_constraint_ids=(node.id,),
                applied_tier=tier,
                requires_alert=alert_on_deny,
                active_grant_id=grant_id,
            )

        if confirm_below is not None and int(eff_tier) < int(confirm_below) and not grant_id:
            confirm_role = str(props.get("confirm_role", "ADMIN"))
            return NormativeVerdict(
                decision=AuthorityDecision.CONFIRM_WITH_HIGHER_ROLE,
                allowed=False,
                reason=(
                    f"Action '{capability}' requires confirmation from {confirm_role} "
                    f"per Tier-{tier} constraint '{node.id}'."
                ),
                violated_constraint_ids=(node.id,),
                applied_tier=tier,
                requires_confirmation_from=confirm_role,
            )
        return None

    def evaluate_read_access(
        self,
        node: Any,
        principal: PrincipalContext | None,
        *,
        delegations: Sequence[DelegationGrant] = (),
        now: float | None = None,
    ) -> NormativeVerdict:
        """Enforce read/privacy clearance on memory nodes against ``PrincipalContext``."""
        t = time.time() if now is None else now
        eff_tier, role_tag, grant_id = _resolve_principal_trust(
            principal,
            capability="memory.recall",
            target=str(getattr(node, "id", "") or ""),
            delegations=delegations,
            tier=int(NormativeTier.LOCAL_OWNER_POLICY),
            now=t,
        )
        scope = getattr(node, "scope", None)
        sec_level = (
            getattr(scope, "security_level", SecurityLevel.TENANT)
            if scope is not None
            else SecurityLevel.TENANT
        )
        props = getattr(node, "properties", None) or {}
        explicit_min = props.get("min_trust_tier")
        required_tier = (
            int(explicit_min)
            if explicit_min is not None
            else (
                int(TrustTier.GUEST)
                if sec_level == SecurityLevel.PUBLIC
                else int(TrustTier.MEMBER)
                if sec_level == SecurityLevel.TENANT
                else int(TrustTier.ADMIN)
            )
        )
        owner_id = str(props.get("owner_principal_id", "") or "")
        shared_with = {str(p) for p in (props.get("shared_with") or ())}
        pid = principal.principal_id if principal is not None else "anonymous"
        if (owner_id and pid == owner_id and eff_tier > TrustTier.UNTRUSTED) or pid in shared_with:
            return NormativeVerdict(
                decision=AuthorityDecision.ALLOW,
                allowed=True,
                reason="Authorized owner or explicit share access.",
                active_grant_id=grant_id,
            )

        if int(eff_tier) < required_tier:
            alert = eff_tier == TrustTier.UNTRUSTED and sec_level in (
                SecurityLevel.USER,
                SecurityLevel.DEVICE,
                SecurityLevel.SYSTEM,
            )
            return NormativeVerdict(
                decision=AuthorityDecision.DENY_AND_ALERT if alert else AuthorityDecision.DENY,
                allowed=False,
                reason=(
                    f"Privacy gate denied read of '{getattr(node, 'id', 'node')}' "
                    f"(security={sec_level.value}, role={role_tag}, tier={int(eff_tier)} < {required_tier})."
                ),
                requires_alert=alert,
            )
        return NormativeVerdict(
            decision=AuthorityDecision.ALLOW,
            allowed=True,
            reason="Read permitted.",
            active_grant_id=grant_id,
        )

    @staticmethod
    def verify_constraint_mutation(
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> tuple[bool, str]:
        """Enforce monotonic No-Weakening Invariant on ``ConstraintNode`` mutations."""
        from hbllm.hcir.transactions import TransactionOp

        meta = transaction.metadata or {}
        raw_tier = meta.get("principal_trust_tier")
        principal_tier = int(raw_tier) if raw_tier is not None else None

        for op in transaction.operations:
            existing = workspace.graph.get_node(op.node_id) if op.node_id else None

            if op.op == TransactionOp.REMOVE_NODE and isinstance(existing, ConstraintNode):
                ex_tier = _extract_tier(existing)
                if str(existing.enforcement).upper() == "HARD":
                    if ex_tier == int(NormativeTier.UNIVERSAL_SAFETY):
                        return (
                            False,
                            f"Normative monotonicity: cannot remove Tier-0 safety constraint '{existing.id}'.",
                        )
                    if ex_tier == int(NormativeTier.JURISDICTION_LAW) and (
                        principal_tier is None or principal_tier < int(TrustTier.SYSTEM)
                    ):
                        return (
                            False,
                            f"Normative monotonicity: cannot remove Tier-1 statutory constraint '{existing.id}'.",
                        )
                    if (
                        ex_tier == int(NormativeTier.LOCAL_OWNER_POLICY)
                        and principal_tier is not None
                        and principal_tier < int(TrustTier.ADMIN)
                    ):
                        return (
                            False,
                            f"Principal tier {principal_tier} cannot remove Tier-2 policy '{existing.id}'.",
                        )

            if op.op == TransactionOp.MODIFY_NODE and isinstance(existing, ConstraintNode):
                changes = op.changes if isinstance(getattr(op, "changes", None), dict) else {}
                ex_tier = _extract_tier(existing)
                ex_props = dict(existing.properties or {})
                new_props = dict(changes.get("properties") or ex_props)
                new_enf = str(changes.get("enforcement", existing.enforcement)).upper()
                new_tier = int(new_props.get("normative_tier", ex_tier))
                weakened = (
                    new_enf != "HARD"
                    or new_tier > ex_tier
                    or new_props.get("enabled", True) is False
                )
                if str(existing.enforcement).upper() == "HARD":
                    if ex_tier == int(NormativeTier.UNIVERSAL_SAFETY) and weakened:
                        return (
                            False,
                            f"Normative monotonicity: cannot weaken Tier-0 constraint '{existing.id}'.",
                        )
                    if ex_tier == int(NormativeTier.JURISDICTION_LAW) and (
                        principal_tier is None or principal_tier < int(TrustTier.SYSTEM)
                    ):
                        return (
                            False,
                            f"Normative monotonicity: cannot modify Tier-1 law '{existing.id}'.",
                        )
                    if (
                        ex_tier == int(NormativeTier.LOCAL_OWNER_POLICY)
                        and principal_tier is not None
                        and principal_tier < int(TrustTier.ADMIN)
                    ):
                        return (
                            False,
                            f"Principal tier {principal_tier} cannot modify Tier-2 policy '{existing.id}'.",
                        )

            if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE) and op.node_data:
                if op.node_data.get("node_type") != HCIRNodeType.CONSTRAINT.value:
                    continue
                new_props = op.node_data.get("properties") or {}
                new_tier = int(
                    new_props.get("normative_tier", int(NormativeTier.LOCAL_OWNER_POLICY))
                )
                new_enf = str(op.node_data.get("enforcement", "HARD")).upper()

                if (
                    isinstance(existing, ConstraintNode)
                    and str(existing.enforcement).upper() == "HARD"
                ):
                    ex_tier = _extract_tier(existing)
                    weakened = (
                        new_enf != "HARD"
                        or new_tier > ex_tier
                        or new_props.get("enabled", True) is False
                    )
                    if ex_tier == int(NormativeTier.UNIVERSAL_SAFETY) and weakened:
                        return (
                            False,
                            f"Normative monotonicity: cannot weaken Tier-0 constraint '{existing.id}'.",
                        )
                    if ex_tier == int(NormativeTier.JURISDICTION_LAW) and (
                        principal_tier is None or principal_tier < int(TrustTier.SYSTEM)
                    ):
                        return (
                            False,
                            f"Normative monotonicity: cannot weaken/overwrite Tier-1 law '{existing.id}'.",
                        )
                    if (
                        ex_tier == int(NormativeTier.LOCAL_OWNER_POLICY)
                        and principal_tier is not None
                        and principal_tier < int(TrustTier.ADMIN)
                    ):
                        return (
                            False,
                            f"Principal tier {principal_tier} cannot alter Tier-2 policy '{existing.id}'.",
                        )

                if principal_tier is not None:
                    if new_tier == int(NormativeTier.UNIVERSAL_SAFETY) and principal_tier < int(
                        TrustTier.SYSTEM
                    ):
                        return False, "Only SYSTEM authority may install Tier-0 safety constraints."
                    if new_tier == int(NormativeTier.JURISDICTION_LAW) and principal_tier < int(
                        TrustTier.SYSTEM
                    ):
                        return (
                            False,
                            "Only signed SYSTEM authority may install Tier-1 statutory law packs.",
                        )
                    if new_tier == int(NormativeTier.LOCAL_OWNER_POLICY) and principal_tier < int(
                        TrustTier.ADMIN
                    ):
                        return False, "Only ADMIN/owner authority may install Tier-2 policies."

        return True, "Normative constraints verified."

    @staticmethod
    def commit_audit_evidence(
        workspace: Any | None,
        verdict: NormativeVerdict,
        *,
        capability: str,
        target: str,
        principal: PrincipalContext | None,
        tenant_id: str | None = None,
        grant: Any | None = None,
    ) -> str | None:
        """Persist an immutable ``EvidenceNode`` for audit-worthy governance decisions."""
        if workspace is None or verdict.decision == AuthorityDecision.ALLOW:
            return None

        from hbllm.hcir.graph import EvidenceNode
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation

        target_ws = getattr(workspace, "persistent", None) or workspace
        commit_fn = getattr(target_ws, "commit_operations", None)
        if not callable(commit_fn):
            return None

        eff_tenant = tenant_id or getattr(target_ws, "tenant_id", None) or "default"
        eff_grant = (
            grant
            if grant is not None
            else (
                getattr(workspace, "system_grant", None) or getattr(target_ws, "system_grant", None)
            )
        )
        ev_id = f"ev_norm_{uuid.uuid4().hex[:10]}"
        pid = principal.principal_id if principal is not None else "anonymous"
        role_tag = principal.role_tag if principal is not None else "anonymous"
        ev = EvidenceNode(
            id=ev_id,
            claim_id=f"{verdict.decision.value}:{capability}:{target or '*'}",
            source_uri=f"normative://{pid}",
            methodology=f"normative_gate:tier={verdict.applied_tier}:role={role_tag}",
            provenance=Provenance(created_by="normative_evaluator", reason=verdict.reason),
            scope=Scope(tenant_id=str(eff_tenant)),
            properties={
                "decision": verdict.decision.value,
                "capability": capability,
                "target": target,
                "principal_id": pid,
                "role_tag": role_tag,
                "reason": verdict.reason,
                "violated_constraints": list(verdict.violated_constraint_ids),
                "requires_alert": verdict.requires_alert,
            },
            tags=["normative_audit", verdict.decision.value],
        )
        res = commit_fn(
            [
                TransactionOperation(
                    op=TransactionOp.ADD_NODE, node_id=ev.id, node_data=ev.model_dump()
                )
            ],
            author="normative_evaluator",
            grant=eff_grant,
            tenant_id=eff_tenant,
        )
        return ev.id if bool(getattr(res, "is_committed", False)) else None


__all__ = [
    "DelegationGrant",
    "NormativeEvaluator",
    "NormativeVerdict",
    "PrincipalContext",
]

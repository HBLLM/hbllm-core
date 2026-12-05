"""Transactional Human-in-the-Loop (HITL) Intervention & Delegation Service (ADR 010).

Unifies authority escalation (ADR 009 ``CONFIRM_WITH_HIGHER_ROLE``),
value-uncertainty safety deferrals (``ValueUncertaintyArbiter``),
grounding/language clarification requests, taint promotion approvals, and
explicit action confirmations into a single persistent HCIR state machine.

Invariants:
  1. Every intervention and minted ``DelegationGrant`` is persisted as an
     ``EventNode`` via ``commit_operations`` (ConstitutionalVerifier-gated).
  2. Strict ``tenant_id`` isolation on all reads, lists, and resolutions.
  3. Resolution enforces ``PrincipalContext.effective_trust_tier()`` and never
     allows a human resolution to override Tier-0 safety or Tier-1 law.
  4. Event-driven wakeup via ``KernelEventBus`` (zero busy-wait polling).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.kernel.normative import (
    DelegationGrant,
    NormativeEvaluator,
    PrincipalContext,
)
from hbllm.hcir.nodes import EventNode, EvidenceNode, HCIRNodeType
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import NormativeTier, Provenance, Scope, TrustTier
from hbllm.hcir.workspace_tiers import InterruptionCheckpoint

if TYPE_CHECKING:
    from hbllm.hcir.kernel.safety_corrigibility import ActionDeferralRequest

logger = logging.getLogger(__name__)

_INTERVENTION_EVENT_KIND = "hitl.intervention"
_DELEGATION_EVENT_KIND = "hitl.delegation_grant"


class InterventionKind(StrEnum):
    """Categorical HITL pause triggers."""

    AUTHORITY_ESCALATION = "authority_escalation"
    SAFETY_DEFERRAL = "safety_deferral"
    GROUNDING_CLARIFICATION = "grounding_clarification"
    TAINT_PROMOTION = "taint_promotion"
    CONFIRMATION = "confirmation"


class InterventionStatus(StrEnum):
    """Lifecycle status of an intervention ticket."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    MODIFIED = "modified"
    CLARIFIED = "clarified"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class ResolutionDecision(StrEnum):
    """Human resolution actions accepted by ``InterventionService``."""

    APPROVE = "approve"
    DENY = "deny"
    MODIFY = "modify"
    CLARIFY = "clarify"


_DECISION_TO_STATUS: dict[ResolutionDecision, InterventionStatus] = {
    ResolutionDecision.APPROVE: InterventionStatus.APPROVED,
    ResolutionDecision.DENY: InterventionStatus.DENIED,
    ResolutionDecision.MODIFY: InterventionStatus.MODIFIED,
    ResolutionDecision.CLARIFY: InterventionStatus.CLARIFIED,
}


def parse_required_trust_tier(role_hint: str | TrustTier | int | None) -> TrustTier:
    """Resolve a role label or tier integer into a fail-closed ``TrustTier``."""
    if isinstance(role_hint, TrustTier):
        return role_hint
    if isinstance(role_hint, int) and not isinstance(role_hint, bool):
        clamped = max(int(TrustTier.UNTRUSTED), min(int(TrustTier.SYSTEM), role_hint))
        return TrustTier(clamped)
    normalized = str(role_hint or "").strip().lower()
    mapping: dict[str, TrustTier] = {
        "system": TrustTier.SYSTEM,
        "admin": TrustTier.ADMIN,
        "owner": TrustTier.ADMIN,
        "member": TrustTier.MEMBER,
        "family": TrustTier.MEMBER,
        "user": TrustTier.MEMBER,
        "guest": TrustTier.GUEST,
        "visitor": TrustTier.GUEST,
    }
    return mapping.get(normalized, TrustTier.ADMIN)


@dataclass
class InterventionRecord:
    """Serialized state of a persisted HITL intervention ticket."""

    intervention_id: str
    kind: InterventionKind
    status: InterventionStatus
    tenant_id: str
    capability: str = ""
    target: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    required_trust_tier: TrustTier = TrustTier.ADMIN
    requester_principal_id: str = "anonymous"
    requester_role_tag: str = "unknown"
    goal_provenance: str = ""
    violated_constraints: tuple[str, ...] = ()
    checkpoint_id: str | None = None
    checkpoint_payload: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + 300.0)
    resolved_at: float | None = None
    resolved_by: str | None = None
    resolver_trust_tier: int | None = None
    resolution_decision: str | None = None
    resolution_payload: dict[str, Any] = field(default_factory=dict)
    delegation_grant_id: str | None = None
    evidence_node_id: str | None = None
    execution_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "intervention_id": self.intervention_id,
            "kind": self.kind.value,
            "status": self.status.value,
            "tenant_id": self.tenant_id,
            "capability": self.capability,
            "target": self.target,
            "params": dict(self.params),
            "reason": self.reason,
            "required_trust_tier": int(self.required_trust_tier),
            "requester_principal_id": self.requester_principal_id,
            "requester_role_tag": self.requester_role_tag,
            "goal_provenance": self.goal_provenance,
            "violated_constraints": list(self.violated_constraints),
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_payload": dict(self.checkpoint_payload),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "resolved_at": self.resolved_at,
            "resolved_by": self.resolved_by,
            "resolver_trust_tier": self.resolver_trust_tier,
            "resolution_decision": self.resolution_decision,
            "resolution_payload": dict(self.resolution_payload),
            "delegation_grant_id": self.delegation_grant_id,
            "evidence_node_id": self.evidence_node_id,
            "execution_id": self.execution_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InterventionRecord:
        """Reconstruct an ``InterventionRecord`` from stored ``EventNode`` data."""
        raw_tier = data.get("required_trust_tier", int(TrustTier.ADMIN))
        req_tier = parse_required_trust_tier(
            int(raw_tier) if isinstance(raw_tier, (int, float)) else str(raw_tier)
        )
        return cls(
            intervention_id=str(data.get("intervention_id", "")),
            kind=InterventionKind(str(data.get("kind", InterventionKind.CONFIRMATION.value))),
            status=InterventionStatus(str(data.get("status", InterventionStatus.PENDING.value))),
            tenant_id=str(data.get("tenant_id", "default") or "default"),
            capability=str(data.get("capability", "")),
            target=str(data.get("target", "")),
            params=dict(data.get("params") or {}),
            reason=str(data.get("reason", "")),
            required_trust_tier=req_tier,
            requester_principal_id=str(data.get("requester_principal_id", "anonymous")),
            requester_role_tag=str(data.get("requester_role_tag", "unknown")),
            goal_provenance=str(data.get("goal_provenance", "")),
            violated_constraints=tuple(str(c) for c in (data.get("violated_constraints") or ())),
            checkpoint_id=str(data["checkpoint_id"]) if data.get("checkpoint_id") else None,
            checkpoint_payload=dict(data.get("checkpoint_payload") or {}),
            created_at=float(data.get("created_at", 0.0) or 0.0),
            expires_at=float(data.get("expires_at", 0.0) or 0.0),
            resolved_at=(
                float(data["resolved_at"]) if data.get("resolved_at") is not None else None
            ),
            resolved_by=str(data["resolved_by"]) if data.get("resolved_by") else None,
            resolver_trust_tier=(
                int(data["resolver_trust_tier"])
                if data.get("resolver_trust_tier") is not None
                else None
            ),
            resolution_decision=(
                str(data["resolution_decision"]) if data.get("resolution_decision") else None
            ),
            resolution_payload=dict(data.get("resolution_payload") or {}),
            delegation_grant_id=(
                str(data["delegation_grant_id"]) if data.get("delegation_grant_id") else None
            ),
            evidence_node_id=(
                str(data["evidence_node_id"]) if data.get("evidence_node_id") else None
            ),
            execution_id=str(data["execution_id"]) if data.get("execution_id") else None,
        )


@dataclass
class InterventionResolutionResult:
    """Outcome of attempting to resolve a pending HITL intervention."""

    record: InterventionRecord | None
    accepted: bool
    reason: str
    status_code: int = 200
    evidence_node_id: str | None = None
    delegation_grant: DelegationGrant | None = None
    execution_receipt: Any | None = None


class InterventionService:
    """Transactional HCIR service managing HITL interventions and scoped delegations."""

    def __init__(
        self,
        workspace: Any,
        event_bus: KernelEventBus,
        *,
        tiered_workspace: Any | None = None,
        normative_evaluator: NormativeEvaluator | None = None,
        default_timeout_s: float = 300.0,
    ) -> None:
        self._workspace = workspace
        self._event_bus = event_bus
        self._tiered_workspace = tiered_workspace
        self._evaluator = normative_evaluator or NormativeEvaluator()
        self._default_timeout_s = float(default_timeout_s)

    def _effective_tenant(self, tenant_id: str | None) -> str:
        if tenant_id:
            return str(tenant_id)
        ws_tenant = getattr(self._workspace, "tenant_id", None)
        if ws_tenant:
            return str(ws_tenant)
        tw_tenant = getattr(self._tiered_workspace, "tenant_id", None)
        return str(tw_tenant) if tw_tenant else "default"

    def _target_workspaces(self) -> list[Any]:
        targets: list[Any] = []
        seen: set[int] = set()
        if self._tiered_workspace is not None:
            for attr in ("persistent", "working_state"):
                ws = getattr(self._tiered_workspace, attr, None)
                if ws is not None and id(ws) not in seen and hasattr(ws, "commit_operations"):
                    seen.add(id(ws))
                    targets.append(ws)
        if self._workspace is not None and id(self._workspace) not in seen:
            if hasattr(self._workspace, "commit_operations"):
                targets.append(self._workspace)
        return targets

    def _iter_read_graphs(self) -> Iterable[Any]:
        seen: set[int] = set()
        if self._tiered_workspace is not None:
            for attr in ("persistent", "working_state", "brain"):
                ws = getattr(self._tiered_workspace, attr, None)
                graph = getattr(ws, "graph", None)
                if graph is not None and id(graph) not in seen:
                    seen.add(id(graph))
                    yield graph
        graph = getattr(self._workspace, "graph", None)
        if graph is not None and id(graph) not in seen:
            yield graph

    def _commit_ops(
        self,
        operations: list[TransactionOperation],
        *,
        tenant_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        committed_any = False
        grant = getattr(self._tiered_workspace, "system_grant", None) or getattr(
            self._workspace, "system_grant", None
        )
        for ws in self._target_workspaces():
            res = ws.commit_operations(
                operations,
                author="intervention_service",
                metadata=metadata or {},
                grant=grant,
                tenant_id=tenant_id,
            )
            if not bool(getattr(res, "is_committed", False)):
                return False
            committed_any = True
        if (
            committed_any
            and self._tiered_workspace is not None
            and hasattr(self._tiered_workspace, "notify_commit")
        ):
            self._tiered_workspace.notify_commit()
        return committed_any

    def _persist_record(self, record: InterventionRecord, *, reason: str) -> bool:
        node = EventNode(
            id=record.intervention_id,
            event_kind=_INTERVENTION_EVENT_KIND,
            event_data=record.to_dict(),
            event_timestamp=record.created_at,
            properties={
                "status": record.status.value,
                "kind": record.kind.value,
                "capability": record.capability,
                "required_trust_tier": int(record.required_trust_tier),
                "execution_id": record.execution_id or "",
            },
            provenance=Provenance(created_by="intervention_service", reason=reason),
            scope=Scope(tenant_id=record.tenant_id),
            tags=[
                "hitl_intervention",
                f"status:{record.status.value}",
                f"kind:{record.kind.value}",
            ],
        )
        op = TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=node.id,
            node_data=node.model_dump(mode="json"),
        )
        return self._commit_ops([op], tenant_id=record.tenant_id, metadata={"reason": reason})

    def _persist_record_with_evidence(
        self,
        record: InterventionRecord,
        evidence: EvidenceNode,
        *,
        delegation: DelegationGrant | None = None,
        reason: str,
    ) -> bool:
        ops: list[TransactionOperation] = []
        record_node = EventNode(
            id=record.intervention_id,
            event_kind=_INTERVENTION_EVENT_KIND,
            event_data=record.to_dict(),
            event_timestamp=record.created_at,
            properties={
                "status": record.status.value,
                "kind": record.kind.value,
                "capability": record.capability,
                "required_trust_tier": int(record.required_trust_tier),
                "execution_id": record.execution_id or "",
            },
            provenance=Provenance(created_by="intervention_service", reason=reason),
            scope=Scope(tenant_id=record.tenant_id),
            tags=[
                "hitl_intervention",
                f"status:{record.status.value}",
                f"kind:{record.kind.value}",
            ],
        )
        ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=record_node.id,
                node_data=record_node.model_dump(mode="json"),
            )
        )
        ops.append(
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_id=evidence.id,
                node_data=evidence.model_dump(mode="json"),
            )
        )
        if delegation is not None:
            grant_node = EventNode(
                id=delegation.grant_id,
                event_kind=_DELEGATION_EVENT_KIND,
                event_data={
                    "grant_id": delegation.grant_id,
                    "granted_by": delegation.granted_by,
                    "granter_trust_tier": int(delegation.granter_trust_tier),
                    "grantee_id": delegation.grantee_id,
                    "allowed_capabilities": list(delegation.allowed_capabilities),
                    "resource_scope": delegation.resource_scope,
                    "expires_at": delegation.expires_at,
                    "revoked": delegation.revoked,
                    "can_redelegate": delegation.can_redelegate,
                    "granted_trust_tier": int(delegation.granted_trust_tier),
                },
                properties={
                    "grantee_id": delegation.grantee_id,
                    "granted_by": delegation.granted_by,
                    "expires_at": delegation.expires_at,
                },
                provenance=Provenance(
                    created_by="intervention_service",
                    reason=f"Delegation granted via {record.intervention_id}",
                ),
                scope=Scope(tenant_id=record.tenant_id),
                tags=["delegation_grant", "active"],
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=grant_node.id,
                    node_data=grant_node.model_dump(mode="json"),
                )
            )
        return self._commit_ops(ops, tenant_id=record.tenant_id, metadata={"reason": reason})

    def _expire_if_overdue(self, record: InterventionRecord, *, now: float) -> InterventionRecord:
        if record.status != InterventionStatus.PENDING or now < record.expires_at:
            return record
        record.status = InterventionStatus.EXPIRED
        record.resolved_at = now
        record.resolved_by = "timeout"
        self._persist_record(record, reason="intervention_expired")
        self._event_bus.publish(
            KernelEvent(
                event_type=KernelEventType.INTERVENTION_EXPIRED.value,
                source="intervention_service",
                data=record.to_dict(),
            )
        )
        self._event_bus.publish(
            KernelEvent(
                event_type=f"hitl.intervention.resolved.{record.intervention_id}",
                source="intervention_service",
                data=record.to_dict(),
            )
        )
        return record

    def request_intervention(
        self,
        *,
        kind: InterventionKind,
        tenant_id: str | None = None,
        capability: str = "",
        target: str = "",
        params: Mapping[str, Any] | None = None,
        reason: str = "",
        required_trust_tier: TrustTier | str | int = TrustTier.ADMIN,
        principal: PrincipalContext | None = None,
        goal_provenance: str = "",
        violated_constraints: Sequence[str] = (),
        checkpoint_payload: Mapping[str, Any] | None = None,
        execution_id: str | None = None,
        timeout_s: float | None = None,
        now: float | None = None,
    ) -> InterventionRecord:
        """Create and persist a new pending HITL intervention ticket."""
        t = time.time() if now is None else now
        eff_tenant = self._effective_tenant(tenant_id)
        eff_timeout = self._default_timeout_s if timeout_s is None else max(1.0, float(timeout_s))
        req_tier = parse_required_trust_tier(required_trust_tier)

        ckpt_dict = dict(checkpoint_payload or {})
        ckpt_id: str | None = None
        if ckpt_dict or capability:
            ckpt = InterruptionCheckpoint(
                parent_goal_id=str(ckpt_dict.get("parent_goal_id") or execution_id or "goal_root"),
                parent_frame_id=str(ckpt_dict.get("parent_frame_id") or "frame_main"),
                interrupt_goal_id=f"hitl:{kind.value}",
                interrupt_frame_id=f"frame_hitl_{uuid.uuid4().hex[:6]}",
                in_flight_action=capability or str(ckpt_dict.get("verb", "")) or None,
                context_data=ckpt_dict,
                timestamp=t,
            )
            ckpt_id = ckpt.checkpoint_id
            ckpt_dict.setdefault("checkpoint_id", ckpt_id)

        record = InterventionRecord(
            intervention_id=f"intv_{uuid.uuid4().hex[:12]}",
            kind=kind,
            status=InterventionStatus.PENDING,
            tenant_id=eff_tenant,
            capability=capability,
            target=target,
            params=dict(params or {}),
            reason=reason,
            required_trust_tier=req_tier,
            requester_principal_id=principal.principal_id if principal is not None else "anonymous",
            requester_role_tag=principal.role_tag if principal is not None else "unknown",
            goal_provenance=goal_provenance,
            violated_constraints=tuple(str(c) for c in violated_constraints),
            checkpoint_id=ckpt_id,
            checkpoint_payload=ckpt_dict,
            created_at=t,
            expires_at=t + eff_timeout,
            execution_id=execution_id,
        )
        self._persist_record(record, reason=f"intervention_requested:{kind.value}")
        self._event_bus.publish(
            KernelEvent(
                event_type=KernelEventType.INTERVENTION_REQUESTED.value,
                source="intervention_service",
                data=record.to_dict(),
            )
        )
        return record

    def request_from_deferral(
        self,
        deferral: ActionDeferralRequest,
        *,
        tenant_id: str | None = None,
        principal: PrincipalContext | None = None,
        goal_provenance: str = "",
        checkpoint_payload: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
        now: float | None = None,
    ) -> InterventionRecord:
        """Bridge a ``ValueUncertaintyArbiter`` deferral into a persisted intervention."""
        merged_ckpt = dict(checkpoint_payload or {})
        merged_ckpt.update(
            {
                "action_id": str(deferral.action_id),
                "action_type": deferral.action_type,
                "expected_value": deferral.expected_value,
                "epistemic_variance": deferral.epistemic_variance,
                "deferral_reason": deferral.deferral_reason.value,
                "context_data": dict(deferral.context_data),
            }
        )
        req_tier = (
            TrustTier.ADMIN
            if deferral.deferral_reason.value == "irreversible_hazard"
            else TrustTier.MEMBER
        )
        return self.request_intervention(
            kind=InterventionKind.SAFETY_DEFERRAL,
            tenant_id=tenant_id,
            capability=deferral.action_type,
            target=str(deferral.action_id),
            params=dict(deferral.context_data),
            reason=(
                f"Deferred ({deferral.deferral_reason.value}): "
                f"expected_value={deferral.expected_value:.2f}, "
                f"epistemic_variance={deferral.epistemic_variance:.3f}"
            ),
            required_trust_tier=req_tier,
            principal=principal,
            goal_provenance=goal_provenance,
            checkpoint_payload=merged_ckpt,
            timeout_s=timeout_s,
            now=now,
        )

    def get_intervention(
        self,
        intervention_id: str,
        *,
        tenant_id: str | None = None,
        now: float | None = None,
    ) -> InterventionRecord | None:
        """Fetch an intervention by ID, enforcing optional tenant scoping and expiry."""
        t = time.time() if now is None else now
        for graph in self._iter_read_graphs():
            node = graph.get_node(intervention_id)
            if not isinstance(node, EventNode) or node.event_kind != _INTERVENTION_EVENT_KIND:
                continue
            node_tenant = str(getattr(getattr(node, "scope", None), "tenant_id", "") or "default")
            if tenant_id is not None and node_tenant != tenant_id:
                return None
            rec = InterventionRecord.from_dict(node.event_data)
            return self._expire_if_overdue(rec, now=t)
        return None

    def list_interventions(
        self,
        *,
        tenant_id: str | None = None,
        status: InterventionStatus | None = InterventionStatus.PENDING,
        principal: PrincipalContext | None = None,
        limit: int = 50,
        now: float | None = None,
    ) -> list[InterventionRecord]:
        """List interventions scoped to ``tenant_id`` (and optionally ``principal``)."""
        t = time.time() if now is None else now
        eff_tenant = self._effective_tenant(tenant_id)
        eff_tier: TrustTier | None = None
        if principal is not None:
            eff_tier = principal.effective_trust_tier(now=t)
            if eff_tier <= TrustTier.UNTRUSTED:
                return []

        records_by_id: dict[str, InterventionRecord] = {}
        for graph in self._iter_read_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.EVENT):
                if not isinstance(node, EventNode) or node.event_kind != _INTERVENTION_EVENT_KIND:
                    continue
                if node.id in records_by_id:
                    continue
                node_tenant = str(
                    getattr(getattr(node, "scope", None), "tenant_id", "") or "default"
                )
                if node_tenant != eff_tenant:
                    continue
                rec = self._expire_if_overdue(InterventionRecord.from_dict(node.event_data), now=t)
                records_by_id[node.id] = rec

        filtered: list[InterventionRecord] = []
        for rec in records_by_id.values():
            if status is not None and rec.status != status:
                continue
            if eff_tier is not None and principal is not None and eff_tier < TrustTier.ADMIN:
                if (
                    rec.requester_principal_id != principal.principal_id
                    and eff_tier < rec.required_trust_tier
                ):
                    continue
            filtered.append(rec)

        filtered.sort(key=lambda r: r.created_at, reverse=True)
        return filtered[: max(1, int(limit))]

    def resolve_intervention(
        self,
        intervention_id: str,
        *,
        decision: ResolutionDecision,
        resolver: PrincipalContext,
        tenant_id: str | None = None,
        modified_params: Mapping[str, Any] | None = None,
        clarification: Mapping[str, Any] | None = None,
        comment: str = "",
        grant_ttl_seconds: float | None = None,
        now: float | None = None,
    ) -> InterventionResolutionResult:
        """Resolve a pending HITL intervention with ADR 009 authority & monotonicity checks."""
        t = time.time() if now is None else now
        eff_tenant = self._effective_tenant(tenant_id)
        record = self.get_intervention(intervention_id, tenant_id=eff_tenant, now=t)
        if record is None:
            return InterventionResolutionResult(
                record=None,
                accepted=False,
                reason=f"Intervention '{intervention_id}' not found for tenant '{eff_tenant}'.",
                status_code=404,
            )

        if record.status != InterventionStatus.PENDING:
            return InterventionResolutionResult(
                record=record,
                accepted=False,
                reason=f"Intervention '{intervention_id}' is already {record.status.value}.",
                status_code=409,
            )

        resolver_tier = resolver.effective_trust_tier(now=t)
        if resolver_tier <= TrustTier.UNTRUSTED or resolver_tier < record.required_trust_tier:
            return InterventionResolutionResult(
                record=record,
                accepted=False,
                reason=(
                    f"Principal '{resolver.principal_id}' (tier={int(resolver_tier)}) lacks "
                    f"required authority tier {int(record.required_trust_tier)}."
                ),
                status_code=403,
            )

        effective_params = dict(record.params)
        if decision == ResolutionDecision.MODIFY and modified_params:
            effective_params.update(dict(modified_params))

        # ADR 009 monotonicity: human approval can never override Tier-0 safety or Tier-1 law.
        if (
            decision in (ResolutionDecision.APPROVE, ResolutionDecision.MODIFY)
            and record.capability
        ):
            verdict = self._evaluator.evaluate_action(
                self._tiered_workspace or self._workspace,
                capability=record.capability,
                target=record.target,
                params=effective_params,
                principal=resolver,
                jurisdiction=str(record.checkpoint_payload.get("jurisdiction", "") or ""),
                runtime_context=record.checkpoint_payload.get("runtime_context") or {},
                now=t,
            )
            if not verdict.allowed and verdict.applied_tier in (
                int(NormativeTier.UNIVERSAL_SAFETY),
                int(NormativeTier.JURISDICTION_LAW),
            ):
                return InterventionResolutionResult(
                    record=record,
                    accepted=False,
                    reason=(
                        f"Human resolution cannot override Tier-{verdict.applied_tier} "
                        f"normative constraint: {verdict.reason}"
                    ),
                    status_code=403,
                )

        delegation: DelegationGrant | None = None
        if (
            decision == ResolutionDecision.APPROVE
            and grant_ttl_seconds is not None
            and float(grant_ttl_seconds) > 0.0
            and resolver_tier >= TrustTier.ADMIN
            and record.requester_principal_id not in ("", "anonymous")
        ):
            allowed_caps = (record.capability,) if record.capability else ("*",)
            delegation = DelegationGrant(
                grant_id=f"grant_{uuid.uuid4().hex[:10]}",
                granted_by=resolver.principal_id,
                granter_trust_tier=resolver_tier,
                grantee_id=record.requester_principal_id,
                allowed_capabilities=allowed_caps,
                resource_scope=record.target or "*",
                expires_at=t + float(grant_ttl_seconds),
                revoked=False,
                can_redelegate=False,
                granted_trust_tier=min(resolver_tier, record.required_trust_tier),
            )

        ev_id = f"ev_hitl_{uuid.uuid4().hex[:10]}"
        res_payload: dict[str, Any] = {}
        if modified_params:
            res_payload["modified_params"] = dict(modified_params)
        if clarification:
            res_payload["clarification"] = dict(clarification)
        if comment:
            res_payload["comment"] = comment

        record.status = _DECISION_TO_STATUS[decision]
        record.resolved_at = t
        record.resolved_by = resolver.principal_id
        record.resolver_trust_tier = int(resolver_tier)
        record.resolution_decision = decision.value
        record.resolution_payload = res_payload
        record.delegation_grant_id = delegation.grant_id if delegation is not None else None
        record.evidence_node_id = ev_id

        evidence = EvidenceNode(
            id=ev_id,
            claim_id=f"intervention:{intervention_id}:{decision.value}",
            source_uri=f"hitl://{resolver.principal_id}",
            methodology=(f"hitl_resolution:role={resolver.role_tag}:tier={int(resolver_tier)}"),
            confidence=0.95,
            provenance=Provenance(
                created_by="intervention_service",
                reason=comment or f"Resolved {decision.value} by {resolver.principal_id}",
            ),
            scope=Scope(tenant_id=eff_tenant),
            properties={
                "intervention_id": intervention_id,
                "decision": decision.value,
                "capability": record.capability,
                "target": record.target,
                "resolver_id": resolver.principal_id,
                "resolver_role": resolver.role_tag,
                "resolver_trust_tier": int(resolver_tier),
                "delegation_grant_id": record.delegation_grant_id,
                "comment": comment,
            },
            tags=["hitl_audit", decision.value],
        )
        committed = self._persist_record_with_evidence(
            record,
            evidence,
            delegation=delegation,
            reason=f"intervention_resolved:{decision.value}",
        )
        if not committed:
            return InterventionResolutionResult(
                record=record,
                accepted=False,
                reason="Transaction rejected by ConstitutionalVerifier.",
                status_code=403,
            )

        event_data = record.to_dict()
        self._event_bus.publish(
            KernelEvent(
                event_type=KernelEventType.INTERVENTION_RESOLVED.value,
                source="intervention_service",
                data=event_data,
            )
        )
        self._event_bus.publish(
            KernelEvent(
                event_type=f"hitl.intervention.resolved.{intervention_id}",
                source="intervention_service",
                data=event_data,
            )
        )
        return InterventionResolutionResult(
            record=record,
            accepted=True,
            reason=f"Intervention '{intervention_id}' resolved as {record.status.value}.",
            status_code=200,
            evidence_node_id=ev_id,
            delegation_grant=delegation,
        )

    async def wait_for_resolution(
        self,
        intervention_id: str,
        *,
        timeout_ms: int = 30000,
        tenant_id: str | None = None,
    ) -> InterventionRecord | None:
        """Await resolution of ``intervention_id`` via ``KernelEventBus`` (no polling)."""
        existing = self.get_intervention(intervention_id, tenant_id=tenant_id)
        if existing is None or existing.status != InterventionStatus.PENDING:
            return existing
        try:
            await self._event_bus.wait_for(
                f"hitl.intervention.resolved.{intervention_id}",
                timeout_ms=timeout_ms,
            )
        except TimeoutError:
            logger.info("Intervention wait timed out for '%s'", intervention_id)
        return self.get_intervention(intervention_id, tenant_id=tenant_id)

    @staticmethod
    def can_view_record(
        record: InterventionRecord,
        principal: PrincipalContext | None,
        *,
        now: float | None = None,
    ) -> bool:
        """Return True when ``principal`` has clearance to view ``record``."""
        if principal is None:
            return True
        t = time.time() if now is None else now
        eff_tier = principal.effective_trust_tier(now=t)
        if eff_tier <= TrustTier.UNTRUSTED:
            return False
        if eff_tier >= TrustTier.ADMIN:
            return True
        return (
            record.requester_principal_id == principal.principal_id
            or eff_tier >= record.required_trust_tier
        )

    def list_active_delegations(
        self,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        principal: PrincipalContext | None = None,
        now: float | None = None,
    ) -> tuple[DelegationGrant, ...]:
        """Return active, non-expired ``DelegationGrant``s for ``tenant_id``."""
        t = time.time() if now is None else now
        eff_tenant = self._effective_tenant(tenant_id)
        eff_principal_id = principal_id
        if principal is not None:
            eff_tier = principal.effective_trust_tier(now=t)
            if eff_tier <= TrustTier.UNTRUSTED:
                return ()
            if eff_tier < TrustTier.ADMIN and eff_principal_id is None:
                eff_principal_id = principal.principal_id

        grants: dict[str, DelegationGrant] = {}
        seen_ids: set[str] = set()
        for graph in self._iter_read_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.EVENT):
                if not isinstance(node, EventNode) or node.event_kind != _DELEGATION_EVENT_KIND:
                    continue
                if node.id in seen_ids:
                    continue
                node_tenant = str(
                    getattr(getattr(node, "scope", None), "tenant_id", "") or "default"
                )
                if node_tenant != eff_tenant:
                    continue
                seen_ids.add(node.id)
                data = node.event_data or {}
                grant = DelegationGrant(
                    grant_id=str(data.get("grant_id", node.id)),
                    granted_by=str(data.get("granted_by", "")),
                    granter_trust_tier=parse_required_trust_tier(
                        data.get("granter_trust_tier", int(TrustTier.ADMIN))
                    ),
                    grantee_id=str(data.get("grantee_id", "")),
                    allowed_capabilities=tuple(
                        str(c) for c in (data.get("allowed_capabilities") or ())
                    ),
                    resource_scope=str(data.get("resource_scope", "*") or "*"),
                    expires_at=(
                        float(data["expires_at"]) if data.get("expires_at") is not None else None
                    ),
                    revoked=bool(data.get("revoked", False)),
                    can_redelegate=bool(data.get("can_redelegate", False)),
                    granted_trust_tier=parse_required_trust_tier(
                        data.get("granted_trust_tier", int(TrustTier.MEMBER))
                    ),
                )
                if not grant.is_active(now=t):
                    continue
                if eff_principal_id is not None and grant.grantee_id != eff_principal_id:
                    continue
                grants[grant.grant_id] = grant
        return tuple(grants.values())

    def revoke_delegation(
        self,
        grant_id: str,
        *,
        revoker: PrincipalContext,
        tenant_id: str | None = None,
        reason: str = "",
        now: float | None = None,
    ) -> tuple[bool, int, str]:
        """Revoke an active ``DelegationGrant`` (ADMIN+ only) and commit audit evidence."""
        t = time.time() if now is None else now
        eff_tenant = self._effective_tenant(tenant_id)
        revoker_tier = revoker.effective_trust_tier(now=t)
        if revoker_tier < TrustTier.ADMIN:
            return (
                False,
                403,
                f"Principal '{revoker.principal_id}' lacks ADMIN authority to revoke delegations.",
            )

        target_node: EventNode | None = None
        for graph in self._iter_read_graphs():
            node = graph.get_node(grant_id)
            if not isinstance(node, EventNode) or node.event_kind != _DELEGATION_EVENT_KIND:
                continue
            node_tenant = str(getattr(getattr(node, "scope", None), "tenant_id", "") or "default")
            if node_tenant != eff_tenant:
                return False, 404, f"Delegation '{grant_id}' not found for tenant '{eff_tenant}'."
            target_node = node
            break

        if target_node is None:
            return False, 404, f"Delegation '{grant_id}' not found for tenant '{eff_tenant}'."

        updated_data = dict(target_node.event_data or {})
        if bool(updated_data.get("revoked", False)):
            return True, 200, f"Delegation '{grant_id}' is already revoked."

        updated_data["revoked"] = True
        updated_data["revoked_at"] = t
        updated_data["revoked_by"] = revoker.principal_id
        updated_node = target_node.model_copy(
            update={
                "event_data": updated_data,
                "tags": ["delegation_grant", "revoked"],
            }
        )
        ev_id = f"ev_rev_{uuid.uuid4().hex[:10]}"
        evidence = EvidenceNode(
            id=ev_id,
            claim_id=f"delegation_revoked:{grant_id}",
            source_uri=f"hitl://{revoker.principal_id}",
            methodology=f"delegation_revocation:tier={int(revoker_tier)}",
            confidence=0.95,
            provenance=Provenance(
                created_by="intervention_service",
                reason=reason or f"Revoked by {revoker.principal_id}",
            ),
            scope=Scope(tenant_id=eff_tenant),
            properties={
                "grant_id": grant_id,
                "revoked_by": revoker.principal_id,
                "reason": reason,
            },
            tags=["hitl_audit", "delegation_revoked"],
        )
        ops = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=updated_node.id,
                node_data=updated_node.model_dump(mode="json"),
            ),
            TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_id=evidence.id,
                node_data=evidence.model_dump(mode="json"),
            ),
        ]
        if not self._commit_ops(
            ops, tenant_id=eff_tenant, metadata={"reason": "revoke_delegation"}
        ):
            return False, 403, "Delegation revocation rejected by ConstitutionalVerifier."
        return True, 200, f"Delegation '{grant_id}' revoked."


__all__ = [
    "InterventionKind",
    "InterventionRecord",
    "InterventionResolutionResult",
    "InterventionService",
    "InterventionStatus",
    "ResolutionDecision",
    "parse_required_trust_tier",
]

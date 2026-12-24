"""Pure-HCIR Layered Personalization Overlay (ADR 010 Extension).

Resolves and adapts per-principal preferences without breaking multi-tenant
isolation or ADR 009 normative precedence:

  Precedence ladder (Tier 3 soft preferences & personal fuzzy thresholds):
    Device/Session Override > User Scope (SecurityLevel.USER) >
    Tenant Default (SecurityLevel.TENANT) > Core Defaults

  All personal nodes are bounded strictly below ADR 009 Tiers 0-2
  (UNIVERSAL_SAFETY > JURISDICTION_LAW > LOCAL_OWNER_POLICY) and gated by
  ``NormativeEvaluator.evaluate_read_access``.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus
from hbllm.hcir.kernel.normative import NormativeEvaluator, PrincipalContext
from hbllm.hcir.nodes import AdaptiveMembershipNode, HCIRNodeType, SkillNode, ValueNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import (
    EpistemicModality,
    KnowledgeUsage,
    Provenance,
    Scope,
    SecurityLevel,
    TrustTier,
)

logger = logging.getLogger(__name__)

_DEFAULT_PREFERENCES: dict[str, float] = {
    "verbosity": 0.5,
    "confirmation_caution": 0.5,
    "proactivity": 0.5,
}
_SCOPE_RANK: dict[SecurityLevel, int] = {
    SecurityLevel.TENANT: 1,
    SecurityLevel.USER: 2,
    SecurityLevel.DEVICE: 3,
}
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


_RESERVED_PREFERENCE_PROPERTIES = frozenset(
    {
        "owner_principal_id",
        "scope_level",
        "updated_at",
        "min_trust_tier",
        "tenant_id",
        "security_level",
        "authority",
        "trust_tier",
        "receipt_id",
        "provenance",
    }
)


def _slug(value: str) -> str:
    raw = str(value or "")
    cleaned = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower()).strip("_") or "default"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{cleaned[:40]}_{digest}"


@dataclass
class EffectivePreference:
    """Resolved soft preference value with winning scope provenance."""

    dimension: str
    weight: float
    source_scope: str
    node_id: str | None = None
    value: Any = None
    updated_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "weight": self.weight,
            "source_scope": self.source_scope,
            "node_id": self.node_id,
            "value": self.value,
            "updated_at": self.updated_at,
        }


@dataclass
class PersonalFuzzyThreshold:
    """Resolved personal ADR 006 ``AdaptiveMembershipNode`` threshold."""

    target_id: str
    contextual_scope: str
    kernel_family: str
    learned_parameters: dict[str, float]
    sample_count: int
    version: int
    source_scope: str
    node_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "contextual_scope": self.contextual_scope,
            "kernel_family": self.kernel_family,
            "learned_parameters": dict(self.learned_parameters),
            "sample_count": self.sample_count,
            "version": self.version,
            "source_scope": self.source_scope,
            "node_id": self.node_id,
        }


@dataclass
class PersonalizationProfile:
    """Merged, read-gated personalization snapshot for a principal/device."""

    tenant_id: str
    user_id: str
    device_id: str
    preferences: dict[str, EffectivePreference] = field(default_factory=dict)
    fuzzy_thresholds: dict[str, PersonalFuzzyThreshold] = field(default_factory=dict)
    preferred_language: str | None = None
    personal_skill_ids: list[str] = field(default_factory=list)
    confirmation_caution: float = 0.5
    verbosity: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "device_id": self.device_id,
            "preferred_language": self.preferred_language,
            "confirmation_caution": self.confirmation_caution,
            "verbosity": self.verbosity,
            "personal_skill_ids": list(self.personal_skill_ids),
            "preferences": {k: v.to_dict() for k, v in self.preferences.items()},
            "fuzzy_thresholds": {k: v.to_dict() for k, v in self.fuzzy_thresholds.items()},
        }


class PersonalizationService:
    """Transactional HCIR service resolving and adapting layered user personalization."""

    def __init__(
        self,
        workspace: Any,
        *,
        tiered_workspace: Any | None = None,
        event_bus: KernelEventBus | None = None,
        normative_evaluator: NormativeEvaluator | None = None,
    ) -> None:
        self._workspace = workspace
        self._tiered_workspace = tiered_workspace
        self._event_bus = event_bus
        self._evaluator = normative_evaluator or NormativeEvaluator()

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
        ops: list[TransactionOperation],
        *,
        tenant_id: str,
        reason: str,
    ) -> tuple[bool, str]:
        if not ops:
            return True, "No operations to commit."
        grant = getattr(self._tiered_workspace, "system_grant", None) or getattr(
            self._workspace, "system_grant", None
        )
        committed_any = False
        last_reason = "Commit rejected by verification pipeline."
        for ws in self._target_workspaces():
            res = ws.commit_operations(
                ops,
                author="personalization_service",
                metadata={"reason": reason},
                grant=grant,
                tenant_id=tenant_id,
            )
            if not bool(getattr(res, "is_committed", False)):
                last_reason = str(
                    getattr(res, "rejection_reason", None)
                    or getattr(res, "error", None)
                    or last_reason
                )
                return False, last_reason
            committed_any = True
        if (
            committed_any
            and self._tiered_workspace is not None
            and hasattr(self._tiered_workspace, "notify_commit")
        ):
            self._tiered_workspace.notify_commit()
        return committed_any, ("Committed." if committed_any else last_reason)

    @staticmethod
    def preference_node_id(
        *,
        tenant_id: str,
        dimension: str,
        scope_level: SecurityLevel,
        owner_id: str,
        device_id: str = "default",
    ) -> str:
        """Build a deterministic node ID for a scoped preference ``ValueNode``."""
        if scope_level == SecurityLevel.TENANT:
            return f"val_pref_{_slug(tenant_id)}_tenant_{_slug(dimension)}"
        if scope_level == SecurityLevel.DEVICE:
            return (
                f"val_pref_{_slug(tenant_id)}_device_{_slug(owner_id)}_"
                f"{_slug(device_id)}_{_slug(dimension)}"
            )
        return f"val_pref_{_slug(tenant_id)}_user_{_slug(owner_id)}_{_slug(dimension)}"

    @staticmethod
    def adaptive_membership_node_id(
        *,
        tenant_id: str,
        target_id: str,
        contextual_scope: str,
        scope_level: SecurityLevel,
        owner_id: str,
        device_id: str = "default",
    ) -> str:
        """Build a deterministic node ID for a scoped ``AdaptiveMembershipNode``."""
        if scope_level == SecurityLevel.TENANT:
            return f"am_pers_{_slug(tenant_id)}_tenant_{_slug(target_id)}_{_slug(contextual_scope)}"
        if scope_level == SecurityLevel.DEVICE:
            return (
                f"am_pers_{_slug(tenant_id)}_device_{_slug(owner_id)}_"
                f"{_slug(device_id)}_{_slug(target_id)}_{_slug(contextual_scope)}"
            )
        return (
            f"am_pers_{_slug(tenant_id)}_user_{_slug(owner_id)}_"
            f"{_slug(target_id)}_{_slug(contextual_scope)}"
        )

    def _scope_match_rank(
        self,
        node: Any,
        *,
        tenant_id: str,
        eff_user_id: str,
        eff_device_id: str,
        principal: PrincipalContext | None,
        now: float,
    ) -> int:
        scope = getattr(node, "scope", None)
        node_tenant = str(getattr(scope, "tenant_id", "") or "default")
        if node_tenant != tenant_id:
            return -1

        sec_level = getattr(scope, "security_level", SecurityLevel.TENANT)
        if sec_level not in _SCOPE_RANK:
            return -1

        if principal is not None:
            verdict = self._evaluator.evaluate_read_access(node, principal, now=now)
            if not verdict.allowed:
                return -1

        props = getattr(node, "properties", None) or {}
        owner_id = str(props.get("owner_principal_id") or getattr(scope, "user_id", "") or "")
        node_device = str(getattr(scope, "device_id", "") or "default")

        if sec_level == SecurityLevel.DEVICE:
            if owner_id != eff_user_id or node_device != eff_device_id:
                return -1
            return _SCOPE_RANK[SecurityLevel.DEVICE]
        if sec_level == SecurityLevel.USER:
            if owner_id != eff_user_id:
                return -1
            return _SCOPE_RANK[SecurityLevel.USER]
        return _SCOPE_RANK[SecurityLevel.TENANT]

    def resolve_profile(
        self,
        *,
        tenant_id: str,
        principal: PrincipalContext | None = None,
        device_id: str = "default",
        include_defaults: bool = True,
        now: float | None = None,
    ) -> PersonalizationProfile:
        """Resolve a principal's effective personalization profile with strict read isolation."""
        t = time.time() if now is None else now
        eff_tenant = str(tenant_id or "default")
        eff_user_id = principal.principal_id if principal is not None else "default"
        eff_device = str(device_id or "default")

        prefs: dict[str, EffectivePreference] = {}
        pref_ranks: dict[str, int] = {}
        if include_defaults:
            for dim, default_w in _DEFAULT_PREFERENCES.items():
                prefs[dim] = EffectivePreference(
                    dimension=dim,
                    weight=float(default_w),
                    source_scope="default",
                )
                pref_ranks[dim] = 0

        if principal is not None and principal.effective_trust_tier(now=t) <= TrustTier.UNTRUSTED:
            return PersonalizationProfile(
                tenant_id=eff_tenant,
                user_id=eff_user_id,
                device_id=eff_device,
                preferences=prefs,
                confirmation_caution=prefs.get(
                    "confirmation_caution",
                    EffectivePreference("confirmation_caution", 0.5, "default"),
                ).weight,
                verbosity=prefs.get(
                    "verbosity", EffectivePreference("verbosity", 0.5, "default")
                ).weight,
            )

        fuzzy: dict[str, PersonalFuzzyThreshold] = {}
        fuzzy_ranks: dict[str, int] = {}
        personal_skills: list[str] = []
        seen_nodes: set[str] = set()

        for graph in self._iter_read_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.VALUE):
                if not isinstance(node, ValueNode) or node.id in seen_nodes:
                    continue
                seen_nodes.add(node.id)
                dim = str(node.dimension or "").strip()
                if not dim:
                    continue
                rank = self._scope_match_rank(
                    node,
                    tenant_id=eff_tenant,
                    eff_user_id=eff_user_id,
                    eff_device_id=eff_device,
                    principal=principal,
                    now=t,
                )
                if rank < 0:
                    continue
                prev_rank = pref_ranks.get(dim, -1)
                if rank >= prev_rank:
                    props = node.properties or {}
                    sec_level = getattr(
                        getattr(node, "scope", None), "security_level", SecurityLevel.TENANT
                    )
                    pref_ranks[dim] = rank
                    prefs[dim] = EffectivePreference(
                        dimension=dim,
                        weight=float(node.weight),
                        source_scope=str(sec_level.value),
                        node_id=node.id,
                        value=props.get("value"),
                        updated_at=float(props["updated_at"])
                        if isinstance(props.get("updated_at"), (int, float))
                        else None,
                    )

            for node in graph.nodes_by_type(HCIRNodeType.ADAPTIVE_MEMBERSHIP):
                if not isinstance(node, AdaptiveMembershipNode) or node.id in seen_nodes:
                    continue
                seen_nodes.add(node.id)
                key = f"{node.target_id}:{node.contextual_scope}"
                rank = self._scope_match_rank(
                    node,
                    tenant_id=eff_tenant,
                    eff_user_id=eff_user_id,
                    eff_device_id=eff_device,
                    principal=principal,
                    now=t,
                )
                if rank < 0:
                    continue
                if rank >= fuzzy_ranks.get(key, -1):
                    sec_level = getattr(
                        getattr(node, "scope", None), "security_level", SecurityLevel.TENANT
                    )
                    fuzzy_ranks[key] = rank
                    fuzzy[key] = PersonalFuzzyThreshold(
                        target_id=node.target_id,
                        contextual_scope=node.contextual_scope,
                        kernel_family=node.kernel_family,
                        learned_parameters=dict(node.learned_parameters),
                        sample_count=int(node.sample_count),
                        version=int(node.version),
                        source_scope=str(sec_level.value),
                        node_id=node.id,
                    )

            for node in graph.nodes_by_type(HCIRNodeType.SKILL):
                if not isinstance(node, SkillNode) or node.id in seen_nodes:
                    continue
                seen_nodes.add(node.id)
                scope = getattr(node, "scope", None)
                if getattr(scope, "security_level", SecurityLevel.TENANT) != SecurityLevel.USER:
                    continue
                rank = self._scope_match_rank(
                    node,
                    tenant_id=eff_tenant,
                    eff_user_id=eff_user_id,
                    eff_device_id=eff_device,
                    principal=principal,
                    now=t,
                )
                if rank >= _SCOPE_RANK[SecurityLevel.USER]:
                    personal_skills.append(node.id)

        lang_pref = prefs.get("language")
        preferred_language = (
            str(lang_pref.value) if lang_pref is not None and lang_pref.value is not None else None
        )
        caution = prefs.get(
            "confirmation_caution", EffectivePreference("confirmation_caution", 0.5, "default")
        ).weight
        verbosity = prefs.get("verbosity", EffectivePreference("verbosity", 0.5, "default")).weight

        return PersonalizationProfile(
            tenant_id=eff_tenant,
            user_id=eff_user_id,
            device_id=eff_device,
            preferences=prefs,
            fuzzy_thresholds=fuzzy,
            preferred_language=preferred_language,
            personal_skill_ids=sorted(personal_skills),
            confirmation_caution=float(caution),
            verbosity=float(verbosity),
        )

    def _authorize_write(
        self,
        *,
        principal: PrincipalContext,
        scope_level: SecurityLevel,
        now: float,
    ) -> tuple[bool, int, str]:
        eff_tier = principal.effective_trust_tier(now=now)
        if eff_tier <= TrustTier.UNTRUSTED:
            return False, 403, "Untrusted principals cannot modify personalization state."
        if scope_level == SecurityLevel.TENANT and eff_tier < TrustTier.ADMIN:
            return (
                False,
                403,
                "Only ADMIN/owner principals may modify tenant-wide default preferences.",
            )
        if scope_level not in _SCOPE_RANK:
            return False, 400, f"Unsupported personalization scope '{scope_level.value}'."
        return True, 200, "OK"

    def set_preference(
        self,
        *,
        tenant_id: str,
        dimension: str,
        weight: float,
        principal: PrincipalContext,
        scope_level: SecurityLevel = SecurityLevel.USER,
        device_id: str = "default",
        value_metadata: Mapping[str, Any] | None = None,
        reason: str = "",
        now: float | None = None,
    ) -> tuple[bool, int, str, str | None]:
        """Persist a scoped Tier-3 ``ValueNode`` preference."""
        t = time.time() if now is None else now
        ok, code, msg = self._authorize_write(principal=principal, scope_level=scope_level, now=t)
        if not ok:
            return False, code, msg, None

        clean_dim = str(dimension or "").strip()
        if not clean_dim:
            return False, 400, "Preference dimension must not be empty.", None

        eff_tenant = str(tenant_id or "default")
        owner_id = (
            "tenant_default" if scope_level == SecurityLevel.TENANT else principal.principal_id
        )
        eff_device = str(device_id or "default")
        node_id = self.preference_node_id(
            tenant_id=eff_tenant,
            dimension=clean_dim,
            scope_level=scope_level,
            owner_id=owner_id,
            device_id=eff_device,
        )
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            return False, 400, "Preference weight must be a finite number.", None
        raw_w = float(weight)
        if not math.isfinite(raw_w):
            return False, 400, "Preference weight must be a finite number.", None
        clamped_w = max(0.0, min(1.0, raw_w))
        props: dict[str, Any] = {
            "owner_principal_id": owner_id,
            "scope_level": scope_level.value,
            "updated_at": t,
        }
        if scope_level == SecurityLevel.TENANT:
            props["min_trust_tier"] = int(TrustTier.GUEST)
        if value_metadata:
            forbidden = sorted(set(value_metadata.keys()) & _RESERVED_PREFERENCE_PROPERTIES)
            if forbidden:
                return (
                    False,
                    400,
                    f"Cannot overwrite reserved preference metadata: {', '.join(forbidden)}",
                    None,
                )
            props.update(dict(value_metadata))

        node = ValueNode(
            id=node_id,
            dimension=clean_dim,
            weight=clamped_w,
            provenance=Provenance(
                created_by="personalization_service",
                epistemic_modality=EpistemicModality.OBSERVED,
                allowed_uses=[KnowledgeUsage.FACTUAL_WORLD],
                reason=reason or f"Personal preference '{clean_dim}'",
            ),
            scope=Scope(
                tenant_id=eff_tenant,
                user_id=owner_id,
                device_id=eff_device,
                security_level=scope_level,
            ),
            tags=["human_preference", f"dim:{clean_dim}", f"scope:{scope_level.value}"],
            properties=props,
        )
        op = TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=node.id,
            node_data=node.model_dump(mode="json"),
        )
        committed, commit_msg = self._commit_ops(
            [op], tenant_id=eff_tenant, reason=f"set_preference:{clean_dim}"
        )
        if not committed:
            return False, 403, commit_msg, None
        if self._event_bus is not None:
            self._event_bus.publish(
                KernelEvent(
                    event_type="personalization.preference.updated",
                    source="personalization_service",
                    data={
                        "tenant_id": eff_tenant,
                        "user_id": owner_id,
                        "scope": scope_level.value,
                        "dimension": clean_dim,
                        "weight": clamped_w,
                        "node_id": node.id,
                    },
                )
            )
        return True, 200, "Preference updated.", node.id

    def update_fuzzy_threshold(
        self,
        *,
        tenant_id: str,
        target_id: str,
        observed_value: float,
        principal: PrincipalContext,
        contextual_scope: str = "default",
        scope_level: SecurityLevel = SecurityLevel.USER,
        device_id: str = "default",
        learning_rate: float = 0.35,
        reason: str = "",
        now: float | None = None,
    ) -> tuple[bool, int, str, str | None]:
        """Adapt a scoped ADR 006 ``AdaptiveMembershipNode`` toward ``observed_value``."""
        t = time.time() if now is None else now
        ok, code, msg = self._authorize_write(principal=principal, scope_level=scope_level, now=t)
        if not ok:
            return False, code, msg, None

        clean_target = str(target_id or "").strip()
        clean_ctx = str(contextual_scope or "default").strip() or "default"
        if not clean_target:
            return False, 400, "Fuzzy target_id must not be empty.", None

        eff_tenant = str(tenant_id or "default")
        owner_id = (
            "tenant_default" if scope_level == SecurityLevel.TENANT else principal.principal_id
        )
        eff_device = str(device_id or "default")
        node_id = self.adaptive_membership_node_id(
            tenant_id=eff_tenant,
            target_id=clean_target,
            contextual_scope=clean_ctx,
            scope_level=scope_level,
            owner_id=owner_id,
            device_id=eff_device,
        )

        existing: AdaptiveMembershipNode | None = None
        for graph in self._iter_read_graphs():
            cand = graph.get_node(node_id)
            if isinstance(cand, AdaptiveMembershipNode):
                existing = cand
                break

        obs = float(observed_value)
        lr = max(0.05, min(1.0, float(learning_rate)))
        if existing is None:
            params = {"center": obs, "width": max(1.0, abs(obs) * 0.15)}
            version = 1
            sample_count = 1
            snapshots = {"1": dict(params)}
            parent_version = None
        else:
            prev_center = float(existing.learned_parameters.get("center", obs))
            prev_width = float(existing.learned_parameters.get("width", max(1.0, abs(obs) * 0.15)))
            new_center = (1.0 - lr) * prev_center + lr * obs
            new_width = max(1.0, (1.0 - lr) * prev_width + lr * max(1.0, abs(obs - prev_center)))
            params = {"center": round(new_center, 4), "width": round(new_width, 4)}
            parent_version = int(existing.version)
            version = parent_version + 1
            sample_count = int(existing.sample_count) + 1
            snapshots = dict(existing.version_snapshots)
            snapshots[str(version)] = dict(params)

        props: dict[str, Any] = {
            "owner_principal_id": owner_id,
            "scope_level": scope_level.value,
            "updated_at": t,
        }
        if scope_level == SecurityLevel.TENANT:
            props["min_trust_tier"] = int(TrustTier.GUEST)

        node = AdaptiveMembershipNode(
            id=node_id,
            model_id=f"pers_{_slug(clean_target)}",
            target_id=clean_target,
            contextual_scope=clean_ctx,
            kernel_family="gaussian",
            reference_scale_kind="raw",
            learned_parameters=params,
            sample_count=sample_count,
            version=version,
            parent_version=parent_version,
            version_snapshots=snapshots,
            provenance=Provenance(
                created_by="personalization_service",
                epistemic_modality=EpistemicModality.OBSERVED,
                allowed_uses=[KnowledgeUsage.FACTUAL_WORLD],
                reason=reason or f"Personal fuzzy threshold for '{clean_target}'",
            ),
            scope=Scope(
                tenant_id=eff_tenant,
                user_id=owner_id,
                device_id=eff_device,
                security_level=scope_level,
            ),
            tags=["personal_fuzzy", f"target:{clean_target}", f"scope:{scope_level.value}"],
            properties=props,
        )
        op = TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=node.id,
            node_data=node.model_dump(mode="json"),
        )
        committed, commit_msg = self._commit_ops(
            [op], tenant_id=eff_tenant, reason=f"update_fuzzy:{clean_target}"
        )
        if not committed:
            return False, 403, commit_msg, None
        return True, 200, "Personal fuzzy threshold updated.", node.id

    def reset_preferences(
        self,
        *,
        tenant_id: str,
        principal: PrincipalContext,
        dimension: str | None = None,
        scope_level: SecurityLevel = SecurityLevel.USER,
        device_id: str = "default",
        now: float | None = None,
    ) -> tuple[bool, int, int, str]:
        """Remove scoped personal ``ValueNode``s / ``AdaptiveMembershipNode``s."""
        t = time.time() if now is None else now
        ok, code, msg = self._authorize_write(principal=principal, scope_level=scope_level, now=t)
        if not ok:
            return False, code, 0, msg

        eff_tenant = str(tenant_id or "default")
        owner_id = (
            "tenant_default" if scope_level == SecurityLevel.TENANT else principal.principal_id
        )
        eff_device = str(device_id or "default")
        target_ids: set[str] = set()

        for graph in self._iter_read_graphs():
            for node in graph.nodes_by_type(HCIRNodeType.VALUE):
                if not isinstance(node, ValueNode):
                    continue
                scope = getattr(node, "scope", None)
                if str(getattr(scope, "tenant_id", "") or "default") != eff_tenant:
                    continue
                if getattr(scope, "security_level", None) != scope_level:
                    continue
                props = node.properties or {}
                node_owner = str(
                    props.get("owner_principal_id") or getattr(scope, "user_id", "") or ""
                )
                if node_owner != owner_id:
                    continue
                if (
                    scope_level == SecurityLevel.DEVICE
                    and str(getattr(scope, "device_id", "") or "default") != eff_device
                ):
                    continue
                if dimension is not None and node.dimension != dimension:
                    continue
                target_ids.add(node.id)

            for node in graph.nodes_by_type(HCIRNodeType.ADAPTIVE_MEMBERSHIP):
                if not isinstance(node, AdaptiveMembershipNode):
                    continue
                scope = getattr(node, "scope", None)
                if str(getattr(scope, "tenant_id", "") or "default") != eff_tenant:
                    continue
                if getattr(scope, "security_level", None) != scope_level:
                    continue
                props = node.properties or {}
                node_owner = str(
                    props.get("owner_principal_id") or getattr(scope, "user_id", "") or ""
                )
                if node_owner != owner_id:
                    continue
                if (
                    scope_level == SecurityLevel.DEVICE
                    and str(getattr(scope, "device_id", "") or "default") != eff_device
                ):
                    continue
                if dimension is not None and node.target_id != dimension:
                    continue
                target_ids.add(node.id)

        if not target_ids:
            return True, 200, 0, "No matching personalization entries to reset."

        grant = getattr(self._tiered_workspace, "system_grant", None) or getattr(
            self._workspace, "system_grant", None
        )
        for ws in self._target_workspaces():
            ws_ops = [
                TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=nid)
                for nid in sorted(target_ids)
                if ws.graph.get_node(nid) is not None
            ]
            if not ws_ops:
                continue
            res = ws.commit_operations(
                ws_ops,
                author="personalization_service",
                metadata={"reason": "reset_preferences"},
                grant=grant,
                tenant_id=eff_tenant,
            )
            if not bool(getattr(res, "is_committed", False)):
                reason = str(
                    getattr(res, "rejection_reason", None)
                    or getattr(res, "error", None)
                    or "Reset rejected by verification pipeline."
                )
                return False, 403, 0, reason

        if self._tiered_workspace is not None and hasattr(self._tiered_workspace, "notify_commit"):
            self._tiered_workspace.notify_commit()
        return True, 200, len(target_ids), f"Reset {len(target_ids)} personalization node(s)."

    @staticmethod
    def adjust_deferral_threshold(base_threshold: float, profile: PersonalizationProfile) -> float:
        """Tighten a safety deferral threshold by user caution without relaxing the safety floor."""
        if isinstance(base_threshold, bool) or not math.isfinite(float(base_threshold)):
            raise ValueError(f"base_threshold must be finite, got {base_threshold!r}")
        raw_caution = float(profile.confirmation_caution)
        if not math.isfinite(raw_caution):
            raise ValueError(f"confirmation_caution must be finite, got {raw_caution!r}")
        caution = max(0.0, min(1.0, raw_caution))
        factor = 1.0 - max(0.0, caution - 0.5) * 0.8
        clamped_factor = max(0.5, min(1.0, factor))
        return float(base_threshold) * clamped_factor

    @staticmethod
    def apply_response_style(text: str, profile: PersonalizationProfile) -> str:
        """Adapt response realization to user verbosity without dropping critical qualifiers or footers."""
        if not text or float(profile.verbosity) > 0.3:
            return text
        footer = ""
        body = text
        marker = "\n\n[Grounded in:"
        if marker in text:
            idx = text.rfind(marker)
            body = text[:idx]
            footer = text[idx:]
        sentences = [s.strip() for s in _SENT_SPLIT_RE.split(body.strip()) if s.strip()]
        if len(sentences) <= 2:
            return text
        critical_markers = (
            "not ",
            "cannot",
            "failed",
            "denied",
            "unknown",
            "conflict",
            "warning",
            "unverified",
            "partial",
            "requires approval",
            "unsupported",
        )
        kept = list(sentences[:2])
        for sent in sentences[2:]:
            low = sent.lower()
            if any(tok in low for tok in critical_markers):
                kept.append(sent)
        return " ".join(kept) + footer


def make_personal_skill_scope(
    tenant_id: str,
    principal: PrincipalContext | None,
    *,
    device_id: str = "default",
) -> Scope:
    """Helper returning a USER-scoped ``Scope`` for personalized ``SkillNode``s."""
    owner_id = principal.principal_id if principal is not None else "default"
    return Scope(
        tenant_id=tenant_id,
        user_id=owner_id,
        device_id=device_id,
        security_level=SecurityLevel.USER,
    )


__all__ = [
    "EffectivePreference",
    "PersonalFuzzyThreshold",
    "PersonalizationProfile",
    "PersonalizationService",
    "make_personal_skill_scope",
]

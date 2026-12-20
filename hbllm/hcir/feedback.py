"""Pure-HCIR Closed-Loop Feedback Assimilator (ADR 010).

Converts human feedback signals (``reward``, ``correction``, ``preference``,
``clarification``) and HITL intervention outcomes into deterministic,
ConstitutionalVerifier-gated HCIR graph updates with zero external LLM calls.

Invariants:
  1. All mutations route through ``commit_operations(...)`` (never raw graph calls).
  2. Strict ``tenant_id`` partitioning across all reads and writes.
  3. ADR 009 Feedback Poisoning Firewall:
     - ``UNTRUSTED`` feedback is stored solely as non-executable ``REPORTED`` telemetry.
     - ``GUEST`` feedback may adjust soft Tier-3 ``ValueNode`` preferences only.
     - ``MEMBER``+ feedback updates ``SkillNode`` / ``LearnedRuleNode`` posteriors,
       compiles allowlisted ``CORRECTION`` streams, and grounds ``ConceptNode``s.
     - Only ``ADMIN``+ feedback may commit Tier-2 ``LOCAL_OWNER_POLICY`` constraints.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.nodes import (
    ConceptNode,
    ConstraintNode,
    EvidenceNode,
    HCIRNodeType,
    LearnedRuleNode,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import (
    EpistemicModality,
    KnowledgeUsage,
    NormativeTier,
    Provenance,
    ReliabilitySource,
    Scope,
    SecurityLevel,
    TrustTier,
)

if TYPE_CHECKING:
    from hbllm.hcir.learning_loop import LearningLoopEngine
    from hbllm.hcir.skills.library_learner import LibraryLearner
    from hbllm.hcir.workspace import HCIRWorkspaceState
    from hbllm.hcir.workspace_tiers import TieredWorkspace

logger = logging.getLogger(__name__)


class FeedbackType(StrEnum):
    """Supported closed-loop human feedback modalities."""

    REWARD = "reward"
    CORRECTION = "correction"
    PREFERENCE = "preference"
    CLARIFICATION = "clarification"


@dataclass
class FeedbackSignal:
    """Structured human feedback event delivered to ``FeedbackAssimilator``."""

    tenant_id: str
    message_id: str
    rating: float = 0.0
    feedback_type: FeedbackType = FeedbackType.REWARD
    feedback_id: str = field(default_factory=lambda: f"fb_{uuid.uuid4().hex[:12]}")
    execution_id: str | None = None
    skill_id: str | None = None
    rule_id: str | None = None
    intervention_id: str | None = None
    prompt: str | None = None
    response: str | None = None
    comment: str | None = None
    corrected_action: dict[str, Any] | None = None
    corrected_response: str | None = None
    preference_dimension: str | None = None
    preference_weight: float | None = None
    scope_level: str = "user"
    device_id: str = "default"
    fuzzy_target: dict[str, Any] | None = None
    hard_policy: dict[str, Any] | None = None
    clarification: dict[str, Any] | None = None
    principal: PrincipalContext | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class FeedbackAssimilationResult:
    """Outcome of assimilating a ``FeedbackSignal`` into HCIR."""

    feedback_id: str
    evidence_node_id: str | None
    accepted: bool
    trust_gated: bool = False
    updated_node_ids: list[str] = field(default_factory=list)
    created_skill_id: str | None = None
    created_constraint_id: str | None = None
    created_value_id: str | None = None
    created_fuzzy_id: str | None = None
    created_concept_id: str | None = None
    reason: str = ""


def _safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9_]+", "_", text.strip().lower()).strip("_")
    return slug or "item"


class FeedbackAssimilator:
    """Deterministic Pure-HCIR assimilator closing the feedback & HITL learning loop."""

    def __init__(
        self,
        workspace: HCIRWorkspaceState,
        *,
        tiered_workspace: TieredWorkspace | None = None,
        event_bus: KernelEventBus | None = None,
        learning_loop: LearningLoopEngine | None = None,
        library_learner: LibraryLearner | None = None,
        personalization_service: Any | None = None,
        demotion_threshold: float = 0.35,
        min_failures_for_demotion: float = 3.0,
    ) -> None:
        self._workspace = workspace
        self._tiered_workspace = tiered_workspace
        self._event_bus = event_bus
        self._learning_loop = learning_loop
        self._library_learner = library_learner
        self._personalization = personalization_service
        self._demotion_threshold = float(demotion_threshold)
        self._min_failures_for_demotion = float(min_failures_for_demotion)

    def _get_personalization_service(self) -> Any:
        if self._personalization is None:
            from hbllm.hcir.personalization import PersonalizationService

            self._personalization = PersonalizationService(
                workspace=self._workspace,
                tiered_workspace=self._tiered_workspace,
                event_bus=self._event_bus,
            )
        return self._personalization

    def attach_library_learner(self, library_learner: Any) -> None:
        """Attach a ``LibraryLearner`` for wake-sleep reward weighting."""
        self._library_learner = library_learner

    def attach_event_bus(self, event_bus: KernelEventBus) -> Callable[[KernelEvent], None]:
        """Subscribe to HITL resolution events to close the approval/denial feedback loop."""
        self._event_bus = event_bus

        def _on_intervention_resolved(event: KernelEvent) -> None:
            data = event.data or {}
            decision = str(data.get("resolution_decision") or "").lower()
            if decision not in ("approve", "deny", "clarify", "modify"):
                return
            tenant_id = str(data.get("tenant_id") or "default")
            raw_tier = data.get("resolver_trust_tier")
            resolver_tier = (
                TrustTier(max(0, min(int(TrustTier.SYSTEM), int(raw_tier))))
                if isinstance(raw_tier, (int, float))
                else TrustTier.MEMBER
            )
            resolver = PrincipalContext(
                principal_id=str(data.get("resolved_by") or "supervisor"),
                role_tag="supervisor",
                trust_tier=resolver_tier,
                auth_method="hitl_resolution",
                auth_confidence=1.0,
            )
            res_payload = data.get("resolution_payload") or {}
            comment = str(res_payload.get("comment") or data.get("reason") or f"HITL {decision}")
            pers_svc = self._get_personalization_service()
            if decision == "modify":
                mod_params = res_payload.get("modified_params")
                if isinstance(mod_params, Mapping) and resolver_tier > TrustTier.UNTRUSTED:
                    cap = str(data.get("capability") or "action")
                    ctx_scope = str(data.get("target") or "default") or "default"
                    for param_key, param_val in mod_params.items():
                        if isinstance(param_val, (int, float)) and not isinstance(param_val, bool):
                            pers_svc.update_fuzzy_threshold(
                                tenant_id=tenant_id,
                                target_id=f"{cap}:{param_key}",
                                observed_value=float(param_val),
                                principal=resolver,
                                contextual_scope=ctx_scope,
                                scope_level=SecurityLevel.USER,
                                reason=(
                                    f"Implicit threshold from HITL MODIFY {data.get('intervention_id')}"
                                ),
                            )
                return

            if decision == "clarify":
                clar = res_payload.get("clarification")
                if not isinstance(clar, Mapping) or not clar:
                    return
                signal = FeedbackSignal(
                    tenant_id=tenant_id,
                    message_id=str(
                        data.get("execution_id") or data.get("intervention_id") or "hitl"
                    ),
                    rating=1.0,
                    feedback_type=FeedbackType.CLARIFICATION,
                    execution_id=(str(data["execution_id"]) if data.get("execution_id") else None),
                    intervention_id=(
                        str(data["intervention_id"]) if data.get("intervention_id") else None
                    ),
                    comment=comment,
                    clarification=dict(clar),
                    principal=resolver,
                )
                self.assimilate(signal)
                return

            if resolver_tier > TrustTier.UNTRUSTED:
                profile = pers_svc.resolve_profile(tenant_id=tenant_id, principal=resolver)
                caution_delta = 0.05 if decision == "deny" else -0.02
                next_caution = max(
                    0.15, min(1.0, float(profile.confirmation_caution) + caution_delta)
                )
                pers_svc.set_preference(
                    tenant_id=tenant_id,
                    dimension="confirmation_caution",
                    weight=next_caution,
                    principal=resolver,
                    scope_level=SecurityLevel.USER,
                    reason=f"Implicit caution adjustment from HITL {decision}",
                )

            rating = -0.5 if decision == "deny" else 0.5
            signal = FeedbackSignal(
                tenant_id=tenant_id,
                message_id=str(data.get("execution_id") or data.get("intervention_id") or "hitl"),
                rating=rating,
                feedback_type=FeedbackType.REWARD,
                execution_id=(str(data["execution_id"]) if data.get("execution_id") else None),
                intervention_id=(
                    str(data["intervention_id"]) if data.get("intervention_id") else None
                ),
                comment=comment,
                principal=resolver,
            )
            self.assimilate(signal)

        event_bus.subscribe(KernelEventType.INTERVENTION_RESOLVED.value, _on_intervention_resolved)
        return _on_intervention_resolved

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
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> tuple[bool, str]:
        if not ops:
            return True, "No operations to commit."
        grant = getattr(self._tiered_workspace, "system_grant", None) or getattr(
            self._workspace, "system_grant", None
        )
        meta: dict[str, Any] = {"reason": reason}
        if extra_metadata:
            meta.update(dict(extra_metadata))

        committed_any = False
        last_reason = "Commit rejected by verification pipeline."
        for ws in self._target_workspaces():
            res = ws.commit_operations(
                ops,
                author="feedback_assimilator",
                metadata=meta,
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

    def _find_tenant_node(
        self, node_id: str, expected_type: type[Any], *, tenant_id: str
    ) -> Any | None:
        for graph in self._iter_read_graphs():
            node = graph.get_node(node_id)
            if isinstance(node, expected_type):
                node_tenant = str(
                    getattr(getattr(node, "scope", None), "tenant_id", "") or "default"
                )
                if node_tenant == tenant_id:
                    return node
        return None

    def _resolve_linked_skill_id(self, signal: FeedbackSignal) -> str | None:
        if signal.skill_id:
            return signal.skill_id
        if not signal.execution_id and not signal.message_id:
            return None
        for graph in self._iter_read_graphs():
            for ev in graph.nodes_by_type(HCIRNodeType.EVIDENCE):
                if not isinstance(ev, EvidenceNode):
                    continue
                ev_tenant = str(getattr(getattr(ev, "scope", None), "tenant_id", "") or "default")
                if ev_tenant != signal.tenant_id:
                    continue
                props = ev.properties or {}
                matches_exec = signal.execution_id and (
                    props.get("execution_id") == signal.execution_id
                    or props.get("command_id") == signal.execution_id
                )
                matches_msg = signal.message_id and props.get("message_id") == signal.message_id
                if (matches_exec or matches_msg) and props.get("skill_id"):
                    return str(props["skill_id"])
        return None

    def _build_correction_skill(
        self,
        signal: FeedbackSignal,
        *,
        tenant_id: str,
    ) -> tuple[SkillNode | None, InstructionStream | None, str]:
        from hbllm.hcir.interpreter import SyscallAllowlist
        from hbllm.hcir.skills.library_learner import sanitize_stream_for_cross_seed

        action = signal.corrected_action or {}
        capability = str(action.get("capability") or "").strip()
        if not capability:
            return None, None, "corrected_action missing capability"

        allowlist = SyscallAllowlist(strict=True)
        if allowlist.classify(capability) != "allowed":
            return (
                None,
                None,
                f"Capability '{capability}' is not allowlisted for skill compilation.",
            )

        raw_params = dict(action.get("params") or {})
        if "target" not in raw_params and action.get("target"):
            raw_params["target"] = str(action["target"])

        raw_stream = InstructionStream(
            author="feedback_assimilator",
            description=signal.comment or f"Human correction for {capability}",
            instructions=[
                Instruction(
                    opcode=Opcode.UNIFY,
                    params={"pattern": {"id": "?target"}, "bind_all": "$r0"},
                    cost_estimate=10,
                ),
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={"capability": capability, "params": raw_params},
                    cost_estimate=20,
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}, cost_estimate=0),
            ],
        )
        sanitized, extracted_params = sanitize_stream_for_cross_seed(raw_stream)
        skill_id = f"skill_corr_{uuid.uuid4().hex[:10]}"
        # ADLI-038: Human correction compiles to candidate OBSERVED pending behavioral validation.
        skill = SkillNode(
            id=skill_id,
            skill_name=f"corrected_{_safe_slug(capability)}_{skill_id[-6:]}",
            description=signal.comment or f"Skill compiled from human correction ({capability})",
            parameters=extracted_params or [{"name": "target", "required": False, "default": None}],
            precondition_pattern={"capabilities": [capability]},
            postcondition_pattern={"corrected_from": signal.message_id},
            bytecode_stream=sanitized.model_dump(),
            alpha_success=1.0,
            beta_failure=1.0,
            success_rate=0.0,
            invocation_count=0,
            lifecycle=NodeLifecycle.OBSERVED,
            provenance=Provenance(
                created_by="feedback_assimilator",
                source_type=ReliabilitySource.REPORTED.value,
                epistemic_modality=EpistemicModality.PROCEDURAL,
                allowed_uses=[
                    KnowledgeUsage.LINGUISTIC_STYLE,
                    KnowledgeUsage.FACTUAL_WORLD,
                    KnowledgeUsage.PROCEDURAL_SKILL,
                ],
                reason=signal.comment or "Human correction",
            ),
            scope=Scope(tenant_id=tenant_id),
            properties={
                "behavioral_validated": False,
                "validation_status": "pending_validation",
                "origin": "human_correction",
            },
            tags=["human_correction", "compiled_skill", "pending_validation", capability],
        )
        return skill, sanitized, ""

    def assimilate(self, signal: FeedbackSignal) -> FeedbackAssimilationResult:
        """Assimilate a ``FeedbackSignal`` into ``TieredWorkspace`` with ADR 009 gating."""
        eff_tenant = str(signal.tenant_id or "default")
        eff_tier = (
            signal.principal.effective_trust_tier(now=signal.timestamp)
            if signal.principal is not None
            else TrustTier.UNTRUSTED
        )
        is_untrusted = eff_tier <= TrustTier.UNTRUSTED

        ev_id = f"ev_fb_{uuid.uuid4().hex[:12]}"
        conf = max(0.05, min(0.95, 0.5 + 0.45 * float(signal.rating)))
        ev_node = EvidenceNode(
            id=ev_id,
            claim_id=f"feedback:{signal.message_id}",
            methodology=f"human_feedback:{signal.feedback_type.value}",
            confidence=conf,
            source_uri=f"feedback://{signal.message_id}",
            provenance=Provenance(
                created_by="feedback_assimilator",
                source_type=(
                    ReliabilitySource.REPORTED.value
                    if is_untrusted
                    else ReliabilitySource.OBSERVED.value
                ),
                epistemic_modality=(
                    EpistemicModality.EXTERNAL_DATA if is_untrusted else EpistemicModality.OBSERVED
                ),
                non_executable=is_untrusted,
                reason=signal.comment or f"Human feedback ({signal.feedback_type.value})",
            ),
            tags=[
                "feedback",
                f"type:{signal.feedback_type.value}",
                f"rating:{signal.rating}",
            ],
            properties={
                "feedback_id": signal.feedback_id,
                "feedback_type": signal.feedback_type.value,
                "message_id": signal.message_id,
                "execution_id": signal.execution_id,
                "skill_id": signal.skill_id,
                "rule_id": signal.rule_id,
                "intervention_id": signal.intervention_id,
                "rating": signal.rating,
                "prompt": signal.prompt,
                "response": signal.response,
                "comment": signal.comment,
                "corrected_response": signal.corrected_response,
                "principal_id": (
                    signal.principal.principal_id if signal.principal is not None else "default"
                ),
                "trust_tier": int(eff_tier),
            },
            scope=Scope(tenant_id=eff_tenant),
        )
        ev_op = TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=ev_node.id,
            node_data=ev_node.model_dump(mode="json"),
        )
        self._commit_ops([ev_op], tenant_id=eff_tenant, reason="feedback_evidence")

        if self._event_bus is not None:
            self._event_bus.publish(
                KernelEvent(
                    event_type=KernelEventType.FEEDBACK_RECEIVED.value,
                    source="feedback_assimilator",
                    data={
                        "feedback_id": signal.feedback_id,
                        "tenant_id": eff_tenant,
                        "feedback_type": signal.feedback_type.value,
                        "rating": signal.rating,
                        "evidence_node_id": ev_id,
                    },
                )
            )

        # ADR 009 Poisoning Firewall: UNTRUSTED cannot mutate skills, rules, values, or concepts.
        if is_untrusted:
            return FeedbackAssimilationResult(
                feedback_id=signal.feedback_id,
                evidence_node_id=ev_id,
                accepted=True,
                trust_gated=True,
                reason="Untrusted principal feedback recorded as non-executable telemetry only.",
            )

        ops: list[TransactionOperation] = []
        updated_ids: list[str] = []
        created_skill_id: str | None = None
        created_constraint_id: str | None = None
        created_value_id: str | None = None
        created_fuzzy_id: str | None = None
        created_concept_id: str | None = None
        trust_gated = False
        notes: list[str] = []

        eff_principal = signal.principal or PrincipalContext(
            principal_id="default",
            role_tag="member",
            trust_tier=TrustTier.MEMBER,
            auth_method="internal",
            auth_confidence=1.0,
        )
        raw_scope = str(signal.scope_level or "user").strip().lower()
        target_scope = (
            SecurityLevel(raw_scope)
            if raw_scope in ("user", "tenant", "device")
            else SecurityLevel.USER
        )
        pers_svc = self._get_personalization_service()

        # 1. Soft preference ValueNode (allowed for GUEST+ at USER/DEVICE, ADMIN+ at TENANT)
        if signal.preference_dimension:
            dim = str(signal.preference_dimension).strip()
            if dim:
                if signal.preference_weight is not None:
                    new_weight = max(0.0, min(1.0, float(signal.preference_weight)))
                else:
                    prof = pers_svc.resolve_profile(
                        tenant_id=eff_tenant,
                        principal=eff_principal,
                        device_id=signal.device_id,
                    )
                    existing_pref = prof.preferences.get(dim)
                    base_weight = existing_pref.weight if existing_pref is not None else 0.5
                    delta = 0.15 * float(signal.rating) if signal.rating != 0 else 0.1
                    new_weight = max(0.0, min(1.0, base_weight + delta))
                p_ok, _p_code, p_msg, p_node_id = pers_svc.set_preference(
                    tenant_id=eff_tenant,
                    dimension=dim,
                    weight=new_weight,
                    principal=eff_principal,
                    scope_level=target_scope,
                    device_id=signal.device_id,
                    value_metadata={"last_feedback_id": signal.feedback_id},
                    reason=signal.comment or f"Preference feedback on '{dim}'",
                    now=signal.timestamp,
                )
                if p_ok and p_node_id is not None:
                    created_value_id = p_node_id
                    updated_ids.append(p_node_id)
                elif not p_ok:
                    trust_gated = True
                    notes.append(p_msg)

        # 1b. Personal fuzzy threshold adaptation (allowed for GUEST+ at USER/DEVICE)
        if signal.fuzzy_target and isinstance(signal.fuzzy_target, Mapping):
            f_target = str(signal.fuzzy_target.get("target_id") or "").strip()
            f_val = signal.fuzzy_target.get("value")
            if f_target and isinstance(f_val, (int, float)) and not isinstance(f_val, bool):
                f_ctx = str(signal.fuzzy_target.get("contextual_scope") or "default")
                f_ok, _f_code, f_msg, f_node_id = pers_svc.update_fuzzy_threshold(
                    tenant_id=eff_tenant,
                    target_id=f_target,
                    observed_value=float(f_val),
                    principal=eff_principal,
                    contextual_scope=f_ctx,
                    scope_level=target_scope,
                    device_id=signal.device_id,
                    reason=signal.comment or f"Fuzzy feedback on '{f_target}'",
                    now=signal.timestamp,
                )
                if f_ok and f_node_id is not None:
                    created_fuzzy_id = f_node_id
                    updated_ids.append(f_node_id)
                elif not f_ok:
                    trust_gated = True
                    notes.append(f_msg)

        # GUEST stops here (soft preferences & personal fuzzy thresholds only)
        if eff_tier == TrustTier.GUEST:
            if (
                signal.skill_id
                or signal.rule_id
                or signal.corrected_action
                or signal.hard_policy
                or signal.clarification
            ):
                trust_gated = True
                notes.append("GUEST trust tier limited to soft Tier-3 preferences.")
            return FeedbackAssimilationResult(
                feedback_id=signal.feedback_id,
                evidence_node_id=ev_id,
                accepted=True,
                trust_gated=trust_gated,
                updated_node_ids=updated_ids,
                created_value_id=created_value_id,
                created_fuzzy_id=created_fuzzy_id,
                reason=" ".join(notes) or "Soft preference updated.",
            )

        # 2. SkillNode Beta posterior update (MEMBER+) — reject non-finite ratings (ADLI-021).
        import math

        if not math.isfinite(float(signal.rating)):
            return FeedbackAssimilationResult(
                feedback_id=signal.feedback_id,
                evidence_node_id=None,
                accepted=False,
                reason="Non-finite feedback rating rejected.",
            )
        target_skill_id = self._resolve_linked_skill_id(signal)
        if target_skill_id and signal.rating != 0:
            skill = self._find_tenant_node(target_skill_id, SkillNode, tenant_id=eff_tenant)
            if skill is not None:
                alpha = float(skill.alpha_success)
                beta = float(skill.beta_failure)
                mag = abs(float(signal.rating))
                if signal.rating > 0:
                    alpha += mag
                else:
                    beta += mag
                mean = alpha / max(1e-9, alpha + beta)
                tags = list(skill.tags)
                lifecycle = skill.lifecycle
                if beta >= self._min_failures_for_demotion and mean < self._demotion_threshold:
                    lifecycle = NodeLifecycle.ARCHIVED
                    if "feedback_demoted" not in tags:
                        tags.append("feedback_demoted")
                updated_skill = skill.model_copy(
                    update={
                        "alpha_success": alpha,
                        "beta_failure": beta,
                        "success_rate": mean,
                        "invocation_count": int(skill.invocation_count) + 1,
                        "lifecycle": lifecycle,
                        "tags": tags,
                    }
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=updated_skill.id,
                        node_data=updated_skill.model_dump(mode="json"),
                    )
                )
                updated_ids.append(updated_skill.id)

        # 3. LearnedRuleNode confidence update (MEMBER+)
        if signal.rule_id and signal.rating != 0:
            rule = self._find_tenant_node(signal.rule_id, LearnedRuleNode, tenant_id=eff_tenant)
            if rule is not None:
                r_alpha = float(rule.alpha_success) + (
                    abs(float(signal.rating)) if signal.rating > 0 else 0.0
                )
                r_beta = float(rule.beta_failure) + (
                    abs(float(signal.rating)) if signal.rating < 0 else 0.0
                )
                r_conf = max(0.05, min(0.99, r_alpha / max(1e-9, r_alpha + r_beta)))
                updated_rule = rule.model_copy(
                    update={
                        "alpha_success": r_alpha,
                        "beta_failure": r_beta,
                        "confidence": r_conf,
                    }
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=updated_rule.id,
                        node_data=updated_rule.model_dump(mode="json"),
                    )
                )
                updated_ids.append(updated_rule.id)

        # 4. Correction -> Parameterized ISA v2 SkillNode + LibraryLearner (MEMBER+)
        if signal.feedback_type == FeedbackType.CORRECTION and signal.corrected_action:
            corr_skill, corr_stream, err = self._build_correction_skill(
                signal, tenant_id=eff_tenant
            )
            if corr_skill is not None and corr_stream is not None:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=corr_skill.id,
                        node_data=corr_skill.model_dump(mode="json"),
                    )
                )
                created_skill_id = corr_skill.id
                updated_ids.append(corr_skill.id)
                if self._library_learner is not None:
                    self._library_learner.record_stream(
                        corr_stream,
                        success=True,
                        tenant_id=eff_tenant,
                        human_reward=max(0.5, float(signal.rating)),
                    )
            elif err:
                notes.append(err)

        # 5. Clarification -> Grounded ConceptNode (MEMBER+)
        if signal.feedback_type == FeedbackType.CLARIFICATION and signal.clarification:
            concept_label = str(signal.clarification.get("concept") or "").strip()
            if concept_label:
                concept_id = f"concept_fb_{_safe_slug(eff_tenant)}_{_safe_slug(concept_label)}"
                concept = ConceptNode(
                    id=concept_id,
                    label=concept_label,
                    definition=str(signal.clarification.get("definition") or signal.comment or ""),
                    domain=str(signal.clarification.get("domain") or ""),
                    provenance=Provenance(
                        created_by="feedback_assimilator",
                        epistemic_modality=EpistemicModality.FACTUAL,
                        allowed_uses=[
                            KnowledgeUsage.LINGUISTIC_STYLE,
                            KnowledgeUsage.FACTUAL_WORLD,
                        ],
                        reason=signal.comment or f"Clarification for '{concept_label}'",
                    ),
                    scope=Scope(tenant_id=eff_tenant),
                    tags=["human_clarification"],
                    properties=dict(signal.clarification),
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=concept.id,
                        node_data=concept.model_dump(mode="json"),
                    )
                )
                created_concept_id = concept.id
                updated_ids.append(concept.id)

        # 6. Hard policy ConstraintNode (ADMIN+ only; Tier 0/1 monotonicity via ConstitutionalVerifier)
        if signal.hard_policy:
            if eff_tier < TrustTier.ADMIN:
                trust_gated = True
                notes.append("Only ADMIN/owner principals may install Tier-2 hard policies.")
            else:
                policy = signal.hard_policy
                cid = str(
                    policy.get("id")
                    or f"constraint_owner_{_safe_slug(eff_tenant)}_{uuid.uuid4().hex[:6]}"
                )
                req_tier = int(policy.get("normative_tier", int(NormativeTier.LOCAL_OWNER_POLICY)))
                cnode = ConstraintNode(
                    id=cid,
                    name=str(policy.get("name") or cid),
                    description=str(policy.get("description") or signal.comment or cid),
                    enforcement="HARD",
                    provenance=Provenance(
                        created_by="feedback_assimilator",
                        epistemic_modality=EpistemicModality.NORMATIVE,
                        allowed_uses=[KnowledgeUsage.NORMATIVE_LAW],
                        reason=signal.comment or "Owner policy feedback",
                    ),
                    scope=Scope(tenant_id=eff_tenant),
                    tags=["owner_policy", "human_feedback"],
                    properties={
                        "normative_tier": req_tier,
                        "capability_patterns": list(policy.get("capability_patterns") or ()),
                        "target_patterns": list(policy.get("target_patterns") or ()),
                        "min_trust_tier": int(policy.get("min_trust_tier", int(TrustTier.MEMBER))),
                        "confirm_below_tier": policy.get("confirm_below_tier"),
                        "confirm_role": str(policy.get("confirm_role") or "ADMIN"),
                        "deny_all": bool(policy.get("deny_all", False)),
                        "enabled": bool(policy.get("enabled", True)),
                    },
                )
                c_op = TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=cnode.id,
                    node_data=cnode.model_dump(mode="json"),
                )
                c_ok, c_reason = self._commit_ops(
                    [c_op],
                    tenant_id=eff_tenant,
                    reason="feedback_hard_policy",
                    extra_metadata={"principal_trust_tier": int(eff_tier)},
                )
                if not c_ok:
                    return FeedbackAssimilationResult(
                        feedback_id=signal.feedback_id,
                        evidence_node_id=ev_id,
                        accepted=False,
                        trust_gated=True,
                        updated_node_ids=updated_ids,
                        created_skill_id=created_skill_id,
                        created_value_id=created_value_id,
                        created_fuzzy_id=created_fuzzy_id,
                        created_concept_id=created_concept_id,
                        reason=c_reason,
                    )
                created_constraint_id = cnode.id
                updated_ids.append(cnode.id)

        if ops:
            ok, commit_msg = self._commit_ops(
                ops,
                tenant_id=eff_tenant,
                reason=f"feedback_assimilate:{signal.feedback_type.value}",
            )
            if not ok:
                return FeedbackAssimilationResult(
                    feedback_id=signal.feedback_id,
                    evidence_node_id=ev_id,
                    accepted=False,
                    trust_gated=trust_gated,
                    reason=commit_msg,
                )

        if self._event_bus is not None:
            self._event_bus.publish(
                KernelEvent(
                    event_type=KernelEventType.FEEDBACK_ASSIMILATED.value,
                    source="feedback_assimilator",
                    data={
                        "feedback_id": signal.feedback_id,
                        "tenant_id": eff_tenant,
                        "evidence_node_id": ev_id,
                        "updated_node_ids": list(updated_ids),
                        "created_skill_id": created_skill_id,
                        "created_constraint_id": created_constraint_id,
                        "created_value_id": created_value_id,
                        "created_fuzzy_id": created_fuzzy_id,
                        "created_concept_id": created_concept_id,
                    },
                )
            )

        return FeedbackAssimilationResult(
            feedback_id=signal.feedback_id,
            evidence_node_id=ev_id,
            accepted=True,
            trust_gated=trust_gated,
            updated_node_ids=updated_ids,
            created_skill_id=created_skill_id,
            created_constraint_id=created_constraint_id,
            created_value_id=created_value_id,
            created_fuzzy_id=created_fuzzy_id,
            created_concept_id=created_concept_id,
            reason=" ".join(notes) or "Feedback assimilated into HCIR.",
        )


__all__ = [
    "FeedbackAssimilator",
    "FeedbackAssimilationResult",
    "FeedbackSignal",
    "FeedbackType",
]

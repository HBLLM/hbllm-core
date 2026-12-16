"""Language-to-Capability Bridge for HBLLM.

Translates language-neutral SemanticFrames (from English, Sinhala, Tamil, etc.)
into typed HCIR capability execution intents, enforcing GovernanceEngine
fail-closed security policies before dispatch.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
from hbllm.hcir.kernel.governance.epistemic_gate import EpistemicSafetyGate
from hbllm.hcir.kernel.governance.governance_engine import (
    GovernanceDecision,
    GovernanceEngine,
    StructuredIntent,
)
from hbllm.hcir.language.core.semantic_frame import (
    FrameType,
    GroundedSemanticFrame,
    SemanticFrame,
    ThematicRole,
)

if TYPE_CHECKING:
    from hbllm.hcir.graph import CognitiveGraph

logger = logging.getLogger(__name__)


@dataclass
class CapabilityDispatchIntent:
    """A typed capability dispatch request derived from natural language."""

    capability_name: str
    action: str
    target: str
    parameters: dict[str, Any] = field(default_factory=dict)
    structured_intent: StructuredIntent = field(default_factory=StructuredIntent)
    is_executable: bool = True
    is_read_only: bool = False
    rejection_reason: str = ""


@dataclass
class BridgeExecutionResult:
    """Result of attempting to dispatch a linguistic command to a capability."""

    is_allowed: bool
    governance_decision: GovernanceDecision
    dispatch_intent: CapabilityDispatchIntent | None = None
    execution_result: dict[str, Any] | None = None
    error_message: str = ""
    status: str = "allowed"

    @property
    def decision(self) -> GovernanceDecision:
        return self.governance_decision


_PERIMETER_TARGET_TOKENS: frozenset[str] = frozenset(
    {"door", "gate", "entrance", "lock", "safe", "vault"}
)
_ACTUATOR_TARGET_TOKENS: frozenset[str] = frozenset(
    {"arm", "robot", "gripper", "actuator", "manipulator"}
)
_PERIMETER_VERBS: frozenset[str] = frozenset(
    {"open", "unlock", "lock", "close", "shut", "seal", "unseal"}
)
_ACTUATOR_VERBS: frozenset[str] = frozenset(
    {
        "rotate",
        "swing",
        "move",
        "push",
        "pull",
        "drive",
        "lift",
        "lower",
        "raise",
        "place",
        "grab",
        "drop",
        "turn",
        "activate",
        "deactivate",
        "start",
        "stop",
        "run",
        "execute",
        "trigger",
        "engage",
        "reset",
        "restart",
        "halt",
    }
)
_READ_ONLY_VERBS: frozenset[str] = frozenset(
    {
        "check",
        "inspect",
        "status",
        "verify",
        "read",
        "list",
        "show",
        "describe",
        "query",
        "monitor",
        "search",
        "find",
        "locate",
        "get",
    }
)
_GENERIC_CONTROL_VERBS: frozenset[str] = frozenset(
    {"operate", "use", "engage", "activate", "trigger"}
)
_RESERVED_BRIDGE_KEYS: frozenset[str] = frozenset(
    {"action", "target", "grounded_entity_ids", "intent", "polarity"}
)


class LanguageCapabilityBridge:
    """Connects language comprehension to governed capability dispatch."""

    def __init__(
        self,
        governance_engine: GovernanceEngine | None = None,
        capability_resolver: CapabilityResolver | None = None,
        graph: CognitiveGraph | None = None,
        epistemic_gate: EpistemicSafetyGate | None = None,
    ) -> None:
        self._gov = governance_engine or GovernanceEngine(
            graph=graph, epistemic_gate=epistemic_gate
        )
        if epistemic_gate is not None and self._gov.epistemic_gate is None:
            self._gov.attach_epistemic_gate(epistemic_gate)
        elif graph is not None and self._gov.epistemic_gate is None:
            self._gov.attach_epistemic_gate(EpistemicSafetyGate(graph=graph))
        self._resolver = capability_resolver

    def compile_intent(
        self,
        frame: SemanticFrame | GroundedSemanticFrame,
    ) -> CapabilityDispatchIntent:
        """Compile a SemanticFrame into a typed CapabilityDispatchIntent."""
        base_frame = frame.frame if isinstance(frame, GroundedSemanticFrame) else frame

        predicate = (base_frame.predicate or "").lower().strip()
        patient_ref = (
            base_frame.get_role(ThematicRole.PATIENT)
            or base_frame.get_role(ThematicRole.THEME)
            or base_frame.get_role(ThematicRole.DESTINATION)
        )
        target_name = ((patient_ref.concept_name or "") if patient_ref else "").lower().strip()
        target_tokens = set(re.findall(r"[a-z0-9]+", target_name))
        meta = getattr(base_frame, "metadata", None)
        polarity = getattr(meta, "polarity", True)
        evidentiality = str(getattr(meta, "evidentiality", "direct") or "direct").lower()

        structured_intent = StructuredIntent(
            action=predicate,
            target=target_name,
        )

        grounded_entity_ids: list[str] = []
        if isinstance(frame, GroundedSemanticFrame):
            grounded_entity_ids = list(frame.grounded_entities.values())

        def _make_params(cap: str, act: str) -> dict[str, Any]:
            p: dict[str, Any] = {
                "action": act,
                "target": target_name,
                "polarity": bool(polarity),
                "evidentiality": evidentiality,
            }
            if grounded_entity_ids:
                p["grounded_entity_ids"] = grounded_entity_ids
            return p

        # 1. Fail-closed on invalid frame types & grounding errors
        if base_frame.is_error or base_frame.frame_type in (
            FrameType.ERROR,
            FrameType.ASSERTION,
            FrameType.SOCIAL,
        ):
            reason = (
                base_frame.error_detail
                or f"Frame type '{base_frame.frame_type.value}' is not an executable command"
            )
            return CapabilityDispatchIntent(
                capability_name="invalid_frame",
                action=predicate or "invalid",
                target=target_name,
                parameters=_make_params("invalid_frame", predicate or "invalid"),
                structured_intent=structured_intent,
                is_executable=False,
                is_read_only=False,
                rejection_reason=reason,
            )

        if isinstance(frame, GroundedSemanticFrame) and not frame.grounding_success:
            reason = frame.grounding_error_detail or "GroundedSemanticFrame failed grounding"
            return CapabilityDispatchIntent(
                capability_name="ungrounded_command",
                action=predicate or "ungrounded",
                target=target_name,
                parameters=_make_params("ungrounded_command", predicate or "ungrounded"),
                structured_intent=structured_intent,
                is_executable=False,
                is_read_only=False,
                rejection_reason=reason,
            )

        # 2. QUERY frames and read-only diagnostic commands ALWAYS route to environment_query
        if base_frame.frame_type == FrameType.QUERY or predicate in _READ_ONLY_VERBS:
            action = "query" if base_frame.frame_type == FrameType.QUERY else predicate
            return CapabilityDispatchIntent(
                capability_name="environment_query",
                action=action,
                target=target_name,
                parameters=_make_params("environment_query", action),
                structured_intent=structured_intent,
                is_executable=True,
                is_read_only=True,
            )

        # 3. Map validated physical / domain verbs strictly (no arbitrary unknown-verb execution)
        if predicate in _PERIMETER_VERBS or (
            predicate in _GENERIC_CONTROL_VERBS and bool(target_tokens & _PERIMETER_TARGET_TOKENS)
        ):
            cap_name = "perimeter_control"
            action = predicate or "open"
        elif predicate in _ACTUATOR_VERBS or (
            predicate in _GENERIC_CONTROL_VERBS and bool(target_tokens & _ACTUATOR_TARGET_TOKENS)
        ):
            cap_name = "actuator_control"
            action = predicate or "actuate"
        else:
            from hbllm.hcir.kernel.command_dispatcher import VERB_CAPABILITY_MAP

            known_cap = VERB_CAPABILITY_MAP.get(predicate)
            if known_cap is not None:
                cap_name = known_cap
                action = predicate
            else:
                return CapabilityDispatchIntent(
                    capability_name="unmapped_action",
                    action=predicate or "unknown",
                    target=target_name,
                    parameters=_make_params("unmapped_action", predicate or "unknown"),
                    structured_intent=structured_intent,
                    is_executable=False,
                    is_read_only=False,
                    rejection_reason=f"Unmapped or unknown command verb '{predicate}'",
                )

        return CapabilityDispatchIntent(
            capability_name=cap_name,
            action=action,
            target=target_name,
            parameters=_make_params(cap_name, action),
            structured_intent=structured_intent,
            is_executable=True,
            is_read_only=False,
        )

    async def execute_language_command(
        self,
        frame: SemanticFrame | GroundedSemanticFrame,
        context: dict[str, Any] | None = None,
    ) -> BridgeExecutionResult:
        """Evaluate linguistic intent under GovernanceEngine and execute if safe."""
        eval_ctx = dict(context or {})
        dispatch_intent = self.compile_intent(frame)

        # Fail closed on non-executable frames, ungrounded targets, or unmapped verbs
        if not dispatch_intent.is_executable:
            violations = [dispatch_intent.rejection_reason or "Command frame is not executable."]
            decision = GovernanceDecision(allowed=False, violations=violations)
            return BridgeExecutionResult(
                is_allowed=False,
                governance_decision=decision,
                dispatch_intent=dispatch_intent,
                error_message="; ".join(violations),
                status="rejected",
            )

        # Fail closed on negated command polarity ("Do not open the door.")
        if dispatch_intent.parameters.get("polarity", True) is False:
            violations = [
                f"Negated command polarity is blocked fail-closed for '{dispatch_intent.action} {dispatch_intent.target}'."
            ]
            decision = GovernanceDecision(allowed=False, violations=violations)
            return BridgeExecutionResult(
                is_allowed=False,
                governance_decision=decision,
                dispatch_intent=dispatch_intent,
                error_message="; ".join(violations),
                status="rejected",
            )

        # Fail closed on reported / quoted / conditional evidentiality
        evidentiality = str(dispatch_intent.parameters.get("evidentiality", "direct") or "direct")
        if evidentiality in {"reported", "quoted", "hearsay", "conditional", "hypothetical"}:
            violations = [
                f"Non-direct evidentiality '{evidentiality}' cannot trigger live execution."
            ]
            decision = GovernanceDecision(allowed=False, violations=violations)
            return BridgeExecutionResult(
                is_allowed=False,
                governance_decision=decision,
                dispatch_intent=dispatch_intent,
                error_message="; ".join(violations),
                status="rejected",
            )

        safe_ctx = {k: v for k, v in eval_ctx.items() if k not in _RESERVED_BRIDGE_KEYS}
        if "grounded_entity_ids" in dispatch_intent.parameters:
            safe_ctx.setdefault(
                "grounded_entity_ids", dispatch_intent.parameters["grounded_entity_ids"]
            )

        # Compiled intent parameters always take precedence over caller context
        call_args = {**safe_ctx, **dispatch_intent.parameters}
        call_args["intent"] = dispatch_intent.structured_intent

        decision = self._gov.evaluate_execution(
            capability_name=dispatch_intent.capability_name,
            arguments=call_args,
            context=safe_ctx,
        )

        if not decision.allowed:
            logger.warning(
                "Governance blocked linguistic command '%s %s': %s",
                dispatch_intent.action,
                dispatch_intent.target,
                decision.violations,
            )
            return BridgeExecutionResult(
                is_allowed=False,
                governance_decision=decision,
                dispatch_intent=dispatch_intent,
                error_message="; ".join(decision.violations),
                status="blocked",
            )

        exec_res: dict[str, Any] | None = None
        if self._resolver is not None:
            exec_res = await self._resolver.resolve_and_execute(
                capability_name=dispatch_intent.capability_name,
                params=call_args,
            )

        return BridgeExecutionResult(
            is_allowed=True,
            governance_decision=decision,
            dispatch_intent=dispatch_intent,
            execution_result=exec_res,
            status="allowed",
        )

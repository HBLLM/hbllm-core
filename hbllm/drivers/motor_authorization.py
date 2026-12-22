"""Motor-action gateway authorization helpers extracted from CognitiveBlackbox (MM-022 / CU-R07)."""

from __future__ import annotations

import logging
from typing import Any

from hbllm.drivers.base import DriverAction, DriverFeedback

logger = logging.getLogger(__name__)


def authorize_motor_decision(
    raw_chosen: DriverAction,
    *,
    available_actions: list[DriverAction],
    bridge: Any,
    source_id: str,
    observed_sources: set[str],
    tenant_id: str,
) -> DriverAction:
    """Copy *raw_chosen* and bind a single-use gateway receipt when authorized."""
    from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
    from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState

    chosen = DriverAction(
        action_id=raw_chosen.action_id,
        semantic_intent=raw_chosen.semantic_intent,
        parameters=dict(raw_chosen.parameters or {}),
        confidence=raw_chosen.confidence,
    )
    act_name = chosen.semantic_intent.strip() if chosen.semantic_intent else str(chosen.action_id)
    action_digest = ActionValidationGateway.compute_action_digest(
        chosen.action_id, chosen.semantic_intent, chosen.parameters
    )
    is_declared = any(a.action_id == chosen.action_id for a in available_actions)
    observed_device_id = source_id if source_id in observed_sources else ""
    eff_tenant = str(tenant_id or "default")

    if bridge is None:
        chosen.authorization_token = None
        chosen.authorization_metadata = {
            "authorized": False,
            "rejected": True,
            "rejection_reasons": ["No grounding bridge attached for actuator authorization"],
        }
        return chosen

    try:
        auth_act, rej = bridge.process_motor(
            ctx=None,
            proposed_action=act_name,
            action_data=dict(chosen.parameters),
            tenant_id=eff_tenant,
            principal_id="",
            action_context={
                "discrete_action_declared": is_declared,
                "action_id": chosen.action_id,
                "observed_device_id": observed_device_id,
                "action_digest": action_digest,
                "source_id": source_id,
            },
        )
        rec = bridge.state.last_execution_record
        if (
            rej is not None
            or auth_act is None
            or rec is None
            or rec.state != ActionLifecycleState.DISPATCHED
        ):
            reasons = list(
                (rej or {}).get(
                    "rejection_reasons",
                    [
                        rec.error_message
                        if rec is not None and rec.error_message
                        else "Gateway authorization denied"
                    ],
                )
            )
            logger.warning(
                "CognitiveBlackbox[%s]: Action %s denied by gateway: %s",
                source_id,
                act_name,
                reasons,
            )
            chosen.authorization_token = None
            chosen.authorization_metadata = {
                "authorized": False,
                "rejected": True,
                "rejection_reasons": reasons,
            }
        else:
            chosen.authorization_token = rec
            chosen.authorization_metadata = {
                "authorized": True,
                "intent_id": rec.intent_id,
                "payload_id": rec.payload_id,
                "validation_id": rec.validation_id,
                "dispatch_mac": rec.dispatch_mac,
                "action_digest": action_digest,
            }
    except Exception as exc:
        logger.warning("SGE grounding_bridge.process_motor error: %s", exc)
        chosen.authorization_token = None
        chosen.authorization_metadata = {
            "authorized": False,
            "rejected": True,
            "rejection_reasons": [str(exc)],
        }
    return chosen


def verify_and_consume_motor_dispatch(
    action: DriverAction,
    *,
    bridge: Any,
    tenant_id: str,
    principal_id: str = "",
) -> tuple[bool, str]:
    """Verify and consume single-use gateway authorization before physical actuator send."""
    from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway

    if bridge is None:
        return False, "No grounding bridge attached for actuator authorization"
    eff_tenant = str(tenant_id or "default")
    action_digest = ActionValidationGateway.compute_action_digest(
        action.action_id,
        action.semantic_intent,
        dict(action.parameters or {}),
    )
    return bridge.gateway.consume_actuator_dispatch(
        action.authorization_token,
        action_digest=action_digest,
        tenant_id=eff_tenant,
        principal_id=principal_id,
    )


def report_motor_execution_outcome(
    action: DriverAction,
    feedback: DriverFeedback,
    *,
    bridge: Any,
) -> None:
    """Report execution outcome to SGE grounding bridge strictly for correlated dispatches."""
    from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState

    if not (feedback.info or {}).get("driver_dispatched", True) or bridge is None:
        return
    try:
        rec = bridge.state.last_execution_record
        tok = action.authorization_token
        tok_matches = tok is None or getattr(tok, "intent_id", None) == getattr(
            rec, "intent_id", None
        )
        if rec is not None and rec.state == ActionLifecycleState.DISPATCHED and tok_matches:
            bridge.state.last_execution_record = bridge.gateway.report_execution(
                rec,
                success=feedback.success,
            )
    except Exception as exc:
        logger.warning("SGE gateway report_execution error: %s", exc)

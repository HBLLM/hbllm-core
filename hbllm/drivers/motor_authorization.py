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
) -> Any:
    """Report execution outcome strictly for correlated, genuinely dispatched operations."""
    from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState

    info = feedback.info or {}
    if (
        not bool(info.get("driver_dispatched", False))
        or info.get("operation_state") in ("unknown", "denied")
        or bridge is None
    ):
        return None
    tok = action.authorization_token
    tok_intent_id = getattr(tok, "intent_id", None) if tok is not None else None
    tok_val_id = getattr(tok, "validation_id", None) if tok is not None else None
    if not tok_intent_id or not tok_val_id:
        return None
    try:
        pending = getattr(bridge.state, "pending_execution_records", None)
        rec = pending.get(tok_intent_id) if isinstance(pending, dict) else None
        if rec is None:
            last_rec = bridge.state.last_execution_record
            if last_rec is not None and last_rec.intent_id == tok_intent_id:
                rec = last_rec
        if (
            rec is not None
            and rec.state == ActionLifecycleState.DISPATCHED
            and rec.intent_id == tok_intent_id
            and rec.validation_id == tok_val_id
        ):
            reported = bridge.gateway.report_execution(rec, success=bool(feedback.success))
            if isinstance(pending, dict):
                pending[tok_intent_id] = reported
            if (
                bridge.state.last_execution_record is not None
                and bridge.state.last_execution_record.intent_id == tok_intent_id
            ):
                bridge.state.last_execution_record = reported
            return reported
    except Exception as exc:
        logger.warning("SGE gateway report_execution error: %s", exc)
    return None

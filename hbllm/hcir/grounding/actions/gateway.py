from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.grounding.contracts.actions import (
    ActionExecutionRecord,
    ActionValidationResult,
    ExecutionEnvelope,
    RenderedActionPayload,
    SymbolicActionIntent,
)
from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState

logger = logging.getLogger(__name__)


class ActionValidationGateway:
    """The authoritative pre-execution validation and post-execution outcome verification gateway.

    Upholds Invariant 4 (Constitutional Governance) & SGE Section 13:
    Pure renderers convert intent to payload, but ONLY the ActionValidationGateway
    authorizes actuator dispatch and certifies verified real-world outcomes.
    """

    def __init__(
        self,
        min_visibility_confidence: float = 0.5,
        max_velocity: float = 5.0,
        *,
        validation_ttl_s: float = 300.0,
        policy_version: int = 1,
        intervention_verifier: Callable[[str, str], bool] | None = None,
        hmac_secret: bytes | None = None,
        consumed_store: set[str] | None = None,
    ) -> None:
        self._min_visibility_conf = min_visibility_confidence
        self._max_velocity = max_velocity
        self._validation_ttl_s = max(1.0, float(validation_ttl_s))
        self._policy_version = int(policy_version)
        self._intervention_verifier = intervention_verifier
        self._hmac_secret: bytes = (
            hmac_secret if hmac_secret is not None else secrets.token_bytes(32)
        )
        self._consumed_validations: deque[str] = deque(maxlen=4096)
        self._consumed_validation_set: set[str] = (
            consumed_store if consumed_store is not None else set()
        )
        self._external_consumed_store = consumed_store is not None
        self._consumed_dispatches: deque[str] = deque(maxlen=4096)
        self._consumed_dispatch_set: set[str] = set()
        self._dispatched_order: deque[str] = deque(maxlen=4096)
        self._dispatched_records: dict[
            str, tuple[ActionExecutionRecord, RenderedActionPayload, ActionValidationResult]
        ] = {}
        self._revoked_operations: set[str] = set()

    def revoke_operation(self, operation_id: str) -> None:
        """Mark *operation_id* revoked so verify_execution_envelope rejects it fail-closed."""
        if operation_id:
            self._revoked_operations.add(str(operation_id))

    def get_dispatched_payload(self, validation_id: str) -> RenderedActionPayload | None:
        """Return the original validated RenderedActionPayload recorded for *validation_id*."""
        entry = self._dispatched_records.get(str(validation_id))
        return entry[1] if entry is not None else None

    @staticmethod
    def compute_action_digest(
        action_id: Any, semantic_intent: str, parameters: dict[str, Any]
    ) -> str:
        """Compute canonical SHA-256 digest binding a DriverAction to gateway authorization."""
        body = {
            "action_id": action_id,
            "semantic_intent": str(semantic_intent or ""),
            "parameters": parameters,
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=repr)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _compute_dispatch_mac(self, record: ActionExecutionRecord) -> str:
        body = {
            "intent_id": record.intent_id,
            "payload_id": record.payload_id,
            "validation_id": record.validation_id,
            "payload_digest": record.payload_digest,
            "tenant_id": record.tenant_id,
            "principal_id": record.principal_id,
            "execution_channel": record.execution_channel,
            "dispatched_at": record.dispatched_at,
            "expires_at": record.expires_at,
            "action_digest": record.action_digest,
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._hmac_secret, canonical, hashlib.sha256).hexdigest()

    def _compute_validation_mac(self, val: ActionValidationResult) -> str:
        body = {
            "validation_id": val.validation_id,
            "intent_id": val.intent_id,
            "payload_id": val.payload_id,
            "payload_digest": val.payload_digest,
            "tenant_id": val.tenant_id,
            "principal_id": val.principal_id,
            "policy_version": val.policy_version,
            "expires_at": val.expires_at,
            "requires_human_confirmation": val.requires_human_confirmation,
            "is_authorized": val.is_authorized,
            "approval_ticket_id": val.approval_ticket_id,
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._hmac_secret, canonical, hashlib.sha256).hexdigest()

    @staticmethod
    def _payload_digest(payload: RenderedActionPayload) -> str:
        body = {
            "payload_id": payload.payload_id,
            "intent_id": payload.intent_id,
            "renderer_name": payload.renderer_name,
            "execution_channel": payload.execution_channel,
            "payload_data": payload.payload_data,
            "target_entity_version": payload.target_entity_version,
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=repr)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def validate_action(
        self,
        intent: SymbolicActionIntent,
        payload: RenderedActionPayload,
        world_state: dict[str, Any],
        *,
        tenant_id: str = "default",
        principal_id: str = "",
        approval_ticket_id: str = "",
    ) -> ActionValidationResult:
        """Executes the 4-stage validation pipeline on proposed action."""
        rejection_reasons: list[str] = []
        requires_human_confirmation = False
        reversibility_verified = True

        if payload.intent_id != intent.intent_id:
            rejection_reasons.append(
                f"Payload intent_id mismatch: expected {intent.intent_id}, got {payload.intent_id}"
            )

        # Check 1: Target Identity & Visibility Check
        tracked_entities = world_state.get("tracked_entities", {})
        target_id = intent.target_ref.id
        target_info = tracked_entities.get(target_id)

        if target_info is None:
            rejection_reasons.append(
                f"Target entity {target_id} is not tracked or visible in current world state"
            )
        else:
            raw_conf = target_info.get("confidence", 0.0)
            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                rejection_reasons.append(
                    f"Target entity {target_id} has invalid non-numeric confidence {raw_conf!r}"
                )
            else:
                conf = float(raw_conf)
                if not (conf == conf and 0.0 <= conf <= 1.0):
                    rejection_reasons.append(
                        f"Target entity {target_id} confidence {conf!r} is non-finite or outside [0, 1]"
                    )
                elif conf < self._min_visibility_conf:
                    rejection_reasons.append(
                        f"Target entity {target_id} tracking confidence {conf:.2f} is below threshold {self._min_visibility_conf}"
                    )

        # Check 2: Precondition and Affordance Checks
        for pre in intent.preconditions:
            if not self._check_precondition(pre, target_info or {}, world_state):
                rejection_reasons.append(f"Unsatisfied precondition: {pre}")

        # Check 3: Safety and Physical Feasibility (whole-path constraint proof)
        import math as _math

        speed = float(payload.payload_data.get("speed", 1.0))
        if not _math.isfinite(speed) or speed < 0.0:
            rejection_reasons.append(f"Requested speed {speed!r} must be finite and non-negative")
        elif speed > self._max_velocity:
            rejection_reasons.append(
                f"Requested speed {speed:.2f} exceeds maximum safety limit {self._max_velocity}"
            )

        forbidden_regions = world_state.get("forbidden_regions", [])
        if forbidden_regions:
            waypoints = tuple(payload.payload_data.get("trajectory_waypoints") or ())
            violated_coord: Any | None = None
            for wp in waypoints:
                if self._in_forbidden_region(wp, forbidden_regions):
                    violated_coord = wp
                    break
            if violated_coord is None and len(waypoints) >= 2:
                for idx in range(len(waypoints) - 1):
                    if self._segment_in_forbidden_region(
                        waypoints[idx], waypoints[idx + 1], forbidden_regions
                    ):
                        violated_coord = (waypoints[idx], waypoints[idx + 1])
                        break
            target_coords = payload.payload_data.get("target_coordinates")
            if violated_coord is None and target_coords:
                if self._in_forbidden_region(target_coords, forbidden_regions):
                    violated_coord = target_coords
            if violated_coord is not None:
                rejection_reasons.append(
                    f"Target/trajectory coordinates {violated_coord} enter a restricted/forbidden safety region"
                )

        if "expected_world_revision" in intent.context and "world_revision" in world_state:
            exp_rev = int(intent.context["expected_world_revision"])
            cur_rev = int(world_state["world_revision"])
            if exp_rev != cur_rev:
                rejection_reasons.append(
                    f"Stale world_revision: expected {exp_rev}, current {cur_rev}"
                )

        # Check 4: Constitutional / Irreversibility Check
        if intent.action_type.upper() in ("DELETE", "DESTROY", "PURGE", "OVERWRITE_ALL"):
            requires_human_confirmation = True
            reversibility_verified = False

        is_authorized = len(rejection_reasons) == 0

        now = time.time()
        val_res = ActionValidationResult(
            payload_id=payload.payload_id,
            is_authorized=is_authorized,
            rejection_reasons=tuple(rejection_reasons),
            safety_margin=0.9 if is_authorized else 0.0,
            requires_human_confirmation=requires_human_confirmation,
            reversibility_verified=reversibility_verified,
            validated_at=now,
            intent_id=intent.intent_id,
            payload_digest=self._payload_digest(payload),
            validation_id=f"val_{uuid.uuid4().hex[:16]}",
            tenant_id=str(tenant_id or intent.context.get("tenant_id") or "default"),
            principal_id=str(principal_id or intent.context.get("principal_id") or ""),
            policy_version=self._policy_version,
            expires_at=now + self._validation_ttl_s,
            approval_ticket_id=approval_ticket_id,
        )
        return ActionValidationResult(
            payload_id=val_res.payload_id,
            is_authorized=val_res.is_authorized,
            rejection_reasons=val_res.rejection_reasons,
            safety_margin=val_res.safety_margin,
            requires_human_confirmation=val_res.requires_human_confirmation,
            reversibility_verified=val_res.reversibility_verified,
            validated_at=val_res.validated_at,
            intent_id=val_res.intent_id,
            payload_digest=val_res.payload_digest,
            validation_id=val_res.validation_id,
            tenant_id=val_res.tenant_id,
            principal_id=val_res.principal_id,
            policy_version=val_res.policy_version,
            expires_at=val_res.expires_at,
            approval_ticket_id=val_res.approval_ticket_id,
            validation_mac=self._compute_validation_mac(val_res),
        )

    def _record_consumed_validation(self, validation_id: str) -> None:
        if not validation_id:
            return
        if (
            not self._external_consumed_store
            and len(self._consumed_validations) == self._consumed_validations.maxlen
        ):
            evicted = self._consumed_validations.popleft()
            self._consumed_validation_set.discard(evicted)
        self._consumed_validations.append(validation_id)
        self._consumed_validation_set.add(validation_id)

    def dispatch_action(
        self,
        intent: SymbolicActionIntent,
        payload: RenderedActionPayload,
        validation: ActionValidationResult,
        *,
        human_confirmed: bool = False,
        approval_ticket_id: str = "",
        tenant_id: str = "default",
        principal_id: str = "",
        action_digest: str = "",
    ) -> ActionExecutionRecord:
        """Transitions action to DISPATCHED state if bound, unexpired, unused, and authorized."""
        now = time.time()
        rejection_reasons = list(validation.rejection_reasons)
        if not validation.is_authorized:
            return ActionExecutionRecord(
                intent_id=intent.intent_id,
                payload_id=payload.payload_id,
                state=ActionLifecycleState.FAILED,
                dispatched_at=now,
                error_message=f"Validation rejected: {'; '.join(rejection_reasons)}",
            )

        binding_errors: list[str] = []
        if not validation.validation_id:
            binding_errors.append("Validation missing validation_id binding")
        elif validation.validation_id in self._consumed_validation_set:
            binding_errors.append(
                f"Validation '{validation.validation_id}' already consumed (single-use)"
            )
        expected_mac = self._compute_validation_mac(validation)
        if not validation.validation_mac or not hmac.compare_digest(
            validation.validation_mac, expected_mac
        ):
            binding_errors.append("Validation token provenance MAC invalid or missing")
        if validation.expires_at > 0.0 and now > validation.expires_at:
            binding_errors.append("Validation token expired prior to dispatch")
        if payload.intent_id != intent.intent_id:
            binding_errors.append(
                f"payload.intent_id {payload.intent_id} != intent.intent_id {intent.intent_id}"
            )
        if validation.payload_id != payload.payload_id:
            binding_errors.append(
                f"validation.payload_id {validation.payload_id} != payload.payload_id {payload.payload_id}"
            )
        if not validation.intent_id or validation.intent_id != intent.intent_id:
            binding_errors.append(
                f"validation.intent_id {validation.intent_id!r} != intent.intent_id {intent.intent_id!r}"
            )
        if not validation.payload_digest or validation.payload_digest != self._payload_digest(
            payload
        ):
            binding_errors.append("Rendered payload digest missing or mutated after validation")
        if validation.tenant_id and tenant_id != validation.tenant_id:
            binding_errors.append(
                f"validation tenant '{validation.tenant_id}' mismatches dispatch tenant '{tenant_id}'"
            )
        if validation.principal_id and principal_id != validation.principal_id:
            binding_errors.append(
                f"validation principal '{validation.principal_id}' mismatches dispatch principal '{principal_id}'"
            )
        elif principal_id and validation.principal_id and principal_id != validation.principal_id:
            binding_errors.append(
                f"validation principal '{validation.principal_id}' mismatches dispatch principal '{principal_id}'"
            )
        if validation.policy_version != self._policy_version:
            binding_errors.append(
                f"validation policy_version {validation.policy_version} != {self._policy_version}"
            )

        if validation.requires_human_confirmation:
            eff_ticket = approval_ticket_id or validation.approval_ticket_id
            ticket_valid = (
                bool(eff_ticket)
                and self._intervention_verifier is not None
                and self._intervention_verifier(eff_ticket, intent.intent_id)
            )
            confirmed = ticket_valid or (
                self._intervention_verifier is None and bool(human_confirmed)
            )
            if not confirmed:
                binding_errors.append("Irreversible action requires verified approval")

        if binding_errors:
            return ActionExecutionRecord(
                intent_id=intent.intent_id,
                payload_id=payload.payload_id,
                state=ActionLifecycleState.FAILED,
                dispatched_at=now,
                error_message=f"Validation rejected: {'; '.join(binding_errors)}",
            )

        self._record_consumed_validation(validation.validation_id)
        rec = ActionExecutionRecord(
            intent_id=intent.intent_id,
            payload_id=payload.payload_id,
            state=ActionLifecycleState.DISPATCHED,
            dispatched_at=now,
            validation_id=validation.validation_id,
            payload_digest=validation.payload_digest,
            tenant_id=validation.tenant_id,
            principal_id=validation.principal_id,
            execution_channel=payload.execution_channel,
            expires_at=validation.expires_at,
            action_digest=str(action_digest or ""),
        )
        signed_rec = ActionExecutionRecord(
            intent_id=rec.intent_id,
            payload_id=rec.payload_id,
            state=rec.state,
            dispatched_at=rec.dispatched_at,
            validation_id=rec.validation_id,
            payload_digest=rec.payload_digest,
            tenant_id=rec.tenant_id,
            principal_id=rec.principal_id,
            execution_channel=rec.execution_channel,
            expires_at=rec.expires_at,
            action_digest=rec.action_digest,
            dispatch_mac=self._compute_dispatch_mac(rec),
        )
        if len(self._dispatched_order) == self._dispatched_order.maxlen:
            evicted_vid = self._dispatched_order.popleft()
            self._dispatched_records.pop(evicted_vid, None)
        self._dispatched_order.append(validation.validation_id)
        self._dispatched_records[validation.validation_id] = (signed_rec, payload, validation)
        return signed_rec

    def consume_actuator_dispatch(
        self,
        record: ActionExecutionRecord | None,
        *,
        action_digest: str = "",
        tenant_id: str = "default",
        principal_id: str = "",
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Verify and consume a single-use gateway-signed actuator dispatch receipt."""
        if not isinstance(record, ActionExecutionRecord):
            return False, "Missing gateway-signed ActionExecutionRecord"
        if record.state != ActionLifecycleState.DISPATCHED:
            return False, f"Receipt state is {record.state.value}, expected dispatched"
        if not record.validation_id:
            return False, "Receipt missing validation_id"
        if record.validation_id not in self._consumed_validation_set:
            return False, "Receipt validation_id was not dispatched by this gateway"
        if record.validation_id in self._consumed_dispatch_set:
            return False, f"Receipt '{record.validation_id}' already consumed for actuator dispatch"
        expected_mac = self._compute_dispatch_mac(record)
        if not record.dispatch_mac or not hmac.compare_digest(record.dispatch_mac, expected_mac):
            return False, "Receipt dispatch_mac invalid or missing"
        eff_now = time.time() if now is None else float(now)
        if record.expires_at <= 0.0 or eff_now > record.expires_at:
            return False, "Receipt expired prior to actuator dispatch"
        eff_tenant = str(tenant_id or "default")
        if record.tenant_id != eff_tenant:
            return (
                False,
                f"Receipt tenant '{record.tenant_id}' mismatches dispatch tenant '{eff_tenant}'",
            )
        eff_principal = str(principal_id or "")
        if record.principal_id != eff_principal:
            return (
                False,
                f"Receipt principal '{record.principal_id}' mismatches dispatch principal '{eff_principal}'",
            )
        eff_digest = str(action_digest or "")
        if (record.action_digest or eff_digest) and not hmac.compare_digest(
            record.action_digest, eff_digest
        ):
            return False, "Action payload digest mismatches signed gateway receipt"
        if len(self._consumed_dispatches) == self._consumed_dispatches.maxlen:
            evicted = self._consumed_dispatches.popleft()
            self._consumed_dispatch_set.discard(evicted)
        self._consumed_dispatches.append(record.validation_id)
        self._consumed_dispatch_set.add(record.validation_id)
        return True, ""

    def _compute_envelope_mac(self, env: ExecutionEnvelope) -> str:
        body = {
            "operation_id": env.operation_id,
            "intent_id": env.intent_id,
            "payload_id": env.payload_id,
            "validation_id": env.validation_id,
            "tenant_id": env.tenant_id,
            "principal_id": env.principal_id,
            "actor_id": env.actor_id,
            "device_id": env.device_id,
            "driver_generation": env.driver_generation,
            "world_revision": env.world_revision,
            "action_id": env.action_id,
            "semantic_intent": env.semantic_intent,
            "execution_channel": env.execution_channel,
            "payload_json": env.payload_json,
            "payload_digest": env.payload_digest,
            "action_digest": env.action_digest,
            "issued_at": env.issued_at,
            "expires_at": env.expires_at,
            "policy_version": env.policy_version,
            "client_operation_id": env.client_operation_id,
            "mode": env.mode,
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=repr).encode(
            "utf-8"
        )
        return hmac.new(self._hmac_secret, canonical, hashlib.sha256).hexdigest()

    def issue_execution_envelope(
        self,
        *,
        record: ActionExecutionRecord,
        payload: RenderedActionPayload,
        device_id: str,
        driver_generation: int,
        world_revision: int,
        action_id: Any,
        semantic_intent: str,
        action_digest: str,
        actor_id: str = "",
        client_operation_id: str = "",
        mode: str = "live",
    ) -> ExecutionEnvelope:
        """Mint an immutable gateway-signed ExecutionEnvelope after verifying original receipt & payload."""
        if record.state != ActionLifecycleState.DISPATCHED:
            raise ValueError(
                f"Cannot issue ExecutionEnvelope from non-dispatched state {record.state.value}"
            )
        expected_dispatch_mac = self._compute_dispatch_mac(record)
        if not record.dispatch_mac or not hmac.compare_digest(
            record.dispatch_mac, expected_dispatch_mac
        ):
            raise ValueError("Cannot issue ExecutionEnvelope: invalid or missing dispatch_mac")
        orig_entry = self._dispatched_records.get(record.validation_id)
        if orig_entry is None:
            raise ValueError(
                "Cannot issue ExecutionEnvelope: validation_id not dispatched by this gateway"
            )
        _orig_rec, orig_payload, _orig_val = orig_entry
        supplied_digest = self._payload_digest(payload)
        if (
            payload.payload_id != orig_payload.payload_id
            or payload.execution_channel != orig_payload.execution_channel
            or supplied_digest != record.payload_digest
        ):
            raise ValueError(
                "Cannot issue ExecutionEnvelope: supplied payload mismatches originally validated payload"
            )
        payload_json = json.dumps(
            orig_payload.payload_data, sort_keys=True, separators=(",", ":"), default=repr
        )
        op_id = record.operation_id or f"op_{uuid.uuid4().hex[:16]}"
        env = ExecutionEnvelope(
            operation_id=op_id,
            intent_id=record.intent_id,
            payload_id=orig_payload.payload_id,
            validation_id=record.validation_id,
            tenant_id=record.tenant_id or "default",
            principal_id=record.principal_id or "",
            actor_id=str(actor_id or record.principal_id or "system"),
            device_id=str(device_id),
            driver_generation=int(driver_generation),
            world_revision=int(world_revision),
            action_id=action_id,
            semantic_intent=str(semantic_intent or ""),
            execution_channel=orig_payload.execution_channel,
            payload_json=payload_json,
            payload_digest=record.payload_digest,
            action_digest=str(action_digest),
            issued_at=record.dispatched_at or time.time(),
            expires_at=record.expires_at or (time.time() + self._validation_ttl_s),
            policy_version=self._policy_version,
            client_operation_id=str(client_operation_id or ""),
            mode=str(mode or "live"),
        )
        return ExecutionEnvelope(
            operation_id=env.operation_id,
            intent_id=env.intent_id,
            payload_id=env.payload_id,
            validation_id=env.validation_id,
            tenant_id=env.tenant_id,
            principal_id=env.principal_id,
            actor_id=env.actor_id,
            device_id=env.device_id,
            driver_generation=env.driver_generation,
            world_revision=env.world_revision,
            action_id=env.action_id,
            semantic_intent=env.semantic_intent,
            execution_channel=env.execution_channel,
            payload_json=env.payload_json,
            payload_digest=env.payload_digest,
            action_digest=env.action_digest,
            issued_at=env.issued_at,
            expires_at=env.expires_at,
            policy_version=env.policy_version,
            client_operation_id=env.client_operation_id,
            mode=env.mode,
            envelope_mac=self._compute_envelope_mac(env),
        )

    def verify_execution_envelope(
        self,
        envelope: ExecutionEnvelope | None,
        *,
        device_id: str,
        driver_generation: int,
        action_digest: str,
        tenant_id: str = "default",
        principal_id: str = "",
        require_live: bool = True,
        expected_world_revision: int | None = None,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Verify HMAC, payload integrity, policy, revocation, expiry, scope, device/gen & digest."""
        if not isinstance(envelope, ExecutionEnvelope):
            return False, "Missing ExecutionEnvelope"
        expected_mac = self._compute_envelope_mac(envelope)
        if not envelope.envelope_mac or not hmac.compare_digest(
            envelope.envelope_mac, expected_mac
        ):
            return False, "ExecutionEnvelope MAC invalid or missing"
        if envelope.operation_id in self._revoked_operations:
            return False, f"ExecutionEnvelope operation '{envelope.operation_id}' revoked"
        if int(envelope.policy_version) != int(self._policy_version):
            return (
                False,
                f"ExecutionEnvelope policy_version {envelope.policy_version} != {self._policy_version}",
            )
        if require_live and envelope.mode != "live":
            return False, f"ExecutionEnvelope mode '{envelope.mode}' cannot execute live"
        eff_now = time.time() if now is None else float(now)
        if envelope.expires_at <= 0.0 or eff_now > envelope.expires_at:
            return False, "ExecutionEnvelope expired"
        if envelope.device_id != device_id:
            return False, f"ExecutionEnvelope device '{envelope.device_id}' != '{device_id}'"
        if int(envelope.driver_generation) != int(driver_generation):
            return (
                False,
                f"ExecutionEnvelope driver_generation {envelope.driver_generation} != {driver_generation}",
            )
        if expected_world_revision is not None and int(envelope.world_revision) != int(
            expected_world_revision
        ):
            return (
                False,
                f"ExecutionEnvelope world_revision {envelope.world_revision} != {expected_world_revision}",
            )
        eff_tenant = str(tenant_id or "default")
        if envelope.tenant_id != eff_tenant:
            return False, f"ExecutionEnvelope tenant '{envelope.tenant_id}' != '{eff_tenant}'"
        eff_principal = str(principal_id or "")
        if envelope.principal_id != eff_principal:
            return (
                False,
                f"ExecutionEnvelope principal '{envelope.principal_id}' != '{eff_principal}'",
            )
        orig_entry = self._dispatched_records.get(envelope.validation_id)
        if orig_entry is not None:
            orig_rec, orig_payload, _ = orig_entry
            orig_json = json.dumps(
                orig_payload.payload_data, sort_keys=True, separators=(",", ":"), default=repr
            )
            if (
                envelope.payload_json != orig_json
                or envelope.payload_digest != orig_rec.payload_digest
                or envelope.execution_channel != orig_payload.execution_channel
            ):
                return (
                    False,
                    "ExecutionEnvelope payload_json mismatches originally validated payload",
                )
        if not hmac.compare_digest(envelope.action_digest, str(action_digest)):
            return False, "Action payload digest mismatches ExecutionEnvelope"
        return True, ""

    def report_execution(
        self,
        record: ActionExecutionRecord,
        success: bool,
        actuator_message: str = "",
    ) -> ActionExecutionRecord:
        """Transitions action from DISPATCHED to EXECUTION_REPORTED or FAILED."""
        if record.state != ActionLifecycleState.DISPATCHED:
            raise ValueError(
                f"Cannot report execution from non-dispatched state {record.state.value}"
            )

        now = time.time()
        if not success:
            return ActionExecutionRecord(
                intent_id=record.intent_id,
                payload_id=record.payload_id,
                state=ActionLifecycleState.FAILED,
                dispatched_at=record.dispatched_at,
                reported_at=now,
                error_message=actuator_message or "Actuator reported execution failure",
                validation_id=record.validation_id,
                payload_digest=record.payload_digest,
                tenant_id=record.tenant_id,
                principal_id=record.principal_id,
                execution_channel=record.execution_channel,
                expires_at=record.expires_at,
                action_digest=record.action_digest,
                dispatch_mac=record.dispatch_mac,
            )

        return ActionExecutionRecord(
            intent_id=record.intent_id,
            payload_id=record.payload_id,
            state=ActionLifecycleState.EXECUTION_REPORTED,
            dispatched_at=record.dispatched_at,
            reported_at=now,
            validation_id=record.validation_id,
            payload_digest=record.payload_digest,
            tenant_id=record.tenant_id,
            principal_id=record.principal_id,
            execution_channel=record.execution_channel,
            expires_at=record.expires_at,
            action_digest=record.action_digest,
            dispatch_mac=record.dispatch_mac,
        )

    def verify_outcome(
        self,
        record: ActionExecutionRecord,
        intent: SymbolicActionIntent,
        post_observation: dict[str, Any],
    ) -> ActionExecutionRecord:
        """Post-execution verification comparing expected outcomes with sensory reality."""
        if record.state != ActionLifecycleState.EXECUTION_REPORTED:
            raise ValueError(f"Cannot verify outcome from non-reported state {record.state.value}")

        now = time.time()
        if record.intent_id != intent.intent_id:
            return ActionExecutionRecord(
                intent_id=record.intent_id,
                payload_id=record.payload_id,
                state=ActionLifecycleState.FAILED,
                dispatched_at=record.dispatched_at,
                reported_at=record.reported_at,
                verified_at=now,
                outcome_verified=False,
                surprise_detected=True,
                error_message=(
                    f"Outcome verification failed: record.intent_id {record.intent_id} "
                    f"!= intent.intent_id {intent.intent_id}"
                ),
                validation_id=record.validation_id,
                payload_digest=record.payload_digest,
                tenant_id=record.tenant_id,
                principal_id=record.principal_id,
                execution_channel=record.execution_channel,
                expires_at=record.expires_at,
                action_digest=record.action_digest,
                dispatch_mac=record.dispatch_mac,
            )

        target_id = intent.target_ref.id
        target_obs = post_observation.get(target_id, {})

        mismatches: list[str] = []
        if intent.expected_outcomes:
            for expected in intent.expected_outcomes:
                if not self._check_expected_outcome(expected, target_obs, post_observation):
                    mismatches.append(f"Outcome not verified: {expected}")
        else:
            has_target_evidence = isinstance(target_obs, dict) and bool(target_obs)
            explicit_success = post_observation.get("success")
            is_non_spatial = record.execution_channel in (
                "noop_channel",
                "discrete_device_actuator",
                "speech_tts_channel",
            )
            if explicit_success is False:
                mismatches.append("Actuator/post-observation explicitly reported failure")
            elif not has_target_evidence and not (is_non_spatial and explicit_success is True):
                mismatches.append(
                    "No verifiable target post-observation evidence for action outcome"
                )

        if not mismatches:
            return ActionExecutionRecord(
                intent_id=record.intent_id,
                payload_id=record.payload_id,
                state=ActionLifecycleState.COMPLETED,
                dispatched_at=record.dispatched_at,
                reported_at=record.reported_at,
                verified_at=now,
                outcome_verified=True,
                surprise_detected=False,
                validation_id=record.validation_id,
                payload_digest=record.payload_digest,
                tenant_id=record.tenant_id,
                principal_id=record.principal_id,
                execution_channel=record.execution_channel,
                expires_at=record.expires_at,
                action_digest=record.action_digest,
                dispatch_mac=record.dispatch_mac,
            )
        else:
            return ActionExecutionRecord(
                intent_id=record.intent_id,
                payload_id=record.payload_id,
                state=ActionLifecycleState.FAILED,
                dispatched_at=record.dispatched_at,
                reported_at=record.reported_at,
                verified_at=now,
                outcome_verified=False,
                surprise_detected=True,
                error_message=f"Outcome verification failed: {'; '.join(mismatches)}",
                validation_id=record.validation_id,
                payload_digest=record.payload_digest,
                tenant_id=record.tenant_id,
                principal_id=record.principal_id,
                execution_channel=record.execution_channel,
                expires_at=record.expires_at,
                action_digest=record.action_digest,
                dispatch_mac=record.dispatch_mac,
            )

    @staticmethod
    def _check_precondition(
        precondition: str, target_info: dict[str, Any], world_state: dict[str, Any]
    ) -> bool:
        """Parses and checks symbolic preconditions (e.g. 'open == False', 'gripper_empty')."""
        if "==" in precondition:
            parts = [p.strip() for p in precondition.split("==")]
            prop, val_str = parts[0], parts[1]
            val: Any = val_str
            if val_str.lower() == "true":
                val = True
            elif val_str.lower() == "false":
                val = False
            return target_info.get(prop) == val or world_state.get(prop) == val
        elif precondition in target_info:
            return bool(target_info[precondition])
        elif precondition in world_state:
            return bool(world_state[precondition])
        return False

    @staticmethod
    def _check_expected_outcome(
        outcome: str, target_obs: dict[str, Any], post_observation: dict[str, Any]
    ) -> bool:
        """Parses and verifies expected outcomes (e.g. 'open == True', 'contact == True')."""
        if "==" in outcome:
            parts = [p.strip() for p in outcome.split("==")]
            prop, val_str = parts[0], parts[1]
            val: Any = val_str
            if val_str.lower() == "true":
                val = True
            elif val_str.lower() == "false":
                val = False
            return target_obs.get(prop) == val or post_observation.get(prop) == val
        elif outcome in target_obs:
            return bool(target_obs[outcome])
        elif outcome in post_observation:
            return bool(post_observation[outcome])
        return False

    @staticmethod
    def _in_forbidden_region(
        coords: tuple[float, ...], forbidden_regions: list[dict[str, Any]]
    ) -> bool:
        for reg in forbidden_regions:
            min_x, max_x = reg.get("x", (-float("inf"), float("inf")))
            min_y, max_y = reg.get("y", (-float("inf"), float("inf")))
            if min_x <= coords[0] <= max_x and min_y <= coords[1] <= max_y:
                return True
        return False

    @staticmethod
    def _segment_intersects_aabb(
        p0: tuple[float, ...],
        p1: tuple[float, ...],
        min_x: float,
        max_x: float,
        min_y: float,
        max_y: float,
    ) -> bool:
        """Liang-Barsky continuous segment vs 2D AABB intersection for t in [0, 1]."""
        x0, y0 = float(p0[0]), float(p0[1])
        dx = float(p1[0]) - x0
        dy = float(p1[1]) - y0
        t0, t1 = 0.0, 1.0
        for p, q in (
            (-dx, x0 - min_x),
            (dx, max_x - x0),
            (-dy, y0 - min_y),
            (dy, max_y - y0),
        ):
            if p == 0.0:
                if q < 0.0:
                    return False
            else:
                t = q / p
                if p < 0.0:
                    if t > t1:
                        return False
                    if t > t0:
                        t0 = t
                else:
                    if t < t0:
                        return False
                    if t < t1:
                        t1 = t
        return t0 <= t1

    @classmethod
    def _segment_in_forbidden_region(
        cls,
        p0: tuple[float, ...],
        p1: tuple[float, ...],
        forbidden_regions: list[dict[str, Any]],
    ) -> bool:
        for reg in forbidden_regions:
            min_x, max_x = reg.get("x", (-float("inf"), float("inf")))
            min_y, max_y = reg.get("y", (-float("inf"), float("inf")))
            if cls._segment_intersects_aabb(
                p0, p1, float(min_x), float(max_x), float(min_y), float(max_y)
            ):
                return True
        return False


@dataclass(frozen=True)
class CommunicationValidationResult:
    """Validation result for communicative / linguistic text output."""

    utterance_id: str
    is_authorized: bool
    filtered_text: str
    rejection_reasons: tuple[str, ...] = ()
    moderation_passed: bool = True


class CommunicationValidationGateway:
    """Validates natural language and speech outputs against conversational safety policies.

    Distinguishes communicative validation from physical robot/GUI actuation.
    Enforces privacy, politeness, and disclosure rules without blocking real-time speech.
    """

    def __init__(
        self,
        forbidden_phrases: set[str] | None = None,
        max_utterance_length: int = 1000,
    ) -> None:
        self._forbidden_phrases = forbidden_phrases or {"[CONFIDENTIAL]", "SYSTEM_PASSWORD"}
        self._max_len = max_utterance_length

    def validate_communication(
        self,
        intent: SymbolicActionIntent,
        payload: RenderedActionPayload,
    ) -> CommunicationValidationResult:
        reasons: list[str] = []
        raw_utt = payload.payload_data.get("utterance_text")
        if raw_utt is None:
            raw_utt = payload.payload_data.get("text", "")
        text = str(raw_utt)

        if len(text) > self._max_len:
            reasons.append(f"Utterance length {len(text)} exceeds maximum limit {self._max_len}")

        for phrase in self._forbidden_phrases:
            if phrase in text:
                reasons.append(f"Utterance contains forbidden token: {phrase}")

        is_auth = len(reasons) == 0
        return CommunicationValidationResult(
            utterance_id=payload.payload_id,
            is_authorized=is_auth,
            filtered_text=text if is_auth else "",
            rejection_reasons=tuple(reasons),
            moderation_passed=is_auth,
        )

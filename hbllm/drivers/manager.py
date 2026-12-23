"""Driver Manager for orchestrating lifecycle and standardized execution loops across connected devices.

Supports both single-driver (legacy) and concurrent multi-driver (MIMO) operation modes.
When a CognitiveBlackbox is embedded, all cognitive state is managed internally —
no external cognitive_agent parameter is needed.

The DriverManager orchestrates the canonical loop:
  Input (raw) → Perception (raw) → Core Cognition → Action → Feedback → Learn

Drivers never touch HCIR internals. All interpretation happens in the core blackbox.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hbllm.drivers.base import (
    BaseDriver,
    DriverAction,
    DriverFeedback,
    DriverInput,
)
from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
from hbllm.hcir.grounding.actions.renderers import (
    ActionRenderer,
    DialogueRenderer,
    DiscreteDeviceRenderer,
    GuiRenderer,
    KinematicRenderer,
    NoOpRenderer,
)
from hbllm.hcir.grounding.contracts.actions import (
    ActionExecutionRecord,
    ExecutionEnvelope,
    SymbolicActionIntent,
)
from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState
from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
from hbllm.hcir.stores.effect_operation_ledger import EffectOperationLedger

logger = logging.getLogger(__name__)


class DriverManager:
    """Central registry and lifecycle manager for HBLLM drivers.

    Orchestrates the canonical Input → Cognition → Output → Feedback loop,
    ensuring that internal cognitive and planning models remain completely decoupled
    from the specifics of any connected hardware, game environment, mobile device, or web interface.

    Supports three operation modes:
        1. Single-driver (legacy): bind() + execute_cognitive_step(agent)
        2. MIMO multi-driver: bind_concurrent() + execute_mimo_step()
        3. Event-driven streaming & hot-plug: attach_driver(), start_streaming(), dispatch_action_async()
    """

    def __init__(
        self,
        *,
        gateway: ActionValidationGateway | None = None,
        effect_ledger_path: str | Path | None = None,
        require_durable_ledger: bool = False,
        require_device_scope: bool = False,
    ) -> None:
        clean_ledger_path = (
            str(effect_ledger_path).strip() if effect_ledger_path is not None else ""
        )
        if require_durable_ledger and (
            effect_ledger_path is None or clean_ledger_path in ("", ":memory:")
        ):
            raise ValueError(
                "Durable non-volatile effect_ledger_path required when require_durable_ledger=True"
            )
        self._drivers: dict[str, BaseDriver] = {}
        self._active_driver: BaseDriver | None = None

        # MIMO extensions
        self._active_drivers: dict[str, BaseDriver] = {}  # Concurrent active drivers
        self._primary_driver: str | None = None  # Default source for single-output
        self._cognitive_engine: Any | None = None  # Embedded CognitiveBlackbox

        # Manager-owned trusted execution authority (MM-022 / CU-R07)
        self._gateway: ActionValidationGateway = gateway or ActionValidationGateway()
        self._effect_ledger = EffectOperationLedger(db_path=effect_ledger_path)
        if effect_ledger_path is not None and clean_ledger_path not in ("", ":memory:"):
            self._effect_ledger.recover_inflight_operations()
        self._driver_generations: dict[str, int] = {}
        self._world_revisions: dict[str, int] = {}
        self._device_scopes: dict[str, tuple[str, str]] = {}
        self._revoked_device_scopes: set[str] = set()
        self._require_device_scope: bool = bool(require_device_scope)
        self._observed_devices: set[str] = set()
        self._noop_renderer = NoOpRenderer()
        self._kinematic_renderer = KinematicRenderer()
        self._gui_renderer = GuiRenderer()
        self._dialogue_renderer = DialogueRenderer()
        self._discrete_renderer = DiscreteDeviceRenderer()

        # Hot-plug & streaming event hooks
        self._on_device_attached_callbacks: list[Callable[[BaseDriver], Any]] = []
        self._on_device_detached_callbacks: list[Callable[[str], Any]] = []
        self._on_driver_input_callbacks: list[Callable[[DriverInput], Any]] = []
        self._streaming_tasks: dict[str, asyncio.Task[None]] = {}
        self._streaming_active: bool = False
        self._observation_adapter: Any | None = None

    def register_device_scope(
        self, driver_name: str, *, tenant_id: str, principal_id: str = ""
    ) -> None:
        """Bind *driver_name* to an owning (tenant_id, principal_id) ACL scope.

        Reassigning ownership bumps ``driver_generation`` to invalidate prior approvals.
        """
        clean_t = str(tenant_id or "").strip()
        if not clean_t:
            raise ValueError("tenant_id must be non-empty")
        new_scope = (clean_t, str(principal_id or "").strip())
        prev_scope = self._device_scopes.get(driver_name)
        if prev_scope is not None and prev_scope != new_scope:
            self._driver_generations[driver_name] = self._driver_generations.get(driver_name, 0) + 1
        self._device_scopes[driver_name] = new_scope
        self._revoked_device_scopes.discard(driver_name)

    def get_device_scope(self, driver_name: str) -> tuple[str, str] | None:
        """Return registered (tenant_id, principal_id) scope for *driver_name*, if any."""
        return self._device_scopes.get(driver_name)

    def revoke_device_scope(self, driver_name: str) -> None:
        """Revoke ACL scope for *driver_name*, quarantine it as revoked & bump generation."""
        self._device_scopes.pop(driver_name, None)
        self._revoked_device_scopes.add(driver_name)
        self._driver_generations[driver_name] = self._driver_generations.get(driver_name, 0) + 1

    def _check_device_scope_authorized(
        self, driver_name: str, tenant_id: str, principal_id: str
    ) -> tuple[bool, str]:
        """Single live ACL check shared by proposal, reservation, and pre-send revalidation."""
        if driver_name in self._revoked_device_scopes:
            return (
                False,
                f"Device '{driver_name}' scope has been revoked; re-register scope before dispatch",
            )
        dev_scope = self._device_scopes.get(driver_name)
        if dev_scope is None:
            if self._require_device_scope:
                return (
                    False,
                    f"Device '{driver_name}' has no registered tenant/principal scope",
                )
            return True, ""
        owner_tenant, owner_principal = dev_scope
        if owner_tenant != tenant_id or (owner_principal and owner_principal != principal_id):
            return (
                False,
                f"Principal '{principal_id}' in tenant '{tenant_id}' not authorized for device '{driver_name}'",
            )
        return True, ""

    @property
    def observation_adapter(self) -> Any:
        """SGE CompositeObservationAdapter for converting DriverInputs into ObservationEnvelopes."""
        if self._observation_adapter is None:
            from hbllm.hcir.grounding.features.composite_observation_adapter import (
                CompositeObservationAdapter,
            )

            self._observation_adapter = CompositeObservationAdapter()
        return self._observation_adapter

    def adapt_to_grounded_observation(
        self, driver_input: DriverInput, **kwargs: Any
    ) -> tuple[Any, list[Any]]:
        """Lifts a raw DriverInput into an SGE ObservationEnvelope + PerceptualFeatureVectors."""
        return self.observation_adapter.adapt_driver_input(driver_input, **kwargs)

    def fuse_mimo_observations(
        self,
        observations: dict[str, DriverInput] | None = None,
        entity_id: str = "mimo_environment",
    ) -> Any:
        """Fuses multi-modal observations from concurrent active drivers into a single
        FusedFeatureVector via SGE MultiModalFeatureBundle and FeatureFusion.
        """
        from hbllm.hcir.grounding.features.feature_fusion import (
            FeatureFusion,
            MultiModalFeatureBundle,
        )

        bundle = MultiModalFeatureBundle(entity_id=entity_id)
        target_obs = observations or {
            name: drv.get_inputs() for name, drv in self._active_drivers.items() if drv.is_connected
        }

        for source_id, inp in target_obs.items():
            inp.source_id = inp.source_id or source_id
            _, features = self.adapt_to_grounded_observation(inp)
            for fv in features:
                bundle.add_feature(fv)

        fuser = FeatureFusion()
        return fuser.fuse_bundle(bundle)

    @property
    def is_streaming(self) -> bool:
        """Whether background streaming observation loops are currently active."""
        return self._streaming_active

    @property
    def active_driver(self) -> BaseDriver | None:
        """The currently bound active driver (legacy single-driver mode)."""
        return self._active_driver

    @property
    def cognitive_engine(self) -> Any | None:
        """The embedded CognitiveBlackbox, if set."""
        return self._cognitive_engine

    def set_cognitive_engine(self, engine: Any) -> None:
        """Embed a CognitiveBlackbox and bind the manager's trusted gateway onto it."""
        self._cognitive_engine = engine
        if hasattr(engine, "_trusted_gateway"):
            engine._trusted_gateway = self._gateway
        existing_engines = getattr(engine, "_epistemic_engines", None)
        if isinstance(existing_engines, dict):
            for ep_eng in existing_engines.values():
                bridge = getattr(ep_eng, "grounding_bridge", None)
                if bridge is not None:
                    bridge.gateway = self._gateway
        if hasattr(engine, "register_driver"):
            for driver in self._drivers.values():
                engine.register_driver(driver)
        logger.info("Embedded CognitiveBlackbox into DriverManager")

    # ── Callback Management ───────────────────────────────────────────────

    def add_on_attached_callback(self, callback: Callable[[BaseDriver], Any]) -> None:
        """Register a callback invoked when a driver/device is attached."""
        self._on_device_attached_callbacks.append(callback)

    def add_on_detached_callback(self, callback: Callable[[str], Any]) -> None:
        """Register a callback invoked when a driver/device is detached."""
        self._on_device_detached_callbacks.append(callback)

    def add_on_input_callback(self, callback: Callable[[DriverInput], Any]) -> None:
        """Register a callback invoked when an active driver produces an observation."""
        self._on_driver_input_callbacks.append(callback)

    # ── Async Hot-Plug & Streaming ────────────────────────────────────────

    async def attach_driver(self, driver: BaseDriver, target: Any = None) -> bool:
        """Asynchronously connect, register, and activate a driver with hot-plug notifications."""
        success = await driver.connect_async(target)
        if not success:
            logger.warning("Failed to connect driver '%s'", driver.name)
            return False

        self.register(driver)
        self._driver_generations[driver.name] = self._driver_generations.get(driver.name, 0) + 1
        self._active_drivers[driver.name] = driver
        if self._primary_driver is None:
            self._primary_driver = driver.name
        if self._active_driver is None:
            self._active_driver = driver

        # Trigger hot-plug callbacks
        for cb in self._on_device_attached_callbacks:
            try:
                res = cb(driver)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error("Error in on_device_attached callback: %s", e)

        # Launch streaming if streaming engine is active
        if self._streaming_active:
            self._start_driver_stream_task(driver)

        logger.info(
            "Attached driver '%s' (Total active: %d)", driver.name, len(self._active_drivers)
        )
        return True

    async def detach_driver(self, name: str) -> bool:
        """Asynchronously disconnect and unbind a driver with hot-plug notifications."""
        driver = self._active_drivers.pop(name, None)
        self._driver_generations[name] = self._driver_generations.get(name, 0) + 1
        if driver and driver.is_connected:
            await driver.disconnect_async()

        task = self._streaming_tasks.pop(name, None)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        if self._active_driver and self._active_driver.name == name:
            self._active_driver = next(iter(self._active_drivers.values()), None)

        if self._primary_driver == name:
            self._primary_driver = next(iter(self._active_drivers), None)

        # Trigger detach callbacks
        for cb in self._on_device_detached_callbacks:
            try:
                res = cb(name)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error("Error in on_device_detached callback: %s", e)

        logger.info("Detached driver '%s'", name)
        return True

    async def start_streaming(self, poll_interval_s: float = 0.05) -> None:
        """Start background streaming observation loops for all active drivers."""
        self._streaming_active = True
        for driver in self._active_drivers.values():
            if (
                driver.name not in self._streaming_tasks
                or self._streaming_tasks[driver.name].done()
            ):
                self._start_driver_stream_task(driver, poll_interval_s=poll_interval_s)

    async def stop_streaming(self) -> None:
        """Stop all background streaming observation loops."""
        self._streaming_active = False
        for name, task in list(self._streaming_tasks.items()):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._streaming_tasks.clear()

    def _start_driver_stream_task(self, driver: BaseDriver, poll_interval_s: float = 0.05) -> None:
        """Spawn background coroutine to stream inputs from driver."""
        old_task = self._streaming_tasks.get(driver.name)
        if old_task and not old_task.done():
            old_task.cancel()
        task = asyncio.create_task(
            self._driver_stream_loop(driver, poll_interval_s=poll_interval_s),
            name=f"stream_{driver.name}",
        )
        self._streaming_tasks[driver.name] = task

    async def _driver_stream_loop(self, driver: BaseDriver, poll_interval_s: float = 0.05) -> None:
        """Continuous stream / event consumer loop for an active driver."""
        logger.debug("Starting stream loop for driver '%s'", driver.name)
        try:
            while self._streaming_active and driver.is_connected:
                try:
                    # Check if driver supports continuous async stream iterator
                    stream_obj = (
                        driver.stream_inputs() if hasattr(driver, "stream_inputs") else None
                    )
                    if stream_obj is not None and hasattr(stream_obj, "__aiter__"):
                        async for inp in stream_obj:
                            if not self._streaming_active or not driver.is_connected:
                                break
                            if inp is None:
                                continue
                            if getattr(inp, "timestamp", 0.0) == 0.0:
                                inp.timestamp = time.time()
                            if hasattr(inp, "source_id"):
                                inp.source_id = inp.source_id or driver.name
                            await self._dispatch_driver_input(inp)
                    else:
                        inp = await driver.get_inputs_async()
                        if inp is not None:
                            if getattr(inp, "timestamp", 0.0) == 0.0:
                                inp.timestamp = time.time()
                            if hasattr(inp, "source_id"):
                                inp.source_id = inp.source_id or driver.name
                            await self._dispatch_driver_input(inp)
                except asyncio.CancelledError:
                    raise
                except Exception as inner_err:
                    logger.warning(
                        "Transient error in driver '%s' observation iteration: %s",
                        driver.name,
                        inner_err,
                    )

                # Backoff / interval
                interval = (
                    1.0 / driver.descriptor.sample_rate_hz
                    if driver.descriptor and driver.descriptor.sample_rate_hz > 0
                    else poll_interval_s
                )
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error("Fatal error in driver '%s' stream loop: %s", driver.name, e)

    async def _dispatch_driver_input(self, inp: DriverInput) -> None:
        """Notify all registered callbacks of an incoming driver observation."""
        for cb in self._on_driver_input_callbacks:
            try:
                res = cb(inp)
                if asyncio.iscoroutine(res):
                    await res
            except Exception as e:
                logger.error("Error in on_driver_input callback: %s", e)

    def _is_declared_driver_action(
        self,
        driver: BaseDriver,
        action: DriverAction,
        available_actions: list[DriverAction] | None = None,
    ) -> bool:
        """Verify *action* matches canonical driver action_schema/action list AND semantic intent."""
        caller_intent = str(action.semantic_intent or "").strip()

        def _matches_action(candidate: DriverAction) -> bool:
            if candidate.action_id != action.action_id:
                return False
            cand_intent = str(candidate.semantic_intent or "").strip()
            if cand_intent and caller_intent and cand_intent != caller_intent:
                return False
            return True

        if available_actions is not None:
            if any(_matches_action(a) for a in available_actions):
                return True
        try:
            avail = driver.get_action_list(driver.get_inputs())
            if any(_matches_action(a) for a in avail):
                return True
        except Exception as exc:
            logger.debug("driver.get_action_list failed during declaration check: %s", exc)
        schema = getattr(getattr(driver, "descriptor", None), "action_schema", None) or []
        for entry in schema:
            if not isinstance(entry, dict):
                continue
            s_id = entry.get("action_id")
            s_name = str(entry.get("name") or "")
            clean_name = f"device_{driver.name}_{s_name}" if s_name else ""
            if s_id is not None and action.action_id == s_id:
                if s_name and caller_intent and caller_intent not in (s_name, clean_name):
                    continue
                return True
            if s_name and (action.action_id == s_name or caller_intent == s_name):
                return True
            if clean_name and caller_intent == clean_name:
                return True
        return False

    def _authorize_and_reserve_envelope(
        self,
        driver: BaseDriver,
        action: DriverAction,
        *,
        tenant_id: str = "default",
        principal_id: str = "",
        available_actions: list[DriverAction] | None = None,
        client_operation_id: str = "",
        mode: str = "live",
    ) -> tuple[ExecutionEnvelope | None, DriverAction | None, str]:
        """Single manager-owned authority validating, signing, and reserving every actuator send."""
        if not driver.is_connected:
            return None, None, f"Driver '{driver.name}' is not connected"
        if mode != "live":
            return None, None, f"Non-live execution mode '{mode}' cannot reach live actuator"

        # 1. Terminal prior denial: NEVER re-authorize a previously rejected decision.
        prior_meta = action.authorization_metadata or {}
        if prior_meta.get("rejected") is True or prior_meta.get("authorized") is False:
            reasons = prior_meta.get("rejection_reasons") or ["Previously denied action"]
            return None, None, f"Prior canonical denial is terminal: {'; '.join(map(str, reasons))}"

        eff_tenant = str(tenant_id or "default")
        eff_principal = str(principal_id or "")

        # 2. Enforce registered/revoked device tenant/principal ACL (revoked NEVER becomes unscoped).
        scope_ok, scope_err = self._check_device_scope_authorized(
            driver.name, eff_tenant, eff_principal
        )
        if not scope_ok:
            return None, None, scope_err

        gen = self._driver_generations.get(driver.name, 0)
        world_rev = self._world_revisions.get(driver.name, 0)
        params = dict(action.parameters or {})
        action_digest = self._gateway.compute_action_digest(
            action.action_id, action.semantic_intent, params
        )
        eff_client_op_id = str(
            client_operation_id or params.get("client_operation_id") or ""
        ).strip()
        dispatched_action = DriverAction(
            action_id=action.action_id,
            semantic_intent=action.semantic_intent,
            parameters=params,
            confidence=action.confidence,
            authorization_token=action.authorization_token,
            authorization_metadata=dict(prior_meta),
        )

        envelope: ExecutionEnvelope | None = None
        if isinstance(action.execution_envelope, ExecutionEnvelope):
            ok, reason = self._gateway.verify_execution_envelope(
                action.execution_envelope,
                device_id=driver.name,
                driver_generation=gen,
                action_digest=action_digest,
                tenant_id=eff_tenant,
                principal_id=eff_principal,
                require_live=True,
            )
            if not ok:
                return None, None, reason
            envelope = action.execution_envelope
        elif isinstance(action.authorization_token, ActionExecutionRecord):
            tok = action.authorization_token
            ok, reason = self._gateway.consume_actuator_dispatch(
                tok,
                action_digest=action_digest,
                tenant_id=eff_tenant,
                principal_id=eff_principal,
            )
            if not ok:
                return None, None, reason
            orig_payload = self._gateway.get_dispatched_payload(tok.validation_id)
            if orig_payload is None:
                return (
                    None,
                    None,
                    "Original validated RenderedActionPayload missing from gateway for dispatch record",
                )
            try:
                envelope = self._gateway.issue_execution_envelope(
                    record=tok,
                    payload=orig_payload,
                    device_id=driver.name,
                    driver_generation=gen,
                    world_revision=world_rev,
                    action_id=action.action_id,
                    semantic_intent=action.semantic_intent,
                    action_digest=action_digest,
                    actor_id=eff_principal or "system",
                    client_operation_id=eff_client_op_id,
                    mode="live",
                )
            except ValueError as exc:
                return None, None, str(exc)
        else:
            if not self._is_declared_driver_action(driver, action, available_actions):
                return (
                    None,
                    None,
                    f"Undeclared action '{action.action_id}' ({action.semantic_intent}) on device '{driver.name}'",
                )
            act_type = (
                action.semantic_intent.strip() if action.semantic_intent else str(action.action_id)
            )
            target_id = str(params.get("target_id") or f"e_device_{driver.name}")
            if not target_id.startswith(("ecand_", "e_")):
                target_id = f"e_{target_id}"
            intent = SymbolicActionIntent(
                intent_id=f"intent_dm_{driver.name}_{gen}_{world_rev}_{int(time.time() * 1000)}",
                action_type=act_type,
                target_ref=GroundedEntityRef(target_id),
                parameters=params,
                preconditions=tuple(params.get("preconditions", ())),
                expected_outcomes=tuple(params.get("expected_outcomes", ())),
                context={
                    "discrete_action_declared": True,
                    "action_id": action.action_id,
                    "tenant_id": eff_tenant,
                    "principal_id": eff_principal,
                    "device_id": driver.name,
                },
            )
            renderer: ActionRenderer | None = None
            for cand in (
                self._noop_renderer,
                self._kinematic_renderer,
                self._gui_renderer,
                self._dialogue_renderer,
                self._discrete_renderer,
            ):
                if cand.can_render(intent):
                    renderer = cand
                    break
            if renderer is None:
                return None, None, f"Unsupported action_type '{act_type}'"
            # Only bind synthetic device-target entry for non-spatial declared device/noop actions.
            if renderer in (self._kinematic_renderer, self._gui_renderer):
                return (
                    None,
                    None,
                    f"Spatial/GUI action '{act_type}' requires grounded bridge authorization (no synthetic visibility)",
                )
            render_ctx: dict[str, Any] = dict(params)
            try:
                payload = renderer.render(intent, context=render_ctx)
            except (ValueError, TypeError) as exc:
                return None, None, str(exc)
            world_state: dict[str, Any] = {
                "tracked_entities": {target_id: {"confidence": 1.0, "position": None}},
                "world_revision": world_rev,
            }
            val = self._gateway.validate_action(
                intent=intent,
                payload=payload,
                world_state=world_state,
                tenant_id=eff_tenant,
                principal_id=eff_principal,
            )
            if not val.is_authorized:
                return None, None, "; ".join(val.rejection_reasons)
            rec = self._gateway.dispatch_action(
                intent,
                payload,
                val,
                tenant_id=eff_tenant,
                principal_id=eff_principal,
                action_digest=action_digest,
            )
            if rec.state != ActionLifecycleState.DISPATCHED:
                return None, None, rec.error_message or "Gateway dispatch failed"
            envelope = self._gateway.issue_execution_envelope(
                record=rec,
                payload=payload,
                device_id=driver.name,
                driver_generation=gen,
                world_revision=world_rev,
                action_id=action.action_id,
                semantic_intent=action.semantic_intent,
                action_digest=action_digest,
                actor_id=eff_principal or "system",
                client_operation_id=eff_client_op_id,
                mode="live",
            )
            dispatched_action.authorization_token = rec

        ok, res_err = self._effect_ledger.reserve_for_send(
            envelope,
            expected_device_id=driver.name,
            expected_generation=gen,
            expected_tenant_id=eff_tenant,
            expected_principal_id=eff_principal,
            allow_simulated=False,
        )
        if not ok:
            return None, None, res_err

        dispatched_action.execution_envelope = envelope
        dispatched_action.authorization_metadata = {
            **dispatched_action.authorization_metadata,
            "authorized": True,
            "operation_id": envelope.operation_id,
            "intent_id": envelope.intent_id,
            "payload_id": envelope.payload_id,
            "validation_id": envelope.validation_id,
            "driver_generation": gen,
            "action_digest": action_digest,
        }
        return envelope, dispatched_action, ""

    def _stamp_authoritative_feedback(
        self,
        envelope: ExecutionEnvelope,
        feedback: DriverFeedback,
        *,
        raw_result: Any,
    ) -> tuple[bool, DriverFeedback]:
        ack_dig = hashlib.sha256(repr(raw_result).encode("utf-8")).hexdigest()[:16]
        if not self._effect_ledger.mark_sent(envelope.operation_id, raw_ack_digest=ack_dig):
            self._effect_ledger.mark_unknown(envelope.operation_id, reason="mark_sent CAS failed")
            return False, DriverFeedback(
                success=False,
                info={
                    "operation_id": envelope.operation_id,
                    "operation_state": "unknown",
                    "reconciliation_required": True,
                    "driver_dispatched": True,
                    "error": "mark_sent CAS failed",
                },
            )
        fb_dig = hashlib.sha256(
            repr((feedback.success, feedback.info)).encode("utf-8")
        ).hexdigest()[:16]
        if not self._effect_ledger.mark_reported(
            envelope.operation_id,
            success=bool(feedback.success),
            feedback_digest=fb_dig,
        ):
            self._effect_ledger.mark_unknown(
                envelope.operation_id, reason="mark_reported CAS failed"
            )
            return False, DriverFeedback(
                success=False,
                info={
                    "operation_id": envelope.operation_id,
                    "operation_state": "unknown",
                    "reconciliation_required": True,
                    "driver_dispatched": True,
                    "error": "mark_reported CAS failed",
                },
            )
        if not isinstance(feedback.info, dict):
            feedback.info = {}
        feedback.info["driver_dispatched"] = True
        feedback.info["operation_id"] = envelope.operation_id
        feedback.info["intent_id"] = envelope.intent_id
        feedback.info["payload_id"] = envelope.payload_id
        feedback.info["validation_id"] = envelope.validation_id
        feedback.info["operation_state"] = "reported" if feedback.success else "failed"
        return True, feedback

    def _revalidate_before_send(
        self,
        driver_name: str,
        envelope: ExecutionEnvelope,
        *,
        tenant_id: str,
        principal_id: str,
    ) -> DriverFeedback | None:
        """Final unified pre-send ACL/revocation/generation gate shared by all dispatch paths."""
        re_ok, re_err = self._check_device_scope_authorized(
            driver_name, str(tenant_id or "default"), str(principal_id or "")
        )
        if not re_ok or self._driver_generations.get(driver_name, 0) != envelope.driver_generation:
            self._gateway.revoke_operation(envelope.operation_id)
            reason = re_err or "Device generation changed before dispatch"
            if not self._effect_ledger.mark_denied(envelope.operation_id, reason=reason):
                self._effect_ledger.mark_unknown(envelope.operation_id, reason=reason)
                return DriverFeedback(
                    success=False,
                    info={
                        "action_rejected_by_gateway": True,
                        "rejection_reason": reason,
                        "driver_dispatched": False,
                        "operation_state": "unknown",
                        "reconciliation_required": True,
                    },
                )
            return DriverFeedback(
                success=False,
                info={
                    "action_rejected_by_gateway": True,
                    "rejection_reason": reason,
                    "driver_dispatched": False,
                    "operation_state": "denied",
                },
            )
        return None

    async def dispatch_action_async(
        self,
        driver_name: str,
        action: DriverAction,
        *,
        tenant_id: str = "default",
        principal_id: str = "",
        client_operation_id: str = "",
    ) -> DriverFeedback:
        """Asynchronously authorize, reserve, and dispatch an action to a connected driver."""
        driver = self.get_driver(driver_name)
        if not driver.is_connected:
            raise RuntimeError(f"Driver '{driver_name}' is not connected.")

        envelope, dispatched_action, denial_reason = self._authorize_and_reserve_envelope(
            driver,
            action,
            tenant_id=tenant_id,
            principal_id=principal_id,
            client_operation_id=client_operation_id,
        )
        if envelope is None or dispatched_action is None:
            feedback = DriverFeedback(
                success=False,
                info={
                    "action_rejected_by_gateway": True,
                    "rejection_reason": denial_reason,
                    "driver_dispatched": False,
                    "operation_state": "denied",
                },
            )
            if self._cognitive_engine is not None and hasattr(self._cognitive_engine, "update"):
                res = self._cognitive_engine.update(action, feedback, source_id=driver_name)
                if asyncio.iscoroutine(res):
                    await res
            return feedback

        # Re-check live device scope & generation immediately before transport effect.
        pre_send_denial = self._revalidate_before_send(
            driver_name, envelope, tenant_id=tenant_id, principal_id=principal_id
        )
        if pre_send_denial is not None:
            return pre_send_denial

        try:
            raw_feedback = await driver.handle_action(dispatched_action)
            ok, feedback = self._stamp_authoritative_feedback(
                envelope, raw_feedback, raw_result=raw_feedback.raw_response
            )
            if not ok:
                return feedback
        except BaseException as exc:
            self._effect_ledger.mark_unknown(envelope.operation_id, reason=str(exc))
            if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt, SystemExit)):
                raise
            return DriverFeedback(
                success=False,
                info={
                    "operation_id": envelope.operation_id,
                    "operation_state": "unknown",
                    "reconciliation_required": True,
                    "driver_dispatched": True,
                    "error": str(exc),
                },
            )

        if self._cognitive_engine is not None and hasattr(self._cognitive_engine, "update"):
            res = self._cognitive_engine.update(dispatched_action, feedback, source_id=driver_name)
            if asyncio.iscoroutine(res):
                await res

        return feedback

    # ── Driver Registration & Lifecycle ───────────────────────────────────

    def register(self, driver: BaseDriver) -> None:
        """Register a driver instance in the manager."""
        self._drivers[driver.name] = driver
        if self._cognitive_engine is not None and hasattr(
            self._cognitive_engine, "register_driver"
        ):
            self._cognitive_engine.register_driver(driver)
        logger.info("Registered driver: '%s'", driver.name)

    def get_driver(self, name: str) -> BaseDriver:
        """Retrieve a registered driver by name."""
        if name not in self._drivers:
            raise KeyError(f"Driver '{name}' not found. Available: {list(self._drivers.keys())}")
        return self._drivers[name]

    def list_drivers(self) -> list[str]:
        """List all registered driver names."""
        return list(self._drivers.keys())

    # ── Single-Driver Mode (Legacy) ──────────────────────────────────────

    def bind(self, name: str, target: Any) -> BaseDriver:
        """Bind and connect a driver to a specific environment or device target."""
        driver = self.get_driver(name)
        if (
            self._active_driver
            and self._active_driver != driver
            and self._active_driver.is_connected
        ):
            self._active_driver.disconnect()

        success = driver.connect(target)
        if not success:
            raise RuntimeError(f"Failed to connect driver '{name}' to target {target}")

        self._driver_generations[name] = self._driver_generations.get(name, 0) + 1
        self._active_driver = driver
        self._active_drivers[name] = driver
        if self._primary_driver is None:
            self._primary_driver = name
        if self._streaming_active:
            self._start_driver_stream_task(driver)
        logger.info("Bound and connected active driver: '%s'", name)
        return driver

    def unbind(self) -> None:
        """Disconnect and unbind the active driver."""
        if self._active_driver and self._active_driver.is_connected:
            name = self._active_driver.name
            self._driver_generations[name] = self._driver_generations.get(name, 0) + 1
            task = self._streaming_tasks.pop(name, None)
            if task and not task.done():
                task.cancel()
            self._active_driver.disconnect()
            # Remove from concurrent active set
            for d_name, drv in list(self._active_drivers.items()):
                if drv is self._active_driver:
                    del self._active_drivers[d_name]
                    break
        self._active_driver = None

    # ── MIMO Multi-Driver Mode ────────────────────────────────────────────

    def bind_concurrent(self, name: str, target: Any) -> BaseDriver:
        """Bind a driver without disconnecting others (MIMO mode)."""
        driver = self.get_driver(name)
        success = driver.connect(target)
        if not success:
            raise RuntimeError(f"Failed to connect driver '{name}' to target {target}")

        self._driver_generations[name] = self._driver_generations.get(name, 0) + 1
        self._active_drivers[name] = driver
        if self._primary_driver is None:
            self._primary_driver = name
        if self._active_driver is None:
            self._active_driver = driver
        if self._streaming_active:
            self._start_driver_stream_task(driver)
        logger.info(
            "Bound concurrent driver: '%s' (total active: %d)", name, len(self._active_drivers)
        )
        return driver

    def unbind_concurrent(self, name: str) -> None:
        """Disconnect a single driver without affecting others."""
        task = self._streaming_tasks.pop(name, None)
        if task and not task.done():
            task.cancel()
        driver = self._active_drivers.pop(name, None)
        self._driver_generations[name] = self._driver_generations.get(name, 0) + 1
        if driver and driver.is_connected:
            driver.disconnect()
        if self._active_driver and self._active_driver.name == name:
            self._active_driver = next(iter(self._active_drivers.values()), None)
        if self._primary_driver == name:
            self._primary_driver = next(iter(self._active_drivers), None)

    def get_active_drivers(self) -> dict[str, BaseDriver]:
        """Get all currently active concurrent drivers."""
        return dict(self._active_drivers)

    def list_active_drivers(self) -> list[str]:
        """List all currently active connected driver names."""
        return list(self._active_drivers.keys())

    def is_driver_active(self, name: str) -> bool:
        """Check if a driver is currently active and connected."""
        return name in self._active_drivers and self._active_drivers[name].is_connected

    async def shutdown(self) -> None:
        """Stop all streaming and disconnect all active drivers."""
        await self.stop_streaming()
        for name, driver in list(self._active_drivers.items()):
            try:
                if driver.is_connected:
                    await driver.disconnect_async()
            except Exception as e:
                logger.warning("Error disconnecting driver '%s' during shutdown: %s", name, e)
        self._active_drivers.clear()
        self._active_driver = None

    # ── Cognitive Step Execution ──────────────────────────────────────────

    def execute_cognitive_step(
        self, cognitive_agent: Any = None, *, principal_id: str = ""
    ) -> DriverFeedback:
        """Execute a single canonical cognitive-driver step.

        1. Ingest input: raw observation from active driver
        2. Get perception data: raw structured data from driver (no HCIR types)
        3. Query action space: available action options from driver
        4. Plan next action: core cognition decides action from raw perception
        5. Dispatch output: transmit chosen action command to device
        6. Process feedback: normalize device response
        7. Update: core learns from action-outcome pair

        If cognitive_agent is None, uses the embedded CognitiveBlackbox.
        """
        driver = self._active_driver
        if driver is None or not driver.is_connected:
            raise RuntimeError("Cannot execute step: no active connected driver.")

        # Use embedded engine if no external agent provided
        agent = cognitive_agent or self._cognitive_engine
        if agent is None:
            raise RuntimeError(
                "Cannot execute step: no cognitive_agent provided and no embedded CognitiveBlackbox. "
                "Call set_cognitive_engine() or pass a cognitive_agent."
            )

        # 1. Ingest input (raw)
        driver_input: DriverInput = driver.get_inputs()
        driver_input.source_id = driver_input.source_id or driver.name

        # 2. Get raw perception data (driver provides structured data, core interprets)
        perception_data = driver.get_perception_data(driver_input)

        # 3. Available action capabilities
        available_actions: list[DriverAction] = driver.get_action_list(driver_input)

        # 4. Cognitive decision — core blackbox handles ALL interpretation and planning
        if hasattr(agent, "observe") and hasattr(agent, "decide"):
            # CognitiveBlackbox interface — pure blackbox, no HCIR types exposed
            agent.observe(driver_input, perception_data=perception_data)
            selected_action = agent.decide(available_actions, source_id=driver.name)
        elif hasattr(agent, "plan_next_driver_action"):
            selected_action = agent.plan_next_driver_action(
                perception_data=perception_data,
                available_actions=available_actions,
                driver_input=driver_input,
            )
        elif hasattr(agent, "plan_next_action"):
            # Legacy fallback for existing ARC agent format
            avail_ids = [a.action_id for a in available_actions]
            act_id, conf = agent.plan_next_action(driver_input.raw_data, avail_ids)
            selected_action = next(
                (a for a in available_actions if a.action_id == act_id),
                DriverAction(action_id=act_id, confidence=conf),
            )
        else:
            raise AttributeError(
                "Cognitive agent must implement observe/decide (CognitiveBlackbox), "
                "plan_next_driver_action, or plan_next_action"
            )

        # 5. Manager-owned Gateway Authorization & Durable Reservation (0 sends on denial/replay/stale)
        self._world_revisions[driver.name] = self._world_revisions.get(driver.name, 0) + 1
        eff_tenant = str(getattr(getattr(agent, "workspace", None), "tenant_id", "") or "default")
        eff_principal = str(principal_id or getattr(agent, "principal_id", "") or "")
        envelope, dispatched_action, denial_reason = self._authorize_and_reserve_envelope(
            driver,
            selected_action,
            tenant_id=eff_tenant,
            principal_id=eff_principal,
            available_actions=available_actions,
        )
        if envelope is None or dispatched_action is None:
            feedback = DriverFeedback(
                success=False,
                info={
                    "action_rejected_by_gateway": True,
                    "rejection_reason": denial_reason,
                    "driver_dispatched": False,
                },
            )
            if hasattr(agent, "update") and hasattr(agent, "observe"):
                agent.update(selected_action, feedback, source_id=driver.name)
            return feedback

        pre_send_denial = self._revalidate_before_send(
            driver.name, envelope, tenant_id=eff_tenant, principal_id=eff_principal
        )
        if pre_send_denial is not None:
            return pre_send_denial

        try:
            raw_result = driver.send_output(dispatched_action)
            raw_feedback = driver.process_feedback(raw_result)
            ok, feedback = self._stamp_authoritative_feedback(
                envelope, raw_feedback, raw_result=raw_result
            )
            if not ok:
                return feedback
        except BaseException as exc:
            self._effect_ledger.mark_unknown(envelope.operation_id, reason=str(exc))
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            return DriverFeedback(
                success=False,
                info={
                    "operation_id": envelope.operation_id,
                    "operation_state": "unknown",
                    "reconciliation_required": True,
                    "driver_dispatched": True,
                    "error": str(exc),
                },
            )

        # 7. Core learns from action-outcome pair
        if hasattr(agent, "update") and hasattr(agent, "observe"):
            # CognitiveBlackbox interface
            agent.update(dispatched_action, feedback, source_id=driver.name)
        elif hasattr(agent, "update_causal_feedback"):
            agent.update_causal_feedback(selected_action, feedback)
        elif hasattr(agent, "update_causal_dynamics"):
            prev_obs = driver_input.raw_data
            curr_obs = (
                feedback.causal_delta
                if feedback.causal_delta is not None
                else driver.get_inputs().raw_data
            )
            agent.update_causal_dynamics(selected_action.action_id, prev_obs, curr_obs)

        return feedback

    def execute_mimo_step(self, *, principal_id: str = "") -> dict[str, DriverFeedback]:
        """Execute cognitive step across ALL active drivers simultaneously (MIMO mode).

        1. Gather raw observations from all active drivers
        2. Feed raw perception into CognitiveBlackbox (core interprets internally)
        3. Decide actions per driver
        4. Dispatch actions and collect feedback
        5. Core learns from all action-outcome pairs

        Requires embedded CognitiveBlackbox (set_cognitive_engine).
        """
        if self._cognitive_engine is None:
            raise RuntimeError(
                "MIMO mode requires an embedded CognitiveBlackbox. Call set_cognitive_engine()."
            )

        if not self._active_drivers:
            raise RuntimeError("No active drivers for MIMO step.")

        agent = self._cognitive_engine
        results: dict[str, DriverFeedback] = {}

        # 1. Gather observations from ALL drivers
        observations: dict[str, tuple[DriverInput, dict]] = {}
        for name, driver in self._active_drivers.items():
            if not driver.is_connected:
                continue
            driver_input = driver.get_inputs()
            driver_input.source_id = driver_input.source_id or name
            perception_data = driver.get_perception_data(driver_input)
            observations[name] = (driver_input, perception_data)

        # 2. Feed observations into blackbox (core does all lifting/interpretation)
        for name, (driver_input, perception_data) in observations.items():
            agent.observe(driver_input, perception_data=perception_data)

        # 3. Decide and dispatch per driver
        for name, driver in self._active_drivers.items():
            if name not in observations or not driver.is_connected:
                continue
            driver_input, _ = observations[name]
            available_actions = driver.get_action_list(driver_input)
            selected_action = agent.decide(available_actions, source_id=name)

            self._world_revisions[name] = self._world_revisions.get(name, 0) + 1
            eff_tenant = str(
                getattr(getattr(agent, "workspace", None), "tenant_id", "") or "default"
            )
            eff_principal = str(principal_id or getattr(agent, "principal_id", "") or "")
            envelope, dispatched_action, denial_reason = self._authorize_and_reserve_envelope(
                driver,
                selected_action,
                tenant_id=eff_tenant,
                principal_id=eff_principal,
                available_actions=available_actions,
            )
            if envelope is None or dispatched_action is None:
                feedback = DriverFeedback(
                    success=False,
                    info={
                        "action_rejected_by_gateway": True,
                        "rejection_reason": denial_reason,
                        "driver_dispatched": False,
                    },
                )
                agent.update(selected_action, feedback, source_id=name)
                results[name] = feedback
                continue

            pre_send_denial = self._revalidate_before_send(
                name, envelope, tenant_id=eff_tenant, principal_id=eff_principal
            )
            if pre_send_denial is not None:
                results[name] = pre_send_denial
                continue

            try:
                raw_result = driver.send_output(dispatched_action)
                raw_feedback = driver.process_feedback(raw_result)
                ok, feedback = self._stamp_authoritative_feedback(
                    envelope, raw_feedback, raw_result=raw_result
                )
                if not ok:
                    results[name] = feedback
                    continue
            except BaseException as exc:
                self._effect_ledger.mark_unknown(envelope.operation_id, reason=str(exc))
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    raise
                results[name] = DriverFeedback(
                    success=False,
                    info={
                        "operation_id": envelope.operation_id,
                        "operation_state": "unknown",
                        "reconciliation_required": True,
                        "driver_dispatched": True,
                        "error": str(exc),
                    },
                )
                continue
            agent.update(dispatched_action, feedback, source_id=name)
            results[name] = feedback

        return results

    # ── Stats ─────────────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        """Return driver manager statistics."""
        return {
            "registered_drivers": len(self._drivers),
            "active_drivers": len(self._active_drivers),
            "primary_driver": self._primary_driver,
            "has_cognitive_engine": self._cognitive_engine is not None,
            "driver_names": list(self._drivers.keys()),
        }

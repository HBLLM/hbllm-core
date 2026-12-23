from __future__ import annotations

"""Integration tests for Grounded Device Manager & Sensory Bridging.

Verifies that DriverInput from connected devices adapts into SGE ObservationEnvelope
and PerceptualFeatureVectors, that MIMO multi-driver inputs fuse across modalities,
and that DeviceBridge infers modality capabilities.
"""

import numpy as np

from hbllm.drivers.base import (
    BaseDriver,
    DriverAction,
    DriverCapability,
    DriverFeedback,
    DriverInput,
    DriverModality,
)
from hbllm.drivers.cognitive_blackbox import CognitiveBlackbox
from hbllm.drivers.manager import DriverManager
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.features.composite_observation_adapter import (
    CompositeObservationAdapter,
)
from hbllm.serving.device_bridge import DeviceBridge, DeviceInfo


class MockSpatialDriver(BaseDriver):
    def __init__(self, name: str = "mock_camera") -> None:
        super().__init__(
            name=name,
            capabilities={DriverCapability.SPATIAL_2D, DriverCapability.STEP_BASED_EXECUTION},
        )

    def connect(self, target: object) -> bool:
        self.is_connected = True
        return True

    def disconnect(self) -> None:
        self.is_connected = False

    def get_inputs(self) -> DriverInput:
        grid = np.zeros((4, 4), dtype=int)
        grid[1, 2] = 5
        return DriverInput(
            raw_data=grid,
            modality=DriverModality.GRID_2D,
            source_id=self.name,
            metadata={"entities": [{"id": "obj1", "position": (1.0, 2.0), "color": 5.0}]},
        )

    def get_action_list(self, inputs: DriverInput) -> list[DriverAction]:
        return [DriverAction(action_id=1)]

    def send_output(self, action: DriverAction) -> object:
        return {"status": "ok"}

    def process_feedback(self, raw_result: object) -> DriverFeedback:
        return DriverFeedback(success=True)


class MockKinematicDriver(BaseDriver):
    def __init__(self, name: str = "mock_arm") -> None:
        super().__init__(
            name=name,
            capabilities={DriverCapability.DISCRETE_ACTIONS},
        )

    def connect(self, target: object) -> bool:
        self.is_connected = True
        return True

    def disconnect(self) -> None:
        self.is_connected = False

    def get_inputs(self) -> DriverInput:
        return DriverInput(
            raw_data=(1.5, 2.5, 0.0),
            modality=DriverModality.PROPRIOCEPTION,
            source_id=self.name,
            metadata={"velocities": (0.1, 0.0, 0.0), "gripper_state": 0.8},
        )

    def get_action_list(self, inputs: DriverInput) -> list[DriverAction]:
        return [DriverAction(action_id=2)]

    def send_output(self, action: DriverAction) -> object:
        return {"status": "ok"}

    def process_feedback(self, raw_result: object) -> DriverFeedback:
        return DriverFeedback(success=True)


class TestGroundedObservationAdapters:
    """Tests lifting of DriverInputs into SGE ObservationEnvelopes."""

    def test_adapt_grid_driver_input(self) -> None:
        adapter = CompositeObservationAdapter()
        grid = np.zeros((5, 5), dtype=int)
        grid[2, 3] = 4
        inp = DriverInput(
            raw_data=grid,
            modality=DriverModality.GRID_2D,
            source_id="camera_1",
            metadata={"step": 1, "entities": [{"id": "e1", "position": (2.0, 3.0), "color": 4.0}]},
        )
        envelope, features = adapter.adapt_driver_input(inp)

        assert envelope.source_modality == ModalitySource.VISION
        assert len(features) >= 1
        assert features[0].feature_metadata.get("entity_id") == "e1"

    def test_adapt_kinematic_driver_input(self) -> None:
        adapter = CompositeObservationAdapter()
        inp = DriverInput(
            raw_data=(1.0, 2.0, 3.0),
            modality=DriverModality.PROPRIOCEPTION,
            source_id="robot_joint_1",
            metadata={"gripper_state": 0.5},
        )
        envelope, _ = adapter.adapt_driver_input(inp)

        assert envelope.source_modality == ModalitySource.PROPRIOCEPTIVE
        assert envelope.metadata["position"] == [1.0, 2.0, 3.0]
        assert envelope.metadata["gripper_state"] == 0.5

    def test_adapt_text_driver_input(self) -> None:
        adapter = CompositeObservationAdapter()
        inp = DriverInput(
            raw_data="Pick up the red cube",
            modality=DriverModality.TEXT,
            source_id="chat_ui",
            metadata={"named_entities": {"OBJECT": ["red cube"]}},
        )
        envelope, features = adapter.adapt_driver_input(inp)

        assert envelope.source_modality == ModalitySource.TEXT
        assert len(features) >= 1


class TestDriverManagerGrounding:
    """Tests DriverManager with SGE grounding and multi-driver fusion."""

    def test_driver_manager_adapt_to_grounding(self) -> None:
        dm = DriverManager()
        grid = np.zeros((3, 3), dtype=int)
        inp = DriverInput(raw_data=grid, modality=DriverModality.GRID_2D)
        envelope, features = dm.adapt_to_grounded_observation(inp)

        assert envelope.source_modality == ModalitySource.VISION

    def test_fuse_mimo_observations(self) -> None:
        dm = DriverManager()
        cam = MockSpatialDriver()
        arm = MockKinematicDriver()

        dm.register(cam)
        dm.register(arm)
        dm.bind_concurrent(cam.name, target="sim")
        dm.bind_concurrent(arm.name, target="sim")

        fused = dm.fuse_mimo_observations(entity_id="robot_cell")
        assert fused.entity_id == "robot_cell"
        assert len(fused.fused_embedding) > 0
        assert len(fused.contributing_feature_ids) >= 1


class TestCognitiveBlackboxGrounding:
    """Tests that CognitiveBlackbox initializes epistemic engines with SGE grounding."""

    def test_epistemic_engine_has_grounding_bridge(self) -> None:
        cb = CognitiveBlackbox()
        engine = cb.get_epistemic_engine("test_domain")

        assert engine is not None
        assert engine.grounding_bridge is not None
        assert engine.grounding_bridge.services is engine.services

    def test_observe_grounds_driver_input_into_sge(self) -> None:
        cb = CognitiveBlackbox()
        grid = np.zeros((4, 4), dtype=int)
        grid[1, 2] = 3
        inp = DriverInput(
            raw_data=grid,
            modality=DriverModality.GRID_2D,
            source_id="camera_sensor",
            metadata={"entities": [{"id": "target_box", "position": (1.0, 2.0), "color": 3.0}]},
        )
        cb.observe(inp, perception_data={"grid": grid})

        engine = cb.get_epistemic_engine("camera_sensor")
        assert engine.grounding_bridge is not None
        # Verify SGE entity tracker ingested the observation
        candidates = engine.grounding_bridge.tracker.get_active_candidates()
        assert len(candidates) >= 1

    def test_decide_and_update_through_sge_motor_gateway(self) -> None:
        from hbllm.hcir.grounding.contracts.actions import ActionLifecycleState

        cb = CognitiveBlackbox()
        grid = np.zeros((4, 4), dtype=int)
        inp = DriverInput(
            raw_data=grid,
            modality=DriverModality.GRID_2D,
            source_id="robot_source",
            metadata={"entities": [{"id": "obj", "position": (2.0, 2.0), "color": 1.0}]},
        )
        cb.observe(inp, perception_data={"grid": grid})

        avail = [DriverAction(action_id=1, parameters={"speed": 0.5})]
        chosen = cb.decide(avail, source_id="robot_source")
        assert chosen.action_id == 1

        bridge = cb.get_epistemic_engine("robot_source").grounding_bridge
        assert bridge is not None
        assert bridge.state.last_execution_record is not None
        assert bridge.state.last_execution_record.state == ActionLifecycleState.DISPATCHED

        # Update with explicitly dispatched driver feedback
        cb.update(
            chosen,
            DriverFeedback(success=True, info={"driver_dispatched": True}),
            source_id="robot_source",
        )
        assert bridge.state.last_execution_record.state == ActionLifecycleState.EXECUTION_REPORTED

    def test_driver_manager_cognitive_step_full_sge_grounding_cycle(self) -> None:
        from hbllm.hcir.grounding.contracts.actions import ActionLifecycleState

        dm = DriverManager()
        cb = CognitiveBlackbox()
        dm.set_cognitive_engine(cb)

        cam = MockSpatialDriver(name="cam_primary")
        dm.register(cam)
        dm.bind(cam.name, target="world")

        # Execute single cognitive step
        feedback = dm.execute_cognitive_step()
        assert feedback.success is True

        engine = cb.get_epistemic_engine("cam_primary")
        assert engine.grounding_bridge is not None
        candidates = engine.grounding_bridge.tracker.get_active_candidates()
        assert len(candidates) >= 1
        assert engine.grounding_bridge.state.last_execution_record is not None
        assert (
            engine.grounding_bridge.state.last_execution_record.state
            == ActionLifecycleState.EXECUTION_REPORTED
        )

    def test_spy_driver_blocks_unauthorized_tampered_replayed_and_missing_target_sends(
        self,
    ) -> None:
        """Spy driver proves 0 sends on denial/tamper/replay/missing-target and 1 send when authorized."""
        from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState

        class _SpyDriver(BaseDriver):
            def __init__(self, name: str, actions: list[DriverAction]) -> None:
                super().__init__(name=name, capabilities={DriverCapability.DISCRETE_ACTIONS})
                self._actions = actions
                self.sends: list[DriverAction] = []

            def connect(self, target: object) -> bool:
                self.is_connected = True
                return True

            def disconnect(self) -> None:
                self.is_connected = False

            def get_inputs(self) -> DriverInput:
                return DriverInput(
                    raw_data=np.zeros((4, 4), dtype=int),
                    modality=DriverModality.GRID_2D,
                    source_id=self.name,
                    metadata={"entities": [{"id": "obj", "position": (2.0, 2.0), "color": 1.0}]},
                )

            def get_action_list(self, inputs: DriverInput) -> list[DriverAction]:
                return list(self._actions)

            def send_output(self, action: DriverAction) -> object:
                self.sends.append(action)
                return {"status": "ok"}

            def process_feedback(self, raw_result: object) -> DriverFeedback:
                return DriverFeedback(success=True, raw_response=raw_result)

        # 1. Excessive speed denied by gateway -> 0 sends
        dm_bad_speed = DriverManager()
        cb_bad_speed = CognitiveBlackbox()
        dm_bad_speed.set_cognitive_engine(cb_bad_speed)
        spy_speed = _SpyDriver(
            "spy_speed",
            [DriverAction(action_id=1, parameters={"speed": 999.0})],
        )
        dm_bad_speed.register(spy_speed)
        dm_bad_speed.bind(spy_speed.name, target="world")
        fb_speed = dm_bad_speed.execute_cognitive_step()
        assert fb_speed.success is False
        assert fb_speed.info["action_rejected_by_gateway"] is True
        assert fb_speed.info["driver_dispatched"] is False
        assert len(spy_speed.sends) == 0

        # 2. Kinematic MOVE without explicit target_id/target_position -> renderer fails closed, 0 sends
        dm_missing = DriverManager()
        cb_missing = CognitiveBlackbox()
        dm_missing.set_cognitive_engine(cb_missing)
        spy_missing = _SpyDriver(
            "spy_missing",
            [DriverAction(action_id=2, semantic_intent="MOVE", parameters={"speed": 1.0})],
        )
        dm_missing.register(spy_missing)
        dm_missing.bind(spy_missing.name, target="world")
        fb_missing = dm_missing.execute_cognitive_step()
        assert fb_missing.success is False
        assert len(spy_missing.sends) == 0

        # 3. Unsupported action (undeclared SLAM) -> 0 sends
        dm_unsup = DriverManager()
        cb_unsup = CognitiveBlackbox()
        dm_unsup.set_cognitive_engine(cb_unsup)
        bridge_unsup = cb_unsup.get_epistemic_engine("spy_unsup").grounding_bridge
        assert bridge_unsup is not None
        act_unsup, rej_unsup = bridge_unsup.process_motor(
            proposed_action="SLAM",
            action_data={"target_id": "e_obj", "speed": 1.0},
            world_state={
                "tracked_entities": {"e_obj": {"confidence": 0.95, "position": (1.0, 1.0)}}
            },
        )
        assert act_unsup is None and rej_unsup is not None
        assert rej_unsup["action_rejected_by_gateway"] is True

        # 4. Authorized single send, replay blocked (0 extra sends), tamper blocked (0 sends), feedback correlated
        dm_ok = DriverManager()
        cb_ok = CognitiveBlackbox()
        dm_ok.set_cognitive_engine(cb_ok)
        spy_ok = _SpyDriver(
            "spy_ok",
            [DriverAction(action_id=1, parameters={"speed": 0.5})],
        )
        dm_ok.register(spy_ok)
        dm_ok.bind(spy_ok.name, target="world")
        fb_ok = dm_ok.execute_cognitive_step()
        assert fb_ok.success is True
        assert fb_ok.info["driver_dispatched"] is True
        assert len(spy_ok.sends) == 1

        bridge_ok = cb_ok.get_epistemic_engine("spy_ok").grounding_bridge
        assert bridge_ok is not None
        assert bridge_ok.state.last_execution_record is not None
        assert (
            bridge_ok.state.last_execution_record.state == ActionLifecycleState.EXECUTION_REPORTED
        )
        verified = bridge_ok.verify_post_action_outcome({"success": True})
        assert verified is not None
        assert verified.state == ActionLifecycleState.COMPLETED

        # Replaying the already-consumed action token must fail closed
        replayed_ok, replay_err = cb_ok.verify_and_consume_dispatch(
            spy_ok.sends[0], source_id="spy_ok"
        )
        assert replayed_ok is False and replay_err

        # Tampering parameters after decide() must fail closed
        tampered = cb_ok.decide(
            [DriverAction(action_id=1, parameters={"speed": 0.5})], source_id="spy_ok"
        )
        tampered.parameters["speed"] = 50.0
        tamper_ok, tamper_err = cb_ok.verify_and_consume_dispatch(tampered, source_id="spy_ok")
        assert tamper_ok is False and "digest" in tamper_err.lower()

        # MIMO path also blocks denied driver without blocking authorized sibling
        dm_mimo = DriverManager()
        cb_mimo = CognitiveBlackbox()
        dm_mimo.set_cognitive_engine(cb_mimo)
        spy_m_ok = _SpyDriver("mimo_ok", [DriverAction(action_id=1, parameters={"speed": 0.5})])
        spy_m_bad = _SpyDriver("mimo_bad", [DriverAction(action_id=1, parameters={"speed": 999.0})])
        dm_mimo.register(spy_m_ok)
        dm_mimo.register(spy_m_bad)
        dm_mimo.bind_concurrent(spy_m_ok.name, target="world")
        dm_mimo.bind_concurrent(spy_m_bad.name, target="world")
        mimo_res = dm_mimo.execute_mimo_step()
        assert mimo_res["mimo_ok"].success is True
        assert mimo_res["mimo_bad"].success is False
        assert len(spy_m_ok.sends) == 1
        assert len(spy_m_bad.sends) == 0

    def test_async_dispatch_durable_ledger_generation_and_non_polluting_denial(
        self, tmp_path: object
    ) -> None:
        """Async dispatch enforces manager authority, durable SQLite UNKNOWN quarantine, generation fencing, and zero learning on denial."""
        import asyncio
        from pathlib import Path

        from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState
        from hbllm.hcir.stores.effect_operation_ledger import EffectOperationLedger

        class _AsyncSpyDriver(BaseDriver):
            def __init__(self, name: str, *, fail_send: bool = False) -> None:
                super().__init__(name=name, capabilities={DriverCapability.DISCRETE_ACTIONS})
                self.sends: list[DriverAction] = []
                self.fail_send = fail_send

            def connect(self, target: object) -> bool:
                self.is_connected = True
                return True

            def disconnect(self) -> None:
                self.is_connected = False

            def get_inputs(self) -> DriverInput:
                return DriverInput(
                    raw_data={}, modality=DriverModality.STRUCTURED, source_id=self.name
                )

            def get_action_list(self, inputs: DriverInput) -> list[DriverAction]:
                return [DriverAction(action_id=1, semantic_intent="INCREMENT")]

            def send_output(self, action: DriverAction) -> object:
                self.sends.append(action)
                if self.fail_send:
                    raise ConnectionError("actuator bus lost")
                return {"status": "ok"}

            def process_feedback(self, raw_result: object) -> DriverFeedback:
                return DriverFeedback(success=True, reward=1.0, raw_response=raw_result)

        ledger_path = Path(str(tmp_path)) / "effects.db"
        dm = DriverManager(effect_ledger_path=ledger_path)
        cb = CognitiveBlackbox()
        dm.set_cognitive_engine(cb)
        spy = _AsyncSpyDriver("async_spy")
        dm.register(spy)
        dm.bind("async_spy", target="world")

        # 1. Undeclared action denied on dispatch_action_async (0 sends) & no learning pollution
        fb_undec = asyncio.run(
            dm.dispatch_action_async(
                "async_spy", DriverAction(action_id=999, semantic_intent="NUKE")
            )
        )
        assert fb_undec.success is False
        assert fb_undec.info["driver_dispatched"] is False
        assert len(spy.sends) == 0
        st = cb.get_state("async_spy")
        assert st.total_reward == 0.0
        assert len(st.recent_action_history) == 0

        # 2. Declared action succeeds (1 send) and attaches signed ExecutionEnvelope
        fb_ok = asyncio.run(
            dm.dispatch_action_async(
                "async_spy", DriverAction(action_id=1, semantic_intent="INCREMENT")
            )
        )
        assert fb_ok.success is True
        assert len(spy.sends) == 1
        sent_env = spy.sends[0].execution_envelope
        assert sent_env is not None

        # 3. Replaying the same ExecutionEnvelope fails closed (0 extra sends)
        fb_replay = asyncio.run(
            dm.dispatch_action_async(
                "async_spy",
                DriverAction(action_id=1, semantic_intent="INCREMENT", execution_envelope=sent_env),
            )
        )
        assert fb_replay.success is False
        assert len(spy.sends) == 1

        # 4. Rebinding bumps driver_generation so old envelope is rejected
        dm.unbind()
        dm.bind("async_spy", target="world")
        fb_stale_gen = asyncio.run(
            dm.dispatch_action_async(
                "async_spy",
                DriverAction(action_id=1, semantic_intent="INCREMENT", execution_envelope=sent_env),
            )
        )
        assert fb_stale_gen.success is False
        assert "generation" in fb_stale_gen.info["rejection_reason"].lower()
        assert len(spy.sends) == 1

        # 5. Transport exception quarantines operation as UNKNOWN in durable SQLite ledger
        spy_fail = _AsyncSpyDriver("fail_spy", fail_send=True)
        dm.register(spy_fail)
        dm.bind_concurrent("fail_spy", target="world")
        fb_unk = asyncio.run(
            dm.dispatch_action_async(
                "fail_spy", DriverAction(action_id=1, semantic_intent="INCREMENT")
            )
        )
        assert fb_unk.success is False
        assert fb_unk.info["operation_state"] == "unknown"
        assert fb_unk.info["reconciliation_required"] is True
        reloaded = EffectOperationLedger(db_path=ledger_path)
        op_row = reloaded.get_operation(fb_unk.info["operation_id"])
        assert op_row is not None and op_row["state"] == "unknown"

        # 6. Counterfeit bare {"success": True} fails outcome verification on spatial channel
        bridge = cb.get_epistemic_engine("async_spy").grounding_bridge
        assert bridge is not None
        act_sp, rej_sp = bridge.process_motor(
            proposed_action="PUSH",
            action_data={"target_id": "e_crate", "target_position": (2.0, 2.0), "speed": 1.0},
            world_state={
                "tracked_entities": {"e_crate": {"confidence": 0.95, "position": (2.0, 2.0)}}
            },
        )
        assert act_sp == "PUSH" and rej_sp is None
        fake_ver = bridge.verify_post_action_outcome({"success": True})
        assert fake_ver is not None and fake_ver.state == ActionLifecycleState.FAILED

    def test_e479e6b4_prior_denial_acl_envelope_integrity_continuous_path_and_recovery(
        self, tmp_path: object
    ) -> None:
        """Close all e479e6b4 P0 motor/gateway/ledger/learning gaps with negative spy tests."""
        import asyncio
        from pathlib import Path

        import pytest

        from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
        from hbllm.hcir.grounding.actions.renderers import KinematicRenderer
        from hbllm.hcir.grounding.contracts.actions import (
            ActionExecutionRecord,
            ExecutionEnvelope,
            SymbolicActionIntent,
        )
        from hbllm.hcir.grounding.contracts.enums import ActionLifecycleState
        from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
        from hbllm.hcir.stores.effect_operation_ledger import EffectOperationLedger

        class _AclSpyDriver(BaseDriver):
            def __init__(self, name: str) -> None:
                super().__init__(name=name, capabilities={DriverCapability.DISCRETE_ACTIONS})
                self.sends: list[DriverAction] = []

            def connect(self, target: object) -> bool:
                self.is_connected = True
                return True

            def disconnect(self) -> None:
                self.is_connected = False

            def get_inputs(self) -> DriverInput:
                return DriverInput(
                    raw_data={}, modality=DriverModality.STRUCTURED, source_id=self.name
                )

            def get_action_list(self, inputs: DriverInput) -> list[DriverAction]:
                return [DriverAction(action_id=1, semantic_intent="INCREMENT")]

            def send_output(self, action: DriverAction) -> object:
                self.sends.append(action)
                return {"status": "ok"}

            def process_feedback(self, raw_result: object) -> DriverFeedback:
                return DriverFeedback(success=True, reward=2.0, raw_response=raw_result)

        ledger_path = Path(str(tmp_path)) / "recovery.db"
        seed_ledger = EffectOperationLedger(db_path=ledger_path)
        dummy_env = ExecutionEnvelope(
            operation_id="op_crashed_1",
            intent_id="i_c",
            payload_id="p_c",
            validation_id="v_c",
            tenant_id="t1",
            principal_id="alice",
            actor_id="alice",
            device_id="acl_dev",
            driver_generation=0,
            world_revision=0,
            action_id=1,
            semantic_intent="INCREMENT",
            execution_channel="discrete_device_actuator",
            payload_json="{}",
            payload_digest="d",
            action_digest="a",
            issued_at=100.0,
            expires_at=9_999_999_999.0,
        )
        ok_seed, _ = seed_ledger.reserve_for_send(
            dummy_env,
            expected_device_id="acl_dev",
            expected_generation=0,
            expected_tenant_id="t1",
            expected_principal_id="alice",
        )
        assert ok_seed is True

        dm = DriverManager(effect_ledger_path=ledger_path)
        recovered = dm._effect_ledger.get_operation("op_crashed_1")
        assert recovered is not None and recovered["state"] == "unknown"

        cb = CognitiveBlackbox()
        dm.set_cognitive_engine(cb)
        spy = _AclSpyDriver("acl_dev")
        dm.register(spy)
        dm.register_device_scope("acl_dev", tenant_id="t1", principal_id="alice")
        dm.bind("acl_dev", target="world")

        # 1. Prior canonical denial is NEVER re-authorized even if action_id is declared
        denied_action = DriverAction(
            action_id=1,
            semantic_intent="INCREMENT",
            authorization_metadata={
                "authorized": False,
                "rejected": True,
                "rejection_reasons": ["blocked"],
            },
        )
        fb_denied = asyncio.run(
            dm.dispatch_action_async("acl_dev", denied_action, tenant_id="t1", principal_id="alice")
        )
        assert fb_denied.success is False
        assert "prior canonical denial" in fb_denied.info["rejection_reason"].lower()
        assert len(spy.sends) == 0

        # 2. Device ACL blocks wrong principal & wrong tenant (0 sends)
        fb_bob = asyncio.run(
            dm.dispatch_action_async(
                "acl_dev",
                DriverAction(action_id=1, semantic_intent="INCREMENT"),
                tenant_id="t1",
                principal_id="bob",
            )
        )
        fb_t2 = asyncio.run(
            dm.dispatch_action_async(
                "acl_dev",
                DriverAction(action_id=1, semantic_intent="INCREMENT"),
                tenant_id="t2",
                principal_id="alice",
            )
        )
        assert fb_bob.success is False and fb_t2.success is False
        assert len(spy.sends) == 0

        # 3. Client operation idempotency deduplicates retries with fresh validation IDs
        fb_c1 = asyncio.run(
            dm.dispatch_action_async(
                "acl_dev",
                DriverAction(action_id=1, semantic_intent="INCREMENT"),
                tenant_id="t1",
                principal_id="alice",
                client_operation_id="cli-op-42",
            )
        )
        fb_c2 = asyncio.run(
            dm.dispatch_action_async(
                "acl_dev",
                DriverAction(action_id=1, semantic_intent="INCREMENT"),
                tenant_id="t1",
                principal_id="alice",
                client_operation_id="cli-op-42",
            )
        )
        assert fb_c1.success is True and fb_c2.success is False
        assert len(spy.sends) == 1

        # 4. Governed cb.update without driver_dispatched=True does NOT pollute reward/history
        st_before = cb.get_state("acl_dev")
        rew_before = st_before.total_reward
        hist_before = len(st_before.recent_action_history)
        cb.update(
            DriverAction(action_id=1, semantic_intent="INCREMENT"),
            DriverFeedback(success=True, reward=99.0),
            source_id="acl_dev",
        )
        assert st_before.total_reward == rew_before
        assert len(st_before.recent_action_history) == hist_before

        # 5. Gateway rejects forged record, dummy payload, missing confidence & continuous segment barrier
        gw = ActionValidationGateway(min_visibility_confidence=0.5, max_velocity=5.0)
        kin = KinematicRenderer()
        intent = SymbolicActionIntent(
            intent_id="i_seg",
            action_type="MOVE",
            target_ref=GroundedEntityRef("e_t"),
            parameters={"speed": 1.0},
        )
        payload = kin.render(
            intent, {"current_position": (0.0, 0.0), "target_position": (10.0, 0.0)}
        )
        v_no_conf = gw.validate_action(intent, payload, {"tracked_entities": {"e_t": {}}})
        assert v_no_conf.is_authorized is False
        v_bar = gw.validate_action(
            intent,
            payload,
            {
                "tracked_entities": {"e_t": {"confidence": 0.9}},
                "forbidden_regions": [{"x": (2.1, 2.2), "y": (-0.5, 0.5)}],
            },
        )
        assert v_bar.is_authorized is False
        import pytest

        with pytest.raises(ValueError, match="dispatch_mac"):
            gw.issue_execution_envelope(
                record=ActionExecutionRecord(
                    intent_id="i_seg",
                    payload_id=payload.payload_id,
                    state=ActionLifecycleState.DISPATCHED,
                ),
                payload=payload,
                device_id="acl_dev",
                driver_generation=0,
                world_revision=0,
                action_id=1,
                semantic_intent="MOVE",
                action_digest="dig",
            )
        v_ok = gw.validate_action(
            intent, payload, {"tracked_entities": {"e_t": {"confidence": 0.9}}}
        )
        rec_ok = gw.dispatch_action(intent, payload, v_ok)
        dummy_payload = kin.render(
            intent, {"current_position": (0.0, 0.0), "target_position": (1.0, 0.0)}
        )
        with pytest.raises(ValueError, match="mismatches originally validated payload"):
            gw.issue_execution_envelope(
                record=rec_ok,
                payload=dummy_payload,
                device_id="acl_dev",
                driver_generation=0,
                world_revision=0,
                action_id=1,
                semantic_intent="MOVE",
                action_digest="dig",
            )
        env_ok = gw.issue_execution_envelope(
            record=rec_ok,
            payload=payload,
            device_id="acl_dev",
            driver_generation=0,
            world_revision=0,
            action_id=1,
            semantic_intent="MOVE",
            action_digest="dig",
        )
        gw.revoke_operation(env_ok.operation_id)
        rev_ok, rev_err = gw.verify_execution_envelope(
            env_ok, device_id="acl_dev", driver_generation=0, action_digest="dig"
        )
        assert rev_ok is False and "revoked" in rev_err.lower()

    def test_d4fe5dc5_revoked_device_scope_ownership_and_volatile_ledger(
        self, tmp_path: object
    ) -> None:
        """P0 #1 (d4fe5dc5): revoked scope NEVER becomes unscoped; ownership change bumps gen; ':memory:' rejected."""
        import asyncio
        from pathlib import Path

        import pytest

        from hbllm.drivers.base import (
            BaseDriver,
            DriverAction,
            DriverCapability,
            DriverFeedback,
            DriverInput,
            DriverModality,
        )
        from hbllm.drivers.cognitive_blackbox import CognitiveBlackbox
        from hbllm.drivers.manager import DriverManager

        class _RevSpyDriver(BaseDriver):
            def __init__(self, name: str) -> None:
                super().__init__(name=name, capabilities={DriverCapability.DISCRETE_ACTIONS})
                self.sends: list[DriverAction] = []
                self.is_connected = True

            def connect(self, target: object) -> bool:
                self.is_connected = True
                return True

            def disconnect(self) -> None:
                self.is_connected = False

            def get_inputs(self) -> DriverInput:
                return DriverInput(
                    raw_data={}, modality=DriverModality.STRUCTURED, source_id=self.name
                )

            def get_action_list(self, inputs: DriverInput) -> list[DriverAction]:
                return [DriverAction(action_id=1, semantic_intent="PING")]

            def send_output(self, action: DriverAction) -> object:
                self.sends.append(action)
                return {"ok": True}

            def process_feedback(self, raw_result: object) -> DriverFeedback:
                return DriverFeedback(success=True, reward=1.0, raw_response=raw_result)

        # 1. require_durable_ledger rejects None and ":memory:"
        with pytest.raises(ValueError, match="Durable"):
            DriverManager(effect_ledger_path=None, require_durable_ledger=True)
        with pytest.raises(ValueError, match="Durable"):
            DriverManager(effect_ledger_path=":memory:", require_durable_ledger=True)

        ledger_path = Path(str(tmp_path)) / "rev_scope.db"
        dm = DriverManager(
            effect_ledger_path=ledger_path,
            require_durable_ledger=True,
            require_device_scope=True,
        )
        cb = CognitiveBlackbox()
        dm.set_cognitive_engine(cb)
        spy = _RevSpyDriver("rev_dev")
        dm.register(spy)
        dm.bind("rev_dev", target="world")

        # 2. Unregistered device denied when require_device_scope=True
        fb_unreg = asyncio.run(
            dm.dispatch_action_async(
                "rev_dev",
                DriverAction(action_id=1, semantic_intent="PING"),
                tenant_id="t1",
                principal_id="alice",
            )
        )
        assert fb_unreg.success is False and len(spy.sends) == 0

        # 3. Register alice -> bob denied, alice allowed (1 send)
        dm.register_device_scope("rev_dev", tenant_id="t1", principal_id="alice")
        fb_bob_pre = asyncio.run(
            dm.dispatch_action_async(
                "rev_dev",
                DriverAction(action_id=1, semantic_intent="PING"),
                tenant_id="t1",
                principal_id="bob",
            )
        )
        assert fb_bob_pre.success is False and len(spy.sends) == 0
        fb_alice = asyncio.run(
            dm.dispatch_action_async(
                "rev_dev",
                DriverAction(action_id=1, semantic_intent="PING"),
                tenant_id="t1",
                principal_id="alice",
            )
        )
        assert fb_alice.success is True and len(spy.sends) == 1
        old_env = spy.sends[0].execution_envelope
        assert old_env is not None

        # 4. Revoke scope -> BOTH bob AND alice denied (NEVER falls back to unscoped!), 0 extra sends
        dm.revoke_device_scope("rev_dev")
        for pid in ("alice", "bob"):
            fb_rev = asyncio.run(
                dm.dispatch_action_async(
                    "rev_dev",
                    DriverAction(action_id=1, semantic_intent="PING"),
                    tenant_id="t1",
                    principal_id=pid,
                )
            )
            assert fb_rev.success is False
            assert "revoked" in fb_rev.info["rejection_reason"].lower()
        assert len(spy.sends) == 1

        # 5. Reassign to bob -> generation bumped, alice's old approval invalid, bob allowed once
        dm.register_device_scope("rev_dev", tenant_id="t1", principal_id="bob")
        fb_old_env = asyncio.run(
            dm.dispatch_action_async(
                "rev_dev",
                DriverAction(action_id=1, semantic_intent="PING", execution_envelope=old_env),
                tenant_id="t1",
                principal_id="bob",
            )
        )
        assert fb_old_env.success is False and len(spy.sends) == 1
        fb_bob_new = asyncio.run(
            dm.dispatch_action_async(
                "rev_dev",
                DriverAction(action_id=1, semantic_intent="PING"),
                tenant_id="t1",
                principal_id="bob",
            )
        )
        assert fb_bob_new.success is True and len(spy.sends) == 2

        # 6. Also enforce revocation on execute_cognitive_step (direct single-driver path)
        dm.revoke_device_scope("rev_dev")
        fb_single = dm.execute_cognitive_step(cb, principal_id="bob")
        assert fb_single.success is False and len(spy.sends) == 2
        assert "revoked" in fb_single.info["rejection_reason"].lower()


class TestDeviceBridgeModalities:
    """Tests DeviceBridge modality inference for SGE."""

    def test_device_info_inferred_modalities(self) -> None:
        phone = DeviceInfo(
            device_id="phone-1",
            tenant_id="t1",
            device_type="mobile",
            capabilities=["audio", "display", "camera"],
        )
        mods = phone.modalities
        assert "audio" in mods
        assert "vision" in mods
        assert "text" in mods

    def test_device_bridge_get_device_modalities(self) -> None:
        bridge = DeviceBridge()
        bridge.register_device(
            DeviceInfo(
                device_id="speaker-1",
                tenant_id="t1",
                device_type="speaker",
                capabilities=["audio"],
            )
        )
        mods = bridge.get_device_modalities("speaker-1")
        assert mods == ["audio"]

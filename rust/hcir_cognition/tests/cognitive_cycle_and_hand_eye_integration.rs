//! Phases 1, 4, and 8 end-to-end integration tests:
//! - 13-stage `CognitiveCycleContract` over canonical `IntegratedRuntime` durable commit & restart.
//! - Denied/revoked cycles fail closed.
//! - Sensorimotor `CrossModalLoopCoordinator` handles actuator failure, unexpected movement,
//!   delayed/missing targets, and replanning (explicitly `SIMULATED_TRANSPORT_HARDWARE_BLOCKED`).
//! - Multilingual (`en`, `si`, `ta`) grounding + abstention + compositional separation.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::LanguageProfileDoc;
use hbllm_hcir_cognition::{
    expand_tokens_with_profile_synonyms, CognitiveCycleContract, CorticalInput,
    CrossModalAuthorizationGate, CrossModalLoopCoordinator, CrossModalTransport,
    IntegratedAudioInput, IntegratedRequest, IntegratedRuntime, IntegratedVisionInput,
    ModalityKind, ObservationEnvelope, OutputCommand, OutputFeedback, PlanStep, SensorSample,
    SensoryInputEvent, StripsOperator, TemporalAlignmentPolicy, TrustedVerificationEnv,
};
use hbllm_hcir_kernel::{Host, WorkspaceRuntime};

#[test]
fn end_to_end_cognitive_cycle_contract_durable_restart_and_revocation() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_w8_cycle_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.snap");

    let host = Host::new();
    host.set_access("t1", "w1", "p1", true).unwrap();
    let (mut runtime, _) =
        WorkspaceRuntime::open_or_init(host, "t1", "w1", "p1", &snap, vec![], &BTreeSet::new())
            .unwrap();

    let engine = IntegratedRuntime::new();
    let req = IntegratedRequest {
        idempotency_key: "cyc-1".into(),
        text_query: "check sensor status".into(),
        language_tag: Some("en".into()),
        sensor: Some(hbllm_hcir_vm::SensorObservation {
            sensor_id: "temp_1".into(),
            value: 22.5,
            unit: "C".into(),
        }),
        ..Default::default()
    };
    let env = TrustedVerificationEnv {
        principal: Some("p1".into()),
        granted_scopes: BTreeSet::from(["state.read".into(), "turn.execute".into()]),
        authority_epoch: 1,
        policy_version: "node-v1".into(),
        policy_allows: true,
        schema_version_supported: true,
        now_ms: 1000,
        deadline_ms: 5000,
        ..Default::default()
    };

    let receipt = engine
        .execute_durable_turn_with_env(&mut runtime, &req, &BTreeSet::new(), &env, None, None, None)
        .expect("durable turn");
    let contract = CognitiveCycleContract::from_integrated_cycle(
        &req,
        &env,
        &receipt,
        vec!["monitor_temp".into()],
        Some("sensor_delta_ok".into()),
        true,
    );
    assert_eq!(contract.cycle_id, "cyc-1");
    assert!(contract.observation_present);
    assert!(contract.authorization_approved);
    assert!(contract.belief_revision_after >= 1);
    assert!(contract.learning_updated);

    // Restart preserves exact durable replay receipt.
    drop(runtime);
    let host2 = Host::new();
    host2.set_access("t1", "w1", "p1", true).unwrap();
    let (mut runtime2, _) =
        WorkspaceRuntime::open_or_init(host2, "t1", "w1", "p1", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let replayed = engine
        .execute_durable_turn_with_env(
            &mut runtime2,
            &req,
            &BTreeSet::new(),
            &env,
            None,
            None,
            None,
        )
        .expect("replayed turn");
    assert!(replayed.turn.replayed);
    assert_eq!(replayed.integrated_digest, receipt.integrated_digest);

    // Revoked verification env marks cycle unauthorized (fail closed).
    let revoked_env = TrustedVerificationEnv {
        grant_revoked: true,
        ..env
    };
    let denied_contract = CognitiveCycleContract::from_integrated_cycle(
        &req,
        &revoked_env,
        &receipt,
        vec![],
        None,
        false,
    );
    assert!(!denied_contract.authorization_approved);

    let _ = fs::remove_dir_all(&dir);
}

struct TokenGate(&'static str);
impl CrossModalAuthorizationGate for TokenGate {
    fn authorize(&self, cmd: &OutputCommand) -> Result<(), String> {
        if cmd.authorization_token == self.0 {
            Ok(())
        } else {
            Err("unauthorized_token".into())
        }
    }
}

struct FlakySimTransport {
    calls: usize,
    fail_first: bool,
}
impl CrossModalTransport for FlakySimTransport {
    fn is_simulated(&self) -> bool {
        true
    }
    fn dispatch(&mut self, cmd: &OutputCommand) -> Result<OutputFeedback, String> {
        self.calls += 1;
        if self.fail_first && self.calls == 1 {
            return Ok(OutputFeedback {
                idempotency_key: cmd.idempotency_key.clone(),
                feedback_modality: ModalityKind::Sensor,
                executed: true,
                error_magnitude: 0.9, // unexpected movement beyond tolerance
                achieved_facts: BTreeSet::new(),
                lost_ack: false,
                detail: "overshoot".into(),
            });
        }
        Ok(OutputFeedback {
            idempotency_key: cmd.idempotency_key.clone(),
            feedback_modality: ModalityKind::Sensor,
            executed: true,
            error_magnitude: 0.01,
            achieved_facts: BTreeSet::from(["at_target".into()]),
            lost_ack: false,
            detail: "ok".into(),
        })
    }
}

#[test]
fn sensorimotor_loop_handles_missing_target_auth_deny_and_unexpected_movement_replan() {
    let mut coord = CrossModalLoopCoordinator::new();
    let gate = TokenGate("valid-tok");
    let bad_gate = TokenGate("other-tok");
    let mut tr = FlakySimTransport {
        calls: 0,
        fail_first: true,
    };
    let ops = vec![StripsOperator {
        id: "op_move_to".into(),
        capability: "move_to".into(),
        preconditions: BTreeSet::from(["visible".into()]),
        add_effects: BTreeSet::from(["at_target".into()]),
        delete_effects: BTreeSet::new(),
        cost: 1,
    }];
    let goal = BTreeSet::from(["at_target".into()]);
    let init = BTreeSet::from(["visible".into()]);

    // Missing / NaN-corrupted observation aborts honestly.
    let bad_input = vec![SensoryInputEvent {
        event_id: "e0".into(),
        modality: ModalityKind::Vision,
        subject_id: "cup".into(),
        features: BTreeMap::from([("x".into(), f64::NAN)]),
        symbols: BTreeSet::new(),
        confidence: 0.9,
        timestamp_ms: 10,
    }];
    let miss = coord.execute_cross_modal_cycle(
        &bad_input,
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &gate,
        &mut tr,
        2,
    );
    assert!(!miss.goal_achieved);
    assert_eq!(
        miss.validation_level,
        "SIMULATED_TRANSPORT_HARDWARE_BLOCKED"
    );

    let good_input = vec![SensoryInputEvent {
        event_id: "e1".into(),
        modality: ModalityKind::Vision,
        subject_id: "cup".into(),
        features: BTreeMap::from([("x".into(), 1.0), ("y".into(), 2.0), ("z".into(), 0.5)]),
        symbols: BTreeSet::from(["cup".into()]),
        confidence: 0.95,
        timestamp_ms: 20,
    }];
    // Unauthorized token blocked before transport dispatch.
    let denied = coord.execute_cross_modal_cycle(
        &good_input,
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &bad_gate,
        &mut tr,
        1,
    );
    assert!(!denied.goal_achieved);
    assert_eq!(tr.calls, 0);

    // Overshoot triggers replanning and succeeds on attempt 2.
    let ok = coord.execute_cross_modal_cycle(
        &good_input,
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &gate,
        &mut tr,
        3,
    );
    assert!(ok.goal_achieved);
    assert!(ok.corrective_replan_count >= 1);
    assert_eq!(ok.validation_level, "SIMULATED_TRANSPORT_HARDWARE_BLOCKED");

    // Multilingual declarative synonym grounding across en/si/ta remains profile-driven.
    let profiles = LanguageProfileDoc::builtin_profiles();
    assert!(expand_tokens_with_profile_synonyms(&["on"], &profiles["en"]).contains("on"));
    assert!(expand_tokens_with_profile_synonyms(&["මත"], &profiles["si"]).contains("මතට"));
    assert!(expand_tokens_with_profile_synonyms(&["மேல்"], &profiles["ta"]).contains("மீது"));
}

struct FailingThenAltTransport {
    calls: Vec<String>,
    lose_ack: bool,
}
impl CrossModalTransport for FailingThenAltTransport {
    fn is_simulated(&self) -> bool {
        true
    }
    fn dispatch(&mut self, cmd: &OutputCommand) -> Result<OutputFeedback, String> {
        self.calls.push(cmd.action.clone());
        if self.lose_ack {
            return Ok(OutputFeedback {
                idempotency_key: cmd.idempotency_key.clone(),
                feedback_modality: ModalityKind::Actuator,
                executed: false,
                error_magnitude: 1.0,
                achieved_facts: BTreeSet::new(),
                lost_ack: true,
                detail: "ack dropped".into(),
            });
        }
        if cmd.action == "fast_risky" {
            return Ok(OutputFeedback {
                idempotency_key: cmd.idempotency_key.clone(),
                feedback_modality: ModalityKind::Sensor,
                executed: false,
                error_magnitude: 1.0,
                achieved_facts: BTreeSet::new(),
                lost_ack: false,
                detail: "actuator jam".into(),
            });
        }
        Ok(OutputFeedback {
            idempotency_key: cmd.idempotency_key.clone(),
            feedback_modality: ModalityKind::Sensor,
            executed: true,
            error_magnitude: 0.01,
            achieved_facts: BTreeSet::from(["placed".into()]),
            lost_ack: false,
            detail: "ok".into(),
        })
    }
}

#[test]
fn full_single_runtime_multimodal_pipeline_temporal_gates_and_learned_restart_recovery() {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hbllm_w9_e2e_{nanos}"));
    fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.snap");

    // 1. Real single-runtime multimodal durable cycle (vision + audio + sensor + plan + cortical).
    let raw_frame = b"cam-frame-1".to_vec();
    let frame_digest = blake3::hash(&raw_frame).to_hex().to_string();
    let req = IntegratedRequest {
        idempotency_key: "w9-cycle-1".into(),
        text_query: "place cup".into(),
        language_tag: Some("en".into()),
        vision_input: Some(IntegratedVisionInput {
            max_width: 64,
            max_height: 64,
            frame_width: 16,
            frame_height: 16,
            channels: 3,
            frame_index: 1,
            frame_digest: frame_digest.clone(),
            tracks: vec![("cup".into(), [1.0, 2.0, 2.0, 3.0], false)],
        }),
        audio_input: Some(IntegratedAudioInput {
            model_available: true,
            sample_rate_hz: 16_000,
            channels: 1,
            utterance_id: "u1".into(),
            speaker_id: "user".into(),
            text: "place cup".into(),
            is_final: true,
            self_output_history: vec![],
        }),
        sensor_pair: Some((
            SensorSample {
                sample_id: "s1".into(),
                sensor_id: "force".into(),
                value: Some(1.0),
                timestamp_ms: 1000,
                unit: "N".into(),
                reference_frame: "tool".into(),
                calibration_rev: 1,
                uncertainty: 0.01,
            },
            SensorSample {
                sample_id: "s2".into(),
                sensor_id: "force".into(),
                value: Some(3.0),
                timestamp_ms: 2000,
                unit: "N".into(),
                reference_frame: "tool".into(),
                calibration_rev: 1,
                uncertainty: 0.01,
            },
        )),
        plan_steps: vec![PlanStep {
            id: "reach".into(),
            capability: "motor.reach".into(),
            depends_on: vec![],
            preconditions: vec![],
            cost: 1,
        }],
        plan_budget_limit: 5,
        cortical_input: Some(CorticalInput {
            frame_index: 1,
            height: 4,
            width: 4,
            start: (0, 0),
            goal: (0, 2),
            static_barriers: vec![],
            hazard_tracks: vec![(2, 1, 0, 1)],
            hazard_horizon: 2,
            hazard_threshold: 0.5,
            observed_objects: vec![("cup".into(), [1.0, 2.0, 2.0, 3.0], false)],
            raw_observation: raw_frame.clone(),
            envelope: ObservationEnvelope {
                observation_id: "obs-1".into(),
                source_id: "cam0".into(),
                modality: "vision".into(),
                sequence: 1,
                timestamp_ms: 2000,
                clock_domain: "mono".into(),
                payload_digest: frame_digest,
                payload_bytes_len: raw_frame.len(),
                allowed_use: "perception".into(),
                metadata: BTreeMap::new(),
            },
            principal: Some("p1".into()),
            granted_scopes: BTreeSet::from(["motor.actuate".into()]),
            now_ms: 2000,
            deadline_ms: 6000,
        }),
        ..Default::default()
    };
    let env_without_write = TrustedVerificationEnv {
        principal: Some("p1".into()),
        granted_scopes: BTreeSet::from([
            "state.read".into(),
            "turn.execute".into(),
            "motor.actuate".into(),
        ]),
        authority_epoch: 1,
        policy_version: "node-v1".into(),
        policy_allows: true,
        schema_version_supported: true,
        now_ms: 2000,
        deadline_ms: 6000,
        ..Default::default()
    };

    let host = Host::new();
    host.set_access("t1", "w1", "p1", true).unwrap();
    let (mut rt, _) =
        WorkspaceRuntime::open_or_init(host, "t1", "w1", "p1", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let engine = IntegratedRuntime::new();
    let denied_err = engine
        .execute_durable_turn_with_env(
            &mut rt,
            &req,
            &BTreeSet::new(),
            &env_without_write,
            None,
            None,
            None,
        )
        .expect_err("missing state.write must fail closed");
    assert!(
        format!("{denied_err:?}").contains("CorticalVerificationDenied"),
        "unexpected error: {denied_err:?}"
    );

    let mut env = env_without_write;
    env.granted_scopes.insert("state.write".into());
    let receipt = engine
        .execute_durable_turn_with_env(&mut rt, &req, &BTreeSet::new(), &env, None, None, None)
        .expect("full multimodal durable cycle");
    let fused = receipt.fused.as_ref().expect("fused summary populated");
    assert_eq!(fused.vision_tracked_objects, 1);
    assert_eq!(fused.sensor_delta, Some(2.0));
    assert_eq!(fused.cortical_approved, Some(true));
    assert!(fused.cortical_proposed_ops >= 1);

    // Reopen durable workspace snapshot and verify exact replay digest survived restart.
    drop(rt);
    let host_reopen = Host::new();
    host_reopen.set_access("t1", "w1", "p1", true).unwrap();
    let (mut rt_reopen, _) = WorkspaceRuntime::open_or_init(
        host_reopen,
        "t1",
        "w1",
        "p1",
        &snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    let replayed = engine
        .execute_durable_turn_with_env(
            &mut rt_reopen,
            &req,
            &BTreeSet::new(),
            &env,
            None,
            None,
            None,
        )
        .expect("replayed multimodal durable cycle");
    assert!(replayed.turn.replayed);
    assert_eq!(replayed.integrated_digest, receipt.integrated_digest);

    let contract = CognitiveCycleContract::from_integrated_cycle(
        &req,
        &env,
        &receipt,
        vec!["place_cup".into()],
        Some("feedback_pending".into()),
        false,
    );
    assert!(contract.authorization_approved);
    assert!(contract.cortical_proposed_ops >= 1);
    assert_eq!(contract.proposed_actions, vec!["reach"]);

    // 2. Temporal hand-eye gates: stale, low-confidence, pre-command feedback, late feedback, lost ack.
    let gate = TokenGate("valid-tok");
    let ops = vec![
        StripsOperator {
            id: "fast_risky".into(),
            capability: "place".into(),
            preconditions: BTreeSet::from(["ready".into()]),
            add_effects: BTreeSet::from(["placed".into()]),
            delete_effects: BTreeSet::new(),
            cost: 1,
        },
        StripsOperator {
            id: "slow_safe".into(),
            capability: "place".into(),
            preconditions: BTreeSet::from(["ready".into()]),
            add_effects: BTreeSet::from(["placed".into()]),
            delete_effects: BTreeSet::new(),
            cost: 3,
        },
    ];
    let goal = BTreeSet::from(["placed".into()]);
    let init = BTreeSet::from(["ready".into()]);
    let mut coord = CrossModalLoopCoordinator::new();
    let mut tr = FailingThenAltTransport {
        calls: vec![],
        lose_ack: false,
    };
    let policy = TemporalAlignmentPolicy {
        now_ms: 5000,
        max_observation_age_ms: 500,
        min_confidence: 0.7,
        max_feedback_lag_ms: 1000,
    };
    let stale_ev = SensoryInputEvent {
        event_id: "stale".into(),
        modality: ModalityKind::Vision,
        subject_id: "cup".into(),
        features: BTreeMap::from([("x".into(), 1.0)]),
        symbols: BTreeSet::new(),
        confidence: 0.9,
        timestamp_ms: 1000, // 4000ms old > 500ms
    };
    let low_conf_ev = SensoryInputEvent {
        event_id: "lowc".into(),
        modality: ModalityKind::Vision,
        subject_id: "cup".into(),
        features: BTreeMap::from([("x".into(), 1.0)]),
        symbols: BTreeSet::new(),
        confidence: 0.3, // < 0.7
        timestamp_ms: 4900,
    };
    let rep_bad = coord.execute_cross_modal_cycle_timed(
        &[stale_ev, low_conf_ev],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &policy,
        5100,
        &gate,
        &mut tr,
        2,
    );
    assert_eq!(rep_bad.stale_observations_rejected, 1);
    assert_eq!(rep_bad.low_confidence_rejected, 1);
    assert!(!rep_bad.trace.goal_achieved);
    assert!(tr.calls.is_empty());

    let fresh_ev = SensoryInputEvent {
        event_id: "fresh".into(),
        modality: ModalityKind::Vision,
        subject_id: "cup".into(),
        features: BTreeMap::from([("x".into(), 1.0)]),
        symbols: BTreeSet::from(["cup".into()]),
        confidence: 0.95,
        timestamp_ms: 4950,
    };
    // Pre-command feedback rejected before dispatch.
    let rep_early = coord.execute_cross_modal_cycle_timed(
        std::slice::from_ref(&fresh_ev),
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &policy,
        4000,
        &gate,
        &mut tr,
        2,
    );
    assert!(!rep_early.temporal_alignment_ok);
    assert!(tr.calls.is_empty());

    // Excessively delayed feedback rejected before dispatch.
    let rep_late = coord.execute_cross_modal_cycle_timed(
        std::slice::from_ref(&fresh_ev),
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &policy,
        9000,
        &gate,
        &mut tr,
        2,
    );
    assert!(!rep_late.temporal_alignment_ok);
    assert!(tr.calls.is_empty());

    // Lost acknowledgement stops without blind retry AND blocks subsequent resend on the same coordinator.
    tr.lose_ack = true;
    let rep_lost = coord.execute_cross_modal_cycle_timed(
        std::slice::from_ref(&fresh_ev),
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &policy,
        5200,
        &gate,
        &mut tr,
        3,
    );
    assert_eq!(
        rep_lost.trace.aborted_reason.as_deref(),
        Some("lost_ack_pending_reconciliation")
    );
    assert_eq!(tr.calls.len(), 1);
    let rep_retry_blocked = coord.execute_cross_modal_cycle_timed(
        std::slice::from_ref(&fresh_ev),
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &policy,
        5200,
        &gate,
        &mut tr,
        3,
    );
    assert!(!rep_retry_blocked.trace.goal_achieved);
    assert_eq!(
        tr.calls.len(),
        1,
        "must not blindly re-dispatch after lost ack"
    );

    // Actuator jam on `fast_risky` learns penalty, replans onto `slow_safe`, and persists across restart!
    let mut coord_jam = CrossModalLoopCoordinator::new();
    tr.lose_ack = false;
    tr.calls.clear();
    let rep_ok = coord_jam.execute_cross_modal_cycle_timed(
        std::slice::from_ref(&fresh_ev),
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &policy,
        5200,
        &gate,
        &mut tr,
        3,
    );
    assert!(rep_ok.trace.goal_achieved);
    assert_eq!(tr.calls, vec!["fast_risky", "slow_safe"]);
    let saved_penalties = coord_jam.export_failure_penalties();
    assert_eq!(saved_penalties.get("fast_risky"), Some(&1));

    // Simulate restart: restored coordinator chooses `slow_safe` FIRST without repeating jam!
    let mut coord_restarted = CrossModalLoopCoordinator::new();
    coord_restarted.restore_failure_penalties(saved_penalties);
    tr.calls.clear();
    let rep_after = coord_restarted.execute_cross_modal_cycle_timed(
        std::slice::from_ref(&fresh_ev),
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "valid-tok",
        &policy,
        5200,
        &gate,
        &mut tr,
        2,
    );
    assert!(rep_after.trace.goal_achieved);
    assert_eq!(tr.calls, vec!["slow_safe"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn hand_eye_temporal_safety_clock_rollback_binding_duplicate_restart_and_estop() {
    struct ScriptedFeedbackTransport {
        calls: usize,
        override_key: Option<String>,
        lose_ack: bool,
    }
    impl CrossModalTransport for ScriptedFeedbackTransport {
        fn is_simulated(&self) -> bool {
            true
        }
        fn dispatch(&mut self, cmd: &OutputCommand) -> Result<OutputFeedback, String> {
            self.calls += 1;
            Ok(OutputFeedback {
                idempotency_key: self
                    .override_key
                    .clone()
                    .unwrap_or_else(|| cmd.idempotency_key.clone()),
                feedback_modality: ModalityKind::Sensor,
                executed: !self.lose_ack,
                error_magnitude: if self.lose_ack { 1.0 } else { 0.01 },
                achieved_facts: if self.lose_ack {
                    BTreeSet::new()
                } else {
                    BTreeSet::from(["done".into()])
                },
                lost_ack: self.lose_ack,
                detail: "scripted".into(),
            })
        }
    }

    let gate = TokenGate("tok");
    let ops = vec![StripsOperator {
        id: "act".into(),
        capability: "do".into(),
        preconditions: BTreeSet::from(["ready".into()]),
        add_effects: BTreeSet::from(["done".into()]),
        delete_effects: BTreeSet::new(),
        cost: 1,
    }];
    let goal = BTreeSet::from(["done".into()]);
    let init = BTreeSet::from(["ready".into()]);
    let fresh = |ts| SensoryInputEvent {
        event_id: "e1".into(),
        modality: ModalityKind::Vision,
        subject_id: "cup".into(),
        features: BTreeMap::from([("x".into(), 1.0)]),
        symbols: BTreeSet::from(["cup".into()]),
        confidence: 0.95,
        timestamp_ms: ts,
    };

    // 1. E-stop overrides temporal cycle before dispatch.
    let mut c_estop = CrossModalLoopCoordinator::new();
    c_estop.estop.trigger("manual_override");
    let mut tr = ScriptedFeedbackTransport {
        calls: 0,
        override_key: None,
        lose_ack: false,
    };
    let pol = TemporalAlignmentPolicy {
        now_ms: 1000,
        max_observation_age_ms: 500,
        min_confidence: 0.5,
        max_feedback_lag_ms: 500,
    };
    let rep_estop = c_estop.execute_cross_modal_cycle_timed(
        &[fresh(900)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &pol,
        1100,
        &gate,
        &mut tr,
        1,
    );
    assert!(rep_estop
        .trace
        .aborted_reason
        .as_deref()
        .unwrap_or("")
        .starts_with("emergency_stop_latched"));
    assert_eq!(tr.calls, 0);

    // 2. Timestamp u64::MAX sentinel / overflow rejected before dispatch.
    let mut c_clk = CrossModalLoopCoordinator::new();
    let max_pol = TemporalAlignmentPolicy {
        now_ms: u64::MAX,
        ..pol
    };
    let rep_ovf = c_clk.execute_cross_modal_cycle_timed(
        &[fresh(900)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &max_pol,
        u64::MAX,
        &gate,
        &mut tr,
        1,
    );
    assert_eq!(
        rep_ovf.trace.aborted_reason.as_deref(),
        Some("timestamp_overflow_or_sentinel")
    );
    assert_eq!(tr.calls, 0);

    // 3. Wrong-command feedback fails closed, marks unresolved, and does NOT learn penalty.
    tr.override_key = Some("cm:actuator:other_obj:wrong:0".into());
    let rep_mismatch = c_clk.execute_cross_modal_cycle_timed(
        &[fresh(950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &pol,
        1100,
        &gate,
        &mut tr,
        2,
    );
    assert_eq!(
        rep_mismatch.trace.aborted_reason.as_deref(),
        Some("feedback_command_id_mismatch")
    );
    assert!(c_clk.failure_penalties.is_empty());
    assert!(c_clk.unresolved_keys().contains("cm:actuator:cup:act:0"));

    // 4. Clock rollback after accepted monotonic clock (1000 -> 900) rejected before dispatch.
    let calls_before = tr.calls;
    let rollback_pol = TemporalAlignmentPolicy { now_ms: 900, ..pol };
    let rep_rb = c_clk.execute_cross_modal_cycle_timed(
        &[fresh(850)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &rollback_pol,
        950,
        &gate,
        &mut tr,
        1,
    );
    assert_eq!(
        rep_rb.trace.aborted_reason.as_deref(),
        Some("clock_rollback_detected")
    );
    assert_eq!(tr.calls, calls_before);

    // 5. Full state export/restore across restart preserves unresolved_keys and refuses retry.
    let saved_state = c_clk.export_state();
    let json = serde_json::to_string(&saved_state).expect("serialize state");
    let restored_state = serde_json::from_str(&json).expect("deserialize state");
    let mut c_restarted = CrossModalLoopCoordinator::new();
    c_restarted.restore_state(restored_state);
    tr.override_key = None;
    let rep_blocked = c_restarted.execute_cross_modal_cycle_timed(
        &[fresh(1000)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &TemporalAlignmentPolicy {
            now_ms: 1200,
            ..pol
        },
        1250,
        &gate,
        &mut tr,
        2,
    );
    assert_eq!(
        rep_blocked.trace.aborted_reason.as_deref(),
        Some("unresolved_command_pending_reconciliation")
    );
    assert_eq!(tr.calls, calls_before);

    // Explicit reconciliation with confirmed_failure=true increments penalty cleanly.
    assert!(c_restarted.reconcile_unresolved_key("cm:actuator:cup:act:0", true));
    assert_eq!(c_restarted.failure_penalties.get("act"), Some(&1));

    // 6. Duplicate feedback rejected without double-applying effects or penalties.
    let mut c_dup = CrossModalLoopCoordinator::new();
    let mut tr_dup = ScriptedFeedbackTransport {
        calls: 0,
        override_key: None,
        lose_ack: false,
    };
    let rep_first = c_dup.execute_cross_modal_cycle_timed(
        &[fresh(950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &pol,
        1100,
        &gate,
        &mut tr_dup,
        1,
    );
    assert!(rep_first.trace.goal_achieved);
    // Simulate a fresh coordinator whose seen_feedback_keys already contains this command's feedback key.
    let mut dup_state = c_dup.export_state();
    dup_state.executed_keys.clear();
    let mut c_dup2 = CrossModalLoopCoordinator::new();
    c_dup2.restore_state(dup_state);
    let rep_dup = c_dup2.execute_cross_modal_cycle_timed(
        &[fresh(1000)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &TemporalAlignmentPolicy {
            now_ms: 1200,
            ..pol
        },
        1250,
        &gate,
        &mut tr_dup,
        1,
    );
    assert_eq!(
        rep_dup.trace.aborted_reason.as_deref(),
        Some("duplicate_feedback_rejected")
    );
    assert!(c_dup2.failure_penalties.is_empty());

    // 7. Lost acknowledgement preserves unresolved_keys across restart without penalizing uncertain outcome.
    let mut c_lost = CrossModalLoopCoordinator::new();
    let mut tr_lost = ScriptedFeedbackTransport {
        calls: 0,
        override_key: None,
        lose_ack: true,
    };
    let rep_lost = c_lost.execute_cross_modal_cycle_timed(
        &[fresh(950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &pol,
        1100,
        &gate,
        &mut tr_lost,
        2,
    );
    assert_eq!(
        rep_lost.trace.aborted_reason.as_deref(),
        Some("lost_ack_pending_reconciliation")
    );
    assert!(c_lost.failure_penalties.is_empty());
    let mut c_lost_restarted = CrossModalLoopCoordinator::new();
    c_lost_restarted.restore_state(c_lost.export_state());
    assert!(c_lost_restarted
        .unresolved_keys()
        .contains("cm:actuator:cup:act:0"));
}

#[test]
fn snn_reflex_neuromodulator_and_stn_wired_into_integrated_and_hand_eye() {
    use hbllm_hcir_cognition::{
        CrossModalAuthorizationGate, CrossModalLoopCoordinator, CrossModalTransport,
        IntegratedError, IntegratedRequest, IntegratedRuntime, ModalityKind, OutputCommand,
        OutputFeedback, SensoryInputEvent, StripsOperator, TemporalAlignmentPolicy,
        TemporalConstraintSpec, TrustedVerificationEnv,
    };
    use hbllm_hcir_kernel::{Host, WorkspaceRuntime};
    use std::collections::{BTreeMap, BTreeSet};

    // ── 1. IntegratedRuntime: SNN k-WTA top-k + STN feasible/infeasible ─────
    let dir = std::env::temp_dir().join(format!(
        "hbllm_snn_stn_wire_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("ws.snap");
    let host = Host::new();
    host.set_access("t1", "w1", "op", true).unwrap();
    let (mut ws_rt, _) =
        WorkspaceRuntime::open_or_attach(host, "t1", "w1", "op", &snap, vec![], &BTreeSet::new())
            .unwrap();
    let env = TrustedVerificationEnv::default();
    let rt = IntegratedRuntime::new();

    let mut req_ok = IntegratedRequest {
        idempotency_key: "snn-stn-ok-1".into(),
        text_query: "schedule pick and place".into(),
        snn_stimulus: vec![0.1, 2.4, 1.8, 0.2],
        temporal_constraints: vec![
            TemporalConstraintSpec {
                src: "__origin__".into(),
                dst: "perceive".into(),
                min_lag: 0.0,
                max_lag: 10.0,
            },
            TemporalConstraintSpec {
                src: "perceive".into(),
                dst: "grasp".into(),
                min_lag: 5.0,
                max_lag: 20.0,
            },
        ],
        ..IntegratedRequest::default()
    };
    let rec = rt
        .execute_durable_turn_with_env(
            &mut ws_rt,
            &req_ok,
            &BTreeSet::new(),
            &env,
            None,
            None,
            None,
        )
        .expect("feasible STN + SNN turn must succeed");
    assert_eq!(rec.snn_spike_count, Some(2));
    let topk = rec.snn_topk_indices.as_ref().expect("k-WTA topk present");
    assert!(!topk.is_empty());
    let win = rec.stn_windows.as_ref().expect("STN windows present");
    assert!(win.contains_key("perceive") && win.contains_key("grasp"));
    assert_eq!(win["grasp"], (5.0, 30.0));

    // Changing temporal deadline changes context_digest (no stale replay).
    let d1 = req_ok.context_digest(&BTreeSet::new()).unwrap();
    req_ok.temporal_constraints[1].max_lag = 15.0;
    let d2 = req_ok.context_digest(&BTreeSet::new()).unwrap();
    assert_ne!(d1, d2);

    // Negative cycle (infeasible STN) fails closed BEFORE committing state.
    let rev_before = ws_rt.tx_revision().unwrap();
    let req_bad = IntegratedRequest {
        idempotency_key: "snn-stn-bad-1".into(),
        text_query: "impossible schedule".into(),
        temporal_constraints: vec![
            TemporalConstraintSpec {
                src: "a".into(),
                dst: "b".into(),
                min_lag: 10.0,
                max_lag: 20.0,
            },
            TemporalConstraintSpec {
                src: "b".into(),
                dst: "a".into(),
                min_lag: 10.0,
                max_lag: 20.0,
            },
        ],
        ..IntegratedRequest::default()
    };
    let err = rt
        .execute_durable_turn_with_env(
            &mut ws_rt,
            &req_bad,
            &BTreeSet::new(),
            &env,
            None,
            None,
            None,
        )
        .unwrap_err();
    assert!(matches!(err, IntegratedError::TemporalInfeasible(_)));
    assert_eq!(ws_rt.tx_revision().unwrap(), rev_before);

    // ── 2. CrossModalLoopCoordinator: STN windows + SNN reflex veto & habit ──
    struct AllowAll;
    impl CrossModalAuthorizationGate for AllowAll {
        fn authorize(&self, _cmd: &OutputCommand) -> Result<(), String> {
            Ok(())
        }
    }
    struct OutcomeTransport {
        fail_fast: bool,
        lose_ack: bool,
    }
    impl CrossModalTransport for OutcomeTransport {
        fn dispatch(&mut self, cmd: &OutputCommand) -> Result<OutputFeedback, String> {
            if self.lose_ack {
                return Ok(OutputFeedback {
                    idempotency_key: cmd.idempotency_key.clone(),
                    feedback_modality: ModalityKind::Sensor,
                    executed: false,
                    error_magnitude: 0.0,
                    achieved_facts: BTreeSet::new(),
                    detail: "lost ack".into(),
                    lost_ack: true,
                });
            }
            let ok = !(cmd.action == "fast_risky" && self.fail_fast);
            Ok(OutputFeedback {
                idempotency_key: cmd.idempotency_key.clone(),
                feedback_modality: ModalityKind::Sensor,
                executed: ok,
                error_magnitude: if ok { 0.01 } else { 0.9 },
                achieved_facts: if ok {
                    BTreeSet::from(["reached".into()])
                } else {
                    BTreeSet::new()
                },
                detail: if ok { "ok".into() } else { "jam".into() },
                lost_ack: false,
            })
        }
        fn is_simulated(&self) -> bool {
            true
        }
    }
    let obs = |ts: u64| SensoryInputEvent {
        event_id: format!("ev-{ts}"),
        modality: ModalityKind::Vision,
        subject_id: "cup".into(),
        confidence: 0.95,
        timestamp_ms: ts,
        features: BTreeMap::from([("x".into(), 0.1), ("y".into(), 0.2), ("z".into(), 0.3)]),
        symbols: BTreeSet::new(),
    };
    let ops = vec![
        StripsOperator {
            id: "fast_risky".into(),
            capability: "actuator.move".into(),
            preconditions: BTreeSet::new(),
            add_effects: BTreeSet::from(["reached".into()]),
            delete_effects: BTreeSet::new(),
            cost: 1,
        },
        StripsOperator {
            id: "slow_safe".into(),
            capability: "actuator.move".into(),
            preconditions: BTreeSet::new(),
            add_effects: BTreeSet::from(["reached".into()]),
            delete_effects: BTreeSet::new(),
            cost: 2,
        },
    ];
    let goal = BTreeSet::from(["reached".into()]);
    let init = BTreeSet::new();
    let gate = AllowAll;

    // 2a. Lost ack must NOT poison neuromodulator or trigger reflex veto.
    let mut coord_lost = CrossModalLoopCoordinator::new();
    let init_da = coord_lost.neuromodulator.state.dopamine;
    let rep_lost = coord_lost.execute_cross_modal_cycle_timed(
        &[obs(950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &TemporalAlignmentPolicy {
            now_ms: 1000,
            max_observation_age_ms: 200,
            min_confidence: 0.5,
            max_feedback_lag_ms: 300,
        },
        1100,
        &gate,
        &mut OutcomeTransport {
            fail_fast: false,
            lose_ack: true,
        },
        1,
    );
    assert_eq!(
        rep_lost.trace.aborted_reason.as_deref(),
        Some("lost_ack_pending_reconciliation")
    );
    assert!(rep_lost.stn_windows.as_ref().unwrap().contains_key("obs:0"));
    assert_eq!(coord_lost.neuromodulator.state.dopamine, init_da);
    assert!(rep_lost.trace.reflex_vetoed_actions.is_empty());

    // 2b. Confirmed failure updates neuromodulator + triggers SNN No-Go veto on next replan & cycle.
    let mut coord = CrossModalLoopCoordinator::new();
    let da_before = coord.neuromodulator.state.dopamine;
    let mut tr = OutcomeTransport {
        fail_fast: true,
        lose_ack: false,
    };
    let rep_fail = coord.execute_cross_modal_cycle_timed(
        &[obs(950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &TemporalAlignmentPolicy {
            now_ms: 1000,
            max_observation_age_ms: 200,
            min_confidence: 0.5,
            max_feedback_lag_ms: 300,
        },
        1100,
        &gate,
        &mut tr,
        2,
    );
    assert!(rep_fail.trace.goal_achieved);
    assert_eq!(
        rep_fail.trace.reflex_vetoed_actions,
        vec!["fast_risky".to_string()]
    );
    assert_eq!(
        rep_fail.trace.executed_commands,
        vec!["fast_risky", "slow_safe"]
    );
    assert!(coord.neuromodulator.state.dopamine < da_before);
    let win_cm = rep_fail
        .stn_windows
        .as_ref()
        .expect("STN windows on hand_eye");
    assert_eq!(win_cm["dispatch"], (0.0, 0.0));
    assert_eq!(win_cm["feedback"], (100.0, 100.0));
    assert_eq!(win_cm["obs:0"], (-50.0, -50.0));

    // 2c. Second cycle immediately vetoes fast_risky and succeeds via slow_safe;
    // after 2 verified successes, third cycle emits go_habit = Some("slow_safe").
    let mut coord2 = CrossModalLoopCoordinator::new();
    coord2.reflex_arc = coord.reflex_arc.clone();
    let rep_v1 = coord2.execute_cross_modal_cycle_timed(
        &[obs(1950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &TemporalAlignmentPolicy {
            now_ms: 2000,
            max_observation_age_ms: 200,
            min_confidence: 0.5,
            max_feedback_lag_ms: 300,
        },
        2100,
        &gate,
        &mut tr,
        1,
    );
    assert!(rep_v1.trace.goal_achieved);
    assert_eq!(rep_v1.trace.executed_commands, vec!["slow_safe"]);
    assert_eq!(
        rep_v1.trace.reflex_vetoed_actions,
        vec!["fast_risky".to_string()]
    );
    let mut coord3 = CrossModalLoopCoordinator::new();
    coord3.reflex_arc = coord2.reflex_arc.clone();
    let rep_habit = coord3.execute_cross_modal_cycle_timed(
        &[obs(2950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &TemporalAlignmentPolicy {
            now_ms: 3000,
            max_observation_age_ms: 200,
            min_confidence: 0.5,
            max_feedback_lag_ms: 300,
        },
        3100,
        &gate,
        &mut tr,
        1,
    );
    assert!(rep_habit.trace.goal_achieved);
    assert_eq!(
        rep_habit.trace.reflex_habit_action.as_deref(),
        Some("slow_safe")
    );

    // 2d. Verify full SNN state persistence (reflex_arc + neuromodulator + STDP ReasoningNetwork)
    // across JSON export/restore on a fresh coordinator, and verify lost_ack never triggers STDP.
    assert!(rep_lost.trace.reasoning_confidence.is_some());
    assert_eq!(rep_lost.trace.reasoning_stdp_updates, Some(0));
    assert!(
        rep_fail.trace.reasoning_stdp_updates.unwrap_or(0) > 0,
        "verified feedback must trigger STDP weight updates"
    );
    let saved_full = coord.export_state();
    assert!(saved_full.reflex_snapshot.is_some());
    assert!(saved_full.neuromodulator_snapshot.is_some());
    assert!(saved_full.reasoning_snapshot.is_some());
    let full_json = serde_json::to_string(&saved_full).expect("serialize full SNN state");
    let restored_full: hbllm_hcir_cognition::CrossModalCoordinatorState =
        serde_json::from_str(&full_json).expect("deserialize full SNN state");
    let mut coord_restored = CrossModalLoopCoordinator::new();
    coord_restored.restore_state(restored_full);
    assert_eq!(
        coord_restored.neuromodulator.state.dopamine,
        coord.neuromodulator.state.dopamine
    );
    assert_eq!(
        coord_restored.reasoning_net.export_weights(),
        coord.reasoning_net.export_weights()
    );
    let rep_after_restore = coord_restored.execute_cross_modal_cycle_timed(
        &[obs(3950)],
        ModalityKind::Actuator,
        &goal,
        &ops,
        &init,
        "cup",
        &BTreeMap::new(),
        0.05,
        "tok",
        &TemporalAlignmentPolicy {
            now_ms: 4000,
            max_observation_age_ms: 200,
            min_confidence: 0.5,
            max_feedback_lag_ms: 300,
        },
        4100,
        &gate,
        &mut tr,
        1,
    );
    assert!(rep_after_restore.trace.goal_achieved);
    assert_eq!(
        rep_after_restore.trace.reflex_vetoed_actions,
        vec!["fast_risky".to_string()],
        "restored SpikingReflexArc must still veto fast_risky after restart"
    );
    assert_eq!(rep_after_restore.trace.executed_commands, vec!["slow_safe"]);

    let _ = std::fs::remove_dir_all(&dir);
}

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

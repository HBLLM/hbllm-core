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
    expand_tokens_with_profile_synonyms, CognitiveCycleContract, CrossModalAuthorizationGate,
    CrossModalLoopCoordinator, CrossModalTransport, IntegratedRequest, IntegratedRuntime,
    ModalityKind, OutputCommand, OutputFeedback, SensoryInputEvent, StripsOperator,
    TrustedVerificationEnv,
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

//! Explicit 9-step hand-eye perception-action-feedback loop verification (`SIMULATED_TRANSPORT_HARDWARE_BLOCKED`).

use std::collections::BTreeSet;

use hbllm_hcir_cognition::{
    ActionAuthorizationGate, HandEyeCommand, HandEyeCoordinator, HandEyeFeedback, HandEyeTransport,
    StripsOperator, WorkspaceObservation,
};

struct TestAuthGate {
    required_token: &'static str,
}

impl ActionAuthorizationGate for TestAuthGate {
    fn authorize(&self, cmd: &HandEyeCommand) -> Result<(), String> {
        if cmd.authorization_token == self.required_token {
            Ok(())
        } else {
            Err("invalid_or_missing_authorization".into())
        }
    }
}

struct MockArmTransport {
    fail_action_once: Option<&'static str>,
    simulate_lost_ack: bool,
    calls: Vec<String>,
    failed_once: bool,
}

impl HandEyeTransport for MockArmTransport {
    fn is_simulated(&self) -> bool {
        true
    }

    fn dispatch(&mut self, cmd: &HandEyeCommand) -> Result<HandEyeFeedback, String> {
        self.calls.push(cmd.idempotency_key.clone());
        if self.simulate_lost_ack {
            return Ok(HandEyeFeedback {
                idempotency_key: cmd.idempotency_key.clone(),
                executed: true,
                position_error: 0.0,
                achieved_facts: BTreeSet::new(),
                lost_ack: true,
                detail: "simulated_timeout_after_dispatch".into(),
            });
        }
        if self.fail_action_once == Some(cmd.action.as_str()) && !self.failed_once {
            self.failed_once = true;
            return Ok(HandEyeFeedback {
                idempotency_key: cmd.idempotency_key.clone(),
                executed: false,
                position_error: 0.42,
                achieved_facts: BTreeSet::new(),
                lost_ack: false,
                detail: "slip_detected".into(),
            });
        }
        let achieved = match cmd.action.as_str() {
            "grasp_primary" | "grasp_fallback" => BTreeSet::from(["holding_cup".to_string()]),
            "place_on_tray" => BTreeSet::from(["cup_on_tray".to_string()]),
            _ => BTreeSet::new(),
        };
        Ok(HandEyeFeedback {
            idempotency_key: cmd.idempotency_key.clone(),
            executed: true,
            position_error: 0.01,
            achieved_facts: achieved,
            lost_ack: false,
            detail: "ok".into(),
        })
    }
}

fn ops() -> Vec<StripsOperator> {
    vec![
        StripsOperator {
            id: "grasp_primary".into(),
            capability: "motor.grasp".into(),
            preconditions: BTreeSet::from(["visible_cup".into()]),
            add_effects: BTreeSet::from(["holding_cup".into()]),
            delete_effects: BTreeSet::new(),
            cost: 1,
        },
        StripsOperator {
            id: "grasp_fallback".into(),
            capability: "motor.grasp".into(),
            preconditions: BTreeSet::from(["visible_cup".into()]),
            add_effects: BTreeSet::from(["holding_cup".into()]),
            delete_effects: BTreeSet::new(),
            cost: 3,
        },
        StripsOperator {
            id: "place_on_tray".into(),
            capability: "motor.place".into(),
            preconditions: BTreeSet::from(["holding_cup".into()]),
            add_effects: BTreeSet::from(["cup_on_tray".into()]),
            delete_effects: BTreeSet::from(["holding_cup".into()]),
            cost: 1,
        },
    ]
}

fn obs() -> Vec<WorkspaceObservation> {
    vec![
        WorkspaceObservation {
            obs_id: "o1".into(),
            object_id: "cup".into(),
            position: [0.1, 0.2, 0.15],
            confidence: 0.96,
            timestamp_ms: 100,
        },
        WorkspaceObservation {
            obs_id: "o2".into(),
            object_id: "tray".into(),
            position: [0.4, 0.2, 0.02],
            confidence: 0.99,
            timestamp_ms: 101,
        },
    ]
}

#[test]
fn hand_eye_loop_localizes_learns_from_failure_replans_and_gates_safety() {
    let gate = TestAuthGate {
        required_token: "auth:valid",
    };
    let goal = BTreeSet::from(["cup_on_tray".to_string()]);
    let init = BTreeSet::from(["visible_cup".to_string()]);

    // 1. Primary grasp slips -> learns penalty -> replans with grasp_fallback -> achieves goal!
    let mut coord = HandEyeCoordinator::new();
    let mut arm = MockArmTransport {
        fail_action_once: Some("grasp_primary"),
        simulate_lost_ack: false,
        calls: Vec::new(),
        failed_once: false,
    };
    let trace = coord.execute_cycle(
        &obs(),
        &goal,
        &ops(),
        &init,
        "cup",
        [0.4, 0.2, 0.08],
        "auth:valid",
        &gate,
        &mut arm,
        3,
    );
    assert_eq!(
        trace.validation_level,
        "SIMULATED_TRANSPORT_HARDWARE_BLOCKED"
    );
    assert!(trace.goal_achieved, "trace={trace:?}");
    assert_eq!(trace.corrective_replan_count, 1);
    assert_eq!(
        trace.learned_failure_penalties.get("grasp_primary"),
        Some(&1)
    );
    assert!(trace
        .spatial_relations
        .iter()
        .any(|r| r.subject == "cup" && r.predicate == "above" && r.object == "tray"));
    assert!(trace
        .spatial_relations
        .iter()
        .any(|r| r.subject == "cup" && r.predicate == "left_of" && r.object == "tray"));
    assert_eq!(
        trace.executed_commands,
        vec!["grasp_primary", "grasp_fallback", "place_on_tray"]
    );

    // 2. Unauthorized motor command is strictly rejected before dispatch.
    let mut unauth_coord = HandEyeCoordinator::new();
    let mut unauth_arm = MockArmTransport {
        fail_action_once: None,
        simulate_lost_ack: false,
        calls: Vec::new(),
        failed_once: false,
    };
    let bad = unauth_coord.execute_cycle(
        &obs(),
        &goal,
        &ops(),
        &init,
        "cup",
        [0.4, 0.2, 0.08],
        "auth:bad",
        &gate,
        &mut unauth_arm,
        2,
    );
    assert!(!bad.goal_achieved);
    assert!(bad
        .aborted_reason
        .unwrap()
        .starts_with("authorization_denied"));
    assert!(unauth_arm.calls.is_empty());

    // 3. Emergency stop halts immediately with zero motor commands.
    let mut estop_coord = HandEyeCoordinator::new();
    estop_coord.estop.trigger("operator_button");
    let mut estop_arm = MockArmTransport {
        fail_action_once: None,
        simulate_lost_ack: false,
        calls: Vec::new(),
        failed_once: false,
    };
    let halted = estop_coord.execute_cycle(
        &obs(),
        &goal,
        &ops(),
        &init,
        "cup",
        [0.4, 0.2, 0.08],
        "auth:valid",
        &gate,
        &mut estop_arm,
        2,
    );
    assert!(!halted.goal_achieved);
    assert!(halted
        .aborted_reason
        .unwrap()
        .starts_with("emergency_stop_latched"));
    assert!(estop_arm.calls.is_empty());

    // 4. Lost acknowledgement fails closed without blindly resending.
    let mut la_coord = HandEyeCoordinator::new();
    let mut la_arm = MockArmTransport {
        fail_action_once: None,
        simulate_lost_ack: true,
        calls: Vec::new(),
        failed_once: false,
    };
    let la = la_coord.execute_cycle(
        &obs(),
        &goal,
        &ops(),
        &init,
        "cup",
        [0.4, 0.2, 0.08],
        "auth:valid",
        &gate,
        &mut la_arm,
        2,
    );
    assert!(!la.goal_achieved);
    assert_eq!(
        la.aborted_reason.as_deref(),
        Some("lost_ack_pending_reconciliation")
    );
    assert_eq!(la_arm.calls.len(), 1);
}

#[test]
fn universal_cross_modal_closed_loop_applies_across_every_io_pair() {
    use hbllm_hcir_cognition::{
        CrossModalAuthorizationGate, CrossModalLoopCoordinator, CrossModalTransport, ModalityKind,
        OutputCommand, OutputFeedback, SensoryInputEvent,
    };
    use std::collections::BTreeMap;

    struct AllowAll;
    impl CrossModalAuthorizationGate for AllowAll {
        fn authorize(&self, cmd: &OutputCommand) -> Result<(), String> {
            if cmd.authorization_token == "ok" {
                Ok(())
            } else {
                Err("denied".into())
            }
        }
    }
    struct PairMock {
        fb_mod: ModalityKind,
        fail_first_action: &'static str,
        achieve_fact: &'static str,
        failed: bool,
    }
    impl CrossModalTransport for PairMock {
        fn is_simulated(&self) -> bool {
            true
        }
        fn dispatch(&mut self, cmd: &OutputCommand) -> Result<OutputFeedback, String> {
            if cmd.action == self.fail_first_action && !self.failed {
                self.failed = true;
                return Ok(OutputFeedback {
                    idempotency_key: cmd.idempotency_key.clone(),
                    feedback_modality: self.fb_mod,
                    executed: false,
                    error_magnitude: 0.6,
                    achieved_facts: BTreeSet::new(),
                    lost_ack: false,
                    detail: "mismatch_detected".into(),
                });
            }
            Ok(OutputFeedback {
                idempotency_key: cmd.idempotency_key.clone(),
                feedback_modality: self.fb_mod,
                executed: true,
                error_magnitude: 0.01,
                achieved_facts: BTreeSet::from([self.achieve_fact.to_string()]),
                lost_ack: false,
                detail: "verified".into(),
            })
        }
    }

    let cases = [
        // (input_modality, output_modality, feedback_modality, subject)
        (
            ModalityKind::Text,
            ModalityKind::Text,
            ModalityKind::Text,
            "reply_draft",
        ),
        (
            ModalityKind::Audio,
            ModalityKind::Audio,
            ModalityKind::Audio,
            "tts_prompt",
        ),
        (
            ModalityKind::Sensor,
            ModalityKind::Actuator,
            ModalityKind::Sensor,
            "valve_temp",
        ),
        (
            ModalityKind::Video,
            ModalityKind::Text,
            ModalityKind::Text,
            "motion_alert",
        ),
        (
            ModalityKind::Vision,
            ModalityKind::Audio,
            ModalityKind::Audio,
            "hazard_notice",
        ),
        (
            ModalityKind::Text,
            ModalityKind::Actuator,
            ModalityKind::Vision,
            "table_lamp",
        ),
    ];
    for (in_mod, out_mod, fb_mod, subj) in cases {
        let mut coord = CrossModalLoopCoordinator::new();
        let mut tr = PairMock {
            fb_mod,
            fail_first_action: "emit_fast",
            achieve_fact: "goal_done",
            failed: false,
        };
        let inputs = vec![SensoryInputEvent {
            event_id: format!("ev_{}", in_mod.as_str()),
            modality: in_mod,
            subject_id: subj.into(),
            features: BTreeMap::from([("salience".into(), 0.9)]),
            symbols: BTreeSet::from(["active".into()]),
            confidence: 0.92,
            timestamp_ms: 100,
        }];
        let ops = vec![
            StripsOperator {
                id: "emit_fast".into(),
                capability: "out.emit".into(),
                preconditions: BTreeSet::from(["ready".into()]),
                add_effects: BTreeSet::from(["goal_done".into()]),
                delete_effects: BTreeSet::new(),
                cost: 1,
            },
            StripsOperator {
                id: "emit_verified".into(),
                capability: "out.emit".into(),
                preconditions: BTreeSet::from(["ready".into()]),
                add_effects: BTreeSet::from(["goal_done".into()]),
                delete_effects: BTreeSet::new(),
                cost: 3,
            },
        ];
        let trace = coord.execute_cross_modal_cycle(
            &inputs,
            out_mod,
            &BTreeSet::from(["goal_done".into()]),
            &ops,
            &BTreeSet::from(["ready".into()]),
            subj,
            &BTreeMap::new(),
            0.05,
            "ok",
            &AllowAll,
            &mut tr,
            2,
        );
        assert!(
            trace.goal_achieved,
            "failed for {in_mod:?}->{out_mod:?}/{fb_mod:?}: {trace:?}"
        );
        assert_eq!(trace.output_modality, out_mod);
        assert_eq!(trace.feedback_modalities, vec![fb_mod]);
        assert_eq!(trace.corrective_replan_count, 1);
        assert_eq!(trace.learned_failure_penalties.get("emit_fast"), Some(&1));
        assert_eq!(trace.executed_commands, vec!["emit_fast", "emit_verified"]);
    }
}

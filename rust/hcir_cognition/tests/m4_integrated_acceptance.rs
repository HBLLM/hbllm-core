//! M4/R3 acceptance tests (including Session 27 `R27-14` & `R27-15`).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::{
    apply_hedge, fuzzy_and, fuzzy_or, induce_repeated_skills, validate_and_order_plan, Hedge,
    IntegratedError, IntegratedRequest, IntegratedRuntime, PlanError, PlanStep, TNorm,
};
use hbllm_hcir_kernel::Host;
use hbllm_hcir_vm::{ActionStatus, MemoryUpdate, SensorObservation, TurnError};

#[test]
fn fuzzy_alus_reject_nonfinite_and_preserve_bounds() {
    assert!(fuzzy_and(f64::NAN, 0.5, TNorm::Product).is_err());
    assert!(fuzzy_or(f64::INFINITY, 0.2, TNorm::Godel).is_err());
    assert!((fuzzy_and(0.5, 0.4, TNorm::Product).unwrap() - 0.2).abs() < 1e-12);
    assert!((fuzzy_and(0.7, 0.6, TNorm::Lukasiewicz).unwrap() - 0.3).abs() < 1e-12);
    assert!((apply_hedge(0.5, Hedge::Very).unwrap() - 0.25).abs() < 1e-12);
}

#[test]
fn dag_planner_orders_deterministically_and_rejects_cycles_budget_and_preconditions() {
    let steps = vec![
        PlanStep {
            id: "act".to_string(),
            capability: "motor.press".to_string(),
            depends_on: vec!["sense".to_string(), "plan".to_string()],
            preconditions: vec!["power_on".to_string()],
            cost: 5,
        },
        PlanStep {
            id: "sense".to_string(),
            capability: "sensor.read".to_string(),
            depends_on: vec![],
            preconditions: vec![],
            cost: 2,
        },
        PlanStep {
            id: "plan".to_string(),
            capability: "planner.check".to_string(),
            depends_on: vec!["sense".to_string()],
            preconditions: vec![],
            cost: 3,
        },
    ];
    let mut facts = BTreeSet::new();
    facts.insert("power_on".to_string());
    let (order, cost) = validate_and_order_plan(&steps, &facts, 20).unwrap();
    assert_eq!(order, vec!["sense", "plan", "act"]);
    assert_eq!(cost, 10);
    assert_eq!(
        validate_and_order_plan(&steps, &BTreeSet::new(), 20).unwrap_err(),
        PlanError::UnmetPrecondition {
            step: "act".to_string(),
            precondition: "power_on".to_string(),
        }
    );
    assert_eq!(
        validate_and_order_plan(&steps, &facts, 9).unwrap_err(),
        PlanError::BudgetExceeded {
            total: 10,
            limit: 9
        }
    );
    let cycle = vec![
        PlanStep {
            id: "a".to_string(),
            capability: "x".to_string(),
            depends_on: vec!["b".to_string()],
            preconditions: vec![],
            cost: 1,
        },
        PlanStep {
            id: "b".to_string(),
            capability: "y".to_string(),
            depends_on: vec!["a".to_string()],
            preconditions: vec![],
            cost: 1,
        },
    ];
    assert_eq!(
        validate_and_order_plan(&cycle, &BTreeSet::new(), 10).unwrap_err(),
        PlanError::CycleDetected
    );
}

#[test]
fn r27_15_invalid_induced_skill_rejected_and_candidates_not_auto_activated() {
    let mk_valid = |id: &str| InstructionStream {
        id: id.to_string(),
        author: "ep".to_string(),
        description: "".to_string(),
        instructions: vec![
            Instruction {
                id: "1".to_string(),
                opcode: Opcode::Query,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".to_string(),
                opcode: Opcode::Assert,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let mk_invalid = |id: &str| InstructionStream {
        id: id.to_string(),
        author: "bad".to_string(),
        description: "".to_string(),
        instructions: vec![
            Instruction {
                id: "1".to_string(),
                opcode: Opcode::Execute,
                params: BTreeMap::new(), // invalid: missing capability!
                label: None,
                cost_estimate: 1,
            },
            Instruction {
                id: "2".to_string(),
                opcode: Opcode::Assert,
                params: BTreeMap::new(),
                label: None,
                cost_estimate: 1,
            },
        ],
    };
    let induced = induce_repeated_skills(
        &[
            mk_valid("t1"),
            mk_valid("t2"),
            mk_invalid("b1"),
            mk_invalid("b2"),
        ],
        2,
        2,
    );
    assert_eq!(induced.len(), 1);
    assert_eq!(induced[0].support_count, 2);
    assert_eq!(induced[0].source_trace_ids, vec!["t1", "t2"]);
    assert!(induced[0].verified);
    assert!(!induced[0].auto_activated);
    assert_eq!(
        induced[0].stream.instructions.last().unwrap().opcode,
        Opcode::Return
    );
}

#[test]
fn r27_14_integrated_request_identity_mismatch_and_multimodal_turn() {
    let host = Host::new();
    host.set_access("t1", "w1", "alice", true).unwrap();
    let ws = host.open("t1", "w1", "alice").unwrap();
    let rt = IntegratedRuntime::new();

    let req = IntegratedRequest {
        idempotency_key: "m4-turn-1".to_string(),
        text_query: "கதவை திறக்கவும்".to_string(),
        language_tag: None,
        sensor: Some(SensorObservation {
            sensor_id: "imu1".to_string(),
            value: 9.81,
            unit: "m/s^2".to_string(),
        }),
        memory_update: Some(MemoryUpdate {
            node_id: "door:ta".to_string(),
            label: "open_intent".to_string(),
        }),
        requested_actuator: Some("door.unlock".to_string()),
        snn_stimulus: vec![0.4, 1.5, 2.0, 0.2],
        fuzzy_grades: Some((0.8, 0.5)),
        tnorm: TNorm::Product,
        hedge: Hedge::Very,
        plan_steps: vec![PlanStep {
            id: "check".to_string(),
            capability: "sensor.read".to_string(),
            depends_on: vec![],
            preconditions: vec!["calibrated".to_string()],
            cost: 2,
        }],
        plan_budget_limit: 10,
        policy_version: "p1".to_string(),
        knowledge_version: "k1".to_string(),
        ..IntegratedRequest::default()
    };
    let mut facts = BTreeSet::new();
    facts.insert("calibrated".to_string());
    let receipt = rt.execute_turn(&host, &ws, &req, &facts, None).unwrap();
    assert_eq!(receipt.turn.meaning.language_tag, "ta");
    assert_eq!(receipt.snn_spike_count, Some(2));
    assert!((receipt.fuzzy_combined_grade.unwrap() - 0.16).abs() < 1e-12);
    assert_eq!(receipt.plan_order, vec!["check"]);
    assert_eq!(receipt.turn.action_status, ActionStatus::Denied);

    // R28-17: Replay returns identical IntegratedReceipt digest without recomputing!
    let replay = rt.execute_turn(&host, &ws, &req, &facts, None).unwrap();
    assert!(replay.turn.replayed);
    assert_eq!(replay.integrated_digest, receipt.integrated_digest);

    // Same key with DIFFERENT SNN stimulus MUST fail with IdempotencyPayloadMismatch!
    let mut changed = req.clone();
    changed.snn_stimulus = vec![0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        rt.execute_turn(&host, &ws, &changed, &facts, None)
            .unwrap_err(),
        IntegratedError::Turn(TurnError::IdempotencyPayloadMismatch)
    );

    // Same key with DIFFERENT knowledge_version MUST fail with IdempotencyPayloadMismatch!
    let mut changed_kv = req.clone();
    changed_kv.knowledge_version = "k2".to_string();
    assert_eq!(
        rt.execute_turn(&host, &ws, &changed_kv, &facts, None)
            .unwrap_err(),
        IntegratedError::Turn(TurnError::IdempotencyPayloadMismatch)
    );

    // Same key with DIFFERENT policy_version MUST fail with IdempotencyPayloadMismatch!
    let mut changed_pol = req.clone();
    changed_pol.policy_version = "p2".to_string();
    assert_eq!(
        rt.execute_turn(&host, &ws, &changed_pol, &facts, None)
            .unwrap_err(),
        IntegratedError::Turn(TurnError::IdempotencyPayloadMismatch)
    );

    // R29-06: Durable replay skips cognitive evaluation completely (observer count == 0 on replay)!
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = std::env::temp_dir().join(format!("hbllm_m4_r29_06_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snap = dir.join("m4.snap");
    let h_dur = Host::new();
    h_dur.set_access("t1", "w1", "alice", true).unwrap();
    let (mut wr, _) = hbllm_hcir_kernel::WorkspaceRuntime::open_or_init(
        h_dur.clone(),
        "t1",
        "w1",
        "alice",
        &snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    let eval_count = AtomicUsize::new(0);
    let obs = || {
        eval_count.fetch_add(1, Ordering::SeqCst);
    };
    let r_first = rt
        .execute_durable_turn_with_observer(&mut wr, &req, &facts, None, None, Some(&obs))
        .unwrap();
    assert!(!r_first.turn.replayed);
    assert_eq!(eval_count.load(Ordering::SeqCst), 1);

    // Restart with an evaluator hook that panics if invoked!
    let h_re = Host::new();
    h_re.set_access("t1", "w1", "alice", true).unwrap();
    let (mut wr_re, _) = hbllm_hcir_kernel::WorkspaceRuntime::open_or_init(
        h_re,
        "t1",
        "w1",
        "alice",
        &snap,
        vec![],
        &BTreeSet::new(),
    )
    .unwrap();
    let panic_obs = || panic!("cognitive evaluation MUST NOT rerun on durable replay!");
    let r_rep = rt
        .execute_durable_turn_with_observer(&mut wr_re, &req, &facts, None, None, Some(&panic_obs))
        .unwrap();
    assert!(r_rep.turn.replayed);
    assert_eq!(r_rep.integrated_digest, r_first.integrated_digest);
    let _ = std::fs::remove_dir_all(&dir);
}

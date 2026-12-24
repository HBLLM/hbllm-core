//! M4/R3 acceptance tests: fuzzy orthogonality, DAG planner, bottom-up skill induction,
//! and end-to-end multimodal integrated turn linking SNN + language + planning + kernel.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::{
    apply_hedge, fuzzy_and, fuzzy_or, induce_repeated_skills, validate_and_order_plan, Hedge,
    IntegratedRequest, IntegratedRuntime, PlanError, PlanStep, TNorm,
};
use hbllm_hcir_kernel::Host;
use hbllm_hcir_vm::{ActionStatus, MemoryUpdate, SensorObservation};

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
fn bottom_up_skill_induction_emits_executable_bytecode_streams() {
    let mk = |id: &str| InstructionStream {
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
    let induced = induce_repeated_skills(&[mk("t1"), mk("t2")], 2, 2);
    assert_eq!(induced.len(), 1);
    assert_eq!(induced[0].support_count, 2);
    assert!(!induced[0].stream.instructions.is_empty());
    assert_eq!(
        induced[0].stream.instructions.last().unwrap().opcode,
        Opcode::Return
    );
}

#[test]
fn integrated_multimodal_turn_links_snn_fuzzy_plan_language_and_denied_actuator() {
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
        fuzzy_grades: (0.8, 0.5),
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
    };
    let mut facts = BTreeSet::new();
    facts.insert("calibrated".to_string());
    let receipt = rt.execute_turn(&host, &ws, &req, &facts, None).unwrap();
    assert_eq!(receipt.turn.meaning.language_tag, "ta");
    assert_eq!(receipt.snn_spike_count, 2);
    assert!((receipt.fuzzy_combined_grade - 0.16).abs() < 1e-12);
    assert_eq!(receipt.plan_order, vec!["check"]);
    assert_eq!(receipt.turn.action_status, ActionStatus::Denied);
    assert!(ws.read_view().get_node("door:ta").unwrap().is_some());
}

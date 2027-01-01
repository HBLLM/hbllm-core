//! Wave 3 parity tests for cortical faculties (`AGENTS.md` §2) and planning ALUs
//! (`SimpleTemporalNetwork`, `ContractRegistry`, Space-Time A*).

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_cognition::{
    plan_spacetime_reach, AccConflictMonitor, BodySchema, BudgetGovernor, ContractKind,
    ContractRegistry, DynamicTrack, HazardTracker, OutputContract, PredictionBudget,
    RemoteCausalTracker, SimpleTemporalNetwork,
};

#[test]
fn w3_cortical_faculties_and_pattern_d_remote_admission() {
    // BodySchema learns empirical action deltas & walkable/blocked terrain.
    let mut body = BodySchema::new();
    body.record_avatar_feature("feat_avatar");
    body.observe_step("north", (-1, 0), "feat_floor");
    body.observe_step("north", (-1, 0), "feat_floor");
    body.observe_step("north", (0, 0), "feat_wall");
    assert_eq!(body.dominant_delta("north").unwrap().0, (-1, 0));
    assert!(body.is_walkable("feat_floor") && body.is_blocked("feat_wall"));

    // Pattern D: avatar and walkable features must NEVER enter actuator_features.
    let mut rc = RemoteCausalTracker::new();
    assert!(!rc.try_admit_remote_mechanism("feat_avatar", "feat_door", true, &body));
    assert!(!rc.try_admit_remote_mechanism("feat_floor", "feat_door", true, &body));
    assert!(!rc.try_admit_remote_mechanism("feat_switch", "feat_door", false, &body));
    assert!(rc.try_admit_remote_mechanism("feat_switch", "feat_door", true, &body));
    assert!(rc.actuator_features.contains("feat_switch"));
    assert!(rc.effects_of("feat_switch").unwrap().contains("feat_door"));

    // AccConflictMonitor tracks EMA and flags spikes & non-finite errors.
    let mut acc = AccConflictMonitor::new(0.5, 0.4);
    assert!(!acc.observe_error(0.1));
    assert!(acc.observe_error(0.8));
    assert_eq!(acc.consecutive_conflicts(), 1);
    assert!(acc.observe_error(f64::NAN));
    acc.reset();
    assert_eq!(acc.consecutive_conflicts(), 0);

    // HazardTracker updates Beta posterior & decays cell risks.
    let mut hz = HazardTracker::new(1.0, 0.25, 0.5);
    let prior = hz.feature_risk("feat_lava");
    hz.observe_outcome("feat_lava", (2, 3), true);
    assert!(hz.feature_risk("feat_lava") > prior);
    assert!(hz.cell_risk((2, 3)) > 0.5);
    hz.decay_step();
    assert!(hz.cell_risk((2, 3)) < 0.5);

    // BudgetGovernor protects emergency reserve; PredictionBudget caps rollouts.
    let mut gov = BudgetGovernor::new(100, 20);
    assert!(gov.try_spend(75, false));
    assert!(!gov.try_spend(10, false));
    assert!(gov.try_spend(15, true));
    assert_eq!(gov.remaining(), 10);

    let mut pb = PredictionBudget::new(3);
    assert!(pb.consume(2) && !pb.consume(2));
    pb.reset();
    assert!(pb.consume(3));
}

#[test]
fn w3_simple_temporal_network_consistency_and_infeasibility() {
    let mut stn = SimpleTemporalNetwork::new();
    stn.add_window("t1", 0.0, 10.0);
    stn.add_window("t2", 0.0, 12.0);
    stn.add_precedence("t1", "t2", 4.0, 6.0);
    let win = stn.solve_windows().expect("consistent STN");
    assert!(win["t2"].0 >= 4.0 && win["t2"].1 <= 12.0);
    assert!(win["t1"].1 <= 8.0); // tightened by t2 <= 12 and min_lag >= 4

    // Contradictory cycle: t2 >= t1 + 5 and t1 >= t2 + 1.
    let mut bad = SimpleTemporalNetwork::new();
    bad.add_precedence("t1", "t2", 5.0, 10.0);
    bad.add_precedence("t2", "t1", 1.0, 10.0);
    assert!(bad.solve_windows().is_none());
}

#[test]
fn w3_contract_registry_tenant_isolation_and_all_8_kinds() {
    let mut reg = ContractRegistry::new();
    reg.register(OutputContract {
        contract_id: "c_sym".into(),
        tenant_id: "t1".into(),
        kind: ContractKind::Symbol,
        target_unit_ids: vec!["u1".into()],
        spec: BTreeMap::from([("required".into(), serde_json::json!(["fn verify"]))]),
        enforcement: "HARD".into(),
    });
    reg.register(OutputContract {
        contract_id: "c_term".into(),
        tenant_id: "t1".into(),
        kind: ContractKind::Terminology,
        target_unit_ids: vec![],
        spec: BTreeMap::from([("forbidden".into(), serde_json::json!(["legacy_hack"]))]),
        enforcement: "HARD".into(),
    });
    reg.register(OutputContract {
        contract_id: "c_dep".into(),
        tenant_id: "t1".into(),
        kind: ContractKind::Dependency,
        target_unit_ids: vec!["u1".into()],
        spec: BTreeMap::from([
            ("depends_on_unit".into(), serde_json::json!("u0")),
            ("symbol".into(), serde_json::json!("Token")),
        ]),
        enforcement: "HARD".into(),
    });
    reg.register(OutputContract {
        contract_id: "c_fmt".into(),
        tenant_id: "t1".into(),
        kind: ContractKind::Format,
        target_unit_ids: vec!["u1".into()],
        spec: BTreeMap::from([("max_bytes".into(), serde_json::json!(64))]),
        enforcement: "HARD".into(),
    });

    // Missing upstream export & missing symbol fail t1, while t2 is isolated & unaffected.
    let bad = reg.verify_unit("t1", "u1", "legacy_hack");
    assert!(!bad.passed && bad.violations.len() == 3);
    assert!(reg.verify_unit("t2", "u1", "legacy_hack").passed);

    reg.record_exports("t1", "u0", BTreeSet::from(["Token".to_string()]));
    let ok = reg.verify_unit("t1", "u1", "pub fn verify(t: Token) {}");
    assert!(ok.passed && ok.violations.is_empty());
}

#[test]
fn w3_spacetime_astar_avoids_moving_hazard_and_prevents_headon_swap() {
    let obstacles = BTreeSet::new();
    let targets = BTreeSet::from([(0, 3)]);
    // Moving hazard patrols row 0 leftward from (0, 2) at vel (0, -1).
    let tracks = vec![DynamicTrack {
        pos: (0.0, 2.0),
        vel: (0.0, -1.0),
        is_lethal: true,
    }];
    let path = plan_spacetime_reach((0, 0), &targets, 3, 4, &obstacles, &tracks, true, 12, 1000)
        .expect("collision-free spacetime path");
    assert_eq!((path[0].0, path[0].1, path[0].2), (0, 0, 0));
    let last = *path.last().unwrap();
    assert_eq!((last.0, last.1), (0, 3));
    // Verify no collision or head-on swap with the patrolling hazard.
    for w in path.windows(2) {
        let (r0, c0, t0) = w[0];
        let (r1, c1, t1) = w[1];
        assert_eq!(t1, t0 + 1);
        let (lethal, _) =
            hbllm_hcir_cognition::predict_dynamic_tracks(&tracks, 3, 4, &obstacles, t1);
        assert!(!lethal[t1].contains(&(r1, c1)), "collided at t={t1}");
        assert!(
            !(lethal[t0].contains(&(r1, c1)) && lethal[t1].contains(&(r0, c0))),
            "head-on swap between t={t0} and t={t1}"
        );
    }
}

#[test]
fn w3_cortical_pipeline_runs_with_faculties_and_disagreement() {
    use hbllm_hcir_cognition::{
        CorticalFaculties, CorticalInput, CorticalPipeline, ObservationEnvelope, PredictorOutput,
        ReasoningEngine, VisionPipeline, WorldModel,
    };
    use hbllm_hcir_vm::ScopedBudgetEnforcer;

    let raw = b"frame0".to_vec();
    let digest = blake3::hash(&raw).to_hex().to_string();
    let input = CorticalInput {
        frame_index: 1,
        height: 4,
        width: 4,
        start: (0, 0),
        goal: (0, 2),
        static_barriers: vec![],
        hazard_tracks: vec![(2, 1, 0, 1)],
        hazard_horizon: 2,
        hazard_threshold: 0.5,
        observed_objects: vec![("obj_a".into(), [0.0, 0.0, 1.0, 1.0], false)],
        raw_observation: raw.clone(),
        envelope: ObservationEnvelope {
            observation_id: "obs1".into(),
            source_id: "cam0".into(),
            modality: "vision".into(),
            sequence: 1,
            timestamp_ms: 1000,
            clock_domain: "mono".into(),
            payload_digest: digest,
            payload_bytes_len: raw.len(),
            allowed_use: "perception".into(),
            metadata: BTreeMap::new(),
        },
        principal: Some("eval".into()),
        granted_scopes: BTreeSet::from(["motor.actuate".into()]),
        now_ms: 1000,
        deadline_ms: 5000,
    };
    let pipe = CorticalPipeline::default();
    let mut vision = VisionPipeline::new(16, 16);
    let mut world = WorldModel::new();
    let reasoning = ReasoningEngine::new();
    let mut budget = ScopedBudgetEnforcer::new(16, 16, 4096, 5000, false);
    let mut faculties = CorticalFaculties::default();
    let predictors = BTreeMap::from([
        (
            "m1".into(),
            PredictorOutput {
                effects: BTreeSet::from(["ok".into()]),
                scalars: BTreeMap::new(),
                confidence: 0.9,
            },
        ),
        (
            "m2".into(),
            PredictorOutput {
                effects: BTreeSet::from(["halt".into()]),
                scalars: BTreeMap::new(),
                confidence: 0.2,
            },
        ),
    ]);
    let (cycle, diag) = pipe
        .run_cycle_with_faculties(
            &input,
            &mut vision,
            &mut world,
            &reasoning,
            &mut budget,
            &mut faculties,
            &predictors,
        )
        .unwrap();
    assert!(cycle.deliberation.approved);
    assert!(diag.high_disagreement);
    assert_eq!(faculties.prediction_budget.used_rollouts, 1);
    assert_eq!(faculties.budget_governor.spent, 1);
    assert!(faculties.hazard_tracker.feature_risk("dynamic_hazard") > 0.2);
}

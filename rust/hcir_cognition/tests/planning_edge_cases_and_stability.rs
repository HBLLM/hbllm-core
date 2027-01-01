//! Phase 3 planning and control audit tests covering edge cases for
//! RRT*, Bilevel TAMP, STN, Riccati iLQR/SE(3), and learned-dynamics MPC.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_cognition::{
    rotation_matrix_zyx, solve_ilqr, solve_ilqr_checked, wrap_angle_rad, BilevelTAMPPlanner,
    ContinuousRRTStarPlanner, ContinuousWorkspaceGeometry, GeneralMPCPlanner, IlqrError,
    IlqrProblem, LocalAffineDynamics, MpcConfig, MpcObjective, RrtStarConfig,
    SimpleTemporalNetwork, SymbolicOperatorSpec, TampDecision,
};

#[test]
fn rrt_star_rejects_invalid_obstacle_interior_degenerate_and_infeasible_configs() {
    let geom = ContinuousWorkspaceGeometry {
        bounds_xy: (0.0, 0.0, 10.0, 10.0),
        spheres: vec![(5.0, 5.0, 1.5), (5.5, 5.0, 1.5)], // overlapping spheres
        boxes: vec![(0.0, 0.0, 10.0, 1.0)],
        clearance: 0.3,
    };
    let mut rrt = ContinuousRRTStarPlanner::new(99);
    let cfg = RrtStarConfig::default();

    // NaN / Inf inputs rejected.
    assert!(rrt.plan((f64::NAN, 2.0), (8.0, 2.0), &geom, &cfg).is_none());
    assert!(rrt
        .plan((2.0, 2.0), (f64::INFINITY, 2.0), &geom, &cfg)
        .is_none());

    // Zero-length inside obstacle rejected; free zero-length succeeds.
    assert!(rrt.plan((5.0, 5.0), (5.0, 5.0), &geom, &cfg).is_none());
    assert_eq!(
        rrt.plan((2.0, 8.0), (2.0, 8.0), &geom, &cfg),
        Some(vec![(2.0, 8.0)])
    );

    // Goal inside obstacle rejected.
    assert!(rrt.plan((2.0, 8.0), (5.0, 5.0), &geom, &cfg).is_none());

    // Degenerate bounds rejected.
    let degen = ContinuousWorkspaceGeometry {
        bounds_xy: (5.0, 5.0, 5.1, 5.1),
        spheres: vec![],
        boxes: vec![],
        clearance: 0.3,
    };
    assert!(rrt.plan((5.0, 5.0), (5.05, 5.05), &degen, &cfg).is_none());

    // Completely sealed box -> no feasible path.
    let sealed = ContinuousWorkspaceGeometry {
        bounds_xy: (0.0, 0.0, 10.0, 10.0),
        spheres: vec![],
        boxes: vec![(4.0, 0.0, 6.0, 10.0)],
        clearance: 0.3,
    };
    assert!(rrt.plan((1.5, 5.0), (8.5, 5.0), &sealed, &cfg).is_none());
}

#[test]
fn bilevel_tamp_motion_plan_never_mutates_facts_or_uses_unavailable_ops() {
    let sealed = ContinuousWorkspaceGeometry {
        bounds_xy: (0.0, 0.0, 10.0, 10.0),
        spheres: vec![],
        boxes: vec![(4.0, 0.0, 6.0, 10.0)],
        clearance: 0.3,
    };
    let open = ContinuousWorkspaceGeometry {
        bounds_xy: (0.0, 0.0, 10.0, 10.0),
        spheres: vec![],
        boxes: vec![],
        clearance: 0.3,
    };
    let ops = vec![SymbolicOperatorSpec {
        op_id: "flip".into(),
        action_id: "toggle".into(),
        params: BTreeMap::new(),
        preconditions: BTreeMap::from([("open".into(), "false".into())]),
        effects: BTreeMap::from([("open".into(), "true".into())]),
        anchor_xy: Some((8.5, 5.0)),
        anchor_radius: 1.0,
        requires_anchor: true,
    }];
    let facts = BTreeMap::from([("open".into(), "false".into())]);
    let goal = BTreeMap::from([("open".into(), "true".into())]);
    let mut planner = BilevelTAMPPlanner::new(3);

    // Unavailable operator -> None.
    assert!(planner
        .plan_task_and_motion(
            &facts,
            &goal,
            None,
            &ops,
            &BTreeSet::new(),
            (1.5, 5.0),
            &open
        )
        .is_none());

    // Blocked anchor -> None (no fake success).
    let avail = BTreeSet::from(["toggle".to_string()]);
    assert!(planner
        .plan_task_and_motion(&facts, &goal, None, &ops, &avail, (1.5, 5.0), &sealed)
        .is_none());

    // Open path emits MotionWaypoints, leaving caller `facts` strictly unchanged.
    let decision = planner
        .plan_task_and_motion(&facts, &goal, None, &ops, &avail, (1.5, 5.0), &open)
        .expect("waypoints");
    assert!(matches!(decision, TampDecision::MotionWaypoints { .. }));
    assert_eq!(facts["open"], "false");
}

#[test]
fn stn_negative_cycle_boundary_and_large_graph_consistency() {
    // Negative cycle.
    let mut bad = SimpleTemporalNetwork::new();
    bad.add_precedence("a", "b", 5.0, 5.0);
    bad.add_precedence("b", "a", 1.0, 2.0);
    assert!(bad.solve_windows().is_none());

    // NaN / inverted window rejected.
    let mut nan_stn = SimpleTemporalNetwork::new();
    nan_stn.add_window("a", f64::NAN, 5.0);
    assert!(nan_stn.solve_windows().is_none());

    // 40-node consistent chain with exact boundary check.
    let mut chain = SimpleTemporalNetwork::new();
    chain.add_window("n0", 0.0, 0.0);
    for i in 0..39 {
        chain.add_precedence(&format!("n{i}"), &format!("n{}", i + 1), 1.0, 2.0);
    }
    let sol = chain.solve_windows().expect("consistent chain");
    assert!((sol["n39"].0 - 39.0).abs() < 1e-9);
    assert!((sol["n39"].1 - 78.0).abs() < 1e-9);
}

#[test]
fn ilqr_handles_nan_singular_inputs_and_randomized_se3_orthonormality() {
    // NaN in x0 safely returns clamped finite initial controls.
    let nan_prob = IlqrProblem {
        state_dim: 1,
        action_dim: 1,
        f_x: &[1.0],
        f_u: &[1.0],
        f_c: &[0.0],
        x0: &[f64::NAN],
        x_ref: &[0.0],
        q_diag: &[1.0],
        q_f_diag: &[1.0],
        r_diag: &[0.1],
        q_lin: &[0.0],
        bounds: &[(-2.0, 2.0)],
        iters: 4,
    };
    let u = solve_ilqr(&nan_prob, &[vec![99.0], vec![f64::NAN]]);
    assert_eq!(u, vec![vec![2.0], vec![0.0]]);

    // Randomized deterministic sweep of SO(3) rotation matrices: R^T R == I and det(R) == +1.
    for k in 0..30 {
        let roll = wrap_angle_rad((k as f64) * 0.43 - 3.1);
        let pitch = wrap_angle_rad((k as f64) * 0.27 - 1.5);
        let yaw = wrap_angle_rad((k as f64) * 0.91 - 4.0);
        let r = rotation_matrix_zyx(roll, pitch, yaw);
        for i in 0..3 {
            for j in 0..3 {
                let dot: f64 = (0..3).map(|p| r[p][i] * r[p][j]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-11);
            }
        }
        let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
        assert!((det - 1.0).abs() < 1e-11);
    }

    // Rank-deficient / outlier / finite check on LocalAffineDynamics + MPC.
    let mut dyn_m = LocalAffineDynamics::new(1, vec![(-1.0, 1.0)]).unwrap();
    assert!(dyn_m.update(&[0.0], &[f64::INFINITY], &[0.0]).is_err());
    let mut mpc = GeneralMPCPlanner::new(17);
    let bounds = vec![(-1.0, 1.0)];
    let obj = MpcObjective {
        target_indices: vec![0],
        target_values: vec![1.0],
        target_weights: vec![1.0],
        ..Default::default()
    };
    let cfg = MpcConfig {
        horizon: 4,
        num_samples: 32,
        num_elites: 6,
        cem_iters: 2,
    };
    // Explicit checked contract distinguishes invalid inputs from valid optimization.
    assert!(matches!(
        solve_ilqr_checked(&nan_prob, &[vec![0.0]]),
        Err(IlqrError::NonFiniteInput("x0"))
    ));
    let zero_r = IlqrProblem {
        x0: &[1.0],
        r_diag: &[0.0],
        ..nan_prob
    };
    assert_eq!(
        solve_ilqr_checked(&zero_r, &[vec![0.0]]),
        Err(IlqrError::NonPositiveControlCost)
    );
    let bad_bounds = IlqrProblem {
        x0: &[1.0],
        bounds: &[(2.0, -2.0)],
        ..nan_prob
    };
    assert_eq!(
        solve_ilqr_checked(&bad_bounds, &[vec![0.0]]),
        Err(IlqrError::InvalidBounds)
    );
    let bad_dim = IlqrProblem {
        x0: &[1.0, 2.0],
        ..nan_prob
    };
    assert!(matches!(
        solve_ilqr_checked(&bad_dim, &[vec![0.0]]),
        Err(IlqrError::InvalidDimensions(_))
    ));
    let valid = IlqrProblem {
        x0: &[2.0],
        f_x: &[1.1],
        q_diag: &[4.0],
        q_f_diag: &[12.0],
        ..nan_prob
    };
    let sol = solve_ilqr_checked(&valid, &vec![vec![0.0]; 6]).expect("valid iLQR");
    assert!(sol.final_cost < sol.initial_cost);
    assert!(sol.iterations_run >= 1 && sol.converged);
    assert!(sol.controls[0][0] < -1.0);

    // Repeated identical rank-deficient updates keep predictions finite & actions bounded.
    for _ in 0..8 {
        mpc.assimilate("act", &bounds, &[0.0], &[0.5], &[0.25])
            .unwrap();
    }
    let act = mpc
        .synthesize_action("act", &bounds, &[0.0], &obj, &cfg)
        .unwrap();
    assert!(act[0].is_finite() && (-1.0..=1.0).contains(&act[0]));
}

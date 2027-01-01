//! Wave 7 parity tests for continuous TAMP RRT*, `rotation_matrix_zyx`,
//! trace-bounded SPD RLS `LocalAffineDynamics`, and CEM/MPPI continuous control.

use std::collections::{BTreeMap, BTreeSet};

use hbllm_hcir_cognition::{
    rotation_matrix_zyx, solve_cem_mppi_action, solve_ilqr, wrap_angle_rad, BilevelTAMPPlanner,
    ContinuousRRTStarPlanner, ContinuousWorkspaceGeometry, GeneralMPCPlanner, IlqrProblem,
    IterativeLQRPlanner, LocalAffineDynamics, MpcConfig, MpcObjective, RrtStarConfig,
    SE3BodyDynamics, SE3Pose, SymbolicOperatorSpec, TampDecision,
};

#[test]
fn w7_se3_rotation_matrix_orthonormal_and_rrt_star_avoids_obstacles() {
    let r = rotation_matrix_zyx(0.2, -0.3, 0.7);
    // R^T R == I within floating tolerance.
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|k| r[k][i] * r[k][j]).sum();
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((dot - exp).abs() < 1e-12);
        }
    }
    assert!(
        (wrap_angle_rad(3.5 * std::f64::consts::PI) - (-0.5 * std::f64::consts::PI)).abs() < 1e-12
    );

    // Obstacle wall/sphere blocks direct line of sight from (1, 10) to (19, 10).
    let geom = ContinuousWorkspaceGeometry {
        bounds_xy: (0.0, 0.0, 20.0, 20.0),
        spheres: vec![(10.0, 10.0, 2.5)],
        boxes: vec![(9.0, 4.0, 11.0, 8.0)],
        clearance: 0.35,
    };
    assert!(!geom.segment_free((1.0, 10.0), (19.0, 10.0), None));
    let mut rrt = ContinuousRRTStarPlanner::new(42);
    let path = rrt
        .plan((1.0, 10.0), (19.0, 10.0), &geom, &RrtStarConfig::default())
        .expect("collision-free RRT* path");
    assert!(path.len() >= 3);
    assert_eq!(path[0], (1.0, 10.0));
    assert_eq!(*path.last().unwrap(), (19.0, 10.0));
    for w in path.windows(2) {
        assert!(geom.segment_free(w[0], w[1], None));
    }
}

#[test]
fn w7_local_affine_dynamics_rls_and_cem_mppi_convergence() {
    // True dynamics: dx = 0.5 * u (state_dim=1, action_dim=1).
    let mut dyn_model = LocalAffineDynamics::new(1, vec![(-2.0, 2.0)]).unwrap();
    for u in [-1.5, -0.5, 0.5, 1.5, 1.0, -1.0] {
        dyn_model.update(&[0.0], &[u], &[0.5 * u]).unwrap();
    }
    let pred = dyn_model.predict_next(&[0.0], &[2.0]);
    assert!((pred[0] - 1.0).abs() < 0.15, "predicted={pred:?}");
    assert!(dyn_model.update(&[0.0], &[f64::NAN], &[0.0]).is_err());

    // Exact constant-u optimum minimizing sum_{t=1}^4 (0.5 * t * u - 3)^2 is u* = 60/30 = 2.0.
    let u_opt = solve_cem_mppi_action(&dyn_model, &[0.0], &[3.0], 4, 48, 8, 7).unwrap();
    assert!((u_opt[0] - 2.0).abs() < 0.05, "u_opt={u_opt:?}");
    // Interior optimum check: target=1.5 -> u* = (3 * 10) / 30 = 1.0.
    let u_mid = solve_cem_mppi_action(&dyn_model, &[0.0], &[1.5], 4, 48, 8, 11).unwrap();
    assert!((u_mid[0] - 1.0).abs() < 0.08, "u_mid={u_mid:?}");
}

#[test]
fn w7_bilevel_tamp_symbolic_action_and_rrt_anchor_navigation() {
    let geom = ContinuousWorkspaceGeometry {
        bounds_xy: (0.0, 0.0, 20.0, 20.0),
        spheres: vec![(10.0, 10.0, 2.0)],
        boxes: vec![],
        clearance: 0.35,
    };
    let ops = vec![
        SymbolicOperatorSpec {
            op_id: "op_unlock".into(),
            action_id: "unlock_gate".into(),
            params: BTreeMap::from([("gate".into(), "g1".into())]),
            preconditions: BTreeMap::from([("locked".into(), "true".into())]),
            effects: BTreeMap::from([("locked".into(), "false".into())]),
            anchor_xy: Some((15.0, 10.0)),
            anchor_radius: 1.5,
            requires_anchor: true,
        },
        SymbolicOperatorSpec {
            op_id: "op_enter".into(),
            action_id: "enter_room".into(),
            params: BTreeMap::new(),
            preconditions: BTreeMap::from([("locked".into(), "false".into())]),
            effects: BTreeMap::from([("entered".into(), "true".into())]),
            anchor_xy: None,
            anchor_radius: 1.0,
            requires_anchor: false,
        },
    ];
    let avail = BTreeSet::from(["unlock_gate".to_string(), "enter_room".to_string()]);
    let facts = BTreeMap::from([("locked".into(), "true".into())]);
    let goal = BTreeMap::from([("entered".into(), "true".into())]);
    let mut planner = BilevelTAMPPlanner::new(13);

    // Far from anchor -> emits collision-free RRT* motion waypoints around sphere.
    match planner
        .plan_task_and_motion(&facts, &goal, None, &ops, &avail, (2.0, 10.0), &geom)
        .expect("should emit motion waypoints")
    {
        TampDecision::MotionWaypoints { waypoints, .. } => {
            assert!(waypoints.len() >= 3);
            for w in waypoints.windows(2) {
                assert!(geom.segment_free(w[0], w[1], Some(0.05)));
            }
        }
        other => panic!("expected MotionWaypoints, got {other:?}"),
    }

    // At anchor -> emits symbolic action `unlock_gate`.
    match planner
        .plan_task_and_motion(&facts, &goal, None, &ops, &avail, (14.5, 10.0), &geom)
        .expect("should emit symbolic action")
    {
        TampDecision::SymbolicAction { action_id, .. } => {
            assert_eq!(action_id, "unlock_gate");
        }
        other => panic!("expected SymbolicAction, got {other:?}"),
    }

    // Case B: pure geometric goal with obstacle.
    let empty = BTreeMap::new();
    match planner
        .plan_task_and_motion(
            &empty,
            &empty,
            Some((18.0, 10.0)),
            &[],
            &avail,
            (2.0, 10.0),
            &geom,
        )
        .expect("pure geometric waypoints")
    {
        TampDecision::MotionWaypoints { waypoints, .. } => {
            assert!(waypoints.len() >= 3);
        }
        other => panic!("expected MotionWaypoints, got {other:?}"),
    }
}

#[test]
fn w7_general_mpc_multi_action_warmstart_and_riccati_ilqr_se3() {
    let bounds = vec![(-2.0, 2.0)];
    let mut mpc = GeneralMPCPlanner::new(5);

    // Initial calls emit orthogonal excitation probes before rank fills.
    let obj = MpcObjective {
        target_indices: vec![0],
        target_values: vec![2.5],
        target_weights: vec![1.0],
        ..Default::default()
    };
    let cfg = MpcConfig {
        horizon: 6,
        num_samples: 64,
        num_elites: 12,
        cem_iters: 2,
    };
    let probe = mpc
        .synthesize_action("drive", &bounds, &[0.0], &obj, &cfg)
        .unwrap();
    assert!((probe[0].abs() - 0.9).abs() < 1e-6, "probe={probe:?}");

    for u in [-1.5, -0.5, 0.5, 1.5, 1.0, -1.0] {
        mpc.assimilate("drive", &bounds, &[0.0], &[u], &[0.5 * u])
            .unwrap();
    }
    let u1 = mpc
        .synthesize_action("drive", &bounds, &[0.0], &obj, &cfg)
        .unwrap();
    assert!(
        u1[0] > 0.5,
        "expected positive drive toward 2.5, got {u1:?}"
    );
    assert!(mpc.warm_mean("drive").is_some());
    // Separate action namespace remains independent.
    mpc.assimilate("steer", &bounds, &[0.0], &[1.0], &[-0.5])
        .unwrap();
    assert_eq!(mpc.models.len(), 2);

    // Exact Riccati iLQR on 1D unstable scalar system x_{t+1} = 1.2 x_t + u_t.
    let prob = IlqrProblem {
        state_dim: 1,
        action_dim: 1,
        f_x: &[1.2],
        f_u: &[1.0],
        f_c: &[0.0],
        x0: &[2.0],
        x_ref: &[0.0],
        q_diag: &[5.0],
        q_f_diag: &[15.0],
        r_diag: &[0.1],
        q_lin: &[0.0],
        bounds: &[(-3.0, 3.0)],
        iters: 6,
    };
    let u_seq = solve_ilqr(&prob, &vec![vec![0.0]; 8]);
    assert!(
        u_seq[0][0] < -1.8,
        "stabilizing u0 should oppose +2.0: {u_seq:?}"
    );

    // IterativeLQRPlanner wrapper learns & stabilizes 1D state.
    let mut ilqr = IterativeLQRPlanner::new();
    for x in [-1.0, 0.0, 1.0] {
        for u in [-1.0, 1.0] {
            ilqr.assimilate_vector("bal", &bounds, &[x], &[u], &[1.1 * x + 0.8 * u])
                .unwrap();
        }
    }
    let u_bal = ilqr
        .synthesize_vector("bal", &bounds, &[1.5], &[0.0], &[4.0], 8, 5)
        .unwrap();
    assert!(
        u_bal[0] < -1.0,
        "expected stabilizing feedback, got {u_bal:?}"
    );

    // SE3BodyDynamics heading invariance: body-frame error matches after 90-degree yaw rotation.
    let p0 = SE3Pose {
        x: 1.0,
        y: 0.0,
        z: 0.5,
        roll: 0.0,
        pitch: 0.0,
        yaw: 0.0,
        vx: 1.0,
        vy: 0.0,
        vz: 0.0,
    };
    let p90 = SE3Pose {
        x: 0.0,
        y: 1.0,
        z: 0.5,
        roll: 0.0,
        pitch: 0.0,
        yaw: std::f64::consts::FRAC_PI_2,
        vx: 0.0,
        vy: 1.0,
        vz: 0.0,
    };
    let l0 = SE3BodyDynamics::to_local_state(&p0, (0.0, 0.0, 0.0), 0.0);
    let l90 = SE3BodyDynamics::to_local_state(&p90, (0.0, 0.0, 0.0), std::f64::consts::FRAC_PI_2);
    for (a, b) in l0.iter().zip(l90.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "SE3 yaw invariance violated: {l0:?} vs {l90:?}"
        );
    }
}

//! Wave 7 parity tests for continuous TAMP RRT*, `rotation_matrix_zyx`,
//! trace-bounded SPD RLS `LocalAffineDynamics`, and CEM/MPPI continuous control.

use hbllm_hcir_cognition::{
    rotation_matrix_zyx, solve_cem_mppi_action, wrap_angle_rad, ContinuousRRTStarPlanner,
    ContinuousWorkspaceGeometry, LocalAffineDynamics, RrtStarConfig,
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

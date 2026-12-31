//! M4 40-episode STRIPS + uncertainty planning parity runner against Python Dijkstra oracle.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use hbllm_hcir_cognition::{
    solve_ssp_grid, solve_strips_plan, DirichletRiskPosterior, SspGridRequest, StripsOperator,
};

#[test]
fn m4_planning_40_episode_parity_matches_python_oracle() {
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/m4_planning_40_episodes.json");
    let raw = fs::read_to_string(&fixture).expect("read 40-episode fixture");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("parse 40-episode JSON");
    let episodes = doc["episodes"].as_array().expect("episodes array");
    assert_eq!(episodes.len(), 40, "must run exact 40 planning episodes");

    let mut feasible_matched = 0usize;
    let mut infeasible_matched = 0usize;

    for ep in episodes {
        let id = ep["id"].as_str().unwrap();
        let initial: BTreeSet<String> = ep["initial"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let goal: BTreeSet<String> = ep["goal"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let ops: Vec<StripsOperator> = serde_json::from_value(ep["ops"].clone()).unwrap();
        let budget = ep["budget"].as_u64().unwrap();
        let oracle = &ep["python_oracle"];
        let exp_feasible = oracle["feasible"].as_bool().unwrap();

        match solve_strips_plan(&initial, &goal, &ops, budget) {
            Ok(plan) => {
                assert!(
                    exp_feasible,
                    "episode {id}: Rust found plan but Python oracle said infeasible"
                );
                let exp_cost = oracle["cost"].as_u64().unwrap();
                assert_eq!(
                    plan.total_cost, exp_cost,
                    "episode {id}: cost mismatch rust={} vs python={exp_cost}",
                    plan.total_cost
                );
                assert!(
                    plan.simulated_verified,
                    "episode {id}: plan not simulation-verified"
                );
                assert!(
                    goal.is_subset(&plan.final_facts),
                    "episode {id}: goal not satisfied"
                );
                feasible_matched += 1;
            }
            Err(e) => {
                assert!(
                    !exp_feasible,
                    "episode {id}: Rust failed ({e:?}) but Python oracle found cost={}",
                    oracle["cost"]
                );
                infeasible_matched += 1;
            }
        }
    }

    // Uncertainty / risk-aware SSP Bellman episode check alongside the 40 deterministic episodes.
    let mut risk = DirichletRiskPosterior::new(1.0, 1.0).unwrap();
    for _ in 0..4 {
        risk.observe_outcome(true, 1.0).unwrap();
    }
    assert!(risk.posterior_lethal_prob() > 0.75);
    let mut lethal_costs = vec![0.0f64; 16];
    lethal_costs[1] = risk.risk_cost(200.0).unwrap(); // cell (0,1) high-risk
    let ssp = solve_ssp_grid(&SspGridRequest {
        width: 4,
        height: 4,
        start: (0, 0),
        target_cells: vec![(0, 3)],
        obstacles: vec![false; 16],
        lethal_costs,
        action_kernels: vec![
            vec![(0, 1, 1.0)],  // right
            vec![(0, -1, 1.0)], // left
            vec![(1, 0, 1.0)],  // down
            vec![(-1, 0, 1.0)], // up
        ],
        first_blocked: vec![false; 4],
        adj_only: false,
        step_stride: 1,
        max_iters: 80,
        max_plan_len: 12,
    })
    .unwrap();
    assert!(!ssp.action_indices.is_empty());
    assert_eq!(ssp.action_indices[0], 2); // detours down around lethal (0,1)

    println!(
        "PLANNING_40_EPISODE_PARITY={}",
        serde_json::json!({
            "episodes_total": episodes.len(),
            "feasible_exact_cost_matched": feasible_matched,
            "infeasible_matched": infeasible_matched,
            "ssp_uncertainty_ok": true,
            "ssp_hazard_prob": risk.posterior_lethal_prob(),
        })
    );
    assert_eq!(feasible_matched + infeasible_matched, 40);
}

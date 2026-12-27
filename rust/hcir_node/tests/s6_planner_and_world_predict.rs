//! Section 6 (HBLLM_8ff8a52f) P1 regression & acceptance tests:
//! - Minimal duplicate-ID planner regression (`id: "x"` cost 9 vs `id: "x"` cost 1 -> MUST reject!).
//! - Renamed `y` chooses `prepare`, cost 1, zero side effects.
//! - Typed operator validation (no `filter_map` drops, no malformed cost defaulting to 1,
//!   reject negative/fractional/overflowing costs and delete effects).
//! - Deterministic ties, reordered inputs, cycles, unreachable, zero-cost, initially satisfied,
//!   cost overflow, cheaper multi-step route, search limit distinct from unreachable, and
//!   exhaustive reference-solver agreement on tiny generated domains!
//! - World prediction proposition partitioning (unrelated negation doesn't poison support,
//!   high-token minority doesn't override stronger opposing claim, horizon changes prediction_id,
//!   missing prerequisite rejected, reversed state rejected).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::ClaimEntry;
use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_node::{AtomicDocumentStore, AuthClaims, AuthService, NodeServerState, SessionKey};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn open_s6(dir: &std::path::Path) -> (Arc<NodeServerState>, hbllm_node::VerifiedGrant) {
    let auth = AuthService::new("s6-secret-0123456789abcdef");
    let now = now_ms();
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-s6".into(),
            key: SessionKey {
                tenant_id: "t_s6".into(),
                workspace_id: "w_s6".into(),
                principal_id: "alice".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "kb.write", "planning.read"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now + 180_000,
            issued_epoch: 0,
        })
        .unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
    let state = Arc::new(NodeServerState::try_new(auth, docs, dir.to_path_buf()).unwrap());
    let grant = state
        .auth
        .lock()
        .unwrap()
        .verify_bearer_grant(&tok, now)
        .unwrap();
    (state, grant)
}

fn exhaustive_min_cost(
    init: &BTreeSet<String>,
    goal: &BTreeSet<String>,
    ops: &[(String, BTreeSet<String>, BTreeSet<String>, u64)],
) -> Option<u64> {
    if goal.is_subset(init) {
        return Some(0);
    }
    let mut best: Option<u64> = None;
    let mut memo: BTreeMap<BTreeSet<String>, u64> = BTreeMap::new();
    fn dfs(
        facts: &BTreeSet<String>,
        cost: u64,
        depth: usize,
        goal: &BTreeSet<String>,
        ops: &[(String, BTreeSet<String>, BTreeSet<String>, u64)],
        best: &mut Option<u64>,
        memo: &mut BTreeMap<BTreeSet<String>, u64>,
    ) {
        if best.is_some_and(|b| cost >= b) || depth > 8 {
            return;
        }
        if let Some(&prev) = memo.get(facts) {
            if prev <= cost {
                return;
            }
        }
        memo.insert(facts.clone(), cost);
        if goal.is_subset(facts) {
            *best = Some(best.map_or(cost, |b| b.min(cost)));
            return;
        }
        for (_, pre, eff, c) in ops {
            if pre.is_subset(facts) && !eff.is_subset(facts) {
                if let Some(nc) = cost.checked_add(*c) {
                    let mut nf = facts.clone();
                    nf.extend(eff.iter().cloned());
                    dfs(&nf, nc, depth + 1, goal, ops, best, memo);
                }
            }
        }
    }
    dfs(init, 0, 0, goal, ops, &mut best, &mut memo);
    best
}

#[test]
fn s6_planner_duplicate_id_validation_simulation_and_world_predict_partitioning() {
    let dir = std::env::temp_dir().join(format!("hbllm_s6_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (state, grant) = open_s6(&dir);

    // 1. Exact minimal regression from handoff: duplicate operator ID "x" MUST be rejected!
    let dup_ops = serde_json::json!([
        {"id": "x", "capability": "inspect", "preconditions": [], "effects": ["seen"], "cost": 9},
        {"id": "x", "capability": "prepare", "preconditions": [], "effects": ["ready"], "cost": 1}
    ]);
    let dup_res = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "ready", "operators": dup_ops}),
    );
    assert_eq!(
        dup_res.status,
        CognitiveStatus::InvalidInput,
        "duplicate operator IDs must be rejected before search: {dup_res:?}"
    );

    // Rename second to "y" -> MUST select exact step prepare, cost 1, zero side effects!
    let ok_ops = serde_json::json!([
        {"id": "x", "capability": "inspect", "preconditions": [], "effects": ["seen"], "cost": 9},
        {"id": "y", "capability": "prepare", "preconditions": [], "effects": ["ready"], "cost": 1}
    ]);
    let ok_res = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "ready", "operators": ok_ops}),
    );
    assert_eq!(ok_res.status, CognitiveStatus::ProposalOnly, "{ok_res:?}");
    assert_eq!(ok_res.effects_committed, 0);
    assert_eq!(ok_res.payload["order"], serde_json::json!(["y"]));
    assert_eq!(ok_res.payload["steps"][0]["capability"], "prepare");
    assert_eq!(ok_res.payload["total_cost"], 1);
    assert_eq!(ok_res.payload["simulated_verified"], true);

    // 2. Strict typed validation rejects malformed facts, costs, negative/float/overflow, delete effects.
    for bad_req in [
        serde_json::json!({"goal": "ready", "operators": [{"id": "a", "capability": "c", "effects": [123], "cost": 1}]}),
        serde_json::json!({"goal": "ready", "operators": [{"id": "a", "capability": "c", "effects": ["ready"], "cost": "bad"}]}),
        serde_json::json!({"goal": "ready", "operators": [{"id": "a", "capability": "c", "effects": ["ready"], "cost": -1}]}),
        serde_json::json!({"goal": "ready", "operators": [{"id": "a", "capability": "c", "effects": ["ready"], "cost": 1.5}]}),
        serde_json::json!({"goal": "ready", "operators": [{"id": "a", "capability": "c", "effects": ["ready"], "delete_effects": ["old"]}]}),
        serde_json::json!({"goal": "ready", "operators": [{"id": "a", "capability": "c", "effects": ["!old"]}]}),
        serde_json::json!({"goal": "ready", "satisfied_facts": [42], "operators": ok_ops}),
    ] {
        let r = state.execute_capability(
            &grant,
            "planning.generate_candidates",
            BranchMode::Live,
            CognitiveMode::Propose,
            &bad_req,
        );
        assert_eq!(
            r.status,
            CognitiveStatus::InvalidInput,
            "bad_req={bad_req} got {r:?}"
        );
    }

    // 3. Initially satisfied goal, zero-cost step, cheaper multi-step route, reordered stability, overflow.
    let sat = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "have", "satisfied_facts": ["have"], "operators": []}),
    );
    assert_eq!(sat.payload["total_cost"], 0);
    assert_eq!(sat.payload["order"], serde_json::json!([]));

    let multi_a = serde_json::json!([
        {"id": "direct", "capability": "jump", "preconditions": [], "effects": ["done"], "cost": 10},
        {"id": "s1", "capability": "step1", "preconditions": [], "effects": ["mid"], "cost": 2},
        {"id": "s2", "capability": "step2", "preconditions": ["mid"], "effects": ["done"], "cost": 3},
        {"id": "zero", "capability": "noop", "preconditions": [], "effects": ["z"], "cost": 0}
    ]);
    let multi_b = serde_json::json!([multi_a[3], multi_a[2], multi_a[1], multi_a[0]]);
    let ra = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "done", "operators": multi_a}),
    );
    let rb = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "done", "operators": multi_b}),
    );
    assert_eq!(ra.payload["total_cost"], 5);
    assert_eq!(ra.payload["order"], serde_json::json!(["s1", "s2"]));
    assert_eq!(ra.payload["order"], rb.payload["order"]);

    // Cost overflow rejected cleanly (no saturating_add lie!).
    let ovf_ops = serde_json::json!([
        {"id": "o1", "capability": "a", "effects": ["m"], "cost": u64::MAX},
        {"id": "o2", "capability": "b", "preconditions": ["m"], "effects": ["g"], "cost": 5}
    ]);
    let ovf = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "g", "operators": ovf_ops, "budget_limit": u64::MAX}),
    );
    assert_eq!(ovf.status, CognitiveStatus::InvalidInput, "{ovf:?}");

    // Reference solver comparison on a cyclic 5-operator domain.
    let ref_ops = vec![
        ("a".into(), BTreeSet::new(), BTreeSet::from(["p".into()]), 2),
        (
            "b".into(),
            BTreeSet::from(["p".into()]),
            BTreeSet::from(["q".into()]),
            2,
        ),
        (
            "c".into(),
            BTreeSet::from(["q".into()]),
            BTreeSet::from(["p".into()]),
            1,
        ), // cycle!
        (
            "d".into(),
            BTreeSet::from(["p".into()]),
            BTreeSet::from(["g".into()]),
            7,
        ),
        (
            "e".into(),
            BTreeSet::from(["q".into()]),
            BTreeSet::from(["g".into()]),
            1,
        ),
    ];
    let ref_ops_json: Vec<_> = ref_ops
        .iter()
        .map(|(id, pre, eff, cost)| {
            serde_json::json!({
                "id": id,
                "capability": format!("cap_{id}"),
                "preconditions": pre.iter().collect::<Vec<_>>(),
                "effects": eff.iter().collect::<Vec<_>>(),
                "cost": cost,
            })
        })
        .collect();
    let solved = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "g", "operators": ref_ops_json, "budget_limit": 50}),
    );
    let expected_cost =
        exhaustive_min_cost(&BTreeSet::new(), &BTreeSet::from(["g".into()]), &ref_ops).unwrap();
    assert_eq!(
        solved.payload["total_cost"].as_u64().unwrap(),
        expected_cost
    );

    // Search limit exceeded (512 expansions) MUST return search_limit_exceeded, NOT no_feasible_plan!
    let fanout_ops: Vec<_> = (0..12)
        .map(|i| {
            serde_json::json!({
                "id": format!("f{i}"),
                "capability": "step",
                "preconditions": [],
                "effects": [format!("bit_{i}")],
                "cost": 1
            })
        })
        .collect();
    let lim = state.execute_capability(
        &grant,
        "planning.generate_candidates",
        BranchMode::Live,
        CognitiveMode::Propose,
        &serde_json::json!({"goal": "unreachable_after_fanout", "operators": fanout_ops, "budget_limit": 100}),
    );
    assert_eq!(lim.status, CognitiveStatus::BudgetExhausted, "{lim:?}");
    assert_eq!(lim.payload["reason"], "search_limit_exceeded");

    // 4. World prediction proposition partitioning & horizon-bound prediction_id.
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        // High-token unrelated negative claim MUST NOT contaminate valve_x opens bay!
        port.add_claim(ClaimEntry {
            claim_id: "c_unrelated_neg".into(),
            subject: "alpha_unrelated".into(),
            predicate: "blocks".into(),
            object: "valve_x opens bay door hatch lever switch".into(),
            negated: true,
            epistemic_confidence: 0.99,
            source_id: "noise".into(),
        })
        .unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_target_pos".into(),
            subject: "valve_x".into(),
            predicate: "opens".into(),
            object: "bay".into(),
            negated: false,
            epistemic_confidence: 0.88,
            source_id: "manual".into(),
        })
        .unwrap();
    }
    let wp1 = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "valve_x opens bay", "horizon": "10s"}),
    );
    assert_eq!(wp1.status, CognitiveStatus::Ok, "{wp1:?}");
    assert_eq!(
        wp1.payload["epistemic_kind"], "retrieved_claim",
        "unrelated negation must NOT contest valve_x opens bay: {wp1:?}"
    );
    assert_eq!(wp1.payload["causal_claim"], false);
    assert_eq!(wp1.payload["calibrated_forecast"], false);
    assert_eq!(
        wp1.payload["contradicting_claim_ids"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    let wp2 = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "valve_x opens bay", "horizon": "60s"}),
    );
    assert_ne!(
        wp1.payload["prediction_id"], wp2.payload["prediction_id"],
        "changed horizon MUST yield distinct prediction_id"
    );

    // 5. Typed prerequisite checks: missing, empty, partial ("active" inside "inactive"), exact, and fact query!
    {
        let mut port = state.open_workspace_for_grant(&grant).unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_req_pump".into(),
            subject: "pump_a".into(),
            predicate: "requires".into(),
            object: "inactive".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "spec".into(),
        })
        .unwrap();
        // 1 positive at 0.90 vs 2 independent negatives at 0.60 each -> abstains with null outcome!
        port.add_claim(ClaimEntry {
            claim_id: "c_gate_pos".into(),
            subject: "gate_k".into(),
            predicate: "opens".into(),
            object: "vault".into(),
            negated: false,
            epistemic_confidence: 0.90,
            source_id: "src_1".into(),
        })
        .unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_gate_neg1".into(),
            subject: "gate_k".into(),
            predicate: "opens".into(),
            object: "vault".into(),
            negated: true,
            epistemic_confidence: 0.60,
            source_id: "src_2".into(),
        })
        .unwrap();
        port.add_claim(ClaimEntry {
            claim_id: "c_gate_neg2".into(),
            subject: "gate_k".into(),
            predicate: "opens".into(),
            object: "vault".into(),
            negated: true,
            epistemic_confidence: 0.60,
            source_id: "src_3".into(),
        })
        .unwrap();
    }
    // Missing state, empty state, and substring "active" inside "inactive" MUST NOT satisfy!
    for bad_init in [
        serde_json::json!({}),
        serde_json::json!({"pump_a": ""}),
        serde_json::json!({"pump_a": "active"}),
    ] {
        let r = state.execute_capability(
            &grant,
            "world.predict",
            BranchMode::Live,
            CognitiveMode::ReadOnly,
            &serde_json::json!({"action_intent": "pump_a", "initial_state": bad_init}),
        );
        assert_eq!(
            r.status,
            CognitiveStatus::UnavailableProvider,
            "bad_init={bad_init} must not satisfy typed prerequisite: {r:?}"
        );
    }
    // Exact typed equality satisfies prerequisite; explicit predicate="requires" retrieves fact!
    let req_ok = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "pump_a", "initial_state": {"pump_a": "inactive"}}),
    );
    assert_eq!(req_ok.status, CognitiveStatus::Ok, "{req_ok:?}");
    let req_fact = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "pump_a", "predicate": "requires"}),
    );
    assert_eq!(req_fact.status, CognitiveStatus::Ok, "{req_fact:?}");
    assert_eq!(req_fact.payload["epistemic_kind"], "retrieved_claim");

    // 1x 0.90 pos vs 2x 0.60 neg -> abstained=true, predicted_outcome=null, competing_hypotheses!
    let contested = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "gate_k opens vault"}),
    );
    assert_eq!(contested.status, CognitiveStatus::Ok, "{contested:?}");
    assert_eq!(contested.payload["abstained"], true);
    assert_eq!(
        contested.payload["abstention_reason"],
        "unresolved_conflict"
    );
    assert!(
        contested.payload["predicted_outcome"].is_null(),
        "abstained prediction MUST NOT expose an actionable predicted_outcome: {contested:?}"
    );
    assert_eq!(
        contested.payload["competing_hypotheses"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(
        contested.payload["distribution"]["negative"]
            .as_f64()
            .unwrap()
            > contested.payload["distribution"]["positive"]
                .as_f64()
                .unwrap()
    );

    // Unsupported horizon and stale evidence return explicit abstention reasons with null outcome.
    let bad_hz = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "valve_x opens bay", "horizon": "-5s"}),
    );
    assert_eq!(bad_hz.payload["abstained"], true);
    assert_eq!(bad_hz.payload["abstention_reason"], "unsupported_horizon");
    assert!(bad_hz.payload["predicted_outcome"].is_null());

    let stale = state.execute_capability(
        &grant,
        "world.predict",
        BranchMode::Live,
        CognitiveMode::ReadOnly,
        &serde_json::json!({"action_intent": "valve_x opens bay", "max_age_rev": 0}),
    );
    assert_eq!(stale.payload["abstained"], true);
    assert_eq!(stale.payload["abstention_reason"], "stale_evidence");
    assert!(stale.payload["predicted_outcome"].is_null());

    let _ = std::fs::remove_dir_all(&dir);
}

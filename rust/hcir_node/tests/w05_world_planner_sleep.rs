//! W05 acceptance test:
//! 1. `world.predict`: fails closed without supporting workspace model, rejects conflicting
//!    aliases, and returns real `prediction_id` + `confidence` + `supporting_model_revision`
//!    from grounded workspace claims.
//! 2. `world.sync_twin`: enforces `source_id`, monotonic `version`, and `state` object;
//!    rejects stale version (`StaleRevision`) and equal-version conflict (`Conflict`);
//!    idempotent replay writes zero effects; survives restart!
//! 3. `planning.validate` & `planning.generate_candidates`: solvable DAG returns ordered plan,
//!    cyclic plan rejected, impossible goal rejected, over-budget rejected (`BudgetExhausted`),
//!    and missing candidates return explicit `no_feasible_candidates`.
//! 4. `sleep_consolidate`: drives real `ExecutiveRuntime` + `induce_repeated_skills` over
//!    verified `instruction_trace` nodes (rejecting invalid traces), persists counts &
//!    induced skill IDs across restart, and is idempotent on retry!

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_codec::{Instruction, InstructionStream, Opcode};
use hbllm_hcir_cognition::ClaimEntry;
use hbllm_hcir_vm::{BranchMode, CognitiveMode, CognitiveStatus};
use hbllm_node::{
    AtomicDocumentStore, AuthClaims, AuthService, NodeServer, NodeServerState, SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_millis() as u64)
}

fn mcp_call(
    addr: std::net::SocketAddr,
    token: &str,
    tool: &str,
    arguments: serde_json::Value,
) -> serde_json::Value {
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    })
    .to_string();
    let req = format!(
        "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let (_, tail) = resp.split_once("\r\n\r\n").unwrap();
    let j: serde_json::Value = serde_json::from_str(tail).unwrap();
    j["result"].clone()
}

#[test]
fn w05_world_predict_twin_sync_real_planner_and_executive_sleep() {
    let secret = "w05-secret-0123456789abcdef";
    let dir = std::env::temp_dir().join(format!("hbllm_w05_{}_{}", std::process::id(), now_ms()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let auth = AuthService::new(secret);
    let tok = auth
        .mint_bearer(&AuthClaims {
            token_id: "tok-w05".into(),
            key: SessionKey {
                tenant_id: "t_w05".into(),
                workspace_id: "w_w05".into(),
                principal_id: "eve".into(),
            },
            is_admin: false,
            scopes: ["kb.read", "kb.write", "state.write", "planning.read"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            expires_at_ms: now_ms() + 120_000,
            issued_epoch: 0,
        })
        .unwrap();

    let induced_id: String;
    {
        let docs = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state = Arc::new(NodeServerState::try_new(auth, docs, dir.clone()).unwrap());
        let grant = state
            .auth
            .lock()
            .unwrap()
            .verify_bearer_grant(&tok, now_ms())
            .unwrap();
        let srv = NodeServer::bind("127.0.0.1:0", state.clone()).unwrap();
        let addr = srv.local_addr();

        // 1. world.predict fails closed without workspace model; rejects conflicting aliases!
        let miss = mcp_call(
            addr,
            &tok,
            "world.predict",
            serde_json::json!({"action_intent": "open_boiler_valve"}),
        );
        assert_eq!(miss["status"], "unavailable_provider", "{miss}");

        let conflict_alias = mcp_call(
            addr,
            &tok,
            "world.predict",
            serde_json::json!({"action_intent": "heat", "action": "cool"}),
        );
        assert_eq!(
            conflict_alias["status"], "invalid_input",
            "{conflict_alias}"
        );

        // Seed grounded workspace claim -> real prediction returned!
        {
            let mut port = state.open_workspace_for_grant(&grant).unwrap();
            port.add_claim(ClaimEntry {
                claim_id: "clm_boiler".into(),
                subject: "boiler_valve".into(),
                predicate: "releases".into(),
                object: "steam_pressure".into(),
                negated: false,
                epistemic_confidence: 0.92,
                source_id: "manual_1".into(),
            })
            .unwrap();
        }
        let ok_pred = mcp_call(
            addr,
            &tok,
            "world.predict",
            serde_json::json!({"action_intent": "open boiler_valve"}),
        );
        assert_eq!(ok_pred["status"], "ok", "{ok_pred}");
        assert_eq!(ok_pred["payload"]["epistemic_kind"], "retrieved_claim");
        assert_eq!(ok_pred["payload"]["calibrated_forecast"], false);
        assert_eq!(ok_pred["payload"]["causal_claim"], false);
        assert!(ok_pred["payload"]["prediction_id"]
            .as_str()
            .unwrap()
            .starts_with("pred_"));
        assert!(
            ok_pred["payload"]["supporting_model_revision"]
                .as_u64()
                .unwrap()
                >= 1
        );

        // 2. Twin sync: monotonic version + stale/conflict rejection + idempotency!
        let t1 = mcp_call(
            addr,
            &tok,
            "world.sync_twin",
            serde_json::json!({"source_id": "twin_a", "version": 2, "state": {"temp": 40}}),
        );
        assert_eq!(t1["status"], "accepted", "{t1}");
        assert_eq!(t1["payload"]["synced"], true);
        assert_eq!(t1["payload"]["version"], 2);

        let t_stale = mcp_call(
            addr,
            &tok,
            "world.sync_twin",
            serde_json::json!({"source_id": "twin_a", "version": 1, "state": {"temp": 10}}),
        );
        assert_eq!(t_stale["status"], "stale_revision", "{t_stale}");

        let t_conf = mcp_call(
            addr,
            &tok,
            "world.sync_twin",
            serde_json::json!({"source_id": "twin_a", "version": 2, "state": {"temp": 99}}),
        );
        assert_eq!(t_conf["status"], "conflict", "{t_conf}");

        let t_replay = mcp_call(
            addr,
            &tok,
            "world.sync_twin",
            serde_json::json!({"source_id": "twin_a", "version": 2, "state": {"temp": 40}}),
        );
        assert_eq!(t_replay["effects_committed"], 0);
        assert_eq!(t_replay["payload"]["replayed"], true);

        // 3. Real planner: solvable DAG, cyclic plan, impossible goal, budget, empty candidates!
        let solvable = state.execute_capability(
            &grant,
            "planning.validate",
            BranchMode::Live,
            CognitiveMode::Propose,
            &serde_json::json!({
                "budget_limit": 10,
                "satisfied_facts": ["has_key"],
                "steps": [
                    {"id": "unlock", "capability": "motor.interact", "depends_on": [], "preconditions": ["has_key"], "cost": 2},
                    {"id": "enter", "capability": "motor.navigate", "depends_on": ["unlock"], "preconditions": [], "cost": 3}
                ]
            }),
        );
        assert_eq!(
            solvable.status,
            CognitiveStatus::ProposalOnly,
            "{solvable:?}"
        );
        assert_eq!(
            solvable.payload["order"],
            serde_json::json!(["unlock", "enter"])
        );
        assert_eq!(solvable.payload["total_cost"], 5);

        let cyclic = state.execute_capability(
            &grant,
            "planning.validate",
            BranchMode::Live,
            CognitiveMode::Propose,
            &serde_json::json!({
                "steps": [
                    {"id": "a", "capability": "x", "depends_on": ["b"], "cost": 1},
                    {"id": "b", "capability": "y", "depends_on": ["a"], "cost": 1}
                ]
            }),
        );
        assert_eq!(cyclic.status, CognitiveStatus::InvalidInput);

        let impossible = state.execute_capability(
            &grant,
            "planning.validate",
            BranchMode::Live,
            CognitiveMode::Propose,
            &serde_json::json!({
                "steps": [
                    {"id": "fly", "capability": "x", "preconditions": ["has_wings"], "cost": 1}
                ]
            }),
        );
        assert_eq!(impossible.status, CognitiveStatus::InvalidInput);

        let over_budget = state.execute_capability(
            &grant,
            "planning.validate",
            BranchMode::Live,
            CognitiveMode::Propose,
            &serde_json::json!({
                "budget_limit": 2,
                "steps": [{"id": "heavy", "capability": "x", "cost": 5}]
            }),
        );
        assert_eq!(over_budget.status, CognitiveStatus::BudgetExhausted);

        let empty_cands = state.execute_capability(
            &grant,
            "planning.generate_candidates",
            BranchMode::Live,
            CognitiveMode::Propose,
            &serde_json::json!({}),
        );
        assert_eq!(empty_cands.payload["reason"], "no_feasible_candidates");

        // 4. ExecutiveRuntime + induce_repeated_skills sleep consolidation!
        let make_stream = |id: &str| InstructionStream {
            id: id.into(),
            author: "agent".into(),
            description: "repeated task trace".into(),
            instructions: vec![
                Instruction {
                    id: "s0".into(),
                    opcode: Opcode::Execute,
                    params: BTreeMap::from([("capability".into(), serde_json::json!("math.eval"))]),
                    label: None,
                    cost_estimate: 1,
                },
                Instruction {
                    id: "s1".into(),
                    opcode: Opcode::Execute,
                    params: BTreeMap::from([(
                        "capability".into(),
                        serde_json::json!("world.query_state"),
                    )]),
                    label: None,
                    cost_estimate: 1,
                },
                Instruction {
                    id: "ret".into(),
                    opcode: Opcode::Return,
                    params: BTreeMap::new(),
                    label: None,
                    cost_estimate: 0,
                },
            ],
        };
        {
            let mut port = state.open_workspace_for_grant(&grant).unwrap();
            let s1 = serde_json::to_string(&make_stream("tr_1")).unwrap();
            let s2 = serde_json::to_string(&make_stream("tr_2")).unwrap();
            port.record_instruction_trace("1", &s1).unwrap();
            port.record_instruction_trace("2", &s2).unwrap();
            port.record_instruction_trace("bad", "{not valid json")
                .unwrap();
        }

        let sum1 = state
            .sleep_consolidate_detailed(&grant, None, 2, 2)
            .unwrap();
        assert_eq!(sum1.input_trace_count, 2, "{sum1:?}");
        assert_eq!(sum1.rejected_trace_count, 1, "{sum1:?}");
        assert!(sum1.induced_skill_count >= 1, "{sum1:?}");
        assert_eq!(sum1.state, "Committed");
        induced_id = sum1.induced_skill_ids[0].clone();

        // Retry on identical state MUST be idempotent (consolidation_runs stays 1)!
        let runs_retry = state.sleep_consolidate(&grant).unwrap();
        assert_eq!(runs_retry, 1, "sleep retry must not double-increment runs");

        drop(srv);
        drop(state);
    }

    // Restart check: twin state & consolidation summary persist cleanly!
    {
        let auth2 = AuthService::new(secret);
        let docs2 = AtomicDocumentStore::open_or_create(dir.join("docs")).unwrap();
        let state2 = Arc::new(NodeServerState::try_new(auth2, docs2, dir.clone()).unwrap());
        let grant2 = state2
            .auth
            .lock()
            .unwrap()
            .verify_bearer_grant(&tok, now_ms())
            .unwrap();
        let port2 = state2.open_workspace_for_grant(&grant2).unwrap();
        let ops = port2.read_operational().unwrap();
        assert_eq!(ops.twin_state["twin_a"]["version"], 2);
        assert_eq!(ops.consolidation_runs, 1);
        assert!(ops
            .last_consolidation
            .unwrap()
            .induced_skill_ids
            .contains(&induced_id));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

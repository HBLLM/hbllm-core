//! Full end-to-end learning lifecycle, restart persistence, tenant/workspace/session isolation,
//! revoked-permission enforcement, capability-safety, and failure-recovery tests (Task 6).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::{ClaimEntry, NODE_TYPE_CONSTRUCTION, NODE_TYPE_EPISODE};
use hbllm_node::learning_api::{
    handle_consolidate_experience, handle_list_constructions, handle_promote_skill,
    handle_teach_construction, handle_teach_reply, handle_train_batch,
};
use hbllm_node::server::NodeServerState;
use hbllm_node::{
    dispatch_catalog_http_real, find_entrypoint, AtomicDocumentStore, AuthClaims, AuthService,
    SessionKey,
};

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn tmp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let d = std::env::temp_dir().join(format!("hbllm_lifecycle_{label}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn mint_grant(
    auth: &AuthService,
    token_id: &str,
    tenant: &str,
    ws: &str,
    principal: &str,
    scopes: &[&str],
) -> (String, hbllm_node::VerifiedGrant) {
    let claims = AuthClaims {
        token_id: token_id.into(),
        key: SessionKey {
            tenant_id: tenant.into(),
            workspace_id: ws.into(),
            principal_id: principal.into(),
        },
        is_admin: false,
        scopes: scopes
            .iter()
            .map(|s| s.to_string())
            .collect::<BTreeSet<_>>(),
        expires_at_ms: now_ms() + 300_000,
        issued_epoch: 0,
    };
    let tok = auth.mint_bearer_hs256(&claims).unwrap();
    let grant = auth.verify_bearer_grant(&tok, now_ms()).unwrap();
    (tok, grant)
}

fn parse_body(reply: &hbllm_node::HttpReply) -> serde_json::Value {
    serde_json::from_str(&reply.body).unwrap()
}

#[test]
fn full_learning_lifecycle_restart_isolation_revocation_and_bounds() {
    let dir = tmp_dir("full");
    let secret = "0123456789abcdef0123456789abcdef";
    let (ep, _) = find_entrypoint("HTTP", "POST", "/v1/chat/completions").expect("chat endpoint");

    // ── Phase 1: Learn with LearningWrite-only principal (no GraphWrite required!) ──
    let learn_only_scopes = ["state.read", "learning.write"];
    let full_scopes = [
        "kb.read",
        "kb.write",
        "state.read",
        "state.write",
        "learning.write",
        "turn.execute",
    ];
    {
        let auth = AuthService::new(secret);
        let (_, g_learn_only) = mint_grant(
            &auth,
            "tok_lo",
            "t_alpha",
            "ws_1",
            "alice",
            &learn_only_scopes,
        );
        let (_, g_alice) = mint_grant(&auth, "tok_a", "t_alpha", "ws_1", "alice", &full_scopes);
        let (_, g_no_learn) = mint_grant(
            &auth,
            "tok_nl",
            "t_alpha",
            "ws_1",
            "alice",
            &["state.read", "turn.execute"],
        );
        let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
        let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));

        // Arbitrary/disabled capability enforcement
        assert_eq!(
            handle_teach_construction(
                &state,
                &g_learn_only,
                &serde_json::json!({
                    "language_tag": "en",
                    "target_capability": "code.python_ast",
                    "parts": [{"kind": "literal", "token": "run"}, {"kind": "slot", "name": "x"}],
                }),
            )
            .code,
            403
        );
        assert_eq!(
            handle_teach_construction(
                &state,
                &g_learn_only,
                &serde_json::json!({
                    "language_tag": "en",
                    "target_capability": "bad cap; rm -rf",
                    "parts": [{"kind": "literal", "token": "run"}, {"kind": "slot", "name": "x"}],
                }),
            )
            .code,
            400
        );

        // Missing learning.write scope rejected across all mutating routes
        assert_eq!(
            handle_teach_reply(
                &state,
                &g_no_learn,
                &serde_json::json!({"utterance": "hi", "verified_response": "yo"}),
            )
            .code,
            403
        );
        assert_eq!(
            handle_train_batch(
                &state,
                &g_no_learn,
                &serde_json::json!({"episodes": [{"utterance": "hi", "verified_response": "yo"}]}),
            )
            .code,
            403
        );
        assert_eq!(
            handle_consolidate_experience(
                &state,
                &g_no_learn,
                &serde_json::json!({"min_support": 2})
            )
            .code,
            403
        );
        assert_eq!(
            handle_promote_skill(
                &state,
                &g_no_learn,
                &serde_json::json!({"skill_id": "x", "approved": true, "expected_generation": 1}),
            )
            .code,
            403
        );

        // Step 1: Teach construction atomically (construction_node + trace node) with LearningWrite-only!
        let r_tc = handle_teach_construction(
            &state,
            &g_learn_only,
            &serde_json::json!({
                "id": "cxn:rfq_lifecycle",
                "language_tag": "en",
                "target_capability": "action.rfq_draft",
                "intent": "rfq_draft",
                "domain": "commerce",
                "slot_names": ["target"],
                "examples": ["quote wholesale cinnamon", "quote wholesale cardamom"],
            }),
        );
        assert_eq!(
            r_tc.code, 200,
            "LearningWrite-only atomic commit failed: {}",
            r_tc.body
        );
        assert_eq!(parse_body(&r_tc)["trace_recorded"], true);

        // Step 2: Record verified experiences (duplicate under new ID is idempotent!)
        let r_e1 = handle_teach_reply(
            &state,
            &g_learn_only,
            &serde_json::json!({
                "episode_id": "ep_life_1",
                "language_tag": "en",
                "utterance": "hi",
                "verified_response": "Welcome back from persistence!",
                "source_kind": "human_agent",
            }),
        );
        assert_eq!(r_e1.code, 200);
        assert_eq!(parse_body(&r_e1)["recorded"], true);
        let r_e1_dup = handle_teach_reply(
            &state,
            &g_learn_only,
            &serde_json::json!({
                "episode_id": "ep_life_1_dup",
                "language_tag": "en",
                "utterance": "hi",
                "verified_response": "Welcome back from persistence!",
                "source_kind": "human_agent",
            }),
        );
        assert_eq!(r_e1_dup.code, 200);
        assert_eq!(parse_body(&r_e1_dup)["recorded"], false);

        let r_e2 = handle_teach_reply(
            &state,
            &g_learn_only,
            &serde_json::json!({
                "episode_id": "ep_life_2",
                "language_tag": "en",
                "utterance": "hi how are you today",
                "verified_response": "Welcome back from persistence!",
                "source_kind": "human_agent",
            }),
        );
        assert_eq!(r_e2.code, 200);

        // Step 3: Consolidate learning
        let r_con = handle_consolidate_experience(
            &state,
            &g_learn_only,
            &serde_json::json!({"min_support": 2}),
        );
        assert_eq!(r_con.code, 200, "{}", r_con.body);
        assert_eq!(parse_body(&r_con)["induced_count"], 1);

        // Seed a claim to verify generic filler words ("from", "in", "all") don't hijack unrelated queries!
        state
            .open_workspace_for_grant(&g_alice)
            .unwrap()
            .add_claim(ClaimEntry {
                claim_id: "c_wifi".into(),
                subject: "wifi".into(),
                predicate: "is".into(),
                object: "free in all suites".into(),
                negated: false,
                epistemic_confidence: 0.95,
                source_id: "site:amenities".into(),
            })
            .unwrap();
        // Also seed a pending action in session "s_main" to verify session isolation.
        let r_pend = dispatch_catalog_http_real(
            &state,
            ep,
            BTreeMap::new(),
            None,
            Some(&g_alice),
            serde_json::to_vec(&serde_json::json!({
                "session_id": "s_main",
                "text_query": "quote wholesale vanilla",
                "language_tag": "en",
            }))
            .unwrap()
            .as_slice(),
            now_ms(),
        );
        assert_eq!(r_pend.code, 200, "{}", r_pend.body);
        assert_eq!(
            parse_body(&r_pend)["matched_source"],
            "workspace_construction_grammar"
        );
    }

    // ── Phase 2: Full node restart & recovery + isolation + revocation ──
    {
        let mut auth = AuthService::new(secret);
        let (_, g_alice) = mint_grant(&auth, "tok_a2", "t_alpha", "ws_1", "alice", &full_scopes);
        let (_, g_other_tenant) = mint_grant(&auth, "tok_b", "t_beta", "ws_1", "bob", &full_scopes);
        let (_, g_other_ws) = mint_grant(&auth, "tok_w", "t_alpha", "ws_2", "alice", &full_scopes);
        let (tok_rev, _) = mint_grant(&auth, "tok_rev", "t_alpha", "ws_1", "charlie", &full_scopes);
        auth.revoke_token("tok_rev");
        assert!(auth.verify_bearer_grant(&tok_rev, now_ms()).is_err());

        let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
        let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));

        // Step 5: Recover learned graph state
        let snap = state
            .open_workspace_for_grant(&g_alice)
            .unwrap()
            .read_view()
            .snapshot()
            .unwrap();
        assert_eq!(snap.nodes_of_type(NODE_TYPE_CONSTRUCTION).len(), 1);
        assert_eq!(snap.nodes_of_type(NODE_TYPE_EPISODE).len(), 2);
        assert_eq!(
            parse_body(&handle_list_constructions(&state, &g_alice))["graph_backed_count"],
            1
        );

        // Step 6: Reuse learned construction & experience after restart
        let r_chat_cxn = dispatch_catalog_http_real(
            &state,
            ep,
            BTreeMap::new(),
            None,
            Some(&g_alice),
            serde_json::to_vec(&serde_json::json!({
                "session_id": "s_after_restart",
                "text_query": "quote wholesale ginger",
                "language_tag": "en",
            }))
            .unwrap()
            .as_slice(),
            now_ms(),
        );
        assert_eq!(r_chat_cxn.code, 200);
        assert_eq!(
            parse_body(&r_chat_cxn)["matched_source"],
            "workspace_construction_grammar"
        );

        let r_chat_exp = dispatch_catalog_http_real(
            &state,
            ep,
            BTreeMap::new(),
            None,
            Some(&g_alice),
            serde_json::to_vec(&serde_json::json!({
                "session_id": "s_exp_restart",
                "text_query": "Hi, How are you?",
                "language_tag": "en",
            }))
            .unwrap()
            .as_slice(),
            now_ms(),
        );
        assert_eq!(r_chat_exp.code, 200);
        let b_exp = parse_body(&r_chat_exp);
        assert_eq!(
            b_exp["matched_source"], "experience_memory",
            "{}",
            r_chat_exp.body
        );
        assert!(b_exp["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("Welcome back from persistence!"));

        // Step 7: Tenant, workspace, and session isolation!
        assert_eq!(
            parse_body(&handle_list_constructions(&state, &g_other_tenant))["count"],
            0
        );
        assert_eq!(
            parse_body(&handle_list_constructions(&state, &g_other_ws))["count"],
            0
        );
        let ops_a = state
            .open_workspace_for_grant(&g_alice)
            .unwrap()
            .read_operational()
            .unwrap();
        assert!(ops_a.pending_actions.contains_key("s_main"));
        assert!(!ops_a.pending_actions.contains_key("s_exp_restart"));

        // Verify live session_history bounded eviction alongside dialogue_states/pending_actions (>64)
        for i in 0..70 {
            let sid = format!("evict_{i:02}");
            let r = dispatch_catalog_http_real(
                &state,
                ep,
                BTreeMap::new(),
                None,
                Some(&g_alice),
                serde_json::to_vec(&serde_json::json!({
                    "session_id": sid,
                    "text_query": "wifi",
                    "language_tag": "en",
                }))
                .unwrap()
                .as_slice(),
                now_ms(),
            );
            assert_eq!(r.code, 200);
        }
        let ops_after_ev = state
            .open_workspace_for_grant(&g_alice)
            .unwrap()
            .read_operational()
            .unwrap();
        assert!(ops_after_ev.dialogue_states.len() <= 64);
        assert!(ops_after_ev.session_history.len() <= 64);
    }

    // ── Phase 3: Corrupt operational state fails closed (never silently blank-overwritten) ──
    {
        let auth = AuthService::new(secret);
        let (_, g_alice) = mint_grant(&auth, "tok_a3", "t_alpha", "ws_1", "alice", &full_scopes);
        let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
        let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
        let _port = state.open_workspace_for_grant(&g_alice).unwrap();
        let snap_files: Vec<PathBuf> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("snap"))
            .collect();
        assert!(!snap_files.is_empty());
        drop(_port);
        // Corrupt the persisted snapshot bytes directly; reopening must return Err (fail-closed!).
        fs::write(&snap_files[0], b"NOT_A_VALID_SNAPSHOT").unwrap();
        assert!(
            state.open_workspace_for_grant(&g_alice).is_err(),
            "corrupt snapshot must fail closed on reopen"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn capability_safety_forgotten_concept_suspension_atomic_rollback_and_revocation() {
    use hbllm_hcir_cognition::{concept_to_node, forget_concept_in_graph, ConceptRecord};
    use hbllm_node::learning_api::handle_resolve_unknown;
    use hbllm_node::OperationPermission;

    let dir = tmp_dir("sec_hardening");
    let secret = "0123456789abcdef0123456789abcdef";
    let auth = AuthService::new(secret);
    let scopes = [
        "kb.read",
        "kb.write",
        "state.read",
        "state.write",
        "learning.write",
        "turn.execute",
    ];
    let (_, g_alice) = mint_grant(&auth, "tok_sec_a", "t_sec", "ws_1", "alice", &scopes);
    let (_, g_other) = mint_grant(&auth, "tok_sec_b", "t_other", "ws_1", "bob", &scopes);
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));

    // 1. Privileged/non-declarative capabilities cannot be minted via teach-construction or train-batch.
    for priv_cap in [
        "device.unlock",
        "motor.execute",
        "system.exec",
        "fs.write",
        "plugin.load",
    ] {
        assert_eq!(
            handle_teach_construction(
                &state,
                &g_alice,
                &serde_json::json!({
                    "language_tag": "en",
                    "target_capability": priv_cap,
                    "parts": [{"kind": "literal", "token": "open"}, {"kind": "slot", "name": "x"}],
                }),
            )
            .code,
            403,
            "expected 403 for {priv_cap}"
        );
        assert_eq!(
            handle_train_batch(
                &state,
                &g_alice,
                &serde_json::json!({
                    "constructions": [{
                        "language_tag": "en",
                        "target_capability": priv_cap,
                        "parts": [{"kind": "literal", "token": "open"}, {"kind": "slot", "name": "x"}],
                    }]
                }),
            )
            .code,
            403,
            "expected 403 in train-batch for {priv_cap}"
        );
    }

    // 2. All-slot and empty-literal templates rejected cleanly.
    assert_eq!(
        handle_teach_construction(
            &state,
            &g_alice,
            &serde_json::json!({
                "language_tag": "en",
                "target_capability": "action.rfq_draft",
                "parts": [{"kind": "slot", "name": "x"}, {"kind": "slot", "name": "y"}],
            }),
        )
        .code,
        400
    );
    assert_eq!(
        handle_teach_construction(
            &state,
            &g_alice,
            &serde_json::json!({
                "language_tag": "en",
                "target_capability": "action.rfq_draft",
                "examples": ["alpha beta", "gamma delta"],
            }),
        )
        .code,
        400
    );
    assert_eq!(
        handle_train_batch(
            &state,
            &g_alice,
            &serde_json::json!({
                "constructions": [{
                    "language_tag": "en",
                    "target_capability": "action.rfq_draft",
                    "parts": [{"kind": "literal", "token": "!!!"}],
                }]
            }),
        )
        .code,
        400
    );

    // 3. Atomic rollback: train-batch with 1 valid + 1 oversized episode leaves ZERO partial state!
    let r_fail = handle_train_batch(
        &state,
        &g_alice,
        &serde_json::json!({
            "episodes": [
                {"episode_id": "rb_ok", "language_tag": "en", "utterance": "hello rollback", "verified_response": "NO"},
                {"episode_id": "rb_bad", "language_tag": "en", "utterance": "x".repeat(5000), "verified_response": "NO"},
            ]
        }),
    );
    assert_eq!(r_fail.code, 400);
    let ops_rb = state
        .open_workspace_for_grant(&g_alice)
        .unwrap()
        .read_operational()
        .unwrap();
    assert!(
        ops_rb.experience_memory.episodes.is_empty(),
        "failed train-batch must roll back atomically without committing rb_ok"
    );
    let snap_rb = state
        .open_workspace_for_grant(&g_alice)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap();
    assert!(snap_rb.nodes_of_type(NODE_TYPE_EPISODE).is_empty());

    // 4. Forgetting a concept suspends dependent construction across list, chat, and resolve-unknown.
    let mut port = state.open_workspace_for_grant(&g_alice).unwrap();
    port.mutate_graph_and_operational_checked(
        OperationPermission::GraphWrite,
        |_rev, graph, _ops| {
            let rec = ConceptRecord {
                concept_id: "concept:secret_item".into(),
                member_count: 1,
                visual_count: 0,
                audio_count: 0,
                sensor_count: 0,
                confidence: 0.9,
                visual_prototype: Vec::new(),
                visual_prototypes: Vec::new(),
                audio_prototype: Vec::new(),
                audio_prototypes: Vec::new(),
                sensor_unit: None,
                sensor_mean: None,
                sensor_uncertainty: None,
                context_tags: BTreeSet::new(),
                independent_sources: BTreeSet::from(["test".to_string()]),
                contradiction_count: 0,
                prediction_hits: 0,
                prediction_total: 0,
                provisional: false,
                merged_into: None,
                split_from: None,
                created_ms: 1,
                last_observed_ms: 1,
            };
            *graph = graph.with_node_added(concept_to_node(&rec)?);
            Ok(())
        },
    )
    .unwrap();
    drop(port);

    assert_eq!(
        handle_teach_construction(
            &state,
            &g_alice,
            &serde_json::json!({
                "id": "cxn:dep_secret",
                "language_tag": "en",
                "target_capability": "concept:secret_item",
                "parts": [
                    {"kind": "literal", "token": "fetch"},
                    {"kind": "literal", "token": "secret"}
                ],
                "exact_full_match": true,
            }),
        )
        .code,
        200
    );
    assert_eq!(
        parse_body(&handle_list_constructions(&state, &g_alice))["graph_backed_count"],
        1
    );
    let mut port_f = state.open_workspace_for_grant(&g_alice).unwrap();
    port_f
        .mutate_graph_and_operational_checked(
            OperationPermission::GraphWrite,
            |rev, graph, _ops| {
                *graph = forget_concept_in_graph(graph, "concept:secret_item", "erasure", rev)?;
                Ok(())
            },
        )
        .unwrap();
    drop(port_f);

    let list_after = parse_body(&handle_list_constructions(&state, &g_alice));
    assert_eq!(list_after["graph_backed_count"], 0);
    assert_eq!(list_after["suspended_count"], 1);
    assert_eq!(list_after["count"], 0);

    let (ep, _) = find_entrypoint("HTTP", "POST", "/v1/chat/completions").expect("chat endpoint");
    let chat_after = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&g_alice),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_forget",
            "text_query": "fetch secret",
            "language_tag": "en",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(chat_after.code, 200);
    assert_ne!(
        parse_body(&chat_after)["matched_source"],
        "workspace_construction_grammar"
    );

    let res_after = handle_resolve_unknown(
        &state,
        &g_alice,
        &serde_json::json!({
            "text": "fetch secret",
            "language_tag": "en",
        }),
    );
    assert_eq!(res_after.code, 200);
    assert_ne!(
        parse_body(&res_after)["resolution"]["status"],
        "resolved_and_learn"
    );

    // 5. Cross-tenant isolation on read/list + revoked token cannot mutate.
    assert_eq!(
        parse_body(&handle_list_constructions(&state, &g_other))["count"],
        0
    );
    let auth_rev = AuthService::new(secret);
    let (_, g_rev) = mint_grant(&auth_rev, "tok_live_rev", "t_sec", "ws_1", "alice", &scopes);
    let docs_rev = AtomicDocumentStore::open_or_create(dir.join("documents_rev.json")).unwrap();
    let dir_rev = tmp_dir("rev_write");
    let state_rev = Arc::new(NodeServerState::new(auth_rev, docs_rev, dir_rev.clone()));
    let mut port_rev = state_rev.open_workspace_for_grant(&g_rev).unwrap();
    // Simulate mid-flight token revocation: auth service rejects subsequent commits!
    {
        let mut auth_guard = state_rev.auth.lock().unwrap_or_else(|e| e.into_inner());
        auth_guard.revoke_token("tok_live_rev");
    }
    assert!(
        port_rev
            .mutate_graph_and_operational_checked(
                OperationPermission::LearningWrite,
                |_rev, _g, ops| {
                    ops.consolidation_runs += 1;
                    Ok(())
                },
            )
            .is_err(),
        "revoked token must be blocked at commit lock"
    );

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&dir_rev);
}

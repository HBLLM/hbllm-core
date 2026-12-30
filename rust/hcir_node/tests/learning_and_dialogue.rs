//! Integration tests for `/v1/learning/*` reusing HBLLM's existing Rust learning system
//! (`ConstructionGrammar`, `anti_unify_tokens`, `induce_repeated_skills`, `promote_skill`,
//! `fold_trace_with_library`, `resolve_4_step`), persistent `DialogueState`, unknown `claim_id`
//! rejection, true LRU session eviction, and `route_catalog()` completeness.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use hbllm_hcir_cognition::ClaimEntry;
use hbllm_node::learning_api::{
    handle_fold_trace, handle_list_constructions, handle_promote_skill, handle_record_trace,
    handle_resolve_unknown, handle_teach_construction,
};
use hbllm_node::server::{route_catalog, NodeServerState};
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
    let d = std::env::temp_dir().join(format!("hbllm_learn_dlg_{label}_{nanos}"));
    fs::create_dir_all(&d).unwrap();
    d
}

fn setup(label: &str) -> (PathBuf, Arc<NodeServerState>, hbllm_node::VerifiedGrant) {
    let dir = tmp_dir(label);
    let secret = "0123456789abcdef0123456789abcdef";
    let auth = AuthService::new(secret);
    let claims = AuthClaims {
        token_id: "tok_learn".into(),
        key: SessionKey {
            tenant_id: "t_test".into(),
            workspace_id: "ws_learn".into(),
            principal_id: "trainer".into(),
        },
        is_admin: false,
        scopes: [
            "kb.read",
            "kb.write",
            "state.read",
            "state.write",
            "learning.write",
            "turn.execute",
        ]
        .into_iter()
        .map(str::to_string)
        .collect::<BTreeSet<_>>(),
        expires_at_ms: now_ms() + 300_000,
        issued_epoch: 0,
    };
    let tok = auth.mint_bearer_hs256(&claims).unwrap();
    let grant = auth.verify_bearer_grant(&tok, now_ms()).unwrap();
    let docs = AtomicDocumentStore::open_or_create(dir.join("documents.json")).unwrap();
    let state = Arc::new(NodeServerState::new(auth, docs, dir.clone()));
    (dir, state, grant)
}

fn sample_trace(id: &str, extra: bool) -> serde_json::Value {
    let mut ins = vec![
        serde_json::json!({"id": "i1", "opcode": "EXECUTE", "params": {"capability": "policy.verify"}, "cost_estimate": 1}),
        serde_json::json!({"id": "i2", "opcode": "EXECUTE", "params": {"capability": "draft.prepare"}, "cost_estimate": 1}),
    ];
    if extra {
        ins.push(serde_json::json!({"id": "i3", "opcode": "EXECUTE", "params": {"capability": "draft.notify"}, "cost_estimate": 1}));
    }
    ins.push(
        serde_json::json!({"id": "ret", "opcode": "RETURN", "params": {}, "cost_estimate": 0}),
    );
    serde_json::json!({
        "id": id,
        "author": "test",
        "description": "workflow trace",
        "instructions": ins,
    })
}

fn parse_body(reply: &hbllm_node::HttpReply) -> serde_json::Value {
    serde_json::from_str(&reply.body).unwrap()
}

#[test]
fn route_catalog_lists_all_learning_routes() {
    let routes: BTreeSet<(&str, &str)> = route_catalog()
        .into_iter()
        .map(|r| (r.method, r.path))
        .collect();
    for expected in [
        ("POST", "/v1/learning/teach-construction"),
        ("GET", "/v1/learning/constructions"),
        ("POST", "/v1/learning/trace"),
        ("POST", "/v1/learning/promote-skill"),
        ("POST", "/v1/learning/fold-trace"),
        ("POST", "/v1/learning/resolve-unknown"),
        ("POST", "/v1/learning/teach-reply"),
        ("POST", "/v1/learning/consolidate-experience"),
        ("POST", "/v1/learning/experience-feedback"),
    ] {
        assert!(
            routes.contains(&expected),
            "route_catalog missing {expected:?}"
        );
    }
}

#[test]
fn rust_learning_pipeline_anti_unify_promote_fold_and_pattern_f() {
    let (dir, state, grant) = setup("pipeline");

    // 1. Teach construction via anti_unify_tokens (equal-length examples)
    let r_teach = handle_teach_construction(
        &state,
        &grant,
        &serde_json::json!({
            "language_tag": "en",
            "target_capability": "action.rfq_draft",
            "intent": "rfq_draft",
            "domain": "commerce",
            "slot_names": ["target"],
            "examples": ["wholesale quote for tea", "wholesale quote for cinnamon"],
        }),
    );
    assert_eq!(r_teach.code, 200, "{}", r_teach.body);
    let b_teach = parse_body(&r_teach);
    assert_eq!(
        b_teach["anti_unified_pattern"],
        serde_json::json!(["wholesale", "quote", "for", "?v0"])
    );
    assert_eq!(b_teach["trace_recorded"], true);

    // 1b. Unequal-length examples automatically use LCS anti-unification (`?*v0`).
    let r_lcs = handle_teach_construction(
        &state,
        &grant,
        &serde_json::json!({
            "language_tag": "en",
            "target_capability": "action.booking_request",
            "intent": "booking_request",
            "domain": "commerce",
            "examples": ["reserve room", "reserve deluxe ocean villa tonight"],
        }),
    );
    assert_eq!(r_lcs.code, 200, "{}", r_lcs.body);
    let b_lcs = parse_body(&r_lcs);
    assert_eq!(b_lcs["alignment"], "lcs_variable");
    assert_eq!(
        b_lcs["anti_unified_pattern"],
        serde_json::json!(["reserve", "?*v0"])
    );

    // 1c. ExperienceMemory rejects self_output, learns verified human replies, and induces LCS templates!
    let r_self = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "utterance": "hi",
            "verified_response": "hallucinated",
            "source_kind": "self_output",
        }),
    );
    assert_eq!(r_self.code, 403);
    let r_ep1 = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "episode_id": "ep_greet_1",
            "language_tag": "en",
            "utterance": "hi",
            "verified_response": "Hello! Doing great — how can I help?",
            "source_kind": "human_agent",
        }),
    );
    assert_eq!(r_ep1.code, 200, "{}", r_ep1.body);
    let r_ep2 = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "episode_id": "ep_greet_2",
            "language_tag": "en",
            "utterance": "hi how are you today",
            "verified_response": "Hello! Doing great — how can I help?",
            "source_kind": "human_agent",
        }),
    );
    assert_eq!(r_ep2.code, 200, "{}", r_ep2.body);
    let r_cons = hbllm_node::learning_api::handle_consolidate_experience(
        &state,
        &grant,
        &serde_json::json!({"min_support": 2}),
    );
    assert_eq!(r_cons.code, 200, "{}", r_cons.body);
    assert_eq!(parse_body(&r_cons)["induced_count"], 1);
    let r_fb = hbllm_node::learning_api::handle_experience_feedback(
        &state,
        &grant,
        &serde_json::json!({"episode_id": "ep_greet_2", "positive": true, "weight": 1.0}),
    );
    assert_eq!(r_fb.code, 200, "{}", r_fb.body);

    let r_list = handle_list_constructions(&state, &grant);
    assert_eq!(r_list.code, 200);
    assert_eq!(parse_body(&r_list)["count"], 2);

    // 2. Record repeated verified traces -> sleep_consolidate -> promote_skill -> fold_trace
    for i in 0..2 {
        let rt = handle_record_trace(
            &state,
            &grant,
            &serde_json::json!({
                "trace_id": format!("wf_{i}"),
                "stream": sample_trace(&format!("wf_{i}"), false),
            }),
        );
        assert_eq!(rt.code, 200, "{}", rt.body);
    }
    let summary = state
        .sleep_consolidate_detailed(&grant, Some("run_1"), 2, 2)
        .unwrap();
    // Pick the induced candidate whose mined body is [policy.verify, draft.prepare] (not a trailing-RETURN window).
    let snap = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_view()
        .snapshot()
        .unwrap();
    let skill_id = summary
        .induced_skill_ids
        .iter()
        .find(|sid| {
            snap.get_node(&format!("skill:cand:{sid}"))
                .and_then(|n| n.properties.get("stream_json"))
                .is_some_and(|s| s.contains("policy.verify") && s.contains("draft.prepare"))
        })
        .cloned()
        .expect("expected policy.verify+draft.prepare candidate");

    // Missing expected_generation -> 400 (strict optimistic concurrency!)
    let r_no_gen = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": true}),
    );
    assert_eq!(r_no_gen.code, 400);
    // Unapproved -> 403
    let r_unapp = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": false, "expected_generation": 1}),
    );
    assert_eq!(r_unapp.code, 403);
    // Synthetic-only -> 409
    let r_synth = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": true, "synthetic_only": true, "expected_generation": 1}),
    );
    assert_eq!(r_synth.code, 409);
    // Stale generation -> 409
    let r_stale = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({"skill_id": skill_id, "approved": true, "expected_generation": 0}),
    );
    assert_eq!(r_stale.code, 409);

    let live_rev = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .current_revision()
        .unwrap();
    let r_prom = handle_promote_skill(
        &state,
        &grant,
        &serde_json::json!({
            "skill_id": skill_id,
            "approved": true,
            "synthetic_only": false,
            "expected_generation": live_rev,
        }),
    );
    assert_eq!(r_prom.code, 200, "{}", r_prom.body);
    assert_eq!(parse_body(&r_prom)["active"], true);

    let r_fold = handle_fold_trace(
        &state,
        &grant,
        &serde_json::json!({"stream": sample_trace("wf_new", true)}),
    );
    assert_eq!(r_fold.code, 200, "{}", r_fold.body);
    let b_fold = parse_body(&r_fold);
    assert!(b_fold["calls_folded"].as_u64().unwrap() >= 1);
    assert!(b_fold["folded_len"].as_u64().unwrap() < b_fold["original_len"].as_u64().unwrap());

    // 3. Pattern F resolve_4_step persists learned template and trace from workspace claim definition.
    state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .add_claim(ClaimEntry {
            claim_id: "c_def_tea".into(),
            subject: "ceylon".into(),
            predicate: "is".into(),
            object: "beverage".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "site:menu".into(),
        })
        .unwrap();
    let r_pf = handle_resolve_unknown(
        &state,
        &grant,
        &serde_json::json!({"text": "ceylon", "language_tag": "en"}),
    );
    assert_eq!(r_pf.code, 200, "{}", r_pf.body);
    let b_pf = parse_body(&r_pf);
    assert_eq!(b_pf["persisted"], true);
    assert_eq!(b_pf["resolution"]["status"], "resolved_and_learn");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn chat_dialogue_state_persists_validates_claim_id_and_evicts_lru() {
    let (dir, state, grant) = setup("dialogue");
    let (ep, _) = find_entrypoint("HTTP", "POST", "/v1/chat/completions").expect("chat endpoint");

    // Seed one claim
    state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .add_claim(ClaimEntry {
            claim_id: "c_room".into(),
            subject: "room".into(),
            predicate: "costs".into(),
            object: "USD 120".into(),
            negated: false,
            epistemic_confidence: 0.95,
            source_id: "site:rooms".into(),
        })
        .unwrap();

    // Unknown claim_id correction -> 404
    let r_unk = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_corr",
            "text_query": "room",
            "correction": true,
            "claim_id": "c_missing",
            "corrected_value": "USD 999",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_unk.code, 404, "{}", r_unk.body);

    // Valid correction persists across subsequent turn without flag
    let r_c1 = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_corr",
            "text_query": "room",
            "correction": true,
            "claim_id": "c_room",
            "corrected_value": "USD 150 seasonal",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_c1.code, 200, "{}", r_c1.body);
    assert!(r_c1.body.contains("USD 150 seasonal"));

    let r_c2 = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_corr",
            "text_query": "room",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_c2.code, 200, "{}", r_c2.body);
    assert!(r_c2.body.contains("USD 150 seasonal"));

    // Without a loaded language pack, script-to-locale defaults to neutral `"und"` (zero hardcoded table in Rust!).
    let r_si = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_auto_si",
            "text_query": "වයි-ෆයි",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_si.code, 200, "{}", r_si.body);
    assert_eq!(parse_body(&r_si)["language_tag"], "und");

    // Learned ExperienceMemory answers `"Hi, How are you?"` with ZERO hardcoded greeting rules!
    let _ = hbllm_node::learning_api::handle_teach_reply(
        &state,
        &grant,
        &serde_json::json!({
            "episode_id": "ep_hi",
            "language_tag": "en",
            "utterance": "hi",
            "verified_response": "Hello! I am well — how can I help?",
            "source_kind": "human_agent",
        }),
    );
    let r_hi = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({
            "session_id": "s_hi",
            "text_query": "Hi, How are you?",
        }))
        .unwrap()
        .as_slice(),
        now_ms(),
    );
    assert_eq!(r_hi.code, 200, "{}", r_hi.body);
    let b_hi = parse_body(&r_hi);
    assert_eq!(b_hi["matched_source"], "experience_memory", "{}", r_hi.body);
    assert!(
        b_hi["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .contains("Hello! I am well"),
        "{}",
        r_hi.body
    );

    // True LRU eviction: create s_00..s_63, refresh s_00, then create s_64 -> s_01 evicted, s_00 kept!
    for i in 0..64 {
        let sid = format!("s_{i:02}");
        let r = dispatch_catalog_http_real(
            &state,
            ep,
            BTreeMap::new(),
            None,
            Some(&grant),
            serde_json::to_vec(&serde_json::json!({"session_id": sid, "text_query": "room"}))
                .unwrap()
                .as_slice(),
            now_ms(),
        );
        assert_eq!(r.code, 200, "{}", r.body);
    }
    // Refresh s_00 with a new turn (not an idempotent replay) so s_01 is now LRU.
    let _ = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({"session_id": "s_00", "text_query": "room price"}))
            .unwrap()
            .as_slice(),
        now_ms(),
    );
    let _ = dispatch_catalog_http_real(
        &state,
        ep,
        BTreeMap::new(),
        None,
        Some(&grant),
        serde_json::to_vec(&serde_json::json!({"session_id": "s_64", "text_query": "room"}))
            .unwrap()
            .as_slice(),
        now_ms(),
    );
    let ops = state
        .open_workspace_for_grant(&grant)
        .unwrap()
        .read_operational()
        .unwrap();
    assert_eq!(ops.dialogue_states.len(), 64);
    assert!(
        ops.dialogue_states.contains_key("s_00"),
        "MRU session s_00 must NOT be evicted lexicographically!"
    );
    assert!(
        !ops.dialogue_states.contains_key("s_01"),
        "LRU session s_01 should be evicted!"
    );

    let _ = fs::remove_dir_all(&dir);
}
